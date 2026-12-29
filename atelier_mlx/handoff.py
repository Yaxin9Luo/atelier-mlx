"""Explicit, client-owned continuity for long coding tasks.

Only the caller may close a phase. This module never rewrites a server request,
reads a workspace file, executes a tool, or treats arbitrary tool output as a
trusted instruction. See scripts/check_long_agent.py for an integration.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import re
from collections import deque
from pathlib import Path

from .config import private_dir, safe_name, save

# Deliberately narrow. Always map references to files through a client allowlist.
REFERENCE = re.compile(r"[\w][\w./-]{0,127}", re.ASCII)
DIGEST = re.compile(r"[0-9a-f]{64}")
MAX_FILES = 64
MAX_CHECKS = 24
MAX_BYTES = 32768


def complete_exchange(pair):
    """Retain an entire Messages tool batch or refuse. Do not replay tools."""
    if (
        not isinstance(pair, (list, tuple))
        or len(pair) != 2
        or not all(isinstance(m, dict) for m in pair)
    ):
        raise ValueError("Expected an adjacent tool call and result")
    first, second = pair
    calls, results = first.get("content"), second.get("content")
    if (
        first.get("role") != "assistant"
        or second.get("role") != "user"
        or not isinstance(calls, list)
        or not isinstance(results, list)
        or not calls
        or not results
        or not all(isinstance(b, dict) for b in calls + results)
        or not all(b.get("type") == "tool_result" for b in results)
    ):
        raise ValueError("Expected a complete tool batch")
    active = [b.get("id") for b in calls if b.get("type") == "tool_use"]
    replies = [b.get("tool_use_id") for b in results]
    if (
        not all(isinstance(k, str) and k for k in active + replies)
        or len(set(active)) != len(active)
        or sorted(active) != sorted(replies)
    ):
        raise ValueError("Missing or duplicate tool result")
    return copy.deepcopy(list(pair))


class WindowBudget:
    """Plan at complete phase boundaries, never between a call and its result.

    The exact rendered new input competes with a reserved output and an
    allowance for the next sequence of tool calls. The latter is a heuristic,
    so the caller still checks the exact count before *each* model request.
    """

    def __init__(self, context, output):
        if any(type(k) is not int for k in (context, output)) or not 0 < output < context:
            raise ValueError("Reserve a positive output below the context limit")
        self.input_limit = context - output
        self._recent = deque(maxlen=8)
        self.output = output

    @property
    def reserve(self):
        # Include a 25% safety margin over the largest recent growth.
        peak = max(self._recent, default=0)
        return max(self.output, (5 * peak + 3) // 4)

    def observe(self, initial, peak):
        if (
            type(initial) is not int
            or type(peak) is not int
            or not 0 < initial <= peak <= self.input_limit
        ):
            raise ValueError("Expected completed prefill positions within this window")
        self._recent.append(peak - initial)

    def rotate(self, proposed):
        if type(proposed) is not int or proposed < 1:
            raise ValueError("Count the actual rendered prompt")
        return proposed + self.reserve > self.input_limit


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reference(name):
    if (
        not isinstance(name, str)
        or not REFERENCE.fullmatch(name)
        or any(part in {"", ".", ".."} for part in name.split("/"))
    ):
        raise ValueError("Expected a short relative file reference")
    return name


def identity(project, contract):
    if not isinstance(contract, str) or not contract.strip():
        raise ValueError("A caller-supplied contract is required")
    return digest((safe_name(project) + "\0" + contract).encode())


class ReadReceipts:
    """Client-side, phase-local evidence for a read-before-edit contract.

    Call delivered only for complete file bytes actually sent to the model,
    never for a file hash, excerpt or a tool in the same batch as the edit.
    Check missing against freshly read bytes inside the host's write lock.
    The host still owns authorization, atomic edits and all file access.
    Receipts deliberately do not survive a new context.
    """

    def __init__(self, paths):
        if not isinstance(paths, (list, tuple)) or not 1 <= len(paths) <= MAX_FILES:
            raise ValueError("Supply the phase's required inputs")
        self.paths = tuple(dict.fromkeys(reference(p) for p in paths))
        self.seen = {}

    def delivered(self, path, data):
        if path not in self.paths or not isinstance(data, bytes):
            raise ValueError("Expected a complete required input")
        self.seen[path] = digest(data)

    def missing(self, current):
        for path in self.paths:
            data = current.get(path)
            if not isinstance(data, bytes) or digest(data) != self.seen.get(path):
                self.seen.pop(path, None)
        return tuple(path for path in self.paths if path not in self.seen)


class Handoff:
    """A bounded file manifest and validation receipts for a client-controlled task.

    The contract is provided again on restore. The optional private file contains
    metadata, not the contract, model messages, file contents, or tool arguments.
    A changed input invalidates every check, conservatively. A restored manifest
    must be reconciled with live inputs before relying on its prior test results.
    """

    def __init__(self, project, contract):
        self.owner = identity(project, contract)
        self.contract = contract
        self.files = {}
        self.changed = set()
        self.checks = {}
        self.pending = set()
        self.cuts = 0

    def observe(self, path, data, *, edited=False):
        path = reference(path)
        if path not in self.files and len(self.files) >= MAX_FILES:
            raise ValueError("File manifest full. Close this task before adding new files")
        fingerprint = digest(data)
        if self.files.get(path) != fingerprint:
            self.checks.clear()
        self.files[path] = fingerprint
        self.pending.discard(path)
        if edited:
            self.changed.add(path)

    def invalidate(self, path):
        """Mark a watched input as absent or inaccessible. Never assume it is unchanged."""
        path = reference(path)
        if path not in self.files:
            raise ValueError("Unknown file")
        self.pending.add(path)
        self.checks.clear()

    def tested(self, name, passed):
        name = safe_name(name)
        if not self.files or self.pending or type(passed) is not bool:
            raise ValueError("Record the current inputs and a boolean test result first")
        if name not in self.checks and len(self.checks) >= MAX_CHECKS:
            raise ValueError("Check manifest full")
        self.checks[name] = passed

    def verified(self, name):
        return not self.pending and self.checks.get(name) is True

    def summary(self, *, inspect=()):
        """Deterministic data only. Include neither a free-form model summary nor log text."""

        def state(name):
            if name in self.pending:
                return "recheck"
            # A client hashing the workspace has no evidence that the model
            # ever saw the file. Never turn a fingerprint into a read receipt.
            return "previously_edited" if name in self.changed else "tracked"

        if not isinstance(inspect, (tuple, list)) or any(
            reference(path) not in self.files for path in inspect
        ):
            raise ValueError("Select required reads from the watched files")
        targets = tuple(dict.fromkeys(inspect))
        # A phase can select its own inputs without replaying the full file
        # inventory. Never hide unresolved paths, or tests failing elsewhere.
        visible = set(targets) | self.pending if targets else self.files
        status = {
            "files": {p: state(p) for p in sorted(visible)},
            "tests": {}
            if self.pending
            else {k: "pass" if v else "fail" for k, v in self.checks.items()},
        }
        if targets:
            status["read_before_editing"] = targets
            status["other_files_omitted"] = len(self.files) - len(visible)
        return (
            "Local client checkpoint. Earlier tool data is omitted. "
            "Re-read original files for details. Unlisted tests are unverified.\n"
            + json.dumps(status, sort_keys=True, separators=(",", ":"))
        )

    def begin(
        self,
        next_request,
        *,
        count=None,
        budget=None,
        last_exchange=None,
        inspect=(),
        single_request=False,
    ):
        """Explicit new phase. The client supplies the *current* task and every
        ongoing user condition in its contract. No automatic message deletion.
        """
        if not isinstance(next_request, str) or not next_request.strip():
            raise ValueError("Supply the next request")
        if type(single_request) is not bool:
            raise ValueError("Expected a boolean request layout flag")
        summary = self.summary(inspect=inspect)
        if single_request:
            # Only caller-authored text and compact, validated status fields.
            # Never elevate tool output to user text, even during a rescue.
            messages = [dict(role="user", content="\n\n".join((self.contract, summary, next_request)))]
        else:
            messages = [
                dict(role="user", content=self.contract),
                dict(role="assistant", content=summary),
                dict(role="user", content=next_request),
            ]
        if last_exchange is not None:
            messages.extend(complete_exchange(last_exchange))
        if count is not None or budget is not None:
            if not callable(count) or type(budget) is not int or budget < 1:
                raise ValueError("Supply count and a positive input budget together")
            n = count(messages)
            if type(n) is not int or not 0 < n <= budget:
                raise ValueError("The task contract and checkpoint exceed the input budget")
        self.cuts += 1
        return messages

    def write(self, directory):
        """Explicit opt-in to local persistence. File names and checks may be sensitive."""
        directory = private_dir(Path(directory))
        record = dict(
            schema=1,
            owner=self.owner,
            files=self.files,
            changed=sorted(self.changed),
            checks={} if self.pending else self.checks,
            cuts=self.cuts,
        )
        path = directory / (self.owner + ".json")
        if path.is_symlink():
            raise ValueError("Invalid checkpoint destination")
        if len(json.dumps(record, indent=2).encode()) > MAX_BYTES:
            raise ValueError("Checkpoint too large")
        save(path, record)
        return path

    @classmethod
    def restore(cls, directory, project, contract):
        work = cls(project, contract)
        path = private_dir(Path(directory)) / (work.owner + ".json")
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as f:
            import stat

            meta = os.fstat(f.fileno())
            if (
                not stat.S_ISREG(meta.st_mode)
                or meta.st_mode & 0o077
                or meta.st_uid != os.getuid()
                or meta.st_size > MAX_BYTES
            ):
                raise ValueError("Unsafe checkpoint")
            data = json.loads(f.read(MAX_BYTES + 1))
        if not isinstance(data, dict) or data.get("schema") != 1 or data.get("owner") != work.owner:
            raise ValueError("Wrong checkpoint")
        files, changed, checks, cuts = (data.get(k) for k in ("files", "changed", "checks", "cuts"))
        if (
            not isinstance(files, dict)
            or len(files) > MAX_FILES
            or not isinstance(changed, list)
            or len(changed) > MAX_FILES
            or not isinstance(checks, dict)
            or len(checks) > MAX_CHECKS
            or type(cuts) is not int
            or cuts < 0
        ):
            raise ValueError("Invalid checkpoint structure")
        if any(not isinstance(h, str) or not DIGEST.fullmatch(h) for h in files.values()):
            raise ValueError("Invalid input version")
        work.files = {reference(p): h for p, h in files.items()}
        work.pending = set(work.files)
        work.changed = {reference(p) for p in changed}
        if (
            not work.changed <= work.pending
            or any(type(v) is not bool for v in checks.values())
            or (checks and not files)
        ):
            raise ValueError("Inconsistent checkpoint")
        work.checks = {safe_name(k): v for k, v in checks.items()}
        work.cuts = cuts
        return work
