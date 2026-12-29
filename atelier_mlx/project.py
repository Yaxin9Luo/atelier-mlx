"""Explicit client-side checkpoints for a local working tree.

The server never invokes this module. The operator supplies the task file,
working set and any test receipts. The manifest does not authorize edits.
"""

from __future__ import annotations

import fcntl
import json
import os
import stat
from contextlib import ExitStack
from pathlib import Path

from .config import MIB, home, private_dir, safe_name
from .handoff import MAX_FILES, Handoff, digest, reference

MAX_FILE = 8 * MIB


def register(parser):
    commands = parser.add_subparsers(dest="action", required=True)
    save = commands.add_parser("save", help="Snapshot an explicit list of project inputs")
    show = commands.add_parser("check", help="Verify watched files before resuming")
    brief = commands.add_parser("brief", help="Verify all inputs and print a local continuation note")
    forget = commands.add_parser("forget", help="Delete this checkpoint only")
    for p in (save, show, brief, forget):
        p.add_argument("--root", type=Path, default=Path("."), help="project folder")
        p.add_argument("--session", required=True, help="short project or task label")
        p.add_argument("--task", required=True, help="relative path to an existing task document")
    for flag, desc in (
        ("watch", "file affecting this task, including tests and configuration"),
        ("edited", "file the caller edited (also watched)"),
        ("passed", "name of a test the caller already ran and passed"),
        ("failed", "name of a test the caller already ran and failed"),
    ):
        save.add_argument("--" + flag, action="append", default=[], help=desc + ", repeatable")
    save.add_argument("--replace", action="store_true", help="replace the entire previous manifest")
    brief.add_argument(
        "--inspect",
        action="append",
        default=[],
        help="Focus on this watched path, repeatable. All watched files are still verified.",
    )
    forget.add_argument("--yes", action="store_true", help="confirm removal of this manifest")


def read_input(root_fd, name):
    """No directory traversal, followed links, or unbounded reads."""
    parts = reference(name).split("/")
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    with ExitStack() as stack:
        parent = root_fd
        for part in parts[:-1]:
            parent = os.open(part, flags | os.O_DIRECTORY, dir_fd=parent)
            stack.callback(os.close, parent)
        f = stack.enter_context(os.fdopen(os.open(parts[-1], flags, dir_fd=parent), "rb"))
        meta = os.fstat(f.fileno())
        if not stat.S_ISREG(meta.st_mode) or meta.st_size > MAX_FILE:
            raise ValueError("Expected regular project files up to 8 MiB each")
        data = f.read(MAX_FILE + 1)
        after = os.fstat(f.fileno())
        if (
            len(data) != meta.st_size
            or after.st_size != meta.st_size
            or after.st_mtime_ns != meta.st_mtime_ns
            or after.st_ctime_ns != meta.st_ctime_ns
        ):
            raise ValueError("Project input changed while hashing")
        return data


def _save(args, folder, root_fd, work, exists):
    if exists and not args.replace:
        raise ValueError("Checkpoint already exists. Check it or supply --replace with the full list")
    watched = set(map(reference, args.watch))
    edited = set(map(reference, args.edited))
    if not (watched | edited) - {args.task} or args.task in edited:
        raise ValueError("Include at least one project file distinct from the task document")
    inputs = {args.task} | watched | edited
    if len(inputs) > MAX_FILES:
        raise ValueError("Too many checkpoint files")
    if set(args.passed) & set(args.failed):
        raise ValueError("One check cannot both pass and fail")
    for name in sorted(inputs):
        data = read_input(root_fd, name)
        if name == args.task and not data.strip():
            raise ValueError("The task document is empty")
        work.observe(name, data, edited=name in edited)
    for passed, names in ((True, args.passed), (False, args.failed)):
        for name in names:
            work.tested(name, passed)
    work.write(folder)
    return dict(saved=True, watched=len(inputs), reported_checks=len(work.checks))


def continuation(work, task, inspect=()):
    """Render only validated identifiers. Caller verifies every tracked input first."""
    if work.pending or task not in work.files:
        raise ValueError("Verify all project inputs before resuming")
    paths = [task, *inspect] if inspect else [task, *sorted(work.files)]
    return (
        f"First read {reference(task)} for the task and its constraints. "
        "Reopen the listed files before editing. Reported checks are prior observations, "
        "not fresh test runs. Verify the result after any changes.\n" + work.summary(inspect=paths)
    )


def _check(folder, project, task, root_fd, *, inspect=None):
    work = Handoff.restore(folder, project, task)
    if task not in work.files:
        raise ValueError("Task document missing from checkpoint")
    drift = []
    for name, expected in sorted(work.files.items()):
        try:
            data = read_input(root_fd, name)
        except (OSError, ValueError):
            work.invalidate(name)
            continue
        work.observe(name, data)
        if work.files[name] != expected:
            drift.append(name)
    # The on-disk manifest is a record of the prior observation. Never refresh
    # it just because somebody inspected it in a different working tree.
    if inspect is not None:
        if drift or work.pending:
            raise ValueError("Project inputs changed or became unavailable. Run handoff check first")
        return continuation(work, task, inspect)
    return dict(
        inputs_match=not drift and not work.pending,
        task=task,
        changed_since_save=drift,
        unavailable=sorted(work.pending),
        previously_edited=sorted(work.changed),
        watched=sorted(work.files),
        reported_checks={} if work.pending else work.checks,
    )


def run(args):
    root = args.root.resolve(strict=True)
    project = digest(os.fsencode(root) + b"\0" + safe_name(args.session).encode())
    task = reference(args.task)
    work = Handoff(project, task)
    folder = private_dir(private_dir(home()) / "handoffs")
    path = folder / (work.owner + ".json")
    with ExitStack() as stack:
        fds = []
        for directory in (root, folder):
            fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            stack.callback(os.close, fd)
            fds.append(fd)
        root_fd, lock = fds
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.is_symlink():
            raise ValueError("Unsafe checkpoint")
        if args.action == "save":
            result = _save(args, folder, root_fd, work, path.exists())
        elif args.action == "check":
            result = _check(folder, project, task, root_fd)
        elif args.action == "brief":
            result = _check(folder, project, task, root_fd, inspect=args.inspect)
        elif args.action == "forget" and args.yes:
            path.unlink()
            result = dict(forgotten=True)
        else:
            raise ValueError("Use --yes to forget a checkpoint")
    if args.action == "brief":
        print(result)
        return
    print(json.dumps(result, indent=2, sort_keys=True))
    if result.get("inputs_match") is False:
        raise ValueError("Re-read changed inputs and rerun checks before relying on the old results")
