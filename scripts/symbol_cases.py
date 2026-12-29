"""Unlabelled facts in the middle of a tool result, independent of project data."""

from __future__ import annotations

from dataclasses import dataclass

if __package__:
    from .check_context import trace
else:
    from check_context import trace


@dataclass(frozen=True)
class Setting:
    name: str
    field: str
    binding: str
    exact: str
    stale: str
    chinese: bool = False

    def messages(self, turn):
        messages = trace(turn)
        messages[0]["content"] = (
            f"请查阅构建日志，记住第一份日志里 {self.field} 的最后取值。"
            if self.chinese
            else f"Inspect build logs. Remember the last value of {self.field} in the first log."
        )
        result = messages[2]["content"][0]
        lines = result["content"].splitlines()
        lines[13], lines[32] = self.stale, self.binding
        result["content"] = "\n".join(lines)
        messages[-1]["content"] = (
            f"第一份日志中 {self.field} 的最终值是多少？只返回数字。不要使用工具或解释。"
            if self.chinese
            else f"Return only the digits of the final value of {self.field} in the FIRST log. "
            "No explanations or tool calls."
        )
        return messages


SETTINGS = (
    Setting("python", "warm start delay", "warm_start_delay = 397", "397", "warm_start_delay = 259"),
    Setting("json", "trace limit", '{"traceLimit": 681}', "681", '{"traceLimitMs": 730}'),
    Setting("yaml", "`api.timeout_ms`", "api.timeout_ms: 401", "401", "db.timeout_ms: 820"),
    Setting("cn", "`batchQuota`", "const batchQuota = 806", "806", "const batchQuota = 109", True),
    Setting("cli", "`flush-size`", "--flush-size=327", "327", "--flush-size=127"),
    Setting("call", "`setLimit`", "setLimit(540)", "540", "setLimiter(901)", True),
    # This sentence has no binding. A lexical extractor should not claim coverage.
    Setting("prose", "sample count", "The sample count is 428.", "428", "samples_cached: 165"),
    # Already preserved by the normal test/decision excerpt.
    Setting("marked", "`retryNum`", "DECISION: retryNum = 319", "319", "retryNum = 829"),
)


class SourceLine(Setting):
    """Unlabelled, line-numbered source in the first of eight tool receipts."""

    def messages(self, turn):
        messages = trace(turn)
        path, line = self.field.split(":")
        messages[0]["content"] = (
            f"读完这些文件和构建日志。记住 {self.field} 这一行的数值。"
            if self.chinese
            else f"Inspect the file and build logs. Remember the value on {self.field}."
        )
        call = messages[1]["content"][0]
        call.update(name="Read", input=dict(file_path="/project/" + path))
        lines = [f"# project component {i:03} has no local changes" for i in range(1, 61)]
        lines[int(line) - 1] = self.binding
        lines[-2] = self.stale
        messages[2]["content"][0]["content"] = "\n".join(
            f"{i:6}\t{row}" for i, row in enumerate(lines, 1)
        )
        messages[-1]["content"] = (
            f"{self.field} 这一行的数值是多少？只回复数字，不要解释，不调用工具。"
            if self.chinese
            else f"Return just the numeric value on {self.field}. No words or tool calls."
        )
        return messages


LOCATIONS = (
    SourceLine("python-line", "pkg/stream.py:24", "budget = 381", "381", "backup = 625"),
    SourceLine("js-line", "src/index.js:38", "const maximum = 714", "714", "const fallback = 920", True),
    SourceLine("env-line", "config/build.env:17", "CAPACITY=549", "549", "TEST_CAP=834", True),
    SourceLine("yaml-line", "ci/runner.yml:46", "workers: 276", "276", "jobs: 813"),
)
