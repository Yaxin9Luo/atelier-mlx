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
