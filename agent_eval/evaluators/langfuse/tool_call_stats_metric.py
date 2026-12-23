"""
Langfuse evaluator for literal tool-call statistics.

Tracks the agent's actual tool calls (pydantic-ai ToolCallParts) — distinct from the
semantic actions they map to. `total_tool_calls` is the tool-call efficiency signal:
the same task done in fewer literal calls is cheaper. Deterministic, no LLM.
"""

from langfuse import Evaluation


class ToolCallStatsMetric:
    __name__ = "tool_call_stats"  # name of the evaluator span in Langfuse

    async def __call__(
        self,
        *,
        input: dict,
        output: dict | None,
        expected_output: dict | None = None,
        **_,
    ) -> list[Evaluation]:
        actual_tool_calls = (output or {}).get("actual_tool_calls") or []
        return [
            Evaluation(
                name="total_tool_calls",
                value=float(len(actual_tool_calls)),
            ),
        ]
