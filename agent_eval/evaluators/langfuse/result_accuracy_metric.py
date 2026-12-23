"""
Langfuse evaluator for result accuracy evaluation.
The judging itself lives in core/result_accuracy.py and core/failure_modes.py.
"""

from pathlib import Path

from langfuse import Evaluation

from agent_eval.evaluators.core.efficiency import compute_efficiency
from agent_eval.evaluators.core.failure_modes import (
    FailureModeOutput,
    judge_failure_modes,
)
from agent_eval.evaluators.core.judge_model import JudgeModel
from agent_eval.evaluators.core.prompts.failure_modes import load_failure_modes
from agent_eval.evaluators.core.result_accuracy import (
    CriterionResult,
    compute_result_accuracy,
)
from agent_eval.tasks.loader import EvaluationCriteria


def _criteria_reason(results: list[CriterionResult]) -> str:
    lines = []
    for r in results:
        marker = "✓" if r.validated else "✗"
        short = r.criterion[:100].strip() + ("…" if len(r.criterion) > 100 else "")
        lines.append(f"[{marker}] {short}: {r.explanation}")
    return "\n".join(lines)


class ResultAccuracyMetric:
    __name__ = "result_accuracy"  # name of the evaluator span in Langfuse

    def __init__(self, judge_model_path: Path):
        self._judge_model = JudgeModel(judge_model_path)

    async def __call__(
        self,
        *,
        input: dict,
        output: dict | None,
        expected_output: dict | None = None,
        **_,
    ) -> list[Evaluation]:
        out = output or {}
        user_prompt = (input or {}).get("prompt", "")
        agent_answer = out.get("answer", "")
        actual_tool_calls: list[dict] = out.get("actual_tool_calls") or []
        latency_ms: float = float(out.get("latency_ms") or 0.0)
        token_usage: int = int(out.get("token_usage") or 0)

        exp = expected_output or {}
        raw_criteria = exp.get("evaluation_criteria", {})
        evaluation_criteria = EvaluationCriteria(
            minimal=raw_criteria.get("minimal") or [],
            optimal=raw_criteria.get("optimal") or [],
        )
        raw_chain = exp.get("action_chain") or {}
        required_actions_minimal: list[dict] = (raw_chain.get("minimal") or {}).get(
            "required_actions"
        ) or []
        required_actions_optimal: list[dict] = (raw_chain.get("optimal") or {}).get(
            "required_actions"
        ) or []

        failure_modes_active = bool(load_failure_modes())

        result = await compute_result_accuracy(
            model=self._judge_model,
            user_prompt=user_prompt,
            agent_answer=agent_answer,
            evaluation_criteria=evaluation_criteria,
        )
        seen: set[str] = set()
        failed: list[CriterionResult] = []
        for r in result.results_minimal + result.results_optimal:
            if not r.validated and r.criterion not in seen:
                seen.add(r.criterion)
                failed.append(r)

        fm_output: FailureModeOutput = FailureModeOutput()
        if failure_modes_active:
            fm_output = await judge_failure_modes(
                model=self._judge_model,
                user_prompt=user_prompt,
                agent_answer=agent_answer,
                failed_criteria=failed,
                actual_tool_calls=actual_tool_calls,
                required_actions_minimal=required_actions_minimal,
                required_actions_optimal=required_actions_optimal,
            )

        eff = compute_efficiency(
            latency_ms=latency_ms,
            token_usage=token_usage,
            result_accuracy_minimal=result.result_accuracy_minimal,
            result_accuracy_optimal=result.result_accuracy_optimal,
        )

        scores = [
            Evaluation(
                name="result_accuracy_minimal",
                value=result.result_accuracy_minimal,
                comment=_criteria_reason(result.results_minimal),
            ),
            Evaluation(
                name="result_accuracy_optimal",
                value=result.result_accuracy_optimal,
                comment=_criteria_reason(result.results_optimal),
            ),
            Evaluation(
                name="total_validated_criteria_minimal",
                value=float(result.total_validated_minimal),
            ),
            Evaluation(
                name="total_validated_criteria_optimal",
                value=float(result.total_validated_optimal),
            ),
            Evaluation(
                name="total_criteria_minimal",
                value=float(result.total_criteria_minimal),
            ),
            Evaluation(
                name="total_criteria_optimal",
                value=float(result.total_criteria_optimal),
            ),
            Evaluation(name="latency_ms", value=eff.latency_ms),
            Evaluation(name="token_usage", value=float(eff.token_usage)),
            Evaluation(
                name="token_efficiency_minimal", value=eff.token_efficiency_minimal
            ),
            Evaluation(
                name="token_efficiency_optimal", value=eff.token_efficiency_optimal
            ),
            Evaluation(
                name="time_efficiency_minimal", value=eff.time_efficiency_minimal
            ),
            Evaluation(
                name="time_efficiency_optimal", value=eff.time_efficiency_optimal
            ),
        ]

        for mode_name, mode_score in fm_output.scores.items():
            scores.append(
                Evaluation(
                    name=mode_name,
                    value=float(mode_score),
                    comment=fm_output.explanations.get(mode_name) or None,
                )
            )

        return scores
