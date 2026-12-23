"""Offline tests for the Langfuse integration (no Langfuse server, no LLM judge)."""

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from langfuse import Evaluation
from langfuse.api import DatasetStatus

from agent_eval.evaluators.core.action_mapper import ActionMapperOutput
from agent_eval.evaluators.core.action_params import ActionParamsOutput
from agent_eval.evaluators.core.failure_modes import FailureModeOutput
from agent_eval.evaluators.core.result_accuracy import (
    CriterionResult,
    ResultAccuracyOutput,
)
from agent_eval.evaluators.core.trajectory import TrajectoryOutput
from agent_eval.evaluators.langfuse import action_metric, result_accuracy_metric
from agent_eval.evaluators.langfuse.experiment_metrics import (
    _AVG_METRICS,
    _TOTAL_METRICS,
    compute_experiment_metrics,
)
from agent_eval.evaluators.langfuse.tool_call_stats_metric import ToolCallStatsMetric
from agent_eval.experiment import run_experiments
from agent_eval.experiment import task as task_module
from agent_eval.experiment.agent.builder import CapabilityUnavailableError
from agent_eval.experiment.run_experiments import (
    experiment_metadata,
    select_tasks,
    sync_dataset,
)
from agent_eval.experiment.tracing import langfuse_client
from agent_eval.tasks.loader import load_all_tasks, task_to_langfuse_item
from agent_eval.tasks.resource_validator import ValidationResult

TASKS = load_all_tasks(Path(__file__).parents[1] / "agent_eval" / "tasks" / "config")


class FakeLangfuse:
    """In-memory dataset with Langfuse's upsert-by-id behaviour."""

    def __init__(self):
        self.items = {}
        self.writes = []
        self.span_updates = []

    def create_dataset(self, **_):
        pass

    def get_dataset(self, _name):
        return SimpleNamespace(items=list(self.items.values()))

    def create_dataset_item(self, *, dataset_name, **item):
        self.writes.append(item["id"])
        self.items[item["id"]] = SimpleNamespace(**item)

    def update_current_span(self, **kwargs):
        self.span_updates.append(kwargs)


# ── Dataset ───────────────────────────────────────────────────────────────────


def test_items_are_json_with_unique_ids():
    items = [task_to_langfuse_item(t) for t in TASKS]
    assert len({i["id"] for i in items}) == len(TASKS) > 1
    for item in items:
        # What comes back from the API must equal what was sent, or every run would
        # rewrite the dataset.
        assert json.loads(json.dumps(item)) == item


def test_sync_writes_only_what_changed():
    client = FakeLangfuse()
    assert [i.input["task_id"] for i in sync_dataset(client, TASKS)] == [
        t.task_id for t in TASKS
    ]
    assert len(client.writes) == len(TASKS)

    client.writes.clear()
    sync_dataset(client, TASKS)
    assert client.writes == []

    changed_id = task_to_langfuse_item(TASKS[0])["id"]
    client.items[changed_id].input = {"prompt": "old", "task_id": TASKS[0].task_id}
    sync_dataset(client, TASKS)
    assert client.writes == [changed_id]


def test_sync_archives_then_restores():
    client = FakeLangfuse()
    sync_dataset(client, TASKS)
    client.writes.clear()
    removed_id = task_to_langfuse_item(TASKS[0])["id"]

    assert len(sync_dataset(client, TASKS[1:])) == len(TASKS) - 1
    assert client.writes == [removed_id]
    assert client.items[removed_id].status == DatasetStatus.ARCHIVED

    client.writes.clear()
    sync_dataset(client, TASKS[1:])
    assert client.writes == []

    sync_dataset(client, TASKS)
    assert client.items[removed_id].status == DatasetStatus.ACTIVE


# ── Evaluators ────────────────────────────────────────────────────────────────


def _async_return(value):
    async def stub(*args, **kwargs):
        return value

    return stub


def _run_evaluators(monkeypatch, output) -> list[Evaluation]:
    for module in (result_accuracy_metric, action_metric):
        monkeypatch.setattr(module, "JudgeModel", lambda path: None)
    accuracy = ResultAccuracyOutput(
        results_minimal=[CriterionResult("c1", True, "ok")],
        results_optimal=[CriterionResult("c2", False, "missing")],
        total_criteria_minimal=1,
        total_criteria_optimal=1,
        total_validated_minimal=1,
        total_validated_optimal=0,
        result_accuracy_minimal=1.0,
        result_accuracy_optimal=0.0,
    )
    monkeypatch.setattr(
        result_accuracy_metric, "compute_result_accuracy", _async_return(accuracy)
    )
    monkeypatch.setattr(
        result_accuracy_metric,
        "judge_failure_modes",
        _async_return(FailureModeOutput({"HALLUCINATION": 1}, {"HALLUCINATION": "x"})),
    )
    monkeypatch.setattr(
        action_metric, "map_action_calls", _async_return(ActionMapperOutput())
    )
    monkeypatch.setattr(
        action_metric, "judge_action_params", _async_return(ActionParamsOutput())
    )
    monkeypatch.setattr(
        action_metric,
        "compute_trajectory_adherence",
        _async_return(TrajectoryOutput(1.0, 0.5, "", "")),
    )
    item = task_to_langfuse_item(TASKS[0])

    async def run():
        evaluations = []
        for metric in (
            result_accuracy_metric.ResultAccuracyMetric(Path()),
            ToolCallStatsMetric(),
            action_metric.ActionMetric(Path()),
        ):
            evaluations += await metric(
                input=item["input"],
                output=output,
                expected_output=item["expected_output"],
                metadata=item["metadata"],
            )
        return evaluations

    return asyncio.run(run())


@pytest.mark.parametrize("output", [{"answer": "a", "actual_tool_calls": []}, None])
def test_evaluators_emit_every_aggregated_score(monkeypatch, output):
    evaluations = _run_evaluators(monkeypatch, output)
    names = [e.name for e in evaluations]
    assert len(names) == len(set(names))
    assert set(names) == _TOTAL_METRICS | _AVG_METRICS | {"HALLUCINATION"}


def test_experiment_aggregation():
    results = [
        SimpleNamespace(
            evaluations=[
                Evaluation(name="token_usage", value=tokens),
                Evaluation(name="total_tool_calls", value=2.0),
                Evaluation(name="result_accuracy_minimal", value=accuracy),
                Evaluation(name="HALLUCINATION", value=1.0),
            ]
        )
        for tokens, accuracy in ((100, 1.0), (300, 0.5))
    ]
    scores = {e.name: e.value for e in compute_experiment_metrics(item_results=results)}
    assert scores == {
        "total_token_usage": 400,
        "total_tool_calls": 4,
        "avg_result_accuracy_minimal": 0.75,
        "failure_HALLUCINATION": 2,
    }
    assert compute_experiment_metrics(item_results=[]) == []


# ── Task and runner ───────────────────────────────────────────────────────────


def test_task_skips_unavailable_capability(monkeypatch):
    async def unavailable(_):
        raise CapabilityUnavailableError("no docker")

    monkeypatch.setattr(task_module, "run_agent", unavailable)
    client = FakeLangfuse()
    item = SimpleNamespace(input={"prompt": "q"})
    assert asyncio.run(task_module.make_task({}, client)(item=item)) is None
    assert client.span_updates[0]["metadata"]["skip_reason"] == "no docker"


def test_task_returns_empty_answer_after_retries(monkeypatch):
    calls = []

    async def failing(_):
        calls.append(1)
        raise ValueError("boom")

    monkeypatch.setattr(task_module, "run_agent", failing)
    monkeypatch.setattr(task_module, "_RETRY_BACKOFF", [0])
    item = SimpleNamespace(input={"prompt": "q"})
    output = asyncio.run(task_module.make_task({}, FakeLangfuse())(item=item))
    assert output["answer"] == ""
    assert len(calls) == task_module._MAX_RETRIES


def test_skip_invalid_samples_among_valid_tasks(monkeypatch):
    async def second_task_fails(tasks):
        return {
            t.task_id: [
                ValidationResult(
                    "r", "dataset", "check", ok, "", "info" if ok else "error"
                )
            ]
            for t in tasks
            for ok in [t.task_id != TASKS[1].task_id]
        }

    monkeypatch.setattr(run_experiments, "validate_all_tasks", second_task_fails)
    selected = select_tasks(TASKS, skip_invalid=True, nb_samples=3)
    assert selected == [TASKS[0], TASKS[2], TASKS[3]]

    with pytest.raises(SystemExit):
        select_tasks(TASKS, nb_samples=3)


def test_experiment_metadata_fits_the_sdk_limit():
    metadata = experiment_metadata(
        {
            "evaluation_type": "mcp_capabilities_benchmark",
            "model": {"name": "mistralai/Mistral-Small-3.2-24B-Instruct-2506"},
            "mcp_version": "0.2.24",
            "system_prompt_name": "data_gouv_context",
            "capabilities": ["mcp", "web_search", "code", "datagouv-cli", "skills"],
        }
    )
    assert len(json.dumps(metadata)) <= 200


def test_client_requires_every_setting(monkeypatch):
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk")
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    with pytest.raises(RuntimeError, match="LANGFUSE_BASE_URL"):
        langfuse_client()
