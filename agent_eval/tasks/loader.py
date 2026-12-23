from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

# ── Data model ────────────────────────────────────────────────────────────────


@dataclass
class RequiredActionArg:
    name: str
    strict_value: Any = None
    criteria: str | None = None


@dataclass
class RequiredAction:
    name: str
    args: list[RequiredActionArg] = field(default_factory=list)


@dataclass
class ActionChainLevel:
    chain: str
    required_actions: list[RequiredAction] = field(default_factory=list)


@dataclass
class ActionChain:
    minimal: ActionChainLevel
    optimal: ActionChainLevel  # always minimal + optimal combined


@dataclass
class EvaluationCriteria:
    minimal: list[str]
    optimal: list[str]  # always minimal + optimal combined


@dataclass
class ResourceCheck:
    fn: str
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class Resource:
    type: str
    id: str
    dataset_id: str | None
    checks: list[ResourceCheck] = field(default_factory=list)


@dataclass
class TaskMeta:
    status: str
    source: str


@dataclass
class Task:
    task_id: str
    task_name: str
    meta: TaskMeta
    prompt: str
    evaluation_criteria: EvaluationCriteria
    action_chain: ActionChain
    resources: list[Resource] = field(default_factory=list)


# ── Parsers ───────────────────────────────────────────────────────────────────


def _parse_required_action_arg(raw: dict) -> RequiredActionArg:
    return RequiredActionArg(
        name=raw.get("name") or "",
        strict_value=raw.get("strict_value"),
        criteria=raw.get("criteria"),
    )


def _parse_required_action(raw: dict) -> RequiredAction:
    args = [_parse_required_action_arg(a) for a in (raw.get("args") or [])]
    return RequiredAction(name=raw["name"], args=args)


def _parse_action_chain_level(
    raw: dict | None, extra_actions: list[RequiredAction] | None = None
) -> ActionChainLevel:
    if raw is None:
        return ActionChainLevel(chain="", required_actions=list(extra_actions or []))
    actions = [_parse_required_action(t) for t in (raw.get("required_actions") or [])]
    if extra_actions:
        actions = list(extra_actions) + actions
    return ActionChainLevel(
        chain=raw.get("chain") or "",
        required_actions=actions,
    )


def _build_action_chain(raw: dict) -> ActionChain:
    """Build ActionChain from a plain action_chain dict."""
    minimal_level = _parse_action_chain_level(raw.get("minimal"))
    raw_optimal = raw.get("optimal")
    if raw_optimal and (
        raw_optimal.get("required_actions") or raw_optimal.get("chain")
    ):
        # optimal = minimal actions + optimal additional actions
        optimal_level = _parse_action_chain_level(
            raw_optimal, extra_actions=minimal_level.required_actions
        )
    else:
        # no optimal block → optimal equals minimal
        optimal_level = ActionChainLevel(
            chain=minimal_level.chain,
            required_actions=list(minimal_level.required_actions),
        )
    return ActionChain(minimal=minimal_level, optimal=optimal_level)


def _build_evaluation_criteria(raw: dict | None) -> EvaluationCriteria:
    raw = raw or {}
    minimal = [c["criteria"] for c in (raw.get("minimal") or []) if c.get("criteria")]
    optimal_extra = [
        c["criteria"] for c in (raw.get("optimal") or []) if c.get("criteria")
    ]
    if optimal_extra:
        optimal = minimal + optimal_extra
    else:
        # no optimal criteria → optimal equals minimal
        optimal = list(minimal)
    return EvaluationCriteria(minimal=minimal, optimal=optimal)


def _parse_resource_check(raw: dict) -> ResourceCheck:
    return ResourceCheck(fn=raw["fn"], params=raw.get("params") or {})


def _parse_resource(raw: dict) -> Resource:
    checks = [_parse_resource_check(c) for c in (raw.get("checks") or [])]
    return Resource(
        type=raw["type"],
        id=str(raw["id"]),
        dataset_id=raw.get("dataset_id"),
        checks=checks,
    )


def _parse_task_meta(raw: dict) -> TaskMeta:
    return TaskMeta(
        status=raw.get("status", "draft"),
        source=raw.get("source", ""),
    )


# ── Public API ────────────────────────────────────────────────────────────────


def load_task(path: Path) -> Task:
    """Load and parse a single task YAML file into a Task object."""
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    return Task(
        task_id=str(raw["task_id"]),
        task_name=str(raw.get("task_name", "")),
        meta=_parse_task_meta(raw.get("meta") or {}),
        prompt=str(raw.get("prompt") or "").strip(),
        evaluation_criteria=_build_evaluation_criteria(raw.get("evaluation_criteria")),
        action_chain=_build_action_chain(raw.get("action_chain") or {}),
        resources=[_parse_resource(r) for r in (raw.get("resources") or [])],
    )


def load_all_tasks(tasks_dir: Path, status_filter: str = "active") -> list[Task]:
    """
    Load all task_*.yml files from tasks_dir, filtered by meta.status.
    Skips example_task_0000.yml and any file not matching task_*.yml.
    """
    paths = sorted(tasks_dir.glob("task_*.yml"))
    tasks = []
    for path in paths:
        task = load_task(path)
        if task.meta.status == status_filter:
            tasks.append(task)
    return tasks


def langfuse_item_id(task: Task) -> str:
    """Stable dataset item id: Langfuse versions the item's content under this id."""
    return f"datagouv-{task.task_id}"


def task_to_langfuse_item(task: Task) -> dict:
    """Convert a Task into the arguments of Langfuse's `create_dataset_item`."""

    def action_chain_level_to_dict(level: ActionChainLevel) -> dict:
        return {
            "chain": level.chain,
            "required_actions": [
                {
                    "name": a.name,
                    "args": [
                        {
                            "name": arg.name,
                            "strict_value": arg.strict_value,
                            "criteria": arg.criteria,
                        }
                        for arg in a.args
                    ],
                }
                for a in level.required_actions
            ],
        }

    return {
        "id": langfuse_item_id(task),
        "input": {
            "prompt": task.prompt,
            "task_id": task.task_id,
        },
        "expected_output": {
            "evaluation_criteria": {
                "minimal": task.evaluation_criteria.minimal,
                "optimal": task.evaluation_criteria.optimal,
            },
            "action_chain": {
                "minimal": action_chain_level_to_dict(task.action_chain.minimal),
                "optimal": action_chain_level_to_dict(task.action_chain.optimal),
            },
        },
        "metadata": {
            "task_name": task.task_name,
            "source": task.meta.source,
        },
    }
