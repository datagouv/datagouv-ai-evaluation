"""
CLI entry point for running evaluations.

Usage:
    python -m agent_eval.experiment.run_experiments [OPTIONS]

Options:
    --evaluation-type TYPE   Run only this evaluation type (default: all)
    --dry-run                Build configs and validate tasks without running agents
    --no-validate            Skip resource pre-flight validation
    --skip-invalid           Leave out tasks that fail validation instead of stopping
    --nb-samples N           Limit number of tasks (for smoke tests)
"""

import argparse
import asyncio
import logging
import sys
from pathlib import Path

from dotenv import load_dotenv
from langfuse import Langfuse
from langfuse.api import DatasetItem, DatasetStatus

from agent_eval.benchmark.loader import build_run_configurations
from agent_eval.evaluators.langfuse.action_metric import ActionMetric
from agent_eval.evaluators.langfuse.experiment_metrics import compute_experiment_metrics
from agent_eval.evaluators.langfuse.result_accuracy_metric import ResultAccuracyMetric
from agent_eval.evaluators.langfuse.tool_call_stats_metric import ToolCallStatsMetric
from agent_eval.experiment.agent.code import ensure_docker_image
from agent_eval.experiment.run_config import build_all_run_configs
from agent_eval.experiment.task import make_task
from agent_eval.experiment.tracing import langfuse_client
from agent_eval.tasks.loader import (
    Task,
    langfuse_item_id,
    load_all_tasks,
    task_to_langfuse_item,
)
from agent_eval.tasks.resource_validator import (
    blocking_errors,
    raise_on_errors,
    validate_all_tasks,
)

BENCHMARK_DIR = Path(__file__).parents[1] / "benchmark" / "config"
TASKS_DIR = Path(__file__).parents[1] / "tasks" / "config"
JUDGE_MODEL_PATH = (
    Path(__file__).parents[1] / "evaluators" / "core" / "config" / "judge_model.yml"
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


# ── Metric builder ────────────────────────────────────────────────────────────


def get_scoring_metrics(metrics: list[str], judge_model_path: Path) -> list:
    selected = []
    selected.append(
        ResultAccuracyMetric(judge_model_path=judge_model_path)
    )  # includes efficiency + failure modes
    selected.append(ToolCallStatsMetric())  # literal tool-call efficiency tracking
    if "action_usage" in metrics:
        # ActionMetric runs the mapper once and emits usage + params + trajectory.
        selected.append(ActionMetric(judge_model_path=judge_model_path))
    return selected


# ── Langfuse dataset ──────────────────────────────────────────────────────────

DATASET_NAME = "datagouv_tasks"


def _is_up_to_date(existing: DatasetItem, wanted: dict) -> bool:
    return existing.status == DatasetStatus.ACTIVE and all(
        getattr(existing, key) == wanted[key]
        for key in ("input", "expected_output", "metadata")
    )


def sync_dataset(langfuse: Langfuse, tasks: list[Task]) -> list[DatasetItem]:
    """Bring the Langfuse dataset in line with the active tasks and return their items.

    Items keep the same id for the life of a task. Each write creates a new version of
    the item in Langfuse, so only new or changed items are written. Items whose task
    is no longer active are archived, which keeps their past results.
    """
    # Upserts by name: a no-op when the dataset already exists.
    langfuse.create_dataset(
        name=DATASET_NAME, description="data.gouv.fr agent evaluation tasks"
    )
    existing = {item.id: item for item in langfuse.get_dataset(DATASET_NAME).items}
    wanted = {langfuse_item_id(task): task_to_langfuse_item(task) for task in tasks}

    to_write = [
        item
        for item_id, item in wanted.items()
        if item_id not in existing or not _is_up_to_date(existing[item_id], item)
    ]
    to_archive = [
        item
        for item_id, item in existing.items()
        if item_id not in wanted and item.status == DatasetStatus.ACTIVE
    ]
    for item in to_write:
        langfuse.create_dataset_item(
            dataset_name=DATASET_NAME, status=DatasetStatus.ACTIVE, **item
        )
    for item in to_archive:
        langfuse.create_dataset_item(
            dataset_name=DATASET_NAME,
            id=item.id,
            input=item.input,
            expected_output=item.expected_output,
            metadata=item.metadata,
            status=DatasetStatus.ARCHIVED,
        )
    logger.info(
        "Dataset %s: %d item(s) written, %d archived, %d unchanged",
        DATASET_NAME,
        len(to_write),
        len(to_archive),
        len(wanted) - len(to_write),
    )

    if to_write or to_archive:
        existing = {item.id: item for item in langfuse.get_dataset(DATASET_NAME).items}
    return [existing[item_id] for item_id in wanted]


# ── Experiment name ───────────────────────────────────────────────────────────


def experiment_name(run_config: dict) -> str:
    evaluation_type = run_config["evaluation_type"]
    model = run_config.get("model", {}).get("name")
    caps = "+".join(run_config.get("capabilities") or []) or "none"
    mcp_version = run_config.get("mcp_version")
    sp = run_config.get("system_prompt_name", "default")
    parts = ["datagouv", evaluation_type, model, caps]
    if mcp_version:
        parts.append(mcp_version)
    parts.append(sp)
    return "-".join(parts)


def experiment_metadata(run_config: dict) -> dict:
    """Configuration shown on the experiment, to filter and compare runs.

    Keep it small: the SDK drops all of it when its JSON exceeds 200 characters.
    Anything longer belongs in `experiment_description`.
    """
    return {
        "type": run_config["evaluation_type"],
        "model": run_config["model"]["name"],
        "mcp": run_config.get("mcp_version"),
        "prompt": run_config["system_prompt_name"],
        "caps": "+".join(run_config.get("capabilities") or []) or "none",
    }


def experiment_description(run_config: dict) -> str:
    model = run_config["model"]
    return " | ".join(
        [
            f"provider: {model.get('provider')}",
            f"MCP server: {run_config.get('mcp_server_url') or 'none'}",
            f"metrics: {', '.join(run_config['metrics'])}",
        ]
    )


# ── Validation logging ────────────────────────────────────────────────────────


def _log_validation_summary(results: dict) -> None:
    for task_id, task_results in results.items():
        for r in task_results:
            level = logging.WARNING if r.severity == "error" else logging.INFO
            logger.log(
                level,
                "[Validation] %s | %s %s | %s: %s",
                task_id,
                r.resource_type,
                r.resource_id,
                r.check_fn,
                r.message,
            )


def select_tasks(
    tasks: list[Task],
    *,
    validate: bool = True,
    skip_invalid: bool = False,
    nb_samples: int | None = None,
) -> list[Task]:
    """Return the tasks to evaluate, exiting if a task fails resource validation.

    With `skip_invalid`, all tasks are validated and the failing ones left out before
    sampling, so `nb_samples` counts valid tasks only.
    """
    if validate:
        to_validate = tasks if skip_invalid else tasks[:nb_samples]
        logger.info("Running resource validation on %d task(s)…", len(to_validate))
        results = asyncio.run(validate_all_tasks(to_validate))
        _log_validation_summary(results)
        if skip_invalid:
            invalid = {task_id for task_id, _ in blocking_errors(results)}
            tasks = [t for t in tasks if t.task_id not in invalid]
            if invalid:
                logger.warning("Skipping invalid task(s): %s", sorted(invalid))
            if not tasks:
                logger.error("No task passed resource validation. Exiting.")
                sys.exit(1)
        else:
            raise_on_errors(results)  # sys.exit(1) on any mismatch
            logger.info("Resource validation passed.")
    selected = tasks[:nb_samples]
    logger.info("Selected task(s): %s", [t.task_id for t in selected])
    return selected


# ── Main ──────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Run datagouv-ai evaluations")
    parser.add_argument(
        "--evaluation-type",
        default=None,
        help="Run only this evaluation type. Omit to run all.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Build configs and validate tasks, but do not run agents.",
    )
    validation = parser.add_mutually_exclusive_group()
    validation.add_argument(
        "--no-validate",
        action="store_true",
        help="Skip resource pre-flight validation.",
    )
    validation.add_argument(
        "--skip-invalid",
        action="store_true",
        help="Leave out tasks that fail validation instead of stopping the run.",
    )
    parser.add_argument(
        "--nb-samples",
        type=int,
        default=None,
        help="Limit number of dataset items per experiment (smoke test).",
    )
    args = parser.parse_args()

    load_dotenv(override=True)

    # ── Load active tasks ─────────────────────────────────────────────────────
    tasks = load_all_tasks(TASKS_DIR)
    logger.info("Loaded %d active tasks", len(tasks))

    if not tasks:
        logger.error("No active tasks found in %s. Exiting.", TASKS_DIR)
        sys.exit(1)

    # ── Resource validation ───────────────────────────────────────────────────
    selected = select_tasks(
        tasks,
        validate=not args.no_validate,
        skip_invalid=args.skip_invalid,
        nb_samples=args.nb_samples,
    )

    # ── Build run configurations ──────────────────────────────────────────────
    run_configs_raw = build_run_configurations(BENCHMARK_DIR, args.evaluation_type)
    if not run_configs_raw:
        logger.error("No run configurations produced. Check benchmark YAMLs.")
        sys.exit(1)
    active_models = sorted({rc.model["name"] for rc in run_configs_raw})
    active_versions = sorted(
        {rc.mcp_version for rc in run_configs_raw if rc.mcp_version}
    )
    active_prompts = sorted({rc.system_prompt_name for rc in run_configs_raw})
    logger.info("Active models: %s", active_models)
    logger.info("Active MCP versions: %s", active_versions)
    logger.info("Active system prompts: %s", active_prompts)
    logger.info("Building %d run configurations…", len(run_configs_raw))
    run_configs = asyncio.run(build_all_run_configs(run_configs_raw))

    # ── Docker image pre-flight ───────────────────────────────────────────────
    if any("code" in (rc.get("capabilities") or []) for rc in run_configs):
        has_datagouv_cli = any(
            "datagouv-cli" in (rc.get("capabilities") or []) for rc in run_configs
        )
        ensure_docker_image(has_datagouv_cli=has_datagouv_cli)

    if args.dry_run:
        for rc in run_configs:
            logger.info("[DRY RUN] Would run: %s", experiment_name(rc))
        logger.info("[DRY RUN] Done — no agents were run.")
        return

    # ── Run evaluations ───────────────────────────────────────────────────────
    try:
        langfuse = langfuse_client()
    except RuntimeError as exc:
        logger.error("%s", exc)
        sys.exit(1)
    # Sync every active task, not just the selected ones: the others would be archived.
    selected_ids = {langfuse_item_id(task) for task in selected}
    items = [i for i in sync_dataset(langfuse, tasks) if i.id in selected_ids]

    for run_config in run_configs:
        exp_name = experiment_name(run_config)
        logger.info("Starting experiment: %s", exp_name)

        scoring_metrics = get_scoring_metrics(run_config["metrics"], JUDGE_MODEL_PATH)

        result = langfuse.run_experiment(
            # No run_name: the SDK appends a timestamp to the name. Reusing a run name
            # would merge this run into the previous experiment of the same name.
            name=exp_name,
            description=experiment_description(run_config),
            data=items,
            task=make_task(run_config, langfuse),
            evaluators=scoring_metrics,
            run_evaluators=[compute_experiment_metrics],
            max_concurrency=1,
            metadata=experiment_metadata(run_config),
        )

        logger.info("Experiment complete: %s", result.run_name)
        logger.info("Results: %s", result.experiment_url)
        if len(result.item_results) < len(items):
            logger.warning(
                "%d of %d item(s) failed and are missing from the averages",
                len(items) - len(result.item_results),
                len(items),
            )

    langfuse.shutdown()


if __name__ == "__main__":
    main()
