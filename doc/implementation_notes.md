# Implementation Notes

Decisions, dead ends, and things to remember so we don't re-litigate them.

---

## Evaluation platform: Langfuse (previously Opik)

The project ran on Opik until December 2026, then moved to Langfuse v4 (server), with the Python SDK v5: the two are versioned separately. Past Opik results were not migrated. The comparison below is the original one, which led to choosing Opik.

<!-- TODO: say why the "UI dense/complex" blocker recorded below no longer decides the choice. -->

### What we needed

1. **Experiment-level aggregated metrics** — averages, F1s, totals across a full dataset, not just per-task scores. This is the core of "is config A better than config B?".
2. **Self-hosted, open-source UI** — no per-seat cloud cap, no data leaving the org.
3. **An intuitive UI for non-GenAI-specialists** — the team includes a variety of profiles who need to read results without an evaluation-engineering learning curve.
4. **OpenAI-compatible model setup** — we already use Mistral, OpenAI, and Albert (Etalab) through the same API surface.

### Platforms benchmarked

| Platform | Status | Verdict |
|---|---|---|
| **Phoenix Arize** | Tested | Strong tracing. **Blocker:** no aggregated metrics over a dataset — only per-example. Kills cross-config comparison. |
| **Langfuse** | Tested | Excellent tracing and a polished UI for engineers. **Blocker:** UI dense/complex — too steep a learning curve for the non-eng team members who need to inspect results. |
| **MLflow GenAI** | Considered | General-purpose ML platform, can wrap DeepEval/Phoenix metrics under one roof. **Blocker:** many GenAI features still Databricks-only. |
| **DeepEval** | Considered | Well-known, broad metric library, used by IAE. **Blocker:** the OSS package has no self-hosted UI; the free cloud is capped at one project / two users. We still mine DeepEval's metric definitions — see `metrics.md`. |
| **ZenML** | Considered | Whole MLOps platform covering training + GenAI, akin to an open-source Dataiku. **Blocker:** too many concepts and features for an eval-focused project. |
| **RAGAS** | Skimmed | RAG-oriented; useful as a **source of metric definitions** (tool-call F1, topic adherence ideas — see `metrics.md`), not as a platform here. |
| **Opik** | Selected at the time, since replaced | Open-source self-hosted UI, native experiment-level aggregation via `evaluate()`, OpenAI-compatible model setup, low UI complexity for non-engineers. Known quirks (compare-view fan-out across versions, OTLP duplicate ingestion) had to be worked around. |

### Operational notes

Langfuse runs locally via Docker (`docker compose up` in the Langfuse repo). The Python SDK (`langfuse`) handles dataset management, experiment runs, and scoring. All trace data is stored locally. The three `LANGFUSE_*` settings are required: without a base URL, the SDK would send everything to Langfuse Cloud.

**Dependencies:** we install `pydantic-ai-slim[mcp,openai]`, not `pydantic-ai`. The full package pulls in `logfire`, and the version locked at the time (4.33) capped OpenTelemetry below what the Langfuse SDK needs.

---

## Benchmark cross-product

The evaluation runs a cross-product of:
- **Evaluation types** (`evaluation_types.yml`): e.g. `data_contamination`, `mcp_versions`, `capabilities_benchmark`
- **Models** (`models.yml`): list of `provider:model-name` strings
- **MCP versions** (`mcp_versions.yml`): versioned server URLs
- **System prompts** (`system_prompts.yml`): named prompt templates

Each YAML entry has an `active: true/false` flag. Only active entries enter the cross-product. This lets you toggle specific models or versions without deleting config.

System prompts can be filtered per evaluation type via the `system_prompts` key in `evaluation_types.yml` — accepts a list of names, `"active"` (default), or `"all"`.

---

## Judge model

The judge model (used for LLM-as-a-Judge metrics) must be set via `JUDGE_MODEL` in `.env` or passed as `--judge-model` on the CLI. There is **no default fallback** — the run will exit with an error if neither is provided.

Early versions had a silent fallback to `openai:gpt-4o-mini` in both argparse and each metric class `__init__`. This caused the wrong (and expensive) model to be used silently when the env var wasn't loaded in time. The fix: resolve the model in `main()` after `load_dotenv()` and pass it explicitly to every metric constructor.

---

## Metric architecture

All metrics are async callables returning Langfuse `Evaluation` objects, in `agent_eval/evaluators/langfuse/`. The actual LLM judge logic lives in `agent_eval/evaluators/core/` (no Langfuse dependency).

### Why failure modes are in `ResultAccuracyMetric`

Evaluators run independently and cannot share Python objects. Failure mode detection needs context that only `ResultAccuracyMetric` has: the list of failed criteria (with reasons), actual tool calls, and required tool chains. Moving failure mode detection into `ResultAccuracyMetric` was the only way to give the judge enough signal without duplicating LLM calls.

### Failure modes scenario scope

`judge_failure_modes` currently receives both `required_tools_minimal` and `required_tools_optimal` but the judge prompt effectively reasons against the **optimal** scenario (the richer context). This is implicit and blurry — the judge has no explicit instruction to treat the two levels differently. **TODO:** decide whether failure modes should be scoped to a single level (optimal is the natural choice) and update the prompt accordingly.

### Why efficiency metrics are in `ResultAccuracyMetric`

Efficiency metrics (latency, token usage, time/token efficiency) were originally in `ToolUsageMetric` (now `ActionMetric`). The `data_contamination` evaluation type does not include `action_usage` in its metrics list, so efficiency was never computed for those experiments. Moving efficiency to `ResultAccuracyMetric` (which always runs) fixed the silent omission.

---

## Tracing

The evaluated agent is traced by pydantic-ai itself: `Agent(instrument=InstrumentationSettings())` in `task.py` emits OpenTelemetry spans, and Langfuse is an OpenTelemetry backend. The spans use the current context, so they nest in the experiment item's trace:

```
experiment-item-run                 ← Langfuse SDK
├── experiment-item-task            ← Langfuse SDK; item scores are attached here
│   └── agent run                   ← pydantic-ai; one per attempt if the task is retried
│       ├── chat <model>            ← one per model request, with tokens
│       └── running tool            ← arguments and result
└── experiment-item-evaluation      ← Langfuse SDK; one child per evaluator
```

**Judges are not traced, on purpose.** Instrumentation is set on the evaluated agent only. `Agent.instrument_all()` would also trace every judge call. Judge explanations are in the score comments.

### SDK gotchas

- **Keep `use_aggregated_usage_attribute_names=True`** (pydantic-ai 1.59+). Without it, the agent span repeats the tokens of its model requests and Langfuse counts them twice.
- **Tasks and evaluators must be async.** `run_experiment()` calls them from a running event loop, where `asyncio.run()` raises.
- **Do not pass a fixed `run_name`.** The experiment id is derived from the dataset and the run name, so reusing one merges a new run into the old experiment. Without it, the SDK appends a timestamp.
- **Experiment metadata is limited to 200 characters of JSON.** Beyond that the SDK drops all of it, with only a warning. See `experiment_metadata` in `run_experiments.py`.
- **`tools=individual_tools` not `tools=individual_tools or None`** — pydantic-ai iterates over the argument; `None` raises `TypeError: 'NoneType' object is not iterable` when no function-type tools are registered (e.g. MCP-only capability sets).

### History: tracing with Opik

Opik stored OpenTelemetry spans and SDK spans separately and could not join them in one trace. Agent spans were therefore rebuilt by hand after each run with `@opik.track`, without real timings. This is no longer needed.

### Model behaviour — intermediate reasoning text vs. ThinkingPart

Two distinct things appear as "reasoning" in traces:

**1. `TextPart` alongside tool calls** — prose the model emits in the same `ModelResponse` as a `ToolCallPart`. Visible in the output of the model request span. Model-dependent:

| Model | Behaviour | In the trace |
|---|---|---|
| `mistral-medium-latest` | One tool at a time; emits reasoning text before each subsequent tool call | Text next to the tool call |
| `gpt-4o` | Batches multiple tool calls in parallel, silently; text only in final answer | Tool calls only, no text |
| Claude 3.x | One tool at a time + reasoning text | Text next to the tool call |

**2. `ThinkingPart`** — a dedicated extended-reasoning block, separate from `TextPart`. Part of the model request's output. Produced by:
- `openai/gpt-oss-120b` (Albert API) — confirmed ✅
- Claude 3.7+ with extended thinking explicitly enabled in the API call
- Magistral models (`magistral-medium-2506` etc.) via `MistralThinkChunk`

`mistral-medium-latest` is **not** a reasoning model and never produces `ThinkingPart`. What looks like reasoning in a standard Mistral run is `TextPart` prose between tool calls.

Note: if a model returns reasoning in a top-level HTTP field (`reasoning_content`) rather than inside the `content` array, pydantic-ai does **not** map it to `ThinkingPart`. It will not appear in the trace.

---

## Dataset: one dataset, kept in sync

All tasks live in one Langfuse dataset, `datagouv_tasks`. `sync_dataset` in `run_experiments.py` runs before each evaluation:

- Item ids are stable (`datagouv-<task_id>`), so results of the same task stay comparable across experiments.
- Only new or changed items are written. Langfuse versions items, and every write creates a version even when the content is identical.
- Items whose task is no longer active are archived, not deleted. Reactivating the task restores them.

After editing a task, keep in mind that older experiments were scored against its previous version.

**History:** with Opik, a manual `DATASET_VERSION` constant produced a new dataset for every task change, because its comparison view repeated each result once per item version. That constant is gone.

---

## OpenAI-compat provider quirks (`CompatibleOpenAIChatModel`)

`agent_eval/utils.py` subclasses `OpenAIChatModel` to absorb provider deviations before pydantic-ai's strict `ChatCompletion` validation runs. Three patches currently live in this class:

1. **429 retry per-request** — wraps `request()` with `_RATE_LIMIT_BACKOFF` so the agent resumes from the failing turn instead of restarting from scratch. The accumulated wait is tracked in `rate_limit_wait_ms` so callers can subtract it from observed latency.
2. **`tool_calls.type` is `null`** (e.g. Mistral) — the OpenAI schema requires `"function"`. Patched in place before the super-class validates.
3. **`message.content` is a list of content parts** (e.g. Mistral started returning `[{"type": "text", "text": "..."}, ...]`) — pydantic-ai's `ChatCompletion.choices[].message.content` is typed as `Optional[str]` and rejects the list with `ValidationError: Input should be a valid string [type=string_type, ...]`. The patch flattens the list (joining `text` fields, in order) before delegating to `super()._process_response(...)`. Handles dict-shape and object-shape parts, and is a no-op when content is already a string or `None`.

Without (2) and (3), Mistral runs blow up mid-evaluation with `UnexpectedModelBehavior` and the retry loop in `task.py` burns full backoff cycles waiting for non-transient failures.

---

## pydantic-ai breaking change: `result_type` → `output_type`

pydantic-ai renamed the `Agent` constructor parameter from `result_type` to `output_type` in a breaking release. All four core evaluator files (`result_accuracy.py`, `tool_params.py`, `trajectory.py`, `failure_modes.py`) were updated.

---

## File layout after reorganisation

After an initial flat layout, files were reorganised into subdirectories:

| Old location | New location |
|---|---|
| `agent_eval/tracing.py` | `agent_eval/experiment/tracing.py` |
| `agent_eval/evaluators/prompts/` | `agent_eval/evaluators/core/prompts/` |
| `agent_eval/evaluators/failure_modes.yml` | `agent_eval/evaluators/core/config/failure_modes.yml` |
| `agent_eval/benchmark/*.yml` | `agent_eval/benchmark/config/*.yml` |
| `agent_eval/tasks/task_*.yml` | `agent_eval/tasks/config/task_*.yml` |

**Critical**: `agent_eval/evaluators/core/prompts/__init__.py` must exist (empty file). Without it, all `from agent_eval.evaluators.core.prompts import ...` imports fail at runtime with `ModuleNotFoundError`.

Path constants updated accordingly:
- `BENCHMARK_DIR` → `agent_eval/benchmark/config`
- `TASKS_DIR` → `agent_eval/tasks/config`
- `_DEFAULT_FAILURE_MODES_PATH` → `agent_eval/evaluators/core/config/failure_modes.yml`

Three legacy evaluator files were deleted (`evaluators/experiment_metrics.py`, `evaluators/tool_invocation_judge.py`, `evaluators/tool_selection_match.py`) along with the now-superseded `failure_mode_metric.py`.

---

## Resource validation scoping

`validate_all_tasks()` runs HTTP checks against live data.gouv.fr resources. When `--nb-samples N` is passed (e.g. for a smoke test), only the first N tasks are validated, not the full set. This avoids validating resources for tasks that won't run.

With `--skip-invalid`, all tasks are validated, those that fail are left out, and the sample is taken from the rest. Averages then cover fewer tasks, so only compare experiments run on the same ones.

## Semantic action layer

Task YAMLs define ground-truth tool sequences using **semantic action names** (`search.datasets`, `get.dataset.info`, etc.) rather than MCP tool names. The semantic layer (`agent_eval/semantic_layer/config/actions.yml`) maps (action, framework, version) → concrete tool / CLI command / API endpoint at evaluation time. See [`doc/vocabulary.md`](vocabulary.md) for the naming convention and the active action list.

`SemanticLayerResolver` (`agent_eval/evaluators/core/semantic_layer.py`) handles this resolution via `packaging.specifiers.SpecifierSet` for version matching. `ActionMetric` runs the action mapper once and emits usage + parameter + trajectory scores from the resolved semantic actions.

Semantic action → MCP tool name mapping (any MCP version; add a version specifier when a release renames a tool):
- `search.datasets` → `search_datasets`
- `search.dataservices` → `search_dataservices`
- `get.dataset.info` → `get_dataset_info`
- `get.dataset.resources` → `list_dataset_resources`
- `get.resource.info` → `get_resource_info`
- `get.resource.profile` → `query_resource_data` (proxy; no dedicated MCP tool)
- `get.data` → `query_resource_data` (covers both raw data retrieval and server-side filtering / aggregation — the action mapper disambiguates by source)
- `get.dataservice.info` → `get_dataservice_info`
- `get.dataservice.openapi_spec` → `get_dataservice_openapi_spec`

`get.resource.info` (basic metadata) and `get.resource.profile` (tabular schema) are **distinct actions** even though both hit `query_resource_data` in MCP. The API framework uses different endpoints: `GET /datasets/{id}/resources/{rid}/` vs `GET /resources/{rid}/profile/`.

---

## Capabilities vs. semantic actions

**Capabilities** (`mcp`, `web_search`, `code`, `skills`) are agent execution modes. Semantic actions are framework-agnostic intentions. The key distinction:

- **`mcp` capability**: directly implements semantic actions via named MCP tool calls. Each semantic action maps to a concrete tool name (see mapping above).
- **`web_search` capability**: gives the agent DuckDuckGo search + HTML page fetching for **discovery and browsing**. It does NOT implement semantic actions — the URL blacklist specifically prevents fetching data API endpoints. The agent can browse dataset HTML pages (e.g. `https://www.data.gouv.fr/datasets/xxx`) but cannot call the REST API through `http_fetch`.
- **`code` capability**: gives the agent Docker-based Python execution + CLI, which can fetch data URLs internally (only the result reaches LLM context).
- **`skills` capability**: system prompt injection only — no tool calls.

### `web_search` capability

Two tools: `duckduckgo_search_tool()` (from `pydantic_ai.common_tools.duckduckgo`, requires `ddgs` package) + custom `http_fetch` tool (httpx-based).

**URL prefix blacklist** — prevents large data payloads in LLM context:
- `https://www.data.gouv.fr/api/` (REST API paths)
- `https://tabular-api.data.gouv.fr/` (entire tabular API domain)
- `https://static.data.gouv.fr/resources/` (large static files)

HTML pages at `https://www.data.gouv.fr/` (dataset pages, search result pages) are allowed; only the `/api/` path prefix is blocked. This means `web_search` agents can browse and discover datasets but cannot query structured data directly. Response is truncated at 50,000 chars before returning to the LLM.

### `code` capability — Docker-based local execution

Two tools running in the same Docker image (`datagouv-agent:latest`):
- `execute_python(code: str) → str` — arbitrary Python; only stdout returns to LLM
- `execute_cli(command: str) → str` — whitelisted commands only: `datagouv`, `python`/`python3`, `ls`, `mkdir`, `rm`, `rmdir`, `cp`, `mv`, `cat`, `echo`, `touch`, `curl`, `wget`, `pip`/`pip3`

Docker flags: `--cap-drop ALL --no-new-privileges --memory 512m --cpus 1 --network bridge`

**Why Docker?** Provider-native `CodeExecutionTool` doesn't work with Albert API and has no internet access. Docker is universal (all providers) and the bridge network lets code fetch data APIs directly — only the result (stdout) reaches the LLM context, avoiding the token explosion from piping large files through `web_search`.

**Security model:** `--cap-drop ALL` removes all Linux capabilities (no raw sockets, no privilege escalation, no port binding). No host volume mounts. Bridge network isolates the container from host loopback but allows outbound internet. CLI whitelist prevents arbitrary shell commands at application level; Docker handles OS-level isolation.

**Docker image build:** `docker build -t datagouv-agent:latest agent_eval/experiment/agent/`

**Data flow comparison:**
- `web_search → http_fetch → large JSON` → **blocked**: API URLs are blacklisted; even if not blocked, the 50K char cap would truncate large responses
- `code → execute_python("import requests; data = requests.get(url).json(); print(len(data['data']))")` → **good**: only the count/result reaches LLM context; full data stays in container

### `skills` capability

System prompt injection only — no tool calls, no action chain entries. Skills content is loaded from `benchmark/config/skills/` via `load_skills_prompt()` and appended to the agent's system prompt by `run_config.py` before the experiment runs.

---

challenges:
- many platforms, open source x all criteria
- unlike traditional ML, way more metrics, and a metric name across papers and platforms has not always the same definition/formula
- balance quality/reproducibility (often required more determinism and/or manual labeling) vs scalability/statistical power/versatility (more llm-as-a-judge) of evaluations
