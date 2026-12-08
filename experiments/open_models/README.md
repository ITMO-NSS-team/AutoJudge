# Open-model reproducibility: Who&When summary + PostgreSQL retrieval

Run artifacts are generated locally and are not source files: protocols, input
audits, status/results JSON, model catalogues, tracing receipts and logs stay out
of Git. Each runner writes its protocol and hashes before evaluation; retain
these files with the corresponding `artifacts-*` directory for reproduction.
Existing local artifacts and resume state are preserved when cleaning the PR.
The commands below generate the named JSON files; they are not checked-in inputs.
Historical `finish_*` and PR-publication helpers are local operational scripts.

Shared instructions use explicit revisions. `evaluation-spacing-v2` corrects
spacing in numeric instructions and sentence capitalization; judge counts,
taxonomies and output schemas are unchanged. New WW/TRAIL DeepSeek protocols
record this revision alongside the prompt-source SHA. Existing responses and
running processes retain the exact prompts recorded for their original calls.

## Code layout

```text
open_models/
  ww/          Who&When summary+DB runs and judge-count sweeps
  trail/       TRAIL summary+DB runs, per-trace and reused pools
  pumpkin/     Pumpkin full-trace comparison
  baselines/   Author judges and cross-benchmark full-trace comparison
  tracking/    Scoring reports, costs, run IDs and spreadsheet snapshots
  operations/  Launching, resuming, monitoring and tracing maintenance
  common/      Local experiment configuration, stable paths and tracing
```

Prompts live in `autojudge.meta_agents.prompts.evaluation`; reusable transport
settings live in `autojudge.judge_eval.config`. Experiment modules import these
library APIs. Use descriptive condition names: `deepseek_algo_2_judges` means
WW Algo with two intermediate judges plus one aggregator, not two runs.

Run commands as packages **from the repository root**:

```bash
# Status only: no model calls.
.venv/bin/python -m experiments.open_models.ww.deepseek_algo_2_judges status
.venv/bin/python -m experiments.open_models.trail.deepseek_1_judge status

# Explicitly launch/resume the specified condition.
.venv/bin/python -m experiments.open_models.ww.deepseek_algo_2_judges run
.venv/bin/python -m experiments.open_models.ww.deepseek_judge_count_sweep run --judges 3
.venv/bin/python -m experiments.open_models.trail.deepseek_reused_pool run
```

`ww/summary_db_runner.py` contains the WW transport/executor and preparation CLI;
`trail/glm_summary_db.py` contains the TRAIL input preparation and executor.
Benchmark-specific entry points configure these runners. Tracking and operations
are separate from inference entry points.

Moving source files does not move `data/`, `summaries/`, `artifacts-*`, protocols
or run registries: `common/paths.py` anchors them to the existing `open_models`
directory. Artifact paths, existing run IDs and scoring contracts are unchanged.
The old flat script paths are replaced by the package commands above. Processes
already running in tmux keep their loaded code and are not restarted.

PEP 8 checks use 79-character lines and E/W/N/I rules via the local `ruff.toml`.
The following sections include historical protocol amendments; source locations
use the current directory layout.

Install the library before running standalone entry points:

```bash
.venv/bin/python -m pip install -e . --no-deps
```

Offline verification (no model requests):

```bash
OPENROUTER_API_KEY=test-placeholder PYTHONPATH=src \
  .venv/bin/python -m pytest -q tests/test_open_model_transport.py \
  tests/test_open_model_db.py tests/test_verified_common/langfuse_tracing.py \
  tests/test_ww/scoring.py tests/test_ww_pool_counts.py \
  tests/test_trail_pool_counts.py tests/test_trail_reused_pool.py \
  tests/test_prompt_imports.py
.venv/bin/python -m ruff check experiments/open_models
```

The following sections retain the historical protocols and amendments; current
run-specific settings are written by the corresponding entry point.

Branch: `experiment/open-model-reproducibility`, based on main `2aa0074`.

Models: begin with `deepseek/deepseek-v4.1-flash`; next candidates
`z-ai/glm-5.3`, `qwen/qwen3.5-35b-a3b`. Availability/pricing and supported
parameters are saved in `models.json` from the live OpenRouter catalogue.
Model/provider response identities are retained for every request. Catalogue
availability is not proof of open-source licensing; check weights/licenses
before describing a final result as fully open-source.

## Protocol

- 58 Hand and 126 Algo traces from pinned parquet bytes (hashes in protocol.json).
- Hand is development data. Algo overlaps with Hand; no untouched-holdout claim.
- Exactly 2, then 3, 4, 5 intermediate judges **plus one aggregator**.
- Temperature 0.0 for summaries, pool generation, judges and aggregation.
- Same selected model for preparation, judges and aggregator. Summaries are
  generated once with initial DeepSeek, validated for complete step coverage,
  persisted, and shared across counts and later candidate models.
- Summary generation sees original steps; judge/pool inputs contain summaries,
  not raw steps or reference labels. Original records are retrieved from a
  dedicated local PostgreSQL cluster, isolated from the user's database.
- Tool access restricted to current subset/trace, including aggregator. Retrieval
  requests/results saved. No silent `agent_error` fallback.
- Main's pool template, taxonomy, output contract and tool examples are reused.
  Transport is a standalone, auditable OpenRouter runner, **not byte-identical
  to the legacy PydanticAI executor**. No previous score is a matched baseline
  for this transport without a rerun.
- Up to 3 HTTP attempts, 10 tool rounds, 8192 output tokens per request;
  concurrency <=4. Invalid pool counts/verdicts fail explicitly, no silent trim.
- Failure retained as incorrect. Exact agent names; one-based predictions versus
  zero-based reference +1. Missing/invalid steps fail validation.
- All requests/responses, usage, provider, wall time, prompts, pools, intermediate
  findings and final output saved. No authorization headers/API key saved.
- Reported cost is recorded API usage; missing-usage attempts counted explicitly.
  Summary calls are charged at their original execution point (typically n=2),
  so raw per-count totals are **not** directly comparable end-to-end costs.
  Reconcile shared summary costs separately before publication.

## Reproduce

Install `requirements.txt` into an environment; PostgreSQL client/server required.
Initialize a dedicated cluster with local trust restricted to loopback:

```bash
/usr/lib/postgresql/14/bin/initdb -D /tmp/autojudge-open-models-pg -A trust -U alina
/usr/lib/postgresql/14/bin/pg_ctl -D /tmp/autojudge-open-models-pg \
  -l /tmp/autojudge-open-models-pg.log \
  -o '-p 55439 -k /tmp -h 127.0.0.1' start
python -m experiments.open_models.ww.summary_db_runner prepare
python -m experiments.open_models.ww.summary_db_runner run --limit 1 --judges 2
python -m experiments.open_models.ww.summary_db_runner run
python -m experiments.open_models.ww.summary_db_runner report
```

`prepare` currently copies the frozen parquet snapshot from the existing local
artifact at `/home/alina/Desktop/AutoJudge/artifacts/iclr-table3-worktree/rebuttal/fixed_pool_comparison/data`.
For another machine, supply the identical dataset files at `data/` and adjust
this source path. Data acquisition revision from the retained experiment:
`59b9fcba1aaed7bbf206b5f4d3c68b8face2f49c` (Kevin355/Who_and_When).
API key comes from OPENROUTER_API_KEY or the original workspace .env; no key
is copied into the worktree. For another machine export OPENROUTER_API_KEY.

Successful/failed `result.json` files are both resumed without another paid
attempt. Technical pilot failures must be archived separately before a deliberate
retry. A `--limit` run is a technical pilot, not a benchmark score.

## Core repair

`src/autojudge/db/db_tools.py` now honors the requested allowlisted table,
uses quoted identifiers and parameterized state IDs, closes connections on all
paths, and returns an explicit miss rather than falling back to another dataset.
The experiment runner additionally scopes lookup by subset and trace, preventing
cross-split collisions in shared question IDs.

The report additionally separates evaluation cost, shared cached summary cost,
and cold total (evaluation + the same summaries charged once per condition).
Technical pilot truncation cost remains outside benchmark costs and must be
reported separately as experiment-development overhead. Trace-level concurrency
is configurable with `--trace-concurrency`, request concurrency remains <=4.
PostgreSQL connection is configurable via WW_PG_HOST/PORT/USER/DATABASE;
WW_DATA_SOURCE and WW_ENV_FILE override local preparation paths.

`python -m experiments.open_models.operations.supervise_runs` runs a resumable gated queue:
DeepSeek, then GLM 5.3, then Qwen3.5-35B-A3B. Each model first runs one Hand
and one Algo trace for all four counts. Only a valid eight-cell pilot starts
its full grid. Failures stop the queue for inspection. `supervisor-status.json`
records the current phase; per-model `report-*.json` retain separate summaries.

Weight/license references checked 2026-12-02:
- DeepSeek V4.1 Flash: MIT, https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash
- Qwen3.5-35B-A3B: Apache-2.0, https://huggingface.co/Qwen/Qwen3.5-35B-A3B
- GLM 5.3: custom glm-5.3 license, https://huggingface.co/zai-org/GLM-5.3
  (describe this candidate as open-weight pending license review, not automatically OSI open-source).
Temperature 0.0 is the requested controlled condition, even where model cards
recommend a different sampling temperature. It does not guarantee bitwise
repeatability across providers; request and response provider identities are saved.

Pilot amendment: an 8192-token aggregator response exhausted the budget on
reasoning without a final answer (Hand, three judges). Original pilot artifacts
are retained under `pilot_failures/output-limit-8192`; the scored grid is restarted
with **32768 max output tokens for every stage/model/count**, temperature unchanged.
The earlier 8192 value above describes the superseded technical pilot only.
Cached summaries are retained with corrected provenance paths. One interrupted
in-flight request may have unreported usage; no zero-cost claim is made for it.

Current amendment: at the user’s request, max_tokens is **1,000,000 per call**,
with a 1800-second HTTP timeout. Temperature remains 0.0. The complete 32768-token
pilot is archived under pilot_failures/output-limit-32768. The eight-cell pilot
is restarted before any full grid; provider output-limit rejections are explicit,
with no silent reduction of the requested budget.

Transport v2 repair: streaming SSE with raw event logs and per-request pending
status; 120-second read inactivity timeout, 1800-second overall cap. Relace is
excluded after two reasoning-only responses with finish_reason=stop. Empty
responses are now retried within the three-attempt policy. Failed pre-repair
results are preserved as result-before-stream-v2.json before retry. See
transport-amendment.json. Completed exploratory results from the older transport
are retained: final comparisons must stratify transport versions or rerun with
a uniform provider policy. The interrupted old requests may have unknown usage.

User-requested completion: finish_two.py runs only DeepSeek two intermediate
judges + aggregator on all 58 Hand/126 Algo traces. --retry-failed archives each
previous result before a new attempt; successes are skipped. Up to four passes,
then remaining failures are surfaced explicitly. Raw SSE logs are now losslessly
gzip-compressed, including previous logs; malformed files from disk exhaustion
are preserved with .corrupt suffix. Historical attempts/costs remain retained.

Brevity prompt amendment: generated instructions <=160 words each, intermediate
findings <=150 words, aggregator reason <=120 words. These are prompt requests,
not output truncation. No repeated task/trace restatement; targeted retrieval.
Existing completed exploratory results retain older prompts; actual requests
record which instruction was used. Temperature 0 and max_tokens 1M unchanged.

Fast-model series (three-trace gate): operations/launch_budget_models.py runs GPT-OSS-120B with
reasoning effort low, Qwen3.6-35B-A3B with reasoning disabled, and GLM-5.3-Flash
with reasoning effort low. Each uses first two Hand and first Algo traces before
full 58+126 evaluation. Each has its own tmux session, status and artifact root.
Output budget 65536 per call, temperature 0, frozen summaries and two judges plus
aggregator. Initial Qwen/GLM pilots exposed invalid pool JSON; these attempts
are retained, and their restarted pilots use a strict JSON-schema pool envelope
{"judges": [...]}. GPT-OSS uses the original array protocol. Account for this
formatting difference in comparisons. No external labels enter model prompts.

Results tracker: Google Sheet AutoJudge26_27_ACL, tab WW:
https://docs.google.com/spreadsheets/d/1jWXFDv6ibrJKOtpyKkrcg-KFDa9iKHLO6m7GqnQPUZs/edit
User authorized updates after each completed run. See AGENTS.md for the exact
columns/accounting policy. Current DeepSeek rows: 3 reasoning (partial), 4 disabled
(complete). Google connector updates require an active assistant turn; background
Python has no authenticated Google write connection.

Mandatory Langfuse tracing repair: the standalone transport previously only kept
local logs. common/langfuse_tracing.py now exports a root with every retained generation, usage,
request/response and tool event after each trace, flushes and verifies the root
output and observation counts using the public read API. A verified receipt is
required; export/read-back errors stop the runner rather than marking telemetry
as successful. Existing artifacts are backfilled with retrospective=true. Their
execution timestamps remain metadata; backfill does not pretend to be live history.
The credentialed project is read from existing environment configuration. Provider
keys live outside Git under ~/.config/autojudge/provider-keys.env, mode 0600.
Z.ai Coding Plan and OpenCode Go endpoint changes are recorded per API attempt.
Subscriptions without provider cost are unknown monetary cost, not zero dollars.

Pool-size ablations: `ww/glm_judge_count_sweep.py 3|4|5` gates a full series
on three valid traces with verified Langfuse receipts. Completed conditions are
exported with `tracking/ww_judge_count_results.py snapshot` for WW rows15–17. A live authenticated
Google-connector watcher (six-hour bound) was started for completion updates;
`pool-size-sheet-sync-status.json` exposes heartbeat and confirmed write receipts.
If the tool session ends, computation continues in tmux, but sheet sync must be
resumed; no standalone OAuth credential is assumed.

TRAIL frozen-summary run (2026-12-04):

```bash
.venv/bin/python -m experiments.open_models.trail.glm_summary_db prepare
.venv/bin/python -m experiments.open_models.trail.glm_summary_db run
.venv/bin/python -m experiments.open_models.tracking.trail_results
```

The prepared inputs reuse 117 GAIA and 31 SWE-bench summaries from
`/home/alina/Desktop/codegen-agent-eval/traces/summaries/TRAIL`. All 4,240 summary
records map to original spans. An isolated PostgreSQL `trail` table contains
sanitized original spans, retrievable by span ID or summary record ID within the
selected trace. Labels, annotations, ground-truth answers, reference patches and
reference test lists are removed recursively, including JSON embedded in strings.
One identical duplicate source span is deduplicated during import.

The condition uses GLM-5.3-Flash, temperature0, reasoning low, two generated judges
and one aggregator per trace. Three pilot cases plus a DB/Langfuse tool check gate
the full run. Error category and span membership are validated; malformed verdicts
receive up to three corrective aggregator calls. Original failed pilot calls are
retained and disclosed in the protocol amendment. The TRAIL main taxonomy/output
schema is used; unlike WW, errors are an exhaustive list with per-trace scores.
Metric calculations reuse upstream TRAIL `calculate_metrics`; category weighted
F1 and overall-score Pearson correlation are also reported with coverage.
The Google tracker uses the separate `TRAIL` tab. Costs exclude cached summary
preparation and the explicit DB preflight, and include retained evaluation retries.

Author baseline comparison (2026-12-04)

Both author baselines completed with server-verified Langfuse run tags:
WW58 Hand+126 Algo and TRAIL117 GAIA+31 SWE-bench. `baselines/summary_author_judges.py` uses
GLM-5.3-Flash, temperature0, reasoning low, max output65536, one judge, no pool,
no aggregator and no DB tools. Inputs reuse the same summary content as the
AutoJudge runs. This is a summary-only adaptation of the published baselines,
not the authors' original full-trace/model condition; AutoJudge's compared runs
also have PostgreSQL retrieval, so access differs.

WW source: ag2ai/Agents_Failure_Attribution commit
`1bcbbd96ba563400cededae6189833b8ea59dcae`,
`Automated_FA/Lib/utils.py:all_at_once`. The prompt AST is evaluated unchanged
with summary dialogue as history and the answer slot empty. Its original output
regex is used; predicted zero-based steps are converted +1 exactly once for the
existing one-based scoring convention. All summary state_id sequences were
validated. Some cached summary `step` fields are batch-local or missing; they
are not used by the authors' plain dialogue rendering. Summary text is unchanged.

TRAIL source: patronus-ai/trail-benchmark commit
`0ffbed9db859b4a66250dc783fa4dccf86869595`,
`benchmarking/run_eval.py:get_prompt`. The original prompt and original scorer
JSON extraction are reused. Wrong locations/categories are scored as wrong,
without corrective prompting. A local missing type annotation in the isolated
parser was fixed; complete cached pilot responses were reparsed without new
LLM calls. All retained attempts, including one locally interrupted request with
unknown usage, remain in accounting.

```bash
git clone https://github.com/ag2ai/Agents_Failure_Attribution.git experiments/open_models/author_sources/ww
git -C experiments/open_models/author_sources/ww checkout 1bcbbd96ba563400cededae6189833b8ea59dcae
.venv/bin/python -m experiments.open_models.baselines.summary_author_judges prepare ww
.venv/bin/python -m experiments.open_models.baselines.summary_author_judges run ww
.venv/bin/python -m experiments.open_models.baselines.summary_author_judges prepare trail
.venv/bin/python -m experiments.open_models.baselines.summary_author_judges run trail
.venv/bin/python -m experiments.open_models.tracking.author_baseline_results
```

Tmux sessions were `baseline-ww-glmflash` and `baseline-trail-glmflash`.
Protocols and input audits are `authors-{ww,trail}-glm53-flash-summary-low-*`.
The tracker adapter matches the live WW/TRAIL schemas and requires verified
coverage. Final rows have been written and read-back checked on the main tabs;
partial copies were cleared. `authors-sheet-sync-status.json` records that write.
Recorded costs include retained evaluation retries and exclude cached summaries;
missing usage/cost is disclosed, never treated as a verified zero charge.

| Dataset | Author Agent / Category F1 | Author Step / Location | Author Joint | AutoJudge2+aggregator Joint |
|---|---:|---:|---:|---:|
| WW Hand | 55.17% Agent | 13.79% Step | 12.07% | 17.24% |
| WW Algo | 64.29% Agent | 11.90% Step | 5.56% | 42.06% |
| TRAIL GAIA | 40.17% F1 | 12.74% Location | 6.38% | 12.52% |
| TRAIL SWE-bench | 40.80% F1 | 32.04% Location | 10.00% | 4.70% |

TRAIL Joint is the upstream per-trace location+category recall averaged over
traces, unlike WW's exact agent+step conjunction. Do not compare their absolute
values across datasets. TRAIL performance is mixed: the author baseline has
higher category F1 on both splits and higher SWE-bench Joint; AutoJudge has
higher location scores on both and higher GAIA Joint. No uniform advantage is claimed.

Pumpkin full-trace Z.ai comparison (2026-12-05):

```bash
.venv/bin/python -m experiments.open_models.pumpkin.full_trace_comparison prepare
.venv/bin/python -m experiments.open_models.pumpkin.full_trace_comparison run --method authors
.venv/bin/python -m experiments.open_models.pumpkin.full_trace_comparison run --method autojudge
.venv/bin/python -m experiments.open_models.tracking.pumpkin_results
```

The328 indexed cases are small165/large163. Existing summary filenames supply
only split membership; no summary content is used. Both methods receive the same
full clean Langfuse export plus the original source normalizer's EvaluationInput
and task instruction. The input is not truncated; this redundant raw+derived
representation can be large, and provider limits must be reported, not hidden.
Labels are the index's derived GAIA exact-match labels, not human rubric labels.

The baseline uses the current configured6-metric ensemble structure, pinned English rubric prompts and the binary aggregation
prompt from local conspol/pumpkin commit4109d6d63e39701c3262ee4f15d9006196357ca4.
This standalone transport/common-input adaptation is disclosed in the protocol;
it is not a byte-identical replay of the original Maseval orchestration. Metric
outputs are converted to its metric_name/scores/item_id schema for aggregation.
AutoJudge uses its main Pumpkin taxonomy/output schema and2 generated judges plus
one aggregator. All LLM stages use the Z.ai subscription and no tools. The same
cross-process lock as WW/TRAIL restricts subscription requests to1 at a time.
Each script gates full processing on3 successful pilot outputs with verified
Langfuse tags/receipts. Failed passes retain attempts and reuse valid fixed-judge
outputs. Prices remain unknown subscription allocations. Completed split rows
are promoted to Pumpkin after verified writes; partial rows stay in the test tab.

Pumpkin baseline correction: the main condition is6 rubric judges plus one
aggregator, as selected by ghost_local_annotation_6metrics_small/large.yaml:
TOOL_SELECTION, MAS_COMPLEXITY, MAS_TASK_COMPLETION, MAS_API_ISSUES,
MAS_ENVIRONMENT_SETUP_ERRORS and TOOL_PERFORMANCE. The earlier full10 condition
was stopped on user correction and remains separately recorded. Current fresh
condition tag contains authors6, artifacts use judges-6, tmux is
zai-full-pumpkin-authors6. AutoJudge2+1 continues unchanged. This selection comes
from current source configs, rather than assuming the catalog's10 metrics is the
main baseline. The three extra error/tool prompts come from all_prompts_v2.py.

## December 7: fresh Hand repeat and WW author baselines

`ww/deepseek_hand_summary_db.py` runs58 Hand traces sequentially through OpenCode Go Plus
with frozen summaries, PostgreSQL retrieval, per-trace2 judges+aggregator,
temperature0 and reasoning enabled. It gates processing on3 pilot responses and
verified Langfuse exports. `finish_ww/deepseek_hand_summary_db.py` waits for this pass and
performs at most2 failed-only passes, preserving attempts and the run identity.
`ww/qwen_author_judge.py raw|summary` runs the pinned WW All-at-Once author judge
through OpenRouter on58 Hand+126 Algo. Raw mode renders every original history
content entry using the author's dialogue serializer; summary mode substitutes
frozen summaries. Both have1 judge, no aggregator/tools, temperature0 and
reasoning enabled/low. Parser adaptation removes Markdown bold delimiters only;
zero-based author steps are normalized once. Invalid predictions are retained
and scored wrong. Failed retries send new requests; valid cached outputs are reused.

Run either script in tmux from this worktree using `.venv/bin/python`; credentials
are read from the existing private environment files, never committed here.
`tracking/run_progress.py` checks receipt fingerprints/run tags and computes the
metrics used for Sheet promotion. It does not authenticate to Google or publish
cells in the background. Per-trace seconds, series wall time and summed HTTP time
have different boundaries; HTTP time overlaps parallel judges, and series wall
includes telemetry, pauses and restarts. A parser-only cached recovery's result
seconds measure recovery, not original model latency; original calls/attempts
remain the authoritative timing record.

`tracking/estimate_subscription_costs.py` estimates subscription API-equivalent USD from
OpenCode `usage.opencode.list_cost`, otherwise recorded tokens and current public
pricing for the exact model. Display estimates with≈$, disclose missing usage,
exclude summaries and retain retries. These are not subscription payments.

The Hand repeat has29/58 exact agent matches (50%), compared with32/58 (55.17%)
in the historical mixed-provider run. All58 input payloads are identical. Four
new predictions append parenthesized labels to Orchestrator; removing them only
as a diagnostic yields33/58, not the primary exact-match metric. The historical
run used original prompts on56 final Hand traces and brevity prompts on2; the
new run uses brevity prompts on all58. Brevity adds caps of160 words per generated
judge instruction,150 per finding and120 per aggregator reason, and asks for
focused/nonrepeated retrieval. Provider and generated pools also differ, so
this comparison does not isolate a causal effect of brevity or provider.
See the committed `deepseek-hand-repeat-audit.json` and
`deepseek-brevity-prompt-audit.json` for counts and exact added instructions.

## WW normalized scoring (December 7 amendment)

All WW model/provider conditions use `ww/scoring.py` (`ww-agent-normalized-v1`).
It normalizes Unicode compatibility characters, case and whitespace/underscore/
hyphen spelling, plus allowlisted message-role qualifiers such as `(thought)`,
`(termination condition)` and `(-> WebSurfer)` attached to the sender's name.
It does not fuzzy-match roles, remove `_Expert`, merge different experts, infer
blame from the reason, or change step indexes. Agent Accuracy and Joint use the
same policy; Step Accuracy remains exact. Invalid results remain wrong and
planned denominators remain fixed; pilots use their explicitly selected sizes.
Original predictions and Langfuse fingerprints stay unchanged. The rescoring
audit retains strict and normalized metrics and every newly matched prediction.
`tracking/recalculate_metrics.py` audits all registered rows in a live connector
manifest, including unchanged TRAIL/Pumpkin benchmark scorers and cost/timing
backfill. It never writes Google Sheets or sends model requests itself.

## TRAIL DeepSeek on OpenCode Go (December7)

`trail/deepseek_per_trace_pool.py run` reuses TrailRunner with the same frozen148 TRAIL
summaries (GAIA117+SWE31), original span retrieval and taxonomy/schema as the GLM
summary+DB condition. All models in the generated2 judges+aggregator graph are
DeepSeek-v4.1-Flash on the explicit OpenCode Go endpoint; temperature0, reasoning
enabled, max_output_tokens65536 (same cap as the prior TRAIL condition), per-trace
pools and sequential traces with parallel judges. Pilot2GAIA+1SWE and a forced
DB model→tool→Langfuse read-back gate full processing. Up to3 failed-only full
passes retain prior attempts. Source summary hashes and DB trace isolation are
checked before model calls; no summaries are regenerated. The tmux session is
`autojudge-trail-deepseek-go`. Run identity/protocol/status/input audit have the prefix
`trail-deepseek-go-summary-db-judges-2-20261207`.

`status` is a read-only timing/usage snapshot; `tracker` uses the upstream TRAIL
scorer and emits rows for the live Google connector. Costs use OpenCode list_cost
as≈USD equivalent, exclude summary generation/preflight, and include retained
retries and stage breakdown. Missing usage is explicit. Series wall time,
per-trace mean/median and summed HTTP time are recorded separately.

User scope correction: continue only117 GAIA, excluding all31 SWE-bench.
One SWE pilot had already finished and is preserved as cancelled test data with
separate cost; never schedule another SWE request. The same run ID and two valid
GAIA outputs are retained. The corrected gate is3 GAIA; verified DB preflight is
reused. The original protocol/status and the interruption are retained in the
`-gaia-only-amendment.json` audit. Interrupted requests may have missing usage.

## TRAIL GAIA: one reused pool

`trail/deepseek_reused_pool.py run` evaluates the same117 GAIA summaries+DB using
DeepSeek/OpenCode Go, t0, reasoning enabled and2 judges+aggregator. Only pool
construction changes: one pool is seeded by the first trace in the fixed audited
GAIA ordering. The prompt forbids seed-specific IDs/claims/verdicts in reusable
instructions; validation rejects embedded16–64-character hex IDs. The generated
pool is cached at `_shared/pool/pool.json`; its manifest SHA is checked on every
trace and retry. A pool cache mismatch stops the run instead of regenerating.
A separate Langfuse trace verifies the shared construction under the same unique
run tag; all case traces reference that SHA and never issue pool-generation calls.
HTTP/structure retries during initial construction are retained; only one valid
pool is accepted. Three GAIA pilots and a DB/LF preflight gate full processing.
SWE-bench is never scheduled. Tmux: `autojudge-trail-deepseek-reused`.

Shared pool cost, tokens and HTTP time are included once in the GAIA tracker row,
with stage breakdown and separate status accounting. Per-trace latency excludes
one-time construction; total series wall includes it, telemetry and retries.
Completed-run wall time stays frozen on read-only status requests. Prior per-trace
conditions use the extracted default TrailRunner.build_pool with unchanged prompts
and graph behavior; this subclass overrides only shared-pool preparation/reuse.

## WW DeepSeek:3 and6 intermediate judges (December8)

`ww/deepseek_judge_count_sweep.py run --judges 3|6` runs two independent conditions on
all58 Hand+126 Algo cases using the same frozen summaries+PostgreSQL tool and
concise prompts as the December7 WW2+1 repeat. Each trace generates a fresh pool:
3+1 or6+1, counting the aggregator separately. All stages use OpenCode Go Plus
DeepSeek-v4.1-Flash, temperature0, reasoning enabled, max_output_tokens1M.
Each condition processes traces sequentially; judges execute in parallel subject
to the same4 request slots per process (6 judges queue beyond those slots).
The conditions themselves run concurrently in tmux `autojudge-ww-deepseek-3` and
`autojudge-ww-deepseek-6`; the TRAIL reused-pool run continues independently.

Every summary/state-ID sequence and DB trace isolation is checked before any
model call. A2Hand+1Algo pilot with verified Langfuse fingerprints/tags gates full
processing; at most3 full failed-only passes preserve attempts and successful
answers. Status writes are atomic. `status` and `tracker` are read-only and report
normalized Agent/Joint, exact Step, strict counts, per-trace latency, series wall,
summed HTTP seconds, tokens and API-equivalent list_cost by split/stage. Missing
usage is explicit; summaries are not regenerated or charged again. Outputs are
fresh: earlier WW answers and historical3-judge technical pilots are not reused.

WW1+1 ablation: `ww/deepseek_judge_count_sweep.py run --judges 1` uses exactly one
intermediate microjudge and one distinct FINAL_AGGREGATOR on the same184 frozen
Hand/Algo summary+DB inputs. All remaining transport, prompt brevity, reasoning,
limits, pilot, retries and scoring settings match the3+1/6+1 conditions.
Fresh run identity, tmux `autojudge-ww-deepseek-1`; no earlier verdicts reused. Exact
pool cardinalities1+1,3+1 and6+1 are covered by offline execution tests.

## TRAIL GAIA1+1 per-trace ablation

`trail/deepseek_1_judge.py run` evaluates only117 GAIA summaries+DB using one
microjudge and one distinct FINAL_AGGREGATOR. The pool is generated anew on each
trace, not reused. All components are DeepSeek/OpenCode Go, t0 reasoning enabled,
max65536, same frozen inputs/taxonomy/schema and bounded retries as TRAIL2+1.
A3GAIA pilot plus forced DB/Langfuse preflight gates full processing. WW1+1
continues independently. Tmux: `autojudge-trail-deepseek-1`. Status/tracker are read-only;
shared preparation is excluded, while recorded retries/stage costs are retained.
TrailRunner's default remains2 intermediate judges; the single wrapper overrides
only cardinality and run identity. Offline tests execute both1+1 and2+1 graphs.

## Post-merge live smoke checks

Use a new name for a fresh test, or the same name to inspect its saved status:

```bash
PYTHONPATH=src .venv/bin/python -m experiments.open_models.operations.smoke_benchmarks run --name postmerge-smoke-20261208
PYTHONPATH=src .venv/bin/python -m experiments.open_models.operations.smoke_benchmarks status --name postmerge-smoke-20261208
```

This evaluates one nonempty WW Hand, WW Algo and TRAIL GAIA summary with
DeepSeek/OpenCode Go, plus one complete Pumpkin trace with GLM/Z.ai. It checks
both scoped PostgreSQL retrieval and actual tool use, strict output validation,
and server-verified Langfuse receipts. SWE-bench is excluded. Cases are selected
by input length without consulting labels. Separate artifact roots and run tags
protect full benchmark runs. Technical samples belong on the test sheet even
when all four checks succeed; they are not benchmark-quality estimates.
