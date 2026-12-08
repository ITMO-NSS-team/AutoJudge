# Package entry points

Run experiment commands with `python -m experiments.open_models.<package>.<module>`
from the repository root. Do not invoke moved files directly or add sibling
folders to sys.path. See README.md for the directory map. Source files are grouped
under ww/trail/pumpkin/baselines/tracking/operations/common. Keep artifact/data
paths anchored through common.paths; moving code must never create new run IDs
or silently lose resume state. Update completion watchers to the new module paths.

# Code organization and style

Reusable code belongs under `src/autojudge`, not in examples or experiment entry
points. Shared prompts live in `autojudge.meta_agents.prompts`; import templates
and schemas normally, never execute library source through AST/exec/runpy.
Preserve exact prompt text when refactoring an existing experiment. Shared
transport settings live in `autojudge.judge_eval.config`.

Follow PEP 8: four-space indentation, snake_case names, explicit imports,
79-character lines and readable functions. The local Ruff configuration enables
E/W/N/I checks. Run lint, formatter checks and relevant offline tests before
pushing. Existing public APIs and experiment artifact identities must remain
compatible. Do not restart paid jobs just to test a structural refactor.

# Experiment tracking

The user explicitly authorized updating this Google Sheet after every evaluation
run completes, and updating DeepSeek series immediately:
https://docs.google.com/spreadsheets/d/1jWXFDv6ibrJKOtpyKkrcg-KFDa9iKHLO6m7GqnQPUZs/edit

Use the google-drive:google-sheets skill and connector. Read live metadata and
cells before updates. Target tab WW, sheetId 0. Headers in row 2, A:S.
DeepSeek reasoning currently row 3 (partial Hand); no-reasoning row 4 (complete).
Re-read rows before identifying/updating or adding rows, since the user may edit.
Do not duplicate completed runs. Fill one row per model/settings run spanning
Hand and Algo. Update row 3 once the final Hand trace succeeds.

Metrics: exact agent and exact step, reference mistake_step+1, disclose denominator
and incomplete coverage. Costs and tokens exclude stage summary*. Include retained
attempts/retries and record missing usage explicitly; never represent recorded
partial costs as a verified full invoice. Cost per trace uses 184 planned traces;
explain this and incomplete accounting in notes. Local artifacts are not Langfuse:
do not invent a Langfuse project/tag. Preserve live sheet layout and formulas.

Google connector tools are available to the assistant during active turns only.
Background evaluation Python processes do not have Google OAuth access. Do not
claim background auto-sync is installed unless a working authenticated mechanism
has actually been configured and verified. At every experiment-status turn, check
for newly completed runs and update the sheet before reporting their completion.

Sheet layout changed by user: Time added at Q (column 17), comments shifted to R,
input tokens S, output tokens T. Re-read headers before every write, never assume
old A:S mapping. Time is total wall-clock elapsed time of evaluation of the full
Hand+Algo series, not mean latency per trace. For shared-summary runs, use first
evaluation request through final evaluation response, including retries; disclose
long pauses/restarts. Display numeric duration as [h]:mm:ss. Running series: "В работе".
DeepSeek no-reasoning Q4 = 1701.772525 seconds (00:28:22); reasoning Q3 pending.

2026-12-04: user requires tracing for every evaluation. Use common/langfuse_tracing.py; receipts
must be read-back verified. Existing artifacts are being retrospectively exported.
Complete spreadsheet snapshot: pending-sheet-update.json (11 conditions,
including explicitly labelled 3/4/5-judge technical pilots). Synced to WW!A3:T13
after connector recovery. Re-read live headers before future synchronization. Skill:
/home/alina/.codex/skills/autojudge-experiments/SKILL.md.
PR publication status: pr-publication-status.json. Do not claim a PR exists
without its returned URL. User confirmed Global on 2026-12-04; OpenCode Go smoke and Langfuse read-back succeeded. Resume Go is authorized. Do not substitute another provider silently.

User requested Joint per split and pure request time. tracking/joint_accuracy_and_http_time.py computes
values for main series, pilots and timing sample. Pending connector write:
pending-joint-time-update.json, proposed U:W; these columns are NOT confirmed
created. Re-read headers/row order before applying. Joint is agent AND step
correct. Request time is retained HTTP seconds summed across attempts, excluding
summary and inter-run pauses; include retries/timeouts and explain parallel sums.
Old recorded durations can include semaphore waits; do not claim perfect
latency measurement. For actual per-trace latency use the fresh 5+5 report.

Joint and HTTP-time columns are now written and read-back verified: U=Hand Joint, V=Algo Joint, W=HTTP time sum, rows3:14. Refresh after each completed run. Re-read headers before writing.

GLM-5.3-Flash pool-size ablations: tmux autojudge-glmflash-3/-4/-5, all use
reasoning low, temperature0, prepared summaries+DB, max_tokens65536. Pilots3/3
passed; each evaluates58 Hand+126 Algo. Tracker rows15–17 contain unique condition
IDs glm53-flash-low-judges-3/4/5. tracking/ww_judge_count_results.py computes complete rows and
receipt coverage. An authenticated connector completion watcher was armed in
functions.exec cell116 (six-hour bound), writing+reading back rows after complete
status. Heartbeat and synced counts: pool-size-sheet-sync-status.json. This uses
the live tool session, NOT Python Google OAuth; if the heartbeat stops or the tool
session is lost, explicitly resume sync on the next assistant turn. Do not claim
sync without synced receipts and native read-back. Existing model rows preserved.

Run-tag correction (2026-12-04): use stable per-run unique `autojudge-ww-...` run IDs from
tracking/run_identity_and_costs.py / run-registry.json. Actual Langfuse tags require server
read-back; run-tags-receipt.json records retroactive tag verification. Live old
runner processes are followed by tmux autojudge-autojudge-tags. New common/langfuse_tracing.py exports
and verifies tags directly. Existing project name ws icml is legacy storage, NOT
the conference context; project creation was denied403 (org key required). Never
mislabel actual project in tracker. Stage costs append X:AB, exclude summaries
from evaluation total and report missing cost per stage. Shared summary is once
per input preparation, not recharged per reused run. Completion writer must
handle28 columns and include new stage costs and unique verified tags.

Completion watcher was replaced by authenticated functions.exec cell144 after
adding stage columns. It uses tracking/build_tracking/sheet_rows.py, validates live28 headers,
checks all written metric/cost values and updates C notes when every retained
trace has a server-verified unique tag. Still bound to live tool-session lifetime.

TRAIL GLM Flash: trail/glm_summary_db.py prepares audited existing summaries from
codegen-agent-eval/traces/summaries/TRAIL (117 GAIA+31 SWE). Main TRAIL schema and
taxonomy,2 judges+aggregator,per-trace,reasoning low,t0,max_tokens65536. Isolated
PostgreSQL trail table supports original span IDs and summary step IDs. All4240
summary IDs map to source spans. Labels/reference patches redacted recursively.
Pilots2GAIA+1SWE plus forced DB tool smoke and Langfuse tag read-back gate full run.
Tmux autojudge-trail-glmflash. Status/protocol prefix trail-glm53-flash-low-judges-2.
Tracker tab TRAIL sheetId1 A2:AC4; tracking/trail_results.py computes split metrics using
upstream TRAIL calculate_metrics,category weighted F1 and score correlation.
Publish stage costs excluding cached summaries and preflight,keep missing prices
explicit. Completion sync requires live connector and native read-back.
TRAIL authenticated Sheets watcher: functions.exec cell181. Writes+reads back
29 columns A:AC, updates progress and each completed split, verifies live headers
and stable run identity. Bound to tool-session lifetime; trail-sheet-sync-status.json
records last verified write. Pilot schema amendment and prior costs are retained.

2026-12-04 user layout override: main tabs contain ONLY complete runs/splits.
New tab «Тестовые и неполные», sheetId2: WW header row2, four pilot/timing rows3:6;
TRAIL header row10, partial split slots11:12. Completed WW ablations now rows11:13
after removing old rows11:14. User added Num judges in WW columnG; WW now29cols.
Never write using historical row indexes. Match run tag plus dataset/split and
live headers. Cells144/181 watchers stopped before migration; do not resume them.
TRAIL sync must write partials only to test block; on each split completion verify
main TRAIL row, then clear its partial row. Completed GAIA may appear on main while
SWE is still in test block. Native copies/read-back preserve values/notes/formats.
Routed TRAIL connector watcher is now cell195, replacing cell181. Reads metadata
and both live headers before each pass; selects rows by split+run ID, writes and
verifies destination before clearing a completed split's partial row. Completion
promotes to main TRAIL; partially completed split stays in test sheet. Session-bound.

Author baselines completed2026-12-04: baselines/summary_author_judges.py (ww/trail),
tracking/author_baseline_results.py. Actual authors prompts are pinned in protocol commits;
summary-only, no DB, one judge, no aggregator, GLM Flash t0 reasoninglow max65536.
WW All-at-Once answer slot empty, zero-based author output normalized+1 once.
TRAIL original get_prompt and parser; no location/category corrective prompts.
All184 WW and148 TRAIL outputs and unique run tags verified; completed rows
promoted to main sheets and partial duplicates cleared with read-back. The
partial slots are no longer occupied. Match rows by run tag+dataset, never hardcode.
Tracking receipt: authors-sheet-sync-status.json. Parser-only recovery and all
retained attempts documented in TRAIL protocol; missing costs remain explicit.

2026-12-05 provider correction: all four OpenRouter full-trace conditions stopped
explicitly at user's request, tracker notes say wrong provider; never resume them.
User then authorized restart. New tmux zai-full-{ww,trail}-{authors,autojudge};
condition tags full-{kind}-{method}-glm53-flash-zai-low, unique new run IDs.
Actual endpoint https://api.z.ai/api/coding/paas/v4/chat/completions, API model
exactly glm-5.3-flash, ZAI_API_KEY outside Git. Global subscription concurrency1
via zai-full-trace-request.lock. No results reused across providers. Thinking on,
reasoning low, temperature0, no tools. Subscription USD unknown, never free/zero.
Tracker inserted2 rows before old TRAIL section: WW partial header row2, TRAIL
partial header now row12. Find headers/rows dynamically, never reuse old numbers.
New Z.ai WW rows9:10 and TRAIL rows17:20; old stopped OpenRouter rows preserved.
Z.ai completion tracker is functions.exec cell28 (session-bound,6h), not old cell18.
Updates only fresh -zai- run IDs, promotes complete verified rows to main tabs.
Provider context limit is unknown until native confirmation; do not inherit
OpenRouter model catalog context or the8MB request rejection as a Z.ai constraint.

Pumpkin full-trace comparison (2026-12-05): pumpkin/full_trace_comparison.py / tracking/pumpkin_results.py.
328 cases: small165,large163; derived GAIA answer_exact_match references from
codegen-agent-eval/traces/pumpkin/trace_index.json, NOT human metric agreement.
Only clean full traces and task instructions go to the judge; common canonical
raw trace plus original Maseval normalizer EvaluationInput, same hashes both methods.
No summaries/DB tools. Baseline is10 published metric rubrics plus binary aggregator
(pinned local conspol/pumpkin source); standalone transport adaptation explicitly
recorded. AutoJudge is generated2+aggregator. Z.ai Coding Plan only, glm-5.3-flash,
t0,thinking on,reasoninglow requested,max65536, shared global request concurrency1
with WW/TRAIL. Tmux zai-full-pumpkin-authors / zai-full-pumpkin-autojudge.
Three-case gate before full run, all attempts retained; successful metric results
cached for retries. Each run has unique autojudge-pumpkin tag, mandatory LF read-back.
Tracker: main Pumpkin sheetId3 (complete only); partial block header row24,
rows25:28 in «Тестовые и неполные». Sources/protocols/canonical audit in open_models.
Authenticated tracker watcher cell55,6h and tool-session-bound; do not imply Python
Google OAuth. Last sync receipt pumpkin-sheet-sync-status.json. Scores: accuracy,
pass/fail F1,macroF1,balanced accuracy with invalid outputs counted wrong.
Subscription allocation unknown, not zero. Find current headers/run IDs before writes.

PUMPKIN CORRECTION supersedes earlier10+1 notes: user specifies main6+1.
Source configs ghost_local_annotation_6metrics_small/large.yaml list6 judges:
TOOL_SELECTION,MAS_COMPLEXITY,MAS_TASK_COMPLETION,MAS_API_ISSUES,
MAS_ENVIRONMENT_SETUP_ERRORS,TOOL_PERFORMANCE, plus mas_summarizer.
Old authors10 job stopped; new authors6 condition with fresh ID/judges-6 path
and tmux zai-full-pumpkin-authors6. AutoJudge2+1 and WW/TRAIL continue unchanged.
Tracker cell55 stopped to avoid writing new run IDs into old rows; resume only
with new authors6 partial rows and retain old10 rows marked stopped.
Corrected Pumpkin tracker is authenticated cell75, replacing stopped cell55.
New authors6 partial rows29:30; old10 rows25:26 remain stopped; AutoJudge rows27:28.
A separate read-only tmux autojudge-zai-monitor snapshots all six active runs
(including authors6) every30s to zai-monitor-status.json and history.jsonl. It
records pending-stream activity and idle>180s warnings; never restarts API jobs.

Monitoring requested by user: tmux autojudge-zai-monitor runs until all six jobs
are terminal, snapshots every30s to zai-monitor-status.json/history.jsonl. Native
Z.ai has now actually rejected the longest TRAIL input with `Prompt exceeds max
length`; numeric context limit remains unknown. Read-only monitor reports stalls
(idle>180s), errors and coverage. Separate tmux autojudge-zai-limits runs
operations/reconcile_zai_limits.py: marks confirmed native400/413 input-limit failures and
verifies amended Langfuse receipts; never sends model calls or truncates input.
FullRunner skips these flagged failed cases on resume, retaining denominator.

2026-12-07 audit: ten current Z.ai experiment rows refreshed and native read-back
verified in «Тестовые и неполные»; no newly fully valid row to promote. Main tabs
preserved. dec07-audit-status.json / dec07-sheet-sync-status.json record snapshot.
Native Langfuse server sample read-back succeeded for all six conditions.
Latest Z.ai429 body is code1310 `Weekly/Monthly Limit Exhausted`, reset string
2026-12-07 23:56:12 without timezone. This is subscription quota exhaustion, not
just concurrent requests. Do not claim increasing concurrency fixes it or silently
switch providers. WW authors pilot_failed (1 valid/3 observed), TRAIL authors
finished_with_context_limits (139 valid/148 observed,9 input limits); four other
series remain incomplete and quota-blocked. Snapshot valid totals: AutoJudge WW126,
TRAIL117,Pumpkin84; Pumpkin authors6=115. Failed/unprocessed counts in tracker notes.

2026-12-07 user preference: subscription cost columns should contain approximate
API-equivalent USD, not only unknown. Prefer OpenCode usage.opencode.list_cost;
otherwise exact-model public prices × recorded input/output/cache tokens. Prefix
estimates with≈$, disclose source/date and missing usage, and do not call them
actual subscription payments. Do not double-count reasoning completion tokens.
Use tracking/estimate_subscription_costs.py. No usage at all means no defensible estimate.
Fresh Hand repeat and Qwen author baselines are documented in README.md; their
protocols and exact-vs-diagnostic scoring must remain distinct.

WW scoring amendment authorized by user2026-12-07: use ww_scoring.agent_matches
for Agent Accuracy and Joint across every WW condition. Preserve exact Step
Accuracy, original predictions, strict metrics in audit, and planned denominators.
Document ww-agent-normalized-v1 in Sheet notes. Do not repair invalid step indexes
or use labels to choose aliases. Fill Hand/Algo cost columns from retained split
calls; count missing usage explicitly. Live user rows/columns still take priority.

Authorized TRAIL DeepSeek summary+DB run: trail/deepseek_per_trace_pool.py, tmux
autojudge-trail-deepseek-go. OpenCode Go only; deepseek-v4.1-flash, t0 reasoning enabled,
2 judges+aggregator per trace, max65536 as prior TRAIL condition. Frozen inputs
GAIA117/SWE31; pilot3 and forced DB/LF gate before full processing. New unique
autojudge-trail run tag, separate from WW/GLM. Initial rows24:25 in test tab; always
match live run tag+split and live headers. tracker/status never send model calls.

TRAIL DeepSeek scope override: user explicitly excluded SWE-bench. Only117 GAIA
remain active, pilot3GAIA, same run tag and existing successes. One completed SWE
pilot is cancelled/excluded, retained in test sheet; do not resume its31-case run.
Use -gaia-only-amendment.json for original settings, cancelled cost and interruption.

2026-12-08: user requested GAIA117 with one reused2+1 pool. Use
trail/deepseek_reused_pool.py / tmux autojudge-trail-deepseek-reused, OpenCode Go DeepSeek,
summary+DB t0 reasoning enabled max65536. First fixed-order GAIA summary is the
seed, never labels; shared instructions must not hardcode seed IDs/claims. Cache
SHA and LF receipt under _shared/pool; count its calls/tokens/cost exactly once.
No pool regeneration on per-trace errors/resume. SWE remains excluded. Initial
partial row24; resolve by new run tag, not historical row numbers. After verified
117/117 completion promote to TRAIL; keep the per-trace run separate.

2026-12-08 WW request: launch DeepSeek OpenCode Go3+1 and6+1 concurrently on full
Hand58+Algo126, per-trace pools, frozen summary+DB, t0 reasoning enabled, max1M.
ww/deepseek_judge_count_sweep.py supports run/status/tracker --judges3|6. Tmux sessions
autojudge-ww-deepseek-3 and autojudge-ww-deepseek-6. New independent run IDs;3-case LF gate;
bounded failed-only retries; status atomic. Initial partial rows11/12; use live
run tags and headers for sync. TRAIL reused-pool condition stays active. Jev was
explicitly deferred by user; do not start a Jev benchmark without a new request.

2026-12-08: user added WW1 microjudge+1aggregator ablation. Same full184 cases,
OpenCode Go DeepSeek t0 reasoning enabled summary+DB per-trace, max1M, fresh tag.
Run ww/deepseek_judge_count_sweep.py --judges1; tmux autojudge-ww-deepseek-1. Initial test row11,
resolve by run tag and current headers. Do not equate one microjudge+aggregator
with the authors' one-judge/no-aggregator baseline. Promote only after184 valid
outputs with verified tags/fingerprints. Retain strict and normalized metrics.

2026-12-08 TRAIL request:117 GAIA only, summary+DB,1 microjudge+1aggregator,
per-trace generated pool, DeepSeek/OpenCode Go t0 reasoning enabled max65536.
Use trail/deepseek_1_judge.py, tmux autojudge-trail-deepseek-1; no SWE requests and no
reused pool. Initial partial row24; match unique new run tag and current headers.
WW1+1 stays active. Promote to TRAIL only after117 valid, LF-verified outputs.

2026-12-08 Algo2+1 completion: ww/deepseek_algo_2_judges.py, tmux autojudge-ww-deepseek-algo-2. Only126 Algo, no Hand inference. Fresh unique tag, same frozen summary+DB/OpenCode Go/t0/reasoning/max1M/per-trace. Once fully LF-verified, merge into original completed Hand2+1 row by Hand tag; preserve Hand metrics and both real source tags. Sum split cost/tokens/HTTP and active wall durations, exclude calendar gap. Store active ww-split-sources.json only after Sheet read-back so future audits retain separate roots. Partial row currently11; resolve actual tag/live headers.
