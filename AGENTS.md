**Talking to me**

Always talk in ASD-STE100 Simplified Technical English. Alway follow  Zinsser's four principles of quality writing:

1. Simplicity
2. Brevity
3. Clarity
4. Humanity

Cut the clutter. Keep the writing warm and human - a person wrote it, not a manual.

**Coding Rules**

- Always maintain a DECISIONS.md file which you update with all the major decisions we take and even if evaluate multiple paths but end up going with one clearly mention why, if not sure ask user.
- Also create a RULES.md and note down all rules that I mention but dont make unecessary rules if needed confirm with me.
- Avoid monkeypatching until specifically instructed by me and get approval from me if doing small patch edits.

* Keep diffs small; prefer targeted edits over wide refactors unless the full refactor is the explicit task or somthing we specifically discuss.
* Before writing new logic, search with `rg` for existing implementations.
* Follow YAGNI — do not add abstractions for speculative future use cases.

## 1. Plan before you touch code

- Before editing code to solve a bug or change behavior, inspect the issue first. Explain the evidence, the proposed solution, and any uncertainty.
- Make the plan extremely concise. Sacrifice grammar for the sake of concision.
- Write the steps to 'PLAN.md" each with how you'll prove it works
- Two failed tries on one step: stop, note what failed, re-plan
- Pausing mid-task: leave 'PLAN.md' so a new session can pick it up

## 2. Smallest change that works

Stay inside this task. Don't break anything that already works

- Tradeoff? Weigh UX (users), DX (the next dev) and AX (the next agent)
- No new dependencies, renames or refactors nobody asked for
- Back up before deleting or overwriting anything

## 3. Split work across subagents

- Explorer reads, worker edits, reviewer only reports and never edits
- Each gets one job, a done condition and a 5-line report
- Parallel is fine. Two agents on the same file is not
- Check the key claim in a report before you build on it

## 4. Own the bug

Reproduce it with my steps first. Can't reproduce it? Tell me what you need
Fix the cause, then run the same steps again
Never silence an error to make it go away
Verify before you say done
Run the tests and read the output yourself
UI: open it and try to break it: empty input, double submit, refresh
Didn't
run a check? Say so. An unrun check is not a pass
Report in 2-3 lines: what you picked, what you gave up, and why
6.
Write
down every correction
When I
correct you, add a line under Lessons: "When X, do Y"
Same mistake twice: the lesson is unclear. Rewrite it
Ask me before changing anything above Lessons

## 5. Error Handling

* Raise errors explicitly at the point of failure; never swallow exceptions silently.
* Use specific error types; avoid generic catch-alls that hide root causes.
* Fix root causes, not symptoms; no workaround shims unless the root fix is out of scope.
* No fallbacks or degraded-mode logic unless explicitly requested.
* External service calls: retry with exponential backoff, log each retry as a warning, re-raise the last error.
* Error messages must include: request params, response body, status codes, correlation IDs.
* Use structured logging fields — do not interpolate dynamic values into message strings.

## 6. Agentic Loops

* Treat an agent as an LLM calling tools in a loop: **Observe → Reason → Act → repeat** until a stop condition is met.
* Design long-running loops to be resumable. Persist checkpoints, scratchpads, or explicit state so work can continue after interruption.
* Scale effort to task complexity. Give explicit step budgets, completion criteria, and verification checks so the agent knows when to stop.
* Prefer append-only context for loop state when practical. Avoid rewriting prior observations just to restate them.
* Keep failed tool results and error evidence in context unless they contain sensitive data; the agent uses them to avoid repeating mistakes.

##7. Memory & Context
Design for four memory layers: working (current session), episodic (history), semantic (facts), and procedural (rules such as AGENTS.md).
For long tasks, externalize the plan and current progress to a scratchpad, state field, or task tracker and re-read it regularly to prevent drift.
Apply four context strategies deliberately: write, select, compress, and isolate.
Protect high-priority constraints and safety rules from decay or summarization; compact stale low-value context instead of letting it grow forever.
Keep execution traces for non-deterministic systems — every model call, tool action, and state transition should be inspectable.

# Lessons

Maintatin a LESSONS.md file. Newest on top. Delete what no longer applies.

## Project codebase

Keep updating this section below with relavant things as instructed:

1. Project description: a self-hosted video archive search app, public at github.com/Parva101/local-video-search under MIT. Import a folder or upload a video, index visual/description/speech evidence, ask text or image questions, and get model-checked timestamped intervals with playback and occurrence counting.
2. Capabilities: reference-image queries (pinned SigLIP2 space); capture dates with calendar scoping; local Whisper-base ASR plus SRT/VTT import with a speech path; budget-bounded occurrence counting via /count-events; an all-videos browser scope; hardened deployment. Version 0.3.0 (13 December 2026) adds the grounded harness localize-decide-rescue-v1 (grounding.py; POST /ground, GET /groundings/{id}, the grounded evidence policy; schema v8 adds grounding_runs), the strict-endpoint object schema root (VISION_SCHEMA_ROOT=object), and a no-model path: with no endpoint configured, uploads import only and the browser offers visual similarity and speech search.
3. Benchmark and research: the NA-VMR Charades-STA test (frozen protocol research/navmr-protocol-2026-12-13.md, commit cd4a821) is done. Zero-shot hosted system (Qwen3-VL-32B on Voyager, GPT-6.1 rescue on CreateAI) vs supervised specialists: balanced in-domain score 74.40 [73.25, 75.54] beats every published result (best 63.35); the harness adds +2.26 over the same model used directly (72.14); R1@0.5 not distinguishable from UniVTG-NA, R1@0.7 below. Report research/navmr-results-2026-12-13.md; aggregates evaluation/navmr-charades-results.json; private rows and records under .codex-backups/navmr and F:/lvs-navmr-run. The older private Charades-STA pilot and the UniVTG reproduction stay closed. Any benchmark claim must name its comparison class.
4. Results and validation: 587 model-enabled Docker tests pass, two private-checkout skips, three known warnings (one lease-timing test can flake under heavy load). A clean-clone fresh install of 0.3.0 passed every documented command and the browser flow (evaluation/fresh-install-0.3.0-results.json), and the no-key browser flow passed (evaluation/nokey-browser-e2e-results.json). Keys live in the ignored .env (VOYAGER_API_KEY, CREATEAI_API_KEY); never print or commit them. LoRA adapter weights are not published (trained on Charades-derived data).
5. Remaining: Decider routing and OCR keep their frozen protocols awaiting probe gates (research/decider-experiment-plan-2026-11-20.md, research/ocr-feasibility-2026-11-20.md). A fully local grounding recipe (local Qwen3-VL via vLLM) is untested; document it only after a real test. Speech and counting stay labelled experimental. Sol is unreachable from this network; its ALERT is stale.
6. Records: DECISIONS.md, RULES.md, LESSONS.md, PLAN.md and CHANGELOG.md are current through the NA-VMR result (14 December 2026). The README is short; the full reference is docs/REFERENCE.md.
7. Sol job monitoring (user requirement, 20 November 2026): long jobs are never left unwatched. A Windows scheduled task "VideoSearchSolMonitor" polls every 10 minutes via scripts/monitor_sol_jobs.ps1, appends to .codex-backups/sol-monitor/monitor.jsonl, and writes .codex-backups/sol-monitor/ALERT.md with a log tail whenever a watched job reaches a state needing attention. At the START of any session, read that ALERT.md first if it exists: diagnose from the tail, fix the cause, record it in PLAN.md, and only then resubmit, honoring the two-failure rule. Add new long jobs to .codex-backups/sol-monitor/watch.json.
