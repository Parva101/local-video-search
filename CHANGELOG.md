# Changelog

All notable changes to Local Video Search. Dates are 2026 (America/Phoenix).

## 0.3.0 — grounding release

- Find the exact moment: `POST /ground` and the `grounded` evidence-search policy send one short clip to a video model (any OpenAI-compatible endpoint with `video_url` input; tested with Qwen3-VL-32B-Instruct). The harness asks *when* and, separately, *whether*; the answer can be "not present". When the video model refuses a moment it also located, the frame verifier can take a second look (`GROUNDING_RESCUE`). Results are saved (`GET /groundings/{id}`); schema v8 adds `grounding_runs`.
- Strict OpenAI-style endpoints: `VISION_SCHEMA_ROOT=object` sends a flat verification schema and still enforces the status/interval rules locally.
- NA-VMR benchmark harness (`scripts/navmr_run.py`, `scripts/navmr_score.py`): resumable, ledgered, append-only, with video-grouped bootstrap intervals and paired comparisons.
- Short README; the full reference moved to `docs/REFERENCE.md`. Commented `.env.example`.
- NA-VMR Charades-STA test result under a protocol frozen before the first call: balanced in-domain score 74.40 [73.25, 75.54] against the best published 63.35; +2.26 over the same model used directly; boundaries not better than the supervised specialists (`research/navmr-results-2026-12-13.md`, `evaluation/navmr-charades-results.json`).
- Works with no model endpoint: browser upload imports without a description job, the visual and speech index buttons work alone, and a new "Visual similarity (no model needed)" question path shows unverified candidates with playback.
- Fix: model downloads on a fresh install failed with "Read-only file system" (Xet cache under `$HOME`); compose now sets `HF_HUB_DISABLE_XET=1`.

## 0.2.0 — product completion release

- Reference-image questions: `image_base64` on `/search` and `/evidence-search`, pinned SigLIP2 image space, `unit-sum-text-image-l2-v1` recipe; browser attach control.
- Calendar scoping: capture dates per recording (explicit or file-derived bulk dating at the browser time zone), `start_date`/`end_date` filters, today/last-7/last-30 keyword detection with visible applied scopes.
- Speech and subtitle search: pinned local Whisper-base ASR through durable jobs, SRT/VTT import, `speech` search path with dense+lexical RRF; schema v6.
- Occurrence counting: `/count-events` with verified events, half-second merge, budget-bounded honest partial reporting; browser count mode.
- All-videos scope in the browser; per-recording visual and speech index controls.
- Pinned fine-tuning pipeline: Qwen3-VL-4B LoRA on exported production traces, smoke-gated with local-first validation; acceptance eval v2 reached 100 percent schema validity (see evaluation/finetune-adapter-eval-v2.json).
- Automated Sol job monitoring (scheduled task + alert file) and a 40-role team process (TEAM.md) for wave-based improvement.
- Schema upgraded v4 → v6 additively; 535+ model-enabled tests; every capability has a real browser end-to-end evidence file under evaluation/.
- MIT license; enterprise README with quick start, operations and sample-questions documentation.

## 0.1.0 — initial release

- Import (folder + uploads), durable leased jobs, visual (SigLIP2) search, hosted description indexing, hybrid fusion, bounded source verification, optional reranking, extent experiments, playback, saved traces.
