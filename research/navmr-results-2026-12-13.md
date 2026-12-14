# NA-VMR Charades-STA test results — grounded harness

Run on 13 December 2026 (retry pass on 14 December) under the frozen protocol
[navmr-protocol-2026-12-13.md](navmr-protocol-2026-12-13.md) (commit cd4a821, SHA-256
`abe04bae6f580aa913715db793c554047ffd77cd64921664f1fdf17107319494`). Nothing in the protocol changed
after the first test call. Aggregate numbers: [evaluation/navmr-charades-results.json](../evaluation/navmr-charades-results.json).

**Comparison class.** Our system is a zero-shot hosted-model system: we did no training on Charades-STA,
and the grounding model's own training data is not public. The published rows are supervised specialists
trained on the Charades-STA train split plus NA-VMR negatives. A win is a win for the system as run, not
for a model trained under the same conditions.

## What ran

- 8,990 test rows on 1,334 videos: 3,720 positives, 3,720 in-domain negatives, 1,550 distinct
  out-of-domain negatives (weighted to the paper's 3,720).
- Grounding model: `qwen3-vl-32b` on the ASU Voyager gateway (hosted, unpinned). Rescue verifier:
  `openai/gpt6_1_sol` on ASU CreateAI (hosted, unpinned), 8 frames.
- Harness `localize-decide-rescue-v1`, temperature 0, 256 max tokens, one clip per row.
- 22,011 model calls (9,077 localize, 8,996 decide, 3,938 rescue checks), cap 30,000. Median call 2.6 s
  (localize) and 2.1 s (decide), about 2,100 tokens each. Active run time 3.1 hours at 8 workers.
- Errors: 79 rows hit gateway 503 errors; the single transport-only retry pass completed all 79. 23 rows
  stay in error and count against the system: 21 gateway filter pages (HTTP 403) and 2 incomplete
  replies. None were retried, as the protocol says.

## Results (95 % video-grouped bootstrap CIs, 2,000 replicates)

The strong baseline comes first. D1 is the same grounding model used directly: one "is it there, and
when?" call, no harness.

| Arm | R1@0.5 | R1@0.7 | mIoU | RA_ID | RA_OOD | balanced_ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D1 direct use | 50.65 [48.6, 52.6] | 28.41 [26.6, 30.2] | 44.03 [42.7, 45.4] | 93.63 [92.8, 94.5] | 99.60 [99.2, 99.9] | 72.14 [71.0, 73.2] |
| D0 localize only | 61.24 [59.1, 63.2] | 35.94 [34.0, 37.8] | 54.01 [52.8, 55.2] | 30.59 [28.7, 32.5] | 45.73 [43.0, 48.5] | 45.91 [44.5, 47.3] |
| H0 harness, no rescue | 52.34 [50.3, 54.4] | 31.21 [29.3, 33.0] | 45.33 [44.0, 46.7] | 93.63 [92.8, 94.5] | 99.60 [99.2, 99.9] | 72.98 [71.9, 74.1] |
| **H shipped harness** | **55.75 [53.6, 57.8]** | **32.93 [31.0, 34.8]** | **48.62 [47.2, 50.0]** | **93.04 [92.1, 93.9]** | **99.60 [99.2, 99.9]** | **74.40 [73.2, 75.5]** |
| UniVTG-NA (published) | 55.54 | 35.11 | — | 64.11 | 100.00 | 59.83 |
| CG-DETR-SVM (published, best balanced_ID) | — | — | — | — | — | 63.35 |

balanced_ID = (R1@0.5 + RA_ID) / 2, computed the same way for the published rows. Full per-arm and
published tables, including R1@0.3 and balanced_OOD, are in the JSON file.

Paired differences (same replicates):

| Pair | R1@0.5 | R1@0.7 | RA_ID | balanced_ID |
| --- | ---: | ---: | ---: | ---: |
| H − D1 | +5.11 [+4.0, +6.2] | +4.52 [+3.5, +5.5] | −0.59 [−0.9, −0.3] | +2.26 [+1.7, +2.8] |
| H − H0 (rescue) | +3.41 [+2.7, +4.1] | +1.72 [+1.3, +2.2] | −0.59 [−0.9, −0.3] | +1.41 [+1.1, +1.8] |

## Claims, worded as the protocol fixed them

Every claim is for a **zero-shot hosted-model system compared with supervised specialists**.

- **C1 (primary).** H balanced_ID is 74.40 with CI [73.25, 75.54]; the lower bound is above 63.35.
  On the NA-VMR Charades-STA test, the grounded harness beats every published NA-VMR result on the
  in-domain balanced score.
- **C2 (per metric vs UniVTG-NA).** R1@0.5: not distinguishable (55.75 [53.6, 57.8] vs 55.54).
  R1@0.7: below (32.93 [31.0, 34.8] vs 35.11). RA_ID: above (93.04 [92.1, 93.9] vs 64.11).
- **C3 (harness contribution).** H − D1 on balanced_ID is +2.26 [+1.69, +2.84], above zero: the harness
  improves on the same grounding model used directly.
- **C4.** RA_OOD is 99.60 [99.19, 99.89] (99.55 counting each distinct negative once), against the
  published 100.00.

## How to read this

- Most of the gain over the published rows comes from the grounding model, not from the harness. The
  direct-use baseline D1 alone reaches balanced_ID 72.14. The harness adds 2.26 points on top.
- The gain is in rejection. On boundary precision the specialists stay as good (R1@0.5) or better
  (R1@0.7). Localize-only D0 has the best boundaries of our arms but rejects almost nothing.
- The rescue step turned 265 refusals into answers. It costs 0.59 points of RA_ID and gains 3.41 points
  of R1@0.5.
- Test numbers match dev (dev H balanced_ID 74.23, test 74.40).

## Limits (disclosed in the protocol before the run)

- Hosted, unpinned models: a later rerun may differ.
- The grounding model may have seen Charades-STA training annotations during its own training; its
  developers report Charades-STA as an evaluation set.
- The published numbers come from the paper and were not re-run here.
- In-domain negatives are shuffled queries; some may truly occur in their video. This affects every
  system the same way.
- Cost and latency are reported, not compared: the specialists are supervised local models.
- Charades media, queries and per-row replies stay private (Charades licence). Only aggregates are
  published.

## Run record

- The run stopped once between rows to move its records from D: to F: (disk space). Every record
  parsed; it resumed from the append-only files with the same image.
- The PC restarted after the run finished. The retry pass ran the next morning in the rebuilt dev image.
  That image differs from the run image only in `api.py` and the web files (the no-key browser fix);
  `grounding.py`, `vlm.py`, `analysis.py`, `config.py` and `scripts/navmr_run.py` are byte-identical.
