# NA-VMR Charades-STA evaluation protocol — grounded harness (frozen before any test call)

Date: 13 December 2026. Status: FROZEN before any test call (see the freeze line at the end).

## 1. Question and comparison class

Does the shipped grounded harness beat the published state of the art for **negative-aware video
moment retrieval (NA-VMR)** on Charades-STA, and does the harness add value over its own grounding
model used directly?

Comparison class, stated plainly: our system is a **zero-shot hosted-model system** (no training on
Charades-STA by us; the grounding model's own training data is not public). The published rows are
**supervised specialists** trained on the Charades-STA train split plus NA-VMR negatives. A win is a
win for the system as run, not for a model trained under the same conditions.

## 2. Benchmark

- Source: Flanagan, Damen, Wray, "Moment of Untruth: Dealing with Negative Queries in Video Moment
  Retrieval", WACV 2025. Splits from `github.com/keflanagan/MomentofUntruth` at commit
  `ac2adcdd56230a3169adf965fc7926d3ee2784ce`:
  - positives `charades_pos_test.jsonl` (3,720 rows), SHA-256 `fbf26493b5b1b7c08e3cb0b79e3ef400709229205cfea24745798292ba7eb7d6`
  - in-domain negatives `charades_id_neg_test.jsonl` (3,720 rows), SHA-256 `f50628677c70b6c5484ab66b4c532e7a49ced8370a442888bcffde414e701f3f`
  - out-of-domain negatives: the 3,720 negative rows (1,550 distinct queries) of
    `charades_ood_pos_neg_test.jsonl`, SHA-256 `6db6ea6776b14d3a6e6c09ee3a98337548e869345a0116b98c22718384f6ba06`
- Media: all 1,334 test videos from the public 480p Charades archive
  (`Charades_v1_480.zip`, ETag `d37c91565b08ce1f432a46e11351751e-1948`, 16,339,546,533 bytes), fetched by
  range reads with per-member CRC checks (`scripts/navmr_fetch_videos.py`). Media and per-row outputs stay
  private (Charades licence).
- Every row is evaluated; there is no sampling. The OOD split repeats each distinct negative 2-3 times
  (3,720 rows, 1,550 distinct query-video pairs). Each distinct pair is run once and carries its repeat
  count as a weight, so weighted rates use the paper's 3,720-row denominator. The run file
  `test/rows.jsonl` holds 8,990 rows (3,720 pos, 3,720 ID, 1,550 OOD), SHA-256
  `5c5984f8d8228db36b350f9db02abc79bbcf8259aa37a5423c3ac4a71833cfa9`.

## 3. System under test (frozen)

- Code: the repository commit named at the freeze line; the runner `scripts/navmr_run.py` runs inside
  the image built from that commit and calls `video_search.grounding` (the module behind `POST /ground`).
- Grounding model: `qwen3-vl-32b` on ASU Voyager (`https://openai.rc.asu.edu/v1`), hosted and unpinned;
  public weights `Qwen/Qwen3-VL-32B-Instruct`. Native `video_url` input.
- Rescue verifier: `openai/gpt6_1_sol` on ASU CreateAI (`https://api-main.aiml.asu.edu/v1`), hosted and
  unpinned, `VISION_SCHEMA_ROOT=object`, the app's `Client.verify` with 8 frames.
- Harness: `localize-decide-rescue-v1`, prompts `qwen-native-grounding-v1`, clip policy
  `h264-crf28-max640-noaudio-v1`, temperature 0, 256 max tokens, rescue window = localized interval ± 1 s.
- Each video is one clip over [0, duration). Rescue: **on** (`verify`), chosen on dev by the rule in section 6.

## 4. Arms

All arms come from the same recorded calls:

| Arm | Definition |
| --- | --- |
| **H** (claim) | The harness as frozen in section 6. |
| D0 | Grounding prompt alone: the localize reply's interval, or no answer when it gave none. |
| D1 | Direct self-rejection: the decide reply alone (its own interval or "not present"). |
| H0 | Harness without rescue: presence from decide, boundaries from localize. |
| Published | Table 2 of the paper, copied verbatim (UniVTG, CG-DETR, QD-DETR and their -SVM, -NA variants). |

## 5. Metrics and statistics

- Positives: R1@0.3, R1@0.5, R1@0.7 (temporal IoU of the single answer with the annotated window); mIoU.
  A rejected positive scores IoU 0.
- Negatives: rejection accuracy RA_ID and RA_OOD = share of negative rows with no answer. RA_OOD is
  weighted by the repeat count (matches the paper's denominator); RA_OOD_distinct counts each distinct
  pair once and is reported beside it.
- Balanced scores: balanced_ID = (R1@0.5 + RA_ID) / 2 and balanced_OOD = (R1@0.5 + RA_OOD) / 2.
  The paper reports no single score; these are computed the same way for the published rows from
  their reported numbers.
- A row with an error (after the client's own retries and the resume rule) counts against the system:
  a miss on a positive, a non-rejection on a negative.
- 95 % CIs: video-grouped percentile bootstrap, 2,000 replicates, seed 20261213. Paired differences
  between arms use the same replicates. Published numbers are fixed points (no CI available).

## 6. Rescue choice on dev (made before the freeze)

Rule fixed in advance: keep rescue on only if, on dev, H's balanced_ID is not lower than H0's and
H's RA_ID is no more than 1 point below H0's; otherwise freeze rescue off.

Dev set: 160 seeded Charades-STA **train**-split videos (seed `navmr-dev-v1`, the 20 earlier pilot
videos excluded): 359 positives, 359 ID negatives, 224 OOD negatives, all through the same container
runner. 2,328 ledgered calls in two passes (section 6.1). Percent; 95 % video-bootstrap CIs in
`.codex-backups/navmr/dev/dev-score-final.json` (private).

| Arm | R1@0.5 | R1@0.7 | mIoU | RA_ID | RA_OOD | balanced_ID |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| D0 | 67.41 | 42.62 | 58.26 | 22.84 | 47.77 | 45.13 |
| D1 | 52.92 | 32.87 | 46.95 | 88.02 | 100.00 | 70.47 |
| H0 | 57.38 | 35.93 | 49.40 | 88.02 | 100.00 | 72.70 |
| H (rescue on) | 61.28 | 38.16 | 52.64 | 87.19 | 100.00 | 74.23 |

H − H0: balanced_ID +1.53 [+0.41, +2.80]; RA_ID −0.84 [−1.99, 0.00]. Both conditions hold, so
**rescue stays on** for the test run.

### 6.1 Dev findings applied before the freeze

- **Token cap 60 → 256.** In pass 1, 21 rows ended with `finish_reason: length`: asked *when*, the model
  wrote a long refusal ("The given query does not match any content in the video…") and hit the 60-token
  cap. The cap is now 256. All 21 rows completed on re-run; rows that had finished under 60 tokens are
  unaffected (greedy decoding stops at the same place).
- **HTTP 503** (6 rows): gateway "upstream connect error"; all succeeded on re-run. They stay in the
  transport class.
- **HTTP 403** (4 rows, all from one video, `3U1SS`): the gateway's web filter returns an HTML error page
  for that clip, and it did so again on re-run. This is content-triggered and repeatable, so 403 is **not**
  a transport error: such rows count as errors against every arm. On dev this cost 2 positives and 2 ID
  negatives.
- **OOD repeats**: see section 2 (weights).

## 7. Pre-declared claims (wording map)

- **C1, primary.** If H's balanced_ID CI lower bound exceeds the best published balanced_ID
  (CG-DETR-SVM, 63.35): "On the NA-VMR Charades-STA test, the grounded harness beats every published
  NA-VMR result on the in-domain balanced score." Otherwise: "does not beat the published NA-VMR state of
  the art on the in-domain balanced score."
- **C2, per metric vs UniVTG-NA** (best published negative-aware model; 55.54 / 35.11 / 64.11 / 100.00):
  for R1@0.5, R1@0.7 and RA_ID, say "above" only when the CI lower bound is above the published value,
  "below" only when the CI upper bound is below it, else "not distinguishable".
- **C3, harness contribution.** If the H − D1 CI on balanced_ID lies above zero: "the harness improves on
  the same grounding model used directly". If it includes zero: "no measured gain over direct use". If it
  lies below zero: "the direct use is better" (reported first).
- **C4.** RA_OOD is reported against the published 100.00; no claim beyond the number.
- No sentence stronger than these appears in the report. The comparison class from section 1 is stated
  next to every claim.

## 8. Execution rules

- One shot. No prompt, model, parser, rule or threshold changes after the first test call.
- Durable ledger: every logical model call is reserved before it is sent; cap 30,000 calls (estimate:
  17,980 grounding calls for 8,990 rows plus about 4,000 rescue checks at the dev rate of 0.44 per row).
- Resume: an interrupted run continues from its append-only records. Rows whose latest record is a
  transport-class error (no HTTP status, 429, or 5xx after the client's three attempts) may be re-run once
  in a final pass (`--retry-transport-errors`). Model-level failures (unparseable replies, schema
  failures, truncated replies) and HTTP 4xx other than 429 (including the gateway's 403 filter page) are
  recorded and never retried.
- Concurrency: 8 worker threads.

## 9. Known limits (disclosed in advance)

- Hosted, unpinned models: a later rerun may differ.
- The grounding model may have seen Charades-STA training annotations during its own training; its
  developers report Charades-STA as an evaluation set.
- The published numbers are taken from the paper, not re-run here.
- In-domain negatives are shuffled queries; some may truly occur in the assigned video (label noise
  affects every system equally).
- The system is zero-shot and hosted; the specialists are supervised and local. Cost and latency are
  reported, not compared as a claim.

## Freeze

Frozen on 13 December 2026 before the first test call. The commit that holds this file and the file's
SHA-256 are recorded in DECISIONS.md (a file cannot hold its own hash). Test media: 1,334 videos, all
present, every video stream starting at 0.000 s.
