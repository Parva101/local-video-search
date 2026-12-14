# Local Video Search

Search your own video archive and find the moment you ask for. Point the app at a folder of recordings, or upload from the browser. It indexes them on your machine, then answers text or image questions with timestamped intervals that you can play and check.

## What you can do

- **Ask in plain words** ("a person closes the book") or attach a reference image.
- **Search three ways**: what the frames look like (SigLIP2, local), what a model wrote about each window (descriptions), and what people said (local Whisper speech-to-text, or your own SRT/VTT subtitles).
- **Find the exact moment** with a video model (grounding). It can also say "not present" instead of always guessing.
- **Check every answer**: each result links to the source footage at the cited time. A vision model can re-check the frames.
- **Scope by date** ("today", "last 7 days") and **count occurrences** (experimental).

## Quick start

You need Docker with Compose. No GPU is needed.

```sh
git clone https://github.com/Parva101/local-video-search.git
cd local-video-search
cp .env.example .env          # then set VIDEO_DIRECTORY to an absolute folder path
docker compose up --build -d --wait
docker compose run --rm --no-deps worker python -m video_search.encoder download
docker compose run --rm --no-deps worker python -m video_search.text_encoder download
```

Open http://localhost:8000. Upload a video, press **Build visual index**, and ask a question. With no model endpoint and no API key, the browser offers visual similarity search and (for videos with audio) local speech search. Descriptions, model-checked answers, counting and grounding need a model endpoint.

Optional local models: `python -m video_search.speech download` (speech search) and `python -m video_search.reranker download` (reranking), run the same way.

## Connect a model (optional)

Descriptions, frame checks and grounding use a model endpoint that you choose: an OpenAI-compatible chat API that accepts images (grounding also needs video input). The client sends vLLM-style fields (`chat_template_kwargs`, `seed`); the setups below were tested, and other providers may reject those fields. Set the endpoint in `.env`, then run `docker compose up -d --wait` again.

| Feature | Settings | Tested with |
| --- | --- | --- |
| Descriptions and frame checks | `QWEN_BASE_URL`, `QWEN_API_KEY`, `QWEN_MODEL_ID`, `QWEN_REVISION` | vLLM serving Qwen3.6-27B; a local Qwen3-VL-4B server; hosted GPT-6.1 (set `VISION_SCHEMA_ROOT=object` for strict OpenAI-style endpoints) |
| Find the exact moment (grounding) | `GROUNDING_BASE_URL`, `GROUNDING_API_KEY`, `GROUNDING_MODEL_ID` | Hosted Qwen3-VL-32B-Instruct. The endpoint must accept `video_url` input (vLLM does for Qwen3-VL); only the hosted setup was tested. |
| Hosted Gemma (ASU accounts) | `VISION_PROVIDER=gemma`, `VOYAGER_API_KEY` | gemma4-31b-it |

The endpoint receives sampled frames (and short clips, for grounding). Choose one you trust with your footage. Your keys stay on the server.

## Result: finding a moment, or saying it is not there

<!-- NAVMR-RESULT -->
We tested the grounded harness on NA-VMR: Charades-STA with negative queries, where the right answer can be "not in this video" (WACV 2025). The protocol was frozen and pushed before the first test call: [research/navmr-protocol-2026-12-13.md](research/navmr-protocol-2026-12-13.md). The run covered all 8,990 test rows.

**Comparison class:** our system is zero-shot and uses hosted models (Qwen3-VL-32B, with GPT-6.1 as the rescue verifier). The published systems are supervised specialists trained on Charades-STA.

| System | R1@0.5 | R1@0.7 | In-domain rejection | Balanced score |
| --- | ---: | ---: | ---: | ---: |
| **Grounded harness (ours)** | **55.75** [53.6, 57.8] | **32.93** [31.0, 34.8] | **93.04** [92.1, 93.9] | **74.40** [73.2, 75.5] |
| Same model used directly (ours) | 50.65 | 28.41 | 93.63 | 72.14 |
| UniVTG-NA (published) | 55.54 | 35.11 | 64.11 | 59.83 |
| Best published balanced score (CG-DETR-SVM) | | | | 63.35 |

- On the in-domain balanced score, the grounded harness beats every published NA-VMR result: the lower bound of its 95 % interval is 73.2, against 63.35.
- The harness improves on the same model used directly by +2.26 points [+1.7, +2.8].
- Its boundaries are not better than the specialists': R1@0.5 cannot be told apart from UniVTG-NA, and R1@0.7 is lower. Most of the gain is in saying "not there" correctly.
- Out-of-domain rejection is 99.60 against a published 100.

Full results and limits: [research/navmr-results-2026-12-13.md](research/navmr-results-2026-12-13.md). The hosted models are not pinned, and the grounding model may have seen Charades-STA during its own training.

## Limits

- A single-user local service. Do not publish its port without access control.
- Answers come from sampled frames, short clips and transcript estimates. They are evidence to check, not proof that an event is absent, and counts are observed counts.
- A hosted model can change without notice. Every result records the model name and revision label you set.

## More

- [Full reference](docs/REFERENCE.md): every API, setting, limit and earlier research result.
- [Sample questions](docs/SAMPLE-QUESTIONS.md) with the exact API JSON.
- [Security notes](docs/SECURITY.md) and [changelog](CHANGELOG.md).
- Tests: `docker compose --profile test run --build --rm test`.

MIT license.
