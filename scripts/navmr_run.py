"""Run the grounded harness over NA-VMR Charades-STA rows (resumable, ledgered, append-only).

Each row runs the shipped `video_search.grounding` harness on the whole video: one encoded clip per
video, a localize call and a decide call, and the frame verifier as rescue when the decide call
refuses a localized interval. Every reply is recorded, so the scorer derives every arm from one run.

Keys come from the environment (GROUNDING_API_KEY, VERIFIER_API_KEY), never from arguments.
Media and outputs are private: the Charades license forbids redistribution.
"""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import sys
import threading
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from video_search import analysis, grounding, media
from video_search.vlm import Client, VLMError

TRANSPORT_CODES = {"grounding_request_failed", "vlm_request_failed"}


class BudgetExhausted(RuntimeError):
    pass


class Ledger:
    """Reserve each logical model call before sending it; never refund a reservation."""

    def __init__(self, path, cap):
        self.path, self.cap, self.lock = Path(path), cap, threading.Lock()
        self.count = sum(1 for _ in self.path.open(encoding="utf-8")) if self.path.exists() else 0

    def reserve(self, task, key):
        with self.lock:
            if self.count >= self.cap:
                raise BudgetExhausted(f"Ledger cap {self.cap} reached")
            self.count += 1
            with self.path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"n": self.count, "t": time.time(), "task": task, "row": key}) + "\n")


class LedgeredGrounding:
    def __init__(self, client, ledger):
        self.client, self.ledger, self.key = client, ledger, None

    def ask(self, clip, prompt, task):
        self.ledger.reserve(task, self.key)
        return self.client.ask(clip, prompt, task)


def row_key(row):
    return f"{row['kind']}|{row['qid']}|{row['vid']}"


def transport_error(record):
    return "error" in record and record["error"].get("code") in TRANSPORT_CODES and (
        record["error"].get("status") in (None, 429) or (record["error"].get("status") or 0) >= 500)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", required=True, type=Path)
    parser.add_argument("--media", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--ledger", required=True, type=Path)
    parser.add_argument("--cap", required=True, type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--grounding-url", required=True)
    parser.add_argument("--grounding-model", required=True)
    parser.add_argument("--verifier-url", required=True)
    parser.add_argument("--verifier-model", required=True)
    parser.add_argument("--verifier-schema-root", default="object", choices=("union", "object"))
    parser.add_argument("--rescue", default="verify", choices=grounding.RESCUE_MODES)
    parser.add_argument("--retry-transport-errors", action="store_true",
                        help="Re-run rows whose latest record is a transport-class error (protocol resume rule)")
    args = parser.parse_args()

    rows = [json.loads(line) for line in args.rows.read_text(encoding="utf-8").splitlines() if line.strip()]
    latest = {}
    if args.out.exists():
        for line in args.out.read_text(encoding="utf-8").splitlines():
            record = json.loads(line)
            latest[record["key"]] = record
    todo = [row for row in rows if row_key(row) not in latest
            or (args.retry_transport_errors and transport_error(latest[row_key(row)]))]
    by_video = defaultdict(list)
    for row in todo:
        by_video[row["vid"]].append(row)
    print(json.dumps({"event": "start", "rows": len(rows), "todo": len(todo), "videos": len(by_video)}), flush=True)

    ledger = Ledger(args.ledger, args.cap)
    verifier = Client(args.verifier_url, os.environ.get("VERIFIER_API_KEY") or None, args.verifier_model, "hosted-unpinned",
                      schema_root=args.verifier_schema_root)
    write_lock = threading.Lock()
    done = [0]

    def write(record):
        with write_lock, args.out.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
            done[0] += 1
            if done[0] % 50 == 0:
                print(json.dumps({"event": "progress", "done": done[0], "todo": len(todo), "ledger": ledger.count}), flush=True)

    def process(video, video_rows):
        client = LedgeredGrounding(grounding.GroundingClient(args.grounding_url, os.environ.get("GROUNDING_API_KEY") or None,
                                                             args.grounding_model), ledger)
        path = args.media / f"{video}.mp4"
        try:
            metadata = media.probe(path)
            duration = metadata["duration_seconds"]
            clip = grounding.encode_clip(path, metadata, 0.0, duration)
        except media.MediaError as exc:
            for row in video_rows:
                write({"key": row_key(row), **row, "error": {"code": exc.code, "message": str(exc), "details": exc.details}})
            return
        for row in video_rows:
            client.key = row_key(row)
            captured = {}

            def rescue(interval, row=row):
                start, end = grounding.rescue_window(interval, duration)
                ledger.reserve("rescue_verify", row_key(row))
                images, samples = analysis.inspect_frames(path, metadata, start, end)
                try:
                    result = verifier.verify(row["query"], images, samples, start, end)
                finally:
                    for image in images:
                        image.close()
                captured.update(window=[start, end], status=result["status"], intervals=result["intervals"],
                                observation=result["observation"], trace=result["_trace"])
                return {"id": None, "result": result}

            try:
                result = grounding.ground_clip(client, clip, row["query"], 0.0, duration,
                                               rescue=rescue if args.rescue == "verify" else None)
                write({"key": row_key(row), **row, "duration_probe": duration, "result": result, "rescue": captured or None})
            except (VLMError, media.MediaError) as exc:
                write({"key": row_key(row), **row, "duration_probe": duration, "rescue": captured or None,
                       "error": {"code": exc.code, "message": str(exc), "status": exc.details.get("status"),
                                 "details": {k: v for k, v in exc.details.items() if k != "response_body"},
                                 "response_body": str(exc.details.get("response_body"))[:1000]}})

    with ThreadPoolExecutor(args.workers) as pool:
        futures = [pool.submit(process, video, video_rows) for video, video_rows in sorted(by_video.items())]
        for future in futures:
            future.result()
    print(json.dumps({"event": "finished", "written": done[0], "ledger": ledger.count}), flush=True)


if __name__ == "__main__":
    main()
