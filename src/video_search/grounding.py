"""Grounded harness: native video grounding plus a separate presence decision.

A vision-language grounding model (for example Qwen3-VL served by vLLM) receives a short video clip
twice. The localize call asks only *when* the query happens; the decide call may answer "not present".
The harness keeps the localize call's boundaries and the decide call's presence decision: separating
the two questions measured better boundaries than asking for both at once. An optional rescue step
asks the configured frame verifier to check a localized interval that the decide call refused.

Times in replies are clip-relative seconds. They are parsed strictly, never repaired, and mapped back
to source-relative seconds. Clips stay short (GROUNDING_MAX_SECONDS) so one request covers them.
"""

import base64
import hashlib
import json
import logging
import math
from pathlib import Path
import re
import subprocess
import tempfile
import time
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import ProxyHandler, Request, build_opener
from uuid import uuid4

from video_search import media
from video_search.vlm import VLMError, _RejectRedirects, _reject_constant

HARNESS_VERSION = "localize-decide-rescue-v1"
PROMPT_VERSION = "qwen-native-grounding-v1"
CLIP_POLICY = "h264-crf28-max640-noaudio-v1"
MAX_CLIP_SECONDS = 180.0
MAX_CLIP_BYTES = 24 * 1024 * 1024
MAX_RESPONSE = 64 * 1024
MAX_TOKENS = 256
RESCUE_MODES = ("off", "verify")
RESCUE_PAD_SECONDS = 1.0
LOCALIZE_PROMPT = ("Give the query: '{query}', when does the described content occur in the video? "
                   "Answer with the start and end time in seconds, formatted as 'start - end seconds'.")
DECIDE_PROMPT = ("Give the query: '{query}'. Does the described content occur in the video? If it does not occur, "
                 "answer exactly 'not present'. If it occurs, answer with the start and end time in seconds, "
                 "formatted as 'start - end seconds'.")
_NUMBER = r"(\d+(?:\.\d+)?)"
_INTERVAL = re.compile(_NUMBER + r"\s*(?:s|sec|secs|seconds)?\s*(?:-|–|—|to)\s*" + _NUMBER)
logger = logging.getLogger("video_search")


def spec(settings, rescue):
    return {"harness_version": HARNESS_VERSION, "prompt_version": PROMPT_VERSION, "clip_policy": CLIP_POLICY,
            "model_id": settings.grounding_model_id, "revision": settings.grounding_revision,
            "temperature": 0, "max_tokens": MAX_TOKENS, "rescue": rescue}


def parse_reply(text):
    """Classify one reply: an interval, an explicit 'not present', a free-text refusal, or a conflict."""
    if not isinstance(text, str):
        raise ValueError("Grounding reply must be text")
    found = _INTERVAL.search(text)
    absent = "not present" in text.lower()
    if found and absent:
        return {"kind": "conflict"}
    if absent:
        return {"kind": "absent"}
    if not found:
        return {"kind": "no_interval"}
    start, end = float(found.group(1)), float(found.group(2))
    if not (math.isfinite(start) and math.isfinite(end)) or start > end:
        return {"kind": "invalid_interval", "start_seconds": start, "end_seconds": end}
    return {"kind": "interval", "start_seconds": start, "end_seconds": end}


def to_source(parsed, clip_start, clip_end):
    """Map clip-relative bounds to the source; clamp only to the clip and record that it happened."""
    duration = clip_end - clip_start
    start, end = min(parsed["start_seconds"], duration), min(parsed["end_seconds"], duration)
    return {"start_seconds": clip_start + start, "end_seconds": clip_start + end,
            "clamped_to_clip": start != parsed["start_seconds"] or end != parsed["end_seconds"]}


def rescue_window(interval, duration):
    """The frame verifier checks the localized interval plus one second of context on each side."""
    start = max(0.0, interval["start_seconds"] - RESCUE_PAD_SECONDS)
    end = min(duration, interval["end_seconds"] + RESCUE_PAD_SECONDS)
    if not start < end:
        raise ValueError("Rescue window must be a positive interval inside the recording")
    return start, end


def decide(localized, decided, rescue_status=None):
    """Combine the two replies (and an optional rescue verdict) into one status and interval.

    Presence comes from the decide reply; boundaries come from the localize reply when it gave one.
    A refused decide reply with a localized interval is a match only if the rescue verifier says match.
    """
    if decided["kind"] in {"conflict", "invalid_interval", "no_interval"}:
        return {"status": "insufficient_evidence", "reason": f"decide_{decided['kind']}", "interval": None}
    if decided["kind"] == "interval":
        source = localized if localized["kind"] == "interval" else decided
        return {"status": "match", "reason": "decided_present", "interval": source,
                "interval_source": "localize" if source is localized else "decide"}
    if localized["kind"] == "interval" and rescue_status == "match":
        return {"status": "match", "reason": "rescued_by_verifier", "interval": localized, "interval_source": "localize"}
    return {"status": "no_match", "reason": "decided_absent" if rescue_status is None else f"decided_absent_rescue_{rescue_status}",
            "interval": None}


def encode_clip(path, metadata, start, end):
    """Re-encode [start, end) of the source video stream to a small H.264 MP4 whose time zero is `start`."""
    origin = float(metadata["source_start_seconds"])
    stream = metadata["video_stream_index"]
    if not all(math.isfinite(v) for v in (origin, start, end)) or not 0 <= start < end <= float(metadata["duration_seconds"]):
        raise media.MediaError("clip_interval", "Clip interval must be finite and inside the source", path=str(path), start=start, end=end)
    if end - start > MAX_CLIP_SECONDS:
        raise media.MediaError("clip_too_long", "Grounding clips are limited to 180 seconds", path=str(path), start=start, end=end)
    with tempfile.TemporaryDirectory(prefix="ground-") as scratch:
        target = Path(scratch) / "clip.mp4"
        # -seek_timestamp makes -ss an absolute stream timestamp (as in frames.py); without it ffmpeg
        # offsets -ss by the file start and a nonzero origin would shift every grounded time.
        command = ["ffmpeg", "-hide_banner", "-nostdin", "-loglevel", "error", "-seek_timestamp", "1",
                   "-ss", f"{origin + start:.6f}", "-i", str(path),
                   "-t", f"{end - start:.6f}", "-map", f"0:{stream}", "-an", "-sn", "-dn", "-c:v", "libx264", "-preset", "veryfast",
                   "-crf", "28", "-vf", "scale=w='min(640,iw)':h='min(640,ih)':force_original_aspect_ratio=decrease,"
                   "scale=trunc(iw/2)*2:trunc(ih/2)*2", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-threads", "2", str(target)]
        try:
            result = subprocess.run(command, capture_output=True, timeout=120)
        except FileNotFoundError as exc:
            raise media.MediaError("missing_ffmpeg", "ffmpeg is not installed or is not on PATH.", path=str(path)) from exc
        except subprocess.TimeoutExpired as exc:
            raise media.MediaError("clip_timeout", "Clip encoding exceeded 120 seconds.", path=str(path), start=start, end=end) from exc
        if result.returncode != 0 or not target.exists():
            raise media.MediaError("clip_failed", "Clip encoder rejected the source.", path=str(path), start=start, end=end,
                                   exit_code=result.returncode, stderr=result.stderr.decode("utf-8", "replace")[-4096:])
        data = target.read_bytes()
    if not data or len(data) > MAX_CLIP_BYTES:
        raise media.MediaError("clip_size", "Encoded clip is empty or larger than 24 MiB.", path=str(path), bytes=len(data))
    return data


class GroundingClient:
    """Minimal OpenAI-compatible chat client for video_url grounding requests."""

    def __init__(self, base_url, api_key, model_id, revision="hosted-unpinned"):
        if not base_url or not model_id:
            raise VLMError("grounding_not_configured", "Set GROUNDING_BASE_URL and GROUNDING_MODEL_ID to use grounding")
        try:
            url = urlsplit(base_url)
            url.port
        except ValueError as exc:
            raise VLMError("invalid_endpoint", "Grounding endpoint URL is invalid") from exc
        if (url.scheme not in {"http", "https"} or not url.hostname or url.username is not None or url.password is not None
                or url.query or url.fragment or base_url.strip() != base_url or (api_key and any(c in api_key for c in "\r\n"))):
            raise VLMError("invalid_endpoint", "Use an HTTP(S) grounding endpoint without credentials, query, or fragment")
        self.endpoint = base_url.rstrip("/") + "/chat/completions"
        self.api_key, self.model_id, self.revision = api_key, model_id, revision
        self.opener = build_opener(ProxyHandler({}), _RejectRedirects())

    def _clean(self, value):
        if isinstance(value, str) and self.api_key:
            return value.replace(self.api_key, "[redacted]")
        return value

    def ask(self, clip, prompt, task):
        request_id = str(uuid4())
        params = {"model": self.model_id, "task": task, "clip_bytes": len(clip)}
        payload = {"model": self.model_id, "temperature": 0, "max_tokens": MAX_TOKENS, "messages": [{"role": "user", "content": [
            {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + base64.b64encode(clip).decode("ascii")}},
            {"type": "text", "text": prompt}]}]}
        headers = {"Content-Type": "application/json", "X-Request-ID": request_id}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        request = Request(self.endpoint, data=json.dumps(payload).encode(), headers=headers)
        started = time.perf_counter()
        for attempt in range(3):
            status, body, upstream_id = None, "", None
            try:
                with self.opener.open(request, timeout=300) as response:
                    status, upstream_id = response.status, self._clean(response.headers.get("X-Request-ID"))
                    raw = response.read(MAX_RESPONSE + 1)
                if len(raw) > MAX_RESPONSE:
                    raise VLMError("response_too_large", "Grounding response exceeded 64 KiB", params=params, status=status,
                                   request_id=request_id, upstream_request_id=upstream_id)
                body = raw.decode("utf-8", errors="replace")
                break
            except HTTPError as exc:
                status, upstream_id = exc.code, self._clean(exc.headers.get("X-Request-ID"))
                body = exc.read(4096).decode("utf-8", errors="replace")
                exc.close()
                transient, failure = status == 429 or status >= 500, exc
            except (URLError, TimeoutError, ConnectionError) as exc:
                transient, failure = True, exc
                body = str(exc.reason) if isinstance(exc, URLError) else str(exc)
            if not transient or attempt == 2:
                raise VLMError("grounding_request_failed", "Grounding request failed", params=params, status=status,
                               response_body=self._clean(body)[:4096], request_id=request_id,
                               upstream_request_id=upstream_id, http_attempts=attempt + 1) from failure
            logger.warning("grounding_retry", extra={"fields": {"params": params, "status": status, "attempt": attempt + 1,
                           "response_body": self._clean(body)[:4096], "request_id": request_id}})
            time.sleep(0.5 * 2 ** attempt)
        details = {"params": params, "status": status, "response_body": self._clean(body)[:4096], "request_id": request_id,
                   "upstream_request_id": upstream_id, "http_attempts": attempt + 1}
        try:
            envelope = json.loads(body, parse_constant=_reject_constant)
            choice = envelope["choices"][0] if len(envelope["choices"]) == 1 else None
            if choice is None or choice["finish_reason"] != "stop" or not isinstance(choice["message"]["content"], str):
                raise ValueError("Grounding reply must be one complete text choice")
            text = choice["message"]["content"]
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise VLMError("invalid_grounding_response", "Grounding response was not one complete text reply", **details) from exc
        trace = {"request_id": request_id, "upstream_request_id": upstream_id, "model": self.model_id,
                 "model_served": self._clean(envelope.get("model")), "revision": self.revision, "usage": envelope.get("usage", {}),
                 "http_status": status, "http_attempts": attempt + 1, "elapsed_seconds": time.perf_counter() - started}
        logger.info("grounding_response", extra={"fields": {"params": params, "trace": trace, "response_body": self._clean(text)[:1000]}})
        return {"text": self._clean(text)[:1000], "trace": trace}


def ground_clip(client, clip, query, clip_start, clip_end, rescue=None):
    """Run the harness on one encoded clip. `rescue(interval) -> verification` is called only when needed."""
    if not isinstance(query, str) or not 1 <= len(query.strip()) <= 1000:
        raise ValueError("Grounding query must contain 1..1000 characters")
    localize = client.ask(clip, LOCALIZE_PROMPT.format(query=query), "localize")
    decide_reply = client.ask(clip, DECIDE_PROMPT.format(query=query), "decide")
    localized, decided = parse_reply(localize["text"]), parse_reply(decide_reply["text"])
    verification = None
    if rescue is not None and decided["kind"] == "absent" and localized["kind"] == "interval":
        verification = rescue(to_source(localized, clip_start, clip_end))
    outcome = decide(localized, decided, verification["result"]["status"] if verification else None)
    interval = to_source(outcome["interval"], clip_start, clip_end) if outcome["interval"] else None
    return {"status": outcome["status"], "reason": outcome["reason"], "interval": interval,
            "interval_source": outcome.get("interval_source"),
            "replies": {"localize": {**localize, "parsed": localized}, "decide": {**decide_reply, "parsed": decided}},
            "rescue_verification_id": verification["id"] if verification else None,
            "clip": {"start_seconds": clip_start, "end_seconds": clip_end, "bytes": len(clip),
                     "sha256": hashlib.sha256(clip).hexdigest()}}
