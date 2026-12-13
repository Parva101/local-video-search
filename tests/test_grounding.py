import base64
import subprocess

import pytest

from video_search import grounding, media
from video_search.vlm import VLMError

from test_vlm import endpoint


def reply(text, finish="stop", model="qwen3-vl-32b-instruct"):
    return {"model": model, "choices": [{"finish_reason": finish, "message": {"content": text}}],
            "usage": {"prompt_tokens": 2100, "completion_tokens": 12}}


@pytest.mark.parametrize("text, expected", [
    ("13.0 - 17.4 seconds", ("interval", 13.0, 17.4)),
    ("10 to 16s", ("interval", 10.0, 16.0)),
    ("0.0 – 10.0 seconds", ("interval", 0.0, 10.0)),
    ("2.5 - 2.5 seconds", ("interval", 2.5, 2.5)),
    ("not present", ("absent",)),
    ("Not present.", ("absent",)),
    ("There are none.", ("no_interval",)),
    ("The given query does not occur in the video.", ("no_interval",)),
    ("not present, maybe 1 - 2 seconds", ("conflict",)),
    ("17 - 13 seconds", ("invalid_interval",)),
])
def test_parse_reply_classifies_without_repair(text, expected):
    parsed = grounding.parse_reply(text)
    assert parsed["kind"] == expected[0]
    if expected[0] == "interval":
        assert (parsed["start_seconds"], parsed["end_seconds"]) == expected[1:]


def test_to_source_shifts_and_records_clamping():
    assert grounding.to_source({"start_seconds": 1.0, "end_seconds": 4.0}, 10.0, 40.0) == {
        "start_seconds": 11.0, "end_seconds": 14.0, "clamped_to_clip": False}
    clamped = grounding.to_source({"start_seconds": 24.0, "end_seconds": 33.0}, 0.0, 32.4)
    assert clamped == {"start_seconds": 24.0, "end_seconds": 32.4, "clamped_to_clip": True}


def test_rescue_window_pads_inside_the_recording():
    assert grounding.rescue_window({"start_seconds": 0.5, "end_seconds": 3.0}, 30.0) == (0.0, 4.0)
    assert grounding.rescue_window({"start_seconds": 29.5, "end_seconds": 30.0}, 30.0) == (28.5, 30.0)
    with pytest.raises(ValueError):
        grounding.rescue_window({"start_seconds": 31.5, "end_seconds": 32.0}, 30.0)


LOC = {"kind": "interval", "start_seconds": 2.0, "end_seconds": 6.0}
DEC = {"kind": "interval", "start_seconds": 1.0, "end_seconds": 5.0}


@pytest.mark.parametrize("localized, decided, rescue, status, reason, source", [
    (LOC, DEC, None, "match", "decided_present", "localize"),
    ({"kind": "no_interval"}, DEC, None, "match", "decided_present", "decide"),
    (LOC, {"kind": "absent"}, None, "no_match", "decided_absent", None),
    (LOC, {"kind": "absent"}, "match", "match", "rescued_by_verifier", "localize"),
    (LOC, {"kind": "absent"}, "insufficient_evidence", "no_match", "decided_absent_rescue_insufficient_evidence", None),
    ({"kind": "no_interval"}, {"kind": "absent"}, None, "no_match", "decided_absent", None),
    (LOC, {"kind": "no_interval"}, None, "insufficient_evidence", "decide_no_interval", None),
    (LOC, {"kind": "conflict"}, None, "insufficient_evidence", "decide_conflict", None),
])
def test_decide_takes_presence_from_decide_and_bounds_from_localize(localized, decided, rescue, status, reason, source):
    outcome = grounding.decide(localized, decided, rescue)
    assert (outcome["status"], outcome["reason"], outcome.get("interval_source")) == (status, reason, source)
    assert (outcome["interval"] is None) == (status != "match")


class FakeClient:
    def __init__(self, localize, decide):
        self.replies = {"localize": localize, "decide": decide}
        self.calls = []

    def ask(self, clip, prompt, task):
        self.calls.append((task, prompt))
        return {"text": self.replies[task], "trace": {"task": task}}


def test_ground_clip_calls_rescue_only_for_a_refused_localized_interval():
    rescued = []

    def rescue(interval):
        rescued.append(interval)
        return {"id": "v1", "result": {"status": "match"}}

    absent = grounding.ground_clip(FakeClient("3.0 - 6.0 seconds", "not present"), b"clip", "a person sits", 10.0, 40.0, rescue)
    assert absent["status"] == "match" and absent["reason"] == "rescued_by_verifier"
    assert rescued == [{"start_seconds": 13.0, "end_seconds": 16.0, "clamped_to_clip": False}]
    assert absent["interval"] == {"start_seconds": 13.0, "end_seconds": 16.0, "clamped_to_clip": False}
    assert absent["rescue_verification_id"] == "v1"
    present = grounding.ground_clip(FakeClient("3.0 - 6.0 seconds", "2.0 - 5.0 seconds"), b"clip", "a person sits", 0.0, 30.0, rescue)
    assert present["status"] == "match" and len(rescued) == 1
    refused = grounding.ground_clip(FakeClient("There are none.", "not present"), b"clip", "a person sits", 0.0, 30.0, rescue)
    assert refused["status"] == "no_match" and len(rescued) == 1
    client = FakeClient("1 - 2 seconds", "not present")
    assert grounding.ground_clip(client, b"clip", "it's a cup", 0.0, 30.0)["status"] == "no_match"
    assert [task for task, _ in client.calls] == ["localize", "decide"]
    assert "'it's a cup'" in client.calls[0][1]
    with pytest.raises(ValueError):
        grounding.ground_clip(client, b"clip", " ", 0.0, 30.0)


def test_grounding_client_sends_video_and_validates_reply():
    with endpoint([(200, reply("13.0 - 17.4 seconds"))]) as (url, history):
        result = grounding.GroundingClient(url, "secret-key", "qwen3-vl-32b").ask(b"\x00mp4", "when?", "localize")
    body = history[0]["body"]
    assert body["model"] == "qwen3-vl-32b" and body["temperature"] == 0 and body["max_tokens"] == grounding.MAX_TOKENS
    video, text = body["messages"][0]["content"]
    assert video["type"] == "video_url" and base64.b64decode(video["video_url"]["url"].split(",", 1)[1]) == b"\x00mp4"
    assert text == {"type": "text", "text": "when?"}
    assert history[0]["headers"]["Authorization"] == "Bearer secret-key"
    assert result["text"] == "13.0 - 17.4 seconds" and result["trace"]["model_served"] == "qwen3-vl-32b-instruct"
    with endpoint([(200, reply("13.0 - 17.4 seconds", finish="length"))]) as (url, _):
        with pytest.raises(VLMError) as error:
            grounding.GroundingClient(url, None, "qwen3-vl-32b").ask(b"x", "when?", "localize")
    assert error.value.code == "invalid_grounding_response"


def test_grounding_client_retries_transient_errors_only():
    with endpoint([(400, {"error": "bad"})]) as (url, history):
        with pytest.raises(VLMError) as error:
            grounding.GroundingClient(url, "secret-key", "m").ask(b"x", "when?", "decide")
    assert len(history) == 1 and error.value.code == "grounding_request_failed" and error.value.details["status"] == 400
    with endpoint([(503, {"error": "busy"}), (200, reply("not present"))]) as (url, history):
        assert grounding.GroundingClient(url, None, "m").ask(b"x", "when?", "decide")["text"] == "not present"
    assert len(history) == 2


def test_grounding_client_rejects_bad_configuration():
    for args in (("", None, "m"), ("http://127.0.0.1:1/v1", None, ""), ("ftp://host/v1", None, "m"),
                 ("http://user:pw@host/v1", None, "m"), ("http://127.0.0.1:1/v1", "a\nb", "m")):
        with pytest.raises(VLMError):
            grounding.GroundingClient(*args)


def test_encode_clip_makes_a_short_h264_clip_starting_at_zero(tmp_path):
    source = tmp_path / "source.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x240:rate=10:duration=6",
                    "-vf", "setpts=PTS+2/TB", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True, timeout=60)
    metadata = media.probe(source)
    clip = grounding.encode_clip(source, metadata, 1.0, 4.0)
    target = tmp_path / "clip.mp4"
    target.write_bytes(clip)
    clip_metadata = media.probe(target)
    assert clip_metadata["source_start_seconds"] == pytest.approx(0.0, abs=0.11)
    assert clip_metadata["duration_seconds"] == pytest.approx(3.0, abs=0.21)
    for start, end in ((-1.0, 2.0), (2.0, 1.0), (0.0, 99.0)):
        with pytest.raises(media.MediaError):
            grounding.encode_clip(source, metadata, start, end)


def test_encoded_clip_time_zero_is_the_requested_source_time(tmp_path):
    from PIL import ImageChops, ImageStat
    from video_search import frames
    source = tmp_path / "counter.mp4"
    # Each second has its own solid colour, after a 2 s stream origin, so the first clip frame names its source second.
    colours = ["red", "green", "blue", "yellow", "white", "black"]
    inputs = [arg for colour in colours for arg in ("-f", "lavfi", "-i", f"color=c={colour}:s=64x64:r=10:d=1")]
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", *inputs, "-filter_complex",
                    "".join(f"[{i}:v]" for i in range(len(colours))) + f"concat=n={len(colours)}:v=1:a=0,setpts=PTS+2/TB",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", str(source)], check=True, timeout=60)
    metadata = media.probe(source)
    target = tmp_path / "clip.mp4"
    target.write_bytes(grounding.encode_clip(source, metadata, 3.0, 5.0))
    first, _ = frames.sample_window(target, media.probe(target), 0.0, 0.5, sample_count=1)
    expected = [frames.sample_window(source, metadata, second + 0.05, second + 0.5, sample_count=1)[0][0] for second in range(6)]
    distance = [sum(ImageStat.Stat(ImageChops.difference(first[0].resize((64, 64)), image)).mean) for image in expected]
    assert distance.index(min(distance)) == 3


def test_grounded_span_covers_short_scopes_whole_and_centres_long_ones():
    from video_search.evidence import grounded_span
    window = {"start_seconds": 40.0, "end_seconds": 50.0}
    assert grounded_span(window, 120.0) == (0.0, 120.0)
    assert grounded_span(window, 3600.0) == (15.0, 75.0)
    assert grounded_span({"start_seconds": 0.0, "end_seconds": 10.0}, 3600.0) == (0.0, 60.0)
    assert grounded_span({"start_seconds": 3590.0, "end_seconds": 3600.0}, 3600.0) == (3540.0, 3600.0)
    assert grounded_span(window, 3600.0, 30.0, 100.0) == (30.0, 100.0)
    assert grounded_span({"start_seconds": 900.0, "end_seconds": 910.0}, 3600.0, 600.0, 1200.0) == (875.0, 935.0)
