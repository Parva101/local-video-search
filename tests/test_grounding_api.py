from fastapi.testclient import TestClient

from video_search.api import create_app
from video_search.config import Settings
from video_search.worker import process_one
from test_grounding import reply
from test_vlm import endpoint, envelope


def imported(api, settings, video_file):
    api.post("/imports", json={"path": video_file.name})
    assert process_one(settings)
    return api.get("/recordings").json()[0]["id"]


def test_ground_requires_configuration_and_valid_spans(database_url, video_file):
    with TestClient(create_app(Settings(database_url, video_file.parent))) as api:
        recording = imported(api, Settings(database_url, video_file.parent), video_file)
        assert api.post("/ground", json={"recording_id": recording, "query": "red"}).status_code == 503
        assert api.get("/app-config").json()["grounding_enabled"] is False
    settings = Settings(database_url, video_file.parent, grounding_base_url="http://127.0.0.1:1/v1",
                        grounding_model_id="qwen3-vl-32b", grounding_rescue="off")
    with TestClient(create_app(settings)) as api:
        for body in ({"query": " "}, {"query": "red", "start_seconds": 1, "end_seconds": 1},
                     {"query": "red", "end_seconds": 181}, {"query": "red", "start_seconds": -1}):
            assert api.post("/ground", json={"recording_id": recording, **body}).status_code == 422
        assert api.post("/ground", json={"recording_id": recording, "query": "red", "end_seconds": 5}).status_code == 422
        assert api.post("/ground", json={"recording_id": "00000000-0000-0000-0000-000000000000", "query": "red"}).status_code == 404


def test_ground_saves_localize_bounds_with_decide_presence(database_url, video_file):
    with endpoint([(200, reply("0.5 - 1.5 seconds")), (200, reply("0.2 - 1.0 seconds"))]) as (url, calls):
        settings = Settings(database_url, video_file.parent, grounding_base_url=url, grounding_model_id="qwen3-vl-32b",
                            grounding_rescue="off")
        with TestClient(create_app(settings)) as api:
            recording = imported(api, settings, video_file)
            assert api.get("/app-config").json()["grounding_enabled"] is True
            response = api.post("/ground", json={"recording_id": recording, "query": "a red screen"})
            assert response.status_code == 200, response.text
            data = response.json()
            assert data["status"] == "match" and data["reason"] == "decided_present"
            assert data["interval"]["start_seconds"] == 0.5 and data["interval"]["end_seconds"] == 1.5
            assert data["interval_source"] == "localize" and data["rescue_verification_id"] is None
            assert [c["body"]["messages"][0]["content"][1]["text"].startswith("Give the query: 'a red screen'") for c in calls] == [True, True]
            assert calls[0]["body"]["messages"][0]["content"][0]["type"] == "video_url"
            saved = api.get(f"/groundings/{data['id']}").json()
            assert saved["spec"]["harness_version"] == "localize-decide-rescue-v1" and saved["spec"]["rescue"] == "off"
            assert saved["response"]["replies"]["decide"]["parsed"]["kind"] == "interval"
            assert api.get("/groundings/00000000-0000-0000-0000-000000000000").status_code == 404


def test_ground_rescue_uses_the_frame_verifier_and_links_its_check(database_url, video_file):
    match = {"status": "match", "intervals": [{"start_seconds": 0.5, "end_seconds": 1.5}], "observation": "Red fills the frame."}
    with endpoint([(200, reply("0.5 - 1.5 seconds")), (200, reply("not present"))]) as (ground_url, _), \
            endpoint([(200, envelope(match))]) as (verify_url, verify_calls):
        settings = Settings(database_url, video_file.parent, grounding_base_url=ground_url, grounding_model_id="qwen3-vl-32b",
                            qwen_base_url=verify_url)
        with TestClient(create_app(settings)) as api:
            recording = imported(api, settings, video_file)
            data = api.post("/ground", json={"recording_id": recording, "query": "a red screen"}).json()
            assert data["status"] == "match" and data["reason"] == "rescued_by_verifier"
            assert len(verify_calls) == 1
            check = api.get(f"/verifications/{data['rescue_verification_id']}").json()
            assert check["start_seconds"] == 0.0 and check["end_seconds"] == 2.0
    with endpoint([(200, reply("0.5 - 1.5 seconds")), (200, reply("not present"))]) as (ground_url, calls):
        settings = Settings(database_url, video_file.parent, grounding_base_url=ground_url, grounding_model_id="qwen3-vl-32b")
        with TestClient(create_app(settings)) as api:
            response = api.post("/ground", json={"recording_id": recording, "query": "a red screen"})
            assert response.status_code == 503 and response.json()["code"] == "vlm_not_configured"
            assert calls == []


def test_evidence_search_grounded_policy_grounds_the_candidate_recording(database_url, video_file):
    import os
    from pathlib import Path
    import pytest
    from video_search import analysis, store
    if os.environ.get("RUN_MODEL_TESTS") != "1":
        pytest.skip("Requires the installed text embedding model")
    with endpoint([(200, reply("0.4 - 1.2 seconds")), (200, reply("0.4 - 1.0 seconds"))]) as (url, calls):
        settings = Settings(database_url, video_file.parent, model_cache=Path(os.environ.get("MODEL_CACHE", "/models")),
                            grounding_base_url=url, grounding_model_id="qwen3-vl-32b", grounding_rescue="off",
                            qwen_base_url="http://127.0.0.1:1/v1")
        with TestClient(create_app(settings)) as api:
            recording = imported(api, settings, video_file)
            store.enqueue_description(database_url, recording, analysis.description_spec(settings))
            job = store.claim_job(database_url)
            samples = [{"requested_seconds": .1 + i * .2, "source_seconds": .1 + i * .2, "pts_seconds": .1 + i * .2} for i in range(8)]
            store.save_description_window(database_url, str(job["id"]), str(job["lease_token"]), 0, 2, samples,
                                          {"summary": "Red frame", "actions": [], "objects": [], "uncertainties": []},
                                          "Red frame", [1.0] + [0.0] * 383)
            store.finish_description_job(database_url, str(job["id"]), str(job["lease_token"]))
            response = api.post("/evidence-search", json={"query": "red frame", "recording_ids": [recording],
                                                          "policy": "grounded", "max_checks": 2})
            assert response.status_code == 200, response.text
            data = response.json()
            assert data["policy"] == "grounded" and data["stop_reason"] == "match_found"
            grounded = data["checks"][0]["grounding"]
            assert (grounded["start_seconds"], grounded["end_seconds"]) == (0.0, 2.0)
            assert grounded["interval"]["start_seconds"] == 0.4 and len(calls) == 2
            assert data["budget"]["groundings"] == 1 and data["budget"]["calls"] == 2
