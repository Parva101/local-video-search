from dataclasses import replace

import pytest

from video_search import analysis
from video_search.config import Settings
from video_search.vlm import DEFAULT_SPEC, GEMMA_SPEC, VLMError


def test_provider_spec_is_explicit_and_does_not_require_endpoint(tmp_path):
    qwen = Settings("unused", tmp_path)
    gemma = replace(qwen, vision_provider="gemma")
    assert analysis.description_spec() == analysis.description_spec(qwen)
    assert analysis.description_spec(qwen)["model_id"] == DEFAULT_SPEC["model_id"]
    assert analysis.description_spec(gemma)["model_id"] == GEMMA_SPEC["model_id"]
    assert analysis.description_spec(gemma)["revision"] == "hosted-unpinned"
    assert analysis.description_spec(gemma) != analysis.description_spec(qwen)
    with pytest.raises(VLMError):
        analysis.client(gemma)


def test_hosted_and_upload_settings_from_env(tmp_path):
    # Pass an isolated environment without mutating the test process environment.
    import os
    import subprocess
    import sys

    environment = {**os.environ, "DATABASE_URL": "unused", "MEDIA_ROOT": str(tmp_path),
                   "VISION_PROVIDER": "gemma", "VOYAGER_API_KEY": "test-key",
                   "VOYAGER_BASE_URL": "http://127.0.0.1:1/v1", "UPLOAD_WRITE_ROOT": str(tmp_path),
                   "UPLOAD_READ_ROOT": str(tmp_path),
                   "UPLOAD_MAX_BYTES": "2048"}
    subprocess.run([sys.executable, "-c",
                    "from video_search.config import Settings; from video_search import analysis; "
                    "s=Settings.from_env(); assert s.vision_provider=='gemma'; "
                    "assert s.voyager_api_key=='test-key'; assert s.upload_max_bytes==2048; "
                    "assert s.upload_write_root==s.media_root; "
                    "assert s.upload_read_root==s.media_root; "
                    "c=analysis.client(s); assert c.timeout==600; "
                    "assert c.endpoint=='http://127.0.0.1:1/v1/chat/completions'"],
                   env=environment, check=True, capture_output=True, timeout=15)


def test_pinned_qwen_identity_flows_into_spec_and_client(tmp_path):
    pinned = Settings("unused", tmp_path, qwen_base_url="http://127.0.0.1:9/v1", qwen_api_key="key",
                      qwen_model_id="Qwen/Qwen3-VL-4B-Instruct", qwen_revision="ebb281ec70b05090aa6165b016eac8ec08e71b17")
    spec = analysis.description_spec(pinned)
    assert spec["model_id"] == "Qwen/Qwen3-VL-4B-Instruct"
    assert spec["revision"] == "ebb281ec70b05090aa6165b016eac8ec08e71b17"
    assert spec["prompt_version"] == DEFAULT_SPEC["prompt_version"]
    assert spec != analysis.description_spec(Settings("unused", tmp_path))
    upstream = analysis.client(pinned)
    assert upstream.model_id == "Qwen/Qwen3-VL-4B-Instruct"
    assert upstream.revision == "ebb281ec70b05090aa6165b016eac8ec08e71b17"
    assert upstream.endpoint == "http://127.0.0.1:9/v1/chat/completions"
    hosted = Settings("unused", tmp_path, qwen_base_url="http://127.0.0.1:9/v1", qwen_model_id="qwen3-vl-32b",
                      qwen_revision="hosted-unpinned")
    assert analysis.client(hosted).model_id == "qwen3-vl-32b"
    partial = Settings("unused", tmp_path, qwen_model_id="qwen3-vl-32b")
    spec = analysis.description_spec(partial)
    assert spec["model_id"] == "qwen3-vl-32b"
    assert spec["revision"] == DEFAULT_SPEC["revision"]


def test_invalid_provider_and_upload_limit_fail(tmp_path):
    with pytest.raises(ValueError, match="VISION_PROVIDER"):
        Settings("unused", tmp_path, vision_provider="auto")
    with pytest.raises(ValueError, match="UPLOAD_MAX_BYTES"):
        Settings("unused", tmp_path, upload_max_bytes=0)


def test_schema_root_and_grounding_settings_validate(tmp_path):
    assert Settings("unused", tmp_path).vision_schema_root == "union"
    strict = Settings("unused", tmp_path, qwen_base_url="http://127.0.0.1:1/v1", vision_schema_root="object")
    assert analysis.client(strict).schema_root == "object"
    with pytest.raises(ValueError, match="VISION_SCHEMA_ROOT"):
        Settings("unused", tmp_path, vision_schema_root="list")
    with pytest.raises(ValueError, match="VISION_SCHEMA_ROOT"):
        Settings("unused", tmp_path, vision_provider="gemma", vision_schema_root="object")
    with pytest.raises(ValueError, match="GROUNDING"):
        Settings("unused", tmp_path, grounding_base_url="http://127.0.0.1:1/v1")
    with pytest.raises(ValueError, match="GROUNDING_REVISION"):
        Settings("unused", tmp_path, grounding_revision=" ")
    grounded = Settings("unused", tmp_path, grounding_base_url="http://127.0.0.1:1/v1", grounding_model_id="qwen3-vl-32b")
    assert grounded.grounding_revision == "hosted-unpinned"
