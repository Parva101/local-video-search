"""Serve the pinned Qwen3-VL-4B base + LoRA adapter as an OpenAI-compatible HTTP server.

Runs inside the local ``video-finetune-env`` CUDA container on the host RTX 3080
so ``api`` and ``worker`` can reach it via ``http://host.docker.internal:18361/v1``.
Verifies the pinned base checkpoint and adapter hashes before listening.
"""

import argparse
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import hashlib
import json
from pathlib import Path
import threading
import time
from uuid import uuid4

from PIL import Image
import torch
from peft import PeftModel
from transformers import AutoModelForMultimodalLM, AutoProcessor

EXPECTED_BASE_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
EXPECTED_BASE_REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
EXPECTED_ADAPTER_SHA256 = "b1789134a95bac01f6126e438691caca54c0ef85f983f9f9e30ba1a46089522c"
SERVED_MODEL_NAME = "qwen3-vl-4b-adapter-v1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_pins(manifest_path: Path, base_dir: Path, adapter_dir: Path) -> dict:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("model_id") != EXPECTED_BASE_MODEL or manifest.get("revision") != EXPECTED_BASE_REVISION:
        raise ValueError("Base model manifest does not match pinned Qwen3-VL-4B checkpoint")
    for name, expected in manifest["files"].items():
        actual = sha256_file(base_dir / name)
        if actual != expected:
            raise ValueError(f"Base model file hash mismatch: {name}")
    adapter_sha = sha256_file(adapter_dir / "adapter_model.safetensors")
    if adapter_sha != EXPECTED_ADAPTER_SHA256:
        raise ValueError(f"Adapter hash mismatch: {adapter_sha}")
    return {
        "base_model_id": EXPECTED_BASE_MODEL,
        "base_revision": EXPECTED_BASE_REVISION,
        "adapter_sha256": adapter_sha,
        "served_model": SERVED_MODEL_NAME,
    }


def decode_data_url_image(url: str) -> Image.Image:
    if not url.startswith("data:image/"):
        raise ValueError("Only inline data:image/... URLs are supported")
    header, _, payload = url.partition(",")
    if ";base64" not in header or not payload:
        raise ValueError("Image URL must be base64 encoded")
    raw = base64.b64decode(payload, validate=True)
    with Image.open(BytesIO(raw)) as image:
        return image.convert("RGB")


def parse_messages(messages: list[dict]) -> tuple[list[dict], list[Image.Image]]:
    prompt_messages = []
    images = []
    for msg in messages:
        role = msg.get("role")
        content = msg.get("content")
        if isinstance(content, str):
            prompt_messages.append({"role": role, "content": [{"type": "text", "text": content}]})
            continue
        if not isinstance(content, list):
            raise ValueError("Message content must be a string or content-part list")
        converted = []
        for part in content:
            part_type = part.get("type")
            if part_type == "text":
                converted.append({"type": "text", "text": part["text"]})
            elif part_type == "image_url":
                url = (part.get("image_url") or {}).get("url", "")
                images.append(decode_data_url_image(url))
                converted.append({"type": "image"})
            else:
                raise ValueError(f"Unsupported content part type: {part_type}")
        prompt_messages.append({"role": role, "content": converted})
    return prompt_messages, images


class LocalAdapterEngine:
    def __init__(self, base_dir: Path, adapter_dir: Path, pins: dict):
        self.pins = pins
        self.lock = threading.Lock()
        self.processor = AutoProcessor.from_pretrained(str(base_dir), local_files_only=True, trust_remote_code=False)
        model = AutoModelForMultimodalLM.from_pretrained(
            str(base_dir),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
            device_map=None,
        ).cuda()
        self.model = PeftModel.from_pretrained(model, str(adapter_dir), is_trainable=False)
        self.model.eval()

    def generate(self, payload: dict) -> dict:
        messages = payload.get("messages")
        if not isinstance(messages, list) or not messages:
            raise ValueError("Request must include non-empty messages")
        max_tokens = int(payload.get("max_tokens") or 1024)
        max_tokens = max(1, min(max_tokens, 2048))
        prompt_messages, images = parse_messages(messages)
        try:
            prompt_text = self.processor.apply_chat_template(
                prompt_messages, tokenize=False, add_generation_prompt=True
            )
            with self.lock:
                batch = self.processor(
                    text=[prompt_text],
                    images=[images] if images else None,
                    padding=True,
                    return_tensors="pt",
                )
                inputs = {k: v.to("cuda") for k, v in batch.items() if hasattr(v, "to")}
                prompt_tokens = int(inputs["input_ids"].shape[1])
                with torch.inference_mode():
                    output_ids = self.model.generate(**inputs, max_new_tokens=max_tokens, do_sample=False)
                generated_ids = output_ids[0][prompt_tokens:]
                completion_tokens = int(generated_ids.shape[0])
                eos_id = self.processor.tokenizer.eos_token_id
                ended_with_eos = completion_tokens > 0 and int(generated_ids[-1]) == eos_id
                finish_reason = "stop" if ended_with_eos or completion_tokens < max_tokens else "length"
                text = self.processor.tokenizer.decode(generated_ids, skip_special_tokens=True).strip()
        finally:
            for image in images:
                image.close()
        return {
            "id": f"chatcmpl-{uuid4().hex}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": SERVED_MODEL_NAME,
            "system_fingerprint": self.pins["adapter_sha256"][:12],
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": finish_reason,
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        }


def make_handler(engine: LocalAdapterEngine):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, code: int, body: dict):
            raw = json.dumps(body).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path.rstrip("/") == "/v1/models":
                self._send_json(200, {
                    "object": "list",
                    "data": [{"id": SERVED_MODEL_NAME, "object": "model", "owned_by": "local"}],
                })
                return
            if self.path.rstrip("/") == "/health":
                self._send_json(200, {"status": "ready", **engine.pins})
                return
            self._send_json(404, {"error": {"message": "Not found"}})

        def do_POST(self):
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send_json(404, {"error": {"message": "Not found"}})
                return
            try:
                length = int(self.headers.get("Content-Length") or "0")
                if length <= 0 or length > 32 * 1024 * 1024:
                    raise ValueError("Invalid Content-Length")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if payload.get("model") not in (None, SERVED_MODEL_NAME):
                    raise ValueError(f"Unknown model requested: {payload.get('model')}")
                response = engine.generate(payload)
                self._send_json(200, response)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc)}})
            except Exception as exc:
                self._send_json(500, {"error": {"message": f"Inference failure: {exc}"}})

        def log_message(self, fmt, *args):
            print(json.dumps({"event": "http", "client": self.address_string(), "msg": fmt % args}), flush=True)

    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--base-dir", type=Path, required=True)
    parser.add_argument("--adapter-dir", type=Path, required=True)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18361)
    args = parser.parse_args()

    pins = verify_pins(args.manifest, args.base_dir, args.adapter_dir)
    print(json.dumps({"event": "pins_verified", **pins}), flush=True)
    engine = LocalAdapterEngine(args.base_dir, args.adapter_dir, pins)
    print(json.dumps({"event": "model_loaded", "host": args.host, "port": args.port, **pins}), flush=True)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(engine))
    server.serve_forever()


if __name__ == "__main__":
    main()
