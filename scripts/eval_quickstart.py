"""Minimal OpenAI-compatible client for Drishti-2B llama-server with LoRA routing.

Example:
  python eval_quickstart.py \
    --url http://127.0.0.1:8080 \
    --image ../../demo/samples/sample_indic.png \
    --adapter indic_ocr_v7 \
    --prompt "Transcribe ONLY the Hindi Devanagari lines exactly."
"""

from __future__ import annotations

import argparse
import base64
import json
import time
import urllib.request
from pathlib import Path


def _http_json(url: str, payload=None, timeout: int = 120):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def activate_adapter(base_url: str, adapter_substr: str) -> float:
    adapters = _http_json(f"{base_url}/lora-adapters")
    payload = [
        {
            "id": int(a["id"]),
            "scale": 1.0 if (adapter_substr != "base" and adapter_substr in str(a.get("path", "")).lower()) else 0.0,
        }
        for a in adapters
    ]
    t0 = time.perf_counter()
    _http_json(f"{base_url}/lora-adapters", payload=payload)
    return round((time.perf_counter() - t0) * 1000.0, 2)


def run_chat(base_url: str, image_path: Path | None, prompt: str, adapter: str, think: bool, max_tokens: int) -> None:
    base_url = base_url.rstrip("/")
    swap_ms = activate_adapter(base_url, adapter)

    content = []
    if image_path is not None:
        ext = image_path.suffix.lower().lstrip(".") or "png"
        if ext == "jpg":
            ext = "jpeg"
        b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/{ext};base64,{b64}"}})
    content.append({"type": "text", "text": prompt})

    req = {
        "model": "drishti-2b",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    t0 = time.perf_counter()
    resp = _http_json(f"{base_url}/v1/chat/completions", payload=req)
    dt = time.perf_counter() - t0
    txt = resp["choices"][0]["message"]["content"]
    usage = resp.get("usage") or {}
    comp = int(usage.get("completion_tokens", 0) or 0)
    tps = (comp / dt) if dt > 0 and comp > 0 else 0.0
    print(f"[adapter={adapter} swap={swap_ms}ms latency={dt:.2f}s tok={comp} speed={tps:.1f} tok/s]\n{txt}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Query Drishti-2B llama-server with automatic LoRA hot-swap.")
    ap.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server URL")
    ap.add_argument("--image", type=Path, default=None, help="Optional image file path")
    ap.add_argument("--prompt", default="Describe the contents clearly.", help="Prompt text")
    ap.add_argument("--adapter", default="base", help="Adapter name substring or 'base'")
    ap.add_argument("--think", action="store_true", help="Enable <think> mode")
    ap.add_argument("--max-tokens", type=int, default=512)
    args = ap.parse_args()
    run_chat(args.url, args.image, args.prompt, args.adapter, args.think, args.max_tokens)


if __name__ == "__main__":
    main()
