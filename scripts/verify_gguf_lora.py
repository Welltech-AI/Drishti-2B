"""Validate lossless 114-module PEFT adapters and benchmark llama-server hot-swaps."""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

from safetensors import safe_open

FORBIDDEN_SUBSTRINGS = (
    ".visual.",
    ".embed_tokens.",
    ".lm_head.",
    ".in_proj_qkv.",
    ".in_proj_z.",
    ".in_proj_a.",
    ".in_proj_b.",
)


def cmd_check_peft(adapter_dir: Path) -> None:
    st_path = adapter_dir / "adapter_model.safetensors"
    if not st_path.exists():
        raise FileNotFoundError(f"Missing {st_path}")
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        keys = list(f.keys())

    bad = [k for k in keys if ".language_model." not in k or any(b in k for b in FORBIDDEN_SUBSTRINGS)]
    if bad:
        raise AssertionError(f"Found {len(bad)} non-GGUF-native keys (sample: {bad[:5]})")
    if len(keys) != 228:
        raise AssertionError(f"Expected exactly 228 tensors (114 modules x A/B), got {len(keys)}")

    cfg = json.loads((adapter_dir / "adapter_config.json").read_text(encoding="utf-8"))
    print(f"PASS: {adapter_dir} | tensors={len(keys)}/228 | r={cfg.get('r')} | alpha={cfg.get('lora_alpha')} | 0 forbidden keys")


def _http_json(url: str, payload=None):
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if payload is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode("utf-8"))


def cmd_bench_hotswap(base_url: str, repeats: int = 5) -> None:
    base_url = base_url.rstrip("/")
    adapters = _http_json(f"{base_url}/lora-adapters")
    print(f"Discovered {len(adapters)} adapters at {base_url}/lora-adapters:")
    for a in adapters:
        print(f"  id={a['id']} path={a.get('path')}")

    ids = [int(a["id"]) for a in adapters]
    for target_id in [*ids, None]:
        times = []
        for _ in range(repeats):
            payload = [{"id": aid, "scale": 1.0 if aid == target_id else 0.0} for aid in ids]
            t0 = time.perf_counter()
            _http_json(f"{base_url}/lora-adapters", payload=payload)
            times.append((time.perf_counter() - t0) * 1000.0)
        lbl = f"adapter_id={target_id}" if target_id is not None else "base (all 0.0)"
        print(f"  {lbl:18s} | mean={sum(times)/len(times):6.2f} ms | min={min(times):6.2f} ms | max={max(times):6.2f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify Drishti-2B GGUF-native LoRAs.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("check-peft", help="Verify PEFT adapter contains strictly 228 LM tensors.")
    p1.add_argument("adapter_dir", type=Path, help="Path to saved PEFT LoRA folder")

    p2 = sub.add_parser("bench-hotswap", help="Benchmark POST /lora-adapters hot-swap latency.")
    p2.add_argument("--url", default="http://127.0.0.1:8080", help="llama-server base URL")
    p2.add_argument("--repeats", type=int, default=5, help="Timing iterations per adapter")

    args = ap.parse_args()
    if args.cmd == "check-peft":
        cmd_check_peft(args.adapter_dir)
    else:
        cmd_bench_hotswap(args.url, repeats=args.repeats)


if __name__ == "__main__":
    main()
