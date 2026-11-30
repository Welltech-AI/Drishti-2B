"""Linear-basin shard-by-shard checkpoint weight souping (Drishti-2B / Welltech v7-soup).

Example:
  python weight_soup.py \
    --checkpoints ./ckpt-v7-p3:0.40 ./ckpt-v7-p2:0.35 ./ckpt-v6-p4:0.25 \
    --output ./Drishti-2B
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def _parse_ckpt_specs(specs: List[str]) -> List[Tuple[Path, float]]:
    parsed: List[Tuple[Path, float]] = []
    for raw in specs:
        if ":" not in raw:
            raise ValueError(f"Expected PATH:WEIGHT, got {raw!r}")
        p_str, w_str = raw.rsplit(":", 1)
        p = Path(p_str)
        if not p.exists():
            raise FileNotFoundError(f"Checkpoint dir not found: {p}")
        parsed.append((p, float(w_str)))
    total_w = sum(w for _, w in parsed)
    if abs(total_w - 1.0) > 1e-3:
        raise ValueError(f"Checkpoint weights must sum to 1.0, got {total_w:.6f}")
    return parsed


def _load_weight_map(ckpt_dir: Path) -> Tuple[Dict[str, str], List[Path]]:
    idx_file = ckpt_dir / "model.safetensors.index.json"
    if idx_file.exists():
        idx = json.loads(idx_file.read_text(encoding="utf-8"))
        wmap = idx["weight_map"]
        shards = sorted({ckpt_dir / fname for fname in wmap.values()})
        return wmap, shards
    single = ckpt_dir / "model.safetensors"
    if single.exists():
        with safe_open(str(single), framework="pt", device="cpu") as f:
            wmap = {k: "model.safetensors" for k in f.keys()}
        return wmap, [single]
    raise FileNotFoundError(f"No safetensors model weights found in {ckpt_dir}")


def merge_soup(pairs: List[Tuple[Path, float]], output_dir: Path, max_shard_bytes: int = 4_500_000_000) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    base_dir = pairs[0][0]
    wmaps = [_load_weight_map(p)[0] for p, _ in pairs]
    keys = sorted(wmaps[0].keys())
    for p, wm in zip((x[0] for x in pairs[1:]), wmaps[1:]):
        if set(wm.keys()) != set(keys):
            raise RuntimeError(f"Tensor key mismatch between {base_dir} and {p}")

    # Copy tokenizer / processor / config JSONs from primary checkpoint
    for fp in base_dir.iterdir():
        if fp.is_file() and not fp.name.endswith(".safetensors") and fp.name != "model.safetensors.index.json":
            shutil.copy2(fp, output_dir / fp.name)

    shard_tensors: Dict[str, torch.Tensor] = {}
    shard_bytes = 0
    shards_saved: List[Tuple[str, List[str]]] = []

    def flush_shard():
        nonlocal shard_tensors, shard_bytes
        if not shard_tensors:
            return
        idx_num = len(shards_saved) + 1
        fname = f"model-{idx_num:05d}.safetensors"
        save_file(shard_tensors, str(output_dir / fname))
        shards_saved.append((fname, list(shard_tensors.keys())))
        print(f"Saved shard {fname} ({len(shard_tensors)} tensors, {shard_bytes / 1e6:.1f} MB)")
        shard_tensors = {}
        shard_bytes = 0

    for k in keys:
        acc = None
        orig_dtype = torch.bfloat16
        for (ckpt_dir, weight), wm in zip(pairs, wmaps):
            sf_path = ckpt_dir / wm[k]
            with safe_open(str(sf_path), framework="pt", device="cpu") as f:
                t = f.get_tensor(k)
            if acc is None:
                orig_dtype = t.dtype
                acc = t.float() * weight
            else:
                acc.add_(t.float(), alpha=weight)
        out_t = acc.to(orig_dtype).contiguous()
        t_bytes = out_t.numel() * out_t.element_size()
        if shard_bytes > 0 and shard_bytes + t_bytes > max_shard_bytes:
            flush_shard()
        shard_tensors[k] = out_t
        shard_bytes += t_bytes

    flush_shard()

    if len(shards_saved) == 1:
        (output_dir / shards_saved[0][0]).rename(output_dir / "model.safetensors")
    else:
        total_shards = len(shards_saved)
        final_wmap: Dict[str, str] = {}
        total_size = 0
        for idx_num, (old_name, key_list) in enumerate(shards_saved, 1):
            new_name = f"model-{idx_num:05d}-of-{total_shards:05d}.safetensors"
            new_p = output_dir / new_name
            (output_dir / old_name).rename(new_p)
            total_size += new_p.stat().st_size
            for k in key_list:
                final_wmap[k] = new_name
        index_obj = {"metadata": {"total_size": total_size}, "weight_map": final_wmap}
        (output_dir / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
    print(f"Done: {len(keys)} tensors merged -> {output_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge linear-basin BF16 checkpoints shard-by-shard.")
    ap.add_argument("--checkpoints", nargs="+", required=True, help="Pairs in PATH:WEIGHT format summing to 1.0")
    ap.add_argument("--output", required=True, help="Output directory for merged model")
    args = ap.parse_args()
    pairs = _parse_ckpt_specs(args.checkpoints)
    merge_soup(pairs, Path(args.output))


if __name__ == "__main__":
    main()
