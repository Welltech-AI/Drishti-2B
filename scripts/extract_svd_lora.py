"""Zero-training Rank-R SVD extractor for 100%-lossless 114-module GGUF LoRAs.

Targets strictly the 114 llama.cpp-native Qwen3.5 LM linear modules (228 tensors):
  - *.language_model.*.self_attn.{q,k,v,o}_proj
  - *.language_model.*.mlp.{gate,up,down}_proj
  - *.language_model.*.linear_attn.out_proj
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict

import torch
from safetensors import safe_open
from safetensors.torch import save_file

GGUF_NATIVE_SUFFIXES = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".mlp.gate_proj",
    ".mlp.up_proj",
    ".mlp.down_proj",
    ".linear_attn.out_proj",
)


def _load_targeted_weights(ckpt_dir: Path) -> Dict[str, torch.Tensor]:
    idx_file = ckpt_dir / "model.safetensors.index.json"
    if idx_file.exists():
        wmap = json.loads(idx_file.read_text(encoding="utf-8"))["weight_map"]
    else:
        single = ckpt_dir / "model.safetensors"
        if not single.exists():
            raise FileNotFoundError(f"No model.safetensors[.index.json] in {ckpt_dir}")
        with safe_open(str(single), framework="pt", device="cpu") as f:
            wmap = {k: "model.safetensors" for k in f.keys()}

    selected: Dict[str, torch.Tensor] = {}
    by_shard: Dict[str, list[str]] = {}
    for k, sf in wmap.items():
        if not k.endswith(".weight"):
            continue
        mod = k[: -len(".weight")]
        if "language_model" in mod and any(mod.endswith(sfx) for sfx in GGUF_NATIVE_SUFFIXES):
            by_shard.setdefault(sf, []).append(k)

    for sf, ks in by_shard.items():
        with safe_open(str(ckpt_dir / sf), framework="pt", device="cpu") as f:
            for k in ks:
                selected[k] = f.get_tensor(k).float()
    return selected


def extract_svd_lora(base_dir: Path, target_dir: Path, output_dir: Path, rank: int = 64, base_label: str | None = None) -> None:
    base_w = _load_targeted_weights(base_dir)
    tgt_w = _load_targeted_weights(target_dir)
    if set(base_w.keys()) != set(tgt_w.keys()):
        raise RuntimeError("Targeted LM module keys differ between base and target")
    if len(base_w) != 114:
        raise RuntimeError(f"Expected 114 GGUF-native LM linear modules, found {len(base_w)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    lora_sd: Dict[str, torch.Tensor] = {}
    mod_names = sorted(k[: -len(".weight")] for k in base_w.keys())

    for mod_name in mod_names:
        wk = f"{mod_name}.weight"
        diff = (tgt_w[wk] - base_w[wk]).to(device)
        m_dim, n_dim = diff.shape
        if float(torch.linalg.matrix_norm(diff)) <= 1e-6:
            a_full = torch.zeros((rank, n_dim), dtype=torch.bfloat16)
            b_full = torch.zeros((m_dim, rank), dtype=torch.bfloat16)
        else:
            u, s, vh = torch.linalg.svd(diff, full_matrices=False)
            rk = min(rank, s.shape[0])
            sq = s[:rk].clamp_min(0.0).sqrt()
            b_mat = u[:, :rk] * sq.unsqueeze(0)
            a_mat = sq.unsqueeze(1) * vh[:rk, :]
            if rk < rank:
                b_full = torch.zeros((m_dim, rank), dtype=torch.bfloat16)
                a_full = torch.zeros((rank, n_dim), dtype=torch.bfloat16)
                b_full[:, :rk] = b_mat.to(torch.bfloat16).cpu()
                a_full[:rk, :] = a_mat.to(torch.bfloat16).cpu()
            else:
                b_full = b_mat.to(torch.bfloat16).cpu()
                a_full = a_mat.to(torch.bfloat16).cpu()
        lora_sd[f"base_model.model.{mod_name}.lora_A.weight"] = a_full.contiguous()
        lora_sd[f"base_model.model.{mod_name}.lora_B.weight"] = b_full.contiguous()

    output_dir.mkdir(parents=True, exist_ok=True)
    save_file(lora_sd, str(output_dir / "adapter_model.safetensors"))
    cfg = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_label or str(base_dir),
        "revision": None,
        "task_type": None,
        "inference_mode": True,
        "r": rank,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "fan_in_fan_out": False,
        "bias": "none",
        "target_modules": mod_names,
        "modules_to_save": None,
    }
    (output_dir / "adapter_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    print(f"Extracted {len(lora_sd)} LoRA tensors (114 modules, r={rank}) -> {output_dir}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract zero-training SVD LoRA on 114 GGUF-native LM modules.")
    ap.add_argument("--base", required=True, help="Base BF16 checkpoint directory")
    ap.add_argument("--target", required=True, help="Target specialist BF16 checkpoint directory")
    ap.add_argument("--output", required=True, help="Output PEFT adapter directory")
    ap.add_argument("--rank", type=int, default=64, help="SVD LoRA rank (default: 64)")
    ap.add_argument("--base-label", default=None, help="Optional HF repo ID for adapter_config.json")
    args = ap.parse_args()
    extract_svd_lora(Path(args.base), Path(args.target), Path(args.output), rank=args.rank, base_label=args.base_label)


if __name__ == "__main__":
    main()
