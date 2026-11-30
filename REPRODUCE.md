# Reproducibility Guide (`Drishti-2B` / `Welltech v7-soup`)

This document describes the exact architecture, soup weights, LoRA module constraints, SVD extraction procedure, and evaluation configuration used to produce and verify **`Drishti-2B`**.

---

## 1. 3-Way Frozen-ViT Linear Basin Weight Soup

All three parent checkpoints share an identical frozen vision encoder (`ViT 0..15`), placing them inside the same linear mode-connectivity basin:

```text
Drishti-2B = 0.40 * v7-p3 + 0.35 * v7-p2 + 0.25 * v6-p4
```

Reproduce locally in `float32` accumulation -> `bfloat16` safetensors:
```bash
python scripts/weight_soup.py \
  --checkpoints path/to/v7-p3:0.40 path/to/v7-p2:0.35 path/to/v6-p4:0.25 \
  --output ./Drishti-2B
```

---

## 2. 100%-Lossless `114`-Module `llama.cpp` LoRA Target Set

All four companion specialist adapters restrict LoRA adaptation to the exact **`114` `llama.cpp`-supported LM linear modules (`228` `lora_A` / `lora_B` tensors)**:
- Attention projections: `self_attn.{q,k,v,o}_proj`
- MLP projections: `mlp.{gate,up,down}_proj`
- GatedDeltaNet output projection: `linear_attn.out_proj`

Explicitly excluded (to avoid silent layer drops during `convert_lora_to_gguf.py`):
- Vision tower (`visual.*`), `embed_tokens`, `lm_head`, and fused GatedDeltaNet projections (`linear_attn.in_proj_*`).

Validate any PEFT adapter before GGUF export:
```bash
python scripts/verify_gguf_lora.py check-peft ./adapters/formula_hme_v7
```

---

## 3. Zero-Training Rank-64 SVD LoRA Extraction

Two of our four promoted specialists (`doc_mmstar_v7` and `tool_bfcl_v7`) required **zero gradient steps**:

```bash
# Example: extract DocVQA specialist cartridge (95.19% -> 95.69% ANLS)
python scripts/extract_svd_lora.py \
  --base ./Drishti-2B \
  --target ./ckpt-t4 \
  --rank 64 \
  --output ./adapters/doc_mmstar_v7
```

---

## 4. Evaluation Harness & Honest Comparison Disclosures

Every reported score in this repository follows these exact conventions:

| Benchmark | Split & Sample Count | Prompt / Mode | Metric |
|---|---|---|---|
| **IndicOCR** | Base `587` (`564` Unicode-routed items) | `Transcribe all the text in this image...` (`enable_thinking=False`) | Word Accuracy + Loop Count |
| **DocVQA** | Validation `250` (`lmms-lab-encoder/DocVQA`) | `SHORT` prompt (`enable_thinking=False`, `1536²` max pixels) | ANLS (%) |
| **OCRBench / HME** | Full `1,000` (includes `100` Handwritten Math) | Standard OCRBench prompt (`enable_thinking=False`) | Normalized Accuracy (%) |
| **MathVista** | `testmini 1,000` | Faraday Hybrid (Think-ON `2048` + clean Think-OFF fallback on unclosed loops) | Strict / Nearest Accuracy (%) |
| **ScreenSpot-v2** | Validation `318` | `POINT` `(x, y)` `0..1000` prompt (`enable_thinking=False`, `960²/1280²`) | Box Hit Accuracy (%) |
| **MMStar** | `Val[::3][:250]` | Forced-close Think-ON (`1024`) & Think-OFF (`LETTER`) | Multiple-Choice Accuracy (%) |
| **BFCL-v3** | `200×3` (`Simple / Multiple / Irrelevance`) | Single/multi-turn function call AST match (`enable_thinking=False`) | Strict AST / Abstention Mean (%) |
| **Pi Agent Harness** | `6` real coding + vision tool tasks (`Q8_0` GGUF) | `llama-server` (`8091`/`8092`) + `@mariozechner/pi-coding-agent` | Task Pass & Mean Score (%) |

Peer table rows always explicitly mark **`our`** (evaluated locally under our same harness) vs. **`card`** (published in the official model card or technical report).
