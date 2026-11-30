<p align="center">
  <img src="assets/drishti_2b_hero_banner.jpg" alt="Drishti-2B Banner" width="100%"/>
</p>

# Drishti-2B (Welltech AI)

**Authors:** Shashank Rathore & Mayank Rathore (`Welltech AI`)

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](LICENSE)
[![Params](https://img.shields.io/badge/Params-2.21B-amber.svg)](#benchmarks)
[![GGUF](https://img.shields.io/badge/Q4__K__M-1.20%20GiB-green.svg)](#quickstart-llamacpp--hot-swap)
[![IndicOCR](https://img.shields.io/badge/IndicOCR%20(22%20Scripts)-79.39%25-orange.svg)](#benchmarks)
[![Hugging Face Model](https://img.shields.io/badge/%F0%9F%A4%97%20HF-Drishti--2B-yellow.svg)](https://huggingface.co/Welltech-AI/Drishti-2B)
[![Hugging Face GGUF](https://img.shields.io/badge/%F0%9F%A4%97%20GGUF-Drishti--2B--GGUF-yellow.svg)](https://huggingface.co/Welltech-AI/Drishti-2B-GGUF)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Space-Drishti--2B--Demo-indigo.svg)](https://huggingface.co/spaces/Welltech-AI/Drishti-2B-Demo)

> **Hugging Face Links:** [BF16 Model (`Welltech-AI/Drishti-2B`)](https://huggingface.co/Welltech-AI/Drishti-2B) · [GGUF Bundle (`Q4_K_M` / `Q8_0`)](https://huggingface.co/Welltech-AI/Drishti-2B-GGUF) · [4 Lossless LoRAs](https://huggingface.co/Welltech-AI/Drishti-2B-LoRAs) · [Interactive Demo Space](https://huggingface.co/spaces/Welltech-AI/Drishti-2B-Demo) · [HF Collection](https://huggingface.co/collections/Welltech-AI/drishti-2b-welltech-ai-6b0dd0d45fbfa1be10e41592)

**`Drishti-2B`** *(lineage: `Welltech v7-soup` on `Qwen3.5-2B`)* is a **`2.21B` Apache-2.0 open Vision-Language Model** that fits in **`1.20 GiB` (`Q4_K_M`)** or **`1.87 GiB` (`Q8_0`)**, ships with **4 lossless `114`-module `llama.cpp` LoRAs (`~1 ms` runtime hot-swap, `0` dropped layers)**, and matches or beats **`4B–27B` open models and `GPT-4o`** on document VQA, OCR/handwritten math, 22-script Indic OCR, GUI screen grounding, and local tool agents.

---

## Live Demo Preview (RTX A5000 Local `Q8_0` + `~1 ms` LoRA Hot-Swap)

<p align="center">
  <img src="assets/drishti_2b_demo.gif" alt="Drishti-2B Live Local Demo" width="100%"/>
</p>

> Full 1080p MP4 with CC0 studio soundtrack: [`assets/drishti_2b_demo.mp4`](assets/drishti_2b_demo.mp4)

---

## Benchmarks vs. `2B–27B` & Frontier Peers

<p align="center">
  <img src="assets/benchmark_vs_bigger_models.png" alt="Benchmark Comparison vs 2B-27B Peers" width="100%"/>
</p>

| Benchmark | `Drishti-2B` Base | **`+ Specialist LoRA`** | Bigger Models Beat / Matched |
|---|---:|---:|---|
| **IndicOCR (`587`, 22 scripts)** | `79.12%` (`36` loops) | **`79.39%`** (`21` loops, `indic_ocr_v7`) | **`+29.8 pts` over `Qwen3.8-27B` (`49.6%` our, 12× larger)** · `+36.3` vs `Stock 2B` · `+54.7` vs `LFM3-VL-2B` (`24.65%`) |
| **DocVQA (`250`, ANLS)** | `95.19%` | **`95.69%`** (`doc_mmstar_v7`) | Matches `Qwen2.5-VL-7B` (`95.7%` card) · Beats `Qwen3.5-4B` (`95.2%` our), **`GPT-4o` (`92.8%` card)**, `InternVL3.5-4B` (`90.9%`), `Pixtral-12B` (`90.7%`), `Gemma 3 27B` (`86.6%`) |
| **OCRBench (`1,000`) / HME (`100`)** | `85.5%` / `78.0%` | **`86.1%` (`861`) / `83.0%` HME** (`formula_hme_v7`) | Beats `Qwen3.5-4B` (`85.0%`), **`InternVL3.5-8B` (`84.0%`)**, `Claude 3.5 Sonnet` (`78.8%`), **`GPT-4o` (`73.6%`)**, `Pixtral-12B` (`65.6%`) |
| **MathVista (`testmini 1,000`)** | **`74.00%`** (`74.60%` near) | — | Beats `InternVL3.5-4B` (`72.7%`), `Qwen2.5-VL-7B` (`68.2%`), **`Gemma 3 27B` (`67.6%`)**, **`GPT-4o` (`63.8%`)**, `Pixtral-12B` (`58.0%`) |
| **ScreenSpot-v2 GUI (`318`)** | **`88.05%`** (`88.68%` `v6-p3`) | — | Beats **`Qwen2.5-VL-7B` (`84.7%`)**, `InternVL3.5-4B` (`84.1%`), `Qwen3.5-2B` (`81.8%`), `Gemma 4 E2B` (`58.7%`) |
| **MMStar Core (`250`)** | **`69.20%` ON** (`64.8%` OFF) | — | Ties `InternVL3.5-8B` (`69.3%`) · Beats **`GPT-4o` (`63.9%`)** & `Qwen2.5-VL-7B` (`63.9%`) |
| **BFCL-v3 Tools (`200×3`: `S/M/I`)** | `86.17%` | **`87.00%`** (`83/87/91`, `tool_bfcl_v7`) | Zero-training Rank-64 SVD adapter (+6.2 pts over `Stock 2B`) |
| **Pi Agent Harness (`Q8_0`, 6 tasks)** | **`94.4%` (`5/6` OFF)** | `doc` `1.0` / `hme` `1.0` | Beats `LFM3-VL-2B` (`66.7% OFF` / `53.1% MED`) by **`+27.7`–`+30.2 pts`** |

*Honest note: Newer `4B–9B` models still lead general STEM & ChartQA (`Qwen3.5-4B`: `MathVista 77.1% our / 85.1% card`, `MMStar 78.3%`, `ChartQA 85.2%`), and we deliberately excluded `GPL-3.0 ChartQA` & `CC-BY-NC UGround` from training to preserve pure `Apache-2.0` commercial safety.*

---

## Quickstart (`llama.cpp` + Hot-Swap)

```bash
# 1. Start llama-server once with Q8_0 base + all 4 lossless F16 LoRAs
llama-server \
  -m drishti-2b-Q8_0.gguf \
  --mmproj mmproj-drishti-2b-Q8_0.gguf \
  --ctx-size 32768 --n-gpu-layers 999 --flash-attn on --jinja --parallel 1 \
  --lora-init-without-apply \
  --lora drishti-2b-lora-doc_mmstar_v7-F16.gguf \
  --lora drishti-2b-lora-formula_hme_v7-F16.gguf \
  --lora drishti-2b-lora-indic_ocr_v7-F16.gguf \
  --lora drishti-2b-lora-tool_bfcl_v7-F16.gguf \
  --port 8080

# 2. Verify hot-swap latency (~1 ms) & run multimodal smoke tests
python scripts/verify_gguf_lora.py bench-hotswap --url http://127.0.0.1:8080
python scripts/eval_quickstart.py --url http://127.0.0.1:8080 --image demo/samples/sample_indic.png --adapter indic_ocr_v7
```

---

## Repository Tools (`scripts/`)

- [`scripts/weight_soup.py`](scripts/weight_soup.py) — Frozen-ViT shard-by-shard `float32` linear-basin checkpoint merger (`0.40 * v7-p3 + 0.35 * v7-p2 + 0.25 * v6-p4`).
- [`scripts/extract_svd_lora.py`](scripts/extract_svd_lora.py) — Zero-training Rank-64 SVD LoRA extractor locked strictly to the `114` `llama.cpp`-native Qwen3.5 LM linear modules (`228/228` tensors, `0` dropped layers).
- [`scripts/verify_gguf_lora.py`](scripts/verify_gguf_lora.py) — Checks PEFT key cleanliness (`228` tensors) and benchmarks live `POST /lora-adapters` hot-swap latency.
- [`scripts/eval_quickstart.py`](scripts/eval_quickstart.py) — Clean multimodal OpenAI-compatible client with automatic adapter routing.

- **Hugging Face Weights:** [`Welltech-AI/Drishti-2B`](https://huggingface.co/Welltech-AI/Drishti-2B) · [`Welltech-AI/Drishti-2B-GGUF`](https://huggingface.co/Welltech-AI/Drishti-2B-GGUF) · [`Welltech-AI/Drishti-2B-LoRAs`](https://huggingface.co/Welltech-AI/Drishti-2B-LoRAs)
- **Interactive Demo Space:** [`Welltech-AI/Drishti-2B-Demo`](https://huggingface.co/spaces/Welltech-AI/Drishti-2B-Demo)
- **Docs:** [`TECH_REPORT.md`](TECH_REPORT.md) · [`DATA_PROVENANCE.md`](DATA_PROVENANCE.md) · [`REPRODUCE.md`](REPRODUCE.md)
