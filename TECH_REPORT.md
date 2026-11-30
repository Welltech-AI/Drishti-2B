# Drishti-2B: How a 2.2B Apache-2.0 VLM Beat GPT-4o on DocVQA & 27B on Indic OCR — With ~1 ms Lossless GGUF LoRAs

**Authors:** Shashank Rathore & Mayank Rathore (`Welltech AI`)  
**Backbone:** Standard 24-layer `Qwen3.5-2B` (`2.21B` parameters) · **License:** `Apache-2.0` (`0` GPL-3.0 / CC-BY-NC data)  
**Footprint:** `1.20 GiB` (`Q4_K_M`) / `1.87 GiB` (`Q8_0`) base GGUF + four `46–92 MiB` F16 specialist LoRA cartridges

---

## Why This Matters

Most teams reach for `7B`–`27B` Vision-Language Models or paid cloud APIs whenever documents, handwritten math, UI grounding, or non-Latin scripts show up. Meanwhile, real local/edge users need:
1. Something under `2 GB` (`Q4_K_M`) that fits on any consumer GPU, Apple Silicon Mac, or edge workstation.
2. Offline **22-language Indic OCR**, where even **`27B` frontier checkpoints (`Qwen3.8-27B`: `49.6%`)** suffer severe cross-script collapse.
3. **True `Apache-2.0` commercial safety** — avoiding GPL-3.0 training splits (`ChartQA`) and non-commercial grounding datasets (`UGround`).

Instead of bloating parameter count or inventing custom runtimes, **`Drishti-2B`** (`Welltech v7-soup`) combines four simple, reproducible weight-space & `llama.cpp` systems techniques built on Colab A100s.

---

## Trick 1: Frozen-ViT Linear-Basin 3-Way Weight Souping

Standard sequential post-training creates frustrating regressions: improving long-CoT math (`MathVista`) or `MMStar` often drops short-answer document precision (`DocVQA`). In our `v7-p3` checkpoint, Think-ON reasoning reached **`74.0% MathVista`** and **`69.2% MMStar`**, while short-answer `DocVQA` dipped to `91.62%` and `ChartQA-OFF` dipped to `71.6%`.

Because `v7-p3`, `v7-p2`, and `v6-p4` all trained inside the **exact same frozen vision-encoder (`ViT 0..15`) linear basin**, a 3-way linear interpolation cured those regressions with zero extra GPU training:

$$W_{\text{Drishti-2B}} = 0.40 \cdot W_{\text{v7-p3}} + 0.35 \cdot W_{\text{v7-p2}} + 0.25 \cdot W_{\text{v6-p4}}$$

| Metric | `v7-p3` Alone | **`Drishti-2B` (`v7-soup`)** | Net Recovery / Gain |
|---|---:|---:|---|
| **DocVQA (`250`, ANLS)** | `91.62%` | **`95.19%`** | **`+3.57 pts`** |
| **ChartQA Think-OFF (`250`)** | `71.60%` | **`78.80%`** | **`+7.20 pts`** |
| **OCRBench HME (`100`)** | `77.00%` | **`78.00%`** | **`+1.00 pt`** *(Full `85.5%`)* |
| **MathVista Hybrid (`1,000`)** | `74.00%` | **`74.00%`** (`74.60%` near) | Held all reasoning |
| **MMStar Think-ON (`250`)** | `69.20%` | **`69.20%`** | Held core vision |
| **ScreenSpot-v2 GUI (`318`)** | `87.11%` | **`88.05%`** | **`+0.94 pts`** |

In our 3-candidate Pareto sweep, balanced `0.40 / 0.35 / 0.25` scored **`82.3475`** Pareto mean vs. `81.6525` (`p2/p4`-heavy) and `81.1650` (`quad`).

---

## Trick 2: Solving `llama.cpp`'s Dropped-Layer Vision LoRA Trap (`114` Modules -> `0` Dropped)

If you train an ordinary PEFT LoRA across `all-linear` targets on hybrid `Qwen3.5-2B` (`visual.*`, `embed_tokens`, `lm_head`, and fused `linear_attn.in_proj_*`), `convert_lora_to_gguf.py` silently drops unsupported tensors — leaving half-broken GGUF adapters.

We restricted every specialist LoRA strictly to the **`114` `llama.cpp`-native LM linear modules (`228` `lora_A`/`lora_B` tensors)**:
- `self_attn.{q,k,v,o}_proj`
- `mlp.{gate,up,down}_proj`
- `linear_attn.out_proj`

Result:
- **`228 / 228` tensors preserved cleanly (`0` dropped layers)** across every `F16` LoRA GGUF.
- Verified with `llama-mtmd-cli --lora` (`rc=0`) and **`llama-server --lora-init-without-apply`**.
- Runtime adapter switching via `POST /lora-adapters` measured at **`0.89–1.11 ms` warm** on an RTX A5000 (`24 GB`), eliminating base model reloads across workloads.

---

## Trick 3: Zero-Training Rank-64 SVD Task-Vector LoRAs

Instead of running new SFT jobs for every domain, two of our four shipped adapters were distilled in seconds via **Rank-64 SVD on `114`-module checkpoint task vectors**:

| Adapter | Method | Rank | Target Metric | Base | **`+ LoRA`** | $\Delta$ |
|---|---|---:|---|---:|---:|---|
| **`doc_mmstar_v7`** | Zero-Training SVD (`T4 - Base`) | `64` | **DocVQA (`250`)** | `95.19%` | **`95.69%`** | **`+0.50`** *(beats `GPT-4o` `92.8%` & `Stock 4B` `95.2%`)* |
| **`tool_bfcl_v7`** | Zero-Training SVD (`0.5*v5 + 0.5*v7 - Base`) | `64` | **BFCL-v3 (`200×3`: `S/M/I`)** | `86.17%` | **`87.00%`** | **`+0.83` mean** (`83.0/87.0/91.0`, beat SFT!) |
| **`formula_hme_v7`** | Direct `r=32` SFT (`240` steps, `hme100k`+`LaTeX_OCR`) | `32` | **OCRBench / HME** | `85.5% / 77.0%` | **`86.1% / 83.0%`** | **`+0.6 / +6.0 HME`** *(beats `4B` & `InternVL3.5-8B`)* |
| **`indic_ocr_v7`** | Direct `r=32` SFT (`340` steps, `5,398` balanced) | `32` | **IndicOCR (`587`)** | `79.12%` (`36` loops) | **`79.39%` (`21` loops)** | **`+0.27` & `-42%` loops** *(Santhali `+4.14`, Malayalam `+3.54`, Kannada `+3.30`)* |

Notice **`tool_bfcl_v7`**: the zero-training SVD extraction (`87.00%` mean) actually **beat** a dedicated `260`-step `r=32` SFT LoRA (`86.17%` mean) while costing zero GPU training hours!

---

## Trick 4: Honest Ablations & Negative Results (What Did *Not* Ship)

1. **Training-Free Depth Looping (`arXiv:2605.23872`) vs. Staying 24 Layers:**
   Community builds like `vaultpls/LFM3-1.7B-Looped` duplicate mid layers (`8–11`) twice at `0.5×` post-norm step size. We ran a full 10-config ODE loop sweep (`K=2, beta=0.5`, hybrid `GatedDeltaNet` + `FullAttention` cache verified exact at `beta=1.0`) on our `Qwen3.5-2B` checkpoint (`v5`). Mid-layer loops `[8..11]` produced `+0.4`–`+0.8` pt bumps (`MMStar +0.80`, `ChartQA +0.40`, `MathVista free-form +2.36`, overall flat) at **`+11%–17%` decode latency cost**, while `[12..15]` regressed (`-0.8` to `-1.8`). Keeping the **unrolled 24-layer graph + weight soup + `~1 ms` LoRA routing** gave far bigger gains with zero architectural slowdown.
2. **Non-Promoted `chart_v7` SVD:** Extracting `v6-p4 - Base` scored `78.0% OFF / 77.2% ON` vs. Base `78.4% OFF / 76.8% ON` — too small a trade-off to ship.
3. **Agentic Coding Loop Routing Boundary (Live RTX A5000 Pi Harness):**
   On our 6-task local coding + vision tool-use harness (`llama-server Q8_0` + `pi-coding-agent`):
   - **`Drishti-2B Base (think=off)`** passed **`5/6` (`94.4%` mean, `30.2s`)** vs `LFM3-VL-2B` **`66.7% OFF / 53.1% MED`**.
   - `doc_mmstar_v7` (`vision_invoice 1.0` in `3.33s`) and `formula_hme_v7` (`vision_geometry_py 1.0` in `5.44s`, `bash+write`) preserved full multi-turn agentic behavior, while single-turn specialists (`indic_ocr_v7`, `tool_bfcl_v7`) lost multi-step bash/file tool instincts (`61.1%` overall when blindly forced on coding tasks). **Lesson:** route `Base` for coding/bash agents; hot-swap `indic_ocr_v7` (`0.53s`, `100%` CER) and `tool_bfcl_v7` for single-turn extraction/schemas.

---

## Complete Standing vs. `2B–27B` & Proprietary Models

| Benchmark | **`Drishti-2B` (`+ LoRA`)** | `Qwen3.5-2B` | `Qwen3.5-4B` *(our/card)* | `InternVL3.5-4B` *(card)* | `Qwen2.5-VL-7B` *(card)* | `GPT-4o` *(card)* | Larger Note |
|---|---:|---:|---:|---:|---:|---:|---|
| **IndicOCR (`587`, 22 scripts)** | **`79.39%`** | `43.1%` | — | — | — | — | **`Qwen3.8-27B`: `49.6%`** *(our, 12× larger)* · `LFM3-VL-2B`: `24.65%` *(our)* |
| **DocVQA (`250`, ANLS)** | **`95.69%`** | `93.0%` | `95.2%` / `97.1%` | `90.9%` | `95.7%` | `92.8%` | Beats `Pixtral-12B` (`90.7%`) & `Gemma 3 27B` (`86.6%`) |
| **OCRBench (`1,000`)** | **`86.1%`** (`83.0% HME`) | `85.8%` | `81.8%` / `85.0%` | `83.5%` | `86.4%` | `73.6%` | Beats `InternVL3.5-8B` (`84.0%`) & `Claude 3.5 Sonnet` (`78.8%`) |
| **MathVista (`1,000`)** | **`74.00%`** (`74.6` near) | `70.0%` | `77.1%` / `85.1%` | `72.7%` | `68.2%` | `63.8%` | Beats `Gemma 3 27B` (`67.6%`) & `Pixtral-12B` (`58.0%`) |
| **ScreenSpot-v2 (`318`)** | **`88.05%`** | `81.8%` | `88.6%` / `91.2%` | `84.1%` | `84.7%` | — | Beats `Gemma 4 E2B` (`58.7%`) |
| **MMStar (`250`)** | **`69.20%` ON** | `71.5%` card | `78.3%` card | `65.3%` | `63.9%` | `63.9%` | Ties `InternVL3.5-8B` (`69.3%`) |

*(Where larger models still win: `Qwen3.5-4B` leads `MathVista`, `MMStar`, `ChartQA`, and `BFCL-v3`; `Qwen3-VL-8B` & `Qwen3.5-9B` score `89.6%`–`90.4%` on `OCRBench`.)*

---

## Commercial License Hygiene

Every training trace and adapter strictly respects permissive open licenses (**Apache-2.0, MIT, CC BY 4.0, CC BY-SA 4.0, OFL**) — **`ChartQA` train (`GPL-3.0`) and `UGround` (`CC-BY-NC`) were never trained on.**
