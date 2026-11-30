# Data Provenance & Permissive Commercial Hygiene

`Drishti-2B` (and all 4 companion GGUF LoRAs) are released under **`Apache-2.0`**. Every training mix and specialist LoRA adapter was built using strictly permissive datasets (`Apache-2.0`, `MIT`, `CC BY 4.0`, `CC BY-SA 4.0`, `OFL`).

---

## Included Training & Adapter Sources

| Track / Stage | Dataset / Origin | License | Scope & Notes |
|---|---|---|---|
| **Base Backbone** | `Qwen/Qwen3.5-2B` (`2.21B`, 24-layer standard) | `Apache-2.0` | Standard unmodified architecture (`0` unrolled layers) |
| **Multimodal RFT & CoT** | Distilled permissive `9B` alignment traces (`720` traces) + permissive general VQA (`DocVQA` train / permissive document & visual math splits) | `Apache-2.0` / `CC BY 4.0` | Used across `v6-p4`, `v7-p2`, `v7-p3` prior to 3-way weight soup |
| **`formula_hme_v7` LoRA** | `hme100k` + `linxy/LaTeX_OCR` (`240` steps, `r=32`) | `MIT` / `Apache-2.0` | Handwritten math & typeset LaTeX recognition (`OCRBench_full 86.1%`, `HME 83.0%`) |
| **`indic_ocr_v7` LoRA** | Balanced 22-script Indic OCR train (`5,398` anchor+tail crops, `340` steps, `r=32`) | Permissive Open Research (`Apache-2.0` / `CC BY 4.0`) | `IndicOCR Base 79.39%` (`-42%` decoding loops vs base) |
| **`doc_mmstar_v7` LoRA** | Zero-training Rank-64 SVD (`T4 - Drishti-2B`) | Derived from `Apache-2.0` checkpoints | `0` extra training examples (`DocVQA 95.69%`) |
| **`tool_bfcl_v7` LoRA** | Zero-training Rank-64 SVD (`0.5*v5 + 0.5*v7 - Drishti-2B`) | Derived from `Apache-2.0` checkpoints | `0` extra training examples (`BFCL-v3 87.00%` mean) |

---

## Explicitly Excluded (Blocked for License Hygiene)

To keep commercial enterprise deployment safe without GPL copyleft or non-commercial restrictions:
- **`ChartQA` Training Split (`GPL-3.0`) — EXCLUDED** *(never used for training; only `ChartQA` test validation split was used for read-only evaluation).*
- **`UGround` GUI Training Data (`CC-BY-NC`) — EXCLUDED** *(UI grounding `ScreenSpot-v2 88.05%` comes from permissive grounding/general data only).*

---

## Audio Asset Provenance
- `assets/drishti_2b_bgm_cc0.mp3` (used in `drishti_2b_demo.mp4`) is 100% programmatically synthesized original audio released under **CC0 1.0 Universal (Public Domain)**.
