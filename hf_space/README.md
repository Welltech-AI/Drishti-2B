---
title: Drishti-2B — Live Playground (Welltech AI)
emoji: 🔮
colorFrom: yellow
colorTo: indigo
sdk: gradio
sdk_version: 5.31.0
python_version: 3.12
app_file: app.py
pinned: false
license: apache-2.0
suggested_hardware: zero-a10g
short_description: Live ZeroGPU playground for Drishti-2B + 4 LoRAs
---

# Drishti-2B (Welltech AI) — Live ZeroGPU Playground

**Authors:** Shashank Rathore & Mayank Rathore (`Welltech AI`)

Interactive inference Space for **`Welltech-AI/Drishti-2B`** (`2.21B` standard `Qwen3.5-2B` architecture, `Apache-2.0`) with **all 4 lossless specialist LoRA adapters**:
- **`doc_mmstar_v7`** — Documents & Invoices (`95.69%` DocVQA, beats `GPT-4o` `92.8%`)
- **`formula_hme_v7`** — Handwritten Math & OCR (`861` OCRBench / `83.0%` HME)
- **`indic_ocr_v7`** — Offline 22-Script Indic OCR (`79.39%` vs `Qwen3.8-27B` `49.6%`)
- **`tool_bfcl_v7`** — Structured JSON & Tool Calling (`87.0%` BFCL-v3)

Also works locally against `llama-server --lora-init-without-apply` by setting `DRISHTI_LLAMA_SERVER_URL=http://127.0.0.1:8080`.
