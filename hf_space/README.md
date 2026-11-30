---
title: Drishti-2B — 2.2B Vision-Language + Hot-Swappable LoRAs
emoji: 🔮
colorFrom: amber
colorTo: indigo
sdk: gradio
sdk_version: 5.31.0
app_file: app.py
pinned: false
license: apache-2.0
suggested_hardware: zero-a10g
short_description: 2.2B Apache-2.0 VLM beating 4B-27B models with 4 lossless LoRAs
---

# Drishti-2B (Welltech AI) Interactive Demo

Interactive playground for **Drishti-2B** (`2.21B` standard `Qwen3.5-2B` architecture, `Apache-2.0`):
- **Document & Invoice VQA (`doc_mmstar_v7`)** — `95.69%` DocVQA ANLS (beats `GPT-4o` `92.8%`)
- **Handwritten Math & OCR (`formula_hme_v7`)** — `86.1%` OCRBench (`861/1,000`) & `83.0%` HME
- **22-Language Offline Indic OCR (`indic_ocr_v7`)** — `79.39%` word acc (`+29.8 pts` vs `Qwen3.8-27B`)
- **Tool Calling (`tool_bfcl_v7`) & GUI Grounding (`Base`)** — `87.0%` BFCL-v3 & `88.05%` ScreenSpot-v2

Supports **local `llama-server` hot-swap mode** (set `DRISHTI_LLAMA_SERVER_URL=http://127.0.0.1:8080`) or **ZeroGPU Transformers + PEFT** automatically on Hugging Face Spaces.
