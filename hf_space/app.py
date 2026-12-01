"""Interactive Gradio 5 Playground for Drishti-2B (Welltech AI).

Supports two backends seamlessly:
1. Hugging Face ZeroGPU (`@spaces.GPU`):
   - Pre-downloads `Welltech-AI/Drishti-2B` + 4 specialist LoRAs to local NVMe at startup
     with ZERO `torch.cuda` calls in the parent process (preventing ZeroGPU fork poison).
   - Loads BF16 base + all 4 LoRAs cleanly inside the `@spaces.GPU` worker on CUDA.
2. Local `llama-server --lora-init-without-apply` mode when `DRISHTI_LLAMA_SERVER_URL`
   is set (sub-millisecond `POST /lora-adapters` hot-swapping).
"""

from __future__ import annotations

import base64
import io
import math
import os
import re
import time
from functools import lru_cache
from pathlib import Path
from typing import Optional

# Must be imported before torch / transformers / peft on HF ZeroGPU
try:
    import spaces  # type: ignore
    GPU_DECORATOR = spaces.GPU(duration=120)
except Exception:
    def GPU_DECORATOR(fn):
        return fn

import gradio as gr
import requests
from huggingface_hub import snapshot_download
from PIL import Image

BASE_MODEL_ID = os.environ.get("DRISHTI_BASE_MODEL", "Welltech-AI/Drishti-2B")
LORA_REPO_ID = os.environ.get("DRISHTI_LORA_REPO", "Welltech-AI/Drishti-2B-LoRAs")
LLAMA_URL = os.environ.get("DRISHTI_LLAMA_SERVER_URL", "").rstrip("/")
EXAMPLES_DIR = Path(__file__).resolve().parent / "examples"
END_IDS = [248046, 248044]

ADAPTER_CHOICES = [
    ("Base (General VQA / GUI Grounding / Multi-turn Agent)", "base"),
    ("doc_mmstar_v7 (Documents & Invoices · 95.7% DocVQA)", "doc_mmstar_v7"),
    ("formula_hme_v7 (Handwritten Math & OCR · 861 OCRBench)", "formula_hme_v7"),
    ("indic_ocr_v7 (22 Indian Scripts · 79.4% IndicOCR)", "indic_ocr_v7"),
    ("tool_bfcl_v7 (Structured JSON & Tool Calling · 87.0% BFCL)", "tool_bfcl_v7"),
]
LORA_NAMES = [k for _, k in ADAPTER_CHOICES if k != "base"]


def _prep_image(image: Image.Image, max_pixels: int = 1280 * 1280) -> Image.Image:
    im = image.convert("RGB")
    w, h = im.size
    scale = 1.0
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / (w * h))
    if min(w, h) * scale < 56:
        scale = 56.0 / max(1, min(w, h))
    if abs(scale - 1.0) > 1e-3:
        im = im.resize((max(56, round(w * scale)), max(56, round(h * scale))), Image.Resampling.LANCZOS)
    return im


def _encode_png_b64(image: Image.Image) -> str:
    buf = io.BytesIO()
    _prep_image(image).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>\s*", "", text or "", flags=re.DOTALL).strip()


def _infer_via_llama_server(
    image: Optional[Image.Image],
    prompt: str,
    adapter: str,
    think_mode: bool,
    max_tokens: int,
) -> tuple[str, str]:
    t_swap0 = time.perf_counter()
    resp = requests.get(f"{LLAMA_URL}/lora-adapters", timeout=10)
    resp.raise_for_status()
    adapters = resp.json()
    payload = [
        {
            "id": int(a["id"]),
            "scale": 1.0 if (adapter != "base" and adapter in str(a.get("path", "")).lower()) else 0.0,
        }
        for a in adapters
    ]
    r_sw = requests.post(f"{LLAMA_URL}/lora-adapters", json=payload, timeout=15)
    r_sw.raise_for_status()
    swap_ms = round((time.perf_counter() - t_swap0) * 1000.0, 1)

    content = []
    if image is not None:
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_encode_png_b64(image)}"}})
    content.append({"type": "text", "text": prompt})

    chat_req = {
        "model": "drishti-2b",
        "messages": [{"role": "user", "content": content}],
        "temperature": 0.0,
        "max_tokens": int(max_tokens),
        "chat_template_kwargs": {"enable_thinking": bool(think_mode)},
    }
    t0 = time.perf_counter()
    r = requests.post(f"{LLAMA_URL}/v1/chat/completions", json=chat_req, timeout=120)
    r.raise_for_status()
    data = r.json()
    dt = round(time.perf_counter() - t0, 2)
    text = data["choices"][0]["message"]["content"] or ""
    if not think_mode:
        text = _strip_think(text)
    usage = data.get("usage") or {}
    comp_tok = int(usage.get("completion_tokens", 0) or 0)
    tps = round(comp_tok / dt, 1) if dt > 0 and comp_tok > 0 else 0.0
    status = f"**Backend:** `llama.cpp` | **Adapter:** `{adapter}` (swap `{swap_ms} ms`) | **`{dt}s`** · `{comp_tok}` tok (`{tps} tok/s`)"
    return text.strip(), status


@lru_cache(maxsize=1)
def _ensure_local_snapshots() -> tuple[str, str]:
    base_dir = snapshot_download(
        BASE_MODEL_ID,
        allow_patterns=["*.json", "*.jinja", "*.safetensors", "tokenizer*", "preprocessor*"],
    )
    lora_dir = snapshot_download(
        LORA_REPO_ID,
        allow_patterns=[f"{name}/*" for name in LORA_NAMES],
    )
    return base_dir, lora_dir


@lru_cache(maxsize=1)
def _load_gpu_stack():
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    base_dir, lora_dir = _ensure_local_snapshots()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoProcessor.from_pretrained(base_dir, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        base_dir,
        dtype=torch.bfloat16,
        trust_remote_code=True,
    ).to(device)

    loaded_adapters: list[str] = []
    for key in LORA_NAMES:
        sub_path = str(Path(lora_dir) / key)
        if not loaded_adapters:
            model = PeftModel.from_pretrained(
                model, sub_path, adapter_name=key, is_trainable=False, torch_device=device
            )
        else:
            model.load_adapter(sub_path, adapter_name=key, is_trainable=False, torch_device=device)
        loaded_adapters.append(key)
    model.eval()
    return model, processor, loaded_adapters, device


@GPU_DECORATOR
def _infer_via_transformers(
    image: Optional[Image.Image],
    prompt: str,
    adapter: str,
    think_mode: bool,
    max_tokens: int,
) -> tuple[str, str]:
    import torch

    model, processor, loaded, device = _load_gpu_stack()

    use_lora = adapter != "base" and adapter in loaded and hasattr(model, "set_adapter")
    if use_lora:
        model.set_adapter(adapter)
        active_ctx = None
        active_lbl = adapter
    elif hasattr(model, "disable_adapter"):
        active_ctx = model.disable_adapter()
        active_lbl = "base"
    else:
        active_ctx = None
        active_lbl = "base"

    prep_img = _prep_image(image) if image is not None else None
    content = []
    if prep_img is not None:
        content.append({"type": "image", "image": prep_img})
    content.append({"type": "text", "text": prompt})
    messages = [{"role": "user", "content": content}]

    rendered = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=bool(think_mode),
    )
    if isinstance(rendered, list):
        rendered = rendered[0]

    inputs = processor(
        text=[rendered],
        images=[prep_img] if prep_img is not None else None,
        padding=True,
        return_tensors="pt",
    ).to(device)

    gen_kwargs = {
        "max_new_tokens": int(max_tokens),
        "do_sample": False,
        "eos_token_id": END_IDS,
    }
    t0 = time.perf_counter()
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
        if active_ctx is not None:
            with active_ctx:
                out_ids = model.generate(**inputs, **gen_kwargs)
        else:
            out_ids = model.generate(**inputs, **gen_kwargs)
    dt = round(time.perf_counter() - t0, 2)

    gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
    raw_text = processor.decode(gen_ids, skip_special_tokens=True)
    text = raw_text if think_mode else _strip_think(raw_text)
    toks = len(gen_ids)
    tps = round(toks / dt, 1) if dt > 0 else 0.0
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    status = f"**Backend:** `{gpu_name}` (ZeroGPU) | **Adapter:** `{active_lbl}` | **`{dt}s`** · `{toks}` tok (`{tps} tok/s`)"
    return text.strip(), status


def run_inference(
    image: Optional[Image.Image],
    prompt: str,
    adapter: str,
    think_mode: bool,
    max_tokens: int,
) -> tuple[str, str]:
    if not (prompt or "").strip():
        return "Please enter a prompt.", "Status: waiting for prompt"
    if LLAMA_URL:
        return _infer_via_llama_server(image, prompt, adapter, think_mode, max_tokens)
    return _infer_via_transformers(image, prompt, adapter, think_mode, max_tokens)


def _sample_examples() -> list[list]:
    ex = []
    specs = [
        (
            "sample_math.png",
            "Transcribe all mathematical formulas in this image into clean LaTeX expressions, one per line. Output ONLY LaTeX.",
            "formula_hme_v7",
            False,
            512,
        ),
        (
            "sample_invoice.png",
            'Extract "vendor", "invoice_id", "date", and "total_due" from this invoice as strict JSON only.',
            "doc_mmstar_v7",
            False,
            256,
        ),
        (
            "sample_indic.png",
            "Transcribe ONLY the Hindi Devanagari lines and numbers in this receipt image exactly, preserving line breaks. Omit the English header.",
            "indic_ocr_v7",
            False,
            256,
        ),
        (
            "sample_gui.png",
            'Locate the "Deploy Model" button in this UI screenshot. Output its normalized 0-1000 center point as JSON: {"point": [x, y]}.',
            "base",
            False,
            128,
        ),
    ]
    for fname, pr, adp, th, mtok in specs:
        fp = EXAMPLES_DIR / fname
        if fp.exists():
            ex.append([str(fp), pr, adp, th, mtok])
    return ex


def build_demo() -> gr.Blocks:
    with gr.Blocks(title="Drishti-2B — Live Playground (Welltech AI)", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # Drishti-2B (Welltech AI) — Live ZeroGPU Playground
            **2.21B `Qwen3.5-2B` • `1.20 GiB` Q4_K_M / `1.87 GiB` Q8_0 • Apache-2.0 • 4 Hot-Swappable LoRAs**
            By Shashank Rathore & Mayank Rathore · [Model](https://huggingface.co/Welltech-AI/Drishti-2B) · [GGUF](https://huggingface.co/Welltech-AI/Drishti-2B-GGUF) · [GitHub](https://github.com/Welltech-AI/Drishti-2B)

            Upload any document, receipt, math formula, Indian script image, or UI screenshot (or ask a text-only coding/tool question) and test all 4 specialist LoRAs live.
            """
        )
        with gr.Row():
            with gr.Column(scale=1):
                img_in = gr.Image(type="pil", label="Input Image (Optional for text/tool tasks)")
                prompt_in = gr.Textbox(
                    lines=3,
                    label="Prompt",
                    placeholder="Extract JSON, transcribe Indic text/LaTeX, locate UI buttons, or ask a question...",
                )
                adapter_in = gr.Dropdown(
                    choices=ADAPTER_CHOICES,
                    value="base",
                    label="Specialist LoRA Adapter (114 LM Modules · 228/228 Tensors)",
                )
                with gr.Row():
                    think_in = gr.Checkbox(value=False, label="Think Mode (for MathVista / MMStar)")
                    max_tok_in = gr.Slider(64, 1536, value=512, step=64, label="Max Output Tokens")
                run_btn = gr.Button("Run Drishti-2B", variant="primary")
            with gr.Column(scale=1):
                out_text = gr.Textbox(lines=15, label="Model Output", show_copy_button=True)
                out_meta = gr.Markdown("Ready.")

        examples = _sample_examples()
        if examples:
            gr.Examples(
                examples=examples,
                inputs=[img_in, prompt_in, adapter_in, think_in, max_tok_in],
                label="Quick Benchmark Examples (1 Click)",
            )

        run_btn.click(
            fn=run_inference,
            inputs=[img_in, prompt_in, adapter_in, think_in, max_tok_in],
            outputs=[out_text, out_meta],
        )
    return demo


if not LLAMA_URL and os.environ.get("DRISHTI_SKIP_PRELOAD") != "1":
    _ensure_local_snapshots()


if __name__ == "__main__":
    build_demo().launch()
