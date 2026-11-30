# Running Drishti-2B in Ollama & `llama.cpp`

## Important Note on Vision (`mmproj`) & Hot-Swappable LoRAs

1. **Full Multimodal + 4 Lossless Hot-Swappable LoRAs (`Recommended`):**
   Use **`llama-server` (`llama.cpp` b4800+)** with `--mmproj` and `--lora-init-without-apply`, because `llama.cpp` natively loads the `Qwen3.5` vision projector (`mmproj-drishti-2b-Q8_0.gguf`) **and** hot-swaps our 4 `114`-module `F16` LoRAs in **~1 ms** via `POST /lora-adapters`.

2. **Text / Standard GGUF Import via Ollama (`ollama create`):**
   ```bash
   # Place drishti-2b-Q4_K_M.gguf (or Q8_0) in this folder, then:
   ollama create drishti-2b -f Modelfile.q4_k_m
   ollama run drishti-2b
   ```
   *(If your Ollama build uses external GGUF vision projectors via `ollama run hf.co/Welltech-AI/Drishti-2B-GGUF`, verify Ollama's Qwen3.5 vision-projector version first; for guaranteed multimodal + specialist LoRA routing today, use `llama-server` or `llama-mtmd-cli`.)*
