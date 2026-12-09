# Qwen4-35B-A3B OpenVINO Direct-I/O Runner & OpenAI-Compatible Server

A lightweight, cache-bypassing OpenVINO runner and OpenAI-compatible FastAPI server engineered to run **Qwen4-35B-A3B** (`OpenVINO/Qwen4-35B-A3B-int4-ov`) on **32 GB unified-memory Intel Core Ultra systems** (such as the Intel Core Ultra X7 358H with Intel Arc B390 iGPU) without OS page-cache swap thrashing.

---

## Why This Exists

Qwen4-35B-A3B combines a 35B Mixture-of-Experts (3B active) backbone with a massive **~20.5B-parameter Layer 2 n-gram (Engram) lookup table** (`160,003,584 × 128` rows, `~19.4 GiB` in INT8).

* **OVMS (OpenVINO Model Server)** does not currently support streaming the n-gram embedding table from disk, causing out-of-memory failures on 32 GB unified-RAM machines.
* **`openvino-genai` (nightly)** loads `openvino_ngram_embeddings_model.bin` via OS `mmap`, which gradually floods the OS page cache with mapped SSD pages—crowding out Arc iGPU model weights and triggering severe swap thrashing on long prompts or multi-turn coding sessions.

**This runner solves both bottlenecks** by parsing the exact byte offsets of the n-gram table and per-row `float16` quantization scales directly from `openvino_ngram_embeddings_model.xml` and reading only the 16 required rows per token from the NVMe SSD using **unbuffered direct I/O** (`O_DIRECT` on Linux, `FILE_FLAG_NO_BUFFERING` on Windows) paired with a strictly bounded ~256 MB hot-row cache.

---

## Architecture

1. **Zero-Copy XML Offset Discovery (`inspect_and_split_ngram_xml`):**
   * Parses `openvino_ngram_embeddings_model.xml` on first startup without mapping the `19.4 GiB` `.bin` file.
   * Extracts the exact byte offset of the `int8` embedding table and loads the `~305 MB` `float16` per-row dequantization scale vector into RAM.
   * Splits `openvino_ngram_embeddings_model.xml` into two tiny (`<50 KB`) math-only submodels (`ngram_hasher_only.xml` and `ngram_post_only.xml`) so OpenVINO computes the exact 16 bigram/trigram row indices per token and post-gather projection while Python handles the unbuffered SSD read in between.
2. **Cache-Bypassing NVMe Reader (`UnbufferedBinReader`):**
   * Uses `libc.pread` with `os.O_DIRECT` (Linux) or `CreateFileW` with `FILE_FLAG_NO_BUFFERING` (Windows) and 4 KB page-aligned `mmap` bounce buffers—consuming **0 bytes** of OS file cache.
   * Deduplicates repeated row IDs via `np.unique` and parallelizes prefill disk reads across a configurable worker pool (`IO_WORKERS=12`).
   * Maintains a strictly capped FIFO hot-row cache (`MAX_CACHE_ROWS=2_000_000`, ~256 MB) to accelerate frequent English and code n-grams.
3. **Intel Arc iGPU Execution (`openvino_language_model.xml`):**
   * Compiles the slimmed 35B-A3B INT4 MoE backbone onto `"GPU"` with `KV_CACHE_PRECISION="u8"` and persistent shader caching (`ov_gpu_cache`).
4. **OpenAI-Compatible Streaming & Tool-Calling API:**
   * Exposes `/v1/chat/completions` (SSE streaming & non-streaming) and `/v1/models` with `<tool_call>` parsing for **Cline**, **Roo Code**, **Continue**, and **OpenCode**.

---

## Benchmark Results (Intel Core Ultra X7 358H / Arc B390 / 32 GB RAM)

Measured with `llm-benchy` on `OpenVINO/Qwen4-35B-A3B-int4-ov`:

| Test | Throughput (`t/s`) | Peak (`t/s`) | TTFT (`ms`) | RAM Behavior |
| :--- | :---: | :---: | :---: | :--- |
| **`pp512` (Prompt Prefill)** | `343.31 ± 10.11` | — | `1495.33 ± 43.25` | Bounded (~21–24 GB total) |
| **`tg128` (Token Generation)** | `22.75 ± 0.12` | `23.00` | — | Zero OS page-cache bloat |

---

## Quick Start

### 1. Create Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .\.venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### 2. Download the OpenVINO Checkpoint

```bash
pip install huggingface_hub
huggingface-cli download OpenVINO/Qwen4-35B-A3B-int4-ov --local-dir Qwen4-35B-A3B-int4-ov
```

### 3. Start the OpenAI-Compatible Server

```bash
python3 qwen4_ov_directio.py
```

*(Note: The first launch compiles OpenVINO GPU shaders into `Qwen4-35B-A3B-int4-ov/ov_gpu_cache`, which takes ~1–2 minutes. Subsequent startups take a few seconds.)*

---

## Configuration (Environment Variables)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_DIR` | `Qwen4-35B-A3B-int4-ov` | Path to the downloaded OpenVINO IR model directory |
| `MODEL_ID` | `OpenVINO/Qwen4-35B-A3B-int4-ov` | Model identifier advertised on `/v1/models` |
| `HOST` | `0.0.0.0` | Bind address for FastAPI / Uvicorn |
| `PORT` | `8000` | HTTP server port |
| `IO_WORKERS` | `12` | Number of parallel threads for `O_DIRECT` prefill SSD reads |
| `MAX_CACHE_ROWS` | `2000000` | Maximum hot n-gram rows cached in RAM (~256 MB cap) |

---

## Connecting VS Code Coding Agents (Cline / Roo Code / Continue / OpenCode)

Configure your coding agent with an **OpenAI-Compatible** provider:

* **Base URL:** `http://localhost:8000/v1`
* **API Key:** `local` (any non-empty string)
* **Model ID:** `OpenVINO/Qwen4-35B-A3B-int4-ov`

---

## Benchmarking & Verification

### Quick `curl` Test
```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "OpenVINO/Qwen4-35B-A3B-int4-ov",
    "messages": [{"role": "user", "content": "Write a hello world in Rust"}],
    "stream": true
  }'
```

### Run `llm-benchy`
```bash
llm-benchy --base-url http://localhost:8000/v1 --model OpenVINO/Qwen4-35B-A3B-int4-ov
```

---

## Files & Implementations

* `CMakeLists.txt`, `include/`, `src/` — Zero-Python C++17 OpenVINO runner (`qwen4-ov-cpp`) with `O_DIRECT` + F16C/AVX2 n-gram streaming, ~272 MB direct-mapped hot-row cache, OpenVINO Tokenizers, Qwen4 XML `<function=...>` tool-call parsing, and two-tier hybrid KV/GatedDeltaNet prefix caching (`ENABLE_PREFIX_CACHE=1`, `MAX_PREFIX_CACHE_MB=1024`).
* `qwen4_ov_directio.py` — Reference Python OpenAI-compatible FastAPI server with multi-threaded `O_DIRECT` NVMe n-gram streaming, bounded hot-row cache, and tool-calling support.
* `requirements.txt` — Python dependencies for the reference Python runner.

---

## Native C++17 Runner (`qwen4-ov-cpp`)

### Build
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```
*(If OpenVINO runtime libraries are not in `.venv` or standard system paths, pass `-DOPENVINO_LIB_DIR=/path/to/openvino/libs`.)*

### Run & Verify
```bash
# 1. Self-test ChatML formatter & XML tool-call parser (no model required)
./build/qwen4-ov-cpp --test-chat-template

# 2. Verify O_DIRECT + F16C/AVX2 n-gram dequantization accuracy
./build/qwen4-ov-cpp --verify-ngram 12345

# 3. Single-prompt CLI test
./build/qwen4-ov-cpp --prompt "Write a C++ quicksort"

# 4. Start OpenAI-compatible HTTP/SSE server (with hybrid prefix cache enabled)
./build/qwen4-ov-cpp
```

### Additional C++ Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `ENABLE_PREFIX_CACHE` | `1` | `1` enables two-tier hybrid KV/GatedDeltaNet/`ngram_history` prefix caching (`f16` KV); `0` disables it (`u8` KV) |
| `MAX_PREFIX_CACHE_MB` | `1024` | Hard LRU RAM cap (MiB) for prefix state snapshots |
| `LLM_DEVICE` | `GPU` | Target OpenVINO device for `openvino_language_model.xml` |
| `OV_TOKENIZERS_PATH` | *(auto)* | Explicit path to `libopenvino_tokenizers.so` |
