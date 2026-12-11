# Qwen4-35B-A3B Zero-Python C++17 OpenVINO Runner (`qwen4-ov-cpp`)

A standalone, zero-Python C++17 OpenVINO runner and OpenAI-compatible HTTP/SSE server engineered to run **Qwen4-35B-A3B** (`OpenVINO/Qwen4-35B-A3B-int4-ov`) on **32 GB unified-memory Intel Core Ultra systems** (such as the Intel Core Ultra X7 358H with Intel Arc B390 iGPU) without OS page-cache swap thrashing.

---

## Why This Exists

Qwen4-35B-A3B combines a 35B Mixture-of-Experts (3B active) backbone with a massive **~20.5B-parameter Layer 2 n-gram (Engram) lookup table** (`160,003,584 × 128` rows, `~19.4 GiB` in INT8).

* **OVMS (OpenVINO Model Server)** does not currently support streaming the n-gram embedding table from disk, causing out-of-memory failures on 32 GB unified-RAM machines.
* **`openvino-genai`** loads `openvino_ngram_embeddings_model.bin` via OS `mmap`, which gradually floods the OS page cache with mapped SSD pages—crowding out Arc iGPU model weights and triggering severe swap thrashing on long prompts or multi-turn coding sessions.

**`qwen4-ov-cpp` solves both bottlenecks in native C++17** by parsing the exact byte offsets of the n-gram table and per-row `float16` quantization scales directly from `openvino_ngram_embeddings_model.xml`, reading only the required rows per token from the NVMe SSD using **unbuffered direct I/O** (`O_DIRECT` + 4 KB page-aligned bounce buffers) paired with a strictly bounded ~274 MiB direct-mapped hot-row cache and two-tier hybrid KV/recurrent prefix caching.

---

## Architecture

1. **Zero-Copy XML Offset Discovery & IR Graph Slicing (`xml_meta`):**
   * Parses `openvino_ngram_embeddings_model.xml` on startup without mapping the `.bin` file.
   * Extracts the exact byte offset of the `int8` embedding table and loads the `~305 MiB` `float16` per-row dequantization scale vector into RAM.
   * Automatically slices `openvino_ngram_embeddings_model.xml` into `ngram_hasher_only.xml` and `ngram_post_only.xml` on first run so OpenVINO computes the n-gram row indices and post-gather projection while C++ handles unbuffered NVMe reads in between.
2. **Cache-Bypassing NVMe Reader (`NgramDirectReader`):**
   * Uses `pread` with `O_DIRECT` and per-OpenMP-thread 4 KB-aligned 8 KB bounce buffers—consuming **0 bytes** of OS page cache.
   * Maintains a `2,097,152`-slot (`2^21`, ~274 MiB) direct-mapped `int8` hot-row cache guarded by 1-byte per-slot atomic spinlocks.
   * Dequantizes `int8` rows × `float16` scales using hardware **F16C + AVX2** intrinsics (`_mm256_cvtph_ps`, `_mm256_cvtepi8_epi32`, `_mm256_mul_ps`, `_mm256_cvtps_ph`) directly into persistent `ov::Tensor` buffers.
3. **Two-Tier Hybrid KV / Recurrent Prefix Cache (`PagedPrefixCache` / `HybridPrefixCache`):**
   * In PagedAttention mode (`ENABLE_PAGED_ATTENTION=1`), `PagedPrefixCache` pins full physical GQA KV blocks (`block_size = 16`) and Linear-Attention (`la.*`) checkpoint slots directly in GPU USM via reference counts (**0 ms** state copy, with shared block deduplication across Tier 1 and Tier 2) plus synchronized MTP draft states (`last_hc_hidden` + MTP KV states) within `MAX_PREFIX_CACHE_MB=1024`.
   * In legacy stateful mode (`--no-paged-attention`), `HybridPrefixCache` captures and restores OpenVINO `VariableState` tensors (both GQA KV caches and GatedDeltaNet recurrent states).
   * Tier 1 caches the static system prompt + `<tools>` prefix across sessions; Tier 2 caches the latest multi-turn conversation checkpoint so follow-up turns prefill only the new delta tokens.
4. **Intel Arc iGPU Execution, Hybrid PagedAttention + MTP & Native Tokenization (`Qwen4Engine` + `PagedAttentionRuntime`):**
   * Loads `libopenvino_tokenizers.so` to run `openvino_tokenizer.xml` and `openvino_detokenizer.xml` on `"CPU"`.
   * By default (`ENABLE_PAGED_ATTENTION=1`), applies OpenVINO's native `ov::pass::SDPAToPagedAttention` transformation to convert all GQA KV caches and GatedDeltaNet linear-attention (`la.*`) states into explicit GPU USM `ov::RemoteTensor` block pools (`KV_CACHE_PRECISION=u8`, persistent cache in `ov_pa_gpu_cache`). Rolling back a rejected MTP draft token takes **0 ns** on GPU (freeing trailing GQA block IDs and selecting the post-token-0 LA slot with zero state copies and no recovery forward pass).
   * Pass `--no-paged-attention` / `ENABLE_PAGED_ATTENTION=0` to use the legacy `VariableState` stateful path (`ov_gpu_cache`).
   * When `openvino_mtp_model.xml` is present and `ENABLE_MTP=1`, taps `hc_hidden_states` in memory on the language model and fuses last-token slicing + cloned `lm_head` weights onto the MTP draft model (zero disk rewrite, single GPU dispatch per draft step).
5. **OpenAI-Compatible Streaming & Tool-Calling API (`main.cpp` + `chat_template`):**
   * Exposes `/health`, `/v1/models`, and `/v1/chat/completions` (SSE streaming & non-streaming) via `cpp-httplib` and `nlohmann/json`, routing `<think>...</think>` into OpenAI `reasoning_content` (`delta.reasoning_content` / `message.reasoning_content`) and parsing Qwen4 XML `<function=NAME><parameter=KEY>VALUE</parameter></function>` tool calls for **Cline**, **Roo Code**, **Continue**, and **OpenCode**.

---

## Quick Start

### 1. Download Standalone OpenVINO C++ SDK & Build `qwen4-ov-cpp`

No Python virtual environment is required. Fetch the OpenVINO C++ headers, runtime plugins, `libopenvino_tokenizers.so`, and bundled oneTBB into `third_party/openvino/`, then build:

```bash
./scripts/fetch-openvino.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j$(nproc)
```
*(Pass `--version 2027.0.0.0.dev20261208` or `--platform ubuntu22_x86_64` to `fetch-openvino.sh` if needed, or pass `-DOPENVINO_DIR=/path/to/openvino` / `-DOPENVINO_LIB_DIR=/path/to/libs` to CMake to use a custom SDK path.)*

### 2. Download the OpenVINO Checkpoint

```bash
huggingface-cli download OpenVINO/Qwen4-35B-A3B-int4-ov --local-dir Qwen4-35B-A3B-int4-ov
```

### 3. Verify & Start the OpenAI-Compatible Server

```bash
# Self-test ChatML formatter & XML tool-call parser (no model required)
./build/qwen4-ov-cpp --test-chat-template

# Self-test incremental O(1) detokenizer & tail stop-string matcher (no model required)
./build/qwen4-ov-cpp --test-stream-detok

# Self-test MTP in-memory graph surgery, selective rollback & prefix cache sync (no model required)
./build/qwen4-ov-cpp --test-mtp

# Self-test PagedAttention block manager, Linear-Attention slot ring & SDPAToPagedAttention IR (no model required)
./build/qwen4-ov-cpp --test-paged-attention

# Verify O_DIRECT + F16C/AVX2 n-gram dequantization accuracy
./build/qwen4-ov-cpp --verify-ngram 12345

# Single-prompt CLI test
./build/qwen4-ov-cpp --prompt "Write a C++ quicksort"

# Start OpenAI-compatible HTTP/SSE server
./build/qwen4-ov-cpp
```

*(Note: The first launch compiles OpenVINO GPU shaders into `Qwen4-35B-A3B-int4-ov/ov_pa_gpu_cache` (or `ov_gpu_cache` with `--no-paged-attention`), which takes ~1–2 minutes. By default `GPU_CACHE_MODE=size` writes a weightless cache (~tens of MB) referencing the `.bin` weights; set `GPU_CACHE_MODE=speed` for a weightful blob (~17 GB) with the fastest cold reload.)*

---

## Docker

Pull the prebuilt zero-Python Ubuntu 24.04 image from GitHub Container Registry (published automatically on `master` and `v*` tags via `.github/workflows/docker-publish.yml`):

```bash
docker pull ghcr.io/asssaf/qwen4_ov_directio:latest
```

Or build the image locally (with Intel OpenCL & Level Zero GPU runtime) from the repository root:

```bash
docker build -f docker/Dockerfile -t qwen4-ov-cpp .
```

*(Optional build arguments: `--build-arg OV_VERSION=2027.0.0.0.dev20261208`, `--build-arg OV_ARCHIVE_URL=...`, or `--build-arg TARGET_MARCH=native` to tune for the host CPU instead of portable `x86-64-v3` AVX2+F16C.)*

Run the model-free self-tests:

```bash
docker run --rm qwen4-ov-cpp --test-chat-template
docker run --rm qwen4-ov-cpp --test-stream-detok
docker run --rm qwen4-ov-cpp --test-mtp
docker run --rm qwen4-ov-cpp --test-paged-attention
```

Start the OpenAI-compatible server with Intel Arc GPU passthrough:

```bash
docker run --rm -it \
  --device /dev/dri \
  --group-add "$(stat -c '%g' /dev/dri/renderD128)" \
  -p 8000:8000 \
  -v /path/to/Qwen4-35B-A3B-int4-ov:/models \
  qwen4-ov-cpp
```

*(Mount `/models` as a writable local NVMe bind mount so `O_DIRECT` n-gram reads, sliced n-gram XMLs, and `ov_pa_gpu_cache` work cleanly. Pass `-e LLM_DEVICE=CPU` for CPU-only execution.)*

---

## Configuration (Environment Variables)

| Variable | Default | Description |
| :--- | :--- | :--- |
| `MODEL_DIR` | `Qwen4-35B-A3B-int4-ov` | Path to the downloaded OpenVINO IR model directory |
| `MODEL_ID` | `OpenVINO/Qwen4-35B-A3B-int4-ov` | Model identifier advertised on `/v1/models` |
| `HOST` | `0.0.0.0` | Bind address for HTTP server |
| `PORT` | `8000` | HTTP server port |
| `ENABLE_PREFIX_CACHE` | `1` | `1` enables two-tier hybrid KV/GatedDeltaNet/`ngram_history`/MTP prefix caching (zero-copy USM pinning under PagedAttention, `VariableState` snapshots under `--no-paged-attention`); `0` disables it |
| `MAX_PREFIX_CACHE_MB` | `1024` | Hard LRU RAM cap (MiB) for prefix state snapshots |
| `ENABLE_MTP` | `1` | `1` enables Multi-Token Prediction speculative decoding when `openvino_mtp_model.xml` is present; `0` disables MTP |
| `ENABLE_PAGED_ATTENTION` | `1` | `1` transforms LM with `SDPAToPagedAttention` + GPU USM block pools + `u8` KV cache + zero-copy MTP rollback; `0` uses stateful `VariableState` path |
| `PA_NUM_GQA_BLOCKS` | `512` | Initial physical GQA KV blocks allocated (`block_size=16`, `512 × 16 = 8192` tokens); auto-grows on demand up to `PA_MAX_GQA_BLOCKS` |
| `PA_MAX_GQA_BLOCKS` | `8192` | Maximum physical GQA KV blocks for on-demand auto-growth (`block_size=16`, `8192 × 16 = 131072` max context tokens; set equal to `PA_NUM_GQA_BLOCKS` to disable growth) |
| `PREFILL_CHUNK_SIZE` | `2048` | Maximum tokens processed per prefill chunk to bound peak GPU activation memory on long prompts; `0` disables chunking |
| `GPU_CACHE_MODE` | `size` | OpenVINO GPU disk cache mode: `size` (weightless cache referencing `.bin` weights, ~tens of MB), `speed` (weightful compiled blob, fastest restart, ~17 GB), or `off` (disable GPU disk cache) |
| `REASONING_EFFORT` | `high` | Default reasoning effort level (`xhigh`, `high`, `low`, or `off`) |
| `PA_NUM_LA_SLOTS` | `8` | Bounded physical slot ring for GatedDeltaNet linear-attention state checkpoints (slot `0` reserved zeroed; minimum `4`) |
| `MTP_DEVICE` | *(same as `LLM_DEVICE`)* | Target OpenVINO device for `openvino_mtp_model.xml` |
| `LLM_DEVICE` | `GPU` | Target OpenVINO device for `openvino_language_model.xml` |
| `OV_TOKENIZERS_PATH` | *(auto)* | Explicit path to `libopenvino_tokenizers.so` |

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

## Files

* `.github/workflows/docker-publish.yml` — GitHub Actions workflow that builds, self-tests, and publishes the Docker image to GitHub Container Registry (`ghcr.io`).
* `docker/Dockerfile` — Multi-stage, zero-Python Ubuntu 24.04 image with OpenVINO C++ runtime and Intel GPU OpenCL/Level Zero drivers.
* `.dockerignore` — Excludes local build artifacts, SDK caches, and model directories from Docker build contexts.
* `scripts/fetch-openvino.sh` — Downloads standalone OpenVINO C++ headers, runtime plugins, `libopenvino_tokenizers.so`, and oneTBB into `third_party/openvino/`.
* `CMakeLists.txt` — C++17 build configuration with OpenVINO SDK and `FetchContent` (`cpp-httplib`, `nlohmann/json`) setup.
* `src/xml_meta.hpp` / `src/xml_meta.cpp` — XML byte-offset parser and automatic n-gram IR graph slicer.
* `src/ngram_direct_io.hpp` / `src/ngram_direct_io.cpp` — OpenMP `O_DIRECT` NVMe reader, 2M-slot bounded cache, and F16C/AVX2 dequantizer.
* `src/chat_template.hpp` / `src/chat_template.cpp` — Qwen4 ChatML formatter and streaming/batch XML `<function=...>` tool-call parser.
* `src/stream_detok.hpp` / `src/stream_detok.cpp` — Incremental $O(1)$ sliding-window UTF-8 detokenizer, bounded tail stop-string matcher, and self-test.
* `src/prefix_cache.hpp` / `src/prefix_cache.cpp` — Two-tier LRU hybrid `VariableState` + `ngram_history` prefix cache.
* `src/paged_attention.hpp` / `src/paged_attention.cpp` — Hybrid `SDPAToPagedAttention` GQA block manager, Linear-Attention (`la.*`) checkpoint ring, GPU USM `RemoteTensor` pool allocator, and self-test.
* `src/qwen4_engine.hpp` / `src/qwen4_engine.cpp` — OpenVINO CPU/GPU pipeline, zero-copy decode buffers, and sampling.
* `src/main.cpp` — CLI runner and OpenAI-compatible HTTP/SSE server.
