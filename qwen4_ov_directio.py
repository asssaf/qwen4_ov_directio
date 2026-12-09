import ctypes
import json
import mmap
import os
import platform
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, AsyncGenerator, Dict, List, Optional

import numpy as np
import openvino as ov
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openvino import opset13 as ops
from pydantic import BaseModel, Field
from transformers import AutoTokenizer
import uvicorn

MODEL_DIR = Path(os.getenv("MODEL_DIR", "Qwen4-35B-A3B-int4-ov"))
MODEL_ID = os.getenv("MODEL_ID", "OpenVINO/Qwen4-35B-A3B-int4-ov")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
IO_WORKERS = int(os.getenv("IO_WORKERS", "12"))
MAX_CACHE_ROWS = int(os.getenv("MAX_CACHE_ROWS", "2000000"))  # ~256 MB hard cap
SECTOR_SIZE = 4096

OV_DTYPE_MAP = {
    "f16": np.float16,
    "bf16": np.uint16,
    "f32": np.float32,
    "u8": np.uint8,
    "i8": np.int8,
    "u4": np.uint8,
    "i4": np.int8,
}

OV_TYPE_ENUM = {
    "f16": ov.Type.f16,
    "bf16": ov.Type.bf16,
    "f32": ov.Type.f32,
    "u8": ov.Type.u8,
    "i8": ov.Type.i8,
}


def inspect_and_split_ngram_xml(model_dir: Path) -> dict:
    """
    Parses openvino_ngram_embeddings_model.xml to locate the exact byte offsets
    of both the ~19.07 GB embedding table and the ~305 MB float16 per-row scale
    table inside openvino_ngram_embeddings_model.bin.
    """
    xml_path = model_dir / "openvino_ngram_embeddings_model.xml"
    hasher_xml = model_dir / "ngram_hasher_only.xml"
    post_xml = model_dir / "ngram_post_only.xml"

    tree = ET.parse(xml_path)
    table_meta = None
    scale_meta = None

    for layer in tree.findall(".//layer[@type='Const']"):
        data = layer.find("data")
        if data is None:
            continue
        byte_size = int(data.attrib.get("size", 0))
        shape = [int(d.text) for d in layer.find("output/port").findall("dim")]
        ov_type = data.attrib["element_type"]

        if byte_size > 10_000_000_000:
            np_dtype = OV_DTYPE_MAP[ov_type]
            cols = shape[1]
            row_bytes = (
                (cols // 2)
                if ov_type in ("u4", "i4")
                else (cols * np.dtype(np_dtype).itemsize)
            )
            table_meta = {
                "base_offset": int(data.attrib["offset"]),
                "byte_size": byte_size,
                "shape": tuple(shape),
                "ov_type": ov_type,
                "np_dtype": np_dtype,
                "row_bytes": row_bytes,
            }
        elif (
            len(shape) == 2
            and shape[0] > 100_000_000
            and shape[1] == 1
            and ov_type in ("f16", "f32")
        ):
            scale_meta = {
                "offset": int(data.attrib["offset"]),
                "rows": shape[0],
                "ov_type": ov_type,
                "np_dtype": OV_DTYPE_MAP[ov_type],
            }

    assert table_meta is not None, f"Could not find >10GB Const table in {xml_path}"

    if not (hasher_xml.exists() and post_xml.exists()):
        print("Splitting ngram XML into lightweight hasher and post-gather submodels...")
        core = ov.Core()
        ngram_model = core.read_model(str(xml_path))

        target_gather = None
        for op in ngram_model.get_ops():
            if op.get_type_info().name == "Gather":
                in0 = op.input_value(0).get_node()
                s = in0.get_output_partial_shape(0)
                if len(s) == 2 and s[0].is_static and s[0].get_length() > 100_000_000:
                    target_gather = op
                    break

        assert target_gather is not None, "Gather op not found in ngram IR!"

        index_submodel = ov.Model(
            results=[target_gather.input_value(1)],
            parameters=ngram_model.get_parameters(),
            name="ngram_hasher",
        )
        ov.save_model(index_submodel, str(hasher_xml))

        gathered_param = ops.parameter(
            target_gather.get_output_partial_shape(0),
            target_gather.get_output_element_type(0),
            name="gathered_rows",
        )
        gathered_param.output(0).set_names({"gathered_rows"})
        target_gather.output(0).replace(gathered_param.output(0))
        ngram_model.add_parameters([gathered_param])
        ngram_model.validate_nodes_and_infer_types()
        ov.save_model(ngram_model, str(post_xml))

    table_meta["scale_meta"] = scale_meta
    return table_meta


class _WorkerBounceBuffer:
    def __init__(self, size: int):
        self.mm = mmap.mmap(-1, size)
        self.buf = (ctypes.c_char * size).from_buffer(self.mm)
        self.addr = ctypes.addressof(self.buf)

    def close(self):
        del self.buf
        self.mm.close()


class ParallelUnbufferedBinReader:
    """
    Deduplicates n-gram row IDs, checks a strictly bounded 256 MB hot-row cache,
    and fetches cache misses via multi-threaded O_DIRECT / FILE_FLAG_NO_BUFFERING
    NVMe reads so the OS page cache never bloats 32 GB unified RAM.
    """

    def __init__(self, bin_path: Path, meta: dict, num_workers: int = 12, max_cache_rows: int = 2_000_000):
        self.base_offset = meta["base_offset"]
        self.row_bytes = meta["row_bytes"]
        self.dtype = np.dtype(meta["np_dtype"])
        self.elems_per_row = self.row_bytes // self.dtype.itemsize
        self.is_windows = platform.system() == "Windows"
        self.num_workers = max(1, num_workers)
        self.bounce_size = SECTOR_SIZE * 2

        # Strictly bounded hot-row cache (~256 MB max for 2M rows of 128 bytes)
        self.max_cache_rows = max(0, max_cache_rows)
        self._cache: Dict[int, np.ndarray] = {}

        self._tls = threading.local()
        self._all_buffers: List[_WorkerBounceBuffer] = []
        self._buf_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=self.num_workers)

        if self.is_windows:
            self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            self.handle = self.k32.CreateFileW(
                str(bin_path),
                0x80000000,  # GENERIC_READ
                0x00000001,  # FILE_SHARE_READ
                None,
                3,  # OPEN_EXISTING
                0x20000000 | 0x10000000,  # FILE_FLAG_NO_BUFFERING | RANDOM_ACCESS
                None,
            )
            if self.handle == ctypes.c_void_p(-1).value:
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            self.libc = ctypes.CDLL("libc.so.6", use_errno=True)
            self.libc.pread.argtypes = [
                ctypes.c_int,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int64,
            ]
            self.libc.pread.restype = ctypes.c_ssize_t
            self.fd = os.open(str(bin_path), os.O_RDONLY | os.O_DIRECT)

    def _get_worker_buffer(self) -> _WorkerBounceBuffer:
        wb = getattr(self._tls, "wb", None)
        if wb is None:
            wb = _WorkerBounceBuffer(self.bounce_size)
            self._tls.wb = wb
            with self._buf_lock:
                self._all_buffers.append(wb)
        return wb

    def _read_single_row(self, row_id: int) -> np.ndarray:
        wb = self._get_worker_buffer()
        byte_offset = self.base_offset + (row_id * self.row_bytes)
        aligned_offset = (byte_offset // SECTOR_SIZE) * SECTOR_SIZE
        shift = byte_offset - aligned_offset
        read_len = (
            SECTOR_SIZE
            if (shift + self.row_bytes) <= SECTOR_SIZE
            else SECTOR_SIZE * 2
        )

        if self.is_windows:
            ovl = ctypes.create_string_buffer(32)
            ctypes.c_uint64.from_buffer(ovl, 8).value = aligned_offset
            bytes_read = ctypes.c_uint32(0)
            ok = self.k32.ReadFile(
                self.handle,
                wb.addr,
                read_len,
                ctypes.byref(bytes_read),
                ovl,
            )
            if not ok:
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            n_read = self.libc.pread(
                self.fd, wb.addr, read_len, aligned_offset
            )
            if n_read < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err))

        return np.frombuffer(
            wb.mm,
            dtype=self.dtype,
            count=self.elems_per_row,
            offset=shift,
        ).copy()

    def _read_chunk(self, row_ids: np.ndarray) -> np.ndarray:
        chunk_out = np.empty((row_ids.size, self.elems_per_row), dtype=self.dtype)
        for i, rid in enumerate(row_ids):
            chunk_out[i] = self._read_single_row(int(rid))
        return chunk_out

    def fetch_rows(self, indices: np.ndarray) -> np.ndarray:
        flat_idx = indices.ravel()
        n = flat_idx.size

        # Fast path for single-token decode (16 rows)
        if n <= 32:
            out = np.empty((n, self.elems_per_row), dtype=self.dtype)
            misses_pos = []
            misses_ids = []
            for i in range(n):
                rid = int(flat_idx[i])
                cached = self._cache.get(rid)
                if cached is not None:
                    out[i] = cached
                else:
                    misses_pos.append(i)
                    misses_ids.append(rid)

            if misses_ids:
                if len(misses_ids) <= 4:
                    for pos, rid in zip(misses_pos, misses_ids):
                        row = self._read_single_row(rid)
                        out[pos] = row
                        self._put_cache(rid, row)
                else:
                    fetched = list(self._pool.map(self._read_single_row, misses_ids))
                    for pos, rid, row in zip(misses_pos, misses_ids, fetched):
                        out[pos] = row
                        self._put_cache(rid, row)

            return out.reshape(*indices.shape, self.elems_per_row)

        # Prefill path: deduplicate unique row IDs first
        unique_ids, inverse = np.unique(flat_idx, return_inverse=True)
        unique_rows = np.empty((unique_ids.size, self.elems_per_row), dtype=self.dtype)

        miss_indices = []
        miss_rids = []
        for idx_u, rid_np in enumerate(unique_ids):
            rid = int(rid_np)
            cached = self._cache.get(rid)
            if cached is not None:
                unique_rows[idx_u] = cached
            else:
                miss_indices.append(idx_u)
                miss_rids.append(rid)

        if miss_rids:
            miss_rids_arr = np.array(miss_rids, dtype=np.int64)
            splits = np.array_split(miss_rids_arr, min(self.num_workers, len(miss_rids)))
            chunks = list(self._pool.map(self._read_chunk, splits))
            fetched_all = np.concatenate(chunks, axis=0)
            unique_rows[miss_indices] = fetched_all
            for rid, row in zip(miss_rids, fetched_all):
                self._put_cache(rid, row)

        out = unique_rows[inverse]
        return out.reshape(*indices.shape, self.elems_per_row)

    def _put_cache(self, rid: int, row: np.ndarray):
        if self.max_cache_rows <= 0:
            return
        if len(self._cache) >= self.max_cache_rows:
            # Evict oldest inserted entry (FIFO) to stay strictly under memory budget
            oldest_key = next(iter(self._cache))
            del self._cache[oldest_key]
        self._cache[rid] = row

    def close(self):
        self._pool.shutdown(wait=True)
        with self._buf_lock:
            for wb in self._all_buffers:
                wb.close()
            self._all_buffers.clear()
        if self.is_windows:
            self.k32.CloseHandle(self.handle)
        else:
            os.close(self.fd)


class Qwen4DirectEngine:
    def __init__(self, model_dir: Path):
        self.meta = inspect_and_split_ngram_xml(model_dir)
        self.ov_type = OV_TYPE_ENUM.get(self.meta["ov_type"])

        bin_path = model_dir / "openvino_ngram_embeddings_model.bin"
        self.reader = ParallelUnbufferedBinReader(
            bin_path,
            self.meta,
            num_workers=IO_WORKERS,
            max_cache_rows=MAX_CACHE_ROWS,
        )

        scale_meta = self.meta.get("scale_meta")
        if scale_meta is not None:
            print(
                f"Loading per-row dequantization scales ({scale_meta['rows']} x {scale_meta['ov_type']})..."
            )
            self.scales = np.fromfile(
                str(bin_path),
                dtype=scale_meta["np_dtype"],
                count=scale_meta["rows"],
                offset=scale_meta["offset"],
            ).reshape(-1, 1)
        else:
            self.scales = None

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.stop_token_ids = set()
        if self.tokenizer.eos_token_id is not None:
            self.stop_token_ids.add(int(self.tokenizer.eos_token_id))
        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id >= 0:
            self.stop_token_ids.add(im_end_id)

        core = ov.Core()
        core.set_property("GPU", {"CACHE_DIR": str(model_dir / "ov_gpu_cache")})

        self.text_embed_req = core.compile_model(
            str(model_dir / "openvino_text_embeddings_model.xml"), "CPU"
        ).create_infer_request()
        self.hash_req = core.compile_model(
            str(model_dir / "ngram_hasher_only.xml"), "CPU"
        ).create_infer_request()

        post_model = core.read_model(str(model_dir / "ngram_post_only.xml"))
        gathered_port = post_model.input("gathered_rows")
        self.gathered_target_type = gathered_port.get_element_type()
        self.post_req = core.compile_model(post_model, "CPU").create_infer_request()

        llm_model = core.read_model(str(model_dir / "openvino_language_model.xml"))
        print("Compiling 35B MoE model on Intel Arc GPU...")
        self.llm_req = core.compile_model(
            llm_model, "GPU", config={"PERFORMANCE_HINT": "LATENCY"}
        ).create_infer_request()

        self._lock = threading.Lock()
        self.ngram_history = np.zeros((1, 2), dtype=np.int64)
        self._beam_idx = np.array([0], dtype=np.int32)
        print("Model ready.")

    def _format_gathered(self, raw_rows: np.ndarray, row_indices: np.ndarray):
        if self.scales is not None:
            row_scales = self.scales[row_indices]
            dequant = (raw_rows.astype(np.float16) * row_scales).astype(np.float32)
        else:
            dequant = raw_rows.astype(np.float32)

        if self.gathered_target_type == ov.Type.f32:
            return dequant
        if self.gathered_target_type == ov.Type.f16:
            return dequant.astype(np.float16)
        if self.gathered_target_type == ov.Type.bf16:
            tensor = ov.Tensor(ov.Type.bf16, dequant.shape)
            u16 = (dequant.view(np.uint32) >> 16).astype(np.uint16)
            np.frombuffer(tensor.data, dtype=np.uint16)[:] = u16.ravel()
            return tensor
        return dequant

    def _embed_step(self, token_ids: np.ndarray):
        self.text_embed_req.infer({"input": token_ids})
        inputs_embeds = self.text_embed_req.get_tensor("inputs_embeds").data

        self.hash_req.infer(
            {
                "input_ids": token_ids,
                "ngram_history": self.ngram_history,
            }
        )
        row_indices = self.hash_req.get_output_tensor(0).data

        raw_rows = self.reader.fetch_rows(row_indices)
        gathered_in = self._format_gathered(raw_rows, row_indices)

        self.post_req.infer(
            {
                "input_ids": token_ids,
                "ngram_history": self.ngram_history,
                "gathered_rows": gathered_in,
            }
        )
        ngram_embeds = self.post_req.get_tensor("ngram_embeddings").data
        self.ngram_history = self.post_req.get_tensor("new_ngram_history").data.copy()

        return inputs_embeds, ngram_embeds

    @staticmethod
    def _make_position_ids(start: int, length: int) -> np.ndarray:
        pos = np.arange(start, start + length, dtype=np.int64)
        return np.broadcast_to(pos[None, None, :], (4, 1, length)).copy()

    @staticmethod
    def _sample_token(logits: np.ndarray, temperature: float, top_p: float) -> int:
        if temperature <= 1e-5:
            return int(np.argmax(logits))
        scaled = logits.astype(np.float64) / temperature
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs)

        if top_p < 1.0:
            sorted_idx = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_idx]
            cum_probs = np.cumsum(sorted_probs)
            cutoff = int(np.searchsorted(cum_probs, top_p)) + 1
            keep_idx = sorted_idx[:cutoff]
            keep_probs = probs[keep_idx]
            keep_probs /= np.sum(keep_probs)
            return int(np.random.choice(keep_idx, p=keep_probs))

        return int(np.random.choice(len(probs), p=probs))

    def _tokenize_messages(self, messages: List[Dict[str, Any]]) -> List[int]:
        encoded = self.tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        )
        if hasattr(encoded, "input_ids"):
            raw_ids = encoded.input_ids
        elif isinstance(encoded, dict):
            raw_ids = encoded["input_ids"]
        else:
            raw_ids = encoded

        if len(raw_ids) > 0 and isinstance(raw_ids[0], (list, tuple, np.ndarray)):
            return [int(x) for x in raw_ids[0]]
        return [int(x) for x in raw_ids]

    def stream_generate(
        self,
        messages: List[Dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[List[str]] = None,
        model_name: str = MODEL_ID,
        include_usage: bool = False,
    ):
        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        stop_seqs = stop or []

        with self._lock:
            self.llm_req.reset_state()
            self.ngram_history = np.zeros((1, 2), dtype=np.int64)

            tokens = self._tokenize_messages(messages)
            prompt_len = len(tokens)

            t0 = time.perf_counter()
            ids_arr = np.array([tokens], dtype=np.int64)
            inputs_embeds, ngram_embeds = self._embed_step(ids_arr)
            t_embed = time.perf_counter()

            self.llm_req.infer(
                {
                    "inputs_embeds": inputs_embeds,
                    "ngram_embeddings": ngram_embeds,
                    "attention_mask": np.ones((1, prompt_len), dtype=np.int64),
                    "position_ids": self._make_position_ids(0, prompt_len),
                    "beam_idx": self._beam_idx,
                }
            )
            t_prefill = time.perf_counter()

            print(
                f"[Bench] pp{prompt_len}: embed+disk={(t_embed - t0)*1000:.1f}ms | "
                f"GPU={(t_prefill - t_embed)*1000:.1f}ms | "
                f"total={(t_prefill - t0)*1000:.1f}ms ({prompt_len/(t_prefill - t0):.1f} t/s)"
            )

            next_tok = self._sample_token(
                self.llm_req.get_tensor("logits").data[0, -1], temperature, top_p
            )

            # Emit role chunk right after prefill completes so TTFR matches real TTFT
            yield {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": ""},
                        "finish_reason": None,
                    }
                ],
            }

            generated_ids: List[int] = []
            prev_text = ""
            finish_reason = "length"

            for step in range(max_tokens):
                if next_tok in self.stop_token_ids:
                    finish_reason = "stop"
                    break

                generated_ids.append(next_tok)
                tokens.append(next_tok)

                full_text = self.tokenizer.decode(
                    generated_ids, skip_special_tokens=True
                )
                delta_text = full_text[len(prev_text):]
                prev_text = full_text

                hit_stop = False
                for s in stop_seqs:
                    if s and s in full_text:
                        cut = full_text.index(s)
                        allowed = full_text[:cut]
                        delta_text = allowed[len(prev_text) - len(delta_text):]
                        hit_stop = True
                        break

                if delta_text:
                    yield {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_name,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": delta_text},
                                "finish_reason": None,
                            }
                        ],
                    }

                if hit_stop:
                    finish_reason = "stop"
                    break

                if step == max_tokens - 1:
                    break

                # Single-token decode step using rolling ngram_history state
                step_arr = np.array([[next_tok]], dtype=np.int64)
                inputs_embeds, ngram_embeds = self._embed_step(step_arr)

                self.llm_req.infer(
                    {
                        "inputs_embeds": inputs_embeds,
                        "ngram_embeddings": ngram_embeds,
                        "attention_mask": np.ones((1, len(tokens)), dtype=np.int64),
                        "position_ids": self._make_position_ids(len(tokens) - 1, 1),
                        "beam_idx": self._beam_idx,
                    }
                )
                next_tok = self._sample_token(
                    self.llm_req.get_tensor("logits").data[0, -1], temperature, top_p
                )

            yield {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_name,
                "choices": [
                    {
                        "index": 0,
                        "delta": {},
                        "finish_reason": finish_reason,
                    }
                ],
            }

            if include_usage:
                yield {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_len,
                        "completion_tokens": len(generated_ids),
                        "total_tokens": prompt_len + len(generated_ids),
                    },
                }

    def close(self):
        self.reader.close()


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = MODEL_ID
    messages: List[Dict[str, Any]]
    max_tokens: Optional[int] = 1024
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 1.0
    stream: Optional[bool] = False
    stream_options: Optional[Dict[str, Any]] = None
    stop: Optional[Any] = None


app = FastAPI(title="Qwen4 OpenVINO Direct-I/O OpenAI Server")
engine: Optional[Qwen4DirectEngine] = None


@app.on_event("startup")
def startup_event():
    global engine
    engine = Qwen4DirectEngine(MODEL_DIR)


@app.on_event("shutdown")
def shutdown_event():
    if engine is not None:
        engine.close()


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": 1735689600,
                "owned_by": "local-openvino-directio",
            }
        ],
    }


@app.post("/v1/chat/completions")
async def chat_completions(req: ChatCompletionRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Model not initialized")

    max_toks = req.max_completion_tokens or req.max_tokens or 1024
    stop_list = [req.stop] if isinstance(req.stop, str) else req.stop
    model_name = req.model or MODEL_ID
    include_usage = bool((req.stream_options or {}).get("include_usage", False))

    if req.stream:
        async def event_generator() -> AsyncGenerator[str, None]:
            try:
                for chunk in engine.stream_generate(
                    messages=req.messages,
                    max_tokens=max_toks,
                    temperature=req.temperature or 0.0,
                    top_p=req.top_p or 1.0,
                    stop=stop_list,
                    model_name=model_name,
                    include_usage=include_usage,
                ):
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as exc:
                err_payload = {"error": {"message": str(exc), "type": "server_error"}}
                yield f"data: {json.dumps(err_payload)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(event_generator(), media_type="text/event-stream")

    chunks = list(
        engine.stream_generate(
            messages=req.messages,
            max_tokens=max_toks,
            temperature=req.temperature or 0.0,
            top_p=req.top_p or 1.0,
            stop=stop_list,
            model_name=model_name,
            include_usage=True,
        )
    )
    content_parts = []
    finish_reason = "stop"
    req_id = chunks[0]["id"] if chunks else f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = chunks[0]["created"] if chunks else int(time.time())
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    for c in chunks:
        if c.get("usage"):
            usage = c["usage"]
        for ch in c.get("choices", []):
            delta = ch.get("delta", {})
            if "content" in delta:
                content_parts.append(delta["content"])
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]

    return {
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "".join(content_parts)},
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
