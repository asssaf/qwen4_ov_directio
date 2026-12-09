import ctypes
import hashlib
import json
import mmap
import os
import platform
import re
import subprocess
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Tuple

import numpy as np
import openvino as ov
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from openvino import opset13 as ops
from pydantic import BaseModel
from transformers import AutoTokenizer
import uvicorn

MODEL_DIR = Path(os.getenv("MODEL_DIR", "Qwen4-35B-A3B-int4-ov"))
MODEL_ID = os.getenv("MODEL_ID", "OpenVINO/Qwen4-35B-A3B-int4-ov")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
IO_WORKERS = int(os.getenv("IO_WORKERS", "12"))
MAX_CACHE_ROWS = int(os.getenv("MAX_CACHE_ROWS", "2000000"))
USE_C_ACCEL = os.getenv("USE_C_ACCEL", "1") == "1"
SECTOR_SIZE = 4096

OV_DTYPE_MAP = {
    "f16": np.float16,
    "bf16": np.uint16,
    "f32": np.float32,
    "u8": np.uint8,
    "i8": np.int8,
    "u4": np.uint8,
    "i4": np.int8,
    "i32": np.int32,
    "i64": np.int64,
}


def inspect_and_split_ngram_xml(model_dir: Path) -> dict:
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
        if byte_size < 100_000_000:
            continue
        shape = [int(d.text) for d in layer.find("output/port").findall("dim")]
        ov_type = data.attrib["element_type"]
        np_dtype = OV_DTYPE_MAP[ov_type]

        if byte_size > 10_000_000_000:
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
        elif len(shape) == 2 and shape[1] == 1 and shape[0] > 100_000_000:
            scale_meta = {
                "base_offset": int(data.attrib["offset"]),
                "byte_size": byte_size,
                "shape": tuple(shape),
                "ov_type": ov_type,
                "np_dtype": np_dtype,
            }

    assert table_meta is not None, f"Could not find >10GB Const table in {xml_path}"
    assert scale_meta is not None, f"Could not find per-row scale Const in {xml_path}"
    table_meta["scale_meta"] = scale_meta

    if not (hasher_xml.exists() and post_xml.exists()):
        print("Splitting ngram XML into lightweight hasher and post-gather submodels...")
        core = ov.Core()
        ngram_model = core.read_model(str(xml_path))

        target_gather = None
        for op in ngram_model.get_ops():
            if op.get_type_info().name == "Gather":
                in0 = op.input_value(0).get_partial_shape()
                if in0.rank.is_static and in0.rank.get_length() == 2:
                    if in0[0].is_static and in0[0].get_length() > 100_000_000:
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

    return table_meta


class _ThreadBounceBuffer:
    def __init__(self, size: int = SECTOR_SIZE * 2):
        self.size = size
        self.mm = mmap.mmap(-1, size)
        self.buf = (ctypes.c_char * size).from_buffer(self.mm)
        self.addr = ctypes.addressof(self.buf)

    def close(self):
        del self.buf
        self.mm.close()


class CAcceleratedBinReader:
    """
    Wraps fast_ngram.so (OpenMP pread O_DIRECT + lockless 2M-slot cache + F16C/AVX2 dequantization)
    using the exact 5-argument ngram_init ABI from fast_ngram-v2.c.
    """

    def __init__(self, bin_path: Path, meta: dict, scales_f16: np.ndarray):
        self._scales_ref = np.ascontiguousarray(scales_f16.reshape(-1)).view(np.uint16)
        self.row_bytes = int(meta["row_bytes"])
        self.num_rows = int(meta["shape"][0])
        self.base_offset = int(meta["base_offset"])

        base_dir = Path(__file__).resolve().parent
        so_path = base_dir / "fast_ngram.so"
        c_v2_path = base_dir / "fast_ngram-v2.c"
        c_path = base_dir / "fast_ngram.c"

        src_path = c_v2_path if c_v2_path.exists() else c_path

        if not so_path.exists() and src_path.exists():
            print(f"[C-Accel] Compiling {src_path.name} -> {so_path.name} with -O3 -g -march=native -fopenmp...")
            subprocess.run(
                [
                    "gcc",
                    "-O3",
                    "-g",
                    "-march=native",
                    "-fopenmp",
                    "-shared",
                    "-fPIC",
                    str(src_path),
                    "-o",
                    str(so_path),
                ],
                check=True,
            )

        if not so_path.exists():
            raise FileNotFoundError(f"Neither {so_path} nor {src_path} found.")

        self.lib = ctypes.CDLL(str(so_path))

        # Exact 5-argument signature matching fast_ngram-v2.c:
        # void *ngram_init(const char *bin_path, int64_t base_offset, int64_t num_rows,
        #                  int32_t row_bytes, const uint16_t *scales_f16)
        self.lib.ngram_init.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int64,
            ctypes.c_int64,
            ctypes.c_int32,
            ctypes.c_void_p,
        ]
        self.lib.ngram_init.restype = ctypes.c_void_p

        # int ngram_fetch_f32(void *ctx, const int32_t *row_ids, int64_t n_rows, float *out_f32)
        self.lib.ngram_fetch_f32.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_int64,
            ctypes.c_void_p,
        ]
        self.lib.ngram_fetch_f32.restype = ctypes.c_int

        self.lib.ngram_close.argtypes = [ctypes.c_void_p]
        self.lib.ngram_close.restype = None

        self.ctx = self.lib.ngram_init(
            str(bin_path).encode("utf-8"),
            self.base_offset,
            self.num_rows,
            self.row_bytes,
            self._scales_ref.ctypes.data,
        )
        if not self.ctx:
            raise RuntimeError("ngram_init returned NULL")

        self.backend_name = "C-OpenMP"
        print("[C-Accel] Enabled native OpenMP pread O_DIRECT + F16C/AVX2 engine.")

    def fetch_f32(self, indices: np.ndarray) -> np.ndarray:
        flat_idx = np.ascontiguousarray(indices.ravel(), dtype=np.int32)
        n_rows = int(flat_idx.size)
        out = np.empty((n_rows, self.row_bytes), dtype=np.float32)

        rc = self.lib.ngram_fetch_f32(
            self.ctx,
            flat_idx.ctypes.data,
            n_rows,
            out.ctypes.data,
        )
        if rc != 0:
            raise RuntimeError(f"ngram_fetch_f32 failed with code {rc}")

        return out.reshape(*indices.shape, self.row_bytes)

    def close(self):
        if getattr(self, "ctx", None):
            self.lib.ngram_close(self.ctx)
            self.ctx = None


class UnbufferedBinReader:
    """
    Pure-Python fallback reader using O_DIRECT / FILE_FLAG_NO_BUFFERING
    with a bounded hot-row cache and thread-pool prefill.
    """

    def __init__(self, bin_path: Path, meta: dict, scales_f16: np.ndarray):
        self.backend_name = "Python-O_DIRECT"
        self.base_offset = meta["base_offset"]
        self.row_bytes = meta["row_bytes"]
        self.dtype = np.dtype(meta["np_dtype"])
        self.elems_per_row = self.row_bytes // self.dtype.itemsize
        self.scales_f16 = scales_f16.reshape(-1)
        self.is_windows = platform.system() == "Windows"

        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._tls = threading.local()
        self._buffers: list[_ThreadBounceBuffer] = []
        self._buf_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=IO_WORKERS)

        if self.is_windows:
            self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            self.handle = self.k32.CreateFileW(
                str(bin_path),
                0x80000000,
                0x00000001,
                None,
                3,
                0x20000000 | 0x10000000,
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

    def _get_thread_buf(self) -> _ThreadBounceBuffer:
        bb = getattr(self._tls, "bb", None)
        if bb is None:
            bb = _ThreadBounceBuffer(SECTOR_SIZE * 2)
            self._tls.bb = bb
            with self._buf_lock:
                self._buffers.append(bb)
        return bb

    def _read_single_row(self, row_id: int) -> np.ndarray:
        bb = self._get_thread_buf()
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
                bb.addr,
                read_len,
                ctypes.byref(bytes_read),
                ovl,
            )
            if not ok:
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            n_read = self.libc.pread(self.fd, bb.addr, read_len, aligned_offset)
            if n_read < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err))

        return np.frombuffer(
            bb.mm, dtype=self.dtype, count=self.elems_per_row, offset=shift
        ).copy()

    def fetch_f32(self, indices: np.ndarray) -> np.ndarray:
        flat_idx = indices.ravel()
        unique_ids, inverse = np.unique(flat_idx, return_inverse=True)
        unique_rows = np.empty((unique_ids.size, self.elems_per_row), dtype=self.dtype)

        misses: list[tuple[int, int]] = []
        with self._cache_lock:
            for pos, uid_np in enumerate(unique_ids):
                uid = int(uid_np)
                cached = self._cache.get(uid)
                if cached is not None:
                    unique_rows[pos] = cached
                else:
                    misses.append((pos, uid))

        if misses:
            if len(misses) <= 24:
                fetched = [(pos, uid, self._read_single_row(uid)) for pos, uid in misses]
            else:
                def _worker(item: tuple[int, int]):
                    pos, uid = item
                    return pos, uid, self._read_single_row(uid)

                fetched = list(self._pool.map(_worker, misses))

            with self._cache_lock:
                for pos, uid, row_data in fetched:
                    unique_rows[pos] = row_data
                    if MAX_CACHE_ROWS > 0 and uid not in self._cache:
                        if len(self._cache) >= MAX_CACHE_ROWS:
                            self._cache.popitem(last=False)
                        self._cache[uid] = row_data

        gathered_i8 = unique_rows[inverse].reshape(*indices.shape, self.elems_per_row)
        scales = self.scales_f16[indices][..., None]
        return (gathered_i8.astype(np.float16) * scales).astype(np.float32)

    def close(self):
        self._pool.shutdown(wait=True)
        for bb in self._buffers:
            bb.close()
        self._buffers.clear()
        if self.is_windows:
            self.k32.CloseHandle(self.handle)
        else:
            os.close(self.fd)


def parse_qwen4_tool_calls(text: str) -> Tuple[str, List[Dict[str, Any]]]:
    """
    Parses Qwen4 native XML tool calls:
      <function=name><parameter=key>value</parameter></function>
    as well as legacy <tool_call>{"name": ..., "arguments": ...}</tool_call>.
    """
    tool_calls: List[Dict[str, Any]] = []
    cleaned_parts: List[str] = []
    last_end = 0

    xml_pattern = re.compile(
        r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL
    )
    param_pattern = re.compile(
        r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL
    )

    for m in xml_pattern.finditer(text):
        cleaned_parts.append(text[last_end : m.start()])
        last_end = m.end()

        fn_name = m.group(1).strip()
        body = m.group(2)
        args_dict: Dict[str, Any] = {}

        for pm in param_pattern.finditer(body):
            p_key = pm.group(1).strip()
            p_val_raw = pm.group(2)
            try:
                args_dict[p_key] = json.loads(p_val_raw)
            except Exception:
                args_dict[p_key] = p_val_raw

        tool_calls.append(
            {
                "id": f"call_{uuid.uuid4().hex[:16]}",
                "type": "function",
                "function": {
                    "name": fn_name,
                    "arguments": json.dumps(args_dict, ensure_ascii=False),
                },
            }
        )

    if tool_calls:
        cleaned_parts.append(text[last_end:])
        return "".join(cleaned_parts), tool_calls

    legacy_pattern = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
    last_end = 0
    for m in legacy_pattern.finditer(text):
        cleaned_parts.append(text[last_end : m.start()])
        last_end = m.end()
        raw_json = m.group(1).strip()
        try:
            obj = json.loads(raw_json)
            fn_name = obj.get("name", "")
            fn_args = obj.get("arguments", {})
            if not isinstance(fn_args, str):
                fn_args = json.dumps(fn_args, ensure_ascii=False)
            tool_calls.append(
                {
                    "id": f"call_{uuid.uuid4().hex[:16]}",
                    "type": "function",
                    "function": {"name": fn_name, "arguments": fn_args},
                }
            )
        except Exception:
            cleaned_parts.append(m.group(0))

    if tool_calls:
        cleaned_parts.append(text[last_end:])
        return "".join(cleaned_parts), tool_calls

    return text, []


class Qwen4DirectEngine:
    def __init__(self, model_dir: Path):
        self.meta = inspect_and_split_ngram_xml(model_dir)
        scale_meta = self.meta["scale_meta"]

        bin_path = model_dir / "openvino_ngram_embeddings_model.bin"
        num_scale_elems = scale_meta["byte_size"] // np.dtype(scale_meta["np_dtype"]).itemsize
        scales_f16 = np.fromfile(
            bin_path,
            dtype=scale_meta["np_dtype"],
            count=num_scale_elems,
            offset=scale_meta["base_offset"],
        ).reshape(scale_meta["shape"])

        self.reader = None
        if USE_C_ACCEL:
            try:
                self.reader = CAcceleratedBinReader(bin_path, self.meta, scales_f16)
            except Exception as e:
                print(f"[C-Accel] Failed to initialize C engine ({e}); using Python fallback.")

        if self.reader is None:
            self.reader = UnbufferedBinReader(bin_path, self.meta, scales_f16)

        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.stop_token_ids = set()
        if self.tokenizer.eos_token_id is not None:
            self.stop_token_ids.add(int(self.tokenizer.eos_token_id))
        im_end_id = self.tokenizer.convert_tokens_to_ids("<|im_end|>")
        if isinstance(im_end_id, int) and im_end_id >= 0:
            self.stop_token_ids.add(im_end_id)

        self._lock = threading.Lock()

        core = ov.Core()
        core.set_property("GPU", {"CACHE_DIR": str(model_dir / "ov_gpu_cache")})

        self.text_embed_req = core.compile_model(
            str(model_dir / "openvino_text_embeddings_model.xml"), "CPU"
        ).create_infer_request()
        self.hash_req = core.compile_model(
            str(model_dir / "ngram_hasher_only.xml"), "CPU"
        ).create_infer_request()
        self.post_req = core.compile_model(
            str(model_dir / "ngram_post_only.xml"), "CPU"
        ).create_infer_request()

        print("Compiling 35B MoE model on Intel Arc GPU...")
        llm_model = core.read_model(str(model_dir / "openvino_language_model.xml"))
        self.llm_req = core.compile_model(
            llm_model,
            "GPU",
            config={
                "PERFORMANCE_HINT": "LATENCY",
                "KV_CACHE_PRECISION": "u8",
            },
        ).create_infer_request()
        print(f"Engine ready (reader={self.reader.backend_name}).")

    def _embed_step(
        self, token_ids: np.ndarray, ngram_history: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.text_embed_req.infer({"input": token_ids})
        inputs_embeds = self.text_embed_req.get_output_tensor(0).data.copy()

        self.hash_req.infer(
            {"input_ids": token_ids, "ngram_history": ngram_history}
        )
        row_indices = self.hash_req.get_output_tensor(0).data

        gathered_f32 = self.reader.fetch_f32(row_indices)

        self.post_req.infer(
            {
                "input_ids": token_ids,
                "ngram_history": ngram_history,
                "gathered_rows": gathered_f32,
            }
        )
        ngram_embeds = self.post_req.get_output_tensor(0).data.copy()
        new_ngram_history = self.post_req.get_output_tensor(1).data.copy()
        return inputs_embeds, ngram_embeds, new_ngram_history

    @staticmethod
    def _sample_token(logits: np.ndarray, temperature: float, top_p: float) -> int:
        if temperature <= 1e-5:
            return int(np.argmax(logits))
        scaled = logits.astype(np.float64) / temperature
        scaled -= np.max(scaled)
        probs = np.exp(scaled)
        probs /= np.sum(probs)
        if 0.0 < top_p < 1.0:
            sorted_idx = np.argsort(probs)[::-1]
            sorted_probs = probs[sorted_idx]
            cum_probs = np.cumsum(sorted_probs)
            cutoff = int(np.searchsorted(cum_probs, top_p)) + 1
            keep_idx = sorted_idx[:cutoff]
            keep_probs = probs[keep_idx]
            keep_probs /= np.sum(keep_probs)
            return int(np.random.choice(keep_idx, p=keep_probs))
        return int(np.random.choice(len(probs), p=probs))

    def _encode_messages(
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]
    ) -> List[int]:
        kwargs: Dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
        }
        if tools:
            kwargs["tools"] = tools

        encoded = self.tokenizer.apply_chat_template(messages, **kwargs)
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
        tools: Optional[List[Dict[str, Any]]] = None,
        ignore_eos: bool = False,
        include_usage: bool = False,
    ) -> Generator[Dict[str, Any], None, None]:
        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        tokens = self._encode_messages(messages, tools)
        prompt_tokens = len(tokens)
        has_tools = bool(tools)

        with self._lock:
            self.llm_req.reset_state()
            ngram_history = np.zeros((1, 2), dtype=np.int64)

            t0 = time.perf_counter()
            ids_arr = np.array([tokens], dtype=np.int64)
            seq_len = ids_arr.shape[1]
            inputs_embeds, ngram_embeds, ngram_history = self._embed_step(
                ids_arr, ngram_history
            )
            t_embed = time.perf_counter() - t0

            pos_1d = np.arange(seq_len, dtype=np.int64)[None, :]
            pos_4d = np.broadcast_to(pos_1d[None, :, :], (4, 1, seq_len)).copy()

            t_gpu0 = time.perf_counter()
            self.llm_req.infer(
                {
                    "inputs_embeds": inputs_embeds,
                    "attention_mask": np.ones((1, seq_len), dtype=np.int64),
                    "position_ids": pos_4d,
                    "ngram_embeddings": ngram_embeds,
                    "beam_idx": np.array([0], dtype=np.int32),
                }
            )
            next_tok = self._sample_token(
                self.llm_req.get_output_tensor(0).data[0, -1], temperature, top_p
            )
            t_gpu = time.perf_counter() - t_gpu0

            # Emit role header right after prefill so ttfr reflects true TTFT
            yield {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_ID,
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
            pending_buf = ""
            buffering_tool = False
            finish_reason = "length"
            t_dec0 = time.perf_counter()

            for step in range(max_tokens):
                if not ignore_eos and next_tok in self.stop_token_ids:
                    finish_reason = "stop"
                    break

                generated_ids.append(next_tok)
                tokens.append(next_tok)
                full_text = self.tokenizer.decode(
                    generated_ids, skip_special_tokens=True
                )
                delta_text = full_text[len(prev_text) :]
                prev_text = full_text

                if stop:
                    hit_stop = False
                    for s in stop:
                        if s and s in full_text:
                            delta_text = ""
                            finish_reason = "stop"
                            hit_stop = True
                            break
                    if hit_stop:
                        break

                if delta_text:
                    if not has_tools:
                        yield {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"content": delta_text},
                                    "finish_reason": None,
                                }
                            ],
                        }
                    else:
                        pending_buf += delta_text
                        if not buffering_tool:
                            if "<function=" in pending_buf or "<tool_call>" in pending_buf:
                                buffering_tool = True
                                idx_f = pending_buf.find("<function=")
                                idx_t = pending_buf.find("<tool_call>")
                                cut = min(
                                    x for x in (idx_f, idx_t) if x >= 0
                                )
                                if cut > 0:
                                    yield {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": MODEL_ID,
                                        "choices": [
                                            {
                                                "index": 0,
                                                "delta": {"content": pending_buf[:cut]},
                                                "finish_reason": None,
                                            }
                                        ],
                                    }
                                    pending_buf = pending_buf[cut:]
                            elif "<" not in pending_buf[-14:]:
                                yield {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": MODEL_ID,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": pending_buf},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                                pending_buf = ""

                if step + 1 >= max_tokens:
                    break

                cur_arr = np.array([[next_tok]], dtype=np.int64)
                inputs_embeds, ngram_embeds, ngram_history = self._embed_step(
                    cur_arr, ngram_history
                )

                cur_len = len(tokens)
                pos_step = np.full((4, 1, 1), cur_len - 1, dtype=np.int64)
                self.llm_req.infer(
                    {
                        "inputs_embeds": inputs_embeds,
                        "attention_mask": np.ones((1, cur_len), dtype=np.int64),
                        "position_ids": pos_step,
                        "ngram_embeddings": ngram_embeds,
                        "beam_idx": np.array([0], dtype=np.int32),
                    }
                )
                next_tok = self._sample_token(
                    self.llm_req.get_output_tensor(0).data[0, -1], temperature, top_p
                )

            t_dec = max(time.perf_counter() - t_dec0, 1e-6)
            dec_toks = len(generated_ids)
            print(
                f"[Bench:{self.reader.backend_name}] pp={prompt_tokens} "
                f"(embed+disk={t_embed*1000:.0f}ms, gpu={t_gpu*1000:.0f}ms) | "
                f"tg={dec_toks} @ {dec_toks / t_dec:.2f} tok/s"
            )

            if has_tools and pending_buf:
                rem_text, parsed_calls = parse_qwen4_tool_calls(pending_buf)
                if rem_text:
                    yield {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"content": rem_text},
                                "finish_reason": None,
                            }
                        ],
                    }
                if parsed_calls:
                    finish_reason = "tool_calls"
                    for idx, tc in enumerate(parsed_calls):
                        tc_delta = dict(tc)
                        tc_delta["index"] = idx
                        yield {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {"tool_calls": [tc_delta]},
                                    "finish_reason": None,
                                }
                            ],
                        }

            yield {
                "id": req_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": MODEL_ID,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            }

            if include_usage:
                yield {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": MODEL_ID,
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt_tokens,
                        "completion_tokens": dec_toks,
                        "total_tokens": prompt_tokens + dec_toks,
                    },
                }

    def close(self):
        self.reader.close()


engine: Optional[Qwen4DirectEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = Qwen4DirectEngine(MODEL_DIR)
    yield
    if engine is not None:
        engine.close()


app = FastAPI(title="Qwen4 OpenVINO DirectIO Server", lifespan=lifespan)


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: List[Dict[str, Any]]
    max_tokens: Optional[int] = 1024
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 1.0
    stream: Optional[bool] = False
    stop: Optional[Any] = None
    tools: Optional[List[Dict[str, Any]]] = None
    ignore_eos: Optional[bool] = False
    stream_options: Optional[Dict[str, Any]] = None


@app.get("/v1/models")
def list_models():
    return {
        "object": "list",
        "data": [
            {
                "id": MODEL_ID,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "local-openvino-directio",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    max_toks = req.max_completion_tokens or req.max_tokens or 1024
    stop_seqs = (
        [req.stop]
        if isinstance(req.stop, str)
        else (req.stop if isinstance(req.stop, list) else None)
    )
    include_usage = bool(
        req.stream_options and req.stream_options.get("include_usage", False)
    )

    if req.stream:
        def event_stream():
            for chunk in engine.stream_generate(
                messages=req.messages,
                max_tokens=max_toks,
                temperature=req.temperature or 0.0,
                top_p=req.top_p or 1.0,
                stop=stop_seqs,
                tools=req.tools,
                ignore_eos=bool(req.ignore_eos),
                include_usage=include_usage,
            ):
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    full_content = []
    tool_calls: List[Dict[str, Any]] = []
    finish_reason = "stop"
    usage_obj = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())

    for chunk in engine.stream_generate(
        messages=req.messages,
        max_tokens=max_toks,
        temperature=req.temperature or 0.0,
        top_p=req.top_p or 1.0,
        stop=stop_seqs,
        tools=req.tools,
        ignore_eos=bool(req.ignore_eos),
        include_usage=True,
    ):
        req_id = chunk["id"]
        created = chunk["created"]
        if chunk.get("usage"):
            usage_obj = chunk["usage"]
        choices = chunk.get("choices", [])
        if choices:
            delta = choices[0].get("delta", {})
            if delta.get("content"):
                full_content.append(delta["content"])
            if delta.get("tool_calls"):
                for tc in delta["tool_calls"]:
                    tc_clean = {k: v for k, v in tc.items() if k != "index"}
                    tool_calls.append(tc_clean)
            if choices[0].get("finish_reason"):
                finish_reason = choices[0]["finish_reason"]

    msg: Dict[str, Any] = {
        "role": "assistant",
        "content": "".join(full_content) if full_content else None,
    }
    if tool_calls:
        msg["tool_calls"] = tool_calls

    return JSONResponse(
        {
            "id": req_id,
            "object": "chat.completion",
            "created": created,
            "model": MODEL_ID,
            "choices": [
                {
                    "index": 0,
                    "message": msg,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage_obj,
        }
    )


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="warning")
