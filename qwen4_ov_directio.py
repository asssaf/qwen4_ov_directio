import ctypes
import json
import mmap
import os
import platform
import re
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import numpy as np
import openvino as ov
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openvino import opset13 as ops
from pydantic import BaseModel
from transformers import AutoTokenizer

MODEL_DIR = Path(os.getenv("MODEL_DIR", "Qwen4-35B-A3B-int4-ov"))
MODEL_ID = os.getenv("MODEL_ID", "OpenVINO/Qwen4-35B-A3B-int4-ov")
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
IO_WORKERS = int(os.getenv("IO_WORKERS", "12"))
MAX_CACHE_ROWS = int(os.getenv("MAX_CACHE_ROWS", "2000000"))
SECTOR_SIZE = 4096

OV_DTYPE_MAP = {
    "f16": np.float16,
    "bf16": np.uint16,
    "f32": np.float32,
    "u8": np.uint8,
    "i8": np.int8,
    "i32": np.int32,
    "i64": np.int64,
    "u4": np.uint8,
    "i4": np.int8,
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
        if len(shape) == 2 and shape[0] > 100_000_000:
            if shape[1] > 1:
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
            elif shape[1] == 1:
                scale_meta = {
                    "offset": int(data.attrib["offset"]),
                    "rows": shape[0],
                    "ov_type": ov_type,
                    "np_dtype": OV_DTYPE_MAP[ov_type],
                }

    assert table_meta is not None, f"Could not locate >100M-row embedding table in {xml_path}"
    table_meta["scale_meta"] = scale_meta

    if not (hasher_xml.exists() and post_xml.exists()):
        print("Splitting ngram XML into lightweight hasher and post-gather submodels...")
        core = ov.Core()
        ngram_model = core.read_model(str(xml_path))

        target_gather = None
        for op in ngram_model.get_ops():
            if op.get_type_info().name == "Gather":
                in0_shape = op.input_value(0).get_partial_shape()
                if (
                    len(in0_shape) == 2
                    and in0_shape[0].is_static
                    and in0_shape[0].get_length() > 100_000_000
                ):
                    target_gather = op
                    break

        assert target_gather is not None, "Large Gather op not found in ngram IR!"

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


class DirectNVMeTableReader:
    def __init__(self, bin_path: Path, meta: dict, num_workers: int = 12, max_cache_rows: int = 2_000_000):
        self.base_offset = meta["base_offset"]
        self.row_bytes = meta["row_bytes"]
        self.dtype = np.dtype(meta["np_dtype"])
        self.elems_per_row = self.row_bytes // self.dtype.itemsize
        self.is_windows = platform.system() == "Windows"
        self.num_workers = max(1, num_workers)
        self.max_cache_rows = max_cache_rows
        self._cache: OrderedDict[int, bytes] = OrderedDict()
        self._cache_lock = threading.Lock()
        self._tls = threading.local()

        scale_meta = meta.get("scale_meta")
        if scale_meta is not None:
            print(f"Loading per-row dequant scales ({scale_meta['rows']:,} rows)...")
            self.scales = np.fromfile(
                str(bin_path),
                dtype=np.dtype(scale_meta["np_dtype"]),
                count=scale_meta["rows"],
                offset=scale_meta["offset"],
            )
        else:
            self.scales = None

        self.bounce_size = SECTOR_SIZE * 2
        self._main_mm = mmap.mmap(-1, self.bounce_size)
        self._main_buf = (ctypes.c_char * self.bounce_size).from_buffer(self._main_mm)
        self._main_addr = ctypes.addressof(self._main_buf)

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

        self._pool = ThreadPoolExecutor(max_workers=self.num_workers)

    def _get_worker_bounce(self):
        mm = getattr(self._tls, "mm", None)
        if mm is None:
            mm = mmap.mmap(-1, self.bounce_size)
            buf = (ctypes.c_char * self.bounce_size).from_buffer(mm)
            addr = ctypes.addressof(buf)
            self._tls.mm = mm
            self._tls.buf = buf
            self._tls.addr = addr
        return self._tls.mm, self._tls.addr

    def _pread_single_raw(self, row_id: int, mm: mmap.mmap, buf_addr: int) -> bytes:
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
                buf_addr,
                read_len,
                ctypes.byref(bytes_read),
                ovl,
            )
            if not ok:
                raise ctypes.WinError(ctypes.get_last_error())
        else:
            n_read = self.libc.pread(self.fd, buf_addr, read_len, aligned_offset)
            if n_read < 0:
                err = ctypes.get_errno()
                raise OSError(err, os.strerror(err))

        return bytes(mm[shift : shift + self.row_bytes])

    def _worker_read_chunk(self, row_ids: list[int]) -> list[tuple[int, bytes]]:
        mm, addr = self._get_worker_bounce()
        return [(rid, self._pread_single_raw(rid, mm, addr)) for rid in row_ids]

    def fetch_rows(self, indices: np.ndarray, out_dtype: np.dtype = np.float32) -> np.ndarray:
        flat_idx = indices.ravel()
        n_total = flat_idx.size

        # Fast path for single-token decode (16 rows)
        if n_total <= 32:
            raw_out = np.empty((n_total, self.elems_per_row), dtype=self.dtype)
            misses = []
            for i, rid_np in enumerate(flat_idx):
                rid = int(rid_np)
                cached = self._cache.get(rid)
                if cached is not None:
                    raw_out[i] = np.frombuffer(cached, dtype=self.dtype, count=self.elems_per_row)
                else:
                    raw_bytes = self._pread_single_raw(rid, self._main_mm, self._main_addr)
                    raw_out[i] = np.frombuffer(raw_bytes, dtype=self.dtype, count=self.elems_per_row)
                    misses.append((rid, raw_bytes))

            if misses and self.max_cache_rows > 0:
                with self._cache_lock:
                    for rid, rb in misses:
                        self._cache[rid] = rb
                        if len(self._cache) > self.max_cache_rows:
                            self._cache.popitem(last=False)

            if self.scales is not None:
                row_scales = self.scales[flat_idx][:, None]
                dequant = (raw_out.astype(np.float16) * row_scales).astype(out_dtype)
            else:
                dequant = raw_out.astype(out_dtype)
            return dequant.reshape(*indices.shape, self.elems_per_row)

        # Prefill path: deduplicate + parallel single-sector O_DIRECT reads
        unique_ids, inverse = np.unique(flat_idx, return_inverse=True)
        n_uniq = unique_ids.size
        uniq_raw = np.empty((n_uniq, self.elems_per_row), dtype=self.dtype)
        miss_positions: list[int] = []
        miss_rids: list[int] = []

        with self._cache_lock:
            for pos, rid_np in enumerate(unique_ids):
                rid = int(rid_np)
                cached = self._cache.get(rid)
                if cached is not None:
                    uniq_raw[pos] = np.frombuffer(cached, dtype=self.dtype, count=self.elems_per_row)
                else:
                    miss_positions.append(pos)
                    miss_rids.append(rid)

        if miss_rids:
            # Sort by disk offset for better NVMe queue locality
            order = np.argsort(miss_rids)
            sorted_rids = [miss_rids[idx] for idx in order]
            chunk_size = max(1, (len(sorted_rids) + self.num_workers - 1) // self.num_workers)
            chunks = [
                sorted_rids[i : i + chunk_size]
                for i in range(0, len(sorted_rids), chunk_size)
            ]

            fetched_map: dict[int, bytes] = {}
            for pairs in self._pool.map(self._worker_read_chunk, chunks):
                for rid, rb in pairs:
                    fetched_map[rid] = rb

            for pos, rid in zip(miss_positions, miss_rids):
                rb = fetched_map[rid]
                uniq_raw[pos] = np.frombuffer(rb, dtype=self.dtype, count=self.elems_per_row)

            if self.max_cache_rows > 0:
                with self._cache_lock:
                    for rid, rb in fetched_map.items():
                        self._cache[rid] = rb
                        if len(self._cache) > self.max_cache_rows:
                            self._cache.popitem(last=False)

        if self.scales is not None:
            uniq_scales = self.scales[unique_ids][:, None]
            uniq_dequant = (uniq_raw.astype(np.float16) * uniq_scales).astype(out_dtype)
        else:
            uniq_dequant = uniq_raw.astype(out_dtype)

        gathered = uniq_dequant[inverse]
        return gathered.reshape(*indices.shape, self.elems_per_row)

    def close(self):
        self._pool.shutdown(wait=True)
        if self.is_windows:
            self.k32.CloseHandle(self.handle)
        else:
            os.close(self.fd)
        del self._main_buf
        self._main_mm.close()


# Matches both Qwen4 XML syntax (<function=name><parameter=k>v</parameter></function>)
# and legacy JSON <tool_call>{...}</tool_call> blocks
_FUNC_BLOCK_RE = re.compile(r"<function=([^>\s]+)>\s*(.*?)\s*</function>", re.DOTALL)
_PARAM_BLOCK_RE = re.compile(r"<parameter=([^>\s]+)>\s*(.*?)\s*</parameter>", re.DOTALL)
_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def _coerce_param_value(raw_val: str) -> Any:
    stripped = raw_val.strip()
    if not stripped:
        return ""
    if (stripped.startswith("{") and stripped.endswith("}")) or (
        stripped.startswith("[") and stripped.endswith("]")
    ):
        try:
            return json.loads(stripped)
        except Exception:
            return stripped
    if stripped.lower() == "true":
        return True
    if stripped.lower() == "false":
        return False
    if stripped.lower() == "null":
        return None
    try:
        if "." in stripped:
            return float(stripped)
        return int(stripped)
    except ValueError:
        return stripped


def parse_tool_calls(text: str) -> tuple[str, list[dict]]:
    """
    Extracts Qwen4 XML tool calls (<function=NAME><parameter=K>V</parameter></function>)
    or <tool_call>{...}</tool_call> blocks into OpenAI tool_calls format.
    """
    tool_calls: list[dict] = []
    cleaned = text

    # 1. Qwen4 native <function=...>...</function> blocks
    func_matches = list(_FUNC_BLOCK_RE.finditer(text))
    if func_matches:
        for idx, m in enumerate(func_matches):
            fn_name = m.group(1).strip()
            body = m.group(2)
            args_dict: dict[str, Any] = {}
            for pm in _PARAM_BLOCK_RE.finditer(body):
                p_key = pm.group(1).strip()
                p_val = _coerce_param_value(pm.group(2))
                args_dict[p_key] = p_val
            tool_calls.append(
                {
                    "index": idx,
                    "id": f"call_{uuid.uuid4().hex[:16]}",
                    "type": "function",
                    "function": {
                        "name": fn_name,
                        "arguments": json.dumps(args_dict, ensure_ascii=False),
                    },
                }
            )
        cleaned = _FUNC_BLOCK_RE.sub("", cleaned)
        # Strip optional outer <tool_call> wrappers if Qwen4 wrapped <function=...> inside one
        cleaned = cleaned.replace("<tool_call>", "").replace("</tool_call>", "").strip()
        return cleaned, tool_calls

    # 2. Fallback: JSON inside <tool_call>...</tool_call>
    json_matches = list(_TOOL_CALL_RE.finditer(text))
    if json_matches:
        for idx, m in enumerate(json_matches):
            raw = m.group(1).strip()
            try:
                payload = json.loads(raw)
                name = payload.get("name", "")
                args = payload.get("arguments", {})
                if not isinstance(args, str):
                    args = json.dumps(args, ensure_ascii=False)
                tool_calls.append(
                    {
                        "index": idx,
                        "id": f"call_{uuid.uuid4().hex[:16]}",
                        "type": "function",
                        "function": {"name": name, "arguments": args},
                    }
                )
            except Exception:
                continue
        if tool_calls:
            cleaned = _TOOL_CALL_RE.sub("", cleaned).strip()

    return cleaned, tool_calls


class Qwen4DirectEngine:
    def __init__(self, model_dir: Path):
        self.meta = inspect_and_split_ngram_xml(model_dir)
        self.reader = DirectNVMeTableReader(
            model_dir / "openvino_ngram_embeddings_model.bin",
            self.meta,
            num_workers=IO_WORKERS,
            max_cache_rows=MAX_CACHE_ROWS,
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
        self.lock = threading.Lock()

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
        self.gathered_np_dtype = (
            np.float16 if gathered_port.get_element_type() == ov.Type.f16 else np.float32
        )
        self.post_req = core.compile_model(post_model, "CPU").create_infer_request()

        llm_model = core.read_model(str(model_dir / "openvino_language_model.xml"))
        self.llm_input_names = {inp.get_any_name() for inp in llm_model.inputs}

        print("Compiling 35B MoE model on Intel Arc GPU...")
        self.llm_req = core.compile_model(
            llm_model,
            "GPU",
            config={
                "PERFORMANCE_HINT": "LATENCY",
                "KV_CACHE_PRECISION": "u8",
            },
        ).create_infer_request()
        print("Engine ready.")

    def _embed_step(
        self, token_ids: np.ndarray, ngram_history: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self.text_embed_req.infer({"input": token_ids})
        inputs_embeds = self.text_embed_req.get_output_tensor(0).data

        self.hash_req.infer({"input_ids": token_ids, "ngram_history": ngram_history})
        row_indices = self.hash_req.get_output_tensor(0).data

        gathered = self.reader.fetch_rows(row_indices, out_dtype=self.gathered_np_dtype)

        self.post_req.infer(
            {
                "input_ids": token_ids,
                "ngram_history": ngram_history,
                "gathered_rows": gathered,
            }
        )
        ngram_embeds = self.post_req.get_tensor("ngram_embeddings").data
        new_history = self.post_req.get_tensor("new_ngram_history").data.copy()
        return inputs_embeds, ngram_embeds, new_history

    @staticmethod
    def _sample_token(logits: np.ndarray, temperature: float, top_p: float) -> int:
        if temperature <= 1e-5:
            return int(np.argmax(logits))
        scaled = logits.astype(np.float32) / temperature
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

    def _tokenize_messages(
        self, messages: list[dict], tools: Optional[list[dict]] = None
    ) -> list[int]:
        kwargs: dict[str, Any] = {"tokenize": True, "add_generation_prompt": True}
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
        messages: list[dict],
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[list[str]] = None,
        tools: Optional[list[dict]] = None,
        ignore_eos: bool = False,
        include_usage: bool = False,
    ):
        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        has_tools = bool(tools)

        with self.lock:
            self.llm_req.reset_state()
            tokens = self._tokenize_messages(messages, tools=tools)
            prompt_len = len(tokens)

            t0 = time.perf_counter()
            ids_arr = np.array([tokens], dtype=np.int64)
            ngram_history = np.zeros((1, 2), dtype=np.int64)
            inputs_embeds, ngram_embeds, ngram_history = self._embed_step(
                ids_arr, ngram_history
            )
            t_embed = time.perf_counter()

            pos_1d = np.arange(prompt_len, dtype=np.int64)
            position_ids = np.broadcast_to(pos_1d[None, None, :], (4, 1, prompt_len)).copy()

            feed = {
                "inputs_embeds": inputs_embeds,
                "ngram_embeddings": ngram_embeds,
                "attention_mask": np.ones((1, prompt_len), dtype=np.int64),
                "position_ids": position_ids,
                "beam_idx": np.array([0], dtype=np.int32),
            }
            if "input_ids" in self.llm_input_names:
                feed["input_ids"] = ids_arr

            self.llm_req.infer(feed)
            t_prefill = time.perf_counter()

            next_tok = self._sample_token(
                self.llm_req.get_tensor("logits").data[0, -1], temperature, top_p
            )

            # Emit role chunk right after prefill completes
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

            generated_ids: list[int] = []
            prev_text = ""
            pending_buffer = ""
            in_tool_block = False
            finish_reason = "length"
            t_dec_start = time.perf_counter()

            for step in range(max_tokens):
                if (not ignore_eos) and (next_tok in self.stop_token_ids):
                    finish_reason = "stop"
                    break

                generated_ids.append(next_tok)
                tokens.append(next_tok)
                full_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                delta_text = full_text[len(prev_text) :]
                prev_text = full_text

                if stop and any(s in full_text for s in stop):
                    for s in stop:
                        idx = delta_text.find(s)
                        if idx != -1:
                            delta_text = delta_text[:idx]
                            break
                    if delta_text:
                        yield {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [
                                {"index": 0, "delta": {"content": delta_text}, "finish_reason": None}
                            ],
                        }
                    finish_reason = "stop"
                    break

                if delta_text:
                    if not has_tools:
                        yield {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": MODEL_ID,
                            "choices": [
                                {"index": 0, "delta": {"content": delta_text}, "finish_reason": None}
                            ],
                        }
                    else:
                        pending_buffer += delta_text
                        if not in_tool_block:
                            if "<function=" in pending_buffer or "<tool_call>" in pending_buffer:
                                in_tool_block = True
                                split_idx = min(
                                    [
                                        i
                                        for i in (
                                            pending_buffer.find("<function="),
                                            pending_buffer.find("<tool_call>"),
                                        )
                                        if i != -1
                                    ]
                                )
                                pre_tool = pending_buffer[:split_idx]
                                pending_buffer = pending_buffer[split_idx:]
                                if pre_tool:
                                    yield {
                                        "id": req_id,
                                        "object": "chat.completion.chunk",
                                        "created": created,
                                        "model": MODEL_ID,
                                        "choices": [
                                            {
                                                "index": 0,
                                                "delta": {"content": pre_tool},
                                                "finish_reason": None,
                                            }
                                        ],
                                    }
                            elif "<" not in pending_buffer:
                                yield {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": MODEL_ID,
                                    "choices": [
                                        {
                                            "index": 0,
                                            "delta": {"content": pending_buffer},
                                            "finish_reason": None,
                                        }
                                    ],
                                }
                                pending_buffer = ""

                if step == max_tokens - 1:
                    break

                cur_pos = len(tokens) - 1
                step_arr = np.array([[next_tok]], dtype=np.int64)
                inputs_embeds, ngram_embeds, ngram_history = self._embed_step(
                    step_arr, ngram_history
                )

                feed = {
                    "inputs_embeds": inputs_embeds,
                    "ngram_embeddings": ngram_embeds,
                    "attention_mask": np.ones((1, len(tokens)), dtype=np.int64),
                    "position_ids": np.full((4, 1, 1), cur_pos, dtype=np.int64),
                    "beam_idx": np.array([0], dtype=np.int32),
                }
                if "input_ids" in self.llm_input_names:
                    feed["input_ids"] = step_arr

                self.llm_req.infer(feed)
                next_tok = self._sample_token(
                    self.llm_req.get_tensor("logits").data[0, -1], temperature, top_p
                )

            if has_tools and pending_buffer:
                cleaned, parsed_calls = parse_tool_calls(pending_buffer)
                if cleaned:
                    yield {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [
                            {"index": 0, "delta": {"content": cleaned}, "finish_reason": None}
                        ],
                    }
                if parsed_calls:
                    finish_reason = "tool_calls"
                    yield {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": MODEL_ID,
                        "choices": [
                            {
                                "index": 0,
                                "delta": {"tool_calls": parsed_calls},
                                "finish_reason": None,
                            }
                        ],
                    }

            t_end = time.perf_counter()
            gen_count = len(generated_ids)
            dec_elapsed = max(1e-6, t_end - t_dec_start)
            print(
                f"[Bench] pp={prompt_len} (embed+disk={(t_embed - t0)*1000:.0f}ms, "
                f"gpu={(t_prefill - t_embed)*1000:.0f}ms) | "
                f"tg={gen_count} @ {gen_count / dec_elapsed:.2f} tok/s | "
                f"cache={len(self.reader._cache)}"
            )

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
                        "prompt_tokens": prompt_len,
                        "completion_tokens": gen_count,
                        "total_tokens": prompt_len + gen_count,
                    },
                }

    def close(self):
        self.reader.close()


engine: Optional[Qwen4DirectEngine] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global engine
    engine = Qwen4DirectEngine(MODEL_DIR)
    try:
        yield
    finally:
        if engine is not None:
            engine.close()


app = FastAPI(title="Qwen4 OpenVINO Direct-I/O Server", lifespan=lifespan)


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: list[dict[str, Any]]
    max_tokens: Optional[int] = 1024
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 1.0
    stream: Optional[bool] = False
    stop: Optional[Any] = None
    tools: Optional[list[dict[str, Any]]] = None
    ignore_eos: Optional[bool] = False
    stream_options: Optional[dict[str, Any]] = None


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
def chat_completions(req: ChatCompletionRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    max_tok = req.max_completion_tokens or req.max_tokens or 1024
    stop_list = [req.stop] if isinstance(req.stop, str) else req.stop
    include_usage = bool((req.stream_options or {}).get("include_usage", False))

    if req.stream:

        def event_stream():
            try:
                for chunk in engine.stream_generate(
                    messages=req.messages,
                    max_tokens=max_tok,
                    temperature=req.temperature or 0.0,
                    top_p=req.top_p or 1.0,
                    stop=stop_list,
                    tools=req.tools,
                    ignore_eos=bool(req.ignore_eos),
                    include_usage=include_usage,
                ):
                    yield f"data: {json.dumps(chunk, ensure_ascii=False)}"
            except Exception as exc:
                err_chunk = {"error": {"message": str(exc), "type": "server_error"}}
                yield f"data: {json.dumps(err_chunk)}"
            yield "data: [DONE]"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    # Non-streaming aggregation
    content_parts: list[str] = []
    tool_calls_out: list[dict] = []
    finish_reason = "stop"
    req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    for chunk in engine.stream_generate(
        messages=req.messages,
        max_tokens=max_tok,
        temperature=req.temperature or 0.0,
        top_p=req.top_p or 1.0,
        stop=stop_list,
        tools=req.tools,
        ignore_eos=bool(req.ignore_eos),
        include_usage=True,
    ):
        req_id = chunk["id"]
        created = chunk["created"]
        if chunk.get("usage"):
            usage = chunk["usage"]
        for ch in chunk.get("choices", []):
            delta = ch.get("delta", {})
            if delta.get("content"):
                content_parts.append(delta["content"])
            if delta.get("tool_calls"):
                for tc in delta["tool_calls"]:
                    clean_tc = {k: v for k, v in tc.items() if k != "index"}
                    tool_calls_out.append(clean_tc)
            if ch.get("finish_reason"):
                finish_reason = ch["finish_reason"]

    message: dict[str, Any] = {
        "role": "assistant",
        "content": "".join(content_parts) if content_parts else None,
    }
    if tool_calls_out:
        message["tool_calls"] = tool_calls_out

    return {
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage,
    }


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
