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
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import openvino as ov
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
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
        if ov_type not in OV_DTYPE_MAP:
            continue
        np_dtype = OV_DTYPE_MAP[ov_type]
        if len(shape) == 2 and shape[0] > 100_000_000 and shape[1] > 1:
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
        elif len(shape) == 2 and shape[0] > 100_000_000 and shape[1] == 1:
            scale_meta = {
                "offset": int(data.attrib["offset"]),
                "rows": shape[0],
                "ov_type": ov_type,
                "np_dtype": np_dtype,
            }

    assert table_meta is not None, f"Could not find >10GB Const table in {xml_path}"
    table_meta["scale_meta"] = scale_meta

    if not (hasher_xml.exists() and post_xml.exists()):
        print("Splitting ngram XML into lightweight hasher and post-gather submodels...")
        core = ov.Core()
        ngram_model = core.read_model(str(xml_path))

        target_gather = None
        for op in ngram_model.get_ops():
            if op.get_type_info().name == "Gather":
                s = op.input_value(0).get_partial_shape()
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

    return table_meta


class _WorkerBounceBuffer:
    def __init__(self, size: int = SECTOR_SIZE * 2):
        self.mm = mmap.mmap(-1, size)
        self.buf = (ctypes.c_char * size).from_buffer(self.mm)
        self.addr = ctypes.addressof(self.buf)

    def close(self):
        del self.buf
        self.mm.close()


class UnbufferedBinReader:
    """
    Single-sector unbuffered O_DIRECT / FILE_FLAG_NO_BUFFERING NVMe reader with
    a bounded in-memory hot-row cache and multi-threaded parallel prefill reads.
    """

    def __init__(self, bin_path: Path, meta: dict, num_workers: int = 12, max_cache_rows: int = 2_000_000):
        self.base_offset = meta["base_offset"]
        self.row_bytes = meta["row_bytes"]
        self.dtype = np.dtype(meta["np_dtype"])
        self.elems_per_row = self.row_bytes // self.dtype.itemsize
        self.is_windows = platform.system() == "Windows"
        self.num_workers = max(1, num_workers)
        self.max_cache_rows = max_cache_rows

        self._cache: Dict[int, np.ndarray] = {}
        self._tls = threading.local()
        self._buffers: List[_WorkerBounceBuffer] = []
        self._buf_lock = threading.Lock()
        self._pool = ThreadPoolExecutor(max_workers=self.num_workers)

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

    def _get_bounce(self) -> _WorkerBounceBuffer:
        bb = getattr(self._tls, "bounce", None)
        if bb is None:
            bb = _WorkerBounceBuffer(SECTOR_SIZE * 2)
            self._tls.bounce = bb
            with self._buf_lock:
                self._buffers.append(bb)
        return bb

    def _read_single_row(self, row_id: int) -> np.ndarray:
        bb = self._get_bounce()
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
            bb.mm,
            dtype=self.dtype,
            count=self.elems_per_row,
            offset=shift,
        ).copy()

    def _read_chunk(self, row_ids: List[int]) -> List[np.ndarray]:
        return [self._read_single_row(r) for r in row_ids]

    def fetch_rows(self, indices: np.ndarray) -> np.ndarray:
        flat_idx = indices.ravel()
        n = flat_idx.size
        out = np.empty((n, self.elems_per_row), dtype=self.dtype)

        missing_set = set()
        for i in range(n):
            rid = int(flat_idx[i])
            cached = self._cache.get(rid)
            if cached is not None:
                out[i] = cached
            else:
                missing_set.add(rid)

        if missing_set:
            missing_list = sorted(missing_set)
            if len(missing_list) <= 32:
                fetched = self._read_chunk(missing_list)
                newly_read = dict(zip(missing_list, fetched))
            else:
                chunk_size = max(1, (len(missing_list) + self.num_workers - 1) // self.num_workers)
                chunks = [
                    missing_list[j : j + chunk_size]
                    for j in range(0, len(missing_list), chunk_size)
                ]
                futures = [self._pool.submit(self._read_chunk, c) for c in chunks]
                newly_read = {}
                for c, fut in zip(chunks, futures):
                    for rid, row in zip(c, fut.result()):
                        newly_read[rid] = row

            if self.max_cache_rows > 0:
                if len(self._cache) + len(newly_read) > self.max_cache_rows:
                    evict_count = max(len(newly_read), self.max_cache_rows // 10)
                    for k in list(self._cache.keys())[:evict_count]:
                        del self._cache[k]
                self._cache.update(newly_read)

            for i in range(n):
                rid = int(flat_idx[i])
                if rid in newly_read:
                    out[i] = newly_read[rid]

        return out.reshape(*indices.shape, self.elems_per_row)

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def close(self):
        self._pool.shutdown(wait=True)
        with self._buf_lock:
            for bb in self._buffers:
                bb.close()
            self._buffers.clear()
        if self.is_windows:
            self.k32.CloseHandle(self.handle)
        else:
            os.close(self.fd)


class Qwen4DirectEngine:
    def __init__(self, model_dir: Path):
        self.meta = inspect_and_split_ngram_xml(model_dir)
        bin_path = model_dir / "openvino_ngram_embeddings_model.bin"

        scale_meta = self.meta.get("scale_meta")
        if scale_meta is not None:
            print(f"Loading per-row scales ({scale_meta['rows']} rows)...")
            self.scales = np.fromfile(
                str(bin_path),
                dtype=scale_meta["np_dtype"],
                count=scale_meta["rows"],
                offset=scale_meta["offset"],
            ).reshape(-1, 1)
        else:
            self.scales = None

        self.reader = UnbufferedBinReader(
            bin_path,
            self.meta,
            num_workers=IO_WORKERS,
            max_cache_rows=MAX_CACHE_ROWS,
        )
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
        self.post_req = core.compile_model(
            str(model_dir / "ngram_post_only.xml"), "CPU"
        ).create_infer_request()

        llm_model = core.read_model(str(model_dir / "openvino_language_model.xml"))
        self.llm_input_names = {inp.get_any_name() for inp in llm_model.inputs}

        print("Compiling 35B MoE model on Intel Arc GPU (KV_CACHE_PRECISION=u8)...")
        self.llm_req = core.compile_model(
            llm_model,
            "GPU",
            config={
                "PERFORMANCE_HINT": "LATENCY",
                "KV_CACHE_PRECISION": "u8",
            },
        ).create_infer_request()

        self._lock = threading.Lock()
        print("Engine ready.")

    def _embed_step(self, token_ids: np.ndarray, ngram_history: np.ndarray):
        self.text_embed_req.infer({"input": token_ids})
        inputs_embeds = self.text_embed_req.get_output_tensor(0).data.copy()

        self.hash_req.infer({"input_ids": token_ids, "ngram_history": ngram_history})
        row_indices = self.hash_req.get_output_tensor(0).data.copy()

        gathered_raw = self.reader.fetch_rows(row_indices)
        if self.scales is not None:
            row_scales = self.scales[row_indices]
            gathered_f32 = (gathered_raw.astype(np.float16) * row_scales).astype(np.float32)
        else:
            gathered_f32 = gathered_raw.astype(np.float32)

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
    def _sample_token(logits_1d: np.ndarray, temperature: float, top_p: float) -> int:
        if temperature <= 1e-5:
            return int(np.argmax(logits_1d))
        scaled = logits_1d.astype(np.float64) / temperature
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
        self, messages: List[Dict[str, Any]], tools: Optional[List[Dict[str, Any]]]
    ) -> List[int]:
        kwargs: Dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
        }
        if tools:
            kwargs["tools"] = tools

        try:
            encoded = self.tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            kwargs.pop("tools", None)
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
        model_name: str,
        max_tokens: int = 1024,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[List[str]] = None,
        tools: Optional[List[Dict[str, Any]]] = None,
        ignore_eos: bool = False,
        include_usage: bool = False,
    ):
        req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        has_tools = bool(tools)

        with self._lock:
            self.llm_req.reset_state()
            tokens = self._tokenize_messages(messages, tools)
            prompt_tokens = len(tokens)

            t0 = time.perf_counter()
            ids_arr = np.array([tokens], dtype=np.int64)
            seq_len = ids_arr.shape[1]
            ngram_history = np.zeros((1, 2), dtype=np.int64)

            inputs_embeds, ngram_embeds, ngram_history = self._embed_step(
                ids_arr, ngram_history
            )
            t_embed = time.perf_counter()

            pos_1d = np.arange(seq_len, dtype=np.int64)
            position_ids = np.broadcast_to(pos_1d, (4, 1, seq_len)).copy()

            feed = {
                "inputs_embeds": inputs_embeds,
                "ngram_embeddings": ngram_embeds,
                "attention_mask": np.ones((1, seq_len), dtype=np.int64),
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

            # Emit assistant role chunk AFTER prefill completes so TTFT metrics are accurate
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
            tool_call_buf = ""
            in_tool_call = False
            tool_call_index = 0

            for step in range(max_tokens):
                if (not ignore_eos) and (next_tok in self.stop_token_ids):
                    finish_reason = "stop"
                    break

                generated_ids.append(next_tok)
                tokens.append(next_tok)

                full_text = self.tokenizer.decode(
                    generated_ids, skip_special_tokens=not ignore_eos
                )
                delta_text = full_text[len(prev_text) :]
                prev_text = full_text

                if stop and any(s in full_text for s in stop):
                    for s in stop:
                        idx = full_text.find(s)
                        if idx != -1:
                            clean_tail = full_text[:idx]
                            delta_text = clean_tail[
                                len(prev_text) - len(delta_text) :
                            ]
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
                    finish_reason = "stop"
                    break

                if delta_text:
                    if not has_tools:
                        # Zero-buffering direct stream when tools are not requested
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
                    else:
                        tool_call_buf += delta_text
                        while tool_call_buf:
                            if not in_tool_call:
                                start_idx = tool_call_buf.find("<tool_call>")
                                if start_idx != -1:
                                    before = tool_call_buf[:start_idx]
                                    if before:
                                        yield {
                                            "id": req_id,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": model_name,
                                            "choices": [
                                                {
                                                    "index": 0,
                                                    "delta": {"content": before},
                                                    "finish_reason": None,
                                                }
                                            ],
                                        }
                                    tool_call_buf = tool_call_buf[
                                        start_idx + len("<tool_call>") :
                                    ]
                                    in_tool_call = True
                                else:
                                    # Hold back only if a partial "<tool_call" prefix is at the very end
                                    partial = 0
                                    for k in range(1, len("<tool_call>")):
                                        if tool_call_buf.endswith("<tool_call>"[:k]):
                                            partial = k
                                            break
                                    emit_now = (
                                        tool_call_buf[:-partial]
                                        if partial
                                        else tool_call_buf
                                    )
                                    tool_call_buf = (
                                        tool_call_buf[-partial:] if partial else ""
                                    )
                                    if emit_now:
                                        yield {
                                            "id": req_id,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": model_name,
                                            "choices": [
                                                {
                                                    "index": 0,
                                                    "delta": {"content": emit_now},
                                                    "finish_reason": None,
                                                }
                                            ],
                                        }
                                    break
                            else:
                                end_idx = tool_call_buf.find("</tool_call>")
                                if end_idx != -1:
                                    raw_tc = tool_call_buf[:end_idx].strip()
                                    tool_call_buf = tool_call_buf[
                                        end_idx + len("</tool_call>") :
                                    ]
                                    in_tool_call = False
                                    try:
                                        tc_obj = json.loads(raw_tc)
                                        fn_name = tc_obj.get("name", "")
                                        fn_args = tc_obj.get("arguments", {})
                                        if not isinstance(fn_args, str):
                                            fn_args = json.dumps(fn_args)
                                        yield {
                                            "id": req_id,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": model_name,
                                            "choices": [
                                                {
                                                    "index": 0,
                                                    "delta": {
                                                        "tool_calls": [
                                                            {
                                                                "index": tool_call_index,
                                                                "id": f"call_{uuid.uuid4().hex[:16]}",
                                                                "type": "function",
                                                                "function": {
                                                                    "name": fn_name,
                                                                    "arguments": fn_args,
                                                                },
                                                            }
                                                        ]
                                                    },
                                                    "finish_reason": None,
                                                }
                                            ],
                                        }
                                        tool_call_index += 1
                                        finish_reason = "tool_calls"
                                    except Exception:
                                        yield {
                                            "id": req_id,
                                            "object": "chat.completion.chunk",
                                            "created": created,
                                            "model": model_name,
                                            "choices": [
                                                {
                                                    "index": 0,
                                                    "delta": {
                                                        "content": f"<tool_call>{raw_tc}</tool_call>"
                                                    },
                                                    "finish_reason": None,
                                                }
                                            ],
                                        }
                                else:
                                    break

                if step == max_tokens - 1:
                    break

                # Fast 1-token decode step using rolling ngram_history state
                step_arr = np.array([[next_tok]], dtype=np.int64)
                inputs_embeds, ngram_embeds, ngram_history = self._embed_step(
                    step_arr, ngram_history
                )

                cur_pos = len(tokens) - 1
                pos_step = np.full((4, 1, 1), cur_pos, dtype=np.int64)

                feed = {
                    "inputs_embeds": inputs_embeds,
                    "ngram_embeddings": ngram_embeds,
                    "attention_mask": np.ones((1, len(tokens)), dtype=np.int64),
                    "position_ids": pos_step,
                    "beam_idx": np.array([0], dtype=np.int32),
                }
                if "input_ids" in self.llm_input_names:
                    feed["input_ids"] = step_arr

                self.llm_req.infer(feed)
                next_tok = self._sample_token(
                    self.llm_req.get_tensor("logits").data[0, -1], temperature, top_p
                )

            if tool_call_buf:
                yield {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_name,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"content": tool_call_buf},
                            "finish_reason": None,
                        }
                    ],
                }

            t_done = time.perf_counter()
            gen_count = len(generated_ids)
            decode_sec = max(1e-6, t_done - t_prefill)
            print(
                f"[Bench] pp={prompt_tokens} (embed+disk={(t_embed - t0)*1000:.0f}ms, "
                f"gpu={(t_prefill - t_embed)*1000:.0f}ms) | "
                f"tg={gen_count} @ {gen_count / decode_sec:.2f} tok/s | "
                f"cache={self.reader.cache_size}"
            )

            final_chunk: Dict[str, Any] = {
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
                final_chunk["usage"] = {
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": gen_count,
                    "total_tokens": prompt_tokens + gen_count,
                }
            yield final_chunk

    def close(self):
        self.reader.close()


class ChatMessage(BaseModel):
    role: str
    content: Any = ""
    tool_calls: Optional[List[Dict[str, Any]]] = None
    tool_call_id: Optional[str] = None
    name: Optional[str] = None


class ChatCompletionRequest(BaseModel):
    model: str = MODEL_ID
    messages: List[ChatMessage]
    max_tokens: Optional[int] = 2048
    max_completion_tokens: Optional[int] = None
    temperature: Optional[float] = 0.0
    top_p: Optional[float] = 1.0
    stream: Optional[bool] = False
    stop: Optional[Any] = None
    tools: Optional[List[Dict[str, Any]]] = None
    ignore_eos: Optional[bool] = False
    stream_options: Optional[Dict[str, Any]] = None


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
                "created": 1700000000,
                "owned_by": "local-openvino-directio",
            }
        ],
    }


@app.post("/v1/chat/completions")
def chat_completions(req: ChatCompletionRequest):
    if engine is None:
        raise HTTPException(status_code=503, detail="Engine not initialized")

    msgs = []
    for m in req.messages:
        entry: Dict[str, Any] = {"role": m.role}
        if isinstance(m.content, list):
            parts = [
                p.get("text", "")
                for p in m.content
                if isinstance(p, dict) and p.get("type") == "text"
            ]
            entry["content"] = "\n".join(parts)
        else:
            entry["content"] = m.content or ""
        if m.tool_calls:
            entry["tool_calls"] = m.tool_calls
        if m.tool_call_id:
            entry["tool_call_id"] = m.tool_call_id
        if m.name:
            entry["name"] = m.name
        msgs.append(entry)

    stop_list = None
    if isinstance(req.stop, str):
        stop_list = [req.stop]
    elif isinstance(req.stop, list):
        stop_list = [str(s) for s in req.stop]

    max_toks = req.max_completion_tokens or req.max_tokens or 2048
    temp = req.temperature if req.temperature is not None else 0.0
    top_p = req.top_p if req.top_p is not None else 1.0
    include_usage = bool(
        req.stream_options and req.stream_options.get("include_usage", False)
    )

    if req.stream:
        def event_stream():
            try:
                for chunk in engine.stream_generate(
                    messages=msgs,
                    model_name=req.model or MODEL_ID,
                    max_tokens=max_toks,
                    temperature=temp,
                    top_p=top_p,
                    stop=stop_list,
                    tools=req.tools,
                    ignore_eos=bool(req.ignore_eos),
                    include_usage=include_usage,
                ):
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"
            except Exception as exc:
                err_payload = {"error": {"message": str(exc), "type": "server_error"}}
                yield f"data: {json.dumps(err_payload)}\n\n"
                yield "data: [DONE]\n\n"

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    full_content = []
    collected_tool_calls = []
    finish_reason = "stop"
    req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    usage_obj = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    for chunk in engine.stream_generate(
        messages=msgs,
        model_name=req.model or MODEL_ID,
        max_tokens=max_toks,
        temperature=temp,
        top_p=top_p,
        stop=stop_list,
        tools=req.tools,
        ignore_eos=bool(req.ignore_eos),
        include_usage=True,
    ):
        req_id = chunk["id"]
        created = chunk["created"]
        choice = chunk["choices"][0]
        delta = choice.get("delta", {})
        if delta.get("content"):
            full_content.append(delta["content"])
        if delta.get("tool_calls"):
            collected_tool_calls.extend(delta["tool_calls"])
        if choice.get("finish_reason"):
            finish_reason = choice["finish_reason"]
        if "usage" in chunk:
            usage_obj = chunk["usage"]

    message_out: Dict[str, Any] = {
        "role": "assistant",
        "content": "".join(full_content) if full_content else None,
    }
    if collected_tool_calls:
        message_out["tool_calls"] = [
            {
                "id": tc["id"],
                "type": tc["type"],
                "function": tc["function"],
            }
            for tc in collected_tool_calls
        ]

    return {
        "id": req_id,
        "object": "chat.completion",
        "created": created,
        "model": req.model or MODEL_ID,
        "choices": [
            {
                "index": 0,
                "message": message_out,
                "finish_reason": finish_reason,
            }
        ],
        "usage": usage_obj,
    }


if __name__ == "__main__":
    uvicorn.run(app, host=HOST, port=PORT, log_level="info")
