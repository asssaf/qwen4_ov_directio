import ctypes
import mmap
import os
import platform
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import openvino as ov
from openvino import opset13 as ops
from transformers import AutoTokenizer

MODEL_DIR = Path("Qwen4-35B-A3B-int4-ov")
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


def inspect_and_split_ngram_xml(model_dir: Path) -> dict:
    """
    Parses openvino_ngram_embeddings_model.xml to locate:
      1) The 19.07 GiB int8 embedding table byte offset in the .bin file
      2) The ~305 MB float16 per-row quantization scale table byte offset
    And splits the XML once into two tiny (<50 KB) math-only graphs so OpenVINO
    never memory-maps the 19.07 GiB .bin file.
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
        port = layer.find("output/port")
        if port is None:
            continue
        shape = [int(d.text) for d in port.findall("dim")]
        byte_size = int(data.attrib.get("size", 0))
        ov_type = data.attrib["element_type"]

        # Main embedding table: [160003584, 128] (> 10 GB)
        if len(shape) == 2 and shape[0] > 100_000_000 and shape[1] > 1 and byte_size > 10_000_000_000:
            np_dtype = OV_DTYPE_MAP[ov_type]
            cols = shape[1]
            row_bytes = (cols // 2) if ov_type in ("u4", "i4") else (cols * np.dtype(np_dtype).itemsize)
            table_meta = {
                "base_offset": int(data.attrib["offset"]),
                "byte_size": byte_size,
                "shape": tuple(shape),
                "ov_type": ov_type,
                "np_dtype": np_dtype,
                "row_bytes": row_bytes,
            }

        # Per-row quantization scale table: [160003584, 1] (~305 MB)
        elif len(shape) == 2 and shape[0] > 100_000_000 and shape[1] == 1:
            scale_meta = {
                "base_offset": int(data.attrib["offset"]),
                "byte_size": byte_size,
                "rows": shape[0],
                "ov_type": ov_type,
                "np_dtype": OV_DTYPE_MAP[ov_type],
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
                in0_shape = op.input_value(0).get_partial_shape()
                if in0_shape.rank.is_static and in0_shape.rank.get_length() == 2:
                    if in0_shape[0].is_static and in0_shape[0].get_length() > 100_000_000:
                        target_gather = op
                        break

        assert target_gather is not None, "Gather op with >100M rows not found in ngram IR!"

        # 1. Submodel outputting only the int32 row indices
        index_submodel = ov.Model(
            results=[target_gather.input_value(1)],
            parameters=ngram_model.get_parameters(),
            name="ngram_hasher",
        )
        ov.save_model(index_submodel, str(hasher_xml))

        # 2. Submodel accepting externally gathered & dequantized float32 rows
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


class UnbufferedBinReader:
    """
    Reads individual embedding rows directly from openvino_ngram_embeddings_model.bin
    at `base_offset + row_id * row_bytes` using O_DIRECT / FILE_FLAG_NO_BUFFERING,
    consuming 0 bytes of OS page cache.
    """

    def __init__(self, bin_path: Path, meta: dict):
        self.base_offset = meta["base_offset"]
        self.row_bytes = meta["row_bytes"]
        self.dtype = np.dtype(meta["np_dtype"])
        self.elems_per_row = self.row_bytes // self.dtype.itemsize
        self.is_windows = platform.system() == "Windows"

        # Load the ~305 MB per-row float16 quantization scales into RAM once
        self.scales = None
        scale_meta = meta.get("scale_meta")
        if scale_meta is not None:
            self.scales = np.fromfile(
                str(bin_path),
                dtype=np.dtype(scale_meta["np_dtype"]),
                count=scale_meta["rows"],
                offset=scale_meta["base_offset"],
            )

        # 8 KB page-aligned bounce buffer handles any 4K-straddling read
        self.bounce_size = SECTOR_SIZE * 2
        self._mm = mmap.mmap(-1, self.bounce_size)
        self._buf = (ctypes.c_char * self.bounce_size).from_buffer(self._mm)
        self._buf_addr = ctypes.addressof(self._buf)

        if self.is_windows:
            self.k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            self.handle = self.k32.CreateFileW(
                str(bin_path),
                0x80000000,  # GENERIC_READ
                0x00000001,  # FILE_SHARE_READ
                None,
                3,           # OPEN_EXISTING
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

    def fetch_rows_dequantized(self, indices: np.ndarray, target_dtype=np.float32) -> np.ndarray:
        flat_idx = indices.ravel()
        raw_out = np.empty((flat_idx.size, self.elems_per_row), dtype=self.dtype)

        for i, row_id in enumerate(flat_idx):
            byte_offset = self.base_offset + (int(row_id) * self.row_bytes)
            aligned_offset = (byte_offset // SECTOR_SIZE) * SECTOR_SIZE
            shift = byte_offset - aligned_offset
            read_len = SECTOR_SIZE if (shift + self.row_bytes) <= SECTOR_SIZE else SECTOR_SIZE * 2

            if self.is_windows:
                ovl = ctypes.create_string_buffer(32)
                ctypes.c_uint64.from_buffer(ovl, 8).value = aligned_offset
                bytes_read = ctypes.c_uint32(0)
                ok = self.k32.ReadFile(
                    self.handle,
                    self._buf_addr,
                    read_len,
                    ctypes.byref(bytes_read),
                    ovl,
                )
                if not ok:
                    raise ctypes.WinError(ctypes.get_last_error())
            else:
                n_read = self.libc.pread(self.fd, self._buf_addr, read_len, aligned_offset)
                if n_read < 0:
                    err = ctypes.get_errno()
                    raise OSError(err, os.strerror(err))

            raw_out[i] = np.frombuffer(
                self._mm,
                dtype=self.dtype,
                count=self.elems_per_row,
                offset=shift,
            )

        reshaped = raw_out.reshape(*indices.shape, self.elems_per_row)

        # Apply per-row float16 dequantization scale: (int8 -> float16) * scale_f16 -> float32
        if self.scales is not None:
            row_scales = self.scales[indices][..., None]  # shape: [..., 1]
            return (reshaped.astype(np.float16) * row_scales).astype(target_dtype)

        return reshaped.astype(target_dtype)

    def close(self):
        if self.is_windows:
            self.k32.CloseHandle(self.handle)
        else:
            os.close(self.fd)
        del self._buf
        self._mm.close()


class Qwen4DirectRunner:
    def __init__(self, model_dir: Path):
        self.meta = inspect_and_split_ngram_xml(model_dir)
        self.reader = UnbufferedBinReader(
            model_dir / "openvino_ngram_embeddings_model.bin", self.meta
        )
        self.tokenizer = AutoTokenizer.from_pretrained(str(model_dir))

        core = ov.Core()
        core.set_property("GPU", {"CACHE_DIR": str(model_dir / "ov_gpu_cache")})

        # Tiny CPU submodels (<50 MB total RAM)
        self.text_embed_req = core.compile_model(
            str(model_dir / "openvino_text_embeddings_model.xml"), "CPU"
        ).create_infer_request()
        self.hash_req = core.compile_model(
            str(model_dir / "ngram_hasher_only.xml"), "CPU"
        ).create_infer_request()
        self.post_req = core.compile_model(
            str(model_dir / "ngram_post_only.xml"), "CPU"
        ).create_infer_request()

        # Main 35B-A3B MoE model on Intel Arc B390 GPU
        llm_model = core.read_model(str(model_dir / "openvino_language_model.xml"))
        print("Compiling 35B MoE model on Intel Arc GPU...")
        self.llm_req = core.compile_model(
            llm_model, "GPU", config={"PERFORMANCE_HINT": "LATENCY"}
        ).create_infer_request()

    def _embed_step(self, token_ids: np.ndarray, ngram_history: np.ndarray):
        # 1. Token embeddings: input -> inputs_embeds
        self.text_embed_req.infer({"input": token_ids})
        inputs_embeds = self.text_embed_req.get_tensor("inputs_embeds").data

        # 2. Compute n-gram row indices: (input_ids, ngram_history) -> indices
        self.hash_req.infer({
            "input_ids": token_ids,
            "ngram_history": ngram_history,
        })
        row_indices = self.hash_req.get_output_tensor(0).data

        # 3. Direct-I/O NVMe read + float16 per-row dequantization -> float32
        gathered_f32 = self.reader.fetch_rows_dequantized(row_indices, target_dtype=np.float32)

        # 4. Run post-gather projection & update rolling ngram_history
        self.post_req.infer({
            "input_ids": token_ids,
            "ngram_history": ngram_history,
            "gathered_rows": gathered_f32,
        })
        ngram_embeds = self.post_req.get_tensor("ngram_embeddings").data
        new_ngram_history = self.post_req.get_tensor("new_ngram_history").data.copy()

        return inputs_embeds, ngram_embeds, new_ngram_history

    def generate(self, prompt: str, max_new_tokens: int = 256, use_chat_template: bool = True):
        self.llm_req.reset_state()

        if use_chat_template and hasattr(self.tokenizer, "apply_chat_template"):
            messages = [{"role": "user", "content": prompt}]
            tokens = self.tokenizer.apply_chat_template(
                messages, tokenize=True, add_generation_prompt=True
            )
            if hasattr(tokens, "input_ids"):
                tokens = tokens["input_ids"]
            elif isinstance(tokens, dict) and "input_ids" in tokens:
                tokens = tokens["input_ids"]
        else:
            tokens = self.tokenizer.encode(prompt)

        # Initialize rolling 2-token ngram history
        ngram_history = np.zeros((1, 2), dtype=np.int64)

        # --- PREFILL ---
        t0 = time.perf_counter()
        ids_arr = np.array([tokens], dtype=np.int64)
        seq_len = ids_arr.shape[1]
        inputs_embeds, ngram_embeds, ngram_history = self._embed_step(ids_arr, ngram_history)

        pos_1d = np.arange(seq_len, dtype=np.int64)
        pos_4d = np.broadcast_to(pos_1d[None, None, :], (4, 1, seq_len)).copy()

        self.llm_req.infer({
            "inputs_embeds": inputs_embeds,
            "attention_mask": np.ones((1, seq_len), dtype=np.int64),
            "position_ids": pos_4d,
            "ngram_embeddings": ngram_embeds,
            "beam_idx": np.array([0], dtype=np.int32),
        })

        next_tok = int(np.argmax(self.llm_req.get_tensor("logits").data[0, -1]))
        tokens.append(next_tok)
        prefill_time = time.perf_counter() - t0
        print(f"[Prefill {seq_len} toks in {prefill_time:.2f}s]")
        print(self.tokenizer.decode([next_tok]), end="", flush=True)

        # --- DECODE ---
        t_dec = time.perf_counter()
        generated_count = 1
        for _ in range(max_new_tokens - 1):
            if next_tok == self.tokenizer.eos_token_id:
                break

            cur_tok_arr = np.array([[next_tok]], dtype=np.int64)
            inputs_embeds, ngram_embeds, ngram_history = self._embed_step(cur_tok_arr, ngram_history)

            cur_pos = len(tokens) - 1
            pos_4d = np.full((4, 1, 1), cur_pos, dtype=np.int64)

            self.llm_req.infer({
                "inputs_embeds": inputs_embeds,
                "attention_mask": np.ones((1, len(tokens)), dtype=np.int64),
                "position_ids": pos_4d,
                "ngram_embeddings": ngram_embeds,
                "beam_idx": np.array([0], dtype=np.int32),
            })

            next_tok = int(np.argmax(self.llm_req.get_tensor("logits").data[0, -1]))
            tokens.append(next_tok)
            generated_count += 1
            print(self.tokenizer.decode([next_tok]), end="", flush=True)

        dec_time = time.perf_counter() - t_dec
        tok_per_sec = (generated_count - 1) / dec_time if dec_time > 0 and generated_count > 1 else 0.0
        print(f"\n\n[Generated {generated_count} tokens | Decode speed: {tok_per_sec:.2f} tok/s]")

    def close(self):
        self.reader.close()


if __name__ == "__main__":
    runner = Qwen4DirectRunner(MODEL_DIR)
    try:
        runner.generate("Write a clean Python function to merge two sorted lists:")
    finally:
        runner.close()
