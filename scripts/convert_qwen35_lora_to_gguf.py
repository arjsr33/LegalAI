#!/usr/bin/env python3
"""Convert a Qwen3.5 PEFT LoRA adapter (safetensors) into a llama.cpp GGUF LoRA file.

Pure numpy + gguf-py implementation audited against llama.cpp's
convert_lora_to_gguf.py and conversion/qwen.py (Qwen3_5TextModel).
All targeted Qwen3.5 modules (self_attn.{q,k,v,o}_proj and mlp.{gate,up,down}_proj)
map 1-to-1 with zero weight permutation or reshaping.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np


HF_TO_GGUF_TARGET: Dict[str, str] = {
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
}


def read_safetensors_f32(path: Path) -> Dict[str, np.ndarray]:
    with path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(header_len).decode("utf-8"))
        data_start = 8 + header_len
        tensors: Dict[str, np.ndarray] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dtype_str = meta["dtype"]
            shape = tuple(meta["shape"])
            start, end = meta["data_offsets"]
            f.seek(data_start + start)
            raw = f.read(end - start)
            if dtype_str == "F32":
                arr = np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
            elif dtype_str == "F16":
                arr = np.frombuffer(raw, dtype="<f2").reshape(shape).astype(np.float32)
            elif dtype_str == "BF16":
                u16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
                u32 = u16.astype(np.uint32) << 16
                arr = u32.view("<f4").copy()
            else:
                raise ValueError(f"Unsupported safetensors dtype {dtype_str} for {name}")
            tensors[name] = arr
    return tensors


def map_lora_tensor_name(hf_name: str) -> Tuple[str, str]:
    clean = hf_name
    for prefix in ("base_model.model.model.", "base_model.model.", "model."):
        if clean.startswith(prefix):
            clean = clean[len(prefix):]
            break
    if clean.endswith(".lora_A.weight"):
        suffix = ".lora_a"
        stem = clean[: -len(".lora_A.weight")]
    elif clean.endswith(".lora_B.weight"):
        suffix = ".lora_b"
        stem = clean[: -len(".lora_B.weight")]
    else:
        raise ValueError(f"Unsupported LoRA tensor name: {hf_name}")

    parts = stem.split(".")
    if len(parts) != 4 or parts[0] != "layers":
        raise ValueError(f"Unexpected Qwen3.5 LoRA layer path: {hf_name}")
    bid = int(parts[1])
    module_key = f"{parts[2]}.{parts[3]}"
    if module_key not in HF_TO_GGUF_TARGET:
        raise ValueError(f"Unsupported Qwen3.5 LoRA target module '{module_key}' in {hf_name}")
    gguf_base = f"blk.{bid}.{HF_TO_GGUF_TARGET[module_key]}.weight"
    return gguf_base, suffix


def convert(
    adapter_dir: Path,
    outfile: Path,
    outtype: str = "f16",
    base_gguf: Path | None = None,
    gguf_py_dir: Path | None = None,
) -> dict:
    if gguf_py_dir is not None:
        sys.path.insert(0, str(gguf_py_dir))
    import gguf

    cfg_path = adapter_dir / "adapter_config.json"
    st_path = adapter_dir / "adapter_model.safetensors"
    lparams = json.loads(cfg_path.read_text(encoding="utf-8"))
    alpha = float(lparams["lora_alpha"])
    rank = int(lparams["r"])

    tensors = read_safetensors_f32(st_path)
    base_shapes: Dict[str, Tuple[int, ...]] = {}
    if base_gguf is not None:
        reader = gguf.GGUFReader(str(base_gguf))
        arch_field = reader.fields.get("general.architecture")
        assert arch_field is not None and arch_field.contents() == "qwen35", (
            f"Expected qwen35 base GGUF, got {arch_field.contents() if arch_field else None}"
        )
        for t in reader.tensors:
            base_shapes[t.name] = tuple(int(x) for x in t.shape)

    ftype_map = {
        "f16": (gguf.LlamaFileType.MOSTLY_F16, np.float16),
        "f32": (gguf.LlamaFileType.ALL_F32, np.float32),
    }
    if outtype not in ftype_map:
        raise ValueError(f"Unsupported outtype: {outtype}")
    ftype, np_dtype = ftype_map[outtype]

    outfile.parent.mkdir(parents=True, exist_ok=True)
    writer = gguf.GGUFWriter(str(outfile), arch="qwen35")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, alpha)
    writer.add_file_type(ftype)

    pairs: Dict[str, Dict[str, np.ndarray]] = {}
    for hf_name, arr in sorted(tensors.items()):
        gguf_base, suffix = map_lora_tensor_name(hf_name)
        pairs.setdefault(gguf_base, {})[suffix] = arr

    written = 0
    for gguf_base in sorted(pairs.keys()):
        pair = pairs[gguf_base]
        assert ".lora_a" in pair and ".lora_b" in pair, f"Incomplete LoRA pair for {gguf_base}"
        a_arr = pair[".lora_a"]  # PyTorch (r, in_dim) -> GGML [in_dim, r]
        b_arr = pair[".lora_b"]  # PyTorch (out_dim, r) -> GGML [r, out_dim]
        assert a_arr.shape[0] == rank and b_arr.shape[1] == rank, (
            f"Rank mismatch on {gguf_base}: A={a_arr.shape} B={b_arr.shape} expected r={rank}"
        )
        if base_shapes:
            assert gguf_base in base_shapes, f"Base GGUF missing tensor {gguf_base}"
            expected_in, expected_out = base_shapes[gguf_base]
            assert a_arr.shape[1] == expected_in and b_arr.shape[0] == expected_out, (
                f"Shape mismatch on {gguf_base}: base={base_shapes[gguf_base]} "
                f"vs A={a_arr.shape} B={b_arr.shape}"
            )
        writer.add_tensor(gguf_base + ".lora_a", np.ascontiguousarray(a_arr.astype(np_dtype)))
        writer.add_tensor(gguf_base + ".lora_b", np.ascontiguousarray(b_arr.astype(np_dtype)))
        written += 2

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # Read back with GGUFReader to verify integrity
    check = gguf.GGUFReader(str(outfile))
    assert len(check.tensors) == written
    assert check.fields["general.architecture"].contents() == "qwen35"
    assert check.fields["general.type"].contents() == "adapter"
    assert check.fields["adapter.type"].contents() == "lora"
    assert abs(float(check.fields["adapter.lora.alpha"].contents()) - alpha) < 1e-5

    out_sha = hashlib.sha256(outfile.read_bytes()).hexdigest()
    in_sha = hashlib.sha256(st_path.read_bytes()).hexdigest()
    return {
        "adapter_dir": str(adapter_dir),
        "input_safetensors_sha256": in_sha,
        "output_gguf": str(outfile),
        "output_bytes": outfile.stat().st_size,
        "output_sha256": out_sha,
        "outtype": outtype,
        "arch": "qwen35",
        "rank": rank,
        "lora_alpha": alpha,
        "tensor_pairs": len(pairs),
        "total_tensors": written,
        "verified_against_base_gguf": str(base_gguf) if base_gguf else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter-dir", type=Path, required=True)
    ap.add_argument("--outfile", type=Path, required=True)
    ap.add_argument("--outtype", choices=["f16", "f32"], default="f16")
    ap.add_argument("--base-gguf", type=Path, default=None)
    ap.add_argument("--gguf-py-dir", type=Path, default=None)
    args = ap.parse_args()
    summary = convert(
        adapter_dir=args.adapter_dir,
        outfile=args.outfile,
        outtype=args.outtype,
        base_gguf=args.base_gguf,
        gguf_py_dir=args.gguf_py_dir,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
