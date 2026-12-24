"""Pure-Python GGUF header reader (zero external dependencies).

Reads the GGUF v2/v3 metadata key-value section at the front of a `.gguf` file so the
lmfind CLI can auto-detect model name, architecture, quantization, MoE experts, and
context length without requiring the user to type them manually.
"""

from __future__ import annotations

import os
import re
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

GGUF_MAGIC = b"GGUF"

# GGUF metadata value types (from ggml/llama.cpp spec)
_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("<B", 1),   # UINT8
    1: ("<b", 1),   # INT8
    2: ("<H", 2),   # UINT16
    3: ("<h", 2),   # INT16
    4: ("<I", 4),   # UINT32
    5: ("<i", 4),   # INT32
    6: ("<f", 4),   # FLOAT32
    7: ("<?", 1),   # BOOL
    10: ("<Q", 8),  # UINT64
    11: ("<q", 8),  # INT64
    12: ("<d", 8),  # FLOAT64
}

# Standard GGUF general.file_type -> human-readable quant label
GGUF_FILE_TYPES: dict[int, str] = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    7: "Q8_0",
    8: "Q5_0",
    9: "Q5_1",
    10: "Q2_K",
    11: "Q3_K_S",
    12: "Q3_K_M",
    13: "Q3_K_L",
    14: "Q4_K_S",
    15: "Q4_K_M",
    16: "Q5_K_S",
    17: "Q5_K_M",
    18: "Q6_K",
    19: "IQ2_XXS",
    20: "IQ2_XS",
    21: "Q2_K_S",
    22: "IQ3_XS",
    23: "IQ3_XXS",
    24: "IQ1_S",
    25: "IQ4_NL",
    26: "IQ3_S",
    27: "IQ3_M",
    28: "IQ2_S",
    29: "IQ2_M",
    30: "IQ4_XS",
    31: "IQ1_M",
    32: "BF16",
    36: "TQ1_0",
    37: "TQ2_0",
}

_QUANT_REGEX = re.compile(
    r"(UD-(?:I?Q[1-8]_[A-Z0-9_]+)|I?Q[1-8]_[A-Z0-9_]+|BF16|F16|FP16|FP8|MXFP4|Q[48]_0)",
    re.IGNORECASE,
)


@dataclass
class GGUFMetadata:
    name: str
    architecture: str
    is_moe: bool
    expert_count: int | None
    expert_used_count: int | None
    quant: str
    file_size_gb: float
    params_b: float | None
    active_params_b: float | None
    context_length: int | None
    hf_repo: str | None


def _read_exact(fh: BinaryIO, n: int) -> bytes:
    buf = fh.read(n)
    if len(buf) != n:
        raise ValueError("Unexpected EOF while parsing GGUF header")
    return buf


def _read_string(fh: BinaryIO) -> str:
    (length,) = struct.unpack("<Q", _read_exact(fh, 8))
    if length > 10_000_000:
        raise ValueError(f"Suspicious GGUF string length: {length}")
    return _read_exact(fh, length).decode("utf-8", errors="replace")


def _skip_or_read_value(fh: BinaryIO, vtype: int, keep: bool) -> Any:
    if vtype in _SCALAR_FORMATS:
        fmt, size = _SCALAR_FORMATS[vtype]
        raw = _read_exact(fh, size)
        return struct.unpack(fmt, raw)[0] if keep else None
    if vtype == 8:  # STRING
        (length,) = struct.unpack("<Q", _read_exact(fh, 8))
        if keep and length <= 4096:
            return _read_exact(fh, length).decode("utf-8", errors="replace")
        fh.seek(length, os.SEEK_CUR)
        return None
    if vtype == 9:  # ARRAY
        elem_type, count = struct.unpack("<IQ", _read_exact(fh, 12))
        if elem_type in _SCALAR_FORMATS:
            _, size = _SCALAR_FORMATS[elem_type]
            fh.seek(size * count, os.SEEK_CUR)
            return None
        for _ in range(count):
            _skip_or_read_value(fh, elem_type, keep=False)
        return None
    raise ValueError(f"Unsupported GGUF metadata type: {vtype}")


def parse_quant_from_filename(filename: str) -> str:
    match = _QUANT_REGEX.search(filename)
    return match.group(1).upper() if match else "UNKNOWN"


def parse_params_from_text(text: str) -> tuple[float | None, float | None]:
    """Extract total and optional active params from names like 'Qwen3-30B-A3B' or 'Llama-3.3-70B'."""
    moe_match = re.search(r"(\d+(?:\.\d+)?)\s*B[-_\s]+A(\d+(?:\.\d+)?)\s*B", text, re.IGNORECASE)
    if moe_match:
        return float(moe_match.group(1)), float(moe_match.group(2))
    dense_match = re.search(r"(?:^|[-_\s])(\d+(?:\.\d+)?)\s*B(?:$|[-_\s.])", text, re.IGNORECASE)
    if dense_match:
        return float(dense_match.group(1)), None
    return None, None


def read_gguf_metadata(path: Path | str) -> GGUFMetadata:
    """Inspect a local .gguf file header and extract model/quant/architecture metadata."""
    file_path = Path(path)
    file_size_gb = round(file_path.stat().st_size / (1024**3), 2) if file_path.exists() else 0.0
    stem = file_path.stem

    kv: dict[str, Any] = {}
    wanted_exact = {
        "general.name",
        "general.architecture",
        "general.file_type",
        "general.size_label",
        "general.basename",
        "general.finetune",
        "general.source.url",
        "general.source.huggingface.repository",
    }

    with open(file_path, "rb") as fh:
        magic = _read_exact(fh, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{file_path} is not a valid GGUF file (magic={magic!r})")
        (version,) = struct.unpack("<I", _read_exact(fh, 4))
        if version not in (2, 3):
            raise ValueError(f"Unsupported GGUF version: {version}")
        _tensor_count, kv_count = struct.unpack("<QQ", _read_exact(fh, 16))

        for _ in range(kv_count):
            key = _read_string(fh)
            (vtype,) = struct.unpack("<I", _read_exact(fh, 4))
            keep = key in wanted_exact or key.endswith(
                (".context_length", ".expert_count", ".expert_used_count")
            )
            val = _skip_or_read_value(fh, vtype, keep=keep)
            if keep and val is not None:
                kv[key] = val

    arch = str(kv.get("general.architecture", "unknown"))
    name = str(kv.get("general.name") or kv.get("general.basename") or stem)

    expert_count = kv.get(f"{arch}.expert_count")
    expert_used = kv.get(f"{arch}.expert_used_count")
    is_moe = bool(expert_count and int(expert_count) > 1) or "moe" in arch.lower()

    ctx_len = kv.get(f"{arch}.context_length")
    context_length = int(ctx_len) if ctx_len is not None else None

    file_type_id = kv.get("general.file_type")
    quant_from_name = parse_quant_from_filename(file_path.name)
    if quant_from_name != "UNKNOWN":
        quant = quant_from_name
    elif file_type_id is not None and int(file_type_id) in GGUF_FILE_TYPES:
        quant = GGUF_FILE_TYPES[int(file_type_id)]
    else:
        quant = "GGUF"

    size_label = str(kv.get("general.size_label") or "")
    params_b, active_b = parse_params_from_text(f"{name} {size_label} {stem}")
    if params_b is None and file_size_gb > 0:
        # Rough fallback from GGUF size if size_label absent
        params_b = round(file_size_gb * 1.6, 1)
    if is_moe and active_b is None and params_b and expert_count and expert_used:
        active_b = round(params_b * (int(expert_used) / int(expert_count)), 1)

    hf_repo = kv.get("general.source.huggingface.repository")
    if not hf_repo and isinstance(kv.get("general.source.url"), str):
        m = re.search(r"huggingface\.co/([^/\s]+/[^/\s]+)", kv["general.source.url"])
        if m:
            hf_repo = m.group(1)

    return GGUFMetadata(
        name=name,
        architecture=arch,
        is_moe=is_moe,
        expert_count=int(expert_count) if expert_count is not None else None,
        expert_used_count=int(expert_used) if expert_used is not None else None,
        quant=quant,
        file_size_gb=file_size_gb,
        params_b=params_b,
        active_params_b=active_b,
        context_length=context_length,
        hf_repo=str(hf_repo) if hf_repo else None,
    )
