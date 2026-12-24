"""Tests for pure-Python GGUF metadata reading and CLI config auto-detection."""

import struct
from pathlib import Path

from lmfind.config_detect import (
    DetectedConfig,
    find_matching_process,
    merge_process_and_endpoint,
    parse_command_line,
    parse_llama_ini,
)
from lmfind.gguf import read_gguf_metadata
from lmfind.schemas import EngineConfig, ModelSpec


def _pack_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(path: Path) -> None:
    """Create a valid minimal GGUF v3 file header with MoE metadata."""
    kvs = [
        ("general.name", 8, _pack_str("Qwen3-30B-A3B")),
        ("general.architecture", 8, _pack_str("qwen3moe")),
        ("general.file_type", 4, struct.pack("<I", 15)),  # Q4_K_M
        ("general.size_label", 8, _pack_str("30B-A3B")),
        ("general.source.huggingface.repository", 8, _pack_str("unsloth/Qwen3-30B-A3B-GGUF")),
        ("qwen3moe.context_length", 4, struct.pack("<I", 40960)),
        ("qwen3moe.expert_count", 4, struct.pack("<I", 128)),
        ("qwen3moe.expert_used_count", 4, struct.pack("<I", 8)),
    ]
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))  # version 3
    buf.extend(struct.pack("<QQ", 0, len(kvs)))
    for key, vtype, val_bytes in kvs:
        buf.extend(_pack_str(key))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(val_bytes)
    path.write_bytes(bytes(buf))


def test_read_gguf_metadata_detects_moe_and_quant(tmp_path: Path):
    gguf_file = tmp_path / "Qwen3-30B-A3B-UD-Q4_K_XL.gguf"
    _write_synthetic_gguf(gguf_file)

    meta = read_gguf_metadata(gguf_file)
    assert meta.name == "Qwen3-30B-A3B"
    assert meta.architecture == "qwen3moe"
    assert meta.is_moe is True
    assert meta.expert_count == 128
    assert meta.expert_used_count == 8
    assert meta.params_b == 30.0
    assert meta.active_params_b == 3.0
    assert meta.quant == "UD-Q4_K_XL"
    assert meta.context_length == 40960
    assert meta.hf_repo == "unsloth/Qwen3-30B-A3B-GGUF"


def test_parse_wrapped_llama_vllm_and_mlx_commands(tmp_path: Path):
    gguf_file = tmp_path / "Qwen3-30B-A3B-UD-Q4_K_XL.gguf"
    _write_synthetic_gguf(gguf_file)

    llama = parse_command_line(
        [
            "llama-server",
            "-m",
            str(gguf_file),
            "-c",
            "32768",
            "-ngl",
            "99",
            "-t",
            "12",
            "-b",
            "2048",
            "-ub",
            "512",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ctv",
            "q8_0",
            "-ot",
            ".ffn_.*_exps.=CPU",
            "--temp",
            "0.6",
        ]
    )
    assert llama.engine_config.engine == "llama.cpp"
    assert llama.engine_config.ctx_size == 32768
    assert llama.engine_config.kv_cache_k == "q8_0"
    assert llama.engine_config.override_tensors == [".ffn_.*_exps.=CPU"]
    assert llama.model.name == "Qwen3-30B-A3B"
    assert llama.model.architecture == "moe"

    vllm = parse_command_line(
        "vllm serve Qwen/Qwen3-30B-A3B-FP8 --max-model-len 65536 -tp 2 --kv-cache-dtype fp8 --enable-prefix-caching"
    )
    assert vllm.engine_config.engine == "vllm"
    assert vllm.engine_config.tensor_parallel == 2
    assert vllm.engine_config.ctx_size == 65536
    assert vllm.model.quant == "FP8"

    mlx = parse_command_line(
        "mlx_lm.server --model mlx-community/DeepSeek-R1-Distill-Qwen-32B-4bit --kv-bits 8 --temp 0.6"
    )
    assert mlx.engine_config.engine == "mlx"
    assert mlx.engine_config.kv_cache_k == "q8_0"
    assert mlx.model.quant == "4bit-mlx"


def test_parse_llama_ini_preset(tmp_path: Path):
    ini = tmp_path / "rig.ini"
    ini.write_text(
        "[rtx3090-qwen]\n"
        "hf-repo = unsloth/Qwen3-30B-A3B-GGUF:UD-Q4_K_XL\n"
        "ctx-size = 32768\n"
        "n-gpu-layers = 99\n"
        "flash-attn = on\n"
        "cache-type-k = q8_0\n"
        "cache-type-v = q8_0\n",
        encoding="utf-8",
    )
    detected = parse_llama_ini(ini)
    assert detected.config_source == "ini_file"
    assert detected.engine_config.ctx_size == 32768
    assert detected.model.quant == "UD-Q4_K_XL"


def test_merge_process_flags_with_live_endpoint():
    proc = parse_command_line(
        "llama-server -hf unsloth/Qwen3-8B-GGUF:Q4_K_M -c 16384 -ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 2048 -ub 512 --port 8080",
        config_source="process_inspect",
        pid=4242,
    )
    http_cfg = DetectedConfig(
        config_source="live_server",
        engine_config=EngineConfig(
            engine="llama.cpp",
            engine_version="b5420 (7f9a21d)",
            ctx_size=16384,
            gpu_layers=99,
            flash_attn=True,
        ),
        model=ModelSpec(
            name="Qwen3-8B",
            hf_repo="local/Qwen3-8B-Q4_K_M",
            filename="Qwen3-8B-Q4_K_M.gguf",
            params_b=8.0,
            architecture="dense",
            quant="Q4_K_M",
            file_size_gb=4.7,
        ),
        server_url="http://127.0.0.1:8080",
    )
    merged = merge_process_and_endpoint(proc, http_cfg)
    assert merged.engine_config.kv_cache_k == "q8_0"
    assert merged.engine_config.kv_cache_v == "q8_0"
    assert merged.engine_config.batch_size == 2048
    assert merged.engine_config.ubatch_size == 512
    assert merged.engine_config.engine_version == "b5420 (7f9a21d)"
    assert merged.model.hf_repo == "unsloth/Qwen3-8B-GGUF"
    assert merged.pid == 4242
    assert merged.raw_command is not None and "-ctk q8_0" in merged.raw_command


def test_python_wrapped_vllm_mlx_and_no_cross_port_contamination():
    vllm_py = parse_command_line(
        "python3 -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-30B-A3B-FP8 --max-model-len 32768 -tp 2",
        config_source="process_inspect",
        pid=101,
    )
    assert vllm_py.engine_config.engine == "vllm"
    assert vllm_py.engine_config.tensor_parallel == 2

    mlx_py = parse_command_line(
        "/usr/bin/python3 -m mlx_lm.server --model mlx-community/Qwen3-8B-4bit --kv-bits 8",
        config_source="process_inspect",
        pid=102,
    )
    assert mlx_py.engine_config.engine == "mlx"
    assert mlx_py.engine_config.kv_cache_k == "q8_0"

    llama_8080 = parse_command_line("llama-server -m model-fast.gguf -c 32768 --port 8080", pid=202)
    # Must NOT match Ollama :11434 or a remote host
    assert find_matching_process("http://127.0.0.1:11434", [llama_8080]) is None
    assert find_matching_process("http://10.0.0.9:8080", [llama_8080]) is None
    assert find_matching_process("http://127.0.0.1:8080", [llama_8080]) is llama_8080

    # `model-fast.gguf` must NOT falsely trigger `-fa`, and `-c 32768` must override per-slot n_ctx=8192
    http_slot = DetectedConfig(
        config_source="live_server",
        engine_config=EngineConfig(engine="llama.cpp", engine_version="b5420", ctx_size=8192, flash_attn=False),
        model=ModelSpec(name="m", hf_repo="local/m", params_b=8.0, quant="Q4_K_M", file_size_gb=4.7),
        server_url="http://127.0.0.1:8080",
    )
    merged = merge_process_and_endpoint(llama_8080, http_slot)
    assert merged.engine_config.flash_attn is False
    assert merged.engine_config.ctx_size == 32768


def test_extract_hf_repo_from_cache_paths():
    from lmfind.config_detect import extract_hf_repo_from_cache_path

    assert (
        extract_hf_repo_from_cache_path(
            "/Users/alice/.cache/huggingface/hub/models--unsloth--Qwen3-8B-GGUF/snapshots/abc123/Qwen3-8B-Q4_K_M.gguf"
        )
        == "unsloth/Qwen3-8B-GGUF"
    )
    assert (
        extract_hf_repo_from_cache_path(
            "/Users/alice/Library/Caches/llama.cpp/unsloth_Qwen3-8B-GGUF_Qwen3-8B-Q4_K_M.gguf"
        )
        == "unsloth/Qwen3-8B-GGUF"
    )
    assert extract_hf_repo_from_cache_path("/tmp/my_random_model.gguf") is None
