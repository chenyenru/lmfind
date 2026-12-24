"""Deterministic config/command exporters for llama.cpp, vLLM, MLX, and Ollama."""

from __future__ import annotations

import shlex
from lmfind.schemas import PresetExportBundle, PresetRecord


def _quote(val: str) -> str:
    return shlex.quote(val)


def export_llama_server_cli(preset: PresetRecord) -> str:
    cfg = preset.config
    model = preset.model
    if model.hf_repo.startswith("ollama/"):
        return f"ollama run {_quote(model.hf_repo.removeprefix('ollama/'))}"

    parts: list[str] = ["llama-server"]

    if model.hf_repo.startswith("local/"):
        parts.extend(["-m", _quote(model.filename or f"{model.name}-{model.quant}.gguf")])
    elif model.filename:
        parts.extend(["-hf", model.hf_repo, "-hff", _quote(model.filename)])
    else:
        parts.extend(["-hf", f"{model.hf_repo}:{model.quant}"])

    parts.extend(["--ctx-size", str(cfg.ctx_size)])

    if cfg.gpu_layers is not None:
        parts.extend(["-ngl", str(cfg.gpu_layers)])
    if cfg.threads is not None:
        parts.extend(["--threads", str(cfg.threads)])
    if cfg.batch_size is not None:
        parts.extend(["-b", str(cfg.batch_size)])
    if cfg.ubatch_size is not None:
        parts.extend(["-ub", str(cfg.ubatch_size)])
    if cfg.flash_attn:
        parts.extend(["--flash-attn", "on"])
    if cfg.kv_cache_k:
        parts.extend(["--cache-type-k", cfg.kv_cache_k])
    if cfg.kv_cache_v:
        parts.extend(["--cache-type-v", cfg.kv_cache_v])
    if cfg.tensor_split:
        parts.extend(["--tensor-split", cfg.tensor_split])
    for ot in cfg.override_tensors:
        parts.extend(["-ot", _quote(ot)])

    sampling_map = {
        "temp": "--temp",
        "top_p": "--top-p",
        "top_k": "--top-k",
        "min_p": "--min-p",
        "repeat_penalty": "--repeat-penalty",
    }
    for key, flag in sampling_map.items():
        if key in cfg.sampling and cfg.sampling[key] is not None:
            parts.extend([flag, str(cfg.sampling[key])])

    for flag in cfg.extra_flags:
        parts.append(flag)

    parts.extend(["--host", "127.0.0.1", "--port", "8080"])
    return " \\\n  ".join(_group_cli_tokens(parts))


def _group_cli_tokens(tokens: list[str]) -> list[str]:
    """Group flag + value pairs on readable continuation lines."""
    if not tokens:
        return []
    lines = [tokens[0]]
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok.startswith("-") and i + 1 < len(tokens) and not tokens[i + 1].startswith("-"):
            lines.append(f"{tok} {tokens[i + 1]}")
            i += 2
        else:
            lines.append(tok)
            i += 1
    return lines


def export_llama_ini(preset: PresetRecord) -> str:
    cfg = preset.config
    model = preset.model
    section = preset.slug
    lines = [
        f"# lmfind preset: {preset.id} ({preset.title})",
        f"# Hardware: {preset.hardware.summary}",
        f"# Verified metrics: pp {preset.metrics.pp_tps:.1f} tok/s | tg {preset.metrics.tg_tps:.1f} tok/s | peak VRAM {preset.metrics.peak_vram_gb:.1f} GB",
        "",
        f"[{section}]",
        f"hf-repo = {model.hf_repo}:{model.quant}" if model.filename else f"hf-repo = {model.hf_repo}",
        f"ctx-size = {cfg.ctx_size}",
    ]
    if cfg.gpu_layers is not None:
        lines.append(f"n-gpu-layers = {cfg.gpu_layers}")
    if cfg.threads is not None:
        lines.append(f"threads = {cfg.threads}")
    if cfg.batch_size is not None:
        lines.append(f"batch-size = {cfg.batch_size}")
    if cfg.ubatch_size is not None:
        lines.append(f"ubatch-size = {cfg.ubatch_size}")
    if cfg.flash_attn:
        lines.append("flash-attn = on")
    if cfg.kv_cache_k:
        lines.append(f"cache-type-k = {cfg.kv_cache_k}")
    if cfg.kv_cache_v:
        lines.append(f"cache-type-v = {cfg.kv_cache_v}")
    if cfg.tensor_split:
        lines.append(f"tensor-split = {cfg.tensor_split}")
    for ot in cfg.override_tensors:
        lines.append(f"override-tensor = {ot}")
    for key in ("temp", "top_p", "top_k", "min_p", "repeat_penalty"):
        if key in cfg.sampling and cfg.sampling[key] is not None:
            lines.append(f"{key.replace('_', '-')} = {cfg.sampling[key]}")
    return "\n".join(lines) + "\n"


def export_llama_bench_cli(preset: PresetRecord) -> str:
    cfg = preset.config
    model_path = preset.model.filename or f"{preset.model.name}-{preset.model.quant}.gguf"
    parts = [
        "llama-bench",
        "-m",
        _quote(model_path),
        "-p",
        str(preset.metrics.prompt_tokens),
        "-n",
        str(preset.metrics.gen_tokens),
    ]
    if cfg.gpu_layers is not None:
        parts.extend(["-ngl", str(cfg.gpu_layers)])
    if cfg.threads is not None:
        parts.extend(["-t", str(cfg.threads)])
    if cfg.batch_size is not None:
        parts.extend(["-b", str(cfg.batch_size)])
    if cfg.ubatch_size is not None:
        parts.extend(["-ub", str(cfg.ubatch_size)])
    parts.extend(["-fa", "1" if cfg.flash_attn else "0"])
    if cfg.kv_cache_k:
        parts.extend(["-ctk", cfg.kv_cache_k])
    if cfg.kv_cache_v:
        parts.extend(["-ctv", cfg.kv_cache_v])
    if cfg.tensor_split:
        parts.extend(["-ts", cfg.tensor_split])
    parts.extend(["-o", "json"])
    return " ".join(parts)


def export_ollama_modelfile(preset: PresetRecord) -> str:
    cfg = preset.config
    model = preset.model
    base_ref = f"hf.co/{model.hf_repo}:{model.quant}"
    lines = [
        f"# lmfind preset {preset.id} — {preset.title}",
        f"FROM {base_ref}",
        f"PARAMETER num_ctx {cfg.ctx_size}",
    ]
    if cfg.gpu_layers is not None:
        lines.append(f"PARAMETER num_gpu {cfg.gpu_layers}")
    if cfg.threads is not None:
        lines.append(f"PARAMETER num_thread {cfg.threads}")
    if cfg.batch_size is not None:
        lines.append(f"PARAMETER num_batch {cfg.batch_size}")
    if "temp" in cfg.sampling:
        lines.append(f"PARAMETER temperature {cfg.sampling['temp']}")
    if "top_p" in cfg.sampling:
        lines.append(f"PARAMETER top_p {cfg.sampling['top_p']}")
    if "top_k" in cfg.sampling:
        lines.append(f"PARAMETER top_k {cfg.sampling['top_k']}")
    if "min_p" in cfg.sampling:
        lines.append(f"PARAMETER min_p {cfg.sampling['min_p']}")
    if "repeat_penalty" in cfg.sampling:
        lines.append(f"PARAMETER repeat_penalty {cfg.sampling['repeat_penalty']}")
    return "\n".join(lines) + "\n"


def export_vllm_cli(preset: PresetRecord) -> str:
    cfg = preset.config
    parts = [
        "vllm serve",
        _quote(preset.model.hf_repo),
        "--max-model-len",
        str(cfg.ctx_size),
    ]
    if cfg.tensor_parallel and cfg.tensor_parallel > 1:
        parts.extend(["--tensor-parallel-size", str(cfg.tensor_parallel)])
    if cfg.gpu_memory_utilization is not None:
        parts.extend(["--gpu-memory-utilization", str(cfg.gpu_memory_utilization)])
    if cfg.kv_cache_k and cfg.kv_cache_k.lower().startswith("fp8"):
        parts.extend(["--kv-cache-dtype", "fp8"])
    for flag in cfg.extra_flags:
        parts.append(flag)
    parts.extend(["--host", "127.0.0.1", "--port", "8000"])
    return " \\\n  ".join(_group_cli_tokens(parts))


def export_vllm_yaml(preset: PresetRecord) -> str:
    """Export a native `vllm serve --config <file>.yaml` configuration file."""
    cfg = preset.config
    lines = [
        f"# lmfind preset: {preset.id} ({preset.title})",
        f"# Usage: vllm serve --config {preset.id}.yaml",
        f"# Verified metrics: pp {preset.metrics.pp_tps:.1f} tok/s | tg {preset.metrics.tg_tps:.1f} tok/s | peak VRAM {preset.metrics.peak_vram_gb:.1f} GB",
        "",
        f"model: {preset.model.hf_repo}",
        f"max-model-len: {cfg.ctx_size}",
    ]
    if cfg.tensor_parallel and cfg.tensor_parallel > 1:
        lines.append(f"tensor-parallel-size: {cfg.tensor_parallel}")
    if cfg.gpu_memory_utilization is not None:
        lines.append(f"gpu-memory-utilization: {cfg.gpu_memory_utilization}")
    if cfg.kv_cache_k and cfg.kv_cache_k.lower().startswith("fp8"):
        lines.append("kv-cache-dtype: fp8")

    # Convert stored CLI extra_flags into YAML key: value pairs
    i = 0
    while i < len(cfg.extra_flags):
        flag = cfg.extra_flags[i]
        if flag.startswith("--"):
            key = flag[2:]
            if i + 1 < len(cfg.extra_flags) and not cfg.extra_flags[i + 1].startswith("-"):
                lines.append(f"{key}: {cfg.extra_flags[i + 1]}")
                i += 2
            else:
                lines.append(f"{key}: true")
                i += 1
        else:
            i += 1

    lines.extend(["host: 127.0.0.1", "port: 8000"])
    return "\n".join(lines) + "\n"


def export_mlx_cli(preset: PresetRecord) -> str:
    cfg = preset.config
    parts = [
        "mlx_lm.server",
        "--model",
        _quote(preset.model.hf_repo),
    ]
    if "temp" in cfg.sampling:
        parts.extend(["--temp", str(cfg.sampling["temp"])])
    if "top_p" in cfg.sampling:
        parts.extend(["--top-p", str(cfg.sampling["top_p"])])
    for flag in cfg.extra_flags:
        parts.append(flag)
    parts.extend(["--host", "127.0.0.1", "--port", "8080"])
    return " \\\n  ".join(_group_cli_tokens(parts))


def build_export_bundle(preset: PresetRecord) -> PresetExportBundle:
    engine = preset.config.engine
    if engine == "llama.cpp":
        return PresetExportBundle(
            primary_format="llama-server",
            formats={
                "llama-server": export_llama_server_cli(preset),
                "preset.ini": export_llama_ini(preset),
                "llama-bench": export_llama_bench_cli(preset),
                "Modelfile": export_ollama_modelfile(preset),
            },
        )
    if engine == "vllm":
        return PresetExportBundle(
            primary_format="vllm serve",
            formats={
                "vllm serve": export_vllm_cli(preset),
                "config.yaml": export_vllm_yaml(preset),
            },
        )
    return PresetExportBundle(
        primary_format="mlx_lm.server",
        formats={
            "mlx_lm.server": export_mlx_cli(preset),
        },
    )


def quick_command_for(preset: PresetRecord) -> str:
    bundle = build_export_bundle(preset)
    cmd = bundle.formats[bundle.primary_format]
    return " ".join(line.strip().rstrip("\\").strip() for line in cmd.splitlines())
