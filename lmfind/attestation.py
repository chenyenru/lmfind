"""Canonical payload hashing and client attestation for lmfind CLI submissions."""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from datetime import datetime, timezone
from pathlib import Path

from lmfind import __version__
from lmfind.schemas import (
    BenchmarkMetrics,
    CaptureMethodKind,
    ClientAttestation,
    ConfigSourceKind,
    EngineConfig,
    HardwareProfile,
    ModelSpec,
    PresetCreate,
)


def _canonical_json(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")


def compute_hardware_fingerprint(hw: HardwareProfile) -> str:
    data = {
        "gpus": [g.model_dump(mode="json") for g in hw.gpus],
        "total_vram_gb": hw.total_vram_gb,
        "system_ram_gb": hw.system_ram_gb,
        "cpu": hw.cpu,
        "os": hw.os,
        "backend": hw.backend,
    }
    return hashlib.sha256(_canonical_json(data)).hexdigest()[:16]


def compute_config_fingerprint(
    hw: HardwareProfile,
    model: ModelSpec,
    config: EngineConfig,
) -> str:
    """Canonical key identifying the same (rig class + model/quant + engine tuning flags).

    Used to aggregate multiple user confirmations into one canonical recommendation instead of
    spamming duplicate rows for identical setups.
    """
    is_cpu_only = hw.backend == "cpu" or not hw.gpus or config.gpu_layers == 0
    is_hybrid_cpu = bool(config.override_tensors) or (
        config.gpu_layers is not None and 0 < config.gpu_layers < 90
    )
    primary_gpu = (
        f"cpu:{hw.cpu.lower().strip()}"
        if is_cpu_only
        else f"{hw.gpus[0].count}x {hw.gpus[0].name.lower().strip()}"
    )
    key_obj = {
        "gpu": primary_gpu,
        "vram_bucket": 0 if is_cpu_only else round(hw.total_vram_gb),
        "backend": "cpu" if is_cpu_only else hw.backend,
        "model": model.name.lower().strip(),
        "quant": model.quant.lower().strip(),
        "engine": config.engine,
        "ctx_size": config.ctx_size,
        "gpu_layers": config.gpu_layers,
        "flash_attn": config.flash_attn,
        "kv_k": (config.kv_cache_k or "f16").lower(),
        "kv_v": (config.kv_cache_v or "f16").lower(),
        "tensor_split": config.tensor_split or "",
        "tensor_parallel": config.tensor_parallel or 1,
        "override_tensors": sorted(config.override_tensors),
    }
    if is_hybrid_cpu:
        # On hybrid GPU+CPU MoE offload, CPU & RAM bandwidth directly determine decode speed
        key_obj["cpu"] = hw.cpu.lower().strip()
        key_obj["ram_bucket"] = round(hw.system_ram_gb / 16) * 16
    return hashlib.sha256(_canonical_json(key_obj)).hexdigest()[:16]


def compute_payload_sha256(
    hardware: HardwareProfile,
    model: ModelSpec,
    config: EngineConfig,
    metrics: BenchmarkMetrics,
    capture_method: CaptureMethodKind,
    config_source: ConfigSourceKind,
) -> str:
    envelope = {
        "hardware": hardware.model_dump(mode="json"),
        "model": model.model_dump(mode="json"),
        "config": config.model_dump(mode="json"),
        "metrics": metrics.model_dump(mode="json"),
        "capture_method": capture_method,
        "config_source": config_source,
    }
    return hashlib.sha256(_canonical_json(envelope)).hexdigest()


_SENSITIVE_FLAGS = {"--api-key", "--hf-token", "--token", "--password", "--bearer"}


def redact_command(raw_command: str | None) -> str | None:
    """Strip local home paths, tokens, and API keys from raw launch commands before upload."""
    if not raw_command:
        return None
    try:
        tokens = shlex.split(raw_command)
    except ValueError:
        return None
    cleaned: list[str] = []
    redact_next = False
    for tok in tokens:
        if redact_next:
            cleaned.append("<redacted>")
            redact_next = False
            continue
        low = tok.lower()
        if any(low == flag for flag in _SENSITIVE_FLAGS):
            cleaned.append(tok)
            redact_next = True
            continue
        if any(low.startswith(f"{flag}=") for flag in _SENSITIVE_FLAGS):
            flag = tok.split("=", 1)[0]
            cleaned.append(f"{flag}=<redacted>")
            continue
        # Strip personal filesystem directories from model/file paths, keeping only basename
        if (tok.startswith("/") or tok.startswith("~") or re.match(r"^[A-Za-z]:\\", tok)) and (
            tok.endswith((".gguf", ".ini", ".bin", ".json", ".txt")) or "/Users/" in tok or "/home/" in tok
        ):
            cleaned.append(Path(tok).name)
        else:
            cleaned.append(tok)
    return shlex.join(cleaned)


def build_client_attestation(
    hardware: HardwareProfile,
    model: ModelSpec,
    config: EngineConfig,
    metrics: BenchmarkMetrics,
    capture_method: CaptureMethodKind,
    config_source: ConfigSourceKind,
    raw_command: str | None = None,
) -> ClientAttestation:
    return ClientAttestation(
        client_version=__version__,
        capture_method=capture_method,
        config_source=config_source,
        hardware_fingerprint=compute_hardware_fingerprint(hardware),
        payload_sha256=compute_payload_sha256(
            hardware=hardware,
            model=model,
            config=config,
            metrics=metrics,
            capture_method=capture_method,
            config_source=config_source,
        ),
        raw_command=redact_command(raw_command),
        captured_at=datetime.now(timezone.utc),
    )


def verify_client_attestation(payload: PresetCreate) -> tuple[bool, str]:
    """Verify that a submission carries an untampered lmfind client attestation digest."""
    att = payload.attestation
    if att is None:
        return False, "Missing client attestation. Submit directly using the `lmfind` CLI client."
    expected_hash = compute_payload_sha256(
        hardware=payload.hardware,
        model=payload.model,
        config=payload.config,
        metrics=payload.metrics,
        capture_method=att.capture_method,
        config_source=att.config_source,
    )
    if att.payload_sha256 != expected_hash:
        return False, "Client attestation digest mismatch (payload was modified after capture)."
    expected_hw_fp = compute_hardware_fingerprint(payload.hardware)
    if att.hardware_fingerprint != expected_hw_fp:
        return False, "Hardware fingerprint mismatch."
    return True, "ok"


def synthesize_preset_metadata(payload: PresetCreate) -> tuple[str, str, list[str]]:
    """Derive canonical title, factual capture summary, and tags strictly from structured fields.

    Prevents arbitrary user-authored free text (spam, links, abuse) in title/notes/tags.
    """
    hw = payload.hardware
    m = payload.model
    cfg = payload.config
    met = payload.metrics
    att = payload.attestation

    short_hw = hw.gpus[0].name if hw.gpus else f"CPU ({hw.cpu})"
    ctx_k = f"{max(1, cfg.ctx_size // 1024)}k"
    title = f"{short_hw} · {m.name} {m.quant} @ {ctx_k} ctx"[:140]

    src = att.config_source if att else "detected"
    method = att.capture_method if att else "client"
    prof = met.profile or "standard"
    ds_part = f", dataset {met.benchmark_dataset}" if met.benchmark_dataset else ""
    summary_parts = [f"Auto-captured via {method} ({src}, {prof} profile{ds_part}, {met.trials} trials)"]
    if cfg.kv_cache_k:
        summary_parts.append(f"KV {cfg.kv_cache_k}")
    if cfg.engine == "llama.cpp":
        summary_parts.append(f"FA {'on' if cfg.flash_attn else 'off'}")
    if cfg.override_tensors:
        summary_parts.append("MoE CPU offload")
    if hw.backend == "cpu":
        summary_parts.append("CPU-only")
    notes = " · ".join(summary_parts) + "."

    tags: set[str] = {
        cfg.engine,
        m.quant.lower(),
        f"{ctx_k}-ctx",
        f"profile-{prof}",
    }
    if m.architecture == "moe":
        tags.add("moe")
    if met.benchmark_dataset:
        tags.add(f"dataset-{met.benchmark_dataset}")
    if cfg.override_tensors:
        tags.add("moe-offload")
    if cfg.kv_cache_k and cfg.kv_cache_k.lower() != "f16":
        tags.add(f"kv-{cfg.kv_cache_k.lower()}")
    if hw.backend == "cpu":
        tags.add("cpu-only")
    elif hw.unified_memory:
        tags.add("unified-memory")
    if (hw.gpus and sum(g.count for g in hw.gpus) > 1) or (cfg.tensor_parallel and cfg.tensor_parallel > 1):
        tags.add("multi-gpu")

    return title, notes, sorted(tags)
