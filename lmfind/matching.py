"""Hardware compatibility gating, fit scoring, and unified recommendation engine."""

from __future__ import annotations

import math
import re
from lmfind.exporters import quick_command_for
from lmfind.schemas import (
    FitAssessment,
    FitStatus,
    GoalKind,
    MatchedPreset,
    MatchRequest,
    PresetRecord,
    RecommendationBundle,
    RecommendationCard,
)


def _normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _gpu_name_matches(query: str, preset: PresetRecord) -> bool:
    q = _normalize(query)
    if not q:
        return False
    haystacks = [
        _normalize(preset.hardware.summary),
        _normalize(preset.hardware.cpu),
        _normalize(" ".join(preset.hardware.cpu_simd)),
    ] + [_normalize(g.name) for g in preset.hardware.gpus]
    tokens = q.split()
    return any(all(tok in h for tok in tokens) for h in haystacks)


def _infer_query_platform(query: MatchRequest) -> dict[str, object]:
    """Infer target vendor, OS, backend, unified_memory, and GPU count from query fields."""
    q = _normalize(query.gpu_query or "")
    vendor: str | None = None
    inferred_os = query.os
    inferred_backend = query.backend
    inferred_unified = query.unified_memory
    gpu_count: int | None = None

    m_cnt = re.search(r"\b(\d+)\s*x\b", q)
    if m_cnt:
        gpu_count = int(m_cnt.group(1))

    if any(tok in q for tok in ("apple", "m1", "m2", "m3", "m4", "m5", "mac")):
        vendor = "apple"
        inferred_os = inferred_os or "macos"
        inferred_backend = inferred_backend or "metal"
        inferred_unified = True if inferred_unified is None else inferred_unified
        gpu_count = gpu_count or 1
    elif any(tok in q for tok in ("rtx", "gtx", "nvidia", "a100", "h100", "l40", "b200", "tesla", "quadro")):
        vendor = "nvidia"
        inferred_backend = inferred_backend or "cuda"
        inferred_unified = False if inferred_unified is None else inferred_unified
        gpu_count = gpu_count or 1
    elif any(tok in q for tok in ("strix", "8060s", "ryzen ai")):
        vendor = "amd"
        inferred_unified = True if inferred_unified is None else inferred_unified
        gpu_count = gpu_count or 1
    elif any(tok in q for tok in ("radeon", "rx ", "amd", "mi300", "7900")):
        vendor = "amd"
        inferred_unified = False if inferred_unified is None else inferred_unified
        gpu_count = gpu_count or 1
    elif any(tok in q for tok in ("arc", "b580", "a770", "intel")):
        vendor = "intel"
        inferred_unified = False if inferred_unified is None else inferred_unified
        gpu_count = gpu_count or 1
    elif (
        query.backend == "cpu"
        or query.vram_gb == 0
        or any(tok in q for tok in ("cpu only", "epyc", "xeon", "threadripper"))
    ):
        vendor = "cpu"
        inferred_backend = inferred_backend or "cpu"
        inferred_unified = False if inferred_unified is None else inferred_unified
        gpu_count = 0

    is_cpu_only = bool(
        inferred_backend == "cpu"
        or vendor == "cpu"
        or (query.vram_gb is not None and query.vram_gb == 0)
    )

    # Infer native FP8 support (Ampere 30xx lacks native FP8 tensor cores)
    lacks_native_fp8 = bool(
        vendor == "nvidia" and any(tok in q for tok in ("3090", "3080", "3070", "3060", "2080", "a100"))
    )

    return {
        "vendor": vendor,
        "os": inferred_os,
        "backend": inferred_backend,
        "unified_memory": inferred_unified,
        "gpu_count": gpu_count,
        "is_cpu_only": is_cpu_only,
        "lacks_native_fp8": lacks_native_fp8,
    }


def is_platform_compatible(preset: PresetRecord, query: MatchRequest) -> tuple[bool, str]:
    """Hard-gate incompatible engine/OS/backend/multi-GPU presets before ranking."""
    plat = _infer_query_platform(query)
    target_os = plat["os"]
    target_vendor = plat["vendor"]
    target_backend = plat["backend"]
    target_gpus = plat["gpu_count"]
    target_cpu_only = bool(plat["is_cpu_only"])
    cfg = preset.config
    hw = preset.hardware

    # 0. CPU-only target gates out GPU-only engines and GPU-resident presets
    if target_cpu_only:
        if cfg.engine in ("vllm", "mlx"):
            return False, f"{cfg.engine} requires GPU acceleration (incompatible with CPU-only setup)"
        if hw.backend != "cpu" and cfg.gpu_layers != 0 and preset.metrics.peak_vram_gb > 0:
            return False, f"Requires {preset.metrics.peak_vram_gb:.1f} GB VRAM (CPU-only target)"

    # 1. MLX only runs on Apple Silicon macOS
    if cfg.engine == "mlx":
        if target_os and target_os != "macos":
            return False, "MLX requires Apple Silicon macOS"
        if target_vendor and target_vendor != "apple":
            return False, "MLX requires Apple Silicon"
        if target_backend and target_backend != "metal":
            return False, "MLX requires Metal backend"

    # 2. vLLM requires Linux/WSL CUDA/ROCm — does not run on macOS Metal
    if cfg.engine == "vllm":
        if target_os == "macos" or target_vendor == "apple" or target_backend == "metal":
            return False, "vLLM does not run on macOS Metal"
        if target_vendor == "intel":
            return False, "vLLM CUDA/ROCm preset is incompatible with Intel Arc"
        if cfg.tensor_parallel and target_gpus and cfg.tensor_parallel > int(target_gpus):
            return False, f"Requires {cfg.tensor_parallel}x GPUs (tensor_parallel={cfg.tensor_parallel})"

    # 3. Multi-GPU tensor-split requires multiple GPUs
    if cfg.tensor_split and target_gpus is not None and int(target_gpus) < len(cfg.tensor_split.split(",")):
        return False, f"Preset targets multi-GPU split ({cfg.tensor_split})"

    # 4. Native FP8 vLLM on pre-Ada NVIDIA GPUs (3090/3060)
    if plat["lacks_native_fp8"] and "fp8" in preset.model.quant.lower():
        return False, "Native FP8 requires Ada/Hopper/Blackwell (SM89+)"

    # 5. Preset requires Apple Metal / macOS specifically on non-Apple target
    if hw.backend == "metal" and cfg.engine != "llama.cpp" and target_vendor not in (None, "apple"):
        return False, "Apple Metal preset"

    return True, "ok"


def _is_hybrid_cpu_offload(preset: PresetRecord) -> bool:
    """Detect genuine GPU+RAM offloading (not ordinary 1-4 GB host process RSS)."""
    cfg = preset.config
    hw = preset.hardware
    if hw.unified_memory:
        return False
    if cfg.override_tensors:
        return True
    if cfg.gpu_layers is not None and 0 <= cfg.gpu_layers < 90:
        return True
    peak_ram = preset.metrics.peak_ram_gb or 0.0
    return peak_ram > max(6.0, preset.model.file_size_gb * 0.35)


def assess_fit(preset: PresetRecord, query: MatchRequest) -> FitAssessment:
    """Compute hardware compatibility status and 0-100 match score for a preset."""
    hw = preset.hardware
    metrics = preset.metrics
    plat = _infer_query_platform(query)

    compat, compat_reason = is_platform_compatible(preset, query)
    if not compat:
        return FitAssessment(
            status="insufficient",
            score=0.0,
            reason=f"Incompatible: {compat_reason}",
            vram_headroom_gb=None,
        )

    gpu_matched = bool(query.gpu_query and _gpu_name_matches(query.gpu_query, preset))
    is_hybrid = _is_hybrid_cpu_offload(preset)
    is_cpu_preset = hw.backend == "cpu" or preset.config.gpu_layers == 0
    target_unified = plat["unified_memory"]
    target_cpu_only = bool(plat["is_cpu_only"])

    vram_headroom: float | None = None
    status: FitStatus = "fits_vram"
    reasons: list[str] = []

    # CPU-only preset or CPU-only target: evaluate fit strictly against system RAM
    if is_cpu_preset or target_cpu_only:
        req_ram = metrics.peak_ram_gb or metrics.peak_vram_gb or round(preset.model.file_size_gb * 1.15, 1)
        if query.ram_gb is not None:
            ram_headroom = round(query.ram_gb - req_ram, 2)
            if ram_headroom < 0.0:
                status = "insufficient"
                reasons.append(f"Needs {req_ram:.1f} GB RAM (you have {query.ram_gb:.1f} GB)")
            elif ram_headroom < 3.0:
                status = "tight"
                reasons.append(f"Tight system RAM fit ({ram_headroom:+.1f} GB headroom)")
            elif gpu_matched:
                status = "exact_match"
                reasons.append(f"Exact CPU & RAM fit ({ram_headroom:+.1f} GB RAM headroom)")
            else:
                status = "fits_vram"
                reasons.append(f"Fits in system RAM ({ram_headroom:+.1f} GB headroom)")
        else:
            status = "exact_match" if gpu_matched else "fits_vram"
            reasons.append(f"CPU-only · {req_ram:.1f} GB RAM on {hw.cpu}")
    else:
        # Check RAM-only constraint even when vram_gb is omitted
        if query.ram_gb is not None:
            req_ram = metrics.peak_vram_gb if target_unified else (metrics.peak_ram_gb or 0.0)
            if req_ram > query.ram_gb * 1.02:
                return FitAssessment(
                    status="insufficient",
                    score=5.0,
                    reason=f"Needs {req_ram:.1f} GB RAM (you have {query.ram_gb:.1f} GB)",
                    vram_headroom_gb=round(query.vram_gb - metrics.peak_vram_gb, 2)
                    if query.vram_gb is not None
                    else None,
                )

        if query.vram_gb is not None:
            vram_headroom = round(query.vram_gb - metrics.peak_vram_gb, 2)
            ram_ok = True
            if query.ram_gb is not None:
                if target_unified:
                    # Single unified memory pool: total resident must fit inside system RAM
                    ram_ok = query.ram_gb >= metrics.peak_vram_gb * 1.05
                elif is_hybrid and metrics.peak_ram_gb is not None:
                    ram_ok = query.ram_gb >= metrics.peak_ram_gb * 0.95

            if vram_headroom < 0.0:
                status = "insufficient"
                reasons.append(
                    f"Needs {metrics.peak_vram_gb:.1f} GB VRAM (you have {query.vram_gb:.1f} GB)"
                )
            elif not ram_ok and query.ram_gb is not None:
                need = metrics.peak_vram_gb if target_unified else (metrics.peak_ram_gb or 0.0)
                status = "insufficient"
                reasons.append(
                    f"Needs {need:.1f} GB memory (you have {query.ram_gb:.1f} GB RAM)"
                )
            elif gpu_matched and abs(hw.total_vram_gb - query.vram_gb) <= max(2.0, query.vram_gb * 0.12):
                status = "exact_match"
                reasons.append(f"Exact GPU & VRAM match ({vram_headroom:+.1f} GB headroom)")
            elif is_hybrid:
                status = "hybrid_offload"
                reasons.append(
                    f"Hybrid GPU+RAM offload ({metrics.peak_vram_gb:.1f} GB VRAM + {metrics.peak_ram_gb or 0:.0f} GB RAM)"
                )
            elif vram_headroom < 1.5:
                status = "tight"
                reasons.append(f"Tight VRAM fit ({vram_headroom:+.1f} GB headroom)")
            else:
                status = "fits_vram"
                reasons.append(f"Fits in VRAM ({vram_headroom:+.1f} GB headroom)")
        else:
            if gpu_matched:
                status = "exact_match"
                reasons.append("Matched hardware profile")
            elif is_hybrid:
                status = "hybrid_offload"
                reasons.append("Uses GPU + system RAM offload")
            else:
                status = "fits_vram"
                reasons.append(f"Peak {metrics.peak_vram_gb:.1f} GB VRAM on {hw.summary}")

    # Compute composite score (0-100)
    score = 50.0
    if status == "exact_match":
        score += 32.0
    elif status == "fits_vram":
        score += 20.0
    elif status == "hybrid_offload":
        score += 14.0
    elif status == "tight":
        score += 8.0
    else:
        score -= 45.0

    # Prefer same vendor/backend rigs (real measured numbers on same architecture)
    if plat["vendor"] and hw.gpus and hw.gpus[0].vendor == plat["vendor"]:
        score += 7.0
    if plat["backend"] and hw.backend == plat["backend"]:
        score += 5.0
    if plat["os"] and hw.os == plat["os"]:
        score += 3.0
    if target_unified is not None and hw.unified_memory == target_unified:
        score += 5.0

    if vram_headroom is not None and vram_headroom >= 0 and query.vram_gb and query.vram_gb > 0:
        util = min(1.0, metrics.peak_vram_gb / query.vram_gb)
        score += util * 6.0

    if preset.verification == "cli_verified":
        score += 6.0
        reasons.append("CLI-verified")

    if preset.confirmations > 1:
        score += min(7.0, math.log2(preset.confirmations) * 2.2)

    if metrics.sanity_passed is False:
        score -= 30.0
        reasons.append("Sanity warning")
    if metrics.environment is not None:
        if metrics.environment.host_busy:
            score -= 6.0
        if metrics.environment.power_mode == "low_power_mode":
            score -= 5.0

    score += _goal_bonus(preset, query.goal)
    score = round(max(0.0, min(100.0, score)), 1)

    return FitAssessment(
        status=status,
        score=score,
        reason=" · ".join(reasons),
        vram_headroom_gb=vram_headroom,
    )


def _effective_tok_per_watt(preset: PresetRecord) -> float:
    m = preset.metrics
    base = 0.0
    if m.tokens_per_watt is not None:
        base = m.tokens_per_watt
    elif m.power_watts and m.power_watts > 0:
        base = round(m.tg_tps / m.power_watts, 3)
    eco = preset.eco_summary.tokens_per_watt if preset.eco_summary and preset.eco_summary.tokens_per_watt else 0.0
    return max(base, eco)


def _goal_bonus(preset: PresetRecord, goal: GoalKind) -> float:
    m = preset.metrics
    if goal == "max_tg":
        return min(15.0, math.log1p(m.tg_tps) * 3.0)
    if goal == "max_pp":
        return min(15.0, math.log1p(m.pp_tps) * 2.1)
    if goal == "max_ctx":
        return min(15.0, math.log2(max(1, preset.config.ctx_size / 4096)) * 3.0)
    if goal == "max_eff":
        return min(15.0, math.log1p(_effective_tok_per_watt(preset) * 10.0) * 5.0)
    return min(
        15.0,
        math.log1p(m.tg_tps) * 1.6
        + math.log1p(m.pp_tps) * 0.7
        + math.log2(max(1, preset.config.ctx_size / 4096)) * 0.8,
    )


def matches_filters(preset: PresetRecord, query: MatchRequest) -> bool:
    """Hard filters for engine, backend, OS, model text, quant, min context, verified."""
    if query.engine and preset.config.engine != query.engine:
        return False
    if query.dataset:
        inferred_ds = preset.metrics.benchmark_dataset or (
            "llama-bench"
            if preset.attestation and preset.attestation.capture_method == "llama_bench"
            else "vllm-random"
            if preset.attestation and preset.attestation.capture_method == "vllm_bench"
            else None
        )
        obs_ds = {o.benchmark_dataset for o in preset.observations if o.benchmark_dataset}
        summary_ds = {d.dataset for d in preset.dataset_summaries}
        if inferred_ds != query.dataset and query.dataset not in obs_ds and query.dataset not in summary_ds:
            return False
    if query.capture_method:
        preset_cm = preset.attestation.capture_method if preset.attestation else None
        obs_cm = {o.capture_method for o in preset.observations if o.capture_method}
        if preset_cm != query.capture_method and query.capture_method not in obs_cm:
            return False
    if query.backend and preset.hardware.backend != query.backend:
        return False
    if query.os and preset.hardware.os != query.os:
        return False
    if query.verified_only and preset.verification != "cli_verified":
        return False
    if query.min_ctx is not None and preset.config.ctx_size < query.min_ctx:
        return False
    if query.quant and query.quant.lower() not in preset.model.quant.lower():
        return False
    if query.model_query:
        q = _normalize(query.model_query)
        build_tokens = " ".join(
            [preset.config.engine_version]
            + [b.engine_version for b in preset.build_summaries]
            + [b.build_label for b in preset.build_summaries]
        )
        haystack = _normalize(
            f"{preset.model.name} {preset.model.hf_repo} {preset.title} {' '.join(preset.tags)} {build_tokens}"
        )
        if not all(tok in haystack for tok in q.split()):
            return False
    if query.gpu_query and query.vram_gb is None:
        if not _gpu_name_matches(query.gpu_query, preset):
            return False
    return True


def sort_key_for_goal(preset: PresetRecord, fit: FitAssessment, goal: GoalKind) -> tuple:
    """Deterministic sort key (descending via negation)."""
    fit_tier = 0 if fit.status == "insufficient" else 1
    sanity_tier = 0 if preset.metrics.sanity_passed is False else 1
    if goal == "max_tg":
        return (fit_tier, sanity_tier, preset.metrics.tg_tps, fit.score, preset.confirmations)
    if goal == "max_pp":
        return (fit_tier, sanity_tier, preset.metrics.pp_tps, fit.score, preset.confirmations)
    if goal == "max_ctx":
        return (fit_tier, sanity_tier, preset.config.ctx_size, preset.metrics.tg_tps, fit.score)
    if goal == "max_eff":
        return (fit_tier, sanity_tier, _effective_tok_per_watt(preset), preset.metrics.tg_tps, fit.score)
    return (fit_tier, sanity_tier, fit.score, preset.confirmations, preset.metrics.tg_tps)


def build_recommendations(
    matched: list[MatchedPreset],
    goal: GoalKind = "balanced",
) -> RecommendationBundle:
    """Pick up to 3 trustworthy, compatible winners for a rig (excluding failed-sanity & OOM)."""
    fitting = [
        m
        for m in matched
        if m.fit.status != "insufficient" and m.preset.metrics.sanity_passed is not False
    ]
    if not fitting:
        return RecommendationBundle(total_fitting=0, picks=[])

    # Sort using the exact same unified ranking as the table
    ranked = sorted(
        fitting,
        key=lambda item: sort_key_for_goal(item.preset, item.fit, goal),
        reverse=True,
    )

    picks: list[RecommendationCard] = []
    used_ids: set[str] = set()

    def _why_text(item: MatchedPreset, focus: str) -> str:
        p = item.preset
        conf = (
            f"confirmed on {p.confirmations} setups"
            if p.confirmations > 1
            else ("CLI-verified" if p.verification == "cli_verified" else "community config")
        )
        ctx_k = f"{p.config.ctx_size // 1024}k ctx"
        kv = f" · KV {p.config.kv_cache_k}" if p.config.kv_cache_k else ""
        return f"{focus} · {p.metrics.tg_tps:.1f} tok/s · {ctx_k}{kv} · {conf}"

    # 1. Best Overall (honors the selected goal!)
    goal_labels = {
        "balanced": "Best Overall",
        "max_tg": "Best for Decode Speed",
        "max_pp": "Best for Prefill Speed",
        "max_ctx": "Best for Long Context",
        "max_eff": "Best Efficiency",
    }
    best = ranked[0]
    used_ids.add(best.preset.id)
    picks.append(
        RecommendationCard(
            category="best_overall",
            label=goal_labels.get(goal, "Best Overall"),
            why=_why_text(best, best.fit.status.replace("_", " ").title()),
            preset=best.preset,
            fit=best.fit,
            quick_command=best.quick_command or quick_command_for(best.preset),
        )
    )

    # 2. Fastest Decode — only show a second card labeled "Fastest Decode" if it is genuinely faster
    #    (or at least equal) to Best Overall; otherwise pick a strong runner-up alternative!
    faster_candidates = [
        m for m in ranked if m.preset.id not in used_ids and m.preset.metrics.tg_tps > best.preset.metrics.tg_tps
    ]
    if faster_candidates:
        fastest = max(
            faster_candidates,
            key=lambda m: (m.preset.metrics.tg_tps, m.fit.score, m.preset.confirmations),
        )
        used_ids.add(fastest.preset.id)
        picks.append(
            RecommendationCard(
                category="fastest_decode",
                label="Fastest Decode",
                why=_why_text(fastest, f"Top interactive speed ({fastest.preset.config.engine})"),
                preset=fastest.preset,
                fit=fastest.fit,
                quick_command=fastest.quick_command or quick_command_for(fastest.preset),
            )
        )

    # 3. Biggest Model & Context (preferring strictly larger model or larger context than Best Overall)
    remaining = [m for m in ranked if m.preset.id not in used_ids]
    if remaining:
        biggest = max(
            remaining,
            key=lambda m: (
                m.preset.model.params_b,
                m.preset.config.ctx_size,
                m.fit.score,
                m.preset.metrics.tg_tps,
            ),
        )
        used_ids.add(biggest.preset.id)
        picks.append(
            RecommendationCard(
                category="biggest_brain",
                label="Biggest Model & Context",
                why=_why_text(
                    biggest,
                    f"{biggest.preset.model.params_b:.0f}B {biggest.preset.model.architecture}",
                ),
                preset=biggest.preset,
                fit=biggest.fit,
                quick_command=biggest.quick_command or quick_command_for(biggest.preset),
            )
        )

    return RecommendationBundle(total_fitting=len(fitting), picks=picks)
