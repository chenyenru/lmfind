"""Tests for hardware compatibility gating, fit classification, and recommendations."""

from lmfind.exporters import quick_command_for
from lmfind.matching import assess_fit, build_recommendations, matches_filters, sort_key_for_goal
from lmfind.schemas import MatchedPreset, MatchRequest
from lmfind.seed import SEED_PRESETS


def _by_id(preset_id: str):
    return next(p for p in SEED_PRESETS if p.id == preset_id)


def test_exact_match_and_oom_detection():
    rtx3090_preset = _by_id("lmf-3090q30")
    req_exact = MatchRequest(gpu_query="RTX 3090", vram_gb=24, ram_gb=64)
    fit_exact = assess_fit(rtx3090_preset, req_exact)
    assert fit_exact.status == "exact_match"
    assert fit_exact.vram_headroom_gb is not None and fit_exact.vram_headroom_gb > 0
    assert fit_exact.score >= 80

    # Slightly negative VRAM headroom must always be insufficient (never hybrid_offload)
    fit_neg = assess_fit(rtx3090_preset, MatchRequest(gpu_query="RTX 3090", vram_gb=21.0, ram_gb=64))
    assert fit_neg.status == "insufficient"

    req_small = MatchRequest(vram_gb=8, ram_gb=16)
    fit_oom = assess_fit(rtx3090_preset, req_small)
    assert fit_oom.status == "insufficient"
    assert fit_oom.score < 40


def test_hybrid_offload_and_ram_only_constraint():
    moe_offload = _by_id("lmf-3090d235")
    fit_enough = assess_fit(moe_offload, MatchRequest(vram_gb=24, ram_gb=128))
    assert fit_enough.status == "hybrid_offload"

    fit_low_ram = assess_fit(moe_offload, MatchRequest(vram_gb=24, ram_gb=32))
    assert fit_low_ram.status == "insufficient"

    # RAM-only constraint without vram_gb must still reject presets exceeding RAM
    fit_ram_only = assess_fit(moe_offload, MatchRequest(ram_gb=4))
    assert fit_ram_only.status == "insufficient"


def test_cross_platform_hard_gating_for_rtx3090_and_m4_pro():
    # RTX 3090 must never get Apple MLX or native FP8 vLLM
    req_3090 = MatchRequest(gpu_query="RTX 3090", vram_gb=24, ram_gb=64)
    mlx_preset = _by_id("lmf-m4maxmlx")
    fp8_preset = _by_id("lmf-4090vllm14")
    assert assess_fit(mlx_preset, req_3090).status == "insufficient"
    assert assess_fit(fp8_preset, req_3090).status == "insufficient"

    # Apple M4 Pro must never get CUDA vLLM
    req_m4 = MatchRequest(gpu_query="M4 Pro", vram_gb=38, ram_gb=48, os="macos", backend="metal", unified_memory=True)
    vllm_5090 = _by_id("lmf-5090vllm")
    assert assess_fit(vllm_5090, req_m4).status == "insufficient"

    matched = [
        MatchedPreset(preset=p, fit=assess_fit(p, req_3090), quick_command=quick_command_for(p))
        for p in SEED_PRESETS
        if matches_filters(p, req_3090)
    ]
    bundle = build_recommendations(matched, goal="balanced")
    assert all(c.preset.config.engine != "mlx" for c in bundle.picks)
    # Fastest Decode card (if emitted) must never be slower than Best Overall
    best = next(c for c in bundle.picks if c.category == "best_overall")
    fastest = next((c for c in bundle.picks if c.category == "fastest_decode"), None)
    if fastest is not None:
        assert fastest.preset.metrics.tg_tps > best.preset.metrics.tg_tps


def test_failed_sanity_excluded_from_recommendations():
    bad = _by_id("lmf-3090q30").model_copy(deep=True)
    bad.metrics.sanity_passed = False
    req = MatchRequest(gpu_query="RTX 3090", vram_gb=24, ram_gb=64)
    item = MatchedPreset(preset=bad, fit=assess_fit(bad, req), quick_command=quick_command_for(bad))
    bundle = build_recommendations([item])
    assert bundle.total_fitting == 0
    assert bundle.picks == []


def test_goal_ranking_prefers_fast_tg():
    req = MatchRequest(vram_gb=32, ram_gb=96, goal="max_tg")
    candidates = [p for p in SEED_PRESETS if matches_filters(p, req)]
    scored = [(p, assess_fit(p, req)) for p in candidates]
    scored.sort(key=lambda pair: sort_key_for_goal(pair[0], pair[1], "max_tg"), reverse=True)
    assert scored[0][1].status != "insufficient"
    assert scored[0][0].metrics.tg_tps >= 120.0


def test_cpu_only_matching_hybrid_fingerprinting_and_ngl0():
    from lmfind.attestation import compute_config_fingerprint
    from lmfind.bench import benchmark_detected_config
    from lmfind.config_detect import parse_command_line
    from lmfind.hardware import detect_hardware
    from lmfind.schemas import BenchmarkMetrics, EngineConfig, GPUDevice, HardwareProfile, ModelSpec, PresetRecord

    # 1. Local hardware detection populates CPU topology
    local_hw = detect_hardware()
    assert local_hw.cpu_cores is not None and local_hw.cpu_cores >= 1
    assert local_hw.cpu_threads is not None and local_hw.cpu_threads >= 1

    # 2. CPU-only preset matching against RAM (must NOT be mislabeled TIGHT when vram=0)
    cpu_preset = PresetRecord(
        id="lmf-epyc-test",
        slug="epyc-qwen3-30b-a3b",
        title="CPU Only (EPYC 9654) · Qwen3-30B-A3B Q4_K_M @ 32k",
        author="dureduck",
        hardware=HardwareProfile(
            summary="CPU Only (AMD EPYC 9654 96c · AVX-512) + 256 GB RAM",
            gpus=[],
            unified_memory=False,
            total_vram_gb=0.0,
            system_ram_gb=256.0,
            cpu="AMD EPYC 9654",
            cpu_cores=96,
            cpu_threads=192,
            cpu_simd=["AVX-512", "AVX2"],
            os="linux",
            backend="cpu",
        ),
        model=ModelSpec(
            name="Qwen3-30B-A3B",
            hf_repo="unsloth/Qwen3-30B-A3B-GGUF",
            params_b=30.5,
            active_params_b=3.3,
            architecture="moe",
            quant="Q4_K_M",
            file_size_gb=18.5,
        ),
        config=EngineConfig(engine="llama.cpp", engine_version="b5690", ctx_size=32768, gpu_layers=0, threads=64),
        metrics=BenchmarkMetrics(pp_tps=260.0, tg_tps=38.5, peak_vram_gb=0.0, peak_ram_gb=22.4),
    )

    cpu_64g = MatchRequest(vram_gb=0, ram_gb=64, backend="cpu")
    fit_cpu = assess_fit(cpu_preset, cpu_64g)
    assert fit_cpu.status == "fits_vram"
    assert "system RAM" in fit_cpu.reason

    # Exact CPU search matches EPYC and SIMD
    epyc_req = MatchRequest(gpu_query="EPYC", vram_gb=0, ram_gb=128, backend="cpu")
    assert assess_fit(cpu_preset, epyc_req).status == "exact_match"

    # Insufficient RAM marks CPU preset OOM
    small_ram = MatchRequest(vram_gb=0, ram_gb=16, backend="cpu")
    assert assess_fit(cpu_preset, small_ram).status == "insufficient"

    # CPU-only target gates out GPU-resident CUDA/vLLM/MLX presets
    rtx3090 = next(p for p in SEED_PRESETS if p.id == "lmf-3090q30")
    assert assess_fit(rtx3090, cpu_64g).status == "insufficient"

    # 3. Hybrid offload (-ot) separates different CPUs in config_fingerprint, while pure-GPU merges them
    hw_ryzen = HardwareProfile(
        summary="1x RTX 3090 (24 GB VRAM) + 128 GB DDR5",
        gpus=[GPUDevice(name="NVIDIA GeForce RTX 3090", vendor="nvidia", vram_gb=24, count=1)],
        total_vram_gb=24,
        system_ram_gb=128,
        cpu="AMD Ryzen 5 5600X",
        os="linux",
        backend="cuda",
    )
    hw_epyc = hw_ryzen.model_copy(update={"cpu": "AMD EPYC 9654"})
    pure_gpu_cfg = EngineConfig(engine="llama.cpp", engine_version="b5690", ctx_size=32768, gpu_layers=99)
    hybrid_cfg = EngineConfig(
        engine="llama.cpp",
        engine_version="b5690",
        ctx_size=32768,
        gpu_layers=99,
        override_tensors=[".ffn_.*_exps.=CPU"],
    )
    assert compute_config_fingerprint(hw_ryzen, cpu_preset.model, pure_gpu_cfg) == compute_config_fingerprint(
        hw_epyc, cpu_preset.model, pure_gpu_cfg
    )
    assert compute_config_fingerprint(hw_ryzen, cpu_preset.model, hybrid_cfg) != compute_config_fingerprint(
        hw_epyc, cpu_preset.model, hybrid_cfg
    )

    # 4. Explicit `-ngl 0` forces CPU-only backend & peak_ram_gb reporting even on GPU hosts
    detected_ngl0 = parse_command_line(
        "llama-server -hf unsloth/Qwen3-8B-GGUF:Q4_K_M -c 8192 -ngl 0 -t 8"
    )
    payload_ngl0 = benchmark_detected_config(detected_ngl0, dry_run=True)
    assert payload_ngl0.hardware.backend == "cpu"
    assert payload_ngl0.hardware.gpus == []
    assert payload_ngl0.metrics.peak_vram_gb == 0.0
    assert (payload_ngl0.metrics.peak_ram_gb or 0.0) > 0.0
