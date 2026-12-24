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
