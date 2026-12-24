"""Tests for the multi-stage probe suite, prompt corpus, sanity guard, and depth parsing."""

import json

from lmfind import bench, memory
from lmfind.matching import assess_fit, sort_key_for_goal
from lmfind.memory import TelemetrySampler, compute_efficiency, parse_vmmap_summary
from lmfind.prompts import build_varied_prompt, check_output_sanity
from lmfind.quality import parse_llama_perplexity_output, run_niah_probe
from lmfind.schemas import MatchRequest
from lmfind.seed import SEED_PRESETS


def test_varied_prompt_is_unique_across_trials():
    for ds in ("wikitext-2", "ruler", "random"):
        p1 = build_varied_prompt(512, trial_id="run-a", dataset=ds)
        p2 = build_varied_prompt(512, trial_id="run-b", dataset=ds)
        assert p1 != p2
        assert "run-a" in p1 and "run-b" in p2
        assert len(p1) >= 1200

    # RULER coding dataset contains Python module definitions + authoritative binding key
    ruler_prompt = build_varied_prompt(1024, trial_id="ruler-1", dataset="ruler")
    assert "RULER-" in ruler_prompt
    assert "@dataclass" in ruler_prompt

    # Random dataset sanity guard checks non-empty / UTF-8 without requiring essay prose
    ok_rand, note_rand = check_output_sanity("alpha beta gamma delta " * 30, dataset="random")
    assert ok_rand is True
    assert "random" in note_rand

    # benchmark_detected_config propagates dataset into metrics + synthesized tags
    from lmfind.attestation import synthesize_preset_metadata
    from lmfind.config_detect import parse_command_line

    det = parse_command_line("llama-server -hf unsloth/Qwen3-8B-GGUF:Q4_K_M -c 16384 -ngl 99")
    payload = bench.benchmark_detected_config(det, dataset="ruler", dry_run=True)
    assert payload.metrics.benchmark_dataset == "ruler"
    _t, notes, tags = synthesize_preset_metadata(payload)
    assert "dataset ruler" in notes
    assert "dataset-ruler" in tags


def test_output_sanity_guard_catches_degeneracy():
    ok, _ = check_output_sanity(
        "Prefill is compute-bound while autoregressive decode streams weights and KV caches "
        "over memory bandwidth. Quantizing KV caches to q8_0 cuts VRAM usage in half."
    )
    assert ok is True

    ok_short, _ = check_output_sanity("hi")
    assert ok_short is False

    ok_corrupt, _ = check_output_sanity("\ufffd" * 30 + "broken")
    assert ok_corrupt is False

    ok_loop, reason = check_output_sanity("the memory bandwidth limit " * 25)
    assert ok_loop is False
    assert "Repetition loop" in reason


def test_context_checkpoints_by_profile():
    assert bench.context_checkpoints_for(16384, 128, "quick") == [4096]
    assert bench.context_checkpoints_for(16384, 128, "full") == [4096, 8192, 15360]
    assert bench.context_checkpoints_for(32768, 128, "full") == [4096, 8192, 16384, 31744]
    # 128k context models must cap automatic full sweep at 32k (not 130k!)
    assert bench.context_checkpoints_for(131072, 256, "full") == [4096, 8192, 16384, 32768]
    assert bench.context_checkpoints_for(2048, 128, "quick") == []


def test_parse_llama_bench_json_with_depths_and_stddev():
    sample = json.dumps(
        [
            {"n_prompt": 512, "n_gen": 0, "n_depth": 0, "avg_ts": 1500.0, "stddev_ts": 12.5, "build_number": 5420, "build_commit": "abcdef1"},
            {"n_prompt": 0, "n_gen": 128, "n_depth": 0, "avg_ts": 85.0, "stddev_ts": 1.2, "build_number": 5420, "build_commit": "abcdef1"},
            {"n_prompt": 512, "n_gen": 0, "n_depth": 4096, "avg_ts": 1320.0, "stddev_ts": 15.0},
            {"n_prompt": 0, "n_gen": 128, "n_depth": 4096, "avg_ts": 74.5, "stddev_ts": 0.9},
        ]
    )
    parsed = bench.parse_llama_bench_json(sample)
    assert parsed["pp_tps"] == 1500.0
    assert parsed["pp_tps_std"] == 12.5
    assert parsed["tg_tps"] == 85.0
    assert parsed["tg_tps_std"] == 1.2
    curve = parsed["context_curve"]
    assert len(curve) == 2
    assert curve[0].ctx_tokens == 0 and curve[1].ctx_tokens == 4096
    assert curve[1].tg_tps == 74.5


def test_probe_live_server_suite_runs_warmup_trials_context_and_concurrency(monkeypatch):
    calls: list[tuple[int, str]] = []

    def fake_request(server_url, engine, model_id, target_prompt_tokens, gen_tokens, trial_id, is_ollama, dataset="wikitext-2"):
        calls.append((target_prompt_tokens, trial_id))
        decay = 1.0 if target_prompt_tokens <= 512 else 0.8
        jitter = 2.0 if trial_id == "base-2" else 0.0
        return {
            "pp_tps": round(200.0 * decay + jitter, 2),
            "tg_tps": round(20.0 * decay + jitter * 0.1, 2),
            "ttft_ms": round(400.0 / decay, 1),
            "tpot_ms": round(50.0 / decay, 2),
            "itl_ms": [48.0, 50.0, 52.0, 61.5],
            "prompt_tokens": target_prompt_tokens,
            "gen_tokens": gen_tokens,
            "text": (
                "Memory bandwidth limits autoregressive token generation while prefill scales "
                "with matrix compute throughput and Flash Attention reduces SRAM transfers."
            ),
        }

    monkeypatch.setattr(bench, "_is_ollama_endpoint", lambda _base: False)
    monkeypatch.setattr(bench, "_run_single_live_request", fake_request)
    monkeypatch.setattr(
        bench,
        "_run_llama_cached_depth_probe",
        lambda base, target_depth, turn_tokens, gen_tokens, trial_id, dataset="wikitext-2": fake_request(
            base, "llama.cpp", "m", target_depth, gen_tokens, trial_id, False, dataset
        ),
    )
    monkeypatch.setattr(
        memory, "measure_server_memory", lambda pid, unified_memory, use_vmmap=True: (6.4, 6.4, "macos-vmmap")
    )
    monkeypatch.setattr(memory, "measure_power_watts", lambda: (28.0, "nvidia-smi"))
    monkeypatch.setattr(TelemetrySampler, "sample_idle_baseline", lambda self, duration_s=1.0: setattr(self, "idle_power_watts", 8.0) or 8.0)

    suite = bench.probe_live_server_suite(
        server_url="http://127.0.0.1:8080",
        engine="llama.cpp",
        model_id="unsloth/Qwen3-8B-GGUF",
        ctx_size=16384,
        pid=1234,
        unified_memory=True,
        profile="quick",
        trials=3,
        concurrency=2,
    )

    # 1 warmup + 3 baseline + 1 cached-depth (4k) + 2 concurrent = 7 calls
    assert len(calls) == 7
    assert calls[0][1] == "warmup"
    assert suite["pp_tps"] == 200.0
    assert suite["tg_tps"] == 20.0
    assert suite["pp_tps_std"] > 0
    assert suite["pp_tps_iqr"] >= 0
    assert suite["memory_source"] == "macos-vmmap"
    assert suite["peak_vram_gb"] == 6.4
    assert suite["delta_power_watts"] == 20.0
    assert suite["sanity_passed"] is True
    assert suite["tpot_ms"] == 50.0
    assert suite["itl_p50_ms"] == 51.0
    assert suite["itl_p95_ms"] == 61.5
    assert suite["aggregate_tg_tps"] > 0
    assert len(suite["context_curve"]) == 2
    assert suite["context_curve"][1].ctx_tokens == 4096


def test_parse_vllm_bench_json():
    raw = json.dumps(
        {
            "completed": 16,
            "max_concurrency": 4,
            "total_input_tokens": 16384,
            "total_output_tokens": 2048,
            "output_throughput": 248.6,
            "total_token_throughput": 2190.4,
            "median_ttft_ms": 185.0,
            "p95_ttft_ms": 240.5,
            "median_tpot_ms": 15.8,
            "median_itl_ms": 15.2,
            "p95_itl_ms": 22.4,
        }
    )
    parsed = bench.parse_vllm_bench_json(raw)
    assert parsed["ttft_ms"] == 185.0
    assert parsed["ttft_p95_ms"] == 240.5
    assert parsed["tpot_ms"] == 15.8
    assert parsed["itl_p50_ms"] == 15.2
    assert parsed["itl_p95_ms"] == 22.4
    assert parsed["tg_tps"] == round(1000.0 / 15.8, 2)
    assert parsed["aggregate_tg_tps"] == 248.6
    assert parsed["concurrency"] == 4


def test_parse_llama_perplexity_and_kld():
    sample_out = (
        "perplexity: calculating perplexity over 32 chunks\n"
        "Final estimate: PPL = 6.4215 +/- 0.0381\n"
        "Mean KLD: 0.01428 +/- 0.00041\n"
    )
    parsed = parse_llama_perplexity_output(sample_out)
    assert parsed["perplexity"] == 6.4215
    assert parsed["perplexity_std"] == 0.0381
    assert parsed["kl_divergence"] == 0.01428


def test_niah_probe_and_efficiency_ranking():
    def echo_passkey(prompt: str, _max_tokens: int) -> str:
        import re

        m = re.search(r"verification passkey is (\d{6})", prompt)
        return m.group(1) if m else "000000"

    res = run_niah_probe(echo_passkey, ctx_size=16384, target_ctx=4096)
    assert res["niah_recall"] == 1.0
    assert res["niah_ctx_tokens"] == 4096
    assert res["hits"] == 3

    tpw, jpt = compute_efficiency(50.0, 44.0)
    assert tpw == 1.136
    assert jpt == 0.88

    req = MatchRequest(goal="max_eff")
    ranked = sorted(
        [(p, assess_fit(p, req)) for p in SEED_PRESETS],
        key=lambda pair: sort_key_for_goal(pair[0], pair[1], "max_eff"),
        reverse=True,
    )
    # Highest tok/s/W preset in seed data should be low-power Apple Silicon (~1+ tok/s/W)
    top = ranked[0][0]
    assert top.metrics.power_watts is not None
    assert (top.metrics.tg_tps / top.metrics.power_watts) > 0.9


def test_parse_vmmap_summary_accounts_for_mmap_weights():
    sample_active = (
        "Physical footprint:         2.1G\n"
        "Physical footprint (peak):  2.4G\n"
        "mapped file                        4.9G     4.7G       0K       0K\n"
        "TOTAL                             10.3G     6.8G\n"
    )
    parsed_active = parse_vmmap_summary(sample_active)
    assert parsed_active["physical_footprint_peak_gb"] == 2.4
    assert parsed_active["mapped_file_resident_gb"] == 4.7
    assert parsed_active["total_unified_gb"] == 7.1

    sample_idle = (
        "Physical footprint:         3.7G\n"
        "Physical footprint (peak):  3.7G\n"
        "mapped file                        4.9G      32K       0K       0K\n"
    )
    parsed_idle = parse_vmmap_summary(sample_idle)
    assert parsed_idle["total_unified_gb"] >= 6.0


def test_iqr_calculation():
    # Inclusive quartiles on [10.0, 11.0, 11.2, 11.4, 50.0] -> Q1=11.0, Q3=11.4, IQR=0.4 (immune to 50.0 outlier)
    assert bench._iqr([10.0, 11.0, 11.2, 11.4, 50.0]) == 0.4
    assert bench._iqr([12.0]) == 0.0
