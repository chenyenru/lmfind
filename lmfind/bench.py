"""Client-side multi-stage benchmarking & attested payload capture.

Supports:
- Comprehensive live server probes (`quick` and `full` profiles): warmup, multi-trial
  median + std dev, non-repetitive calibrated prompts, filled-context scaling sweep,
  optional concurrency throughput, output coherence sanity check, and live process/GPU
  memory telemetry.
- Offline `llama-bench -o json` runner with multi-repetition stats and `-d` context sweeps.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import subprocess
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Callable
from urllib.parse import urlparse

import httpx

from lmfind.attestation import build_client_attestation
from lmfind.config_detect import (
    DetectedConfig,
    enrich_from_live_server,
    parse_command_line,
    parse_llama_ini,
)
from lmfind.gguf import read_gguf_metadata
from lmfind.hardware import detect_hardware
from lmfind.memory import (
    TelemetrySampler,
    capture_environment_state,
    compute_efficiency,
    measure_power_watts,
    measure_server_memory,
)
from lmfind.prompts import (
    build_varied_prompt,
    calibrate_prompt_for_llama_server,
    check_output_sanity,
)
from lmfind.quality import run_llama_perplexity, run_niah_probe
from lmfind.schemas import (
    BenchmarkDatasetKind,
    BenchmarkMetrics,
    CaptureMethodKind,
    ContextPoint,
    EngineConfig,
    LiveDatasetKind,
    ModelSpec,
    PresetCreate,
    ProbeProfileKind,
)

ProgressFn = Callable[[str], None]


def context_checkpoints_for(
    ctx_size: int,
    gen_tokens: int,
    profile: ProbeProfileKind,
) -> list[int]:
    """Return filled-context checkpoints (in tokens), capped at 32k so 128k models stay fast."""
    safe_max = min(32768, ctx_size - gen_tokens - 256)
    if safe_max < 2048:
        return []
    if profile == "quick":
        return [min(4096, (safe_max // 1024) * 1024)]
    milestones = [c for c in (4096, 8192, 16384, 32768) if c <= safe_max]
    rounded_max = (safe_max // 1024) * 1024
    if rounded_max >= 2048 and (not milestones or rounded_max >= milestones[-1] * 1.4):
        milestones.append(rounded_max)
    return milestones


def parse_llama_bench_json(raw_json: str) -> dict[str, object]:
    """Parse stdout from `llama-bench -o json` (including multi-depth `-d` context sweeps)."""
    rows = json.loads(raw_json)
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected non-empty JSON array from llama-bench")

    pp_tps = 0.0
    tg_tps = 0.0
    pp_std: float | None = None
    tg_std: float | None = None
    prompt_tokens = 512
    gen_tokens = 128
    build_commit = "unknown"
    build_number = ""
    model_size_gb = 0.0
    model_params_b = 0.0
    model_type = ""
    by_depth: dict[int, dict[str, float]] = {}

    for row in rows:
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        n_depth = int(row.get("n_depth", 0))
        avg_ts = float(row.get("avg_ts", 0.0))
        std_ts = float(row.get("stddev_ts", 0.0)) if row.get("stddev_ts") is not None else None

        slot = by_depth.setdefault(n_depth, {"pp": 0.0, "tg": 0.0})
        if n_prompt > 0 and n_gen == 0:
            slot["pp"] = round(avg_ts, 2)
            if n_depth == 0:
                pp_tps = round(avg_ts, 2)
                pp_std = round(std_ts, 2) if std_ts is not None else None
                prompt_tokens = n_prompt
        elif n_gen > 0 and n_prompt == 0:
            slot["tg"] = round(avg_ts, 2)
            if n_depth == 0:
                tg_tps = round(avg_ts, 2)
                tg_std = round(std_ts, 2) if std_ts is not None else None
                gen_tokens = n_gen

        if row.get("build_commit"):
            build_commit = str(row["build_commit"])[:7]
        if row.get("build_number"):
            build_number = f"b{row['build_number']}"
        if row.get("model_size"):
            model_size_gb = round(float(row["model_size"]) / (1024**3), 2)
        if row.get("model_n_params"):
            model_params_b = round(float(row["model_n_params"]) / 1e9, 2)
        if row.get("model_type"):
            model_type = str(row["model_type"])

    curve = [
        ContextPoint(ctx_tokens=depth, pp_tps=vals["pp"] or pp_tps, tg_tps=vals["tg"] or tg_tps)
        for depth, vals in sorted(by_depth.items())
        if vals["pp"] > 0 or vals["tg"] > 0
    ]
    version = f"{build_number} ({build_commit})".strip() if build_number else build_commit
    return {
        "pp_tps": pp_tps,
        "tg_tps": tg_tps,
        "pp_tps_std": pp_std,
        "tg_tps_std": tg_std,
        "prompt_tokens": prompt_tokens,
        "gen_tokens": gen_tokens,
        "engine_version": version,
        "file_size_gb": model_size_gb,
        "params_b": model_params_b,
        "model_type": model_type,
        "context_curve": curve,
    }


def parse_vllm_bench_json(raw_json: str) -> dict[str, object]:
    """Parse JSON saved by `vllm bench serve --save-result` into normalized lmfind metrics."""
    data = json.loads(raw_json)
    if not isinstance(data, dict):
        raise ValueError("Expected JSON object from vllm bench serve")

    median_ttft = float(data.get("median_ttft_ms") or data.get("mean_ttft_ms") or 0.0)
    p95_ttft = float(data.get("p95_ttft_ms") or data.get("p99_ttft_ms") or median_ttft)
    median_tpot = float(data.get("median_tpot_ms") or data.get("mean_tpot_ms") or 0.0)
    median_itl = float(data.get("median_itl_ms") or data.get("mean_itl_ms") or median_tpot)
    p95_itl = float(data.get("p95_itl_ms") or data.get("p99_itl_ms") or median_itl)

    output_throughput = float(data.get("output_throughput") or 0.0)
    total_throughput = float(data.get("total_token_throughput") or 0.0)
    num_prompts = int(data.get("completed") or data.get("num_prompts") or 1)
    total_input = int(data.get("total_input_tokens") or 0)
    total_output = int(data.get("total_output_tokens") or 0)
    avg_in = max(1, round(total_input / max(num_prompts, 1))) if total_input else 512
    avg_out = max(1, round(total_output / max(num_prompts, 1))) if total_output else 128

    per_user_tg = round(1000.0 / median_tpot, 2) if median_tpot > 0 else round(output_throughput, 2)
    pp_tps = (
        round(avg_in / (median_ttft / 1000.0), 2)
        if median_ttft > 0
        else round(max(total_throughput - output_throughput, 0.0), 2)
    )
    concurrency = int(data.get("max_concurrency") or 1)

    return {
        "pp_tps": pp_tps,
        "tg_tps": per_user_tg,
        "ttft_ms": round(median_ttft, 1),
        "ttft_p95_ms": round(p95_ttft, 1),
        "tpot_ms": round(median_tpot, 2) if median_tpot > 0 else None,
        "itl_p50_ms": round(median_itl, 2) if median_itl > 0 else None,
        "itl_p95_ms": round(p95_itl, 2) if p95_itl > 0 else None,
        "aggregate_tg_tps": round(output_throughput, 2) if concurrency > 1 and output_throughput > 0 else None,
        "prompt_tokens": avg_in,
        "gen_tokens": avg_out,
        "concurrency": concurrency,
    }


def run_vllm_bench_serve(
    server_url: str,
    model_id: str,
    prompt_tokens: int = 512,
    gen_tokens: int = 128,
    num_prompts: int = 16,
    concurrency: int = 4,
) -> dict[str, object]:
    """Run official `vllm bench serve --save-result` against a live vLLM server."""
    vllm_bin = shutil.which("vllm")
    if not vllm_bin:
        raise FileNotFoundError("`vllm` CLI not found in PATH.")

    parsed = urlparse(server_url)
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or 8000

    with tempfile.TemporaryDirectory(prefix="lmfind-vllm-") as tmp_dir:
        out_name = "vllm_bench_result.json"
        cmd = [
            vllm_bin,
            "bench",
            "serve",
            "--backend",
            "openai",
            "--host",
            host,
            "--port",
            str(port),
            "--model",
            model_id,
            "--dataset-name",
            "random",
            "--random-input-len",
            str(prompt_tokens),
            "--random-output-len",
            str(gen_tokens),
            "--max-concurrency",
            str(max(1, concurrency)),
            "--num-prompts",
            str(max(concurrency, num_prompts)),
            "--percentile-metrics",
            "ttft,tpot,itl,e2el",
            "--metric-percentiles",
            "50,95,99",
            "--save-result",
            "--result-dir",
            tmp_dir,
            "--result-filename",
            out_name,
        ]
        subprocess.check_call(cmd)
        result_path = Path(tmp_dir) / out_name
        return parse_vllm_bench_json(result_path.read_text(encoding="utf-8"))


def _is_ollama_endpoint(base: str) -> bool:
    try:
        r_ps = httpx.get(f"{base}/api/ps", timeout=1.5)
        return r_ps.status_code == 200 and "models" in r_ps.json()
    except Exception:
        return False


def _run_single_live_request(
    server_url: str,
    engine: str,
    model_id: str,
    target_prompt_tokens: int,
    gen_tokens: int,
    trial_id: str,
    is_ollama: bool,
    dataset: LiveDatasetKind = "wikitext-2",
) -> dict[str, object]:
    """Execute one calibrated non-cached generation request and return timings + output text."""
    base = server_url.rstrip("/")

    if engine == "llama.cpp" and not is_ollama:
        prompt, _ = calibrate_prompt_for_llama_server(
            base, target_prompt_tokens, trial_id=trial_id, dataset=dataset
        )
        t0 = time.perf_counter()
        token_times: list[float] = []
        text_parts: list[str] = []
        timings: dict[str, object] = {}

        body: dict[str, object] = {
            "prompt": prompt,
            "n_predict": gen_tokens,
            "temperature": 0.0,
            "cache_prompt": False,
            "stream": True,
        }
        if dataset in ("wikitext-2", "random"):
            body["ignore_eos"] = True

        with httpx.stream(
            "POST",
            f"{base}/completion",
            json=body,
            timeout=180.0,
        ) as stream:
            stream.raise_for_status()
            ctype = stream.headers.get("content-type", "")
            if "application/json" in ctype:
                data = json.loads(stream.read().decode("utf-8"))
                timings = data.get("timings", {}) or {}
                text_parts.append(str(data.get("content") or ""))
            else:
                for line in stream.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    payload_str = line[5:].strip()
                    if not payload_str or payload_str == "[DONE]":
                        continue
                    try:
                        evt = json.loads(payload_str)
                    except Exception:
                        continue
                    piece = evt.get("content") or ""
                    if piece:
                        token_times.append(time.perf_counter())
                        text_parts.append(str(piece))
                    if isinstance(evt.get("timings"), dict):
                        timings = evt["timings"]
                    if evt.get("stop") is True:
                        break

        t_end = time.perf_counter()
        n_prompt = int(timings.get("prompt_n") or target_prompt_tokens)
        n_gen = int(timings.get("predicted_n") or max(len(token_times), 1))
        prompt_ms = (
            float(timings["prompt_ms"])
            if timings.get("prompt_ms")
            else ((token_times[0] - t0) * 1000.0 if token_times else (t_end - t0) * 1000.0)
        )
        pp_tps = (
            float(timings["prompt_per_second"])
            if timings.get("prompt_per_second")
            else (n_prompt / max(prompt_ms / 1000.0, 0.001))
        )
        tg_tps = (
            float(timings["predicted_per_second"])
            if timings.get("predicted_per_second")
            else (n_gen / max((t_end - (token_times[0] if token_times else t0)), 0.001))
        )
        itl_samples = [
            round((token_times[i] - token_times[i - 1]) * 1000.0, 2)
            for i in range(1, len(token_times))
        ]
        tpot_ms = round(1000.0 / max(tg_tps, 0.001), 2)
        return {
            "pp_tps": round(pp_tps, 2),
            "tg_tps": round(tg_tps, 2),
            "ttft_ms": round(prompt_ms, 1),
            "tpot_ms": tpot_ms,
            "itl_ms": itl_samples,
            "prompt_tokens": n_prompt,
            "gen_tokens": n_gen,
            "text": "".join(text_parts),
        }

    prompt = build_varied_prompt(target_prompt_tokens, trial_id=trial_id, dataset=dataset)

    if is_ollama:
        ollama_model = model_id.removeprefix("ollama/")
        resp = httpx.post(
            f"{base}/api/generate",
            json={
                "model": ollama_model,
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": gen_tokens, "temperature": 0.0},
            },
            timeout=180.0,
        )
        resp.raise_for_status()
        data = resp.json()
        pe_count = int(data.get("prompt_eval_count") or target_prompt_tokens)
        pe_dur_s = max(float(data.get("prompt_eval_duration") or 1) / 1e9, 0.001)
        ev_count = int(data.get("eval_count") or gen_tokens)
        ev_dur_s = max(float(data.get("eval_duration") or 1) / 1e9, 0.001)
        tg_tps = round(ev_count / ev_dur_s, 2)
        return {
            "pp_tps": round(pe_count / pe_dur_s, 2),
            "tg_tps": tg_tps,
            "ttft_ms": round(pe_dur_s * 1000.0, 1),
            "tpot_ms": round(1000.0 / max(tg_tps, 0.001), 2),
            "itl_ms": [],
            "prompt_tokens": pe_count,
            "gen_tokens": ev_count,
            "text": str(data.get("response") or ""),
        }

    # OpenAI-compatible streaming probe (vLLM / MLX / LM Studio) with include_usage
    t0 = time.perf_counter()
    token_times: list[float] = []
    chunks = 0
    text_parts: list[str] = []
    usage_prompt: int | None = None
    usage_completion: int | None = None

    with httpx.stream(
        "POST",
        f"{base}/v1/chat/completions",
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": gen_tokens,
            "temperature": 0.0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
        timeout=180.0,
    ) as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            if not line.startswith("data:") or line.strip() == "data: [DONE]":
                continue
            payload_str = line[5:].strip()
            try:
                evt = json.loads(payload_str)
            except Exception:
                continue
            usage = evt.get("usage")
            if isinstance(usage, dict):
                if usage.get("prompt_tokens"):
                    usage_prompt = int(usage["prompt_tokens"])
                if usage.get("completion_tokens"):
                    usage_completion = int(usage["completion_tokens"])
            choices = evt.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                content = delta.get("content") or delta.get("reasoning_content") or ""
                if content:
                    token_times.append(time.perf_counter())
                    chunks += 1
                    text_parts.append(content)
    t_end = time.perf_counter()

    n_prompt = usage_prompt or target_prompt_tokens
    n_gen = usage_completion if usage_completion is not None else chunks
    if n_gen <= 0:
        raise RuntimeError(
            f"Live server at {base} returned 0 generated tokens; refusing to record an invalid benchmark."
        )
    first_token_at = token_times[0] if token_times else t_end
    ttft_s = max(first_token_at - t0, 0.001)
    decode_s = max(t_end - first_token_at, 0.001)
    tg_tps = round(n_gen / decode_s, 2)
    tpot_ms = round((decode_s * 1000.0) / max(n_gen - 1, 1), 2)
    itl_samples = [
        round((token_times[i] - token_times[i - 1]) * 1000.0, 2)
        for i in range(1, len(token_times))
    ]
    return {
        "pp_tps": round(n_prompt / ttft_s, 2),
        "tg_tps": tg_tps,
        "ttft_ms": round(ttft_s * 1000.0, 1),
        "tpot_ms": tpot_ms,
        "itl_ms": itl_samples,
        "prompt_tokens": n_prompt,
        "gen_tokens": n_gen,
        "text": "".join(text_parts),
    }


def _p95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, int(round(0.95 * (len(ordered) - 1)))))
    return round(ordered[idx], 1)


def _iqr(values: list[float]) -> float:
    """Outlier-resistant interquartile range (Q3 - Q1) using inclusive quartiles."""
    if len(values) < 2:
        return 0.0
    q1, _q2, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return round(q3 - q1, 2)


def _run_llama_cached_depth_probe(
    base: str,
    target_depth: int,
    turn_tokens: int,
    gen_tokens: int,
    trial_id: str,
    dataset: LiveDatasetKind = "wikitext-2",
) -> dict[str, object]:
    """Populate KV cache to `target_depth` once, then time an incremental `turn_tokens` + decode.

    Matches real multi-turn chat/coding latency and `llama-bench -d <depth>`.
    """
    prefix, _ = calibrate_prompt_for_llama_server(
        base, target_depth, trial_id=f"{trial_id}-pfx", dataset=dataset
    )
    # Step A: prime KV cache with prefix (pinned to id_slot=0 for multi-slot llama-server)
    prime_resp = httpx.post(
        f"{base}/completion",
        json={
            "prompt": prefix,
            "n_predict": 1,
            "temperature": 0.0,
            "cache_prompt": True,
            "id_slot": 0,
            "stream": False,
        },
        timeout=240.0,
    )
    prime_resp.raise_for_status()

    # Step B: append fresh incremental turn reusing cached KV prefix in slot 0
    turn = build_varied_prompt(turn_tokens, trial_id=f"{trial_id}-turn", dataset=dataset)
    full_prompt = f"{prefix}\n\n[Follow-up Turn {trial_id}]\n{turn}"

    t0 = time.perf_counter()
    token_times: list[float] = []
    timings: dict[str, object] = {}
    turn_body: dict[str, object] = {
        "prompt": full_prompt,
        "n_predict": gen_tokens,
        "temperature": 0.0,
        "cache_prompt": True,
        "id_slot": 0,
        "stream": True,
    }
    if dataset in ("wikitext-2", "random"):
        turn_body["ignore_eos"] = True
    with httpx.stream(
        "POST",
        f"{base}/completion",
        json=turn_body,
        timeout=240.0,
    ) as stream:
        stream.raise_for_status()
        for line in stream.iter_lines():
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if not payload_str or payload_str == "[DONE]":
                continue
            try:
                evt = json.loads(payload_str)
            except Exception:
                continue
            if evt.get("content"):
                token_times.append(time.perf_counter())
            if isinstance(evt.get("timings"), dict):
                timings = evt["timings"]
            if evt.get("stop") is True:
                break
    t_end = time.perf_counter()
    n_prompt = int(timings.get("prompt_n") or turn_tokens)
    n_gen = int(timings.get("predicted_n") or max(len(token_times), 1))
    prompt_ms = (
        float(timings["prompt_ms"])
        if timings.get("prompt_ms")
        else ((token_times[0] - t0) * 1000.0 if token_times else (t_end - t0) * 1000.0)
    )
    pp_tps = (
        float(timings["prompt_per_second"])
        if timings.get("prompt_per_second")
        else (n_prompt / max(prompt_ms / 1000.0, 0.001))
    )
    tg_tps = (
        float(timings["predicted_per_second"])
        if timings.get("predicted_per_second")
        else (n_gen / max((t_end - (token_times[0] if token_times else t0)), 0.001))
    )
    return {
        "pp_tps": round(pp_tps, 2),
        "tg_tps": round(tg_tps, 2),
        "ttft_ms": round(prompt_ms, 1),
        "prompt_tokens": n_prompt,
        "gen_tokens": n_gen,
    }


def _ask_live_text(
    server_url: str,
    engine: str,
    model_id: str,
    prompt: str,
    max_tokens: int,
    is_ollama: bool,
) -> str:
    """Send a deterministic short-answer query (used for NIAH long-context recall checks)."""
    base = server_url.rstrip("/")
    if engine == "llama.cpp" and not is_ollama:
        resp = httpx.post(
            f"{base}/completion",
            json={
                "prompt": prompt,
                "n_predict": max_tokens,
                "temperature": 0.0,
                "cache_prompt": False,
                "stream": False,
            },
            timeout=180.0,
        )
        resp.raise_for_status()
        return str(resp.json().get("content") or "")

    if is_ollama:
        resp = httpx.post(
            f"{base}/api/generate",
            json={
                "model": model_id.removeprefix("ollama/"),
                "prompt": prompt,
                "stream": False,
                "options": {"num_predict": max_tokens, "temperature": 0.0},
            },
            timeout=180.0,
        )
        resp.raise_for_status()
        return str(resp.json().get("response") or "")

    resp = httpx.post(
        f"{base}/v1/chat/completions",
        json={
            "model": model_id,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        },
        timeout=180.0,
    )
    resp.raise_for_status()
    choices = resp.json().get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or msg.get("reasoning_content") or "")


def probe_live_server_suite(
    server_url: str,
    engine: str,
    model_id: str,
    ctx_size: int,
    pid: int | None = None,
    unified_memory: bool = False,
    profile: ProbeProfileKind = "quick",
    dataset: LiveDatasetKind = "wikitext-2",
    trials: int = 3,
    prompt_tokens: int = 512,
    gen_tokens: int = 128,
    concurrency: int = 1,
    run_niah: bool = False,
    progress: ProgressFn | None = None,
) -> dict[str, object]:
    """Run warmup + multi-trial baseline + context scaling + optional concurrency + power + NIAH/RULER."""
    base = server_url.rstrip("/")
    is_ollama = engine == "llama.cpp" and _is_ollama_endpoint(base)
    emit = progress or (lambda _msg: None)

    # 0. Pre-run idle baseline + start continuous 5Hz telemetry sampler
    sampler = TelemetrySampler(pid=pid, unified_memory=unified_memory, interval_s=0.25)
    emit("Sampling idle power baseline (1.0s)...")
    sampler.sample_idle_baseline(duration_s=1.0)

    # 1. Warmup pass (discarded)
    emit(f"Warmup pass ({dataset} · 64 prompt / 16 gen tokens)...")
    _run_single_live_request(
        base,
        engine,
        model_id,
        target_prompt_tokens=64,
        gen_tokens=16,
        trial_id="warmup",
        is_ollama=is_ollama,
        dataset=dataset,
    )

    sampler.start()
    try:
        # 2. Repeated baseline trials
        pp_samples: list[float] = []
        tg_samples: list[float] = []
        ttft_samples: list[float] = []
        tpot_samples: list[float] = []
        itl_all: list[float] = []
        actual_prompt_n = prompt_tokens
        actual_gen_n = gen_tokens
        sanity_ok = True
        sanity_note = "coherent"

        for i in range(max(1, trials)):
            emit(f"Baseline trial {i + 1}/{trials} ({dataset} · pp{prompt_tokens} / tg{gen_tokens})...")
            res = _run_single_live_request(
                base,
                engine,
                model_id,
                target_prompt_tokens=prompt_tokens,
                gen_tokens=gen_tokens,
                trial_id=f"base-{i + 1}",
                is_ollama=is_ollama,
                dataset=dataset,
            )
            pp_samples.append(float(res["pp_tps"]))
            tg_samples.append(float(res["tg_tps"]))
            ttft_samples.append(float(res["ttft_ms"]))
            if res.get("tpot_ms") is not None:
                tpot_samples.append(float(res["tpot_ms"]))
            else:
                tpot_samples.append(round(1000.0 / max(float(res["tg_tps"]), 0.001), 2))
            if isinstance(res.get("itl_ms"), list):
                itl_all.extend(float(x) for x in res["itl_ms"])
            actual_prompt_n = int(res["prompt_tokens"])
            actual_gen_n = int(res["gen_tokens"])

            ok, note = check_output_sanity(str(res.get("text", "")), dataset=dataset)
            if not ok and sanity_ok:
                sanity_ok = False
                sanity_note = note

        med_pp = round(statistics.median(pp_samples), 2)
        med_tg = round(statistics.median(tg_samples), 2)
        med_ttft = round(statistics.median(ttft_samples), 1)
        med_tpot = round(statistics.median(tpot_samples), 2) if tpot_samples else round(1000.0 / max(med_tg, 0.001), 2)
        itl_p50 = round(statistics.median(itl_all), 2) if itl_all else med_tpot
        itl_p95 = round(_p95(itl_all), 2) if itl_all else None
        pp_std = round(statistics.stdev(pp_samples), 2) if len(pp_samples) >= 2 else 0.0
        tg_std = round(statistics.stdev(tg_samples), 2) if len(tg_samples) >= 2 else 0.0
        pp_iqr = _iqr(pp_samples)
        tg_iqr = _iqr(tg_samples)
        ttft_p95 = _p95(ttft_samples)

        # 3. Context-scaling sweep (cached-prefix incremental depth on llama-server)
        context_curve: list[ContextPoint] = [
            ContextPoint(ctx_tokens=0, pp_tps=med_pp, tg_tps=med_tg),
        ]
        checkpoints = context_checkpoints_for(ctx_size=ctx_size, gen_tokens=gen_tokens, profile=profile)
        for target_ctx in checkpoints:
            if engine == "llama.cpp" and not is_ollama and target_ctx + prompt_tokens + gen_tokens + 128 < ctx_size:
                emit(f"Cached-prefix depth probe ({dataset} · d={target_ctx // 1024}k + pp{prompt_tokens} / tg{gen_tokens})...")
                ctx_res = _run_llama_cached_depth_probe(
                    base=base,
                    target_depth=target_ctx,
                    turn_tokens=prompt_tokens,
                    gen_tokens=gen_tokens,
                    trial_id=f"depth-{target_ctx}",
                    dataset=dataset,
                )
            else:
                emit(f"Context scaling probe ({dataset} · {target_ctx // 1024}k prompt / tg{gen_tokens})...")
                ctx_res = _run_single_live_request(
                    base,
                    engine,
                    model_id,
                    target_prompt_tokens=target_ctx,
                    gen_tokens=gen_tokens,
                    trial_id=f"ctx-{target_ctx}",
                    is_ollama=is_ollama,
                    dataset=dataset,
                )
            context_curve.append(
                ContextPoint(
                    ctx_tokens=target_ctx,
                    pp_tps=float(ctx_res["pp_tps"]),
                    tg_tps=float(ctx_res["tg_tps"]),
                )
            )

        # 4. Optional concurrency wave
        aggregate_tg: float | None = None
        if concurrency > 1:
            emit(f"Concurrency probe ({concurrency}x parallel streams · {dataset})...")
            t_start = time.perf_counter()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futs = [
                    pool.submit(
                        _run_single_live_request,
                        base,
                        engine,
                        model_id,
                        prompt_tokens,
                        gen_tokens,
                        f"conc-{c}",
                        is_ollama,
                        dataset,
                    )
                    for c in range(concurrency)
                ]
                conc_results = [f.result() for f in futs]
            wall_s = max(time.perf_counter() - t_start, 0.001)
            total_out = sum(int(r["gen_tokens"]) for r in conc_results)
            aggregate_tg = round(total_out / wall_s, 2)
            ttft_p95 = _p95([float(r["ttft_ms"]) for r in conc_results])

        # 5. Optional RULER / Needle-in-a-Haystack long-context fidelity check (auto on `full`, `ruler`, or `--niah`)
        niah_recall: float | None = None
        niah_ctx_tokens: int | None = None
        if run_niah or profile == "full" or dataset == "ruler":
            niah_target = 8192 if (profile == "full" or dataset == "ruler") else 4096
            emit(f"Running 3-depth RULER / NIAH recall check (~{min(niah_target, max(512, ctx_size - 512)) // 1024}k ctx)...")
            niah = run_niah_probe(
                ask_fn=lambda p, mt: _ask_live_text(base, engine, model_id, p, mt, is_ollama),
                ctx_size=ctx_size,
                target_ctx=niah_target,
            )
            niah_recall = float(niah["niah_recall"])
            niah_ctx_tokens = int(niah["niah_ctx_tokens"])
    finally:
        telemetry = sampler.stop()

    peak_vram = telemetry["peak_vram_gb"]
    peak_ram = telemetry["peak_ram_gb"]
    mem_src = str(telemetry["memory_source"] or "estimated")
    med_power = telemetry["power_watts"]
    idle_power = telemetry["idle_power_watts"]
    delta_power = telemetry["delta_power_watts"]
    power_source = telemetry["power_source"]
    tok_per_w, j_per_tok = compute_efficiency(med_tg, med_power)  # type: ignore[arg-type]

    return {
        "pp_tps": med_pp,
        "tg_tps": med_tg,
        "pp_tps_std": pp_std,
        "tg_tps_std": tg_std,
        "pp_tps_iqr": pp_iqr,
        "tg_tps_iqr": tg_iqr,
        "ttft_ms": med_ttft,
        "ttft_p95_ms": ttft_p95,
        "tpot_ms": med_tpot,
        "itl_p50_ms": itl_p50,
        "itl_p95_ms": itl_p95,
        "prompt_tokens": actual_prompt_n,
        "gen_tokens": actual_gen_n,
        "context_curve": context_curve,
        "peak_vram_gb": peak_vram,
        "peak_ram_gb": peak_ram,
        "memory_source": mem_src,
        "power_watts": med_power,
        "idle_power_watts": idle_power,
        "delta_power_watts": delta_power,
        "power_source": power_source,
        "tokens_per_watt": tok_per_w,
        "joules_per_token": j_per_tok,
        "aggregate_tg_tps": aggregate_tg,
        "niah_recall": niah_recall,
        "niah_ctx_tokens": niah_ctx_tokens,
        "sanity_passed": sanity_ok,
        "sanity_note": sanity_note,
    }


def detect_from_gguf_file(
    model_path: str | Path,
    ctx_size: int = 16384,
    gpu_layers: int = 99,
    kv_cache: str = "q8_0",
) -> DetectedConfig:
    """Build a DetectedConfig directly from a local GGUF binary header."""
    meta = read_gguf_metadata(model_path)
    p = Path(model_path)
    model = ModelSpec(
        name=meta.name,
        hf_repo=meta.hf_repo or f"local/{p.stem}",
        filename=p.name,
        params_b=meta.params_b or 8.0,
        active_params_b=meta.active_params_b,
        architecture="moe" if meta.is_moe else "dense",
        quant=meta.quant,
        file_size_gb=meta.file_size_gb or 1.0,
    )
    cfg = EngineConfig(
        engine="llama.cpp",
        engine_version="detected",
        ctx_size=min(ctx_size, meta.context_length) if meta.context_length else ctx_size,
        gpu_layers=gpu_layers,
        batch_size=2048,
        ubatch_size=512,
        flash_attn=True,
        kv_cache_k=kv_cache,
        kv_cache_v=kv_cache,
    )
    return DetectedConfig(
        config_source="gguf_header",
        engine_config=cfg,
        model=model,
        model_path=str(p),
    )


def benchmark_detected_config(
    detected: DetectedConfig,
    prompt_tokens: int = 512,
    gen_tokens: int = 128,
    profile: ProbeProfileKind = "quick",
    dataset: LiveDatasetKind = "wikitext-2",
    trials: int = 3,
    concurrency: int = 1,
    run_niah: bool = False,
    ppl_file: str | Path | None = None,
    kl_base_logits: str | Path | None = None,
    author: str = "cli-user",
    notes: str = "",
    dry_run: bool = False,
    use_live_server: bool = False,
    use_vllm_bench: bool = False,
    progress: ProgressFn | None = None,
) -> PresetCreate:
    """Benchmark an auto-detected config and produce a client-attested PresetCreate."""
    hw = detect_hardware()
    env_state = capture_environment_state()
    cfg = detected.engine_config.model_copy(deep=True)
    model = detected.model.model_copy(deep=True)

    # Explicit `-ngl 0` forces CPU-only execution even on hosts with a GPU
    if cfg.engine == "llama.cpp" and cfg.gpu_layers == 0 and hw.backend != "cpu":
        simd_tag = f" · {'/'.join(hw.cpu_simd[:2])}" if hw.cpu_simd else ""
        cores_tag = f" {hw.cpu_cores}c" if hw.cpu_cores else ""
        hw = hw.model_copy(
            update={
                "gpus": [],
                "unified_memory": False,
                "total_vram_gb": 0.0,
                "backend": "cpu",
                "summary": f"CPU Only ({hw.cpu}{cores_tag}{simd_tag}) + {hw.system_ram_gb:.0f} GB RAM",
            }
        )
    capture_method: CaptureMethodKind
    benchmark_dataset: BenchmarkDatasetKind = dataset

    pp_std: float | None = None
    tg_std: float | None = None
    pp_iqr: float | None = None
    tg_iqr: float | None = None
    ttft_p95: float | None = None
    tpot_ms: float | None = None
    itl_p50_ms: float | None = None
    itl_p95_ms: float | None = None
    peak_ram: float | None = None
    memory_source = "estimated"
    power_watts: float | None = None
    idle_power_watts: float | None = None
    delta_power_watts: float | None = None
    power_source: str | None = None
    tokens_per_watt: float | None = None
    joules_per_token: float | None = None
    perplexity: float | None = None
    perplexity_std: float | None = None
    kl_divergence: float | None = None
    niah_recall: float | None = None
    niah_ctx_tokens: int | None = None
    aggregate_tg: float | None = None
    sanity_passed: bool | None = None
    sanity_note: str | None = None
    context_curve: list[ContextPoint] = []

    if dry_run:
        vram = hw.total_vram_gb or 8.0
        pp_tps = round(380.0 + vram * 34.0, 1)
        tg_tps = round(20.0 + vram * 1.45, 1)
        pp_std = round(pp_tps * 0.018, 2)
        tg_std = round(tg_tps * 0.015, 2)
        pp_iqr = round(pp_tps * 0.022, 2)
        tg_iqr = round(tg_tps * 0.019, 2)
        ttft_ms = round((prompt_tokens / max(pp_tps, 1.0)) * 1000.0, 1)
        ttft_p95 = round(ttft_ms * 1.08, 1)
        tpot_ms = round(1000.0 / max(tg_tps, 0.001), 2)
        itl_p50_ms = tpot_ms
        itl_p95_ms = round(tpot_ms * 1.12, 2)
        if cfg.engine_version == "detected":
            cfg.engine_version = "b5420 (dry-run)"
        peak_vram = round(
            min(
                max(model.file_size_gb * 1.15 + (cfg.ctx_size / 32768) * 1.6, 2.0),
                max(vram, model.file_size_gb * 1.2),
            ),
            1,
        )
        context_curve = [ContextPoint(ctx_tokens=0, pp_tps=pp_tps, tg_tps=tg_tps)]
        for ck in context_checkpoints_for(cfg.ctx_size, gen_tokens, profile):
            decay = max(0.55, 1.0 - (ck / 65536.0) * 0.45)
            context_curve.append(
                ContextPoint(
                    ctx_tokens=ck,
                    pp_tps=round(pp_tps * decay, 1),
                    tg_tps=round(tg_tps * decay, 1),
                )
            )
        if concurrency > 1:
            aggregate_tg = round(tg_tps * min(concurrency, 3.2), 1)
        power_watts = 35.0 if hw.unified_memory else 240.0
        idle_power_watts = 8.0 if hw.unified_memory else 28.0
        delta_power_watts = round(power_watts - idle_power_watts, 1)
        power_source = "dry-run"
        tokens_per_watt, joules_per_token = compute_efficiency(tg_tps, power_watts)
        if run_niah or profile == "full":
            niah_recall = 1.0
            niah_ctx_tokens = min(8192, max(512, cfg.ctx_size - 512))
        sanity_passed = True
        sanity_note = "coherent (dry-run)"
        capture_method = "dry_run"
        verification = "community"
    elif use_live_server and use_vllm_bench:
        if not detected.server_url:
            raise ValueError("No server URL detected for vllm bench serve.")
        detected = enrich_from_live_server(detected)
        cfg = detected.engine_config.model_copy(deep=True)
        model = detected.model.model_copy(deep=True)
        if progress:
            progress(f"Running official `vllm bench serve` (concurrency={concurrency})...")
        vb = run_vllm_bench_serve(
            server_url=detected.server_url,
            model_id=model.hf_repo,
            prompt_tokens=prompt_tokens,
            gen_tokens=gen_tokens,
            num_prompts=max(16, concurrency * 4),
            concurrency=concurrency,
        )
        pp_tps = float(vb["pp_tps"])
        tg_tps = float(vb["tg_tps"])
        ttft_ms = float(vb["ttft_ms"])
        ttft_p95 = float(vb["ttft_p95_ms"])
        tpot_ms = vb["tpot_ms"]  # type: ignore[assignment]
        itl_p50_ms = vb["itl_p50_ms"]  # type: ignore[assignment]
        itl_p95_ms = vb["itl_p95_ms"]  # type: ignore[assignment]
        aggregate_tg = vb["aggregate_tg_tps"]  # type: ignore[assignment]
        prompt_tokens = int(vb["prompt_tokens"])
        gen_tokens = int(vb["gen_tokens"])
        measured_vram, peak_ram, memory_source = measure_server_memory(
            pid=detected.pid, unified_memory=hw.unified_memory
        )
        power_watts, power_source = measure_power_watts()
        tokens_per_watt, joules_per_token = compute_efficiency(tg_tps, power_watts)
        if measured_vram is not None:
            peak_vram = float(measured_vram)
            # If vmmap was unavailable on unified memory (e.g. mmap-ed weights excluded from ps RSS),
            # account for the resident model file size so peak unified memory isn't under-reported.
            if hw.unified_memory and memory_source == "proc-rss" and peak_vram < model.file_size_gb:
                peak_vram = round(peak_vram + model.file_size_gb, 2)
                memory_source = "proc-rss+mmap"
        else:
            peak_vram = round(model.file_size_gb * 1.15 + (cfg.ctx_size / 32768) * 1.6, 1)
        context_curve = [ContextPoint(ctx_tokens=0, pp_tps=pp_tps, tg_tps=tg_tps)]
        capture_method = "vllm_bench"
        benchmark_dataset = "vllm-random"
        verification = "cli_verified"
    elif use_live_server:
        if not detected.server_url:
            raise ValueError("No server URL detected for live server probing.")
        detected = enrich_from_live_server(detected)
        cfg = detected.engine_config.model_copy(deep=True)
        model = detected.model.model_copy(deep=True)
        suite = probe_live_server_suite(
            server_url=detected.server_url,
            engine=cfg.engine,
            model_id=model.hf_repo,
            ctx_size=cfg.ctx_size,
            pid=detected.pid,
            unified_memory=hw.unified_memory,
            profile=profile,
            dataset=dataset,
            trials=trials,
            prompt_tokens=prompt_tokens,
            gen_tokens=gen_tokens,
            concurrency=concurrency,
            run_niah=run_niah,
            progress=progress,
        )
        pp_tps = float(suite["pp_tps"])
        tg_tps = float(suite["tg_tps"])
        pp_std = float(suite["pp_tps_std"])
        tg_std = float(suite["tg_tps_std"])
        pp_iqr = float(suite["pp_tps_iqr"])
        tg_iqr = float(suite["tg_tps_iqr"])
        ttft_ms = float(suite["ttft_ms"])
        ttft_p95 = float(suite["ttft_p95_ms"])
        tpot_ms = suite["tpot_ms"]  # type: ignore[assignment]
        itl_p50_ms = suite["itl_p50_ms"]  # type: ignore[assignment]
        itl_p95_ms = suite["itl_p95_ms"]  # type: ignore[assignment]
        prompt_tokens = int(suite["prompt_tokens"])
        gen_tokens = int(suite["gen_tokens"])
        context_curve = list(suite["context_curve"])  # type: ignore[arg-type]
        measured_vram = suite["peak_vram_gb"]
        peak_ram = suite["peak_ram_gb"]  # type: ignore[assignment]
        memory_source = str(suite["memory_source"])
        power_watts = suite["power_watts"]  # type: ignore[assignment]
        idle_power_watts = suite["idle_power_watts"]  # type: ignore[assignment]
        delta_power_watts = suite["delta_power_watts"]  # type: ignore[assignment]
        power_source = suite["power_source"]  # type: ignore[assignment]
        tokens_per_watt = suite["tokens_per_watt"]  # type: ignore[assignment]
        joules_per_token = suite["joules_per_token"]  # type: ignore[assignment]
        niah_recall = suite["niah_recall"]  # type: ignore[assignment]
        niah_ctx_tokens = suite["niah_ctx_tokens"]  # type: ignore[assignment]
        if measured_vram is not None:
            peak_vram = float(measured_vram)
            # If vmmap was unavailable on unified memory (e.g. mmap-ed weights excluded from ps RSS),
            # account for the resident model file size so peak unified memory isn't under-reported.
            if hw.unified_memory and memory_source == "proc-rss" and peak_vram < model.file_size_gb:
                peak_vram = round(peak_vram + model.file_size_gb, 2)
                memory_source = "proc-rss+mmap"
        else:
            peak_vram = round(model.file_size_gb * 1.15 + (cfg.ctx_size / 32768) * 1.6, 1)
        aggregate_tg = suite["aggregate_tg_tps"]  # type: ignore[assignment]
        sanity_passed = bool(suite["sanity_passed"])
        sanity_note = str(suite["sanity_note"])
        capture_method = "live_server_probe"
        verification = "cli_verified"
    else:
        bench_bin = shutil.which("llama-bench")
        if not bench_bin:
            raise FileNotFoundError(
                "`llama-bench` was not found in PATH. Install llama.cpp, use `lmfind capture` against a running server, or pass `--dry-run`."
            )
        if not detected.model_path or not Path(detected.model_path).is_file():
            raise FileNotFoundError(
                f"Local GGUF model file not found ({detected.model_path!r}). Pass a local `-m /path/to/model.gguf` or use `--dry-run`."
            )

        depths = [0, *context_checkpoints_for(cfg.ctx_size, gen_tokens, profile)]
        cmd = [
            bench_bin,
            "-m",
            detected.model_path,
            "-p",
            str(prompt_tokens),
            "-n",
            str(gen_tokens),
            "-r",
            str(max(1, trials)),
            "-d",
            ",".join(str(d) for d in depths),
            "-fa",
            "1" if cfg.flash_attn else "0",
            "-o",
            "json",
        ]
        if cfg.gpu_layers is not None:
            cmd.extend(["-ngl", str(cfg.gpu_layers)])
        if cfg.threads is not None:
            cmd.extend(["-t", str(cfg.threads)])
        if cfg.batch_size is not None:
            cmd.extend(["-b", str(cfg.batch_size)])
        if cfg.ubatch_size is not None:
            cmd.extend(["-ub", str(cfg.ubatch_size)])
        if cfg.kv_cache_k:
            cmd.extend(["-ctk", cfg.kv_cache_k])
        if cfg.kv_cache_v:
            cmd.extend(["-ctv", cfg.kv_cache_v])
        if cfg.tensor_split:
            cmd.extend(["-ts", cfg.tensor_split])
        for ot in cfg.override_tensors:
            cmd.extend(["-ot", ot])

        if progress:
            progress(f"Running llama-bench ({trials} reps × depths {depths})...")
        sampler = TelemetrySampler(pid=None, unified_memory=hw.unified_memory, interval_s=0.25)
        sampler.sample_idle_baseline(duration_s=0.8)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        sampler.pid = proc.pid
        sampler.start()
        try:
            raw, err_out = proc.communicate()
        finally:
            telemetry = sampler.stop()
        if proc.returncode != 0:
            raise RuntimeError(f"llama-bench failed (exit {proc.returncode}): {err_out[-400:]}")
        parsed = parse_llama_bench_json(raw)
        pp_tps = float(parsed["pp_tps"])
        tg_tps = float(parsed["tg_tps"])
        pp_std = parsed["pp_tps_std"]  # type: ignore[assignment]
        tg_std = parsed["tg_tps_std"]  # type: ignore[assignment]
        prompt_tokens = int(parsed["prompt_tokens"])
        gen_tokens = int(parsed["gen_tokens"])
        context_curve = list(parsed["context_curve"])  # type: ignore[arg-type]
        cfg.engine_version = str(parsed["engine_version"])
        if parsed["file_size_gb"]:
            model.file_size_gb = float(parsed["file_size_gb"])
        else:
            model.file_size_gb = round(os.path.getsize(detected.model_path) / (1024**3), 2)
        if parsed["params_b"]:
            model.params_b = float(parsed["params_b"])
        ttft_ms = round((prompt_tokens / max(pp_tps, 1.0)) * 1000.0, 1)
        tpot_ms = round(1000.0 / max(tg_tps, 0.001), 2)
        measured_vram = telemetry["peak_vram_gb"]
        peak_ram = telemetry["peak_ram_gb"]  # type: ignore[assignment]
        memory_source = str(telemetry["memory_source"] or "estimated")
        power_watts = telemetry["power_watts"]  # type: ignore[assignment]
        idle_power_watts = telemetry["idle_power_watts"]  # type: ignore[assignment]
        delta_power_watts = telemetry["delta_power_watts"]  # type: ignore[assignment]
        power_source = telemetry["power_source"]  # type: ignore[assignment]
        tokens_per_watt, joules_per_token = compute_efficiency(tg_tps, power_watts)
        if ppl_file:
            if progress:
                progress("Running llama-perplexity quality / KL-divergence check...")
            q = run_llama_perplexity(
                model_path=detected.model_path,
                text_file=ppl_file,
                cfg=cfg,
                kl_base_logits=kl_base_logits,
            )
            perplexity = q["perplexity"]
            perplexity_std = q["perplexity_std"]
            kl_divergence = q["kl_divergence"]
        if measured_vram is not None:
            peak_vram = float(measured_vram)
            # If vmmap was unavailable on unified memory (e.g. mmap-ed weights excluded from ps RSS),
            # account for the resident model file size so peak unified memory isn't under-reported.
            if hw.unified_memory and memory_source == "proc-rss" and peak_vram < model.file_size_gb:
                peak_vram = round(peak_vram + model.file_size_gb, 2)
                memory_source = "proc-rss+mmap"
        else:
            peak_vram = round(model.file_size_gb * 1.15 + (cfg.ctx_size / 32768) * 1.6, 1)
        capture_method = "llama_bench"
        benchmark_dataset = "llama-bench"
        verification = "cli_verified"

    if hw.backend == "cpu":
        peak_ram = round(max(peak_ram or 0.0, peak_vram, model.file_size_gb), 2)
        peak_vram = 0.0

    metrics = BenchmarkMetrics(
        pp_tps=pp_tps,
        tg_tps=tg_tps,
        pp_tps_std=pp_std,
        tg_tps_std=tg_std,
        pp_tps_iqr=pp_iqr,
        tg_tps_iqr=tg_iqr,
        ttft_ms=ttft_ms,
        ttft_p95_ms=ttft_p95,
        tpot_ms=tpot_ms,
        itl_p50_ms=itl_p50_ms,
        itl_p95_ms=itl_p95_ms,
        peak_vram_gb=peak_vram,
        peak_ram_gb=peak_ram,
        memory_source=memory_source,
        power_watts=power_watts,
        idle_power_watts=idle_power_watts,
        delta_power_watts=delta_power_watts,
        power_source=power_source,
        tokens_per_watt=tokens_per_watt,
        joules_per_token=joules_per_token,
        prompt_tokens=prompt_tokens,
        gen_tokens=gen_tokens,
        profile=profile,
        benchmark_dataset=benchmark_dataset,
        trials=trials,
        concurrency=concurrency,
        aggregate_tg_tps=aggregate_tg,
        perplexity=perplexity,
        perplexity_std=perplexity_std,
        kl_divergence=kl_divergence,
        niah_recall=niah_recall,
        niah_ctx_tokens=niah_ctx_tokens,
        sanity_passed=sanity_passed,
        sanity_note=sanity_note,
        environment=env_state,
        context_curve=context_curve or [ContextPoint(ctx_tokens=0, pp_tps=pp_tps, tg_tps=tg_tps)],
    )

    attestation = build_client_attestation(
        hardware=hw,
        model=model,
        config=cfg,
        metrics=metrics,
        capture_method=capture_method,
        config_source=detected.config_source,
        raw_command=detected.raw_command,
    )

    short_gpu = hw.gpus[0].name if hw.gpus else f"CPU ({hw.cpu})"
    title = f"{short_gpu} · {model.name} {model.quant} @ {cfg.ctx_size // 1024}k ctx"
    auto_note = (
        f"Auto-detected via {detected.config_source} ({capture_method}, {profile} profile, {trials} trials)."
        if not notes
        else notes
    )
    tags = sorted({cfg.engine, model.quant.lower(), detected.config_source.replace("_", "-"), f"profile-{profile}"})

    return PresetCreate(
        title=title[:140],
        author=author,
        verification=verification,  # type: ignore[arg-type]
        hardware=hw,
        model=model,
        config=cfg,
        metrics=metrics,
        attestation=attestation,
        notes=auto_note,
        tags=tags,
    )


def run_llama_bench_from_command(
    command: list[str] | str,
    profile: ProbeProfileKind = "quick",
    trials: int = 3,
    author: str = "cli-user",
    notes: str = "",
    dry_run: bool = False,
) -> PresetCreate:
    detected = parse_command_line(command, config_source="wrapped_cmd")
    return benchmark_detected_config(
        detected, profile=profile, trials=trials, author=author, notes=notes, dry_run=dry_run
    )


def run_llama_bench_from_ini(
    ini_path: str | Path,
    section: str | None = None,
    profile: ProbeProfileKind = "quick",
    trials: int = 3,
    author: str = "cli-user",
    notes: str = "",
    dry_run: bool = False,
) -> PresetCreate:
    detected = parse_llama_ini(ini_path, section=section)
    return benchmark_detected_config(
        detected, profile=profile, trials=trials, author=author, notes=notes, dry_run=dry_run
    )
