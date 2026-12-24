"""End-to-end FastAPI tests including client-attestation enforcement."""

from pathlib import Path
from fastapi.testclient import TestClient

from lmfind.api import create_app
from lmfind.attestation import build_client_attestation, redact_command
from lmfind.schemas import (
    BenchmarkMetrics,
    EngineConfig,
    EnvironmentState,
    GPUDevice,
    HardwareProfile,
    ModelSpec,
)


def _client(tmp_path: Path) -> TestClient:
    app = create_app(db_path=tmp_path / "test.db", seed=True)
    return TestClient(app)


def _sample_components():
    hw = HardwareProfile(
        summary="1x RTX 4070 Super (12 GB VRAM) + 32 GB DDR5",
        gpus=[GPUDevice(name="NVIDIA GeForce RTX 4070 Super", vendor="nvidia", vram_gb=12, count=1)],
        unified_memory=False,
        total_vram_gb=12,
        system_ram_gb=32,
        cpu="Ryzen 7 7800X3D",
        os="linux",
        backend="cuda",
    )
    model = ModelSpec(
        name="Qwen3-8B",
        hf_repo="unsloth/Qwen3-8B-GGUF",
        filename="Qwen3-8B-Q6_K.gguf",
        params_b=8.2,
        architecture="dense",
        quant="Q6_K",
        file_size_gb=6.7,
    )
    config = EngineConfig(
        engine="llama.cpp",
        engine_version="b5420",
        ctx_size=16384,
        gpu_layers=99,
        flash_attn=True,
        kv_cache_k="q8_0",
        kv_cache_v="q8_0",
    )
    metrics = BenchmarkMetrics(
        pp_tps=1650.0,
        tg_tps=72.4,
        peak_vram_gb=9.1,
        prompt_tokens=512,
        gen_tokens=128,
    )
    return hw, model, config, metrics


def test_health_stats_and_list(tmp_path: Path):
    client = _client(tmp_path)
    health = client.get("/api/health").json()
    assert health["status"] == "ok"
    assert health["presets"] >= 15

    stats = client.get("/api/stats").json()
    assert stats["total_presets"] == health["presets"]
    assert "llama.cpp" in stats["engines"]

    filtered = client.get("/api/presets", params={"vram_gb": 12, "include_insufficient": False}).json()
    assert len(filtered) >= 3
    assert all(item["fit"]["status"] != "insufficient" for item in filtered)


def test_rejects_unattested_and_tampered_submissions(tmp_path: Path):
    client = _client(tmp_path)
    hw, model, config, metrics = _sample_components()

    unattested = {
        "title": "Manual fake submission",
        "author": "manual",
        "hardware": hw.model_dump(mode="json"),
        "model": model.model_dump(mode="json"),
        "config": config.model_dump(mode="json"),
        "metrics": metrics.model_dump(mode="json"),
    }
    res = client.post("/api/presets", json=unattested)
    assert res.status_code == 403

    # Now attach attestation, then tamper with tg_tps
    att = build_client_attestation(
        hardware=hw,
        model=model,
        config=config,
        metrics=metrics,
        capture_method="llama_bench",
        config_source="wrapped_cmd",
    )
    tampered = dict(unattested)
    tampered["attestation"] = att.model_dump(mode="json")
    tampered["metrics"] = dict(tampered["metrics"], tg_tps=9999.0)
    res_tampered = client.post("/api/presets", json=tampered)
    assert res_tampered.status_code == 403


    # Dry-run attestation must be rejected server-side so it cannot poison consensus
    dry_att = build_client_attestation(
        hardware=hw,
        model=model,
        config=config,
        metrics=metrics,
        capture_method="dry_run",
        config_source="wrapped_cmd",
    )
    dry_payload = dict(unattested, attestation=dry_att.model_dump(mode="json"))
    res_dry = client.post("/api/presets", json=dry_payload)
    assert res_dry.status_code == 403

    # Raw commands must redact tokens and personal paths
    redacted = redact_command("llama-server -m /Users/alice/secret/qwen.gguf --api-key sk-12345 --hf-token=hf_abc")
    assert redacted is not None
    assert "/Users/alice" not in redacted
    assert "sk-12345" not in redacted
    assert "hf_abc" not in redacted
    assert "qwen.gguf" in redacted


def test_accepts_client_attested_submission_export_and_upvote(tmp_path: Path):
    client = _client(tmp_path)
    hw, model, config, metrics = _sample_components()
    att = build_client_attestation(
        hardware=hw,
        model=model,
        config=config,
        metrics=metrics,
        capture_method="llama_bench",
        config_source="wrapped_cmd",
    )
    payload = {
        "title": "RTX 4070 Super 12GB · Qwen3-8B Q6_K @ 16k",
        "author": "pytest_bot",
        "verification": "community",  # Server upgrades to cli_verified because capture_method=llama_bench
        "hardware": hw.model_dump(mode="json"),
        "model": model.model_dump(mode="json"),
        "config": config.model_dump(mode="json"),
        "metrics": metrics.model_dump(mode="json"),
        "attestation": att.model_dump(mode="json"),
        "notes": "Auto-detected via wrapped command.",
        "tags": ["12gb", "q6_k"],
    }

    res = client.post("/api/presets", json=payload)
    assert res.status_code == 201
    created = res.json()
    preset_id = created["id"]
    assert created["verification"] == "cli_verified"
    assert created["upvotes"] == 1

    exp = client.get(f"/api/presets/{preset_id}/export")
    assert exp.status_code == 200
    assert "llama-server" in exp.json()["formats"]

    up = client.post(f"/api/presets/{preset_id}/upvote")
    assert up.status_code == 200
    assert up.json()["upvotes"] == 2

    # Same hardware submitting again updates median without inflating confirmations
    metrics_repeat = metrics.model_copy(update={"tg_tps": 74.4})
    att_repeat = build_client_attestation(
        hardware=hw,
        model=model,
        config=config,
        metrics=metrics_repeat,
        capture_method="llama_bench",
        config_source="wrapped_cmd",
    )
    res_repeat = client.post(
        "/api/presets",
        json=dict(payload, metrics=metrics_repeat.model_dump(mode="json"), attestation=att_repeat.model_dump(mode="json")),
    )
    assert res_repeat.status_code == 201
    assert res_repeat.json()["id"] == preset_id
    assert res_repeat.json()["confirmations"] == 1

    # Distinct second rig (different CPU -> different hardware_fingerprint) increments confirmations to 2
    hw2 = hw.model_copy(update={"cpu": "Intel Core i7-14700K"})
    metrics2 = metrics.model_copy(update={"tg_tps": 76.4, "pp_tps": 1710.0})
    att2 = build_client_attestation(
        hardware=hw2,
        model=model,
        config=config,
        metrics=metrics2,
        capture_method="llama_bench",
        config_source="wrapped_cmd",
    )
    payload2 = dict(payload)
    payload2["author"] = "second_user"
    payload2["hardware"] = hw2.model_dump(mode="json")
    payload2["metrics"] = metrics2.model_dump(mode="json")
    payload2["attestation"] = att2.model_dump(mode="json")
    res2 = client.post("/api/presets", json=payload2)
    assert res2.status_code == 201
    merged = res2.json()
    assert merged["id"] == preset_id
    assert merged["confirmations"] == 2
    assert merged["metrics"]["tg_tps"] == 74.4  # median of [72.4, 74.4, 76.4]


def test_recommend_and_local_hardware_endpoints(tmp_path: Path):
    client = _client(tmp_path)
    hw_res = client.get("/api/local-hardware")
    assert hw_res.status_code == 200
    assert "summary" in hw_res.json()

    res = client.get("/api/recommend", params={"gpu_query": "RTX 3090", "vram_gb": 24, "ram_gb": 64, "goal": "balanced"})
    assert res.status_code == 200
    bundle = res.json()
    assert bundle["total_fitting"] >= 2
    assert len(bundle["picks"]) >= 2
    assert all(p["fit"]["status"] != "insufficient" for p in bundle["picks"])
    assert all(p["preset"]["config"]["engine"] != "mlx" for p in bundle["picks"])
    assert len({p["preset"]["id"] for p in bundle["picks"]}) == len(bundle["picks"])


def test_power_tier_and_busy_runs_differentiated_in_consensus(tmp_path: Path):
    client = _client(tmp_path)
    hw_base, model, config, metrics = _sample_components()

    def _submit(author: str, cpu: str, tg: float, pp: float, watts: float, env: EnvironmentState):
        hw = hw_base.model_copy(update={"cpu": cpu})
        m = metrics.model_copy(
            update={
                "tg_tps": tg,
                "pp_tps": pp,
                "power_watts": watts,
                "tokens_per_watt": round(tg / watts, 3),
                "environment": env,
            }
        )
        att = build_client_attestation(
            hardware=hw,
            model=model,
            config=config,
            metrics=m,
            capture_method="llama_bench",
            config_source="wrapped_cmd",
        )
        res = client.post(
            "/api/presets",
            json={
                "title": "RTX 4070 Super 12GB · Qwen3-8B Q6_K",
                "author": author,
                "hardware": hw.model_dump(mode="json"),
                "model": model.model_dump(mode="json"),
                "config": config.model_dump(mode="json"),
                "metrics": m.model_dump(mode="json"),
                "attestation": att.model_dump(mode="json"),
            },
        )
        assert res.status_code == 201
        return res.json()

    # 1) Clean Stock run (220W default limit)
    r1 = _submit(
        "stock_rig",
        "Ryzen 7 7800X3D",
        tg=74.0,
        pp=1680.0,
        watts=210.0,
        env=EnvironmentState(
            power_mode="ac",
            power_tier="stock",
            power_limit_watts=220.0,
            default_power_limit_watts=220.0,
            thermal_state="nominal",
            gpu_temp_c=68.0,
            host_busy=False,
        ),
    )

    # 2) Eco undervolted / power-limited run (150W cap -> 96% speed, way higher tok/s/W)
    r2 = _submit(
        "eco_undervolt",
        "Core i7-14700K",
        tg=71.0,
        pp=1610.0,
        watts=148.0,
        env=EnvironmentState(
            power_mode="ac",
            power_tier="eco",
            power_limit_watts=150.0,
            default_power_limit_watts=220.0,
            thermal_state="nominal",
            gpu_temp_c=58.0,
            host_busy=False,
        ),
    )

    # 3) Noisy HOST BUSY + thermally throttled run
    r3 = _submit(
        "hot_busy_rig",
        "Ryzen 5 5600X",
        tg=49.0,
        pp=1120.0,
        watts=215.0,
        env=EnvironmentState(
            power_mode="ac",
            power_tier="stock",
            power_limit_watts=220.0,
            default_power_limit_watts=220.0,
            thermal_state="serious",
            gpu_temp_c=86.0,
            host_busy=True,
        ),
    )

    assert r1["id"] == r2["id"] == r3["id"]
    assert r3["confirmations"] == 3
    assert len(r3["observations"]) == 3
    # Headline median stays protected at the clean Stock run (74.0), uncorrupted by Eco or Busy/Throttled runs
    assert r3["metrics"]["tg_tps"] == 74.0
    # Eco summary captures the power-limited run separately
    assert r3["eco_summary"] is not None
    assert r3["eco_summary"]["tier"] == "eco"
    assert r3["eco_summary"]["tg_tps"] == 71.0
    assert r3["eco_summary"]["power_limit_watts"] == 150.0
    assert r3["eco_summary"]["tokens_per_watt"] == round(71.0 / 148.0, 3)


def test_engine_build_comparison_and_latest_build_pinning(tmp_path: Path):
    from lmfind.db import engine_version_sort_key, extract_build_label

    assert extract_build_label("b5412 (a8f3c1e)") == "b5412"
    assert extract_build_label("v0.8.5") == "v0.8.5"
    assert engine_version_sort_key("b5180") < engine_version_sort_key("b5412") < engine_version_sort_key("b5690")
    assert engine_version_sort_key("v0.8.2") < engine_version_sort_key("v0.8.5") < engine_version_sort_key("v0.10.0")

    client = _client(tmp_path)
    hw_base, model, config_base, metrics_base = _sample_components()

    def _submit_build(author: str, cpu: str, eng_ver: str, tg: float, pp: float, watts: float):
        hw = hw_base.model_copy(update={"cpu": cpu})
        cfg = config_base.model_copy(update={"engine_version": eng_ver})
        m = metrics_base.model_copy(
            update={
                "tg_tps": tg,
                "pp_tps": pp,
                "power_watts": watts,
                "tokens_per_watt": round(tg / watts, 3),
                "environment": EnvironmentState(power_mode="ac", power_tier="stock", thermal_state="nominal"),
            }
        )
        att = build_client_attestation(
            hardware=hw,
            model=model,
            config=cfg,
            metrics=m,
            capture_method="llama_bench",
            config_source="wrapped_cmd",
        )
        res = client.post(
            "/api/presets",
            json={
                "title": "RTX 4070 Super 12GB · Qwen3-8B Q6_K",
                "author": author,
                "hardware": hw.model_dump(mode="json"),
                "model": model.model_dump(mode="json"),
                "config": cfg.model_dump(mode="json"),
                "metrics": m.model_dump(mode="json"),
                "attestation": att.model_dump(mode="json"),
            },
        )
        assert res.status_code == 201
        return res.json()

    # Submit out of chronological order (b5412, then older b5180, then newer b5690)
    r1 = _submit_build("mid_build", "Ryzen 7 7800X3D", "b5412 (a8f3c1e)", tg=110.0, pp=1650.0, watts=205.0)
    r2 = _submit_build("old_build", "Core i7-14700K", "b5180 (11aa22b)", tg=100.0, pp=1500.0, watts=210.0)
    r3 = _submit_build("new_build", "Ryzen 9 7950X", "b5690 (99ff00c)", tg=120.0, pp=1800.0, watts=200.0)

    assert r1["id"] == r2["id"] == r3["id"]
    builds = r3["build_summaries"]
    assert [b["build_label"] for b in builds] == ["b5180", "b5412", "b5690"]
    assert builds[0]["tg_delta_pct"] == 0.0
    assert builds[1]["tg_delta_pct"] == 10.0
    assert builds[2]["tg_delta_pct"] == 20.0
    assert builds[2]["pp_delta_pct"] == 20.0
    assert builds[2]["is_latest"] is True
    assert builds[0]["is_latest"] is False
    # Headline metrics and config.engine_version are pinned to the latest clean build (b5690)
    assert r3["metrics"]["tg_tps"] == 120.0
    assert r3["config"]["engine_version"] == "b5690 (99ff00c)"

    # Build strings are searchable via model_query
    found = client.get("/api/presets", params={"model_query": "b5690"}).json()
    assert any(item["preset"]["id"] == r3["id"] for item in found)


def test_rejects_missing_or_local_hf_repo(tmp_path: Path):
    from lmfind.schemas import is_valid_hf_repo, normalize_hf_repo

    assert normalize_hf_repo("https://huggingface.co/unsloth/Qwen3-8B-GGUF") == "unsloth/Qwen3-8B-GGUF"
    assert normalize_hf_repo("hf.co/Qwen/Qwen3-14B-FP8:FP8") == "Qwen/Qwen3-14B-FP8"
    assert is_valid_hf_repo("unsloth/Qwen3-8B-GGUF") is True
    assert is_valid_hf_repo("local/Qwen3-8B") is False
    assert is_valid_hf_repo("ollama/qwen3:8b") is False
    assert is_valid_hf_repo("just-a-filename") is False

    client = _client(tmp_path)
    hw, model_base, config, metrics = _sample_components()
    for bad_repo in ("local/Qwen3-8B-Q6_K", "ollama/qwen3:8b", "bare_model"):
        bad_model = model_base.model_copy(update={"hf_repo": bad_repo})
        att = build_client_attestation(
            hardware=hw,
            model=bad_model,
            config=config,
            metrics=metrics,
            capture_method="llama_bench",
            config_source="wrapped_cmd",
        )
        res = client.post(
            "/api/presets",
            json={
                "title": "RTX 4070 Super 12GB · Local Model",
                "author": "local_tester",
                "hardware": hw.model_dump(mode="json"),
                "model": bad_model.model_dump(mode="json"),
                "config": config.model_dump(mode="json"),
                "metrics": metrics.model_dump(mode="json"),
                "attestation": att.model_dump(mode="json"),
            },
        )
        assert res.status_code == 422, f"Expected 422 for {bad_repo}, got {res.status_code}"
        assert "Hugging Face" in res.json()["detail"]


def test_server_overwrites_untrusted_title_notes_and_tags(tmp_path: Path):
    client = _client(tmp_path)
    hw, model, config, metrics = _sample_components()
    att = build_client_attestation(
        hardware=hw,
        model=model,
        config=config,
        metrics=metrics,
        capture_method="llama_bench",
        config_source="wrapped_cmd",
    )
    res = client.post(
        "/api/presets",
        json={
            "title": "BUY SPAM http://evil.example",
            "author": "tester",
            "hardware": hw.model_dump(mode="json"),
            "model": model.model_dump(mode="json"),
            "config": config.model_dump(mode="json"),
            "metrics": metrics.model_dump(mode="json"),
            "attestation": att.model_dump(mode="json"),
            "notes": "Inappropriate spam text http://evil.example",
            "tags": ["evil-spam", "bad-tag"],
        },
    )
    assert res.status_code == 201
    created = res.json()
    assert "SPAM" not in created["title"]
    assert "evil.example" not in created["title"]
    assert "evil.example" not in created["notes"]
    assert "Inappropriate" not in created["notes"]
    assert created["notes"].startswith("Auto-captured via llama_bench")
    assert "evil-spam" not in created["tags"]
    assert "bad-tag" not in created["tags"]
    assert "llama.cpp" in created["tags"]
    assert "q6_k" in created["tags"]

    # Filtering by dataset / capture_method works via GET /api/presets
    by_method = client.get("/api/presets", params={"capture_method": "llama_bench"}).json()
    assert any(item["preset"]["id"] == created["id"] for item in by_method)
    by_ds = client.get("/api/presets", params={"dataset": "llama-bench"}).json()
    assert any(item["preset"]["id"] == created["id"] for item in by_ds)
    by_other = client.get("/api/presets", params={"dataset": "ruler"}).json()
    assert not any(item["preset"]["id"] == created["id"] for item in by_other)


def test_multiple_datasets_same_setup_aggregated_in_detail(tmp_path: Path):
    client = _client(tmp_path)
    hw_base, model, config, metrics_base = _sample_components()

    def _submit_ds(
        author: str,
        dataset: str,
        capture_method: str,
        tg: float,
        pp: float,
        ttft_ms: float | None = None,
        niah_recall: float | None = None,
    ):
        m = metrics_base.model_copy(
            update={
                "tg_tps": tg,
                "pp_tps": pp,
                "benchmark_dataset": dataset,
                "ttft_ms": ttft_ms,
                "niah_recall": niah_recall,
                "environment": EnvironmentState(power_mode="ac", power_tier="stock", thermal_state="nominal"),
            }
        )
        att = build_client_attestation(
            hardware=hw_base,
            model=model,
            config=config,
            metrics=m,
            capture_method=capture_method,
            config_source="live_server" if capture_method == "live_server_probe" else "wrapped_cmd",
        )
        res = client.post(
            "/api/presets",
            json={
                "title": "RTX 4070 Super 12GB · Qwen3-8B Q6_K",
                "author": author,
                "hardware": hw_base.model_dump(mode="json"),
                "model": model.model_dump(mode="json"),
                "config": config.model_dump(mode="json"),
                "metrics": m.model_dump(mode="json"),
                "attestation": att.model_dump(mode="json"),
            },
        )
        assert res.status_code == 201
        return res.json()

    # Submit 4 different datasets for the exact same setup (out of canonical order)
    r1 = _submit_ds("u1", "ruler", "live_server_probe", tg=70.0, pp=1500.0, ttft_ms=340.0, niah_recall=1.0)
    r2 = _submit_ds("u2", "wikitext-2", "live_server_probe", tg=75.0, pp=1600.0, ttft_ms=290.0)
    r3 = _submit_ds("u3", "llama-bench", "llama_bench", tg=82.5, pp=1920.0)
    r4 = _submit_ds("u4", "random", "live_server_probe", tg=72.0, pp=1560.0, ttft_ms=310.0)

    # All 4 datapoints land in the same setup preset simultaneously
    assert r1["id"] == r2["id"] == r3["id"] == r4["id"]
    assert len(r4["observations"]) == 4

    ds_summaries = r4["dataset_summaries"]
    assert [d["dataset"] for d in ds_summaries] == ["wikitext-2", "ruler", "random", "llama-bench"]
    by_name = {d["dataset"]: d for d in ds_summaries}
    assert by_name["wikitext-2"]["tg_tps"] == 75.0
    assert by_name["wikitext-2"]["tg_delta_pct"] == 0.0
    assert by_name["ruler"]["niah_recall"] == 1.0
    assert by_name["ruler"]["ttft_ms"] == 340.0
    assert by_name["llama-bench"]["tg_tps"] == 82.5
    assert by_name["llama-bench"]["tg_delta_pct"] == 10.0
    assert by_name["llama-bench"]["pp_delta_pct"] == 20.0

    # Filtering by any of the datasets finds this setup
    for ds_name in ("wikitext-2", "ruler", "random", "llama-bench"):
        matched = client.get("/api/presets", params={"dataset": ds_name}).json()
        assert any(item["preset"]["id"] == r4["id"] for item in matched)
        assert f"dataset-{ds_name}" in r4["tags"]
