"""Tests for HF Dataset JSONL persistence, remote HF model repo verification, and hosted Space guards."""

from pathlib import Path
from unittest.mock import MagicMock

import httpx
from fastapi.testclient import TestClient

from lmfind.api import create_app
from lmfind.attestation import build_client_attestation
from lmfind.db import PresetStore
from lmfind.hf_sync import (
    HFDatasetSyncer,
    SlidingWindowRateLimiter,
    clear_hf_repo_cache,
    export_store_to_jsonl,
    import_jsonl_into_store,
    verify_hf_repo_exists,
)
from lmfind.schemas import BenchmarkMetrics, EngineConfig, GPUDevice, HardwareProfile, ModelSpec
from lmfind.seed import ensure_seeded


def test_jsonl_export_and_import_roundtrip(tmp_path: Path):
    src = PresetStore(tmp_path / "src.db")
    ensure_seeded(src)
    expected_count = src.count()
    assert expected_count >= 15

    jsonl = export_store_to_jsonl(src)
    assert len(jsonl.strip().splitlines()) == expected_count

    dst = PresetStore(tmp_path / "dst.db")
    loaded = import_jsonl_into_store(dst, jsonl)
    assert loaded == expected_count
    assert dst.count() == expected_count
    assert dst.get("lmf-3090q30") is not None
    assert dst.get("lmf-3090q30").model.hf_repo == "unsloth/Qwen3-30B-A3B-GGUF"


def test_hf_syncer_pull_and_schedule_push_via_api(tmp_path: Path, monkeypatch):
    # Prepare an initial JSONL snapshot simulating an existing HF dataset repo
    seed_store = PresetStore(tmp_path / "seed_only.db")
    ensure_seeded(seed_store)
    snapshot = export_store_to_jsonl(seed_store)
    fake_file = tmp_path / "downloaded_presets.jsonl"
    fake_file.write_text(snapshot, encoding="utf-8")

    pushed_calls: list[tuple[str, bytes]] = []

    class FakeSyncer(HFDatasetSyncer):
        def pull_initial(self, store: PresetStore) -> int:
            return import_jsonl_into_store(store, fake_file.read_text(encoding="utf-8"))

        def push_now(self, store: PresetStore, reason: str = "sync") -> bool:
            pushed_calls.append((reason, export_store_to_jsonl(store).encode("utf-8")))
            return True

    syncer = FakeSyncer(repo_id="alice/lmfind-data", token="hf_test_token", debounce_s=0.0)
    monkeypatch.setenv("LMFIND_HOSTED", "1")
    monkeypatch.setenv("LMFIND_VERIFY_HF_REMOTE", "0")
    clear_hf_repo_cache()

    def fake_whoami(url: str, headers: dict | None = None, **kwargs):
        resp = MagicMock(spec=httpx.Response)
        if (headers or {}).get("Authorization") == "Bearer hf_voter_token":
            resp.status_code = 200
            resp.json.return_value = {"name": "alice"}
        else:
            resp.status_code = 401
        return resp

    monkeypatch.setattr(httpx, "get", fake_whoami)

    app = create_app(db_path=tmp_path / "space.db", seed=True, hf_syncer=syncer)
    client = TestClient(app)

    health = client.get("/api/health").json()
    assert health["hosted"] is True
    assert health["hf_sync_enabled"] is True
    assert health["hf_dataset_repo"] == "alice/lmfind-data"
    assert health["presets"] == seed_store.count()

    # Hosted mode must disable server-side /api/local-hardware
    hw_res = client.get("/api/local-hardware")
    assert hw_res.status_code == 400

    # Unauthenticated upvote must be rejected with 401 in hosted mode
    assert client.post("/api/presets/lmf-3090q30/upvote").status_code == 401

    # Authenticated HF upvote succeeds and triggers background sync to HF dataset
    up = client.post(
        "/api/presets/lmf-3090q30/upvote",
        headers={"Authorization": "Bearer hf_voter_token"},
    )
    assert up.status_code == 200
    assert "alice" in up.json()["upvoted_by"]
    # Wait briefly for zero-debounce background thread
    import time

    for _ in range(20):
        if pushed_calls:
            break
        time.sleep(0.02)
    assert len(pushed_calls) >= 1
    assert "upvote lmf-3090q30" in pushed_calls[-1][0]


def test_verify_hf_repo_exists_and_remote_enforcement(tmp_path: Path, monkeypatch):
    clear_hf_repo_cache()

    def fake_head(url: str, **kwargs):
        resp = MagicMock(spec=httpx.Response)
        if "nonexistent-user/fake-model" in url:
            resp.status_code = 404
        else:
            resp.status_code = 200
        return resp

    monkeypatch.setattr(httpx, "head", fake_head)

    ok_good, _ = verify_hf_repo_exists("unsloth/Qwen3-8B-GGUF")
    assert ok_good is True
    ok_bad, reason = verify_hf_repo_exists("nonexistent-user/fake-model")
    assert ok_bad is False
    assert "404" in reason

    # API with LMFIND_VERIFY_HF_REMOTE=1 rejects 404 model repos with 422
    monkeypatch.setenv("LMFIND_VERIFY_HF_REMOTE", "1")
    monkeypatch.delenv("LMFIND_HOSTED", raising=False)
    monkeypatch.delenv("SPACE_ID", raising=False)
    app = create_app(db_path=tmp_path / "remote_check.db", seed=True, hf_syncer=HFDatasetSyncer())
    client = TestClient(app)

    hw = HardwareProfile(
        summary="1x RTX 4090 (24 GB VRAM) + 64 GB DDR5",
        gpus=[GPUDevice(name="NVIDIA GeForce RTX 4090", vendor="nvidia", vram_gb=24, count=1)],
        total_vram_gb=24,
        system_ram_gb=64,
        cpu="Ryzen 9 7950X",
        os="linux",
        backend="cuda",
    )
    bad_model = ModelSpec(
        name="Fake-8B",
        hf_repo="nonexistent-user/fake-model",
        params_b=8.0,
        quant="Q4_K_M",
        file_size_gb=4.7,
    )
    cfg = EngineConfig(engine="llama.cpp", engine_version="b5690", ctx_size=16384)
    metrics = BenchmarkMetrics(pp_tps=2000.0, tg_tps=120.0, peak_vram_gb=6.5)
    att = build_client_attestation(
        hardware=hw,
        model=bad_model,
        config=cfg,
        metrics=metrics,
        capture_method="llama_bench",
        config_source="wrapped_cmd",
    )
    res = client.post(
        "/api/presets",
        json={
            "title": "RTX 4090 · Fake-8B",
            "author": "tester",
            "hardware": hw.model_dump(mode="json"),
            "model": bad_model.model_dump(mode="json"),
            "config": cfg.model_dump(mode="json"),
            "metrics": metrics.model_dump(mode="json"),
            "attestation": att.model_dump(mode="json"),
        },
    )
    assert res.status_code == 422
    assert "not found" in res.json()["detail"].lower()


def test_sliding_window_rate_limiter():
    limiter = SlidingWindowRateLimiter(max_requests=2, window_seconds=60.0)
    assert limiter.allow("1.2.3.4") is True
    assert limiter.allow("1.2.3.4") is True
    assert limiter.allow("1.2.3.4") is False
    assert limiter.allow("5.6.7.8") is True


def test_required_hf_user_auth_stamps_verified_username(tmp_path: Path, monkeypatch):
    clear_hf_repo_cache()

    def fake_get(url: str, headers: dict | None = None, **kwargs):
        resp = MagicMock(spec=httpx.Response)
        auth = (headers or {}).get("Authorization", "")
        if auth == "Bearer hf_valid_token":
            resp.status_code = 200
            resp.json.return_value = {"name": "dureduck"}
        else:
            resp.status_code = 401
        return resp

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setenv("LMFIND_REQUIRE_HF_AUTH", "1")
    monkeypatch.setenv("LMFIND_VERIFY_HF_REMOTE", "0")
    monkeypatch.delenv("LMFIND_HOSTED", raising=False)
    monkeypatch.delenv("SPACE_ID", raising=False)

    app = create_app(db_path=tmp_path / "auth.db", seed=True, hf_syncer=HFDatasetSyncer())
    client = TestClient(app)

    assert client.get("/api/health").json()["hf_auth_required"] is True

    hw = HardwareProfile(
        summary="1x RTX 4090 (24 GB VRAM) + 64 GB DDR5",
        gpus=[GPUDevice(name="NVIDIA GeForce RTX 4090", vendor="nvidia", vram_gb=24, count=1)],
        total_vram_gb=24,
        system_ram_gb=64,
        cpu="Ryzen 9 7950X",
        os="linux",
        backend="cuda",
    )
    model = ModelSpec(
        name="Qwen3-8B",
        hf_repo="unsloth/Qwen3-8B-GGUF",
        params_b=8.0,
        quant="Q4_K_M",
        file_size_gb=4.7,
    )
    cfg = EngineConfig(engine="llama.cpp", engine_version="b5690", ctx_size=16384)
    metrics = BenchmarkMetrics(pp_tps=2400.0, tg_tps=145.0, peak_vram_gb=6.5)
    att = build_client_attestation(
        hardware=hw,
        model=model,
        config=cfg,
        metrics=metrics,
        capture_method="llama_bench",
        config_source="wrapped_cmd",
    )
    body = {
        "title": "RTX 4090 · Qwen3-8B",
        "author": "spoofed_impersonator",
        "hardware": hw.model_dump(mode="json"),
        "model": model.model_dump(mode="json"),
        "config": cfg.model_dump(mode="json"),
        "metrics": metrics.model_dump(mode="json"),
        "attestation": att.model_dump(mode="json"),
    }

    # 1. Missing token -> 401
    res_no_tok = client.post("/api/presets", json=body)
    assert res_no_tok.status_code == 401

    # 2. Invalid token -> 401
    res_bad_tok = client.post(
        "/api/presets",
        json=body,
        headers={"Authorization": "Bearer hf_invalid_token"},
    )
    assert res_bad_tok.status_code == 401

    # 3. Valid token -> 201 and server overwrites spoofed author with verified HF username
    res_ok = client.post(
        "/api/presets",
        json=body,
        headers={"Authorization": "Bearer hf_valid_token"},
    )
    assert res_ok.status_code == 201, res_ok.text
    created = res_ok.json()
    assert created["author"] == "dureduck"
    assert created["author_verified"] is True
    assert created["observations"][-1]["author"] == "dureduck"
    assert created["observations"][-1]["author_verified"] is True
    assert created["upvoted_by"] == ["dureduck"]
    assert created["upvotes"] == 1


def test_upvote_limited_to_once_per_hf_user(tmp_path: Path, monkeypatch):
    clear_hf_repo_cache()

    def fake_get(url: str, headers: dict | None = None, **kwargs):
        resp = MagicMock(spec=httpx.Response)
        auth = (headers or {}).get("Authorization", "")
        if auth == "Bearer hf_alice":
            resp.status_code = 200
            resp.json.return_value = {"name": "alice"}
        elif auth == "Bearer hf_bob":
            resp.status_code = 200
            resp.json.return_value = {"name": "bob"}
        else:
            resp.status_code = 401
        return resp

    monkeypatch.setattr(httpx, "get", fake_get)
    monkeypatch.setenv("LMFIND_REQUIRE_HF_AUTH", "1")
    monkeypatch.delenv("LMFIND_HOSTED", raising=False)
    monkeypatch.delenv("SPACE_ID", raising=False)

    app = create_app(db_path=tmp_path / "votes.db", seed=True, hf_syncer=HFDatasetSyncer())
    client = TestClient(app)

    base_upvotes = client.get("/api/presets/lmf-3090q30").json()["upvotes"]

    # /api/me resolves Bearer HF user
    me = client.get("/api/me", headers={"Authorization": "Bearer hf_alice"}).json()
    assert me["authenticated"] is True
    assert me["username"] == "alice"

    # Unauthenticated upvote is rejected
    assert client.post("/api/presets/lmf-3090q30/upvote").status_code == 401

    # Alice upvotes once -> +1
    r1 = client.post("/api/presets/lmf-3090q30/upvote", headers={"Authorization": "Bearer hf_alice"})
    assert r1.status_code == 200
    assert r1.json()["upvotes"] == base_upvotes + 1
    assert "alice" in r1.json()["upvoted_by"]

    # Alice clicks again -> toggles off (-1), never double-counts
    r2 = client.post("/api/presets/lmf-3090q30/upvote", headers={"Authorization": "Bearer hf_alice"})
    assert r2.status_code == 200
    assert r2.json()["upvotes"] == base_upvotes
    assert "alice" not in r2.json()["upvoted_by"]

    # Alice votes again + Bob votes once -> +2 distinct HF users
    r3 = client.post("/api/presets/lmf-3090q30/upvote", headers={"Authorization": "Bearer hf_alice"})
    r4 = client.post("/api/presets/lmf-3090q30/upvote", headers={"Authorization": "Bearer hf_bob"})
    assert r3.status_code == 200 and r4.status_code == 200
    assert r4.json()["upvotes"] == base_upvotes + 2
    assert set(r4.json()["upvoted_by"]) >= {"alice", "bob"}
