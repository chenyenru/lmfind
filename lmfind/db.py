"""SQLite storage layer for lmfind presets."""

from __future__ import annotations

import os
import re
import sqlite3
import statistics
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from lmfind.attestation import compute_config_fingerprint, synthesize_preset_metadata
from lmfind.schemas import (
    BuildSummary,
    CaptureMethodKind,
    DatasetSummary,
    EcoSummary,
    FacetsResponse,
    PresetCreate,
    PresetObservation,
    PresetRecord,
    RegistryStats,
    is_valid_hf_repo,
    normalize_hf_repo,
)


_DATASET_SORT_ORDER: dict[str, int] = {
    "wikitext-2": 0,
    "ruler": 1,
    "random": 2,
    "llama-bench": 3,
    "vllm-random": 4,
    "live": 5,
}


def extract_dataset_label(
    benchmark_dataset: str | None,
    capture_method: str | None,
    fallback_dataset: str | None = None,
    fallback_method: str | None = None,
) -> str:
    """Normalize an observation's benchmark dataset / method into a canonical grouping label."""
    ds = benchmark_dataset or fallback_dataset
    if ds:
        return ds
    cm = capture_method or fallback_method
    if cm == "llama_bench":
        return "llama-bench"
    if cm == "vllm_bench":
        return "vllm-random"
    return "live"


def _dataset_sort_key(label: str) -> tuple[int, str]:
    return (_DATASET_SORT_ORDER.get(label, 99), label)


def extract_build_label(version: str) -> str:
    """Normalize an engine build string into a compact grouping/axis label (e.g. 'b5412', 'v0.8.5')."""
    v = (version or "unknown").strip()
    m_llama = re.search(r"\b(b\d{3,6})\b", v, re.IGNORECASE)
    if m_llama:
        return m_llama.group(1).lower()
    m_sem = re.search(r"\bv?(\d+\.\d+(?:\.\d+)?(?:[-+][0-9a-zA-Z.]+)?)\b", v)
    if m_sem:
        tok = m_sem.group(1)
        return f"v{tok}" if v.lower().startswith("v") else tok
    return v[:20] if v else "unknown"


def engine_version_sort_key(version: str, fallback_ts: float = 0.0) -> tuple[int, tuple[int, ...], float, str]:
    """Chronological sort key for llama.cpp (bXXXX) and semver (X.Y.Z) engine builds."""
    v = (version or "").strip()
    m_llama = re.search(r"\bb(\d{3,6})\b", v, re.IGNORECASE)
    if m_llama:
        return (2, (int(m_llama.group(1)),), fallback_ts, v)
    m_sem = re.search(r"\bv?(\d+)\.(\d+)(?:\.(\d+))?\b", v)
    if m_sem:
        parts = tuple(int(x) for x in m_sem.groups() if x is not None)
        return (1, parts, fallback_ts, v)
    return (0, (), fallback_ts, v)


def _derive_power_tier(payload: PresetCreate) -> str:
    env = payload.metrics.environment
    if env is not None:
        if env.power_tier != "unknown":
            return env.power_tier
        if env.power_mode == "low_power_mode":
            return "low_power"
        if env.power_mode == "battery":
            return "battery"
        if (
            env.power_limit_watts is not None
            and env.default_power_limit_watts is not None
            and env.default_power_limit_watts > 0
            and env.power_limit_watts <= env.default_power_limit_watts * 0.85
        ):
            return "eco"
        if env.power_mode == "ac":
            return "stock"
    return "stock"


def _build_observation(payload: PresetCreate) -> PresetObservation:
    m = payload.metrics
    env = m.environment
    tier = _derive_power_tier(payload)
    power_mode = env.power_mode if env else "unknown"
    thermal_state = env.thermal_state if env else "unknown"
    host_busy = env.host_busy if env else False
    is_clean = (
        not host_busy
        and tier == "stock"
        and power_mode not in ("battery", "low_power_mode")
        and thermal_state not in ("serious", "critical")
        and m.sanity_passed is not False
    )
    tpw = m.tokens_per_watt
    if tpw is None and m.power_watts and m.power_watts > 0:
        tpw = round(m.tg_tps / m.power_watts, 3)
    return PresetObservation(
        author=payload.author,
        author_verified=payload.author_verified,
        hardware_fingerprint=payload.attestation.hardware_fingerprint if payload.attestation else None,
        engine_version=payload.config.engine_version,
        pp_tps=m.pp_tps,
        tg_tps=m.tg_tps,
        peak_vram_gb=m.peak_vram_gb,
        power_watts=m.power_watts,
        delta_power_watts=m.delta_power_watts,
        tokens_per_watt=tpw,
        power_limit_watts=env.power_limit_watts if env else None,
        power_mode=power_mode,
        power_tier=tier,
        thermal_state=thermal_state,
        gpu_temp_c=env.gpu_temp_c if env else None,
        host_busy=host_busy,
        sanity_passed=m.sanity_passed,
        benchmark_dataset=m.benchmark_dataset,
        capture_method=payload.attestation.capture_method if payload.attestation else None,
        ttft_ms=m.ttft_ms,
        niah_recall=m.niah_recall,
        is_clean=is_clean,
        captured_at=payload.attestation.captured_at if payload.attestation else datetime.now(timezone.utc),
    )


def _recompute_consensus(record: PresetRecord) -> None:
    """Compute per-build summaries, pin headline metrics to latest clean build, and summarize Eco runs."""
    obs = record.observations
    if not obs:
        return

    # 1. Group observations by normalized build label and sort chronologically
    grouped: dict[str, list[PresetObservation]] = {}
    for o in obs:
        label = extract_build_label(o.engine_version)
        grouped.setdefault(label, []).append(o)

    sorted_groups = sorted(
        grouped.items(),
        key=lambda kv: engine_version_sort_key(
            max((x.engine_version for x in kv[1]), key=len),
            min(x.captured_at.timestamp() for x in kv[1]),
        ),
    )

    build_summaries: list[BuildSummary] = []
    latest_clean_pool: list[PresetObservation] | None = None
    latest_clean_version: str | None = None
    latest_clean_idx: int | None = None

    for idx, (label, b_obs) in enumerate(sorted_groups):
        b_clean = [o for o in b_obs if o.is_clean]
        pool = b_clean if b_clean else b_obs
        rep_version = max((o.engine_version for o in b_obs), key=len)
        b_tg = round(statistics.median([o.tg_tps for o in pool]), 2)
        b_pp = round(statistics.median([o.pp_tps for o in pool]), 2)
        b_vram = round(statistics.median([o.peak_vram_gb for o in pool]), 2)
        b_w_vals = [o.power_watts for o in pool if o.power_watts is not None and o.power_watts > 0]
        b_w = round(statistics.median(b_w_vals), 1) if b_w_vals else None
        b_tpw = round(b_tg / b_w, 3) if b_w and b_w > 0 else None

        if b_clean:
            latest_clean_pool = b_clean
            latest_clean_version = rep_version
            latest_clean_idx = idx

        build_summaries.append(
            BuildSummary(
                engine_version=rep_version,
                build_label=label,
                runs=len(b_obs),
                clean_runs=len(b_clean),
                tg_tps=b_tg,
                pp_tps=b_pp,
                peak_vram_gb=b_vram,
                power_watts=b_w,
                tokens_per_watt=b_tpw,
            )
        )

    # Compute % delta vs earliest build (preferring earliest build with clean runs if available)
    if len(build_summaries) >= 2:
        base = next((b for b in build_summaries if b.clean_runs > 0), build_summaries[0])
        for b in build_summaries:
            if b is base:
                b.tg_delta_pct = 0.0
                b.pp_delta_pct = 0.0
            else:
                if base.tg_tps > 0:
                    b.tg_delta_pct = round(((b.tg_tps - base.tg_tps) / base.tg_tps) * 100.0, 1)
                if base.pp_tps > 0:
                    b.pp_delta_pct = round(((b.pp_tps - base.pp_tps) / base.pp_tps) * 100.0, 1)

    if build_summaries:
        mark_idx = latest_clean_idx if latest_clean_idx is not None else len(build_summaries) - 1
        build_summaries[mark_idx].is_latest = True
    record.build_summaries = build_summaries

    # 1b. Group observations by benchmark dataset so all datasets on the same setup appear side-by-side
    fallback_ds = record.metrics.benchmark_dataset
    fallback_cm = record.attestation.capture_method if record.attestation else None
    ds_grouped: dict[str, list[PresetObservation]] = {}
    for o in obs:
        ds_label = extract_dataset_label(
            o.benchmark_dataset,
            o.capture_method,
            fallback_dataset=fallback_ds if (o.benchmark_dataset is None and o.capture_method is None) else None,
            fallback_method=fallback_cm if (o.benchmark_dataset is None and o.capture_method is None) else None,
        )
        ds_grouped.setdefault(ds_label, []).append(o)

    dataset_summaries: list[DatasetSummary] = []
    for ds_label in sorted(ds_grouped.keys(), key=_dataset_sort_key):
        d_obs = ds_grouped[ds_label]
        d_clean = [o for o in d_obs if o.is_clean]
        d_pool = d_clean if d_clean else d_obs
        d_tg = round(statistics.median([o.tg_tps for o in d_pool]), 2)
        d_pp = round(statistics.median([o.pp_tps for o in d_pool]), 2)
        d_vram = round(statistics.median([o.peak_vram_gb for o in d_pool]), 2)
        d_w_vals = [o.power_watts for o in d_pool if o.power_watts is not None and o.power_watts > 0]
        d_w = round(statistics.median(d_w_vals), 1) if d_w_vals else None
        d_tpw = round(d_tg / d_w, 3) if d_w and d_w > 0 else None
        d_ttft_vals = [o.ttft_ms for o in d_pool if o.ttft_ms is not None and o.ttft_ms > 0]
        d_ttft = round(statistics.median(d_ttft_vals), 1) if d_ttft_vals else None
        d_niah_vals = [o.niah_recall for o in d_pool if o.niah_recall is not None]
        d_niah = round(statistics.median(d_niah_vals), 3) if d_niah_vals else None
        rep_cm: CaptureMethodKind | None = next((o.capture_method for o in reversed(d_obs) if o.capture_method), None)
        if rep_cm is None:
            if ds_label == "llama-bench":
                rep_cm = "llama_bench"
            elif ds_label == "vllm-random":
                rep_cm = "vllm_bench"
            elif fallback_cm is not None:
                rep_cm = fallback_cm

        dataset_summaries.append(
            DatasetSummary(
                dataset=ds_label,
                capture_method=rep_cm,
                runs=len(d_obs),
                clean_runs=len(d_clean),
                tg_tps=d_tg,
                pp_tps=d_pp,
                peak_vram_gb=d_vram,
                power_watts=d_w,
                tokens_per_watt=d_tpw,
                ttft_ms=d_ttft,
                niah_recall=d_niah,
            )
        )

    if len(dataset_summaries) >= 2:
        ds_base = next((d for d in dataset_summaries if d.clean_runs > 0), dataset_summaries[0])
        for d in dataset_summaries:
            if d is ds_base:
                d.tg_delta_pct = 0.0
                d.pp_delta_pct = 0.0
            else:
                if ds_base.tg_tps > 0:
                    d.tg_delta_pct = round(((d.tg_tps - ds_base.tg_tps) / ds_base.tg_tps) * 100.0, 1)
                if ds_base.pp_tps > 0:
                    d.pp_delta_pct = round(((d.pp_tps - ds_base.pp_tps) / ds_base.pp_tps) * 100.0, 1)

    record.dataset_summaries = dataset_summaries

    # 2. Pin headline metrics to the latest clean build (so old slow builds don't dilute new build gains)
    if latest_clean_pool:
        headline_pool = latest_clean_pool
        if latest_clean_version:
            record.config.engine_version = latest_clean_version
    else:
        headline_pool = sorted_groups[-1][1]

    pp_vals = [o.pp_tps for o in headline_pool]
    tg_vals = [o.tg_tps for o in headline_pool]
    vram_vals = [o.peak_vram_gb for o in headline_pool]

    record.pp_samples = [o.pp_tps for o in obs[-50:]]
    record.tg_samples = [o.tg_tps for o in obs[-50:]]
    record.vram_samples = [o.peak_vram_gb for o in obs[-50:]]

    record.metrics.pp_tps = round(statistics.median(pp_vals), 2)
    record.metrics.tg_tps = round(statistics.median(tg_vals), 2)
    record.metrics.peak_vram_gb = round(statistics.median(vram_vals), 2)

    if len(pp_vals) >= 2:
        q1_p, _, q3_p = statistics.quantiles(pp_vals, n=4, method="inclusive")
        q1_t, _, q3_t = statistics.quantiles(tg_vals, n=4, method="inclusive")
        record.metrics.pp_tps_iqr = round(q3_p - q1_p, 2)
        record.metrics.tg_tps_iqr = round(q3_t - q1_t, 2)

    power_vals = [o.power_watts for o in headline_pool if o.power_watts is not None and o.power_watts > 0]
    if power_vals:
        med_w = round(statistics.median(power_vals), 1)
        record.metrics.power_watts = med_w
        record.metrics.tokens_per_watt = round(record.metrics.tg_tps / med_w, 3)
        record.metrics.joules_per_token = round(med_w / max(record.metrics.tg_tps, 0.001), 3)

    # 3. Summarize Eco / Battery / Low-Power observations separately so users can compare Stock vs Eco
    eco_obs = [o for o in obs if o.power_tier in ("eco", "battery", "low_power") and o.sanity_passed is not False]
    if eco_obs:
        eco_tg = round(statistics.median([o.tg_tps for o in eco_obs]), 2)
        eco_pp = round(statistics.median([o.pp_tps for o in eco_obs]), 2)
        eco_w_vals = [o.power_watts for o in eco_obs if o.power_watts is not None and o.power_watts > 0]
        eco_lim_vals = [o.power_limit_watts for o in eco_obs if o.power_limit_watts is not None]
        eco_w = round(statistics.median(eco_w_vals), 1) if eco_w_vals else None
        eco_tpw = round(eco_tg / eco_w, 3) if eco_w and eco_w > 0 else None
        dominant_tier = "eco" if any(o.power_tier == "eco" for o in eco_obs) else eco_obs[-1].power_tier
        record.eco_summary = EcoSummary(
            tier=dominant_tier,
            runs=len(eco_obs),
            tg_tps=eco_tg,
            pp_tps=eco_pp,
            power_watts=eco_w,
            tokens_per_watt=eco_tpw,
            power_limit_watts=round(statistics.median(eco_lim_vals), 1) if eco_lim_vals else None,
        )
    else:
        record.eco_summary = None

_PACKAGE_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = Path(os.environ.get("LMFIND_DB_PATH", str(_PACKAGE_ROOT / "data" / "lmfind.db")))


def default_db_path() -> Path:
    return Path(os.environ.get("LMFIND_DB_PATH", str(_PACKAGE_ROOT / "data" / "lmfind.db")))


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return slug[:64] or "preset"


class PresetStore:
    def __init__(self, db_path: Path | str | None = None) -> None:
        self.db_path = Path(db_path) if db_path is not None else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS presets (
                    id TEXT PRIMARY KEY,
                    slug TEXT NOT NULL UNIQUE,
                    engine TEXT NOT NULL,
                    model_name TEXT NOT NULL,
                    quant TEXT NOT NULL,
                    backend TEXT NOT NULL,
                    os TEXT NOT NULL,
                    total_vram_gb REAL NOT NULL,
                    peak_vram_gb REAL NOT NULL,
                    ctx_size INTEGER NOT NULL,
                    pp_tps REAL NOT NULL,
                    tg_tps REAL NOT NULL,
                    verification TEXT NOT NULL,
                    upvotes INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_presets_engine ON presets(engine)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_presets_model ON presets(model_name)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_presets_vram ON presets(peak_vram_gb)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_presets_tg ON presets(tg_tps DESC)")

    def count(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS n FROM presets").fetchone()
            return int(row["n"])

    def insert_record(self, record: PresetRecord) -> PresetRecord:
        if not record.config_fingerprint:
            record.config_fingerprint = compute_config_fingerprint(
                record.hardware, record.model, record.config
            )
        if not record.pp_samples:
            record.pp_samples = [record.metrics.pp_tps]
        if not record.tg_samples:
            record.tg_samples = [record.metrics.tg_tps]
        if not record.vram_samples:
            record.vram_samples = [record.metrics.peak_vram_gb]
        if not record.confirmed_hw_fingerprints and record.attestation:
            record.confirmed_hw_fingerprints = [record.attestation.hardware_fingerprint]
        if not record.observations:
            record.observations = [_build_observation(record)]
        if not record.build_summaries or not record.dataset_summaries:
            _recompute_consensus(record)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO presets (
                    id, slug, engine, model_name, quant, backend, os,
                    total_vram_gb, peak_vram_gb, ctx_size, pp_tps, tg_tps,
                    verification, upvotes, created_at, updated_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.slug,
                    record.config.engine,
                    record.model.name,
                    record.model.quant,
                    record.hardware.backend,
                    record.hardware.os,
                    record.hardware.total_vram_gb,
                    record.metrics.peak_vram_gb,
                    record.config.ctx_size,
                    record.metrics.pp_tps,
                    record.metrics.tg_tps,
                    record.verification,
                    record.upvotes,
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                    record.model_dump_json(),
                ),
            )
        return record

    def upsert_synced_record(self, record: PresetRecord) -> PresetRecord:
        """Insert or replace a full PresetRecord hydrated from HF Dataset JSONL."""
        if not record.config_fingerprint:
            record.config_fingerprint = compute_config_fingerprint(
                record.hardware, record.model, record.config
            )
        if not record.observations:
            record.observations = [_build_observation(record)]
        if not record.build_summaries or not record.dataset_summaries:
            _recompute_consensus(record)
        with self._connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO presets (
                    id, slug, engine, model_name, quant, backend, os,
                    total_vram_gb, peak_vram_gb, ctx_size, pp_tps, tg_tps,
                    verification, upvotes, created_at, updated_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.slug,
                    record.config.engine,
                    record.model.name,
                    record.model.quant,
                    record.hardware.backend,
                    record.hardware.os,
                    record.hardware.total_vram_gb,
                    record.metrics.peak_vram_gb,
                    record.config.ctx_size,
                    record.metrics.pp_tps,
                    record.metrics.tg_tps,
                    record.verification,
                    record.upvotes,
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                    record.model_dump_json(),
                ),
            )
        return record

    def _find_by_config_fingerprint(self, fp: str, conn: sqlite3.Connection | None = None) -> PresetRecord | None:
        if conn is not None:
            rows = conn.execute("SELECT payload_json FROM presets").fetchall()
            records = [PresetRecord.model_validate_json(r["payload_json"]) for r in rows]
        else:
            records = self.list_all()
        for existing in records:
            existing_fp = existing.config_fingerprint or compute_config_fingerprint(
                existing.hardware, existing.model, existing.config
            )
            if existing_fp == fp:
                return existing
        return None

    def create(self, payload: PresetCreate) -> PresetRecord:
        """Atomically insert a new preset, or aggregate as a contributor confirmation."""
        if not is_valid_hf_repo(payload.model.hf_repo):
            raise ValueError(
                f"Valid Hugging Face repository (`owner/repo`) is required; got {payload.model.hf_repo!r}."
            )
        payload.model.hf_repo = normalize_hf_repo(payload.model.hf_repo)
        payload.title, payload.notes, payload.tags = synthesize_preset_metadata(payload)
        fp = compute_config_fingerprint(payload.hardware, payload.model, payload.config)
        hw_fp = payload.attestation.hardware_fingerprint if payload.attestation else None
        now = datetime.now(timezone.utc)

        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            existing = self._find_by_config_fingerprint(fp, conn=conn)

            if existing is not None:
                existing.config_fingerprint = fp
                # Ensure legacy rows have their initial observation preserved before appending
                if not existing.observations:
                    existing.observations = [_build_observation(existing)]

                is_new_rig = bool(hw_fp and hw_fp not in existing.confirmed_hw_fingerprints)
                if is_new_rig and hw_fp:
                    existing.confirmed_hw_fingerprints.append(hw_fp)
                    existing.confirmations = max(existing.confirmations + 1, len(existing.confirmed_hw_fingerprints))
                elif hw_fp is None:
                    existing.confirmations += 1

                new_obs = _build_observation(payload)
                existing.observations = [*existing.observations[-49:], new_obs]
                _recompute_consensus(existing)

                ds_tag = extract_dataset_label(
                    payload.metrics.benchmark_dataset,
                    payload.attestation.capture_method if payload.attestation else None,
                )
                if ds_tag and ds_tag != "live" and f"dataset-{ds_tag}" not in existing.tags:
                    existing.tags = sorted({*existing.tags, f"dataset-{ds_tag}"})

                if payload.verification == "cli_verified":
                    existing.verification = "cli_verified"
                if payload.attestation is not None:
                    existing.attestation = payload.attestation
                if len(payload.metrics.context_curve) > len(existing.metrics.context_curve):
                    existing.metrics.context_curve = payload.metrics.context_curve
                if payload.metrics.niah_recall is not None:
                    existing.metrics.niah_recall = payload.metrics.niah_recall
                    existing.metrics.niah_ctx_tokens = payload.metrics.niah_ctx_tokens
                if payload.metrics.perplexity is not None:
                    existing.metrics.perplexity = payload.metrics.perplexity
                    existing.metrics.perplexity_std = payload.metrics.perplexity_std
                if payload.metrics.kl_divergence is not None:
                    existing.metrics.kl_divergence = payload.metrics.kl_divergence
                existing.updated_at = now
                conn.execute(
                    """
                    UPDATE presets
                    SET peak_vram_gb = ?, pp_tps = ?, tg_tps = ?, verification = ?, updated_at = ?, payload_json = ?
                    WHERE id = ?
                    """,
                    (
                        existing.metrics.peak_vram_gb,
                        existing.metrics.pp_tps,
                        existing.metrics.tg_tps,
                        existing.verification,
                        existing.updated_at.isoformat(),
                        existing.model_dump_json(),
                        existing.id,
                    ),
                )
                return existing

            short_id = f"lmf-{uuid.uuid4().hex[:8]}"
            base_slug = _slugify(f"{payload.model.name}-{payload.model.quant}-{payload.config.engine}")
            slug = f"{base_slug}-{short_id[-4:]}"
            first_obs = _build_observation(payload)
            record = PresetRecord(
                id=short_id,
                slug=slug,
                config_fingerprint=fp,
                confirmations=1,
                confirmed_hw_fingerprints=[hw_fp] if hw_fp else [],
                observations=[first_obs],
                pp_samples=[payload.metrics.pp_tps],
                tg_samples=[payload.metrics.tg_tps],
                vram_samples=[payload.metrics.peak_vram_gb],
                upvotes=1,
                upvoted_by=[payload.author] if payload.author_verified else [],
                created_at=now,
                updated_at=now,
                **payload.model_dump(),
            )
            _recompute_consensus(record)
            conn.execute(
                """
                INSERT INTO presets (
                    id, slug, engine, model_name, quant, backend, os,
                    total_vram_gb, peak_vram_gb, ctx_size, pp_tps, tg_tps,
                    verification, upvotes, created_at, updated_at, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.id,
                    record.slug,
                    record.config.engine,
                    record.model.name,
                    record.model.quant,
                    record.hardware.backend,
                    record.hardware.os,
                    record.hardware.total_vram_gb,
                    record.metrics.peak_vram_gb,
                    record.config.ctx_size,
                    record.metrics.pp_tps,
                    record.metrics.tg_tps,
                    record.verification,
                    record.upvotes,
                    record.created_at.isoformat(),
                    record.updated_at.isoformat(),
                    record.model_dump_json(),
                ),
            )
            return record

    def _hydrate(self, record: PresetRecord) -> PresetRecord:
        if record.observations and (not record.build_summaries or not record.dataset_summaries):
            _recompute_consensus(record)
        return record

    def list_all(self) -> list[PresetRecord]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT payload_json FROM presets ORDER BY upvotes DESC, tg_tps DESC"
            ).fetchall()
        return [self._hydrate(PresetRecord.model_validate_json(row["payload_json"])) for row in rows]

    def get(self, id_or_slug: str) -> PresetRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT payload_json FROM presets WHERE id = ? OR slug = ?",
                (id_or_slug, id_or_slug),
            ).fetchone()
        if not row:
            return None
        return self._hydrate(PresetRecord.model_validate_json(row["payload_json"]))

    def upvote(self, id_or_slug: str, voter: str | None = None) -> PresetRecord | None:
        """Toggle a single thumbs-up per verified HF username (or increment in unauthenticated local mode)."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute(
                "SELECT payload_json FROM presets WHERE id = ? OR slug = ?",
                (id_or_slug, id_or_slug),
            ).fetchone()
            if not row:
                return None
            record = self._hydrate(PresetRecord.model_validate_json(row["payload_json"]))
            if voter:
                voter_clean = voter.strip()
                existing_lower = {u.lower(): u for u in record.upvoted_by}
                if voter_clean.lower() in existing_lower:
                    # Toggle off: remove previous vote (strictly at most 1 thumbs-up per HF user)
                    orig = existing_lower[voter_clean.lower()]
                    record.upvoted_by = [u for u in record.upvoted_by if u != orig]
                    record.upvotes = max(len(record.upvoted_by), record.upvotes - 1)
                else:
                    record.upvoted_by.append(voter_clean)
                    record.upvotes = max(len(record.upvoted_by), record.upvotes + 1)
            else:
                record.upvotes += 1
            record.updated_at = datetime.now(timezone.utc)
            conn.execute(
                "UPDATE presets SET upvotes = ?, updated_at = ?, payload_json = ? WHERE id = ?",
                (
                    record.upvotes,
                    record.updated_at.isoformat(),
                    record.model_dump_json(),
                    record.id,
                ),
            )
        return record

    def stats(self) -> RegistryStats:
        presets = self.list_all()
        engines: dict[str, int] = {}
        gpus: set[str] = set()
        models: set[str] = set()
        verified = 0
        for p in presets:
            engines[p.config.engine] = engines.get(p.config.engine, 0) + 1
            models.add(p.model.name)
            for g in p.hardware.gpus:
                gpus.add(g.name)
            if p.verification == "cli_verified":
                verified += 1
        return RegistryStats(
            total_presets=len(presets),
            total_confirmations=sum(p.confirmations for p in presets),
            verified_presets=verified,
            unique_models=len(models),
            unique_gpus=len(gpus),
            engines=engines,
        )

    def facets(self) -> FacetsResponse:
        presets = self.list_all()
        engines = sorted({p.config.engine for p in presets})
        backends = sorted({p.hardware.backend for p in presets})
        models = sorted({p.model.name for p in presets})
        gpus = sorted({g.name for p in presets for g in p.hardware.gpus})
        quants = sorted({p.model.quant for p in presets})
        tags = sorted({t for p in presets for t in p.tags})
        return FacetsResponse(
            engines=engines,
            backends=backends,
            models=models,
            gpus=gpus,
            quants=quants,
            tags=tags,
        )
