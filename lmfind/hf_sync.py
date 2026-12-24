"""Hugging Face Dataset repo persistence, HF model repo verification, and hosted-mode guards."""

from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from collections import deque
from typing import TYPE_CHECKING

import httpx

from lmfind.schemas import PresetRecord, normalize_hf_repo

if TYPE_CHECKING:
    from lmfind.db import PresetStore

logger = logging.getLogger("lmfind.hf_sync")

_TRUE_VALUES = {"1", "true", "yes", "on"}
_HF_EXISTS_CACHE: dict[str, tuple[float, bool, str]] = {}
_HF_EXISTS_TTL_S = 600.0
_HF_EXISTS_LOCK = threading.Lock()
_HF_USER_CACHE: dict[str, tuple[float, str]] = {}
_HF_USER_TTL_S = 300.0
_HF_USER_LOCK = threading.Lock()


def is_hosted_mode() -> bool:
    """Return True when running on Hugging Face Spaces or an explicitly hosted server."""
    if os.environ.get("SPACE_ID"):
        return True
    return os.environ.get("LMFIND_HOSTED", "").strip().lower() in _TRUE_VALUES


def should_verify_hf_remote() -> bool:
    """Return True when POST /api/presets should check huggingface.co/api/models/<repo>."""
    raw = os.environ.get("LMFIND_VERIFY_HF_REMOTE")
    if raw is not None:
        return raw.strip().lower() in _TRUE_VALUES
    return is_hosted_mode()


def should_require_hf_auth() -> bool:
    """Return True when POST /api/presets requires a verified Hugging Face user token."""
    raw = os.environ.get("LMFIND_REQUIRE_HF_AUTH")
    if raw is not None:
        return raw.strip().lower() in _TRUE_VALUES
    return is_hosted_mode()


def should_seed_demo() -> bool:
    """Return True when empty databases should be seeded with demo presets (False in hosted prod)."""
    raw = os.environ.get("LMFIND_SEED_DEMO")
    if raw is not None:
        return raw.strip().lower() in _TRUE_VALUES
    return not is_hosted_mode()


def verify_hf_user_token(token: str, timeout_s: float = 5.0) -> tuple[bool, str]:
    """Verify a contributor's Hugging Face token via whoami-v2 and return their canonical HF username.

    Only hashes the token in memory for caching; raw tokens are never logged or stored.
    """
    tok = (token or "").strip()
    if not tok:
        return False, "Missing Hugging Face token. Run `hf auth login` or set HF_TOKEN."

    cache_key = hashlib.sha256(tok.encode("utf-8")).hexdigest()
    now = time.monotonic()
    with _HF_USER_LOCK:
        cached = _HF_USER_CACHE.get(cache_key)
        if cached and (now - cached[0]) < _HF_USER_TTL_S:
            return True, cached[1]

    try:
        resp = httpx.get(
            "https://huggingface.co/api/whoami-v2",
            headers={
                "Authorization": f"Bearer {tok}",
                "User-Agent": "lmfind-registry/0.1",
            },
            timeout=timeout_s,
        )
        if resp.status_code == 200:
            data = resp.json()
            username = str(data.get("name") or "").strip()
            if not username:
                return False, "Hugging Face token did not resolve to a valid user account."
            with _HF_USER_LOCK:
                _HF_USER_CACHE[cache_key] = (now, username)
            return True, username
        if resp.status_code in (401, 403):
            return (
                False,
                "Invalid or expired Hugging Face token. Run `hf auth login` (a free read-only token works) and retry.",
            )
        return False, f"Hugging Face auth service returned HTTP {resp.status_code}; please retry."
    except Exception as exc:
        logger.warning("HF whoami verification failed: %s", exc)
        return False, "Could not reach Hugging Face to verify your identity; please retry."


def verify_hf_repo_exists(hf_repo: str, timeout_s: float = 4.0) -> tuple[bool, str]:
    """Check whether `owner/repo` exists as a public model repository on Hugging Face.

    Results are cached for 10 minutes. Transient network/5xx errors fail open so HF API
    hiccups do not break live submissions, while 401/403/404 cleanly reject typos/private repos.
    """
    norm = normalize_hf_repo(hf_repo)
    now = time.monotonic()
    with _HF_EXISTS_LOCK:
        cached = _HF_EXISTS_CACHE.get(norm)
        if cached and (now - cached[0]) < _HF_EXISTS_TTL_S:
            return cached[1], cached[2]

    url = f"https://huggingface.co/api/models/{norm}"
    headers = {"User-Agent": "lmfind-registry/0.1"}
    token = os.environ.get("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        resp = httpx.head(url, headers=headers, timeout=timeout_s, follow_redirects=True)
        if resp.status_code == 405:
            resp = httpx.get(url, headers=headers, timeout=timeout_s, follow_redirects=True)
        if resp.status_code == 200:
            result = (True, "ok")
        elif resp.status_code in (401, 403, 404):
            result = (
                False,
                f"Hugging Face model repository '{norm}' was not found or is not public (HTTP {resp.status_code}).",
            )
        else:
            # Fail open on transient 429/5xx from HF Hub
            return True, f"hf_api_status_{resp.status_code}_skipped"
    except Exception as exc:
        logger.warning("HF repo existence check skipped due to network error for %s: %s", norm, exc)
        return True, "hf_api_unreachable_skipped"

    with _HF_EXISTS_LOCK:
        _HF_EXISTS_CACHE[norm] = (now, result[0], result[1])
    return result


def clear_hf_repo_cache() -> None:
    with _HF_EXISTS_LOCK:
        _HF_EXISTS_CACHE.clear()
    with _HF_USER_LOCK:
        _HF_USER_CACHE.clear()


def export_store_to_jsonl(store: PresetStore) -> str:
    """Serialize all presets in deterministic ID order as JSONL (1 PresetRecord per line)."""
    records = sorted(store.list_all(), key=lambda r: r.id)
    return "\n".join(r.model_dump_json() for r in records) + ("\n" if records else "")


def import_jsonl_into_store(store: PresetStore, text: str) -> int:
    """Load JSONL lines into `store`, returning the number of imported records."""
    loaded = 0
    for line_no, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        try:
            record = PresetRecord.model_validate_json(line)
            store.upsert_synced_record(record)
            loaded += 1
        except Exception as exc:
            logger.warning("Skipping invalid preset JSONL line %d: %s", line_no, exc)
    return loaded


class HFDatasetSyncer:
    """Persist SQLite presets to a free Hugging Face Dataset repo (`presets.jsonl`).

    Enabled automatically when `LMFIND_HF_DATASET_REPO` is set (and `HF_TOKEN` is set for writes).
    """

    def __init__(
        self,
        repo_id: str | None = None,
        token: str | None = None,
        filename: str = "presets.jsonl",
        debounce_s: float = 2.0,
    ) -> None:
        self.repo_id = (repo_id or "").strip() or None
        self.token = (token or "").strip() or None
        self.filename = filename.strip() or "presets.jsonl"
        self.debounce_s = max(0.0, debounce_s)
        self._lock = threading.Lock()
        self._timer: threading.Timer | None = None
        self._pending_reason: str = "update"
        self.last_sync_ok: bool | None = None
        self.last_error: str | None = None

    @classmethod
    def from_env(cls) -> HFDatasetSyncer:
        return cls(
            repo_id=os.environ.get("LMFIND_HF_DATASET_REPO"),
            token=os.environ.get("HF_TOKEN"),
            filename=os.environ.get("LMFIND_HF_DATASET_FILE", "presets.jsonl"),
        )

    @property
    def enabled(self) -> bool:
        return bool(self.repo_id)

    @property
    def can_write(self) -> bool:
        return bool(self.repo_id and self.token)

    def pull_initial(self, store: PresetStore) -> int:
        """Download `presets.jsonl` from the configured HF Dataset repo into `store`."""
        if not self.repo_id:
            return 0
        try:
            from huggingface_hub import hf_hub_download

            local_path = hf_hub_download(
                repo_id=self.repo_id,
                filename=self.filename,
                repo_type="dataset",
                token=self.token,
                force_download=True,
            )
            with open(local_path, "r", encoding="utf-8") as fh:
                content = fh.read()
            loaded = import_jsonl_into_store(store, content)
            self.last_sync_ok = True
            self.last_error = None
            logger.info("Hydrated %d presets from HF dataset %s/%s", loaded, self.repo_id, self.filename)
            return loaded
        except Exception as exc:
            # First run on a brand-new empty dataset repo will 404 on presets.jsonl — that's expected
            self.last_error = str(exc)
            logger.info("HF dataset pull skipped/empty for %s/%s: %s", self.repo_id, self.filename, exc)
            return 0

    def push_now(self, store: PresetStore, reason: str = "sync") -> bool:
        """Synchronously upload the full `presets.jsonl` snapshot to the HF Dataset repo."""
        if not self.can_write or not self.repo_id:
            return False
        try:
            from huggingface_hub import HfApi

            payload_bytes = export_store_to_jsonl(store).encode("utf-8")
            api = HfApi(token=self.token)
            api.upload_file(
                path_or_fileobj=payload_bytes,
                path_in_repo=self.filename,
                repo_id=self.repo_id,
                repo_type="dataset",
                commit_message=f"lmfind: {reason}",
            )
            self.last_sync_ok = True
            self.last_error = None
            logger.info("Synced %s to HF dataset %s (%s)", self.filename, self.repo_id, reason)
            return True
        except Exception as exc:
            self.last_sync_ok = False
            self.last_error = str(exc)
            logger.warning("Failed to sync %s to HF dataset %s: %s", self.filename, self.repo_id, exc)
            return False

    def schedule_push(self, store: PresetStore, reason: str = "update") -> None:
        """Coalesce rapid writes into one background HF Dataset commit."""
        if not self.can_write:
            return
        with self._lock:
            self._pending_reason = reason
            if self._timer is not None:
                self._timer.cancel()

            def _run() -> None:
                with self._lock:
                    r = self._pending_reason
                    self._timer = None
                self.push_now(store, reason=r)

            if self.debounce_s <= 0:
                t = threading.Thread(target=_run, daemon=True)
                t.start()
            else:
                timer = threading.Timer(self.debounce_s, _run)
                timer.daemon = True
                self._timer = timer
                timer.start()


class SlidingWindowRateLimiter:
    """Lightweight in-memory per-IP rate limiter for public hosted Space write endpoints."""

    def __init__(self, max_requests: int, window_seconds: float) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            q = self._hits.setdefault(key, deque())
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= self.max_requests:
                return False
            q.append(now)
            return True
