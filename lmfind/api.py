"""FastAPI application serving the lmfind preset registry API (and optional built UI)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from lmfind import __version__
from lmfind.attestation import synthesize_preset_metadata, verify_client_attestation
from lmfind.db import DEFAULT_DB_PATH, PresetStore
from lmfind.exporters import build_export_bundle, quick_command_for
from lmfind.hardware import detect_hardware
from lmfind.hf_sync import (
    HFDatasetSyncer,
    SlidingWindowRateLimiter,
    is_hosted_mode,
    should_require_hf_auth,
    should_seed_demo,
    should_verify_hf_remote,
    verify_hf_repo_exists,
    verify_hf_user_token,
)
from lmfind.matching import assess_fit, build_recommendations, matches_filters, sort_key_for_goal
from lmfind.schemas import (
    BackendKind,
    BenchmarkDatasetKind,
    CaptureMethodKind,
    EngineKind,
    FacetsResponse,
    GoalKind,
    HardwareProfile,
    MatchedPreset,
    MatchRequest,
    OSKind,
    PresetCreate,
    PresetExportBundle,
    PresetRecord,
    RecommendationBundle,
    RegistryStats,
    is_valid_hf_repo,
)
from lmfind.seed import ensure_seeded


def _client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    if fwd:
        return fwd.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _extract_bearer_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "").strip()
    if auth.lower().startswith("bearer "):
        tok = auth[7:].strip()
        if tok:
            return tok
    alt = request.headers.get("x-hf-token", "").strip()
    return alt or None


def _resolve_oauth_user(request: Request) -> tuple[str | None, str | None]:
    """Extract (username, avatar_url) from Hugging Face Space OAuth session cookie if active."""
    try:
        if "session" not in request.scope:
            return None, None
        from huggingface_hub import parse_huggingface_oauth

        info = parse_huggingface_oauth(request)
        if info and info.user_info and info.user_info.preferred_username:
            return info.user_info.preferred_username, info.user_info.picture
    except Exception:
        return None, None
    return None, None


def create_app(
    db_path: Path | str | None = None,
    seed: bool | None = None,
    hf_syncer: HFDatasetSyncer | None = None,
) -> FastAPI:
    store = PresetStore(db_path or DEFAULT_DB_PATH)
    syncer = hf_syncer if hf_syncer is not None else HFDatasetSyncer.from_env()
    effective_seed = should_seed_demo() if seed is None else seed
    if syncer.enabled:
        loaded = syncer.pull_initial(store)
        if loaded == 0 and effective_seed and store.count() == 0:
            ensure_seeded(store)
            syncer.schedule_push(store, reason="initial seed")
    elif effective_seed:
        ensure_seeded(store)

    submit_limiter = SlidingWindowRateLimiter(max_requests=20, window_seconds=600.0)
    upvote_limiter = SlidingWindowRateLimiter(max_requests=60, window_seconds=600.0)

    app = FastAPI(
        title="lmfind Registry API",
        version=__version__,
        description="Community hardware benchmarks & runnable tuning presets for local LLMs.",
    )
    app.state.store = store
    app.state.hf_syncer = syncer

    oauth_enabled = False
    if is_hosted_mode():
        try:
            from huggingface_hub import attach_huggingface_oauth

            attach_huggingface_oauth(app)
            oauth_enabled = True
        except Exception:
            oauth_enabled = False
    app.state.oauth_enabled = oauth_enabled

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {
            "status": "ok",
            "version": __version__,
            "presets": store.count(),
            "hosted": is_hosted_mode(),
            "hf_sync_enabled": syncer.enabled,
            "hf_dataset_repo": syncer.repo_id,
            "hf_auth_required": should_require_hf_auth(),
            "hf_oauth_enabled": oauth_enabled,
        }

    @app.get("/api/me")
    def current_user(request: Request) -> dict[str, object]:
        username, avatar = _resolve_oauth_user(request)
        if not username:
            bearer = _extract_bearer_token(request)
            if bearer:
                ok, who = verify_hf_user_token(bearer)
                if ok:
                    username = who
        return {
            "authenticated": bool(username),
            "username": username,
            "avatar_url": avatar,
            "oauth_enabled": oauth_enabled,
            "hf_auth_required": should_require_hf_auth(),
            "login_url": "/oauth/huggingface/login",
            "logout_url": "/oauth/huggingface/logout",
        }

    @app.get("/api/stats", response_model=RegistryStats)
    def stats() -> RegistryStats:
        return store.stats()

    @app.get("/api/local-hardware", response_model=HardwareProfile)
    def local_hardware() -> HardwareProfile:
        """Auto-detect the local host rig when running `lmfind serve` locally."""
        if is_hosted_mode():
            raise HTTPException(
                status_code=400,
                detail="Server-side hardware detection is disabled in hosted Space mode. Use browser GPU detection or run `lmfind recommend` locally.",
            )
        return detect_hardware()

    @app.get("/api/facets", response_model=FacetsResponse)
    def facets() -> FacetsResponse:
        return store.facets()

    @app.get("/api/presets", response_model=list[MatchedPreset])
    def list_presets(
        gpu_query: Optional[str] = Query(default=None),
        vram_gb: Optional[float] = Query(default=None, ge=0),
        ram_gb: Optional[float] = Query(default=None, ge=0),
        unified_memory: Optional[bool] = Query(default=None),
        os: Optional[OSKind] = Query(default=None),
        backend: Optional[BackendKind] = Query(default=None),
        engine: Optional[EngineKind] = Query(default=None),
        dataset: Optional[BenchmarkDatasetKind] = Query(default=None),
        capture_method: Optional[CaptureMethodKind] = Query(default=None),
        model_query: Optional[str] = Query(default=None),
        quant: Optional[str] = Query(default=None),
        min_ctx: Optional[int] = Query(default=None, ge=0),
        verified_only: bool = Query(default=False),
        goal: GoalKind = Query(default="balanced"),
        include_insufficient: bool = Query(default=True),
    ) -> list[MatchedPreset]:
        req = MatchRequest(
            gpu_query=gpu_query,
            vram_gb=vram_gb,
            ram_gb=ram_gb,
            unified_memory=unified_memory,
            os=os,
            backend=backend,
            engine=engine,
            dataset=dataset,
            capture_method=capture_method,
            model_query=model_query,
            quant=quant,
            min_ctx=min_ctx,
            verified_only=verified_only,
            goal=goal,
        )
        return _run_match(store, req, include_insufficient=include_insufficient)

    @app.post("/api/match", response_model=list[MatchedPreset])
    def match_presets(
        req: MatchRequest,
        include_insufficient: bool = Query(default=False),
    ) -> list[MatchedPreset]:
        return _run_match(store, req, include_insufficient=include_insufficient)

    @app.get("/api/recommend", response_model=RecommendationBundle)
    def recommend_presets(
        gpu_query: Optional[str] = Query(default=None),
        vram_gb: Optional[float] = Query(default=None, ge=0),
        ram_gb: Optional[float] = Query(default=None, ge=0),
        unified_memory: Optional[bool] = Query(default=None),
        os: Optional[OSKind] = Query(default=None),
        backend: Optional[BackendKind] = Query(default=None),
        engine: Optional[EngineKind] = Query(default=None),
        dataset: Optional[BenchmarkDatasetKind] = Query(default=None),
        capture_method: Optional[CaptureMethodKind] = Query(default=None),
        model_query: Optional[str] = Query(default=None),
        quant: Optional[str] = Query(default=None),
        min_ctx: Optional[int] = Query(default=None, ge=0),
        verified_only: bool = Query(default=False),
        goal: GoalKind = Query(default="balanced"),
    ) -> RecommendationBundle:
        req = MatchRequest(
            gpu_query=gpu_query,
            vram_gb=vram_gb,
            ram_gb=ram_gb,
            unified_memory=unified_memory,
            os=os,
            backend=backend,
            engine=engine,
            dataset=dataset,
            capture_method=capture_method,
            model_query=model_query,
            quant=quant,
            min_ctx=min_ctx,
            verified_only=verified_only,
            goal=goal,
        )
        matched = _run_match(store, req, include_insufficient=False)
        return build_recommendations(matched, goal=goal)

    @app.get("/api/presets/{id_or_slug}", response_model=PresetRecord)
    def get_preset(id_or_slug: str) -> PresetRecord:
        record = store.get(id_or_slug)
        if not record:
            raise HTTPException(status_code=404, detail=f"Preset '{id_or_slug}' not found")
        return record

    @app.get("/api/presets/{id_or_slug}/export", response_model=PresetExportBundle)
    def export_preset(id_or_slug: str) -> PresetExportBundle:
        record = store.get(id_or_slug)
        if not record:
            raise HTTPException(status_code=404, detail=f"Preset '{id_or_slug}' not found")
        return build_export_bundle(record)

    @app.post("/api/presets", response_model=PresetRecord, status_code=201)
    def create_preset(payload: PresetCreate, request: Request) -> PresetRecord:
        if is_hosted_mode() and not submit_limiter.allow(_client_ip(request)):
            raise HTTPException(
                status_code=429,
                detail="Rate limit exceeded for preset submissions. Please retry in a few minutes.",
            )
        ok, reason = verify_client_attestation(payload)
        if not ok:
            raise HTTPException(
                status_code=403,
                detail=(
                    f"{reason} Manual web score entry is disabled — run "
                    "`lmfind capture --submit` or `lmfind bench --submit` from your machine."
                ),
            )
        # Server derives verification tier strictly from attested capture method
        assert payload.attestation is not None
        if payload.attestation.capture_method == "dry_run":
            raise HTTPException(
                status_code=403,
                detail="Dry-run simulated benchmarks cannot be submitted to the registry. Run a real `lmfind capture` or `lmfind bench`.",
            )
        if not is_valid_hf_repo(payload.model.hf_repo):
            raise HTTPException(
                status_code=422,
                detail=(
                    f"Invalid or missing Hugging Face repo ({payload.model.hf_repo!r}). "
                    "A public Hugging Face repository (`owner/repo`) is required so other users can download and run this setup. "
                    "Pass `--hf-repo <owner/repo>` to `lmfind capture` or `lmfind bench`."
                ),
            )
        if should_verify_hf_remote():
            exists, hf_reason = verify_hf_repo_exists(payload.model.hf_repo)
            if not exists:
                raise HTTPException(status_code=422, detail=hf_reason)

        # Always derive contributor identity from verified Hugging Face token when required or supplied
        bearer = _extract_bearer_token(request)
        if should_require_hf_auth() and not bearer:
            raise HTTPException(
                status_code=401,
                detail=(
                    "Hugging Face authentication is required to submit benchmarks. "
                    "Run `hf auth login` locally (a free read-only token works) or set HF_TOKEN, then re-run `lmfind`."
                ),
            )
        if bearer:
            auth_ok, username_or_err = verify_hf_user_token(bearer)
            if not auth_ok:
                raise HTTPException(status_code=401, detail=username_or_err)
            payload.author = username_or_err
            payload.author_verified = True
        else:
            payload.author_verified = False

        if payload.attestation.capture_method in ("llama_bench", "vllm_bench", "live_server_probe"):
            payload.verification = "cli_verified"
        else:
            payload.verification = "community"
        # Overwrite title, notes, and tags strictly from structured verified metadata (zero free text)
        payload.title, payload.notes, payload.tags = synthesize_preset_metadata(payload)
        created = store.create(payload)
        syncer.schedule_push(store, reason=f"submit {created.id}")
        return created

    @app.post("/api/presets/{id_or_slug}/upvote", response_model=PresetRecord)
    def upvote_preset(id_or_slug: str, request: Request) -> PresetRecord:
        if is_hosted_mode() and not upvote_limiter.allow(_client_ip(request)):
            raise HTTPException(status_code=429, detail="Too many upvote requests.")

        voter, _ = _resolve_oauth_user(request)
        if not voter:
            bearer = _extract_bearer_token(request)
            if bearer:
                auth_ok, username_or_err = verify_hf_user_token(bearer)
                if not auth_ok:
                    raise HTTPException(status_code=401, detail=username_or_err)
                voter = username_or_err

        if should_require_hf_auth() and not voter:
            raise HTTPException(
                status_code=401,
                detail="Sign in with Hugging Face to upvote setups (limited to 1 thumbs-up per Hugging Face user).",
            )

        record = store.upvote(id_or_slug, voter=voter)
        if not record:
            raise HTTPException(status_code=404, detail=f"Preset '{id_or_slug}' not found")
        syncer.schedule_push(store, reason=f"upvote {record.id}")
        return record

    # Serve built React frontend if present
    dist_dir = Path(__file__).resolve().parent.parent / "web" / "dist"
    if dist_dir.is_dir():
        app.mount("/", StaticFiles(directory=str(dist_dir), html=True), name="web")

    return app


def _run_match(
    store: PresetStore,
    req: MatchRequest,
    include_insufficient: bool = True,
) -> list[MatchedPreset]:
    matched: list[MatchedPreset] = []
    for preset in store.list_all():
        if not matches_filters(preset, req):
            continue
        fit = assess_fit(preset, req)
        if not include_insufficient and fit.status == "insufficient":
            continue
        matched.append(
            MatchedPreset(
                preset=preset,
                fit=fit,
                quick_command=quick_command_for(preset),
            )
        )
    matched.sort(key=lambda item: sort_key_for_goal(item.preset, item.fit, req.goal), reverse=True)
    return matched


app = create_app()
