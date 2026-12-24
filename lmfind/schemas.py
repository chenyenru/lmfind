"""Shared Pydantic v2 schemas for lmfind API, database, and CLI."""

from __future__ import annotations

from datetime import datetime, timezone
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")
_DISALLOWED_HF_OWNERS = {"local", "ollama", "file", "unknown", "none", "null"}


def normalize_hf_repo(raw: str | None) -> str:
    """Normalize a Hugging Face repo ID or URL into canonical `owner/repo` format."""
    if not raw:
        return ""
    s = raw.strip()
    s = re.sub(r"^https?://(?:www\.)?(?:huggingface\.co|hf\.co)/", "", s, flags=re.IGNORECASE)
    s = re.sub(r"^(?:huggingface\.co|hf\.co)/", "", s, flags=re.IGNORECASE)
    # Strip tree/blob/resolve subpath if a user pasted a file URL
    parts = [p for p in s.split("/") if p]
    if len(parts) >= 2:
        s = f"{parts[0]}/{parts[1]}"
    # Strip trailing `:QUANT` selector (e.g. `unsloth/Qwen3-8B-GGUF:Q4_K_M`)
    if ":" in s:
        s = s.split(":", 1)[0]
    return s.strip().rstrip("/")


def is_valid_hf_repo(raw: str | None) -> bool:
    """Return True iff `raw` normalizes to a valid public Hugging Face `owner/repo`."""
    norm = normalize_hf_repo(raw)
    if not norm or not _HF_REPO_RE.match(norm):
        return False
    owner, repo = norm.split("/", 1)
    if owner.lower() in _DISALLOWED_HF_OWNERS:
        return False
    if repo.lower() in ("", ".", "..", "unknown", "unknown-model"):
        return False
    return True

EngineKind = Literal["llama.cpp", "vllm", "mlx"]
VendorKind = Literal["nvidia", "amd", "apple", "intel", "cpu"]
OSKind = Literal["linux", "macos", "windows"]
BackendKind = Literal["cuda", "metal", "vulkan", "rocm", "sycl", "cpu"]
ArchKind = Literal["dense", "moe", "hybrid"]
VerificationKind = Literal["cli_verified", "community"]
GoalKind = Literal["balanced", "max_tg", "max_pp", "max_ctx", "max_eff"]
FitStatus = Literal["exact_match", "fits_vram", "hybrid_offload", "tight", "insufficient"]
ProbeProfileKind = Literal["quick", "full", "custom"]
BenchmarkDatasetKind = Literal["wikitext-2", "ruler", "random", "llama-bench", "vllm-random"]
LiveDatasetKind = Literal["wikitext-2", "ruler", "random"]
ConfigSourceKind = Literal[
    "live_server",
    "process_inspect",
    "wrapped_cmd",
    "gguf_header",
    "ini_file",
    "yaml_file",
    "seed",
]
CaptureMethodKind = Literal["llama_bench", "vllm_bench", "live_server_probe", "dry_run", "seed"]


class ClientAttestation(BaseModel):
    client_version: str = Field(..., examples=["0.1.0"])
    capture_method: CaptureMethodKind
    config_source: ConfigSourceKind
    hardware_fingerprint: str = Field(..., min_length=8, max_length=64)
    payload_sha256: str = Field(..., min_length=32, max_length=64)
    raw_command: str | None = None
    captured_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class GPUDevice(BaseModel):
    name: str = Field(..., examples=["NVIDIA GeForce RTX 3090"])
    vendor: VendorKind = "nvidia"
    vram_gb: float = Field(..., ge=0)
    count: int = Field(default=1, ge=1)
    bandwidth_gb_s: float | None = Field(default=None, ge=0)


class HardwareProfile(BaseModel):
    summary: str = Field(..., examples=["1x RTX 3090 (24 GB VRAM) + 64 GB DDR5"])
    gpus: list[GPUDevice] = Field(default_factory=list)
    unified_memory: bool = False
    total_vram_gb: float = Field(..., ge=0)
    system_ram_gb: float = Field(..., ge=0)
    cpu: str = "Unknown CPU"
    cpu_cores: int | None = Field(default=None, ge=1)
    cpu_threads: int | None = Field(default=None, ge=1)
    cpu_simd: list[str] = Field(default_factory=list)
    os: OSKind = "linux"
    backend: BackendKind = "cuda"
    driver_version: str | None = None


class ModelSpec(BaseModel):
    name: str = Field(..., examples=["Qwen3-30B-A3B"])
    hf_repo: str = Field(..., examples=["unsloth/Qwen3-30B-A3B-GGUF"])
    filename: str | None = Field(default=None, examples=["Qwen3-30B-A3B-UD-Q4_K_XL.gguf"])
    params_b: float = Field(..., gt=0)
    active_params_b: float | None = Field(default=None, gt=0)
    architecture: ArchKind = "dense"
    quant: str = Field(..., examples=["Q4_K_M", "UD-Q4_K_XL", "FP8"])
    file_size_gb: float = Field(..., gt=0)


class EngineConfig(BaseModel):
    engine: EngineKind = "llama.cpp"
    engine_version: str = Field(..., examples=["b5412 (a8f3c1e)"])
    ctx_size: int = Field(default=8192, ge=512)
    gpu_layers: int | None = Field(default=99)
    threads: int | None = Field(default=None, ge=1)
    batch_size: int | None = Field(default=None, ge=1)
    ubatch_size: int | None = Field(default=None, ge=1)
    flash_attn: bool = True
    kv_cache_k: str | None = None
    kv_cache_v: str | None = None
    tensor_split: str | None = None
    tensor_parallel: int | None = Field(default=None, ge=1)
    override_tensors: list[str] = Field(default_factory=list)
    gpu_memory_utilization: float | None = Field(default=None, gt=0, le=1.0)
    extra_flags: list[str] = Field(default_factory=list)
    sampling: dict[str, Any] = Field(default_factory=dict)


class ContextPoint(BaseModel):
    ctx_tokens: int = Field(..., ge=0)
    pp_tps: float = Field(..., ge=0)
    tg_tps: float = Field(..., ge=0)


class EnvironmentState(BaseModel):
    power_mode: Literal["ac", "battery", "low_power_mode", "unknown"] = "unknown"
    power_tier: Literal["stock", "eco", "battery", "low_power", "unknown"] = "unknown"
    power_limit_watts: float | None = Field(default=None, ge=0)
    default_power_limit_watts: float | None = Field(default=None, ge=0)
    thermal_state: Literal["nominal", "fair", "serious", "critical", "unknown"] = "unknown"
    gpu_temp_c: float | None = Field(default=None, ge=0)
    cpu_load_1m: float | None = Field(default=None, ge=0)
    cpu_cores: int | None = Field(default=None, ge=1)
    host_busy: bool = False


class PresetObservation(BaseModel):
    author: str = "anonymous"
    author_verified: bool = False
    hardware_fingerprint: str | None = None
    engine_version: str = "unknown"
    pp_tps: float = Field(..., ge=0)
    tg_tps: float = Field(..., ge=0)
    peak_vram_gb: float = Field(..., ge=0)
    power_watts: float | None = Field(default=None, ge=0)
    delta_power_watts: float | None = Field(default=None, ge=0)
    tokens_per_watt: float | None = Field(default=None, ge=0)
    power_limit_watts: float | None = Field(default=None, ge=0)
    power_mode: str = "unknown"
    power_tier: str = "unknown"
    thermal_state: str = "unknown"
    gpu_temp_c: float | None = Field(default=None, ge=0)
    host_busy: bool = False
    sanity_passed: bool | None = None
    benchmark_dataset: BenchmarkDatasetKind | None = None
    capture_method: CaptureMethodKind | None = None
    ttft_ms: float | None = Field(default=None, ge=0)
    niah_recall: float | None = Field(default=None, ge=0, le=1.0)
    is_clean: bool = True
    captured_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DatasetSummary(BaseModel):
    dataset: str
    capture_method: CaptureMethodKind | None = None
    runs: int = 1
    clean_runs: int = 0
    tg_tps: float
    pp_tps: float
    peak_vram_gb: float
    power_watts: float | None = None
    tokens_per_watt: float | None = None
    ttft_ms: float | None = None
    niah_recall: float | None = None
    tg_delta_pct: float | None = None
    pp_delta_pct: float | None = None


class EcoSummary(BaseModel):
    tier: str = "eco"
    runs: int = 1
    tg_tps: float
    pp_tps: float
    power_watts: float | None = None
    tokens_per_watt: float | None = None
    power_limit_watts: float | None = None


class BuildSummary(BaseModel):
    engine_version: str
    build_label: str
    runs: int = 1
    clean_runs: int = 0
    tg_tps: float
    pp_tps: float
    peak_vram_gb: float
    power_watts: float | None = None
    tokens_per_watt: float | None = None
    tg_delta_pct: float | None = None
    pp_delta_pct: float | None = None
    is_latest: bool = False


class BenchmarkMetrics(BaseModel):
    pp_tps: float = Field(..., ge=0, description="Prompt processing tokens/sec (median)")
    tg_tps: float = Field(..., ge=0, description="Token generation tokens/sec (median)")
    pp_tps_std: float | None = Field(default=None, ge=0, description="Std dev of pp_tps across trials")
    tg_tps_std: float | None = Field(default=None, ge=0, description="Std dev of tg_tps across trials")
    pp_tps_iqr: float | None = Field(default=None, ge=0, description="Interquartile range (Q3-Q1) of pp_tps")
    tg_tps_iqr: float | None = Field(default=None, ge=0, description="Interquartile range (Q3-Q1) of tg_tps")
    ttft_ms: float | None = Field(default=None, ge=0, description="Median time to first token in ms")
    ttft_p95_ms: float | None = Field(default=None, ge=0, description="p95 time to first token in ms")
    tpot_ms: float | None = Field(default=None, ge=0, description="Median time per output token in ms")
    itl_p50_ms: float | None = Field(default=None, ge=0, description="Median inter-token latency in ms")
    itl_p95_ms: float | None = Field(default=None, ge=0, description="p95 inter-token latency in ms")
    peak_vram_gb: float = Field(..., ge=0)
    peak_ram_gb: float | None = Field(default=None, ge=0)
    memory_source: str | None = Field(default=None, examples=["nvidia-smi", "macos-vmmap", "macos-footprint", "proc-rss", "estimated"])
    power_watts: float | None = Field(default=None, ge=0)
    idle_power_watts: float | None = Field(default=None, ge=0, description="Pre-run idle baseline watts")
    delta_power_watts: float | None = Field(default=None, ge=0, description="Incremental inference draw (active - idle)")
    power_source: str | None = Field(default=None, examples=["nvidia-smi", "amd-hwmon", "macos-battery", "reported"])
    tokens_per_watt: float | None = Field(default=None, ge=0, description="Decode efficiency (tg_tps / power_watts)")
    joules_per_token: float | None = Field(default=None, ge=0, description="Energy per generated token (power_watts / tg_tps)")
    prompt_tokens: int = Field(default=512, ge=1)
    gen_tokens: int = Field(default=128, ge=1)
    profile: ProbeProfileKind | None = None
    benchmark_dataset: BenchmarkDatasetKind | None = None
    trials: int = Field(default=1, ge=1)
    concurrency: int = Field(default=1, ge=1)
    aggregate_tg_tps: float | None = Field(default=None, ge=0)
    perplexity: float | None = Field(default=None, gt=0, description="WikiText-2 / corpus perplexity")
    perplexity_std: float | None = Field(default=None, ge=0)
    kl_divergence: float | None = Field(default=None, ge=0, description="Mean KL divergence vs FP16/BF16 reference")
    niah_recall: float | None = Field(default=None, ge=0, le=1.0, description="Needle-in-a-Haystack passkey recall (0..1)")
    niah_ctx_tokens: int | None = Field(default=None, ge=0, description="Context depth tested by NIAH")
    sanity_passed: bool | None = None
    sanity_note: str | None = None
    environment: EnvironmentState | None = None
    context_curve: list[ContextPoint] = Field(default_factory=list)


class PresetCreate(BaseModel):
    title: str = Field(..., min_length=4, max_length=140)
    author: str = Field(default="anonymous", min_length=1, max_length=64)
    author_verified: bool = False
    verification: VerificationKind = "community"
    hardware: HardwareProfile
    model: ModelSpec
    config: EngineConfig
    metrics: BenchmarkMetrics
    attestation: ClientAttestation | None = None
    notes: str = ""
    tags: list[str] = Field(default_factory=list)


class PresetRecord(PresetCreate):
    id: str
    slug: str
    config_fingerprint: str | None = None
    confirmations: int = Field(default=1, ge=1)
    confirmed_hw_fingerprints: list[str] = Field(default_factory=list)
    observations: list[PresetObservation] = Field(default_factory=list)
    eco_summary: EcoSummary | None = None
    build_summaries: list[BuildSummary] = Field(default_factory=list)
    dataset_summaries: list[DatasetSummary] = Field(default_factory=list)
    pp_samples: list[float] = Field(default_factory=list)
    tg_samples: list[float] = Field(default_factory=list)
    vram_samples: list[float] = Field(default_factory=list)
    upvotes: int = 0
    upvoted_by: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class MatchRequest(BaseModel):
    gpu_query: str | None = None
    vram_gb: float | None = Field(default=None, ge=0)
    ram_gb: float | None = Field(default=None, ge=0)
    unified_memory: bool | None = None
    os: OSKind | None = None
    backend: BackendKind | None = None
    engine: EngineKind | None = None
    dataset: BenchmarkDatasetKind | None = None
    capture_method: CaptureMethodKind | None = None
    model_query: str | None = None
    quant: str | None = None
    min_ctx: int | None = Field(default=None, ge=0)
    verified_only: bool = False
    goal: GoalKind = "balanced"


class FitAssessment(BaseModel):
    status: FitStatus
    score: float = Field(..., ge=0, le=100)
    reason: str
    vram_headroom_gb: float | None = None


class PresetExportBundle(BaseModel):
    primary_format: str
    formats: dict[str, str]


class MatchedPreset(BaseModel):
    preset: PresetRecord
    fit: FitAssessment
    quick_command: str


class RecommendationCard(BaseModel):
    category: Literal["best_overall", "fastest_decode", "biggest_brain"]
    label: str
    why: str
    preset: PresetRecord
    fit: FitAssessment
    quick_command: str


class RecommendationBundle(BaseModel):
    total_fitting: int
    picks: list[RecommendationCard] = Field(default_factory=list)


class RegistryStats(BaseModel):
    total_presets: int
    total_confirmations: int = 0
    verified_presets: int
    unique_models: int
    unique_gpus: int
    engines: dict[str, int]


class FacetsResponse(BaseModel):
    engines: list[str]
    backends: list[str]
    models: list[str]
    gpus: list[str]
    quants: list[str]
    tags: list[str]
