export type EngineKind = "llama.cpp" | "vllm" | "mlx";
export type BenchmarkDatasetKind = "wikitext-2" | "ruler" | "random" | "llama-bench" | "vllm-random";
export type CaptureMethodKind = "llama_bench" | "vllm_bench" | "live_server_probe" | "dry_run" | "seed";
export type GoalKind = "balanced" | "max_tg" | "max_pp" | "max_ctx" | "max_eff";
export type FitStatus =
  | "exact_match"
  | "fits_vram"
  | "hybrid_offload"
  | "tight"
  | "insufficient";

export interface GPUDevice {
  name: string;
  vendor: "nvidia" | "amd" | "apple" | "intel" | "cpu";
  vram_gb: number;
  count: number;
  bandwidth_gb_s?: number | null;
}

export interface HardwareProfile {
  summary: string;
  gpus: GPUDevice[];
  unified_memory: boolean;
  total_vram_gb: number;
  system_ram_gb: number;
  cpu: string;
  cpu_cores?: number | null;
  cpu_threads?: number | null;
  cpu_simd?: string[];
  os: "linux" | "macos" | "windows";
  backend: "cuda" | "metal" | "vulkan" | "rocm" | "sycl" | "cpu";
  driver_version?: string | null;
}

export interface ModelSpec {
  name: string;
  hf_repo: string;
  filename?: string | null;
  params_b: number;
  active_params_b?: number | null;
  architecture: "dense" | "moe" | "hybrid";
  quant: string;
  file_size_gb: number;
}

export interface EngineConfig {
  engine: EngineKind;
  engine_version: string;
  ctx_size: number;
  gpu_layers?: number | null;
  threads?: number | null;
  batch_size?: number | null;
  ubatch_size?: number | null;
  flash_attn: boolean;
  kv_cache_k?: string | null;
  kv_cache_v?: string | null;
  tensor_split?: string | null;
  tensor_parallel?: number | null;
  override_tensors: string[];
  gpu_memory_utilization?: number | null;
  extra_flags: string[];
  sampling: Record<string, number | string>;
}

export interface ContextPoint {
  ctx_tokens: number;
  pp_tps: number;
  tg_tps: number;
}

export interface EnvironmentState {
  power_mode: "ac" | "battery" | "low_power_mode" | "unknown";
  power_tier?: "stock" | "eco" | "battery" | "low_power" | "unknown";
  power_limit_watts?: number | null;
  default_power_limit_watts?: number | null;
  thermal_state: "nominal" | "fair" | "serious" | "critical" | "unknown";
  gpu_temp_c?: number | null;
  cpu_load_1m?: number | null;
  cpu_cores?: number | null;
  host_busy: boolean;
}

export interface PresetObservation {
  author: string;
  author_verified?: boolean;
  hardware_fingerprint?: string | null;
  engine_version: string;
  pp_tps: number;
  tg_tps: number;
  peak_vram_gb: number;
  power_watts?: number | null;
  delta_power_watts?: number | null;
  tokens_per_watt?: number | null;
  power_limit_watts?: number | null;
  power_mode: string;
  power_tier: string;
  thermal_state: string;
  gpu_temp_c?: number | null;
  host_busy: boolean;
  sanity_passed?: boolean | null;
  benchmark_dataset?: BenchmarkDatasetKind | null;
  capture_method?: CaptureMethodKind | null;
  ttft_ms?: number | null;
  niah_recall?: number | null;
  is_clean: boolean;
  captured_at: string;
}

export interface DatasetSummary {
  dataset: string;
  capture_method?: CaptureMethodKind | null;
  runs: number;
  clean_runs: number;
  tg_tps: number;
  pp_tps: number;
  peak_vram_gb: number;
  power_watts?: number | null;
  tokens_per_watt?: number | null;
  ttft_ms?: number | null;
  niah_recall?: number | null;
  tg_delta_pct?: number | null;
  pp_delta_pct?: number | null;
}

export interface EcoSummary {
  tier: string;
  runs: number;
  tg_tps: number;
  pp_tps: number;
  power_watts?: number | null;
  tokens_per_watt?: number | null;
  power_limit_watts?: number | null;
}

export interface BuildSummary {
  engine_version: string;
  build_label: string;
  runs: number;
  clean_runs: number;
  tg_tps: number;
  pp_tps: number;
  peak_vram_gb: number;
  power_watts?: number | null;
  tokens_per_watt?: number | null;
  tg_delta_pct?: number | null;
  pp_delta_pct?: number | null;
  is_latest: boolean;
}

export interface BenchmarkMetrics {
  pp_tps: number;
  tg_tps: number;
  pp_tps_std?: number | null;
  tg_tps_std?: number | null;
  pp_tps_iqr?: number | null;
  tg_tps_iqr?: number | null;
  ttft_ms?: number | null;
  ttft_p95_ms?: number | null;
  tpot_ms?: number | null;
  itl_p50_ms?: number | null;
  itl_p95_ms?: number | null;
  peak_vram_gb: number;
  peak_ram_gb?: number | null;
  memory_source?: string | null;
  power_watts?: number | null;
  idle_power_watts?: number | null;
  delta_power_watts?: number | null;
  power_source?: string | null;
  tokens_per_watt?: number | null;
  joules_per_token?: number | null;
  prompt_tokens: number;
  gen_tokens: number;
  profile?: "quick" | "full" | "custom" | null;
  benchmark_dataset?: "wikitext-2" | "ruler" | "random" | "llama-bench" | "vllm-random" | null;
  trials?: number;
  concurrency?: number;
  aggregate_tg_tps?: number | null;
  perplexity?: number | null;
  perplexity_std?: number | null;
  kl_divergence?: number | null;
  niah_recall?: number | null;
  niah_ctx_tokens?: number | null;
  sanity_passed?: boolean | null;
  sanity_note?: string | null;
  environment?: EnvironmentState | null;
  context_curve: ContextPoint[];
}

export interface ClientAttestation {
  client_version: string;
  capture_method: "llama_bench" | "vllm_bench" | "live_server_probe" | "dry_run" | "seed";
  config_source:
    | "live_server"
    | "process_inspect"
    | "wrapped_cmd"
    | "gguf_header"
    | "ini_file"
    | "yaml_file"
    | "seed";
  hardware_fingerprint: string;
  payload_sha256: string;
  raw_command?: string | null;
  captured_at: string;
}

export interface PresetRecord {
  id: string;
  slug: string;
  config_fingerprint?: string | null;
  confirmations: number;
  observations?: PresetObservation[];
  eco_summary?: EcoSummary | null;
  build_summaries?: BuildSummary[];
  dataset_summaries?: DatasetSummary[];
  title: string;
  author: string;
  author_verified?: boolean;
  verification: "cli_verified" | "community";
  upvotes: number;
  upvoted_by?: string[];
  hardware: HardwareProfile;
  model: ModelSpec;
  config: EngineConfig;
  metrics: BenchmarkMetrics;
  attestation?: ClientAttestation | null;
  notes: string;
  tags: string[];
  created_at: string;
  updated_at: string;
}

export interface FitAssessment {
  status: FitStatus;
  score: number;
  reason: string;
  vram_headroom_gb?: number | null;
}

export interface MatchedPreset {
  preset: PresetRecord;
  fit: FitAssessment;
  quick_command: string;
}

export interface RecommendationCard {
  category: "best_overall" | "fastest_decode" | "biggest_brain";
  label: string;
  why: string;
  preset: PresetRecord;
  fit: FitAssessment;
  quick_command: string;
}

export interface RecommendationBundle {
  total_fitting: number;
  picks: RecommendationCard[];
}

export interface PresetExportBundle {
  primary_format: string;
  formats: Record<string, string>;
}

export interface RegistryStats {
  total_presets: number;
  total_confirmations?: number;
  verified_presets: number;
  unique_models: number;
  unique_gpus: number;
  engines: Record<string, number>;
}

export interface AuthUser {
  authenticated: boolean;
  username: string | null;
  avatar_url?: string | null;
  oauth_enabled: boolean;
  hf_auth_required: boolean;
  login_url: string;
  logout_url: string;
}

export interface FilterState {
  gpu_query: string;
  vram_gb: string;
  ram_gb: string;
  os: string;
  unified_memory: "" | "true" | "false";
  engine: "" | EngineKind;
  dataset: "" | BenchmarkDatasetKind;
  backend: string;
  model_query: string;
  min_ctx: string;
  goal: GoalKind;
  verified_only: boolean;
  hide_oom: boolean;
}
