import type {
  AuthUser,
  FilterState,
  HardwareProfile,
  MatchedPreset,
  PresetExportBundle,
  PresetRecord,
  RecommendationBundle,
  RegistryStats,
} from "./types";

const BASE = "/api";

async function jsonFetch<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, { credentials: "include", ...init });
  if (!res.ok) {
    const body = await res.text();
    throw new Error(`HTTP ${res.status}: ${body}`);
  }
  return (await res.json()) as T;
}

export function fetchCurrentUser(): Promise<AuthUser> {
  return jsonFetch<AuthUser>(`${BASE}/me`);
}

export function fetchStats(): Promise<RegistryStats> {
  return jsonFetch<RegistryStats>(`${BASE}/stats`);
}

export function fetchLocalHardware(): Promise<HardwareProfile> {
  return jsonFetch<HardwareProfile>(`${BASE}/local-hardware`);
}

function buildFilterParams(filters: FilterState): URLSearchParams {
  const params = new URLSearchParams();
  if (filters.gpu_query.trim()) params.set("gpu_query", filters.gpu_query.trim());
  if (filters.vram_gb.trim()) params.set("vram_gb", filters.vram_gb.trim());
  if (filters.ram_gb.trim()) params.set("ram_gb", filters.ram_gb.trim());
  if (filters.os) params.set("os", filters.os);
  if (filters.unified_memory) params.set("unified_memory", filters.unified_memory);
  if (filters.engine) params.set("engine", filters.engine);
  if (filters.dataset) params.set("dataset", filters.dataset);
  if (filters.backend) params.set("backend", filters.backend);
  if (filters.model_query.trim()) params.set("model_query", filters.model_query.trim());
  if (filters.min_ctx.trim()) params.set("min_ctx", filters.min_ctx.trim());
  if (filters.verified_only) params.set("verified_only", "true");
  params.set("goal", filters.goal);
  return params;
}

export function fetchPresets(filters: FilterState): Promise<MatchedPreset[]> {
  const params = buildFilterParams(filters);
  params.set("include_insufficient", filters.hide_oom ? "false" : "true");
  return jsonFetch<MatchedPreset[]>(`${BASE}/presets?${params.toString()}`);
}

export function fetchRecommendations(filters: FilterState): Promise<RecommendationBundle> {
  const params = buildFilterParams(filters);
  return jsonFetch<RecommendationBundle>(`${BASE}/recommend?${params.toString()}`);
}

export function fetchPresetExport(id: string): Promise<PresetExportBundle> {
  return jsonFetch<PresetExportBundle>(`${BASE}/presets/${encodeURIComponent(id)}/export`);
}

export function upvotePreset(id: string): Promise<PresetRecord> {
  return jsonFetch<PresetRecord>(`${BASE}/presets/${encodeURIComponent(id)}/upvote`, {
    method: "POST",
  });
}
