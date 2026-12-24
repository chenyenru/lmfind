import { useCallback, useEffect, useState } from "react";
import { Check, Copy, Info, Terminal } from "lucide-react";
import { fetchCurrentUser, fetchPresets, fetchRecommendations, fetchStats } from "./api";
import { HardwareMatcherBar } from "./components/HardwareMatcherBar";
import { Header } from "./components/Header";
import { PresetDetailDrawer } from "./components/PresetDetailDrawer";
import { PresetTable } from "./components/PresetTable";
import { SubmitPresetModal } from "./components/SubmitPresetModal";
import { TopPicksStrip } from "./components/TopPicksStrip";
import type {
  AuthUser,
  FilterState,
  MatchedPreset,
  PresetRecord,
  RecommendationBundle,
  RegistryStats,
} from "./types";

const DEFAULT_FILTERS: FilterState = {
  gpu_query: "",
  vram_gb: "",
  ram_gb: "",
  os: "",
  unified_memory: "",
  engine: "",
  dataset: "",
  backend: "",
  model_query: "",
  min_ctx: "",
  goal: "balanced",
  verified_only: false,
  hide_oom: false,
};

export default function App() {
  const [filters, setFilters] = useState<FilterState>(DEFAULT_FILTERS);
  const [stats, setStats] = useState<RegistryStats | null>(null);
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [items, setItems] = useState<MatchedPreset[]>([]);
  const [recs, setRecs] = useState<RecommendationBundle | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [selected, setSelected] = useState<MatchedPreset | null>(null);
  const [submitOpen, setSubmitOpen] = useState(false);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  const isLocalHost = ["127.0.0.1", "localhost", "::1"].includes(window.location.hostname);
  const cliPrefix = isLocalHost
    ? "uv run lmfind"
    : "uvx --from git+https://github.com/chenyenru/lmfind lmfind";
  const captureCmd = `${cliPrefix} capture --hf-repo unsloth/Qwen3-8B-GGUF`;
  const benchCmd = `${cliPrefix} bench --hf-repo unsloth/Qwen3-30B-A3B-GGUF -- llama-server -m ./model.gguf -c 32768 -ngl 99 -fa on -ctk q8_0`;

  const copySnippet = async (key: string, text: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedKey(key);
    window.setTimeout(() => setCopiedKey(null), 1600);
  };

  const loadData = useCallback(async (f: FilterState) => {
    setLoading(true);
    setError(null);
    try {
      const [listRes, recRes, statsRes] = await Promise.all([
        fetchPresets(f),
        fetchRecommendations(f),
        fetchStats(),
      ]);
      setItems(listRes);
      setRecs(recRes);
      setStats(statsRes);
    } catch (err) {
      setError(
        err instanceof Error
          ? `${err.message} — is the FastAPI backend running on :8000?`
          : "Failed to load presets"
      );
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    fetchCurrentUser()
      .then(setAuthUser)
      .catch(() => setAuthUser(null));
  }, []);

  useEffect(() => {
    const timer = window.setTimeout(() => {
      void loadData(filters);
    }, 120);
    return () => window.clearTimeout(timer);
  }, [filters, loadData]);

  const handleUpvoted = (updated: PresetRecord) => {
    setItems((prev) =>
      prev.map((m) => (m.preset.id === updated.id ? { ...m, preset: updated } : m))
    );
    setSelected((prev) =>
      prev && prev.preset.id === updated.id ? { ...prev, preset: updated } : prev
    );
  };

  const handleCreated = () => {
    void loadData(filters);
  };

  const rigSummary =
    [
      filters.gpu_query.trim(),
      filters.vram_gb.trim() ? `${filters.vram_gb.trim()} GB VRAM` : "",
      filters.ram_gb.trim() ? `${filters.ram_gb.trim()} GB RAM` : "",
    ]
      .filter(Boolean)
      .join(" · ") || "All Community Setups";

  return (
    <div className="app-shell">
      <Header stats={stats} authUser={authUser} onOpenSubmit={() => setSubmitOpen(true)} />

      <HardwareMatcherBar
        filters={filters}
        onChange={setFilters}
        onReset={() => setFilters(DEFAULT_FILTERS)}
      />

      {error && <div className="error-banner">{error}</div>}

      <TopPicksStrip bundle={recs} rigSummary={rigSummary} onInspect={setSelected} />

      <div
        style={{
          marginTop: 18,
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 10,
          flexWrap: "wrap",
          fontSize: 12.5,
          color: "var(--text-muted)",
        }}
      >
        <span>
          All <strong className="mono">{items.length}</strong> community setups — click the copy
          icon to grab a launch command or click a row for deep telemetry
        </span>
        <span
          className="method-note"
          title="Bare-metal llama-bench measures pure C++ kernel speed without HTTP/chat-template overhead, whereas live server probes (wikitext-2, ruler, random) include end-to-end serving latency. Engines also use different quant formats (GGUF vs. FP8 vs. MLX)."
        >
          <Info size={12} />
          <span>
            Comparing engines: <strong className="mono">llama-bench</strong> is bare-metal;{" "}
            <strong className="mono">live</strong> probes include HTTP serving overhead; quant formats differ across engines.
          </span>
        </span>
      </div>

      <PresetTable
        items={items}
        loading={loading}
        rigSummary={rigSummary}
        onSelect={setSelected}
        onResetFilters={() => setFilters(DEFAULT_FILTERS)}
        onOpenSubmit={() => setSubmitOpen(true)}
      />

      <section className="contribute-card">
        <div className="contribute-head">
          <div>
            <h3>Contribute your setup &amp; model benchmarks</h3>
            <p>
              lmfind only lists real, client-attested hardware runs — zero dummy data. Sign in once
              with a free read-only Hugging Face token, then run one zero-install command to add
              your setup, model, or engine build.
            </p>
          </div>
          <button
            type="button"
            className="btn btn-primary btn-sm"
            onClick={() => setSubmitOpen(true)}
          >
            <Terminal size={13} />
            Customize CLI Command
          </button>
        </div>

        <div className="contribute-grid">
          <div className="contribute-step">
            <div className="contribute-step-top">
              <span className="mono contribute-step-label">1. ONE-TIME HF LOGIN</span>
              <button
                type="button"
                className="btn btn-sm"
                style={{ padding: "2px 7px", fontSize: 11 }}
                onClick={() => void copySnippet("login", "uvx hf auth login")}
              >
                {copiedKey === "login" ? <Check size={11} /> : <Copy size={11} />}
                {copiedKey === "login" ? "Copied" : "Copy"}
              </button>
            </div>
            <div className="pick-cmd mono" title="uvx hf auth login">
              uvx hf auth login
            </div>
            <span className="contribute-hint">
              Verifies your HF username server-side (read-only token works).
            </span>
          </div>

          <div className="contribute-step">
            <div className="contribute-step-top">
              <span className="mono contribute-step-label">2A. CAPTURE RUNNING SERVER</span>
              <button
                type="button"
                className="btn btn-sm"
                style={{ padding: "2px 7px", fontSize: 11 }}
                onClick={() => void copySnippet("capture", captureCmd)}
              >
                {copiedKey === "capture" ? <Check size={11} /> : <Copy size={11} />}
                {copiedKey === "capture" ? "Copied" : "Copy"}
              </button>
            </div>
            <div className="pick-cmd mono" title={captureCmd}>
              {captureCmd}
            </div>
            <span className="contribute-hint">
              Auto-detects llama-server, Ollama, vLLM, or MLX + GPU/power/VRAM.
            </span>
          </div>

          <div className="contribute-step">
            <div className="contribute-step-top">
              <span className="mono contribute-step-label">2B. WRAP LAUNCH COMMAND</span>
              <button
                type="button"
                className="btn btn-sm"
                style={{ padding: "2px 7px", fontSize: 11 }}
                onClick={() => void copySnippet("bench", benchCmd)}
              >
                {copiedKey === "bench" ? <Check size={11} /> : <Copy size={11} />}
                {copiedKey === "bench" ? "Copied" : "Copy"}
              </button>
            </div>
            <div className="pick-cmd mono" title={benchCmd}>
              {benchCmd}
            </div>
            <span className="contribute-hint">
              Reads GGUF metadata, runs llama-bench across context depths, and uploads.
            </span>
          </div>
        </div>
      </section>

      <PresetDetailDrawer
        item={selected}
        authUser={authUser}
        onClose={() => setSelected(null)}
        onUpvoted={handleUpvoted}
      />

      <SubmitPresetModal
        open={submitOpen}
        initialCount={stats?.total_presets ?? items.length}
        initialConfirmations={stats?.total_confirmations ?? 0}
        onClose={() => setSubmitOpen(false)}
        onNewSubmission={handleCreated}
      />
    </div>
  );
}
