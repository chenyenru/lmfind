import { useState } from "react";
import { Award, Brain, Check, Copy, SlidersHorizontal, Users, Zap } from "lucide-react";
import type { MatchedPreset, RecommendationBundle, RecommendationCard } from "../types";

interface Props {
  bundle: RecommendationBundle | null;
  rigSummary: string;
  onInspect: (item: MatchedPreset) => void;
}

const CATEGORY_META: Record<
  RecommendationCard["category"],
  { icon: typeof Award; accent: string }
> = {
  best_overall: { icon: Award, accent: "var(--accent)" },
  fastest_decode: { icon: Zap, accent: "var(--eco)" },
  biggest_brain: { icon: Brain, accent: "var(--green)" },
};

const FIT_GLYPH: Record<string, string> = {
  exact_match: "★ ",
  fits_vram: "✓ ",
  hybrid_offload: "⇄ ",
  tight: "▲ ",
  insufficient: "✕ ",
};

export function TopPicksStrip({ bundle, rigSummary, onInspect }: Props) {
  const [copiedId, setCopiedId] = useState<string | null>(null);

  if (!bundle || bundle.picks.length === 0) return null;

  const copyCmd = async (id: string, cmd: string) => {
    await navigator.clipboard.writeText(cmd);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(null), 1600);
  };

  return (
    <section className="picks-section">
      <div className="picks-header">
        <div>
          <h2>Recommended Setups for {rigSummary}</h2>
        </div>
        <span className="mono" style={{ fontSize: 12, color: "var(--text-dim)" }}>
          {bundle.total_fitting} fitting setups
        </span>
      </div>

      <div className="picks-grid">
        {bundle.picks.map((pick) => {
          const meta = CATEGORY_META[pick.category];
          const Icon = meta.icon;
          const p = pick.preset;
          const isCopied = copiedId === p.id;

          return (
            <article key={`${pick.category}-${p.id}`} className="pick-card">
              <div className="pick-top">
                <span className="pick-badge" style={{ color: meta.accent }}>
                  <Icon size={13} />
                  {pick.label}
                </span>
                <span className={`fit-pill fit-${pick.fit.status}`}>
                  {FIT_GLYPH[pick.fit.status] ?? ""}
                  {pick.fit.status.replace("_", " ").toUpperCase()}
                </span>
              </div>

              <div className="pick-model">
                <strong>{p.model.name}</strong>
                <span className="badge badge-quant">{p.model.quant}</span>
                {((p.dataset_summaries && p.dataset_summaries.length > 0) ||
                  p.metrics.benchmark_dataset ||
                  p.attestation?.capture_method) && (
                  <span
                    className="badge badge-method"
                    title={
                      p.dataset_summaries && p.dataset_summaries.length >= 2
                        ? p.dataset_summaries
                            .map((d) => `${d.dataset}: ${d.tg_tps.toFixed(1)} t/s`)
                            .join(" · ")
                        : "Benchmark method & dataset used to measure this setup"
                    }
                  >
                    {p.dataset_summaries && p.dataset_summaries.length >= 2
                      ? `${p.dataset_summaries.length} datasets`
                      : p.attestation?.capture_method === "llama_bench"
                        ? "llama-bench"
                        : p.attestation?.capture_method === "vllm_bench"
                          ? "vllm-bench"
                          : p.metrics.benchmark_dataset
                            ? `live · ${p.metrics.benchmark_dataset}`
                            : "live probe"}
                  </span>
                )}
              </div>

              <div className="pick-stats">
                <div>
                  <span className="pick-stat-val" style={{ color: "var(--accent)" }}>
                    {p.metrics.tg_tps.toFixed(1)}
                  </span>
                  <span className="pick-stat-lbl">tok/s</span>
                </div>
                <div>
                  <span className="pick-stat-val">{Math.round(p.config.ctx_size / 1024)}k</span>
                  <span className="pick-stat-lbl">
                    ctx{p.config.kv_cache_k ? ` · ${p.config.kv_cache_k}` : ""}
                  </span>
                </div>
                <div>
                  <span className="pick-stat-val">
                    {(p.hardware.backend === "cpu"
                      ? (p.metrics.peak_ram_gb ?? p.metrics.peak_vram_gb)
                      : p.metrics.peak_vram_gb
                    ).toFixed(1)}
                    G
                  </span>
                  <span className="pick-stat-lbl">
                    {p.hardware.backend === "cpu" ? "peak ram" : "peak mem"}
                  </span>
                </div>
              </div>

              <p className="pick-why">{pick.why}</p>

              {p.eco_summary && (
                <div className="eco-callout mono">
                  ◆{" "}
                  {p.eco_summary.tier === "eco"
                    ? `Eco${p.eco_summary.power_limit_watts ? ` ${Math.round(p.eco_summary.power_limit_watts)}W` : ""}`
                    : p.eco_summary.tier === "battery"
                      ? "On Battery"
                      : "Low Power"}
                  : {p.eco_summary.tg_tps.toFixed(1)} t/s
                  {p.eco_summary.power_watts ? ` @ ${Math.round(p.eco_summary.power_watts)}W` : ""}
                  {p.eco_summary.tokens_per_watt
                    ? ` (${p.eco_summary.tokens_per_watt.toFixed(2)} t/s/W)`
                    : ""}
                </div>
              )}

              <div className="pick-cmd mono" title={pick.quick_command}>
                {pick.quick_command}
              </div>

              <div className="pick-actions">
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  style={{ flex: 1, justifyContent: "center" }}
                  onClick={() => void copyCmd(p.id, pick.quick_command)}
                >
                  {isCopied ? <Check size={13} /> : <Copy size={13} />}
                  {isCopied ? "Copied Launch Cmd!" : "Copy Launch Command"}
                </button>
                <button
                  type="button"
                  className="btn btn-sm"
                  onClick={() =>
                    onInspect({
                      preset: p,
                      fit: pick.fit,
                      quick_command: pick.quick_command,
                    })
                  }
                >
                  <SlidersHorizontal size={12} />
                  Details
                </button>
              </div>

              <div className="pick-foot">
                <span>
                  <Users size={11} /> Confirmed on {p.confirmations} setup{p.confirmations === 1 ? "" : "s"}
                </span>
                <span className="mono">lmfind run {p.id}</span>
              </div>
            </article>
          );
        })}
      </div>
    </section>
  );
}
