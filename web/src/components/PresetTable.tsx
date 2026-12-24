import { useState } from "react";
import { Check, CheckCircle2, ChevronRight, Copy, RotateCcw, Terminal, Users } from "lucide-react";
import type { FitStatus, MatchedPreset, PresetObservation } from "../types";

function InlineDotStrip({
  observations,
  medianTg,
}: {
  observations: PresetObservation[];
  medianTg: number;
}) {
  if (observations.length < 2) return null;
  const vals = observations.map((o) => o.tg_tps);
  const minV = Math.min(...vals, medianTg);
  const maxV = Math.max(...vals, medianTg);
  const span = Math.max(maxV - minV, 1);
  const w = 68;
  const h = 14;
  const toX = (v: number) => 5 + ((v - minV) / span) * (w - 10);
  const medX = toX(medianTg);

  return (
    <div
      style={{ display: "flex", justifyContent: "flex-end", marginTop: 3 }}
      title={`${observations.length} user submissions: ${minV.toFixed(1)}–${maxV.toFixed(1)} t/s (clean median ${medianTg.toFixed(1)})`}
    >
      <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true">
        <line x1={4} y1={h / 2} x2={w - 4} y2={h / 2} stroke="#b9b6aa" strokeWidth="1.5" />
        <line x1={medX} y1={1.5} x2={medX} y2={h - 1.5} stroke="#006d5b" strokeWidth="1.6" />
        {observations.map((o, idx) => {
          const cx = toX(o.tg_tps);
          const cy = h / 2;
          if (o.is_clean) {
            return (
              <circle
                key={`${o.author}-${idx}`}
                cx={cx}
                cy={cy}
                r={2.8}
                fill="#006d5b"
                stroke="#ffffff"
                strokeWidth="0.9"
              />
            );
          }
          if (o.power_tier === "eco" || o.power_tier === "battery" || o.power_tier === "low_power") {
            const r = 3.4;
            return (
              <polygon
                key={`${o.author}-${idx}`}
                points={`${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}`}
                fill="#7c2d6e"
                stroke="#ffffff"
                strokeWidth="0.8"
              />
            );
          }
          return (
            <g key={`${o.author}-${idx}`}>
              <line x1={cx - 2.6} y1={cy - 2.6} x2={cx + 2.6} y2={cy + 2.6} stroke="#9f1d22" strokeWidth="1.6" strokeLinecap="round" />
              <line x1={cx + 2.6} y1={cy - 2.6} x2={cx - 2.6} y2={cy + 2.6} stroke="#9f1d22" strokeWidth="1.6" strokeLinecap="round" />
            </g>
          );
        })}
      </svg>
    </div>
  );
}

const FIT_LABELS: Record<FitStatus, string> = {
  exact_match: "★ EXACT",
  fits_vram: "✓ FITS",
  hybrid_offload: "⇄ HYBRID",
  tight: "▲ TIGHT",
  insufficient: "✕ OOM",
};

interface Props {
  items: MatchedPreset[];
  loading: boolean;
  rigSummary?: string;
  onSelect: (item: MatchedPreset) => void;
  onResetFilters?: () => void;
  onOpenSubmit?: () => void;
}

type SortCol = "default" | "ctx" | "pp" | "tg" | "vram" | "fit" | "rigs";

export function PresetTable({
  items,
  loading,
  rigSummary,
  onSelect,
  onResetFilters,
  onOpenSubmit,
}: Props) {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [copiedEmptyCmd, setCopiedEmptyCmd] = useState(false);
  const [sortCol, setSortCol] = useState<SortCol>("default");
  const [sortAsc, setSortAsc] = useState(false);

  const toggleSort = (col: SortCol) => {
    if (sortCol === col) {
      setSortAsc((prev) => !prev);
    } else {
      setSortCol(col);
      setSortAsc(false);
    }
  };

  const sortedItems =
    sortCol === "default"
      ? items
      : [...items].sort((a, b) => {
          const val = (m: MatchedPreset): number => {
            if (sortCol === "ctx") return m.preset.config.ctx_size;
            if (sortCol === "pp") return m.preset.metrics.pp_tps;
            if (sortCol === "tg") return m.preset.metrics.tg_tps;
            if (sortCol === "vram") return m.preset.metrics.peak_vram_gb;
            if (sortCol === "fit") return m.fit.score;
            return m.preset.confirmations;
          };
          return sortAsc ? val(a) - val(b) : val(b) - val(a);
        });

  const sortArrow = (col: SortCol) =>
    sortCol === col ? (sortAsc ? " ↑" : " ↓") : "";

  const handleCopy = async (e: React.MouseEvent, id: string, cmd: string) => {
    e.stopPropagation();
    await navigator.clipboard.writeText(cmd);
    setCopiedId(id);
    window.setTimeout(() => setCopiedId(null), 1500);
  };

  if (loading && items.length === 0) {
    return (
      <div className="table-wrap empty-state">
        Loading verified hardware presets...
      </div>
    );
  }

  if (!loading && items.length === 0) {
    const isLocalHost = ["127.0.0.1", "localhost", "::1"].includes(window.location.hostname);
    const cliPrefix = isLocalHost
      ? "uv run lmfind"
      : "uvx --from git+https://github.com/chenyenru/lmfind lmfind";
    const quickContrib = `uvx hf auth login\n${cliPrefix} capture --hf-repo <owner/repo>`;

    const copyQuickContrib = async () => {
      await navigator.clipboard.writeText(quickContrib);
      setCopiedEmptyCmd(true);
      window.setTimeout(() => setCopiedEmptyCmd(false), 1600);
    };

    return (
      <div className="table-wrap empty-state-rich">
        <div className="empty-state-inner">
          <div className="empty-state-kicker mono">NO VERIFIED CAPTURES YET</div>
          <h3>
            Be the first to benchmark{" "}
            {rigSummary && rigSummary !== "All Community Setups" ? rigSummary : "this setup"}
          </h3>
          <p>
            Every entry in lmfind is a real, client-attested run — no synthetic or manually typed
            scores. Have a running llama-server, Ollama, vLLM, or MLX server on this setup? Submit it
            in two commands (a free read-only Hugging Face token verifies your handle):
          </p>
          <div className="code-block" style={{ textAlign: "left", whiteSpace: "pre-wrap" }}>
            {quickContrib}
          </div>
          <div className="empty-state-actions">
            <button
              type="button"
              className="btn btn-primary btn-sm"
              onClick={() => void copyQuickContrib()}
            >
              {copiedEmptyCmd ? <Check size={13} /> : <Copy size={13} />}
              {copiedEmptyCmd ? "Copied Commands!" : "Copy Contribute Commands"}
            </button>
            {onOpenSubmit && (
              <button type="button" className="btn btn-sm" onClick={onOpenSubmit}>
                <Terminal size={13} />
                Open CLI Builder
              </button>
            )}
            {onResetFilters && (
              <button type="button" className="btn btn-sm" onClick={onResetFilters}>
                <RotateCcw size={13} />
                Show All Community Runs
              </button>
            )}
          </div>
        </div>
      </div>
    );
  }

  return (
    <div className="table-wrap">
      <table className="preset-table">
        <thead>
          <tr>
            <th>Model &amp; Quant</th>
            <th>Hardware Profile</th>
            <th>Engine</th>
            <th className="num" style={{ cursor: "pointer" }} onClick={() => toggleSort("ctx")}>
              Context{sortArrow("ctx")}
            </th>
            <th className="num" style={{ cursor: "pointer" }} onClick={() => toggleSort("pp")}>
              Prefill (PP){sortArrow("pp")}
            </th>
            <th className="num" style={{ cursor: "pointer" }} onClick={() => toggleSort("tg")}>
              Decode (TG){sortArrow("tg")}
            </th>
            <th className="num" style={{ cursor: "pointer" }} onClick={() => toggleSort("vram")}>
              Peak Mem{sortArrow("vram")}
            </th>
            <th style={{ cursor: "pointer" }} onClick={() => toggleSort("fit")}>
              Fit{sortArrow("fit")}
            </th>
            <th className="num" style={{ cursor: "pointer" }} onClick={() => toggleSort("rigs")}>
              Setups{sortArrow("rigs")}
            </th>
            <th />
          </tr>
        </thead>
        <tbody>
          {sortedItems.map((item) => {
            const { preset, fit } = item;
            const engineClass =
              preset.config.engine === "llama.cpp"
                ? "badge-engine-llama"
                : preset.config.engine === "vllm"
                  ? "badge-engine-vllm"
                  : "badge-engine-mlx";

            return (
              <tr
                key={preset.id}
                className={fit.status === "insufficient" ? "oom-row" : ""}
                onClick={() => onSelect(item)}
              >
                <td>
                  <div className="model-cell">
                    <div className="model-title">
                      <span>{preset.model.name}</span>
                      <span className="badge badge-quant">{preset.model.quant}</span>
                      {preset.verification === "cli_verified" && (
                        <span
                          className="badge-verified"
                          title="Benchmarked & fingerprinted via lmfind CLI"
                        >
                          <CheckCircle2 size={14} />
                        </span>
                      )}
                    </div>
                    <div className="subline">
                      <span>
                        {preset.model.architecture === "moe" && preset.model.active_params_b
                          ? `MoE ${preset.model.params_b}B (${preset.model.active_params_b}B active)`
                          : `${preset.model.params_b}B dense`}
                      </span>
                      <span>·</span>
                      <span className="mono">{preset.model.file_size_gb.toFixed(1)} GB file</span>
                      {preset.config.override_tensors.length > 0 && (
                        <>
                          <span>·</span>
                          <span style={{ color: "var(--purple)" }}>-ot offload</span>
                        </>
                      )}
                    </div>
                  </div>
                </td>

                <td>
                  <div className="model-cell">
                    <span>{preset.hardware.summary}</span>
                    <div className="subline">
                      <span className="mono">{preset.hardware.backend.toUpperCase()}</span>
                      <span>·</span>
                      <span>{preset.hardware.os}</span>
                      {preset.hardware.unified_memory ? (
                        <>
                          <span>·</span>
                          <span>unified</span>
                        </>
                      ) : preset.hardware.cpu && preset.hardware.backend !== "cpu" ? (
                        <>
                          <span>·</span>
                          <span>{preset.hardware.cpu}</span>
                        </>
                      ) : null}
                      {preset.hardware.cpu_simd && preset.hardware.cpu_simd.length > 0 && (
                        <>
                          <span>·</span>
                          <span className="mono">{preset.hardware.cpu_simd.slice(0, 2).join("/")}</span>
                        </>
                      )}
                    </div>
                  </div>
                </td>

                <td>
                  <div className="model-cell">
                    <div style={{ display: "flex", alignItems: "center", gap: 5, flexWrap: "wrap" }}>
                      <span className={`badge ${engineClass}`}>{preset.config.engine}</span>
                      {(() => {
                        const dsSummaries = preset.dataset_summaries ?? [];
                        if (dsSummaries.length >= 2) {
                          const tip = dsSummaries
                            .map((d) => `${d.dataset}: ${d.tg_tps.toFixed(1)} t/s TG · ${d.pp_tps.toFixed(0)} t/s PP (${d.runs} run${d.runs === 1 ? "" : "s"})`)
                            .join("\n");
                          return (
                            <span className="badge badge-method" title={tip}>
                              {dsSummaries.length} datasets
                            </span>
                          );
                        }
                        const cm = preset.attestation?.capture_method;
                        const ds = preset.metrics.benchmark_dataset;
                        const label =
                          cm === "llama_bench"
                            ? "llama-bench"
                            : cm === "vllm_bench"
                              ? "vllm-bench"
                              : ds
                                ? `live · ${ds}`
                                : cm === "live_server_probe"
                                  ? "live probe"
                                  : null;
                        if (!label) return null;
                        const tip =
                          cm === "llama_bench"
                            ? "Bare-metal C++ llama-bench (no HTTP/chat-template overhead)"
                            : cm === "vllm_bench"
                              ? "Official `vllm bench serve` (random synthetic dataset)"
                              : `Live HTTP server probe using ${ds ?? "standard"} dataset (includes serving overhead)`;
                        return (
                          <span className="badge badge-method" title={tip}>
                            {label}
                          </span>
                        );
                      })()}
                    </div>
                    <span className="subline mono">{preset.config.engine_version}</span>
                    {preset.build_summaries && preset.build_summaries.length >= 2 && (() => {
                      const latest =
                        preset.build_summaries.find((b) => b.is_latest) ??
                        preset.build_summaries[preset.build_summaries.length - 1];
                      const delta = latest?.tg_delta_pct;
                      const deltaClass =
                        delta == null || Math.abs(delta) < 0.5
                          ? "delta-base"
                          : delta > 0
                            ? "delta-pos"
                            : "delta-neg";
                      const deltaText =
                        delta != null && Math.abs(delta) >= 0.5
                          ? ` · ${delta > 0 ? "▲ +" : "▼ "}${delta.toFixed(1)}%`
                          : "";
                      return (
                        <span
                          className={`build-chip ${deltaClass}`}
                          title={`Comparable across ${preset.build_summaries.length} engine builds (${preset.build_summaries.map((b) => b.build_label).join(" → ")})`}
                        >
                          {preset.build_summaries.length} builds{deltaText}
                        </span>
                      );
                    })()}
                  </div>
                </td>

                <td className="num mono">
                  <div>{Math.round(preset.config.ctx_size / 1024)}k</div>
                  {preset.config.kv_cache_k && (
                    <div className="subline" style={{ justifyContent: "flex-end" }}>
                      KV {preset.config.kv_cache_k}
                    </div>
                  )}
                </td>

                <td className="num mono metric-pp">
                  {preset.metrics.pp_tps.toFixed(0)}{" "}
                  <span style={{ fontSize: 11, color: "var(--text-dim)" }}>t/s</span>
                </td>

                <td className="num mono metric-tg">
                  <div>
                    {preset.metrics.tg_tps.toFixed(1)}{" "}
                    <span style={{ fontSize: 11, color: "var(--text-dim)" }}>t/s</span>
                  </div>
                  {preset.observations && preset.observations.length >= 2 && (
                    <InlineDotStrip
                      observations={preset.observations}
                      medianTg={preset.metrics.tg_tps}
                    />
                  )}
                  {(preset.metrics.tokens_per_watt != null ||
                    (preset.metrics.power_watts != null && preset.metrics.power_watts > 0)) && (
                    <div className="subline" style={{ justifyContent: "flex-end", fontWeight: 400 }}>
                      {(
                        preset.metrics.tokens_per_watt ??
                        preset.metrics.tg_tps / (preset.metrics.power_watts || 1)
                      ).toFixed(2)}{" "}
                      t/s/W
                    </div>
                  )}
                </td>

                <td className="num mono">
                  {preset.hardware.backend === "cpu" ||
                  (preset.metrics.peak_vram_gb === 0 && (preset.metrics.peak_ram_gb ?? 0) > 0) ? (
                    <>
                      <div>{(preset.metrics.peak_ram_gb ?? preset.model.file_size_gb).toFixed(1)} GB</div>
                      <div className="subline" style={{ justifyContent: "flex-end" }}>
                        CPU RAM
                      </div>
                    </>
                  ) : (
                    <>
                      <div>{preset.metrics.peak_vram_gb.toFixed(1)} GB</div>
                      {preset.metrics.peak_ram_gb &&
                        !preset.hardware.unified_memory &&
                        preset.metrics.peak_ram_gb > 5 && (
                          <div className="subline" style={{ justifyContent: "flex-end" }}>
                            +{preset.metrics.peak_ram_gb.toFixed(0)}G RAM
                          </div>
                        )}
                    </>
                  )}
                </td>

                <td>
                  <span className={`fit-pill fit-${fit.status}`} title={fit.reason}>
                    {FIT_LABELS[fit.status]} · {Math.round(fit.score)}
                  </span>
                </td>

                <td className="num mono" style={{ color: "var(--text-muted)" }}>
                  <span
                    style={{ display: "inline-flex", alignItems: "center", gap: 4 }}
                    title={`Confirmed on ${preset.confirmations} setups · ${preset.upvotes} upvotes`}
                  >
                    <Users size={12} />
                    {preset.confirmations}
                  </span>
                </td>

                <td>
                  <div style={{ display: "inline-flex", alignItems: "center", gap: 6 }}>
                    <button
                      type="button"
                      className="btn btn-sm"
                      title="Copy launch command"
                      onClick={(e) => void handleCopy(e, preset.id, item.quick_command)}
                    >
                      {copiedId === preset.id ? <Check size={12} /> : <Copy size={12} />}
                    </button>
                    <ChevronRight size={16} color="var(--text-dim)" />
                  </div>
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}
