import { useEffect, useState } from "react";
import { Check, CheckCircle2, Copy, Download, ExternalLink, LogIn, Terminal, ThumbsUp, X } from "lucide-react";
import { fetchPresetExport, upvotePreset } from "../api";
import type { AuthUser, ContextPoint, MatchedPreset, PresetExportBundle, PresetRecord } from "../types";
import {
  extractBuildLabel,
  extractDatasetLabel,
  SubmissionDatapointsChart,
} from "./SubmissionDatapointsChart";

interface Props {
  item: MatchedPreset | null;
  authUser: AuthUser | null;
  onClose: () => void;
  onUpvoted: (updated: PresetRecord) => void;
}

function ContextCurveChart({ points }: { points: ContextPoint[] }) {
  if (points.length < 2) return null;
  const width = 560;
  const height = 140;
  const padX = 36;
  const padY = 18;
  const maxCtx = Math.max(...points.map((p) => p.ctx_tokens), 1);
  const maxTg = Math.max(...points.map((p) => p.tg_tps), 1);

  const coords = points.map((pt) => {
    const x = padX + (pt.ctx_tokens / maxCtx) * (width - padX * 2);
    const y = height - padY - (pt.tg_tps / maxTg) * (height - padY * 2);
    return { x, y, pt };
  });

  const pathD = coords
    .map((c, idx) => `${idx === 0 ? "M" : "L"} ${c.x.toFixed(1)} ${c.y.toFixed(1)}`)
    .join(" ");

  return (
    <div className="chart-card">
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          fontSize: 11.5,
          color: "var(--text-muted)",
          marginBottom: 6,
        }}
      >
        <span>Decode Speed (TG tok/s) vs. Filled Context</span>
        <span className="mono">
          {points[0].tg_tps.toFixed(1)} → {points[points.length - 1].tg_tps.toFixed(1)} t/s
        </span>
      </div>
      <svg viewBox={`0 0 ${width} ${height}`} style={{ width: "100%", height: "auto" }}>
        <line
          x1={padX}
          y1={height - padY}
          x2={width - padX}
          y2={height - padY}
          stroke="#b9b6aa"
          strokeWidth="1"
        />
        <path d={pathD} fill="none" stroke="#c84b00" strokeWidth="2.5" strokeLinecap="round" />
        {coords.map(({ x, y, pt }) => (
          <g key={pt.ctx_tokens}>
            <circle cx={x} cy={y} r="4.8" fill="#c84b00" stroke="#ffffff" strokeWidth="1.5" />
            <text
              x={x}
              y={y - 9}
              textAnchor="middle"
              fill="#161614"
              fontSize="10.5"
              fontWeight="600"
              fontFamily="JetBrains Mono, monospace"
            >
              {pt.tg_tps.toFixed(1)}
            </text>
            <text
              x={x}
              y={height - 3}
              textAnchor="middle"
              fill="#5f5e57"
              fontSize="10"
              fontFamily="JetBrains Mono, monospace"
            >
              {pt.ctx_tokens === 0 ? "0k" : `${Math.round(pt.ctx_tokens / 1024)}k`}
            </text>
          </g>
        ))}
      </svg>
    </div>
  );
}

export function PresetDetailDrawer({ item, authUser, onClose, onUpvoted }: Props) {
  const [bundle, setBundle] = useState<PresetExportBundle | null>(null);
  const [activeFmt, setActiveFmt] = useState<string>("");
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [voting, setVoting] = useState(false);
  const [voteNotice, setVoteNotice] = useState<string | null>(null);
  const [pinnedObsIdx, setPinnedObsIdx] = useState<number | null>(null);
  const [hoveredObsIdx, setHoveredObsIdx] = useState<number | null>(null);
  const [activeBuildLabel, setActiveBuildLabel] = useState<string | null>(null);
  const [activeDataset, setActiveDataset] = useState<string | null>(null);
  const activeObsIdx = hoveredObsIdx ?? pinnedObsIdx;

  useEffect(() => {
    if (!item) return;
    setBundle(null);
    setPinnedObsIdx(null);
    setHoveredObsIdx(null);
    setActiveBuildLabel(null);
    setActiveDataset(null);
    setVoteNotice(null);
    fetchPresetExport(item.preset.id)
      .then((res) => {
        setBundle(res);
        setActiveFmt(res.primary_format);
      })
      .catch(() => {
        setBundle(null);
      });
  }, [item?.preset.id]);

  if (!item) return null;
  const { preset, fit } = item;
  const exportCode = bundle?.formats[activeFmt] ?? item.quick_command;
  const pullCmd = `lmfind pull ${preset.id}`;

  const copyText = async (text: string, key: string) => {
    await navigator.clipboard.writeText(text);
    setCopiedKey(key);
    window.setTimeout(() => setCopiedKey(null), 1600);
  };

  const downloadActive = () => {
    const ext =
      activeFmt === "preset.ini"
        ? "ini"
        : activeFmt === "config.yaml"
          ? "yaml"
          : activeFmt === "Modelfile"
            ? "Modelfile"
            : "sh";
    const blob = new Blob([exportCode], { type: "text/plain;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `${preset.id}.${ext}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const hasUpvoted = Boolean(
    authUser?.username &&
      preset.upvoted_by?.some((u) => u.toLowerCase() === authUser.username?.toLowerCase())
  );

  const handleUpvote = async () => {
    if (voting) return;
    setVoteNotice(null);
    if (authUser?.hf_auth_required && !authUser.authenticated) {
      setVoteNotice("Sign in with Hugging Face to upvote (limited to 1 thumbs-up per HF user).");
      return;
    }
    setVoting(true);
    try {
      const updated = await upvotePreset(preset.id);
      onUpvoted(updated);
    } catch (err) {
      const msg = err instanceof Error ? err.message : "Failed to upvote";
      if (msg.includes("401")) {
        setVoteNotice("Sign in with Hugging Face to upvote (limited to 1 thumbs-up per HF user).");
      } else {
        setVoteNotice(msg);
      }
    } finally {
      setVoting(false);
    }
  };

  return (
    <div className="overlay" onClick={onClose}>
      <aside className="drawer" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-header">
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 6 }}>
              <span className="mono" style={{ fontSize: 12, color: "var(--accent)" }}>
                {preset.id}
              </span>
              <span className={`fit-pill fit-${fit.status}`}>
                {fit.status === "exact_match"
                  ? "★ "
                  : fit.status === "fits_vram"
                    ? "✓ "
                    : fit.status === "hybrid_offload"
                      ? "⇄ "
                      : fit.status === "tight"
                        ? "▲ "
                        : "✕ "}
                {fit.status.replace("_", " ").toUpperCase()} ({Math.round(fit.score)})
              </span>
              {preset.verification === "cli_verified" && (
                <span
                  className="badge"
                  style={{ background: "var(--green-soft)", color: "var(--green)" }}
                >
                  <CheckCircle2 size={12} /> CLI-Verified
                </span>
              )}
            </div>
            <h2>{preset.title}</h2>
            <div className="subline" style={{ marginTop: 4 }}>
              <span>
                by{" "}
                {preset.author_verified ? (
                  <a
                    className="hf-link mono"
                    href={`https://huggingface.co/${preset.author}`}
                    target="_blank"
                    rel="noopener noreferrer"
                    title="Verified Hugging Face contributor"
                  >
                    @{preset.author} ✓ HF
                  </a>
                ) : (
                  `@${preset.author}`
                )}
              </span>
              <span>·</span>
              <a
                className="hf-link mono"
                href={`https://huggingface.co/${preset.model.hf_repo}`}
                target="_blank"
                rel="noopener noreferrer"
                title="Open Hugging Face repository"
              >
                hf.co/{preset.model.hf_repo}
                <ExternalLink size={11} />
              </a>
              <span>·</span>
              <span>{fit.reason}</span>
            </div>
          </div>

          <div style={{ display: "flex", gap: 8 }}>
            <button
              className={`btn btn-sm ${hasUpvoted ? "btn-upvoted" : ""}`}
              onClick={handleUpvote}
              disabled={voting}
              title={
                hasUpvoted
                  ? `Upvoted as @${authUser?.username} · click to remove (1 per HF user)`
                  : authUser?.hf_auth_required && !authUser.authenticated
                    ? "Sign in with Hugging Face to upvote (1 per HF user)"
                    : "Upvote this setup (1 per HF user)"
              }
            >
              <ThumbsUp size={13} fill={hasUpvoted ? "currentColor" : "none"} />
              {preset.upvotes}
            </button>
            <button className="btn btn-sm" onClick={onClose} aria-label="Close drawer">
              <X size={15} />
            </button>
          </div>
        </div>

        {voteNotice && (
          <div className="vote-notice">
            <span>{voteNotice}</span>
            {authUser?.oauth_enabled && !authUser.authenticated && (
              <a className="btn btn-primary btn-sm" href={authUser.login_url}>
                <LogIn size={12} />
                Sign in with HF
              </a>
            )}
          </div>
        )}

        <div className="kpi-grid">
          <div className="kpi-box">
            <div className="kpi-label">Decode (TG)</div>
            <div className="kpi-val" style={{ color: "var(--accent)" }}>
              {preset.metrics.tg_tps.toFixed(1)}{" "}
              <span style={{ fontSize: 11, color: "var(--text-dim)" }}>t/s</span>
            </div>
            {preset.metrics.tg_tps_std != null && (
              <div className="subline mono" style={{ marginTop: 2 }}>
                ± {preset.metrics.tg_tps_std.toFixed(1)} ({preset.metrics.trials ?? 1}×)
              </div>
            )}
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Prefill (PP)</div>
            <div className="kpi-val" style={{ color: "var(--text)" }}>
              {preset.metrics.pp_tps.toFixed(0)}{" "}
              <span style={{ fontSize: 11, color: "var(--text-dim)" }}>t/s</span>
            </div>
            {preset.metrics.pp_tps_std != null && (
              <div className="subline mono" style={{ marginTop: 2 }}>
                ± {preset.metrics.pp_tps_std.toFixed(0)} ({preset.metrics.profile ?? "std"})
              </div>
            )}
          </div>
          <div className="kpi-box">
            <div className="kpi-label">
              {preset.hardware.backend === "cpu"
                ? "Peak RAM"
                : preset.hardware.unified_memory
                  ? "Peak Unified"
                  : "Peak VRAM"}
            </div>
            <div className="kpi-val">
              {(preset.hardware.backend === "cpu"
                ? (preset.metrics.peak_ram_gb ?? preset.metrics.peak_vram_gb)
                : preset.metrics.peak_vram_gb
              ).toFixed(1)}{" "}
              GB
            </div>
            {preset.metrics.memory_source && (
              <div className="subline mono" style={{ marginTop: 2 }}>
                {preset.metrics.memory_source}
              </div>
            )}
          </div>
          <div className="kpi-box">
            <div className="kpi-label">Context</div>
            <div className="kpi-val">{Math.round(preset.config.ctx_size / 1024)}k</div>
            {preset.metrics.aggregate_tg_tps != null && (
              <div className="subline mono" style={{ marginTop: 2, color: "var(--accent)" }}>
                {preset.metrics.concurrency}× → {preset.metrics.aggregate_tg_tps.toFixed(1)} t/s
              </div>
            )}
          </div>
        </div>

        <div className="section-block">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
            <h3 className="section-title" style={{ margin: 0 }}>
              Runnable Tuning Preset
            </h3>
            <div style={{ display: "flex", gap: 6 }}>
              <button
                className="btn btn-sm"
                onClick={() => copyText(pullCmd, "pull")}
                title="Copy lmfind CLI pull command"
              >
                <Terminal size={12} />
                {copiedKey === "pull" ? "Copied CLI!" : pullCmd}
              </button>
            </div>
          </div>

          <div className="tabs" style={{ marginTop: 10 }}>
            {bundle &&
              Object.keys(bundle.formats).map((fmt) => (
                <button
                  key={fmt}
                  type="button"
                  className={`pill ${activeFmt === fmt ? "active" : ""}`}
                  onClick={() => setActiveFmt(fmt)}
                >
                  {fmt}
                </button>
              ))}
          </div>

          <div className="code-block">{exportCode}</div>

          <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
            <button
              className="btn btn-primary btn-sm"
              onClick={() => copyText(exportCode, "code")}
            >
              {copiedKey === "code" ? <Check size={13} /> : <Copy size={13} />}
              {copiedKey === "code" ? "Copied!" : `Copy ${activeFmt || "command"}`}
            </button>
            <button className="btn btn-sm" onClick={downloadActive}>
              <Download size={13} />
              Download File
            </button>
          </div>
        </div>

        {preset.metrics.context_curve.length >= 2 && (
          <div className="section-block">
            <h3 className="section-title">Context Length Scaling</h3>
            <ContextCurveChart points={preset.metrics.context_curve} />
          </div>
        )}

        {preset.observations && preset.observations.length > 0 && (() => {
          const obs = preset.observations;
          const builds = preset.build_summaries ?? [];
          const datasets = preset.dataset_summaries ?? [];
          const fallbackDs = preset.metrics.benchmark_dataset ?? null;
          const fallbackCm = preset.attestation?.capture_method ?? null;
          const tgVals = obs.map((o) => o.tg_tps);
          const minTg = Math.min(...tgVals);
          const maxTg = Math.max(...tgVals);
          const cleanCount = obs.filter((o) => o.is_clean).length;
          const hasAnyTtftOrRecall = datasets.some((d) => d.ttft_ms != null || d.niah_recall != null);
          const visibleObs = [...obs]
            .map((o, origIdx) => ({
              o,
              origIdx,
              dsLbl: extractDatasetLabel(o, fallbackDs, fallbackCm),
            }))
            .reverse()
            .filter(
              ({ o, dsLbl }) =>
                (!activeBuildLabel || extractBuildLabel(o.engine_version) === activeBuildLabel) &&
                (!activeDataset || dsLbl === activeDataset)
            );
          return (
            <div className="section-block">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8, marginBottom: 8 }}>
                <h3 className="section-title" style={{ margin: 0 }}>
                  Community Runs, Datasets, Engine Builds &amp; Power Breakdown
                </h3>
                <span className="mono" style={{ fontSize: 11.5, color: "var(--text-muted)" }}>
                  {preset.confirmations} setup{preset.confirmations === 1 ? "" : "s"} · {obs.length} run{obs.length === 1 ? "" : "s"} ({cleanCount} clean)
                  {datasets.length > 1 ? ` · ${datasets.length} datasets` : ""}
                  {obs.length > 1 ? ` · range ${minTg.toFixed(1)}–${maxTg.toFixed(1)} t/s` : ""}
                </span>
              </div>

              {datasets.length >= 1 && (
                <div className="build-cmp-card">
                  <div className="build-cmp-header">
                    <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--text-muted)" }}>
                      {datasets.length >= 2
                        ? `Benchmark Datasets on This Setup (${datasets.length} datasets side-by-side · click to filter)`
                        : `Benchmark Dataset on This Setup (${datasets[0].dataset})`}
                    </span>
                    {activeDataset && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        style={{ padding: "2px 8px", fontSize: 11 }}
                        onClick={() => setActiveDataset(null)}
                      >
                        Showing {activeDataset} · Show all
                      </button>
                    )}
                  </div>
                  <table className="build-cmp-table">
                    <thead>
                      <tr>
                        <th>Dataset / Method</th>
                        <th className="num">Decode (TG)</th>
                        <th className="num">Prefill (PP)</th>
                        <th className="num">{hasAnyTtftOrRecall ? "TTFT / Recall" : "Peak Mem"}</th>
                        <th className="num">Power / Eff</th>
                        <th className="num">Runs</th>
                      </tr>
                    </thead>
                    <tbody>
                      {datasets.map((d, dIdx) => {
                        const isSelectedDs = activeDataset === d.dataset;
                        const methodTag =
                          d.capture_method === "llama_bench" || d.dataset === "llama-bench"
                            ? "bare-metal"
                            : d.capture_method === "vllm_bench" || d.dataset === "vllm-random"
                              ? "vllm-bench"
                              : "live probe";
                        const deltaClass =
                          dIdx === 0 || d.tg_delta_pct == null || Math.abs(d.tg_delta_pct) < 0.5
                            ? "delta-base"
                            : d.tg_delta_pct > 0
                              ? "delta-pos"
                              : "delta-neg";
                        const deltaLabel =
                          dIdx === 0 || d.tg_delta_pct == null
                            ? "BASE"
                            : `${d.tg_delta_pct > 0 ? "▲ +" : "▼ "}${d.tg_delta_pct.toFixed(1)}%`;
                        return (
                          <tr
                            key={d.dataset}
                            className={isSelectedDs ? "active-build" : ""}
                            style={{ cursor: datasets.length >= 2 ? "pointer" : "default" }}
                            onClick={() => {
                              if (datasets.length < 2) return;
                              setActiveDataset((prev) => (prev === d.dataset ? null : d.dataset));
                            }}
                          >
                            <td className="mono">
                              <span style={{ fontWeight: 700 }}>{d.dataset}</span>
                              <span
                                className="badge badge-method"
                                style={{ marginLeft: 6, verticalAlign: "middle" }}
                              >
                                {methodTag}
                              </span>
                            </td>
                            <td className="num mono">
                              <span style={{ fontWeight: 700, color: "var(--accent)" }}>
                                {d.tg_tps.toFixed(1)} t/s
                              </span>
                              {datasets.length >= 2 && (
                                <span
                                  className={`build-chip ${deltaClass}`}
                                  style={{ marginLeft: 6, marginTop: 0 }}
                                >
                                  {deltaLabel}
                                </span>
                              )}
                            </td>
                            <td className="num mono">
                              <span>{d.pp_tps.toFixed(0)} t/s</span>
                              {datasets.length >= 2 &&
                                dIdx > 0 &&
                                d.pp_delta_pct != null &&
                                Math.abs(d.pp_delta_pct) >= 0.5 && (
                                  <span
                                    style={{
                                      marginLeft: 5,
                                      fontSize: 10,
                                      fontWeight: 600,
                                      color: d.pp_delta_pct > 0 ? "var(--green)" : "var(--red)",
                                    }}
                                  >
                                    {d.pp_delta_pct > 0
                                      ? `+${d.pp_delta_pct.toFixed(0)}%`
                                      : `${d.pp_delta_pct.toFixed(0)}%`}
                                  </span>
                                )}
                            </td>
                            <td className="num mono">
                              {hasAnyTtftOrRecall ? (
                                d.ttft_ms != null || d.niah_recall != null ? (
                                  <>
                                    {d.ttft_ms != null ? `${d.ttft_ms.toFixed(0)}ms` : ""}
                                    {d.ttft_ms != null && d.niah_recall != null ? " · " : ""}
                                    {d.niah_recall != null
                                      ? `${Math.round(d.niah_recall * 100)}%`
                                      : ""}
                                  </>
                                ) : (
                                  `${d.peak_vram_gb.toFixed(1)}G`
                                )
                              ) : (
                                `${d.peak_vram_gb.toFixed(1)}G`
                              )}
                            </td>
                            <td className="num mono">
                              {d.power_watts != null ? (
                                <>
                                  {Math.round(d.power_watts)}W
                                  {d.tokens_per_watt != null
                                    ? ` · ${d.tokens_per_watt.toFixed(2)}`
                                    : ""}
                                </>
                              ) : (
                                "—"
                              )}
                            </td>
                            <td className="num mono">
                              {d.runs} ({d.clean_runs} clean)
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {builds.length >= 2 && (
                <div className="build-cmp-card">
                  <div className="build-cmp-header">
                    <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--text-muted)" }}>
                      Engine Build Comparison ({builds.length} builds · click a build to filter runs)
                    </span>
                    {activeBuildLabel && (
                      <button
                        type="button"
                        className="btn btn-sm"
                        style={{ padding: "2px 8px", fontSize: 11 }}
                        onClick={() => setActiveBuildLabel(null)}
                      >
                        Showing {activeBuildLabel} · Show all
                      </button>
                    )}
                  </div>
                  <table className="build-cmp-table">
                    <thead>
                      <tr>
                        <th>Engine Build</th>
                        <th className="num">Decode (TG)</th>
                        <th className="num">Prefill (PP)</th>
                        <th className="num">VRAM</th>
                        <th className="num">Power / Eff</th>
                        <th className="num">Runs</th>
                      </tr>
                    </thead>
                    <tbody>
                      {builds.map((b, bIdx) => {
                        const isSelectedBuild = activeBuildLabel === b.build_label;
                        const deltaClass =
                          bIdx === 0 || b.tg_delta_pct == null || Math.abs(b.tg_delta_pct) < 0.5
                            ? "delta-base"
                            : b.tg_delta_pct > 0
                              ? "delta-pos"
                              : "delta-neg";
                        const deltaLabel =
                          bIdx === 0 || b.tg_delta_pct == null
                            ? "BASE"
                            : `${b.tg_delta_pct > 0 ? "▲ +" : "▼ "}${b.tg_delta_pct.toFixed(1)}%`;
                        return (
                          <tr
                            key={b.build_label}
                            className={isSelectedBuild ? "active-build" : ""}
                            onClick={() =>
                              setActiveBuildLabel((prev) =>
                                prev === b.build_label ? null : b.build_label
                              )
                            }
                          >
                            <td className="mono">
                              <span style={{ fontWeight: 700 }}>{b.engine_version}</span>
                              {b.is_latest && (
                                <span
                                  className="build-chip delta-pos"
                                  style={{ marginLeft: 6, marginTop: 0 }}
                                >
                                  ★ LATEST
                                </span>
                              )}
                            </td>
                            <td className="num mono">
                              <span style={{ fontWeight: 700, color: "var(--accent)" }}>
                                {b.tg_tps.toFixed(1)} t/s
                              </span>
                              <span
                                className={`build-chip ${deltaClass}`}
                                style={{ marginLeft: 6, marginTop: 0 }}
                              >
                                {deltaLabel}
                              </span>
                            </td>
                            <td className="num mono">
                              <span>{b.pp_tps.toFixed(0)} t/s</span>
                              {bIdx > 0 && b.pp_delta_pct != null && Math.abs(b.pp_delta_pct) >= 0.5 && (
                                <span
                                  style={{
                                    marginLeft: 5,
                                    fontSize: 10,
                                    fontWeight: 600,
                                    color: b.pp_delta_pct > 0 ? "var(--green)" : "var(--red)",
                                  }}
                                >
                                  {b.pp_delta_pct > 0 ? `+${b.pp_delta_pct.toFixed(0)}%` : `${b.pp_delta_pct.toFixed(0)}%`}
                                </span>
                              )}
                            </td>
                            <td className="num mono">{b.peak_vram_gb.toFixed(1)}G</td>
                            <td className="num mono">
                              {b.power_watts != null ? (
                                <>
                                  {Math.round(b.power_watts)}W
                                  {b.tokens_per_watt != null ? ` · ${b.tokens_per_watt.toFixed(2)}` : ""}
                                </>
                              ) : (
                                "—"
                              )}
                            </td>
                            <td className="num mono">
                              {b.runs} ({b.clean_runs} clean)
                            </td>
                          </tr>
                        );
                      })}
                    </tbody>
                  </table>
                </div>
              )}

              {preset.eco_summary && (
                <div className="eco-callout mono" style={{ marginBottom: 10 }}>
                  <strong>● Latest Clean Median:</strong> {preset.metrics.tg_tps.toFixed(1)} t/s
                  {preset.metrics.power_watts ? ` @ ${Math.round(preset.metrics.power_watts)}W` : ""}
                  {"  |  "}
                  <strong>
                    ◆{" "}
                    {preset.eco_summary.tier === "eco"
                      ? `Eco${preset.eco_summary.power_limit_watts ? ` (${Math.round(preset.eco_summary.power_limit_watts)}W cap)` : ""}`
                      : preset.eco_summary.tier === "battery"
                        ? "On Battery"
                        : "Low Power"}
                    :
                  </strong>{" "}
                  {preset.eco_summary.tg_tps.toFixed(1)} t/s
                  {preset.eco_summary.power_watts ? ` @ ${Math.round(preset.eco_summary.power_watts)}W` : ""}
                  {preset.eco_summary.tokens_per_watt
                    ? ` (${preset.eco_summary.tokens_per_watt.toFixed(2)} t/s/W)`
                    : ""}
                </div>
              )}

              <SubmissionDatapointsChart
                key={preset.id}
                observations={obs}
                buildSummaries={builds}
                datasetSummaries={datasets}
                activeBuildLabel={activeBuildLabel}
                activeDataset={activeDataset}
                fallbackDataset={fallbackDs}
                fallbackMethod={fallbackCm}
                cleanMedianTg={preset.metrics.tg_tps}
                cleanMedianPp={preset.metrics.pp_tps}
                selectedIdx={activeObsIdx}
                onHoverIdx={setHoveredObsIdx}
                onPinIdx={(idx) => setPinnedObsIdx((prev) => (prev === idx ? null : idx))}
              />

              <div className="obs-wrap" onMouseLeave={() => setHoveredObsIdx(null)}>
                <table className="obs-table">
                  <thead>
                    <tr>
                      <th>Contributor, Build &amp; Dataset</th>
                      <th className="num">Decode</th>
                      <th className="num">Prefill</th>
                      <th className="num">Power / Eff</th>
                      <th>Conditions</th>
                      <th>Weight</th>
                    </tr>
                  </thead>
                  <tbody>
                    {visibleObs.map(({ o, origIdx, dsLbl }) => (
                        <tr
                          key={`${o.author}-${o.captured_at}-${origIdx}`}
                          className={activeObsIdx === origIdx ? "active-obs" : ""}
                          onMouseEnter={() => setHoveredObsIdx(origIdx)}
                          onClick={() =>
                            setPinnedObsIdx((prev) => (prev === origIdx ? null : origIdx))
                          }
                          style={{ cursor: "pointer" }}
                        >
                        <td>
                          <div>
                            {o.author_verified ? (
                              <a
                                className="hf-link mono"
                                href={`https://huggingface.co/${o.author}`}
                                target="_blank"
                                rel="noopener noreferrer"
                                onClick={(e) => e.stopPropagation()}
                                title="Verified Hugging Face contributor"
                              >
                                @{o.author} ✓
                              </a>
                            ) : (
                              `@${o.author}`
                            )}
                          </div>
                          <div className="subline mono" style={{ alignItems: "center" }}>
                            <span>{o.engine_version}</span>
                            <span className="badge badge-method">{dsLbl}</span>
                          </div>
                        </td>
                        <td className="num mono" style={{ color: "var(--accent)", fontWeight: 600 }}>
                          {o.tg_tps.toFixed(1)} t/s
                        </td>
                        <td className="num mono" style={{ color: "var(--text-muted)" }}>
                          {o.pp_tps.toFixed(0)} t/s
                        </td>
                        <td className="num mono">
                          {o.power_watts != null ? (
                            <>
                              <div>
                                {Math.round(o.power_watts)}W
                                {o.power_limit_watts ? ` / ${Math.round(o.power_limit_watts)}W` : ""}
                              </div>
                              {o.tokens_per_watt != null && (
                                <div className="subline" style={{ justifyContent: "flex-end" }}>
                                  {o.tokens_per_watt.toFixed(2)} t/s/W
                                </div>
                              )}
                            </>
                          ) : (
                            "—"
                          )}
                        </td>
                        <td>
                          <div style={{ display: "flex", gap: 4, flexWrap: "wrap" }}>
                            <span
                              className="badge"
                              style={{
                                background:
                                  o.power_tier === "eco" || o.power_tier === "battery" || o.power_tier === "low_power"
                                    ? "var(--eco-soft)"
                                    : "var(--surface-2)",
                                border:
                                  o.power_tier === "eco" || o.power_tier === "battery" || o.power_tier === "low_power"
                                    ? "1px solid var(--eco-border)"
                                    : "1px solid var(--border)",
                                color:
                                  o.power_tier === "eco" || o.power_tier === "battery" || o.power_tier === "low_power"
                                    ? "var(--eco)"
                                    : "var(--text-muted)",
                              }}
                            >
                              {o.power_tier === "eco" || o.power_tier === "battery" || o.power_tier === "low_power"
                                ? "◆ "
                                : "● "}
                              {o.power_tier.toUpperCase()}
                            </span>
                            {o.gpu_temp_c != null && (
                              <span className="badge badge-quant">{Math.round(o.gpu_temp_c)}°C</span>
                            )}
                            {o.host_busy && (
                              <span
                                className="badge"
                                style={{
                                  background: "var(--red-soft)",
                                  border: "1px solid var(--red-border)",
                                  color: "var(--red)",
                                }}
                              >
                                ✕ BUSY
                              </span>
                            )}
                            {o.thermal_state === "serious" || o.thermal_state === "critical" ? (
                              <span
                                className="badge"
                                style={{
                                  background: "var(--red-soft)",
                                  border: "1px solid var(--red-border)",
                                  color: "var(--red)",
                                }}
                              >
                                ▲ THROTTLED
                              </span>
                            ) : null}
                          </div>
                        </td>
                        <td className="mono" style={{ fontSize: 11 }}>
                          {o.is_clean ? (
                            <span style={{ color: "var(--green)", fontWeight: 600 }}>● Clean median</span>
                          ) : o.power_tier === "eco" || o.power_tier === "battery" || o.power_tier === "low_power" ? (
                            <span style={{ color: "var(--eco)", fontWeight: 600 }}>◆ Eco / Batt</span>
                          ) : (
                            <span style={{ color: "var(--red)", fontWeight: 600 }}>✕ Excluded</span>
                          )}
                        </td>
                      </tr>
                      ))}
                  </tbody>
                </table>
              </div>
            </div>
          );
        })()}

        <div className="section-block">
          <h3 className="section-title">Hardware &amp; Engine Fingerprint</h3>
          <div className="spec-grid">
            <div className="spec-row">
              <span>Hardware</span>
              <span className="mono">{preset.hardware.summary}</span>
            </div>
            <div className="spec-row">
              <span>CPU</span>
              <span className="mono">
                {preset.hardware.cpu}
                {preset.hardware.cpu_cores
                  ? ` (${preset.hardware.cpu_cores}c${preset.hardware.cpu_threads && preset.hardware.cpu_threads !== preset.hardware.cpu_cores ? `/${preset.hardware.cpu_threads}t` : ""})`
                  : ""}
                {preset.hardware.cpu_simd && preset.hardware.cpu_simd.length > 0
                  ? ` · ${preset.hardware.cpu_simd.join("/")}`
                  : ""}
              </span>
            </div>
            <div className="spec-row">
              <span>Backend / OS</span>
              <span className="mono">
                {preset.hardware.backend} / {preset.hardware.os}
              </span>
            </div>
            <div className="spec-row">
              <span>Driver</span>
              <span className="mono">{preset.hardware.driver_version || "—"}</span>
            </div>
            <div className="spec-row">
              <span>Engine Build</span>
              <span className="mono">
                {preset.config.engine} {preset.config.engine_version}
              </span>
            </div>
            <div className="spec-row">
              <span>HF Repo</span>
              <a
                className="hf-link mono"
                href={`https://huggingface.co/${preset.model.hf_repo}`}
                target="_blank"
                rel="noopener noreferrer"
              >
                {preset.model.hf_repo}
                <ExternalLink size={11} />
              </a>
            </div>
            <div className="spec-row">
              <span>KV Cache / FA</span>
              <span className="mono">
                {preset.config.kv_cache_k || "f16"} · FA {preset.config.flash_attn ? "on" : "off"}
              </span>
            </div>
            <div className="spec-row">
              <span>Batch / uBatch</span>
              <span className="mono">
                {preset.config.batch_size ?? "default"} / {preset.config.ubatch_size ?? "default"}
              </span>
            </div>
            {preset.metrics.power_watts && (
              <div className="spec-row">
                <span>Power / Efficiency</span>
                <span className="mono" style={{ color: "var(--green)" }}>
                  {preset.metrics.power_watts.toFixed(0)} W
                  {preset.metrics.delta_power_watts != null
                    ? ` (Δ${preset.metrics.delta_power_watts.toFixed(0)}W)`
                    : ""}{" "}
                  ·{" "}
                  {(
                    preset.metrics.tokens_per_watt ??
                    preset.metrics.tg_tps / preset.metrics.power_watts
                  ).toFixed(2)}{" "}
                  t/s/W
                </span>
              </div>
            )}
            {preset.metrics.environment && (
              <div className="spec-row">
                <span>Host Env</span>
                <span className="mono">
                  {preset.metrics.environment.power_mode} · {preset.metrics.environment.thermal_state}
                  {preset.metrics.environment.host_busy ? " · BUSY" : ""}
                </span>
              </div>
            )}
            {(preset.metrics.perplexity != null || preset.metrics.kl_divergence != null) && (
              <div className="spec-row">
                <span>Quality (PPL / KLD)</span>
                <span className="mono">
                  {preset.metrics.perplexity != null
                    ? `PPL ${preset.metrics.perplexity.toFixed(3)}`
                    : "—"}
                  {preset.metrics.kl_divergence != null
                    ? ` · KLD ${preset.metrics.kl_divergence.toFixed(4)}`
                    : ""}
                </span>
              </div>
            )}
            {((preset.dataset_summaries && preset.dataset_summaries.length > 0) ||
              preset.metrics.benchmark_dataset) && (
              <div className="spec-row">
                <span>
                  {preset.dataset_summaries && preset.dataset_summaries.length > 1
                    ? "Benchmark Datasets"
                    : "Benchmark Dataset"}
                </span>
                <span className="mono">
                  {preset.dataset_summaries && preset.dataset_summaries.length > 0
                    ? preset.dataset_summaries.map((d) => d.dataset).join(" · ")
                    : preset.metrics.benchmark_dataset}
                </span>
              </div>
            )}
            {preset.metrics.niah_recall != null && (
              <div className="spec-row">
                <span>Long-Ctx Recall (RULER / NIAH)</span>
                <span
                  className="mono"
                  style={{
                    color: preset.metrics.niah_recall >= 0.99 ? "var(--green)" : "var(--amber)",
                  }}
                >
                  {Math.round(preset.metrics.niah_recall * 100)}%
                  {preset.metrics.niah_ctx_tokens
                    ? ` @ ${Math.round(preset.metrics.niah_ctx_tokens / 1024)}k`
                    : ""}
                </span>
              </div>
            )}
            {preset.metrics.ttft_ms && (
              <div className="spec-row">
                <span>TTFT (med / p95)</span>
                <span className="mono">
                  {preset.metrics.ttft_ms.toFixed(0)} ms
                  {preset.metrics.ttft_p95_ms ? ` / ${preset.metrics.ttft_p95_ms.toFixed(0)} ms` : ""}
                </span>
              </div>
            )}
            {(preset.metrics.tpot_ms != null || preset.metrics.itl_p50_ms != null) && (
              <div className="spec-row">
                <span>TPOT / ITL (p50·p95)</span>
                <span className="mono">
                  {preset.metrics.tpot_ms != null ? `${preset.metrics.tpot_ms.toFixed(1)} ms` : "—"}
                  {preset.metrics.itl_p50_ms != null
                    ? ` · ${preset.metrics.itl_p50_ms.toFixed(1)}/${(preset.metrics.itl_p95_ms ?? preset.metrics.itl_p50_ms).toFixed(1)} ms`
                    : ""}
                </span>
              </div>
            )}
            {preset.metrics.sanity_passed != null && (
              <div className="spec-row">
                <span>Output Sanity</span>
                <span
                  className="mono"
                  style={{ color: preset.metrics.sanity_passed ? "var(--green)" : "var(--red)" }}
                >
                  {preset.metrics.sanity_passed ? "✓ PASS" : "✕ WARN"} · {preset.metrics.sanity_note || "ok"}
                </span>
              </div>
            )}
            {preset.attestation && (
              <>
                <div className="spec-row">
                  <span>Config Source</span>
                  <span className="mono">{preset.attestation.config_source}</span>
                </div>
                <div className="spec-row">
                  <span>Client Attestation</span>
                  <span className="mono" style={{ color: "var(--green)" }}>
                    sha256:{preset.attestation.payload_sha256.slice(0, 10)} ({preset.attestation.capture_method})
                  </span>
                </div>
              </>
            )}
          </div>
        </div>

        {preset.notes && (
          <div className="section-block">
            <h3 className="section-title">Capture Summary</h3>
            <div className="notes-box">{preset.notes}</div>
          </div>
        )}

        {preset.tags.length > 0 && (
          <div className="section-block" style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
            {preset.tags.map((t) => (
              <span key={t} className="badge badge-quant">
                #{t}
              </span>
            ))}
          </div>
        )}
      </aside>
    </div>
  );
}
