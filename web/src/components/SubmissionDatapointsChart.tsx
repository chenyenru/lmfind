import { useState } from "react";
import type { BuildSummary, DatasetSummary, PresetObservation } from "../types";

interface Props {
  observations: PresetObservation[];
  buildSummaries?: BuildSummary[];
  datasetSummaries?: DatasetSummary[];
  activeBuildLabel?: string | null;
  activeDataset?: string | null;
  fallbackDataset?: string | null;
  fallbackMethod?: string | null;
  cleanMedianTg: number;
  cleanMedianPp: number;
  selectedIdx: number | null;
  onHoverIdx: (idx: number | null) => void;
  onPinIdx: (idx: number) => void;
}

type PlotMode = "by_dataset" | "by_build" | "power_vs_tg" | "pp_vs_tg";
type ObsKind = "clean" | "eco" | "excluded";

export function extractDatasetLabel(
  o: PresetObservation,
  fallbackDataset?: string | null,
  fallbackMethod?: string | null
): string {
  const ds = o.benchmark_dataset ?? (o.capture_method == null ? fallbackDataset : null);
  if (ds) return ds;
  const cm = o.capture_method ?? fallbackMethod;
  if (cm === "llama_bench") return "llama-bench";
  if (cm === "vllm_bench") return "vllm-random";
  return "live";
}

export function extractBuildLabel(version: string): string {
  const v = (version || "unknown").trim();
  const mLlama = v.match(/\b(b\d{3,6})\b/i);
  if (mLlama) return mLlama[1].toLowerCase();
  const mSem = v.match(/\bv?(\d+\.\d+(?:\.\d+)?(?:[-+][0-9a-zA-Z.]+)?)\b/);
  if (mSem) {
    const tok = mSem[1];
    return v.toLowerCase().startsWith("v") ? `v${tok}` : tok;
  }
  return v.slice(0, 20) || "unknown";
}

function obsKind(o: PresetObservation): ObsKind {
  if (o.is_clean) return "clean";
  if (o.power_tier === "eco" || o.power_tier === "battery" || o.power_tier === "low_power") {
    return "eco";
  }
  return "excluded";
}

// Okabe-Ito CVD-safe palette paired with distinct geometric markers (● / ◆ / ✕)
const KIND_STYLE: Record<ObsKind, { color: string; label: string }> = {
  clean: { color: "#006d5b", label: "Clean" },
  eco: { color: "#7c2d6e", label: "Eco / Batt" },
  excluded: { color: "#9f1d22", label: "Busy / Throttled" },
};

function DatapointMarker({
  kind,
  cx,
  cy,
  selected,
  dimmed,
}: {
  kind: ObsKind;
  cx: number;
  cy: number;
  selected: boolean;
  dimmed?: boolean;
}) {
  const { color } = KIND_STYLE[kind];
  const scale = selected ? 1.25 : 1;
  const opacity = dimmed ? 0.3 : 1;

  if (kind === "clean") {
    return (
      <circle
        cx={cx}
        cy={cy}
        r={5.2 * scale}
        fill={color}
        stroke="#ffffff"
        strokeWidth="1.6"
        opacity={opacity}
      />
    );
  }

  if (kind === "eco") {
    const r = 6.2 * scale;
    const pts = `${cx},${cy - r} ${cx + r},${cy} ${cx},${cy + r} ${cx - r},${cy}`;
    return (
      <polygon
        points={pts}
        fill={color}
        stroke="#ffffff"
        strokeWidth="1.5"
        opacity={opacity}
      />
    );
  }

  const d = 4.6 * scale;
  return (
    <g opacity={opacity}>
      <circle cx={cx} cy={cy} r={6.2 * scale} fill="#ffffff" stroke={color} strokeWidth="1.4" />
      <line x1={cx - d + 1.2} y1={cy - d + 1.2} x2={cx + d - 1.2} y2={cy + d - 1.2} stroke={color} strokeWidth="2.1" strokeLinecap="round" />
      <line x1={cx + d - 1.2} y1={cy - d + 1.2} x2={cx - d + 1.2} y2={cy + d - 1.2} stroke={color} strokeWidth="2.1" strokeLinecap="round" />
    </g>
  );
}

export function SubmissionDatapointsChart({
  observations,
  buildSummaries = [],
  datasetSummaries = [],
  activeBuildLabel = null,
  activeDataset = null,
  fallbackDataset = null,
  fallbackMethod = null,
  cleanMedianTg,
  cleanMedianPp,
  selectedIdx,
  onHoverIdx,
  onPinIdx,
}: Props) {
  const hasDatasets = datasetSummaries.length >= 2;
  const hasBuilds = buildSummaries.length >= 2;
  const hasPower = observations.filter((o) => o.power_watts != null && o.power_watts > 0).length >= 2;
  const defaultMode: PlotMode = hasDatasets
    ? "by_dataset"
    : hasBuilds
      ? "by_build"
      : hasPower
        ? "power_vs_tg"
        : "pp_vs_tg";
  const [mode, setMode] = useState<PlotMode>(defaultMode);

  if (observations.length === 0) return null;

  let activeMode: PlotMode = mode;
  if (activeMode === "by_dataset" && !hasDatasets) {
    activeMode = hasBuilds ? "by_build" : hasPower ? "power_vs_tg" : "pp_vs_tg";
  }
  if (activeMode === "by_build" && !hasBuilds) activeMode = hasPower ? "power_vs_tg" : "pp_vs_tg";
  if (activeMode === "power_vs_tg" && !hasPower) activeMode = "pp_vs_tg";

  const width = 560;
  const height = 196;
  const padL = 46;
  const padR = 28;
  const padT = 22;
  const padB = 34;

  const isBuildMode = activeMode === "by_build";
  const isDatasetMode = activeMode === "by_dataset";
  const isDiscreteMode = isBuildMode || isDatasetMode;

  // Build & dataset coordinate mappings
  const buildIndexByLabel = new Map<string, number>();
  buildSummaries.forEach((b, i) => buildIndexByLabel.set(b.build_label, i));

  const datasetIndexByLabel = new Map<string, number>();
  datasetSummaries.forEach((d, i) => datasetIndexByLabel.set(d.dataset, i));

  // Count observations per discrete slot for deterministic horizontal jitter
  const perBuildCounts = new Map<string, number[]>();
  const perDatasetCounts = new Map<string, number[]>();
  observations.forEach((obs, idx) => {
    const bLbl = extractBuildLabel(obs.engine_version);
    const bList = perBuildCounts.get(bLbl) ?? [];
    bList.push(idx);
    perBuildCounts.set(bLbl, bList);

    const dLbl = extractDatasetLabel(obs, fallbackDataset, fallbackMethod);
    const dList = perDatasetCounts.get(dLbl) ?? [];
    dList.push(idx);
    perDatasetCounts.set(dLbl, dList);
  });

  const plotPts = observations
    .map((obs, idx) => {
      const buildLbl = extractBuildLabel(obs.engine_version);
      const dsLbl = extractDatasetLabel(obs, fallbackDataset, fallbackMethod);
      if (isDatasetMode) {
        const dIdx = datasetIndexByLabel.get(dsLbl);
        if (dIdx == null) return null;
        return { obs, idx, xVal: dIdx, yVal: obs.tg_tps, buildLbl, dsLbl };
      }
      if (isBuildMode) {
        const bIdx = buildIndexByLabel.get(buildLbl);
        if (bIdx == null) return null;
        return { obs, idx, xVal: bIdx, yVal: obs.tg_tps, buildLbl, dsLbl };
      }
      const xVal = activeMode === "power_vs_tg" ? obs.power_watts : obs.pp_tps;
      if (xVal == null || xVal <= 0) return null;
      return { obs, idx, xVal, yVal: obs.tg_tps, buildLbl, dsLbl };
    })
    .filter(
      (
        p
      ): p is {
        obs: PresetObservation;
        idx: number;
        xVal: number;
        yVal: number;
        buildLbl: string;
        dsLbl: string;
      } => p !== null
    );

  if (plotPts.length === 0) return null;

  const yCandidates = [
    ...plotPts.map((p) => p.yVal),
    cleanMedianTg,
    ...buildSummaries.map((b) => b.tg_tps),
    ...datasetSummaries.map((d) => d.tg_tps),
  ];
  const rawMinY = Math.min(...yCandidates);
  const rawMaxY = Math.max(...yCandidates);
  const spanY = Math.max(rawMaxY - rawMinY, rawMaxY * 0.25, 4);
  const minY = Math.max(0, rawMinY - spanY * 0.2);
  const maxY = rawMaxY + spanY * 0.22;

  const rawMinX = Math.min(...plotPts.map((p) => p.xVal));
  const rawMaxX = Math.max(...plotPts.map((p) => p.xVal));
  const spanX = Math.max(rawMaxX - rawMinX, rawMaxX * 0.25, 10);
  const minX = Math.max(0, rawMinX - spanX * 0.18);
  const maxX = rawMaxX + spanX * 0.18;

  const toXNumeric = (v: number) =>
    padL + ((v - minX) / Math.max(maxX - minX, 1e-6)) * (width - padL - padR);

  const toXSlot = (slotIdx: number, count: number) => {
    if (count <= 1) return (padL + width - padR) / 2;
    const innerPad = 54;
    const usable = width - padL - padR - innerPad * 2;
    return padL + innerPad + (slotIdx / (count - 1)) * usable;
  };

  const toXBuildSlot = (slotIdx: number) => toXSlot(slotIdx, buildSummaries.length);
  const toXDatasetSlot = (slotIdx: number) => toXSlot(slotIdx, datasetSummaries.length);

  const toY = (v: number) =>
    height - padB - ((v - minY) / Math.max(maxY - minY, 1e-6)) * (height - padT - padB);

  const medY = toY(cleanMedianTg);
  const medX = activeMode === "pp_vs_tg" ? toXNumeric(cleanMedianPp) : null;
  const activePt = selectedIdx != null ? plotPts.find((p) => p.idx === selectedIdx) ?? null : null;

  const yTicks = [minY, (minY + maxY) / 2, maxY];
  const xTicks = [minX, (minX + maxX) / 2, maxX];

  const buildTrendPath =
    isBuildMode && buildSummaries.length >= 2
      ? buildSummaries
          .map((b, i) => `${i === 0 ? "M" : "L"} ${toXBuildSlot(i).toFixed(1)} ${toY(b.tg_tps).toFixed(1)}`)
          .join(" ")
      : "";

  return (
    <div className="chart-card" style={{ marginBottom: 10 }}>
      <div
        style={{
          display: "flex",
          justifyContent: "space-between",
          alignItems: "center",
          gap: 8,
          flexWrap: "wrap",
          marginBottom: 8,
        }}
      >
        <div style={{ display: "flex", alignItems: "center", gap: 10, fontSize: 11.5, flexWrap: "wrap" }}>
          <span style={{ color: "var(--text-muted)", fontWeight: 600 }}>
            User Submission Datapoints ({plotPts.length})
          </span>
          <span className="legend-dot">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <circle cx="6" cy="6" r="4.5" fill="#006d5b" />
            </svg>
            Clean
          </span>
          <span className="legend-dot">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <polygon points="6,1 11,6 6,11 1,6" fill="#7c2d6e" />
            </svg>
            Eco / Batt
          </span>
          <span className="legend-dot">
            <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">
              <circle cx="6" cy="6" r="5" fill="#ffffff" stroke="#9f1d22" strokeWidth="1.2" />
              <line x1="3.4" y1="3.4" x2="8.6" y2="8.6" stroke="#9f1d22" strokeWidth="1.8" strokeLinecap="round" />
              <line x1="8.6" y1="3.4" x2="3.4" y2="8.6" stroke="#9f1d22" strokeWidth="1.8" strokeLinecap="round" />
            </svg>
            Busy / Throttled
          </span>
        </div>

        <div style={{ display: "inline-flex", gap: 5, flexWrap: "wrap" }}>
          {hasDatasets && (
            <button
              type="button"
              className={`pill ${activeMode === "by_dataset" ? "active" : ""}`}
              style={{ padding: "2px 8px", fontSize: 11 }}
              onClick={() => setMode("by_dataset")}
            >
              By Dataset
            </button>
          )}
          {hasBuilds && (
            <button
              type="button"
              className={`pill ${activeMode === "by_build" ? "active" : ""}`}
              style={{ padding: "2px 8px", fontSize: 11 }}
              onClick={() => setMode("by_build")}
            >
              By Engine Build
            </button>
          )}
          {hasPower && (
            <button
              type="button"
              className={`pill ${activeMode === "power_vs_tg" ? "active" : ""}`}
              style={{ padding: "2px 8px", fontSize: 11 }}
              onClick={() => setMode("power_vs_tg")}
            >
              Decode vs Power (W)
            </button>
          )}
          <button
            type="button"
            className={`pill ${activeMode === "pp_vs_tg" ? "active" : ""}`}
            style={{ padding: "2px 8px", fontSize: 11 }}
            onClick={() => setMode("pp_vs_tg")}
          >
            Decode vs Prefill
          </button>
        </div>
      </div>

      <svg
        viewBox={`0 0 ${width} ${height}`}
        style={{ width: "100%", height: "auto", display: "block" }}
        onMouseLeave={() => onHoverIdx(null)}
      >
        {/* Horizontal gridlines + Y ticks */}
        {yTicks.map((t, i) => {
          const y = toY(t);
          return (
            <g key={`y-${i}`}>
              <line x1={padL} y1={y} x2={width - padR} y2={y} stroke="#e2dfd6" strokeWidth="1" />
              <text
                x={padL - 7}
                y={y + 3}
                textAnchor="end"
                fill="#57564f"
                fontSize="9.5"
                fontFamily="JetBrains Mono, monospace"
              >
                {t.toFixed(0)}
              </text>
            </g>
          );
        })}

        {/* X ticks: discrete datasets / builds vs continuous metric */}
        {isDatasetMode
          ? datasetSummaries.map((d, i) => {
              const x = toXDatasetSlot(i);
              const isHighlighted = activeDataset === d.dataset;
              const deltaStr =
                d.tg_delta_pct == null || i === 0
                  ? "base"
                  : `${d.tg_delta_pct > 0 ? "▲+" : "▼"}${d.tg_delta_pct.toFixed(1)}%`;
              const deltaFill =
                d.tg_delta_pct == null || i === 0
                  ? "#5f5e57"
                  : d.tg_delta_pct > 0
                    ? "#006d5b"
                    : "#9f1d22";
              return (
                <g key={`d-${d.dataset}`}>
                  <line
                    x1={x}
                    y1={padT}
                    x2={x}
                    y2={height - padB}
                    stroke={isHighlighted ? "#c84b00" : "#e2dfd6"}
                    strokeWidth={isHighlighted ? "1.6" : "1"}
                    strokeDasharray={isHighlighted ? undefined : "2 3"}
                  />
                  <text
                    x={x}
                    y={height - 18}
                    textAnchor="middle"
                    fill={isHighlighted ? "#161614" : "#4b4a44"}
                    fontWeight={isHighlighted ? 700 : 600}
                    fontSize="10"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {d.dataset}
                  </text>
                  <text
                    x={x}
                    y={height - 6}
                    textAnchor="middle"
                    fill={deltaFill}
                    fontWeight={600}
                    fontSize="9"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {deltaStr}
                  </text>
                </g>
              );
            })
          : isBuildMode
            ? buildSummaries.map((b, i) => {
              const x = toXBuildSlot(i);
              const isHighlighted = activeBuildLabel === b.build_label;
              const deltaStr =
                b.tg_delta_pct == null || i === 0
                  ? "base"
                  : `${b.tg_delta_pct > 0 ? "▲+" : "▼"}${b.tg_delta_pct.toFixed(1)}%`;
              const deltaFill =
                b.tg_delta_pct == null || i === 0
                  ? "#5f5e57"
                  : b.tg_delta_pct > 0
                    ? "#006d5b"
                    : "#9f1d22";
              return (
                <g key={`b-${b.build_label}`}>
                  <line
                    x1={x}
                    y1={padT}
                    x2={x}
                    y2={height - padB}
                    stroke={isHighlighted ? "#c84b00" : "#e2dfd6"}
                    strokeWidth={isHighlighted ? "1.6" : "1"}
                    strokeDasharray={isHighlighted ? undefined : "2 3"}
                  />
                  <text
                    x={x}
                    y={height - 18}
                    textAnchor="middle"
                    fill={isHighlighted ? "#161614" : "#4b4a44"}
                    fontWeight={isHighlighted || b.is_latest ? 700 : 600}
                    fontSize="10"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {b.build_label}
                    {b.is_latest ? " ★" : ""}
                  </text>
                  <text
                    x={x}
                    y={height - 6}
                    textAnchor="middle"
                    fill={deltaFill}
                    fontWeight={600}
                    fontSize="9"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {deltaStr}
                  </text>
                </g>
              );
            })
          : xTicks.map((t, i) => {
              const x = toXNumeric(t);
              return (
                <g key={`x-${i}`}>
                  <line x1={x} y1={padT} x2={x} y2={height - padB} stroke="#eae8e0" strokeWidth="1" />
                  <text
                    x={x}
                    y={height - 14}
                    textAnchor="middle"
                    fill="#57564f"
                    fontSize="9.5"
                    fontFamily="JetBrains Mono, monospace"
                  >
                    {activeMode === "power_vs_tg" ? `${Math.round(t)}W` : `${Math.round(t)}`}
                  </text>
                </g>
              );
            })}

        {/* Axes */}
        <line x1={padL} y1={height - padB} x2={width - padR} y2={height - padB} stroke="#a8a59b" strokeWidth="1" />
        <line x1={padL} y1={padT} x2={padL} y2={height - padB} stroke="#a8a59b" strokeWidth="1" />

        {/* Axis labels */}
        {!isDiscreteMode && (
          <text
            x={(padL + width - padR) / 2}
            y={height - 2}
            textAnchor="middle"
            fill="#57564f"
            fontSize="9.5"
          >
            {activeMode === "power_vs_tg" ? "Active Power (Watts)" : "Prefill Speed (PP tok/s)"}
          </text>
        )}
        <text
          x={11}
          y={(padT + height - padB) / 2}
          textAnchor="middle"
          fill="#57564f"
          fontSize="9.5"
          transform={`rotate(-90 11 ${(padT + height - padB) / 2})`}
        >
          Decode (TG t/s)
        </text>

        {/* Per-dataset median bars (dataset mode) OR build trend line (build mode) OR flat clean median line */}
        {isDatasetMode ? (
          <g>
            {datasetSummaries.map((d, i) => {
              const dx = toXDatasetSlot(i);
              const dy = toY(d.tg_tps);
              return (
                <g key={`dmed-${d.dataset}`}>
                  <line
                    x1={dx - 18}
                    y1={dy}
                    x2={dx + 18}
                    y2={dy}
                    stroke="#006d5b"
                    strokeWidth="2.4"
                    strokeLinecap="round"
                    opacity="0.9"
                  />
                  <text
                    x={dx}
                    y={dy - 11}
                    textAnchor="middle"
                    fill="#006d5b"
                    fontSize="9.5"
                    fontWeight="700"
                    fontFamily="JetBrains Mono, monospace"
                    paintOrder="stroke"
                    stroke="#f6f5f0"
                    strokeWidth="3.5"
                    strokeLinejoin="round"
                  >
                    {d.tg_tps.toFixed(1)} t/s
                  </text>
                </g>
              );
            })}
          </g>
        ) : isBuildMode ? (
          <g>
            {buildTrendPath && (
              <path
                d={buildTrendPath}
                fill="none"
                stroke="#006d5b"
                strokeWidth="2.2"
                strokeDasharray="5 3"
                opacity="0.85"
              />
            )}
            {buildSummaries.map((b, i) => {
              const bx = toXBuildSlot(i);
              const by = toY(b.tg_tps);
              return (
                <text
                  key={`med-${b.build_label}`}
                  x={bx}
                  y={by - 11}
                  textAnchor="middle"
                  fill="#006d5b"
                  fontSize="9.5"
                  fontWeight="700"
                  fontFamily="JetBrains Mono, monospace"
                  paintOrder="stroke"
                  stroke="#f6f5f0"
                  strokeWidth="3.5"
                  strokeLinejoin="round"
                >
                  {b.tg_tps.toFixed(1)} t/s
                </text>
              );
            })}
          </g>
        ) : (
          <>
            <line
              x1={padL}
              y1={medY}
              x2={width - padR}
              y2={medY}
              stroke="#006d5b"
              strokeWidth="1.4"
              strokeDasharray="5 3"
              opacity="0.85"
            />
            <text
              x={padL + 6}
              y={medY - 6}
              textAnchor="start"
              fill="#006d5b"
              fontSize="9.5"
              fontWeight="600"
              fontFamily="JetBrains Mono, monospace"
            >
              ● latest clean median {cleanMedianTg.toFixed(1)} t/s
            </text>
            {medX !== null && (
              <line
                x1={medX}
                y1={padT}
                x2={medX}
                y2={height - padB}
                stroke="#006d5b"
                strokeWidth="1"
                strokeDasharray="3 4"
                opacity="0.35"
              />
            )}
          </>
        )}

        {/* Individual user submission datapoints (double-encoded: color + shape) */}
        {plotPts.map(({ obs, idx, xVal, yVal, buildLbl, dsLbl }) => {
          let cx = isDatasetMode
            ? toXDatasetSlot(xVal)
            : isBuildMode
              ? toXBuildSlot(xVal)
              : toXNumeric(xVal);
          if (isDatasetMode) {
            const siblings = perDatasetCounts.get(dsLbl) ?? [idx];
            const pos = siblings.indexOf(idx);
            const spread = siblings.length > 1 ? (pos - (siblings.length - 1) / 2) * 11 : 0;
            cx += spread;
          } else if (isBuildMode) {
            const siblings = perBuildCounts.get(buildLbl) ?? [idx];
            const pos = siblings.indexOf(idx);
            const spread = siblings.length > 1 ? (pos - (siblings.length - 1) / 2) * 11 : 0;
            cx += spread;
          }
          const cy = toY(yVal);
          const kind = obsKind(obs);
          const color = KIND_STYLE[kind].color;
          const isSelected = selectedIdx === idx;
          const dimmed = Boolean(
            (activeBuildLabel && activeBuildLabel !== buildLbl) ||
              (activeDataset && activeDataset !== dsLbl)
          );

          const labelOffsetY = !isDiscreteMode && Math.abs(cy - medY) < 7
            ? cy >= medY
              ? cy + 12
              : cy - 8
            : cy + 3;

          const showInlineLabel = !isDiscreteMode || isSelected;
          const placeLeft = cx > width - 120;

          return (
            <g
              key={`${obs.author}-${idx}`}
              style={{ cursor: "pointer" }}
              onMouseEnter={() => onHoverIdx(idx)}
              onClick={() => onPinIdx(idx)}
            >
              {isSelected && (
                <circle
                  cx={cx}
                  cy={cy}
                  r="11"
                  fill={color}
                  opacity="0.16"
                  stroke={color}
                  strokeWidth="1.2"
                  strokeDasharray="2 2"
                />
              )}
              <DatapointMarker kind={kind} cx={cx} cy={cy} selected={isSelected} dimmed={dimmed} />
              {showInlineLabel && (
                <text
                  x={placeLeft ? cx - 9 : cx + 9}
                  y={labelOffsetY}
                  textAnchor={placeLeft ? "end" : "start"}
                  fill={isSelected ? "#161614" : "#4b4a44"}
                  fontWeight={isSelected ? 700 : 500}
                  fontSize="9.5"
                  fontFamily="JetBrains Mono, monospace"
                  opacity={dimmed ? 0.35 : 1}
                  paintOrder="stroke"
                  stroke="#f6f5f0"
                  strokeWidth="3.5"
                  strokeLinejoin="round"
                >
                  @{obs.author}
                  {!isDiscreteMode && hasDatasets ? ` (${dsLbl})` : ""}
                </text>
              )}
            </g>
          );
        })}
      </svg>

      {activePt ? (
        <div className="dp-readout mono">
          <strong>@{activePt.obs.author}</strong> · {activePt.obs.engine_version} ·{" "}
          <strong>{activePt.dsLbl}</strong> · TG {activePt.obs.tg_tps.toFixed(1)} t/s · PP{" "}
          {activePt.obs.pp_tps.toFixed(0)} t/s
          {activePt.obs.power_watts != null
            ? ` · ${Math.round(activePt.obs.power_watts)}W (${(activePt.obs.tokens_per_watt ?? activePt.obs.tg_tps / activePt.obs.power_watts).toFixed(2)} t/s/W)`
            : ""}
          {activePt.obs.gpu_temp_c != null ? ` · ${Math.round(activePt.obs.gpu_temp_c)}°C` : ""}
          {" · "}
          {activePt.obs.power_tier.toUpperCase()}
          {activePt.obs.host_busy ? " · BUSY" : ""}
        </div>
      ) : (
        <div className="dp-readout" style={{ color: "var(--text-dim)" }}>
          Hover or click any datapoint to inspect that user&apos;s exact run and highlight it below.
        </div>
      )}
    </div>
  );
}
