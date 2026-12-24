import { useState } from "react";
import { Cpu, RotateCcw } from "lucide-react";
import { fetchLocalHardware } from "../api";
import type { BenchmarkDatasetKind, EngineKind, FilterState, GoalKind } from "../types";
import { CliBanner } from "./Header";

interface RigShortcut {
  label: string;
  gpu_query: string;
  vram_gb: string;
  ram_gb: string;
  os: string;
  backend: string;
  unified_memory: "" | "true" | "false";
}

const RIG_SHORTCUTS: RigShortcut[] = [
  { label: "Any Setup", gpu_query: "", vram_gb: "", ram_gb: "", os: "", backend: "", unified_memory: "" },
  { label: "RTX 3060 12GB", gpu_query: "RTX 3060", vram_gb: "12", ram_gb: "32", os: "", backend: "", unified_memory: "false" },
  { label: "RTX 4060 Ti 16GB", gpu_query: "4060 Ti", vram_gb: "16", ram_gb: "32", os: "", backend: "", unified_memory: "false" },
  { label: "RTX 3090 24GB", gpu_query: "RTX 3090", vram_gb: "24", ram_gb: "64", os: "", backend: "", unified_memory: "false" },
  { label: "RTX 4090 24GB", gpu_query: "RTX 4090", vram_gb: "24", ram_gb: "64", os: "", backend: "", unified_memory: "false" },
  { label: "RTX 5090 32GB", gpu_query: "RTX 5090", vram_gb: "32", ram_gb: "96", os: "", backend: "", unified_memory: "false" },
  { label: "2× RTX 3090 48GB", gpu_query: "2x RTX 3090", vram_gb: "48", ram_gb: "128", os: "", backend: "", unified_memory: "false" },
  { label: "M2 16GB", gpu_query: "M2", vram_gb: "11", ram_gb: "16", os: "macos", backend: "metal", unified_memory: "true" },
  { label: "M4 Pro 48GB", gpu_query: "M4 Pro", vram_gb: "38", ram_gb: "48", os: "macos", backend: "metal", unified_memory: "true" },
  { label: "M4 Max 128GB", gpu_query: "M4 Max", vram_gb: "108", ram_gb: "128", os: "macos", backend: "metal", unified_memory: "true" },
  { label: "M5 24GB", gpu_query: "M5", vram_gb: "18.7", ram_gb: "24", os: "macos", backend: "metal", unified_memory: "true" },
  { label: "Strix Halo 128GB", gpu_query: "Strix Halo", vram_gb: "112", ram_gb: "128", os: "linux", backend: "vulkan", unified_memory: "true" },
  { label: "CPU Only 32GB", gpu_query: "", vram_gb: "0", ram_gb: "32", os: "", backend: "cpu", unified_memory: "false" },
  { label: "CPU Only 64GB", gpu_query: "", vram_gb: "0", ram_gb: "64", os: "", backend: "cpu", unified_memory: "false" },
  { label: "EPYC / 128GB CPU", gpu_query: "EPYC", vram_gb: "0", ram_gb: "128", os: "linux", backend: "cpu", unified_memory: "false" },
];

interface BrowserRigGuess {
  gpu_query: string;
  vram_gb: string;
  ram_gb: string;
  os: string;
  backend: string;
  unified_memory: "" | "true" | "false";
  note: string;
}

function inferKnownVramGb(gpu: string): string {
  const g = gpu.toLowerCase();
  if (g.includes("5090")) return "32";
  if (g.includes("4090") || g.includes("3090") || g.includes("7900 xtx")) return "24";
  if (g.includes("7900 xt")) return "20";
  if (g.includes("4080") || g.includes("5080") || g.includes("4070 ti super") || g.includes("4060 ti 16")) return "16";
  if (g.includes("4070") || g.includes("3060") || g.includes("b580") || g.includes("6700 xt")) return "12";
  if (g.includes("3080")) return "10";
  if (g.includes("4060") || g.includes("3070")) return "8";
  return "";
}

async function detectBrowserRig(): Promise<BrowserRigGuess> {
  const ua = navigator.userAgent.toLowerCase();
  const os = ua.includes("mac") ? "macos" : ua.includes("win") ? "windows" : "linux";
  let rawGpu = "";

  // 1. Try WebGPU adapter info
  try {
    const navAny = navigator as Navigator & {
      gpu?: { requestAdapter: () => Promise<{ info?: { description?: string; vendor?: string; architecture?: string } } | null> };
      deviceMemory?: number;
    };
    if (navAny.gpu) {
      const adapter = await navAny.gpu.requestAdapter();
      const info = adapter?.info;
      rawGpu = [info?.description, info?.vendor, info?.architecture].filter(Boolean).join(" ").trim();
    }
  } catch {
    // ignore and fall back to WebGL
  }

  // 2. Fallback to WebGL unmasked renderer
  if (!rawGpu) {
    try {
      const canvas = document.createElement("canvas");
      const gl = canvas.getContext("webgl") || canvas.getContext("experimental-webgl");
      if (gl && "getExtension" in gl) {
        const ext = (gl as WebGLRenderingContext).getExtension("WEBGL_debug_renderer_info");
        if (ext) {
          const renderer = (gl as WebGLRenderingContext).getParameter(ext.UNMASKED_RENDERER_WEBGL);
          if (typeof renderer === "string") rawGpu = renderer;
        }
      }
    } catch {
      // ignore
    }
  }

  // Clean ANGLE wrapper strings like "ANGLE (Apple, ANGLE Metal Renderer: Apple M4, Unspecified Version)"
  let cleanGpu = rawGpu;
  const angleInner = rawGpu.match(/ANGLE \([^,]+,\s*(?:ANGLE Metal Renderer:\s*)?([^,)]+)/i);
  if (angleInner?.[1]) {
    cleanGpu = angleInner[1].replace(/Direct3D\d+.*$/i, "").trim();
  }
  cleanGpu = cleanGpu.replace(/\(R\)|\(TM\)/gi, "").replace(/\s+/g, " ").trim();

  const low = cleanGpu.toLowerCase();
  const isApple = os === "macos" || low.includes("apple") || /\bm[1-5]\b/.test(low);
  const isNvidia = low.includes("nvidia") || low.includes("rtx") || low.includes("gtx");
  const isAmd = low.includes("amd") || low.includes("radeon");
  const isIntel = low.includes("intel") || low.includes("arc");

  const backend = isApple ? "metal" : isNvidia ? "cuda" : isAmd ? "vulkan" : isIntel ? "sycl" : "";
  const unified_memory: "" | "true" | "false" = isApple ? "true" : isNvidia || isAmd || isIntel ? "false" : "";
  const vram_gb = isApple ? "" : inferKnownVramGb(cleanGpu);
  const devMem = (navigator as Navigator & { deviceMemory?: number }).deviceMemory;
  const cpuThreads = navigator.hardwareConcurrency;
  const ram_gb = devMem && devMem >= 4 ? String(devMem) : "";

  const gpuQuery = isApple
    ? cleanGpu.match(/Apple\s+M\d+(?:\s+(?:Pro|Max|Ultra))?/i)?.[0] ?? "Apple"
    : cleanGpu.match(/(?:RTX|GTX)\s+\d{4}(?:\s+(?:Ti|Super))*/i)?.[0] ??
      cleanGpu.match(/RX\s+\d{4}(?:\s+(?:XTX|XT))?/i)?.[0] ??
      cleanGpu.match(/Arc\s+[AB]\d{3}/i)?.[0] ??
      cleanGpu.slice(0, 32);

  const threadNote = cpuThreads ? ` · ${cpuThreads} CPU threads` : "";
  return {
    gpu_query: gpuQuery,
    vram_gb,
    ram_gb,
    os,
    backend,
    unified_memory,
    note: gpuQuery
      ? `Detected ${gpuQuery} (${backend || os}${threadNote}) via browser — enter exact VRAM/RAM or run \`lmfind recommend\` locally for hardware-level detection.`
      : `Browser hides exact GPU model (${os}${threadNote}) — enter your VRAM/RAM or pick a setup preset above.`,
  };
}

interface Props {
  filters: FilterState;
  onChange: (next: FilterState) => void;
  onReset: () => void;
}

export function HardwareMatcherBar({ filters, onChange, onReset }: Props) {
  const [detecting, setDetecting] = useState(false);
  const [detectNote, setDetectNote] = useState<string | null>(null);

  const update = <K extends keyof FilterState>(key: K, value: FilterState[K]) => {
    onChange({ ...filters, [key]: value });
  };

  const handleDetectMyRig = async () => {
    setDetecting(true);
    setDetectNote(null);
    const isLocalHost = ["127.0.0.1", "localhost", "::1"].includes(window.location.hostname);
    try {
      if (isLocalHost) {
        const hw = await fetchLocalHardware();
        onChange({
          ...filters,
          gpu_query: hw.gpus[0]?.name ?? hw.cpu,
          vram_gb: String(hw.total_vram_gb),
          ram_gb: String(hw.system_ram_gb),
          os: hw.os,
          backend: hw.backend,
          unified_memory: hw.unified_memory ? "true" : "false",
          hide_oom: true,
        });
        return;
      }
      const guess = await detectBrowserRig();
      setDetectNote(guess.note);
      onChange({
        ...filters,
        gpu_query: guess.gpu_query,
        vram_gb: guess.vram_gb || filters.vram_gb,
        ram_gb: guess.ram_gb || filters.ram_gb,
        os: guess.os,
        backend: guess.backend,
        unified_memory: guess.unified_memory,
        hide_oom: Boolean(guess.vram_gb),
      });
    } catch {
      const guess = await detectBrowserRig();
      setDetectNote(guess.note);
      onChange({
        ...filters,
        gpu_query: guess.gpu_query,
        vram_gb: guess.vram_gb || filters.vram_gb,
        ram_gb: guess.ram_gb || filters.ram_gb,
        os: guess.os,
        backend: guess.backend,
        unified_memory: guess.unified_memory,
        hide_oom: Boolean(guess.vram_gb),
      });
    } finally {
      setDetecting(false);
    }
  };

  const activeRig = RIG_SHORTCUTS.find(
    (r) =>
      r.gpu_query === filters.gpu_query &&
      r.vram_gb === filters.vram_gb &&
      r.ram_gb === filters.ram_gb
  )?.label;

  return (
    <section className="matcher-card">
      <div className="rig-pills">
        <button
          type="button"
          className="btn btn-primary btn-sm"
          onClick={() => void handleDetectMyRig()}
          disabled={detecting}
          title="Auto-detect your machine's GPU, VRAM, RAM, and OS"
        >
          <Cpu size={13} />
          {detecting ? "Detecting..." : "Detect My Setup"}
        </button>
        <span className="rig-label" style={{ marginLeft: 4 }}>
          Or Pick Setup:
        </span>
        {RIG_SHORTCUTS.map((rig) => (
          <button
            key={rig.label}
            type="button"
            className={`pill ${activeRig === rig.label ? "active" : ""}`}
            onClick={() =>
              onChange({
                ...filters,
                gpu_query: rig.gpu_query,
                vram_gb: rig.vram_gb,
                ram_gb: rig.ram_gb,
                os: rig.os,
                backend: rig.backend,
                unified_memory: rig.unified_memory,
                hide_oom: Boolean(rig.vram_gb),
              })
            }
          >
            {rig.label}
          </button>
        ))}
      </div>

      <div className="filter-grid">
        <div className="field">
          <label htmlFor="f-model">Model / Tag / Build</label>
          <input
            id="f-model"
            placeholder="e.g. Qwen3, moe, b5690..."
            value={filters.model_query}
            onChange={(e) => update("model_query", e.target.value)}
          />
        </div>

        <div className="field">
          <label htmlFor="f-gpu">GPU / CPU / Chip</label>
          <input
            id="f-gpu"
            placeholder="e.g. 3090, M5, EPYC, 7950X"
            value={filters.gpu_query}
            onChange={(e) => update("gpu_query", e.target.value)}
          />
        </div>

        <div className="field">
          <label htmlFor="f-vram">Your VRAM (GB)</label>
          <input
            id="f-vram"
            type="number"
            min="0"
            step="1"
            placeholder="e.g. 24"
            value={filters.vram_gb}
            onChange={(e) => update("vram_gb", e.target.value)}
          />
        </div>

        <div className="field">
          <label htmlFor="f-ram">System RAM (GB)</label>
          <input
            id="f-ram"
            type="number"
            min="0"
            step="1"
            placeholder="e.g. 64"
            value={filters.ram_gb}
            onChange={(e) => update("ram_gb", e.target.value)}
          />
        </div>

        <div className="field">
          <label htmlFor="f-engine">Engine</label>
          <select
            id="f-engine"
            value={filters.engine}
            onChange={(e) => update("engine", e.target.value as "" | EngineKind)}
          >
            <option value="">All Engines</option>
            <option value="llama.cpp">llama.cpp</option>
            <option value="vllm">vLLM</option>
            <option value="mlx">MLX</option>
          </select>
        </div>

        <div className="field">
          <label htmlFor="f-goal">Optimize For</label>
          <select
            id="f-goal"
            value={filters.goal}
            onChange={(e) => update("goal", e.target.value as GoalKind)}
          >
            <option value="balanced">Balanced Fit</option>
            <option value="max_tg">Max Decode (tok/s)</option>
            <option value="max_pp">Max Prefill (tok/s)</option>
            <option value="max_ctx">Max Context Window</option>
            <option value="max_eff">Max Efficiency (tok/s/W)</option>
          </select>
        </div>
      </div>

      <div className="filter-footer">
        <div className="toggles">
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={filters.verified_only}
              onChange={(e) => update("verified_only", e.target.checked)}
            />
            CLI-verified only
          </label>
          <label className="checkbox-label">
            <input
              type="checkbox"
              checked={filters.hide_oom}
              onChange={(e) => update("hide_oom", e.target.checked)}
            />
            Hide presets exceeding my VRAM/RAM
          </label>
          <select
            aria-label="Filter by benchmark dataset"
            className="inline-select"
            value={filters.dataset}
            onChange={(e) => update("dataset", e.target.value as "" | BenchmarkDatasetKind)}
          >
            <option value="">All Datasets / Methods</option>
            <option value="wikitext-2">Live · WikiText-2</option>
            <option value="ruler">Live · Coding / RULER</option>
            <option value="random">Live · Random</option>
            <option value="llama-bench">Bare-metal · llama-bench</option>
            <option value="vllm-random">vLLM · vllm bench serve</option>
          </select>
          <button type="button" className="btn btn-sm" onClick={onReset}>
            <RotateCcw size={12} />
            Reset
          </button>
        </div>
        <CliBanner />
      </div>
      {detectNote && (
        <div
          style={{
            marginTop: 8,
            fontSize: 11.5,
            color: "var(--text-muted)",
            background: "var(--bg)",
            border: "1px solid var(--border)",
            borderRadius: 5,
            padding: "5px 9px",
          }}
        >
          {detectNote}
        </div>
      )}
    </section>
  );
}
