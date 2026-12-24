import { Terminal } from "lucide-react";
import type { RegistryStats } from "../types";

interface Props {
  stats: RegistryStats | null;
  onOpenSubmit: () => void;
}

export function Header({ stats, onOpenSubmit }: Props) {
  return (
    <header className="topbar">
      <div className="brand">
        <div className="brand-mark">lm</div>
        <div>
          <h1>
            lmfind <span className="brand-tag">prototype v0.1</span>
          </h1>
          <p>
            Client-attested local LLM benchmarks &amp; downloadable tuning presets matched to your hardware
          </p>
        </div>
      </div>

      <div className="topbar-right">
        {stats && (
          <div className="stat-strip">
            <span>
              <strong>{stats.total_presets}</strong> presets
            </span>
            <span>
              <strong>{stats.verified_presets}</strong> CLI-verified
            </span>
            <span>
              <strong>{stats.unique_models}</strong> models
            </span>
            <span>
              <strong>{stats.unique_gpus}</strong> GPUs
            </span>
          </div>
        )}
        <button className="btn btn-primary" onClick={onOpenSubmit}>
          <Terminal size={15} />
          Submit via CLI
        </button>
      </div>
    </header>
  );
}

export function CliBanner() {
  return (
    <div className="cli-hint">
      <Terminal size={13} />
      <span>Client-only capture:</span>
      <code>lmfind capture</code>
      <span>·</span>
      <code>lmfind pull &lt;id&gt;</code>
    </div>
  );
}
