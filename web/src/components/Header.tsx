import { LogIn, LogOut, Terminal } from "lucide-react";
import type { AuthUser, RegistryStats } from "../types";

interface Props {
  stats: RegistryStats | null;
  authUser: AuthUser | null;
  onOpenSubmit: () => void;
}

export function Header({ stats, authUser, onOpenSubmit }: Props) {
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
        {authUser?.oauth_enabled &&
          (authUser.authenticated && authUser.username ? (
            <div className="hf-user-pill">
              <span className="mono">@{authUser.username}</span>
              <a
                className="btn btn-sm"
                href={authUser.logout_url}
                title="Sign out of Hugging Face"
                style={{ padding: "3px 7px" }}
              >
                <LogOut size={12} />
              </a>
            </div>
          ) : (
            <a className="btn btn-sm" href={authUser.login_url} title="Sign in with Hugging Face to upvote">
              <LogIn size={13} />
              Sign in with HF
            </a>
          ))}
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
