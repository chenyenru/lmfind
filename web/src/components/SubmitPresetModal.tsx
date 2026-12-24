import { useEffect, useState } from "react";
import { Check, Copy, RefreshCw, ShieldCheck, Terminal, X } from "lucide-react";
import { fetchStats } from "../api";

interface Props {
  open: boolean;
  initialCount: number;
  initialConfirmations: number;
  onClose: () => void;
  onNewSubmission: () => void;
}

type CaptureMode = "capture" | "wrap" | "gguf" | "ini";

export function SubmitPresetModal({
  open,
  initialCount,
  initialConfirmations,
  onClose,
  onNewSubmission,
}: Props) {
  const [mode, setMode] = useState<CaptureMode>("capture");
  const [wrappedCmd, setWrappedCmd] = useState(
    "llama-server -m ./Qwen3-30B-A3B-UD-Q4_K_XL.gguf -c 32768 -ngl 99 -fa on -ctk q8_0 -ctv q8_0"
  );
  const [ggufPath, setGgufPath] = useState("./models/Qwen3-30B-A3B-Q4_K_M.gguf");
  const [iniPath, setIniPath] = useState("./my-setup.ini");
  const [hfRepo, setHfRepo] = useState("unsloth/Qwen3-30B-A3B-GGUF");
  const [dataset, setDataset] = useState<"wikitext-2" | "ruler" | "random">("wikitext-2");
  const [profile, setProfile] = useState<"quick" | "full">("quick");
  const [dryRun, setDryRun] = useState(false);
  const [copied, setCopied] = useState(false);
  const [receivedCount, setReceivedCount] = useState(0);

  // Poll registry stats while modal is open so BOTH new presets AND recipe confirmations show live
  useEffect(() => {
    if (!open) {
      setReceivedCount(0);
      return;
    }
    const baseTotal = initialCount + initialConfirmations;
    const timer = window.setInterval(async () => {
      try {
        const stats = await fetchStats();
        const currentTotal = stats.total_presets + (stats.total_confirmations ?? 0);
        if (currentTotal > baseTotal + receivedCount) {
          setReceivedCount(currentTotal - baseTotal);
          onNewSubmission();
        }
      } catch {
        // ignore transient polling errors
      }
    }, 2500);
    return () => window.clearInterval(timer);
  }, [open, initialCount, initialConfirmations, receivedCount, onNewSubmission]);

  if (!open) return null;

  const isLocalHost = ["127.0.0.1", "localhost", "::1"].includes(window.location.hostname);
  const apiOrigin = window.location.origin;
  const defaultSpaceOrigin = "https://dureduck-lmfind.hf.space";
  const cliPrefix = isLocalHost
    ? "uv run lmfind"
    : "uvx --from git+https://github.com/chenyenru/lmfind lmfind";
  const apiFlag =
    apiOrigin.includes("5173") || apiOrigin === defaultSpaceOrigin ? "" : ` --api ${apiOrigin}`;
  const profileFlag = profile === "full" ? " --profile full" : "";
  const datasetFlag = mode === "capture" && dataset !== "wikitext-2" ? ` --dataset ${dataset}` : "";
  const dryFlag = dryRun ? " --dry-run" : "";
  const cleanHf = hfRepo.trim();
  const hfFlag = cleanHf ? ` --hf-repo ${cleanHf}` : "";

  let command = "";
  let description = "";
  if (mode === "capture") {
    command = `${cliPrefix} capture${hfFlag}${datasetFlag}${profileFlag}${dryFlag}${apiFlag}`;
    description =
      "Scans your running llama-server, Ollama, vLLM, or MLX process, merges CLI flags with live /props metadata, runs warmup + 3 trials + context scaling + sanity check + live memory telemetry, and submits directly. A public Hugging Face repo is required (auto-detected from -hf / GGUF header / HF cache, or pass --hf-repo).";
  } else if (mode === "wrap") {
    command = `${cliPrefix} bench${hfFlag}${profileFlag}${dryFlag}${apiFlag} -- ${wrappedCmd.trim()}`;
    description =
      "Parses your exact launch command and reads the GGUF binary header directly, runs multi-rep + multi-depth llama-bench, signs the attestation digest, and uploads directly. Requires a public Hugging Face repo so other users can download and run your setup.";
  } else if (mode === "gguf") {
    command = `${cliPrefix} bench ${ggufPath.trim()}${hfFlag}${profileFlag}${dryFlag}${apiFlag}`;
    description =
      "Reads model name, architecture, MoE experts, and quantization straight from the .gguf binary header, benchmarks with llama-bench, and submits automatically. Pass --hf-repo if the GGUF header does not embed a Hugging Face repository.";
  } else {
    command = `${cliPrefix} bench --preset ${iniPath.trim()}${hfFlag}${profileFlag}${dryFlag}${apiFlag}`;
    description =
      "Reads flags and model reference from your llama.cpp `.ini` or vLLM `config.yaml` preset file, benchmarks locally, and uploads the attested result (requires a public Hugging Face repo).";
  }

  const copyCommand = async () => {
    await navigator.clipboard.writeText(command);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1600);
  };

  return (
    <div className="overlay overlay-center" onClick={onClose}>
      <div className="modal" onClick={(e) => e.stopPropagation()}>
        <div className="drawer-header">
          <div>
            <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
              <span
                className="badge"
                style={{ background: "var(--green-soft)", color: "var(--green)" }}
              >
                <ShieldCheck size={12} /> Client-Attested Submissions Only
              </span>
            </div>
            <h2>Submit Directly from the lmfind Client</h2>
            <p style={{ margin: "4px 0 0", fontSize: 12.5, color: "var(--text-muted)" }}>
              Manual web score entry is disabled. The CLI auto-detects your hardware, model metadata,
              and engine flags so every benchmark is reproducible.
            </p>
          </div>
          <button className="btn btn-sm" onClick={onClose}>
            <X size={15} />
          </button>
        </div>

        <div className="tabs" style={{ marginTop: 16 }}>
          <button
            type="button"
            className={`pill ${mode === "capture" ? "active" : ""}`}
            onClick={() => setMode("capture")}
          >
            1. Running Server (Auto)
          </button>
          <button
            type="button"
            className={`pill ${mode === "wrap" ? "active" : ""}`}
            onClick={() => setMode("wrap")}
          >
            2. Wrap Launch Command
          </button>
          <button
            type="button"
            className={`pill ${mode === "gguf" ? "active" : ""}`}
            onClick={() => setMode("gguf")}
          >
            3. Local .gguf File
          </button>
          <button
            type="button"
            className={`pill ${mode === "ini" ? "active" : ""}`}
            onClick={() => setMode("ini")}
          >
            4. Preset (.ini / .yaml)
          </button>
        </div>

        <p style={{ fontSize: 13, color: "var(--text-muted)", lineHeight: 1.5, margin: "10px 0 12px" }}>
          {description}
        </p>

        {mode === "wrap" && (
          <div className="field" style={{ marginBottom: 12 }}>
            <label>Paste your existing launch command</label>
            <input
              className="mono"
              value={wrappedCmd}
              onChange={(e) => setWrappedCmd(e.target.value)}
            />
          </div>
        )}

        {mode === "gguf" && (
          <div className="field" style={{ marginBottom: 12 }}>
            <label>Path to your local .gguf model</label>
            <input
              className="mono"
              value={ggufPath}
              onChange={(e) => setGgufPath(e.target.value)}
            />
          </div>
        )}

        {mode === "ini" && (
          <div className="field" style={{ marginBottom: 12 }}>
            <label>Path to your llama.cpp .ini or vLLM .yaml file</label>
            <input
              className="mono"
              placeholder="./my-setup.ini or ./vllm-config.yaml"
              value={iniPath}
              onChange={(e) => setIniPath(e.target.value)}
            />
          </div>
        )}

        <div className="field" style={{ marginBottom: 12 }}>
          <label>Hugging Face Repository (required · owner/repo or URL)</label>
          <input
            className="mono"
            placeholder="e.g. unsloth/Qwen3-30B-A3B-GGUF"
            value={hfRepo}
            onChange={(e) => setHfRepo(e.target.value)}
          />
        </div>

        {mode === "capture" && (
          <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap", marginBottom: 12 }}>
            <span style={{ fontSize: 11.5, fontWeight: 600, color: "var(--text-muted)", textTransform: "uppercase", letterSpacing: "0.05em" }}>
              Dataset:
            </span>
            <button
              type="button"
              className={`pill ${dataset === "wikitext-2" ? "active" : ""}`}
              onClick={() => setDataset("wikitext-2")}
            >
              WikiText-2
            </button>
            <button
              type="button"
              className={`pill ${dataset === "ruler" ? "active" : ""}`}
              onClick={() => setDataset("ruler")}
            >
              Coding / RULER
            </button>
            <button
              type="button"
              className={`pill ${dataset === "random" ? "active" : ""}`}
              onClick={() => setDataset("random")}
            >
              Random (Kernel)
            </button>
          </div>
        )}

        <div className="code-block" style={{ whiteSpace: "pre-wrap", wordBreak: "break-all" }}>
          {command}
        </div>
        <p style={{ margin: "6px 0 0", fontSize: 11.5, color: "var(--text-muted)", lineHeight: 1.45 }}>
          <strong>Hugging Face identity required:</strong> run{" "}
          <code className="mono" style={{ color: "var(--accent)", fontWeight: 600 }}>
            uvx hf auth login
          </code>{" "}
          once (a free read-only token works — used only to verify your Hugging Face username server-side
          {!isLocalHost ? "; zero repo clone needed" : ""}).
        </p>

        <div
          style={{
            display: "flex",
            justifyContent: "space-between",
            alignItems: "center",
            gap: 10,
            marginTop: 12,
            flexWrap: "wrap",
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
            <div style={{ display: "inline-flex", gap: 6 }}>
              <button
                type="button"
                className={`pill ${profile === "quick" ? "active" : ""}`}
                onClick={() => setProfile("quick")}
              >
                Quick (3× + 4k ctx)
              </button>
              <button
                type="button"
                className={`pill ${profile === "full" ? "active" : ""}`}
                onClick={() => setProfile("full")}
              >
                Full (sweep up to 32k)
              </button>
            </div>
            <label className="checkbox-label">
              <input
                type="checkbox"
                checked={dryRun}
                onChange={(e) => setDryRun(e.target.checked)}
              />
              <code className="mono">--dry-run</code>
            </label>
          </div>

          <div style={{ display: "flex", gap: 8 }}>
            <button type="button" className="btn btn-primary btn-sm" onClick={copyCommand}>
              {copied ? <Check size={13} /> : <Copy size={13} />}
              {copied ? "Copied!" : "Copy CLI Command"}
            </button>
          </div>
        </div>

        <div
          className="notes-box"
          style={{
            marginTop: 16,
            display: "flex",
            alignItems: "center",
            justifyContent: "space-between",
            gap: 12,
          }}
        >
          <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
            <Terminal size={15} color={receivedCount > 0 ? "var(--green)" : "var(--accent)"} />
            {receivedCount > 0 ? (
              <span style={{ color: "var(--green)", fontWeight: 600 }}>
                Received {receivedCount} new client submission{receivedCount > 1 ? "s" : ""} — table updated!
              </span>
            ) : (
              <span>
                Listening for incoming client submissions… run the command above in your terminal.
              </span>
            )}
          </div>
          <button
            type="button"
            className="btn btn-sm"
            onClick={() => {
              onNewSubmission();
            }}
          >
            <RefreshCw size={12} />
            Refresh
          </button>
        </div>
      </div>
    </div>
  );
}
