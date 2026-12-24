---
title: lmfind
emoji: 🧭
colorFrom: red
colorTo: gray
sdk: docker
app_port: 7860
suggested_hardware: cpu-basic
hf_oauth: true
hf_oauth_scopes:
  - openid
  - profile
short_description: Local LLM hardware benchmarks & verified tuning presets
---

# lmfind

A community hardware benchmark & runnable tuning-preset registry for local LLMs — **"ProtonDB for local inference."**

- **Live Web App:** https://huggingface.co/spaces/dureduck/lmfind ([direct URL](https://dureduck-lmfind.hf.space))
- **Open Benchmark Dataset:** https://huggingface.co/datasets/dureduck/lmfind-data
- **Source & Issues:** https://github.com/chenyenru/lmfind

Every entry in `lmfind` is **captured and attested directly by the CLI client** on real hardware, attributed to a **verified Hugging Face account**, and tied to a public **Hugging Face model repository (`owner/repo`)** so anyone can copy a verified launch command and run it immediately.

## Contribute Your Rig (Zero-Install via `uvx`)

Sign in once with a free read-only Hugging Face token (used only to verify your Hugging Face username server-side), then run one command:

```bash
# 1. One-time Hugging Face login (read-only token works)
uvx hf auth login

# 2A. Auto-detect a running llama-server, Ollama, vLLM, or MLX server, benchmark, and submit
uvx --from git+https://github.com/chenyenru/lmfind \
  lmfind capture --hf-repo unsloth/Qwen3-8B-GGUF

# 2B. Or wrap your launch command directly
uvx --from git+https://github.com/chenyenru/lmfind \
  lmfind bench --hf-repo unsloth/Qwen3-30B-A3B-GGUF -- \
  llama-server -m ./Qwen3-30B-A3B-UD-Q4_K_XL.gguf -c 32768 -ngl 99 -fa on -ctk q8_0 -ctv q8_0
```

### Find & Run the Best Setup for Your Rig

```bash
# Auto-detect your hardware and get top verified recommendations
uvx --from git+https://github.com/chenyenru/lmfind lmfind recommend

# Pull a launch command / preset.ini / Modelfile, or run directly
uvx --from git+https://github.com/chenyenru/lmfind lmfind pull <preset-id>
uvx --from git+https://github.com/chenyenru/lmfind lmfind run <preset-id>
```

## Key Features

- **Auto-detected configs & hardware:** Inspects running `llama-server`, Ollama, `vLLM`, and `mlx_lm.server` processes, `.gguf` binary headers, `.ini` presets, and local GPU/VRAM/RAM/power telemetry.
- **Multi-stage benchmark probes:** Warmup, repeated trials (median + std + IQR), TTFT/TPOT/ITL latency, cached-prefix context-depth scaling curves, NIAH long-context recall, output sanity checks, and `tok/s/W` + `J/tok` power efficiency.
- **Per-user datapoints, Stock vs. Eco & Engine Build comparison:** Multiple submissions on the same `(rig + model/quant + flags)` aggregate into one canonical setup with interactive scatter plots, Eco/Battery breakdowns, and chronological Engine Build deltas (`b5180 → b5412 → b5690`).
- **Color-blind-safe UI:** High-contrast Warm Paper palette with Okabe-Ito tones and redundant geometric markers (`●` Clean, `◆` Eco/Battery, `✕` Busy/Throttled).

## Self-Hosting on Hugging Face Spaces (Free)

`lmfind` runs on a free `cpu-basic` Docker Space (port `7860`) and persists community runs to a free Hugging Face Dataset repository (`presets.jsonl`):

1. Create a free Dataset repo (`<user>/lmfind-data`) and a free Docker Space (`<user>/lmfind`).
2. Push this repo to the Space.
3. In Space **Settings → Variables and secrets**, set:
   - Variable: `LMFIND_HF_DATASET_REPO` = `<user>/lmfind-data`
   - Secret: `HF_TOKEN` = a write token scoped to `<user>/lmfind-data`

## Local Development & Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for local setup, architecture notes, and PR guidelines:

```bash
uv sync --extra dev
uv run pytest
npm --prefix web install && npm --prefix web run build
uv run lmfind serve --port 8000
```

## License

[MIT](LICENSE)
