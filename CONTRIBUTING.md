# Contributing to lmfind

Thanks for helping build an open, client-attested local LLM hardware benchmark & tuning-preset registry!

There are two ways to contribute:

---

## 1. Contribute Hardware Benchmarks (No Repo Clone Needed)

Every entry in `lmfind` is captured directly by the CLI on real hardware and attributed to a verified Hugging Face account.

```bash
# 1. Sign in once with Hugging Face (a free read-only token works)
uvx hf auth login

# 2. Capture a running llama-server, Ollama, vLLM, or MLX server
uvx --from git+https://github.com/chenyenru/lmfind \
  lmfind capture --hf-repo <owner/repo>

# Or wrap a launch command directly
uvx --from git+https://github.com/chenyenru/lmfind \
  lmfind bench --hf-repo <owner/repo> -- \
  llama-server -m ./model.gguf -c 32768 -ngl 99 -fa on -ctk q8_0 -ctv q8_0
```

- A public Hugging Face repository (`owner/repo`) is required so other users can download and run your exact setup.
- Multiple users running the same `(setup + model/quant + flags)` merge into one canonical setup with per-user datapoints, Stock vs. Eco/Battery power breakdowns, and Engine Build progressions (`b5180 → b5412 → b5690`).

---

## 2. Contribute Code (Engines, Telemetry, Matching, UI)

### Local Setup

```bash
git clone https://github.com/chenyenru/lmfind.git
cd lmfind

# Python backend + CLI
uv sync --extra dev
uv run pytest

# React + Vite frontend
npm --prefix web install
npm --prefix web run build

# Run local server (API + built web UI)
uv run lmfind serve --port 8000
```

For hot-reload frontend development, run FastAPI on `:8000` (`uv run lmfind serve`) and Vite in another terminal (`npm --prefix web run dev`).

### Great Areas for PRs
- **Hardware telemetry:** Improving peak VRAM, power (`W`), and thermal readings across AMD ROCm/Vulkan, Intel Arc SYCL/Level Zero, Windows NVML/WMI, and Linux multi-GPU setups (`lmfind/hardware.py`, `lmfind/memory.py`).
- **Engine parsers & exporters:** Better flag detection and launch exporters for `llama.cpp`, `ik_llama.cpp`, `vLLM`, `SGLang`, `ExLlamaV2/V3`, `MLX`, and `Ollama` (`lmfind/config_detect.py`, `lmfind/exporters.py`).
- **Benchmark accuracy:** Context-depth curves, NIAH / perplexity / KLD probes, and concurrency waves (`lmfind/bench.py`, `lmfind/quality.py`).
- **Accessibility & UI:** Maintaining WCAG AA contrast and Okabe-Ito color-blind-safe shape/glyph encoding (`web/src/`).

### Before Opening a PR
1. Run the test suite: `uv run pytest`
2. Ensure the frontend builds with zero TypeScript errors: `npm --prefix web run build`
3. Add or update unit tests for any new parser, matcher, exporter, or API behavior.
