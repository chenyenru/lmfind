"""Auto-detect local LLM configs from CLI commands, .ini presets, running processes, and live servers."""

from __future__ import annotations

import configparser
import platform
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from lmfind.gguf import parse_params_from_text, parse_quant_from_filename, read_gguf_metadata
from lmfind.schemas import (
    ConfigSourceKind,
    EngineConfig,
    EngineKind,
    ModelSpec,
    is_valid_hf_repo,
    normalize_hf_repo,
)


def extract_hf_repo_from_cache_path(model_path: str | None) -> str | None:
    """Infer `owner/repo` from standard Hugging Face Hub or llama.cpp cache paths."""
    if not model_path:
        return None
    p = model_path.replace("\\", "/")
    # Standard HF hub cache: .../models--owner--repo/snapshots/...
    m_hub = re.search(r"/models--([^/]+)--([^/]+)(?:/|$)", p)
    if m_hub:
        cand = f"{m_hub.group(1)}/{m_hub.group(2)}"
        if is_valid_hf_repo(cand):
            return normalize_hf_repo(cand)
    # llama.cpp `-hf` cache: .../llama.cpp/owner_repo-GGUF_filename.gguf
    m_llama = re.search(r"/llama\.cpp/([A-Za-z0-9.-]+)_([A-Za-z0-9._-]+-GGUF)_", p, re.IGNORECASE)
    if m_llama:
        cand = f"{m_llama.group(1)}/{m_llama.group(2)}"
        if is_valid_hf_repo(cand):
            return normalize_hf_repo(cand)
    return None


@dataclass
class DetectedConfig:
    config_source: ConfigSourceKind
    engine_config: EngineConfig
    model: ModelSpec
    model_path: str | None = None
    server_url: str | None = None
    raw_command: str | None = None
    pid: int | None = None
    notes: list[str] = field(default_factory=list)


def _bool_flag(val: str | None, default: bool = True) -> bool:
    if val is None:
        return default
    return val.lower() not in ("0", "false", "off", "no")


def _model_spec_from_path_or_repo(
    model_path: str | None = None,
    hf_repo: str | None = None,
    fallback_name: str | None = None,
    engine: EngineKind = "llama.cpp",
) -> ModelSpec:
    """Resolve ModelSpec from a local GGUF header (when readable) or HF repo/filename heuristics."""
    cache_repo = extract_hf_repo_from_cache_path(model_path)
    norm_explicit = normalize_hf_repo(hf_repo) if hf_repo else ""
    if model_path and Path(model_path).is_file() and model_path.lower().endswith(".gguf"):
        meta = read_gguf_metadata(model_path)
        meta_repo = normalize_hf_repo(meta.hf_repo) if meta.hf_repo else ""
        chosen_repo = (
            norm_explicit
            if is_valid_hf_repo(norm_explicit)
            else meta_repo
            if is_valid_hf_repo(meta_repo)
            else cache_repo
            if cache_repo and is_valid_hf_repo(cache_repo)
            else f"local/{Path(model_path).stem}"
        )
        return ModelSpec(
            name=meta.name,
            hf_repo=chosen_repo,
            filename=Path(model_path).name,
            params_b=meta.params_b or 8.0,
            active_params_b=meta.active_params_b,
            architecture="moe" if meta.is_moe else "dense",
            quant=meta.quant,
            file_size_gb=meta.file_size_gb or 1.0,
        )

    # Parse `repo:QUANT` format used by llama-server `-hf`
    quant = "UNKNOWN"
    clean_repo = hf_repo or ""
    if ":" in clean_repo and not clean_repo.lower().startswith(("http://", "https://")):
        clean_repo, quant = clean_repo.rsplit(":", 1)
    elif clean_repo.lower().startswith(("http://", "https://")):
        clean_repo = normalize_hf_repo(clean_repo)
    if clean_repo and is_valid_hf_repo(clean_repo):
        clean_repo = normalize_hf_repo(clean_repo)
    elif not clean_repo and cache_repo:
        clean_repo = cache_repo

    fname = Path(model_path).name if model_path else None
    if quant == "UNKNOWN" and fname:
        quant = parse_quant_from_filename(fname)
    if quant == "UNKNOWN":
        if engine == "vllm":
            quant = "FP8" if "fp8" in clean_repo.lower() else "AWQ" if "awq" in clean_repo.lower() else "BF16"
        elif engine == "mlx":
            quant = "4bit-mlx" if "4bit" in clean_repo.lower() else "8bit-mlx" if "8bit" in clean_repo.lower() else "mlx"
        else:
            quant = "Q4_K_M"

    inferred_name = (
        fallback_name
        or (clean_repo.split("/")[-1] if clean_repo else None)
        or (Path(model_path).stem if model_path else "Unknown-Model")
    )
    inferred_name = re.sub(r"-GGUF$", "", inferred_name, flags=re.IGNORECASE)
    params_b, active_b = parse_params_from_text(f"{inferred_name} {fname or ''} {clean_repo}")
    file_size = (
        round(Path(model_path).stat().st_size / (1024**3), 2)
        if model_path and Path(model_path).is_file()
        else round((params_b or 8.0) * 0.6, 1)
    )
    return ModelSpec(
        name=inferred_name,
        hf_repo=clean_repo or f"local/{inferred_name}",
        filename=fname,
        params_b=params_b or 8.0,
        active_params_b=active_b,
        architecture="moe" if active_b is not None else "dense",
        quant=quant,
        file_size_gb=max(file_size, 0.5),
    )


def parse_command_line(
    argv: list[str] | str,
    config_source: ConfigSourceKind = "wrapped_cmd",
    pid: int | None = None,
) -> DetectedConfig:
    """Parse an actual llama-server, llama-cli, vllm serve, or mlx_lm.server invocation.

    Handles Python-wrapped entrypoints such as `python3 -m vllm.entrypoints.openai.api_server ...`
    and `python -m mlx_lm.server ...`.
    """
    tokens = shlex.split(argv) if isinstance(argv, str) else list(argv)
    if not tokens:
        raise ValueError("Empty command line")

    raw_cmd = shlex.join(tokens)

    # Normalize python -m <module> wrappers so parsers inspect only the executable/module token
    norm_tokens = list(tokens)
    if Path(tokens[0]).name.lower().startswith("python"):
        for idx, tok in enumerate(tokens[1:4], start=1):
            low = tok.lower()
            if any(k in low for k in ("vllm", "mlx_lm", "mlx.server", "llama-server")):
                norm_tokens = tokens[idx:]
                break

    entry_raw = norm_tokens[0].lower()
    exe_name = Path(norm_tokens[0]).name.lower()
    if "vllm" in exe_name or entry_raw.startswith("vllm."):
        return _parse_vllm_tokens(norm_tokens, raw_cmd, config_source, pid)
    if "mlx_lm" in entry_raw or "mlx" in exe_name:
        return _parse_mlx_tokens(norm_tokens, raw_cmd, config_source, pid)
    return _parse_llama_tokens(norm_tokens, raw_cmd, config_source, pid)


def _parse_llama_tokens(
    tokens: list[str],
    raw_cmd: str,
    config_source: ConfigSourceKind,
    pid: int | None,
) -> DetectedConfig:
    model_path: str | None = None
    hf_repo: str | None = None
    ctx_size = 8192
    gpu_layers: int | None = 99
    threads: int | None = None
    batch_size: int | None = None
    ubatch_size: int | None = None
    flash_attn = False
    kv_k: str | None = None
    kv_v: str | None = None
    tensor_split: str | None = None
    override_tensors: list[str] = []
    extra_flags: list[str] = []
    sampling: dict[str, Any] = {}
    host = "127.0.0.1"
    port = 8080

    i = 1
    while i < len(tokens):
        tok = tokens[i]
        # Support `--flag=value` syntax
        val: str | None = None
        if "=" in tok and tok.startswith("-"):
            flag, val = tok.split("=", 1)
            step = 1
        else:
            flag = tok
            val = tokens[i + 1] if i + 1 < len(tokens) and not tokens[i + 1].startswith("-") else None
            step = 2 if val is not None else 1

        if flag in ("-m", "--model") and val:
            model_path = val
        elif flag in ("-hf", "--hf-repo") and val:
            hf_repo = val
        elif flag in ("-c", "--ctx-size") and val:
            ctx_size = int(val)
        elif flag in ("-ngl", "--n-gpu-layers", "--gpu-layers") and val:
            gpu_layers = 99 if val.lower() == "all" else int(val)
        elif flag in ("-t", "--threads") and val:
            threads = int(val)
        elif flag in ("-b", "--batch-size") and val:
            batch_size = int(val)
        elif flag in ("-ub", "--ubatch-size") and val:
            ubatch_size = int(val)
        elif flag in ("-fa", "--flash-attn"):
            flash_attn = _bool_flag(val, default=True)
            if val is None:
                step = 1
        elif flag in ("-ctk", "--cache-type-k") and val:
            kv_k = val
        elif flag in ("-ctv", "--cache-type-v") and val:
            kv_v = val
        elif flag in ("-ts", "--tensor-split") and val:
            tensor_split = val
        elif flag in ("-ot", "--override-tensor") and val:
            override_tensors.append(val)
        elif flag == "--temp" and val:
            sampling["temp"] = float(val)
        elif flag == "--top-p" and val:
            sampling["top_p"] = float(val)
        elif flag == "--top-k" and val:
            sampling["top_k"] = int(val)
        elif flag == "--min-p" and val:
            sampling["min_p"] = float(val)
        elif flag == "--repeat-penalty" and val:
            sampling["repeat_penalty"] = float(val)
        elif flag == "--host" and val:
            host = val
        elif flag == "--port" and val:
            port = int(val)
        elif flag in ("--no-mmap", "--jinja", "--mlock", "--cont-batching", "--metrics"):
            extra_flags.append(flag)
            step = 1
        elif flag in ("--split-mode", "--reasoning-format") and val:
            extra_flags.extend([flag, val])
        i += step

    model = _model_spec_from_path_or_repo(model_path=model_path, hf_repo=hf_repo, engine="llama.cpp")
    cfg = EngineConfig(
        engine="llama.cpp",
        engine_version="detected",
        ctx_size=ctx_size,
        gpu_layers=gpu_layers,
        threads=threads,
        batch_size=batch_size,
        ubatch_size=ubatch_size,
        flash_attn=flash_attn,
        kv_cache_k=kv_k,
        kv_cache_v=kv_v,
        tensor_split=tensor_split,
        override_tensors=override_tensors,
        extra_flags=extra_flags,
        sampling=sampling,
    )
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    return DetectedConfig(
        config_source=config_source,
        engine_config=cfg,
        model=model,
        model_path=model_path,
        server_url=f"http://{connect_host}:{port}",
        raw_command=raw_cmd,
        pid=pid,
    )


def _parse_vllm_tokens(
    tokens: list[str],
    raw_cmd: str,
    config_source: ConfigSourceKind,
    pid: int | None,
) -> DetectedConfig:
    hf_repo: str | None = None
    ctx_size = 16384
    tp = 1
    gpu_util: float | None = 0.9
    kv_dtype: str | None = None
    extra_flags: list[str] = []
    host = "127.0.0.1"
    port = 8000

    i = 1
    if i < len(tokens) and tokens[i] == "serve":
        i += 1
        if i < len(tokens) and not tokens[i].startswith("-"):
            hf_repo = tokens[i]
            i += 1

    while i < len(tokens):
        tok = tokens[i]
        val: str | None = None
        if "=" in tok and tok.startswith("-"):
            flag, val = tok.split("=", 1)
            step = 1
        else:
            flag = tok
            val = tokens[i + 1] if i + 1 < len(tokens) and not tokens[i + 1].startswith("-") else None
            step = 2 if val is not None else 1

        if flag == "--model" and val:
            hf_repo = val
        elif flag == "--max-model-len" and val:
            ctx_size = int(val)
        elif flag in ("-tp", "--tensor-parallel-size") and val:
            tp = int(val)
        elif flag == "--gpu-memory-utilization" and val:
            gpu_util = float(val)
        elif flag == "--kv-cache-dtype" and val:
            kv_dtype = val
        elif flag == "--host" and val:
            host = val
        elif flag == "--port" and val:
            port = int(val)
        elif flag in ("--enable-prefix-caching", "--enable-chunked-prefill", "--enable-auto-tool-choice"):
            extra_flags.append(flag)
            step = 1
        elif flag in ("--quantization", "--tool-call-parser") and val:
            extra_flags.extend([flag, val])
        i += step

    model = _model_spec_from_path_or_repo(hf_repo=hf_repo, engine="vllm")
    cfg = EngineConfig(
        engine="vllm",
        engine_version="detected",
        ctx_size=ctx_size,
        tensor_parallel=tp,
        gpu_memory_utilization=gpu_util,
        kv_cache_k=kv_dtype,
        kv_cache_v=kv_dtype,
        flash_attn=True,
        extra_flags=extra_flags,
    )
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    return DetectedConfig(
        config_source=config_source,
        engine_config=cfg,
        model=model,
        server_url=f"http://{connect_host}:{port}",
        raw_command=raw_cmd,
        pid=pid,
    )


def _parse_mlx_tokens(
    tokens: list[str],
    raw_cmd: str,
    config_source: ConfigSourceKind,
    pid: int | None,
) -> DetectedConfig:
    hf_repo: str | None = None
    ctx_size = 16384
    kv_bits: str | None = None
    extra_flags: list[str] = []
    sampling: dict[str, Any] = {}
    host = "127.0.0.1"
    port = 8080

    i = 1
    while i < len(tokens):
        tok = tokens[i]
        val = tokens[i + 1] if i + 1 < len(tokens) and not tokens[i + 1].startswith("-") else None
        step = 2 if val is not None else 1
        if tok == "--model" and val:
            hf_repo = val
        elif tok == "--max-tokens" and val:
            ctx_size = max(ctx_size, int(val))
        elif tok == "--kv-bits" and val:
            kv_bits = f"q{val}_0"
            extra_flags.extend(["--kv-bits", val])
        elif tok == "--temp" and val:
            sampling["temp"] = float(val)
        elif tok == "--top-p" and val:
            sampling["top_p"] = float(val)
        elif tok == "--host" and val:
            host = val
        elif tok == "--port" and val:
            port = int(val)
        i += step

    model = _model_spec_from_path_or_repo(hf_repo=hf_repo, engine="mlx")
    cfg = EngineConfig(
        engine="mlx",
        engine_version="detected",
        ctx_size=ctx_size,
        flash_attn=True,
        kv_cache_k=kv_bits,
        kv_cache_v=kv_bits,
        extra_flags=extra_flags,
        sampling=sampling,
    )
    connect_host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    return DetectedConfig(
        config_source=config_source,
        engine_config=cfg,
        model=model,
        server_url=f"http://{connect_host}:{port}",
        raw_command=raw_cmd,
        pid=pid,
    )


def parse_llama_ini(ini_path: Path | str, section: str | None = None) -> DetectedConfig:
    """Parse a llama-server `.ini` preset file directly into a DetectedConfig."""
    parser = configparser.ConfigParser(interpolation=None)
    parser.read(ini_path, encoding="utf-8")
    sections = parser.sections()
    if not sections:
        raise ValueError(f"No preset sections found in {ini_path}")
    chosen = section or sections[0]
    if chosen not in parser:
        raise ValueError(f"Section [{chosen}] not found in {ini_path} (available: {sections})")
    sec = parser[chosen]

    tokens = ["llama-server"]
    key_map = {
        "model": "-m",
        "hf-repo": "-hf",
        "ctx-size": "--ctx-size",
        "n-gpu-layers": "-ngl",
        "threads": "--threads",
        "batch-size": "-b",
        "ubatch-size": "-ub",
        "flash-attn": "--flash-attn",
        "cache-type-k": "--cache-type-k",
        "cache-type-v": "--cache-type-v",
        "tensor-split": "--tensor-split",
        "override-tensor": "-ot",
        "temp": "--temp",
        "top-p": "--top-p",
        "top-k": "--top-k",
        "min-p": "--min-p",
        "repeat-penalty": "--repeat-penalty",
    }
    for k, flag in key_map.items():
        if k in sec and sec[k].strip():
            tokens.extend([flag, sec[k].strip()])

    return parse_command_line(tokens, config_source="ini_file")


def _parse_simple_yaml(text: str) -> dict[str, Any]:
    """Parse flat YAML `key: value` mappings via PyYAML if installed, or a safe pure-Python fallback."""
    try:
        import yaml  # type: ignore[import-untyped]

        loaded = yaml.safe_load(text)
        if isinstance(loaded, dict):
            return loaded
    except Exception:
        pass

    data: dict[str, Any] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        k, v = line.split(":", 1)
        key = k.strip()
        val_s = v.split("#", 1)[0].strip().strip('"').strip("'")
        low = val_s.lower()
        if low in ("true", "yes"):
            data[key] = True
        elif low in ("false", "no"):
            data[key] = False
        else:
            data[key] = val_s
    return data


def parse_vllm_yaml(yaml_path: Path | str) -> DetectedConfig:
    """Parse a native `vllm serve --config <file>.yaml` preset file into a DetectedConfig."""
    path = Path(yaml_path)
    raw_text = path.read_text(encoding="utf-8")
    data = _parse_simple_yaml(raw_text)
    if not data:
        raise ValueError(f"No configuration entries found in {path}")

    tokens = ["vllm", "serve"]
    model_ref = data.get("model")
    if model_ref:
        tokens.append(str(model_ref))

    for raw_key, val in data.items():
        if raw_key == "model" or val is None:
            continue
        flag = f"--{str(raw_key).replace('_', '-')}"
        if isinstance(val, bool):
            if val:
                tokens.append(flag)
        else:
            tokens.extend([flag, str(val)])

    return parse_command_line(tokens, config_source="yaml_file")


def parse_preset_file(preset_path: Path | str, section: str | None = None) -> DetectedConfig:
    """Auto-dispatch `.ini` (llama.cpp) or `.yaml`/`.yml` (vLLM) preset files."""
    path = Path(preset_path)
    if path.suffix.lower() in (".yaml", ".yml"):
        return parse_vllm_yaml(path)
    return parse_llama_ini(path, section=section)


def _url_port(url: str | None) -> int | None:
    if not url:
        return None
    parsed = urlparse(url)
    if parsed.port is not None:
        return parsed.port
    return 443 if parsed.scheme == "https" else 80


def _is_loopback_url(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1", "0.0.0.0")


def find_matching_process(server_url: str, servers: list[DetectedConfig] | None = None) -> DetectedConfig | None:
    """Find a local process whose parsed listen port matches a loopback server_url.

    Never cross-contaminates a remote URL or a different port with an unrelated local process.
    """
    if not _is_loopback_url(server_url):
        return None
    target_port = _url_port(server_url)
    if target_port is None:
        return None
    candidates = servers if servers is not None else discover_running_servers(include_ollama_probe=False)
    for srv in candidates:
        if srv.pid is None:
            continue
        if _url_port(srv.server_url) == target_port:
            return srv
    return None


def _raw_has_flag(raw_command: str | None, flags: set[str]) -> bool:
    if not raw_command:
        return False
    try:
        tokens = shlex.split(raw_command)
    except ValueError:
        return False
    return any(tok in flags or any(tok.startswith(f"{f}=") for f in flags) for tok in tokens)


def merge_process_and_endpoint(
    proc_cfg: DetectedConfig | None,
    http_cfg: DetectedConfig,
) -> DetectedConfig:
    """Combine live HTTP endpoint facts (/props, /v1/models) with CLI flags parsed from `ps`.

    HTTP endpoints report authoritative loaded model & build info, while `ps` exposes flags
    like `-ctk`/`-ctv`, `-b`/`-ub`, `-t`, `-ngl`, `-ts`, `-ot`, and `-hf` that `/props` omits.
    """
    if proc_cfg is None:
        return http_cfg

    merged_cfg = http_cfg.engine_config.model_copy(deep=True)
    pcfg = proc_cfg.engine_config

    # Preserve explicit CLI `-c`/`--ctx-size` (since llama-server /props reports per-slot n_ctx/np)
    if _raw_has_flag(proc_cfg.raw_command, {"-c", "--ctx-size"}):
        merged_cfg.ctx_size = pcfg.ctx_size

    # Carry over CLI-only tuning flags when present on the running process
    if pcfg.kv_cache_k is not None:
        merged_cfg.kv_cache_k = pcfg.kv_cache_k
    if pcfg.kv_cache_v is not None:
        merged_cfg.kv_cache_v = pcfg.kv_cache_v
    if pcfg.gpu_layers is not None:
        merged_cfg.gpu_layers = pcfg.gpu_layers
    if pcfg.threads is not None:
        merged_cfg.threads = pcfg.threads
    if pcfg.batch_size is not None:
        merged_cfg.batch_size = pcfg.batch_size
    if pcfg.ubatch_size is not None:
        merged_cfg.ubatch_size = pcfg.ubatch_size
    if pcfg.tensor_split is not None:
        merged_cfg.tensor_split = pcfg.tensor_split
    if pcfg.tensor_parallel is not None:
        merged_cfg.tensor_parallel = pcfg.tensor_parallel
    if pcfg.gpu_memory_utilization is not None:
        merged_cfg.gpu_memory_utilization = pcfg.gpu_memory_utilization
    if pcfg.override_tensors:
        merged_cfg.override_tensors = list(pcfg.override_tensors)
    if pcfg.extra_flags:
        merged_cfg.extra_flags = list(dict.fromkeys([*merged_cfg.extra_flags, *pcfg.extra_flags]))
    if _raw_has_flag(proc_cfg.raw_command, {"-fa", "--flash-attn"}):
        merged_cfg.flash_attn = pcfg.flash_attn
    if pcfg.sampling:
        combined_sampling = dict(pcfg.sampling)
        combined_sampling.update(merged_cfg.sampling)
        merged_cfg.sampling = combined_sampling

    merged_model = http_cfg.model.model_copy(deep=True)
    if (
        proc_cfg.model.hf_repo
        and not proc_cfg.model.hf_repo.startswith("local/")
        and (not merged_model.hf_repo or merged_model.hf_repo.startswith("local/"))
    ):
        merged_model.hf_repo = proc_cfg.model.hf_repo
    if merged_model.quant in ("UNKNOWN", "GGUF") and proc_cfg.model.quant not in ("UNKNOWN", "GGUF"):
        merged_model.quant = proc_cfg.model.quant

    return DetectedConfig(
        config_source="live_server",
        engine_config=merged_cfg,
        model=merged_model,
        model_path=http_cfg.model_path or proc_cfg.model_path,
        server_url=http_cfg.server_url or proc_cfg.server_url,
        raw_command=proc_cfg.raw_command or http_cfg.raw_command,
        pid=proc_cfg.pid,
    )


def discover_running_servers(include_ollama_probe: bool = True) -> list[DetectedConfig]:
    """Scan local OS processes for active llama-server / vllm / mlx_lm.server instances."""
    found: list[DetectedConfig] = []
    if platform.system().lower() != "windows":
        try:
            out = subprocess.check_output(["ps", "-eo", "pid,args"], text=True, timeout=3)
            patterns = ("llama-server", "vllm serve", "vllm.entrypoints", "mlx_lm.server")
            for line in out.splitlines()[1:]:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(None, 1)
                if len(parts) != 2 or not parts[0].isdigit():
                    continue
                pid = int(parts[0])
                cmdline = parts[1]
                if "lmfind" in cmdline:
                    continue
                if any(pat in cmdline for pat in patterns):
                    try:
                        cfg = parse_command_line(cmdline, config_source="process_inspect", pid=pid)
                        found.append(cfg)
                    except Exception:
                        continue
        except Exception:
            pass

    # Also check if Ollama is running with a loaded model on default port 11434 (all OSes)
    if include_ollama_probe and not any((s.server_url or "").endswith(":11434") for s in found):
        try:
            ollama_cfg = probe_endpoint_config("http://127.0.0.1:11434")
            found.append(ollama_cfg)
        except Exception:
            pass
    return found


def probe_endpoint_config(server_url: str) -> DetectedConfig:
    """Auto-detect engine, loaded model, and live settings by probing an HTTP endpoint.

    Supports llama-server (/props), Ollama (/api/ps + /api/show), and OpenAI-compatible
    vLLM / MLX servers (/v1/models). Raises ConnectionError if unreachable.
    """
    base = server_url.rstrip("/")
    try:
        # 1. Try llama-server native /props
        r_props = httpx.get(f"{base}/props", timeout=2.5)
        if r_props.status_code == 200 and isinstance(r_props.json(), dict):
            props = r_props.json()
            gen = props.get("default_generation_settings", {})
            model_path = props.get("model_path") or props.get("model_alias")
            model = _model_spec_from_path_or_repo(
                model_path=str(model_path) if model_path else None,
                fallback_name=props.get("model_alias"),
                engine="llama.cpp",
            )
            cfg = EngineConfig(
                engine="llama.cpp",
                engine_version=str(props.get("build_info") or "llama-server"),
                ctx_size=int(gen.get("n_ctx") or 8192),
                gpu_layers=99,
                flash_attn=bool(props.get("flash_attn", False)),
                sampling={
                    k: gen[k]
                    for k in ("temp", "top_p", "top_k", "min_p", "repeat_penalty")
                    if k in gen and gen[k] is not None
                },
            )
            return DetectedConfig(
                config_source="live_server",
                engine_config=cfg,
                model=model,
                model_path=str(model_path) if model_path else None,
                server_url=base,
            )

        # 2. Try Ollama (/api/ps + /api/show)
        r_ps = httpx.get(f"{base}/api/ps", timeout=2.5)
        if r_ps.status_code == 200 and "models" in r_ps.json():
            models = r_ps.json().get("models", [])
            if not models:
                raise RuntimeError(
                    f"Ollama is running at {base}, but no model is currently loaded. "
                    "Load one first (e.g. `ollama run <model>`), then re-run `lmfind capture`."
                )
            active = models[0]
            name = str(active.get("name") or active.get("model") or "ollama-model")
            details = active.get("details", {})
            quant = str(details.get("quantization_level") or "Q4_K_M")
            param_str = str(details.get("parameter_size") or "")
            params_b, active_b = parse_params_from_text(f"{name} {param_str}")
            size_gb = round(float(active.get("size", 0)) / (1024**3), 2) or 4.0
            ctx_size = int(active.get("context_length") or 8192)

            ver = "ollama"
            try:
                rv = httpx.get(f"{base}/api/version", timeout=1.5)
                if rv.status_code == 200 and rv.json().get("version"):
                    ver = f"ollama {rv.json()['version']}"
            except Exception:
                pass

            model = ModelSpec(
                name=name,
                hf_repo=f"ollama/{name}",
                params_b=params_b or round(size_gb * 1.5, 1),
                active_params_b=active_b,
                architecture="moe" if active_b else "dense",
                quant=quant,
                file_size_gb=size_gb,
            )
            cfg = EngineConfig(
                engine="llama.cpp",
                engine_version=ver,
                ctx_size=ctx_size,
                gpu_layers=99,
                flash_attn=True,
                extra_flags=["--ollama"],
            )
            return DetectedConfig(
                config_source="live_server",
                engine_config=cfg,
                model=model,
                server_url=base,
            )

        # 3. Try OpenAI-compatible /v1/models (vLLM / MLX / LM Studio)
        r_models = httpx.get(f"{base}/v1/models", timeout=2.5)
        if r_models.status_code == 200 and isinstance(r_models.json().get("data"), list):
            data = r_models.json()["data"]
            if not data:
                raise RuntimeError(f"Server at {base} returned an empty /v1/models list.")
            first = data[0]
            model_id = str(first.get("id", "unknown-model"))
            owned_by = str(first.get("owned_by", "")).lower()
            engine: EngineKind = (
                "vllm"
                if "vllm" in owned_by
                else "mlx"
                if "mlx" in model_id.lower() or "mlx" in owned_by
                else "llama.cpp"
            )
            model = _model_spec_from_path_or_repo(hf_repo=model_id, engine=engine)
            cfg = EngineConfig(
                engine=engine,
                engine_version=owned_by or "openai-compatible",
                ctx_size=int(first.get("max_model_len") or 16384),
                flash_attn=True,
            )
            return DetectedConfig(
                config_source="live_server",
                engine_config=cfg,
                model=model,
                server_url=base,
            )
    except httpx.ConnectError as exc:
        raise ConnectionError(
            f"Nothing is listening at {base}. Start your local server first (llama-server, ollama, vllm, or mlx_lm.server), "
            f"or pass `--dry-run` to test without a live server."
        ) from exc

    raise RuntimeError(
        f"Server at {base} responded, but did not expose /props (llama-server), /api/ps (Ollama), or /v1/models."
    )


def enrich_from_live_server(detected: DetectedConfig) -> DetectedConfig:
    """Query a running llama-server / Ollama / vLLM endpoint and merge with process flags."""
    if not detected.server_url:
        return detected
    try:
        http_cfg = probe_endpoint_config(detected.server_url)
        return merge_process_and_endpoint(detected if detected.pid is not None or detected.raw_command else None, http_cfg)
    except Exception:
        return detected
