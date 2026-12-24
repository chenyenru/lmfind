"""Typer + Rich CLI for lmfind: auto-detect configs, benchmark, submit directly, and pull presets."""

from __future__ import annotations

import json
import os
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import httpx
import typer
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table

from lmfind import __version__
from lmfind.bench import (
    benchmark_detected_config,
    detect_from_gguf_file,
)
from lmfind.config_detect import (
    DetectedConfig,
    _is_loopback_url,
    discover_running_servers,
    enrich_from_live_server,
    find_matching_process,
    merge_process_and_endpoint,
    parse_command_line,
    parse_llama_ini,
    parse_preset_file,
    probe_endpoint_config,
)
from lmfind.db import DEFAULT_DB_PATH, PresetStore, default_db_path
from lmfind.exporters import build_export_bundle, quick_command_for
from lmfind.hardware import detect_hardware, detect_installed_engines
from lmfind.matching import assess_fit, build_recommendations, matches_filters, sort_key_for_goal
from lmfind.schemas import (
    EngineKind,
    GoalKind,
    MatchedPreset,
    MatchRequest,
    PresetCreate,
    PresetRecord,
    ProbeProfileKind,
    RecommendationBundle,
    is_valid_hf_repo,
    normalize_hf_repo,
)
from lmfind.seed import ensure_seeded

app = typer.Typer(
    name="lmfind",
    help="Auto-detect local LLM configs, benchmark them, and share or pull verified tuning presets.",
    no_args_is_help=True,
)
console = Console()

DEFAULT_API_URL = os.environ.get("LMFIND_API_URL", "https://dureduck-lmfind.hf.space")


def _resolve_hf_token(token_override: str | None = None) -> str | None:
    """Resolve a Hugging Face token from --hf-token, HF_TOKEN env var, or local `hf auth login` cache."""
    if token_override and token_override.strip():
        return token_override.strip()
    env_tok = os.environ.get("HF_TOKEN", "").strip()
    if env_tok:
        return env_tok
    try:
        from huggingface_hub import get_token

        tok = get_token()
        return tok.strip() if tok else None
    except Exception:
        return None


def _resolve_hf_identity(
    token_override: str | None,
    require_auth: bool,
) -> tuple[str | None, str]:
    """Return (hf_token, display_author). Fails fast before benchmarking if submission requires HF auth."""
    tok = _resolve_hf_token(token_override)
    if not tok:
        if require_auth:
            console.print(
                "[red]Hugging Face login is required to submit benchmarks.[/red]\n"
                "Your contributor handle is always verified from your Hugging Face account (a free read-only token works).\n"
                "Sign in once with [cyan]uvx hf auth login[/cyan] (or set [cyan]HF_TOKEN=hf_...[/cyan]) and re-run,\n"
                "or pass [cyan]--no-submit[/cyan] for a local-only benchmark."
            )
            raise typer.Exit(code=2)
        return None, "local-dry-run"

    # Best-effort local username display (server still re-verifies token authoritatively on POST)
    try:
        from huggingface_hub import HfApi

        name = str(HfApi(token=tok).whoami().get("name") or "").strip()
        if name:
            return tok, name
    except Exception:
        pass
    return tok, "hf-user"


def _local_store() -> PresetStore:
    store = PresetStore(default_db_path())
    ensure_seeded(store)
    return store


def _try_api_get(api_url: str, path: str, params: dict | None = None) -> dict | list | None:
    try:
        resp = httpx.get(f"{api_url.rstrip('/')}{path}", params=params, timeout=2.5)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        return None
    return None


@app.command()
def detect(json_out: bool = typer.Option(False, "--json", help="Emit machine-readable JSON")) -> None:
    """Inspect local hardware, installed engines, and any running LLM server configs."""
    hw = detect_hardware()
    engines = detect_installed_engines()
    running = [enrich_from_live_server(srv) for srv in discover_running_servers()]

    if json_out:
        console.print_json(
            json.dumps(
                {
                    "hardware": hw.model_dump(),
                    "engines": engines,
                    "running_servers": [
                        {
                            "pid": s.pid,
                            "server_url": s.server_url,
                            "config_source": s.config_source,
                            "model": s.model.model_dump(),
                            "config": s.engine_config.model_dump(),
                            "raw_command": s.raw_command,
                        }
                        for s in running
                    ],
                }
            )
        )
        return

    table = Table(title="Detected Local Hardware", show_header=False, box=None)
    table.add_column("Field", style="bold cyan", width=16)
    table.add_column("Value")
    table.add_row("Summary", hw.summary)
    table.add_row("OS / Backend", f"{hw.os} / {hw.backend}")
    table.add_row("VRAM / Unified", f"{hw.total_vram_gb:.1f} GB ({'unified' if hw.unified_memory else 'dedicated'})")
    table.add_row("System RAM", f"{hw.system_ram_gb:.1f} GB")
    table.add_row("CPU", hw.cpu)
    if hw.driver_version:
        table.add_row("Driver", hw.driver_version)
    installed = [name for name, path in engines.items() if path]
    table.add_row("Engines Found", ", ".join(installed) if installed else "None in PATH")
    console.print(Panel(table, border_style="cyan"))

    if running:
        srv_table = Table(title="Auto-Detected Running LLM Servers")
        srv_table.add_column("PID", style="cyan")
        srv_table.add_column("Engine")
        srv_table.add_column("Model / Quant", style="bold")
        srv_table.add_column("Ctx", justify="right")
        srv_table.add_column("KV Cache")
        srv_table.add_column("Endpoint")
        for s in running:
            srv_table.add_row(
                str(s.pid or "-"),
                s.engine_config.engine,
                f"{s.model.name} ({s.model.quant})",
                f"{s.engine_config.ctx_size // 1024}k",
                s.engine_config.kv_cache_k or "f16",
                s.server_url or "-",
            )
        console.print(srv_table)
        console.print("[dim]Run `lmfind capture` to benchmark and submit a detected server directly.[/dim]")
    else:
        console.print(
            "[dim]No running llama-server / vllm / mlx_lm.server processes detected. "
            "You can also run `lmfind bench -- llama-server ...` or `lmfind bench model.gguf`.[/dim]"
        )


@app.command()
def capture(
    url: Optional[str] = typer.Option(None, "--url", help="Explicit live server URL (e.g. http://127.0.0.1:8080)"),
    pid: Optional[int] = typer.Option(None, "--pid", help="Select specific running server PID"),
    profile: ProbeProfileKind = typer.Option("quick", "--profile", "-p", help="quick (3× tg128 + 4k depth) | full (5× tg256 + sweep up to 32k + NIAH)"),
    trials: Optional[int] = typer.Option(None, "--trials", "-r", min=1, max=10, help="Baseline repetitions (defaults: 3 quick, 5 full)"),
    gen_tokens: Optional[int] = typer.Option(None, "--gen-tokens", "-n", min=16, max=1024, help="Decode tokens per trial (defaults: 128 quick, 256 full)"),
    concurrency: int = typer.Option(1, "--concurrency", "-j", min=1, max=16, help="Parallel streams to test batch throughput"),
    niah: bool = typer.Option(False, "--niah", help="Run 3-depth Needle-in-a-Haystack long-context recall check (auto on --profile full)"),
    use_vllm_bench: bool = typer.Option(False, "--use-vllm-bench", help="Delegate live benchmark to `vllm bench serve`"),
    hf_repo: Optional[str] = typer.Option(None, "--hf-repo", help="Hugging Face repository (`owner/repo` or URL, required if not auto-detected)"),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", help="Hugging Face token for verified contributor identity (defaults to `hf auth login` / HF_TOKEN)"),
    tags: Optional[str] = typer.Option(None, "--tags", help="Optional comma-separated tags (e.g. coding,moe,32k-ctx)"),
    notes: str = typer.Option("", "--notes", help="Optional tuning notes"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Simulate timing probe without hitting the server"),
    submit: bool = typer.Option(True, "--submit/--no-submit", help="Submit attested benchmark directly to lmfind"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Also save attested JSON payload to file"),
    api_url: str = typer.Option(DEFAULT_API_URL, "--api", help="lmfind API base URL"),
) -> None:
    """Auto-detect your running local LLM server's config, run a multi-stage probe, and submit directly."""
    servers = discover_running_servers()
    chosen: DetectedConfig | None = None

    if url:
        if not _is_loopback_url(url) and not dry_run:
            console.print(
                f"[red]Refusing to capture remote endpoint {url}:[/red] "
                "local hardware fingerprinting would misattribute your local machine's GPU/RAM to a remote server. "
                "Run `lmfind capture` directly on the machine hosting the model."
            )
            raise typer.Exit(code=1)
        if dry_run:
            proc_match = find_matching_process(url, servers)
            chosen = proc_match or parse_command_line(["llama-server", "--host", "127.0.0.1"], config_source="live_server")
            chosen.server_url = url
        else:
            try:
                http_cfg = probe_endpoint_config(url)
                proc_match = find_matching_process(url, servers)
                chosen = merge_process_and_endpoint(proc_match, http_cfg)
            except Exception as exc:
                console.print(f"[red]Cannot inspect server at {url}:[/red] {exc}")
                raise typer.Exit(code=1)
    elif pid is not None:
        chosen = next((s for s in servers if s.pid == pid), None)
        if not chosen:
            console.print(f"[red]No running LLM server found with PID {pid}.[/red]")
            raise typer.Exit(code=1)
    elif servers:
        chosen = servers[0]

    if not chosen:
        console.print(
            "[red]No running llama-server / Ollama / vLLM / MLX server detected.[/red]\n"
            "Start your server first, pass `--url http://127.0.0.1:8080` (or `:11434` for Ollama), or wrap a command with:\n"
            "  [cyan]lmfind bench -- llama-server -m model.gguf -c 32768 -ngl 99 -fa on -ctk q8_0[/cyan]"
        )
        raise typer.Exit(code=1)

    if not url:
        chosen = enrich_from_live_server(chosen)
    _apply_and_require_hf_repo(chosen, hf_repo_override=hf_repo, cmd_hint="lmfind capture")
    resolved_token, resolved_author = _resolve_hf_identity(
        token_override=hf_token,
        require_auth=bool(submit and not dry_run),
    )
    _print_detected_config(chosen, hf_user=resolved_author if resolved_token else None)

    try:
        def _log_stage(msg: str) -> None:
            console.print(f"[dim]→ {msg}[/dim]")

        eff_trials = trials if trials is not None else (5 if profile == "full" else 3)
        eff_gen = gen_tokens if gen_tokens is not None else (256 if profile == "full" else 128)
        payload = benchmark_detected_config(
            chosen,
            gen_tokens=eff_gen,
            profile=profile,
            trials=eff_trials,
            concurrency=concurrency,
            run_niah=niah,
            author=resolved_author,
            notes=notes,
            dry_run=dry_run,
            use_live_server=not dry_run,
            use_vllm_bench=use_vllm_bench,
            progress=_log_stage,
        )
    except Exception as exc:
        console.print(f"[red]Live server benchmark failed:[/red] {exc}")
        raise typer.Exit(code=1)

    if tags:
        extra_tags = [t.strip().lower() for t in tags.split(",") if t.strip()]
        payload.tags = sorted({*payload.tags, *extra_tags})
    _finalize_capture(payload, out=out, submit=submit and not dry_run, api_url=api_url, hf_token=resolved_token)


@app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True},
)
def bench(
    ctx: typer.Context,
    target: Optional[list[str]] = typer.Argument(
        None,
        help="Local .gguf file OR wrapped launch command after `--` (e.g. `-- llama-server -m model.gguf ...`)",
    ),
    preset: Optional[Path] = typer.Option(
        None, "--preset", "-P", help="Auto-detect flags from a llama.cpp .ini or vLLM .yaml preset file"
    ),
    section: Optional[str] = typer.Option(None, "--section", help="Section name inside --preset .ini"),
    profile: ProbeProfileKind = typer.Option("quick", "--profile", "-p", help="quick (3 reps + 4k depth) | full (sweep up to 32k)"),
    trials: int = typer.Option(3, "--trials", "-r", min=1, max=10, help="llama-bench repetitions"),
    ppl_file: Optional[Path] = typer.Option(None, "--ppl-file", help="Optional text corpus (e.g. wiki.test.raw) for llama-perplexity"),
    kl_base: Optional[Path] = typer.Option(None, "--kl-base", help="Optional FP16 logits file for --kl-divergence"),
    ctx_size: int = typer.Option(16384, "--ctx-size", "-c", help="Context window when benchmarking a bare .gguf"),
    gpu_layers: int = typer.Option(99, "--ngl", help="GPU layers when benchmarking a bare .gguf"),
    kv_cache: str = typer.Option("q8_0", "--kv-cache", help="KV cache quant when benchmarking a bare .gguf"),
    hf_repo: Optional[str] = typer.Option(None, "--hf-repo", help="Hugging Face repository (`owner/repo` or URL, required if not auto-detected)"),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", help="Hugging Face token for verified contributor identity (defaults to `hf auth login` / HF_TOKEN)"),
    tags: Optional[str] = typer.Option(None, "--tags", help="Optional comma-separated tags (e.g. coding,moe,32k-ctx)"),
    notes: str = typer.Option("", "--notes", help="Optional tuning notes"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Simulate benchmark without executing llama-bench (disables upload)"),
    submit: bool = typer.Option(True, "--submit/--no-submit", help="Submit attested benchmark directly to lmfind"),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Also save attested JSON payload to file"),
    api_url: str = typer.Option(DEFAULT_API_URL, "--api", help="lmfind API base URL"),
) -> None:
    """Auto-detect config from a wrapped command, .ini preset, or .gguf file, benchmark, and submit."""
    combined_args = [*(target or []), *list(ctx.args)]
    if combined_args and combined_args[0] == "--":
        combined_args = combined_args[1:]

    is_single_gguf = (
        len(combined_args) == 1
        and not any(combined_args[0].lower().endswith(exe) for exe in ("llama-server", "llama-cli", "vllm", "mlx_lm.server"))
    )

    try:
        if combined_args and not is_single_gguf:
            detected = parse_command_line(combined_args, config_source="wrapped_cmd")
        elif preset is not None:
            detected = parse_preset_file(preset, section=section)
        elif is_single_gguf:
            model_file = Path(combined_args[0])
            if model_file.is_file() and model_file.suffix.lower() == ".gguf":
                detected = detect_from_gguf_file(
                    model_file, ctx_size=ctx_size, gpu_layers=gpu_layers, kv_cache=kv_cache
                )
            elif dry_run:
                detected = parse_command_line(
                    [
                        "llama-server",
                        "-m",
                        str(model_file),
                        "-c",
                        str(ctx_size),
                        "-ngl",
                        str(gpu_layers),
                        "-fa",
                        "on",
                        "-ctk",
                        kv_cache,
                        "-ctv",
                        kv_cache,
                    ],
                    config_source="gguf_header",
                )
            else:
                raise FileNotFoundError(f"GGUF file not found: {model_file}")
        else:
            console.print(
                "[yellow]Provide a config source for the CLI to auto-detect:[/yellow]\n"
                "  1. Wrap your launch command: [cyan]lmfind bench -- llama-server -m model.gguf -c 32768 -ngl 99 -fa on -ctk q8_0[/cyan]\n"
                "  2. Pass a preset .ini file:  [cyan]lmfind bench --preset my_rig.ini[/cyan]\n"
                "  3. Pass a local GGUF file:   [cyan]lmfind bench /path/to/Qwen3-30B-A3B-Q4_K_M.gguf[/cyan]\n"
                "  4. Capture a running server: [cyan]lmfind capture[/cyan]"
            )
            raise typer.Exit(code=2)

        _apply_and_require_hf_repo(detected, hf_repo_override=hf_repo, cmd_hint="lmfind bench")
        resolved_token, resolved_author = _resolve_hf_identity(
            token_override=hf_token,
            require_auth=bool(submit and not dry_run),
        )
        _print_detected_config(detected, hf_user=resolved_author if resolved_token else None)
        def _log_stage(msg: str) -> None:
            console.print(f"[dim]→ {msg}[/dim]")

        payload = benchmark_detected_config(
            detected,
            profile=profile,
            trials=trials,
            ppl_file=ppl_file,
            kl_base_logits=kl_base,
            author=resolved_author,
            notes=notes,
            dry_run=dry_run,
            use_live_server=False,
            progress=_log_stage,
        )
    except typer.Exit:
        raise
    except Exception as exc:
        console.print(f"[red]Benchmark failed:[/red] {exc}")
        raise typer.Exit(code=1)

    if tags:
        extra_tags = [t.strip().lower() for t in tags.split(",") if t.strip()]
        payload.tags = sorted({*payload.tags, *extra_tags})
    _finalize_capture(payload, out=out, submit=submit and not dry_run, api_url=api_url, hf_token=resolved_token)


@app.command()
def search(
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Filter by model name/tag"),
    gpu: Optional[str] = typer.Option(None, "--gpu", "-g", help="GPU query (e.g. '3090', 'M4 Max')"),
    vram: Optional[float] = typer.Option(None, "--vram", help="Available VRAM in GB"),
    ram: Optional[float] = typer.Option(None, "--ram", help="System RAM in GB"),
    engine: Optional[EngineKind] = typer.Option(None, "--engine", "-e", help="llama.cpp | vllm | mlx"),
    goal: GoalKind = typer.Option("balanced", "--goal", help="balanced | max_tg | max_pp | max_ctx | max_eff"),
    auto: bool = typer.Option(False, "--auto", help="Auto-detect your hardware to score fits"),
    verified: bool = typer.Option(False, "--verified", help="Only show CLI-verified entries"),
    api_url: str = typer.Option(DEFAULT_API_URL, "--api", help="lmfind API base URL"),
    limit: int = typer.Option(12, "--limit", "-n", help="Max rows to display"),
) -> None:
    """Search and rank presets matched to your hardware."""
    if auto:
        hw = detect_hardware()
        vram = vram if vram is not None else hw.total_vram_gb
        ram = ram if ram is not None else hw.system_ram_gb
        gpu = gpu or (hw.gpus[0].name if hw.gpus else None)
        console.print(f"[dim]Auto-detected: {hw.summary}[/dim]")

    params = {
        "model_query": model,
        "gpu_query": gpu,
        "vram_gb": vram,
        "ram_gb": ram,
        "engine": engine,
        "goal": goal,
        "verified_only": verified,
        "include_insufficient": False if vram is not None else True,
    }
    clean_params = {k: v for k, v in params.items() if v is not None}

    api_data = _try_api_get(api_url, "/api/presets", params=clean_params)
    if api_data is not None:
        items = api_data[:limit]
        source_label = api_url
    else:
        store = _local_store()
        req = MatchRequest(
            gpu_query=gpu,
            vram_gb=vram,
            ram_gb=ram,
            engine=engine,
            model_query=model,
            verified_only=verified,
            goal=goal,
        )
        matched = []
        for p in store.list_all():
            if not matches_filters(p, req):
                continue
            fit = assess_fit(p, req)
            if vram is not None and fit.status == "insufficient":
                continue
            matched.append((p, fit))
        matched.sort(key=lambda pair: sort_key_for_goal(pair[0], pair[1], goal), reverse=True)
        items = [
            {
                "preset": p.model_dump(mode="json"),
                "fit": fit.model_dump(mode="json"),
                "quick_command": quick_command_for(p),
            }
            for p, fit in matched[:limit]
        ]
        source_label = f"local DB ({DEFAULT_DB_PATH})"

    table = Table(title=f"lmfind Presets ({len(items)} shown · source: {source_label})")
    table.add_column("ID", style="bold cyan", no_wrap=True)
    table.add_column("Model / Quant", style="bold")
    table.add_column("Hardware")
    table.add_column("Engine", no_wrap=True)
    table.add_column("Ctx", justify="right", no_wrap=True)
    table.add_column("PP t/s", justify="right", style="green")
    table.add_column("TG t/s", justify="right", style="bold yellow")
    table.add_column("VRAM", justify="right")
    table.add_column("Fit", no_wrap=True)

    fit_styles = {
        "exact_match": "[bold green]EXACT[/bold green]",
        "fits_vram": "[cyan]FITS[/cyan]",
        "hybrid_offload": "[magenta]HYBRID[/magenta]",
        "tight": "[yellow]TIGHT[/yellow]",
        "insufficient": "[red]OOM[/red]",
    }

    for item in items:
        p = item["preset"]
        fit = item["fit"]
        vbadge = " ✓" if p["verification"] == "cli_verified" else ""
        table.add_row(
            p["id"],
            f"{p['model']['name']} [dim]{p['model']['quant']}[/dim]{vbadge}",
            p["hardware"]["summary"],
            p["config"]["engine"],
            f"{p['config']['ctx_size'] // 1024}k",
            f"{p['metrics']['pp_tps']:.0f}",
            f"{p['metrics']['tg_tps']:.1f}",
            f"{p['metrics']['peak_vram_gb']:.1f}G",
            f"{fit_styles.get(fit['status'], fit['status'])} ({fit['score']:.0f})",
        )

    console.print(table)
    console.print("[dim]Tip: run `lmfind pull <ID>` to export runnable commands or preset.ini[/dim]")


@app.command()
def recommend(
    gpu: Optional[str] = typer.Option(None, "--gpu", "-g", help="Override detected GPU (e.g. 'RTX 3090', 'M4 Max')"),
    vram: Optional[float] = typer.Option(None, "--vram", help="Override detected VRAM/unified memory (GB)"),
    ram: Optional[float] = typer.Option(None, "--ram", help="Override detected system RAM (GB)"),
    model: Optional[str] = typer.Option(None, "--model", "-m", help="Optional model/tag filter"),
    engine: Optional[EngineKind] = typer.Option(None, "--engine", "-e", help="llama.cpp | vllm | mlx"),
    verified: bool = typer.Option(False, "--verified", help="Only recommend CLI-verified presets"),
    api_url: str = typer.Option(DEFAULT_API_URL, "--api", help="lmfind API base URL"),
) -> None:
    """Get the top 3 community-verified recipes for your setup in one command."""
    if gpu is None and vram is None and ram is None:
        hw = detect_hardware()
        vram = hw.total_vram_gb
        ram = hw.system_ram_gb
        gpu = hw.gpus[0].name if hw.gpus else None
        detected_os = hw.os
        detected_backend = hw.backend
        detected_unified = hw.unified_memory
        console.print(f"[bold cyan]Your setup:[/bold cyan] {hw.summary}")
    else:
        detected_os = None
        detected_backend = None
        detected_unified = None
        desc = " · ".join(
            part
            for part in [
                gpu,
                f"{vram:.0f} GB VRAM" if vram is not None else None,
                f"{ram:.0f} GB RAM" if ram is not None else None,
            ]
            if part
        )
        console.print(f"[bold cyan]Target setup:[/bold cyan] {desc}")

    params = {
        "gpu_query": gpu,
        "vram_gb": vram,
        "ram_gb": ram,
        "os": detected_os,
        "backend": detected_backend,
        "unified_memory": detected_unified,
        "engine": engine,
        "model_query": model,
        "verified_only": verified,
    }
    clean_params = {k: v for k, v in params.items() if v is not None}

    api_data = _try_api_get(api_url, "/api/recommend", params=clean_params)
    if api_data is not None:
        bundle = RecommendationBundle.model_validate(api_data)
    else:
        store = _local_store()
        req = MatchRequest(
            gpu_query=gpu,
            vram_gb=vram,
            ram_gb=ram,
            os=detected_os,
            backend=detected_backend,
            unified_memory=detected_unified,
            engine=engine,
            model_query=model,
            verified_only=verified,
            goal="balanced",
        )
        matched: list[MatchedPreset] = []
        for p in store.list_all():
            if not matches_filters(p, req):
                continue
            fit = assess_fit(p, req)
            if fit.status == "insufficient":
                continue
            matched.append(
                MatchedPreset(preset=p, fit=fit, quick_command=quick_command_for(p))
            )
        matched.sort(key=lambda item: sort_key_for_goal(item.preset, item.fit, "balanced"), reverse=True)
        bundle = build_recommendations(matched)

    if not bundle.picks:
        console.print("[yellow]No community presets fit those constraints yet. Try widening VRAM/RAM or clearing filters.[/yellow]")
        raise typer.Exit(code=0)

    border_colors = {
        "best_overall": "green",
        "fastest_decode": "yellow",
        "biggest_brain": "cyan",
    }
    for pick in bundle.picks:
        p = pick.preset
        conf = f"{p.confirmations} setups" if p.confirmations > 1 else "1 setup"
        console.print(
            Panel(
                f"[bold]{p.model.name} [cyan]{p.model.quant}[/cyan][/bold] on [dim]{p.hardware.summary}[/dim]\n"
                f"[dim]{pick.why}[/dim]\n"
                f"Speed:   [yellow]{p.metrics.tg_tps:.1f} tok/s[/yellow] decode · "
                f"[green]{p.metrics.pp_tps:.0f} tok/s[/green] prefill · "
                f"peak {p.metrics.peak_vram_gb:.1f} GB · confirmed on {conf}\n"
                f"Launch:  [cyan]{pick.quick_command}[/cyan]\n"
                f"Run now: [bold]lmfind run {p.id}[/bold]",
                title=f"{pick.label} ({p.id})",
                border_style=border_colors.get(pick.category, "cyan"),
            )
        )
    console.print(
        f"[dim]{bundle.total_fitting} total recipes fit your setup. "
        f"Run `lmfind run <ID>` to launch or `lmfind pull <ID>` to export preset.ini.[/dim]"
    )


@app.command("run")
def run_preset(
    preset_id: str = typer.Argument(..., help="Preset ID or slug to launch (from `lmfind recommend` or `lmfind search`)"),
    port: Optional[int] = typer.Option(None, "--port", "-p", help="Override server port"),
    dry_run: bool = typer.Option(False, "--dry-run", help="Print the launch command without executing it"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Launch immediately without confirmation prompt"),
    api_url: str = typer.Option(DEFAULT_API_URL, "--api", help="lmfind API base URL"),
) -> None:
    """Launch llama-server, vLLM, or MLX directly using a community-verified preset."""
    record_json = _try_api_get(api_url, f"/api/presets/{preset_id}")
    record = PresetRecord.model_validate(record_json) if record_json is not None else _local_store().get(preset_id)
    if not record:
        console.print(f"[red]Preset '{preset_id}' not found.[/red]")
        raise typer.Exit(code=1)

    cmd_str = quick_command_for(record)
    argv = shlex.split(cmd_str)
    if port is not None:
        if "--port" in argv:
            idx = argv.index("--port")
            if idx + 1 < len(argv):
                argv[idx + 1] = str(port)
        else:
            argv.extend(["--port", str(port)])

    pretty_cmd = shlex.join(argv)
    console.print(
        Panel(
            Syntax(pretty_cmd, "bash", theme="monokai", word_wrap=True),
            title=f"Launch {record.id} · {record.model.name} {record.model.quant}",
            subtitle=f"{record.metrics.tg_tps:.1f} tok/s · {record.config.ctx_size // 1024}k ctx · confirmed on {record.confirmations} setups",
            border_style="green",
        )
    )

    if dry_run:
        return

    exe = argv[0]
    if not shutil.which(exe):
        console.print(f"[red]Binary `{exe}` was not found in PATH.[/red]")
        if exe == "llama-server":
            console.print("[dim]Install with `brew install llama.cpp` (macOS) or download from ggml-org/llama.cpp releases.[/dim]")
        raise typer.Exit(code=1)

    if not yes and not typer.confirm(f"Launch `{exe}` with these tuned parameters now?", default=True):
        raise typer.Exit(code=0)

    console.print(f"[bold green]Launching {exe}...[/bold green]")
    proc = subprocess.run(argv, check=False)
    raise typer.Exit(code=proc.returncode)


@app.command()
def pull(
    preset_id: str = typer.Argument(..., help="Preset ID or slug (e.g. lmf-3090q30)"),
    fmt: Optional[str] = typer.Option(
        None,
        "--format",
        "-f",
        help="Export format (llama-server | preset.ini | llama-bench | Modelfile | vllm serve | mlx_lm.server)",
    ),
    out: Optional[Path] = typer.Option(None, "--out", "-o", help="Write exported config to file"),
    api_url: str = typer.Option(DEFAULT_API_URL, "--api", help="lmfind API base URL"),
) -> None:
    """Download a verified tuning preset as a runnable command or config file."""
    record_json = _try_api_get(api_url, f"/api/presets/{preset_id}")
    if record_json is not None:
        record = PresetRecord.model_validate(record_json)
    else:
        record = _local_store().get(preset_id)

    if not record:
        console.print(f"[red]Preset '{preset_id}' not found.[/red]")
        raise typer.Exit(code=1)

    bundle = build_export_bundle(record)
    chosen = fmt or bundle.primary_format
    if chosen not in bundle.formats:
        avail = ", ".join(bundle.formats.keys())
        console.print(f"[red]Format '{chosen}' not available for {record.config.engine}. Choose from: {avail}[/red]")
        raise typer.Exit(code=1)

    content = bundle.formats[chosen]
    if out:
        out.write_text(content, encoding="utf-8")
        console.print(f"[green]Wrote {chosen} preset to {out}[/green]")
        return

    lexer = "ini" if chosen == "preset.ini" else "dockerfile" if chosen == "Modelfile" else "bash"
    console.print(
        Panel(
            Syntax(content, lexer, theme="monokai", word_wrap=True),
            title=f"{record.id} · {record.title} [{chosen}]",
            subtitle=f"pp {record.metrics.pp_tps:.0f} t/s · tg {record.metrics.tg_tps:.1f} t/s · peak {record.metrics.peak_vram_gb:.1f} GB VRAM",
            border_style="cyan",
        )
    )


@app.command("submit")
def submit_file(
    json_path: Path = typer.Argument(..., exists=True, help="Path to client-attested JSON report"),
    hf_token: Optional[str] = typer.Option(None, "--hf-token", help="Hugging Face token for verified contributor identity"),
    api_url: str = typer.Option(DEFAULT_API_URL, "--api", help="lmfind API base URL"),
) -> None:
    """Submit a previously captured client-attested JSON benchmark report."""
    tok, _ = _resolve_hf_identity(token_override=hf_token, require_auth=True)
    payload = PresetCreate.model_validate_json(json_path.read_text(encoding="utf-8"))
    _post_preset(payload, api_url, hf_token=tok)


@app.command()
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host"),
    port: int = typer.Option(8000, "--port", "-p", help="Bind port"),
    reload: bool = typer.Option(False, "--reload", help="Auto-reload on code changes"),
) -> None:
    """Start the local lmfind FastAPI server."""
    import uvicorn

    console.print(f"[bold cyan]Starting lmfind registry API[/bold cyan] at http://{host}:{port}")
    uvicorn.run("lmfind.api:app", host=host, port=port, reload=reload)


def _apply_and_require_hf_repo(
    detected: DetectedConfig,
    hf_repo_override: str | None,
    cmd_hint: str,
) -> None:
    """Normalize and strictly enforce a valid Hugging Face `owner/repo` before benchmarking."""
    if hf_repo_override is not None:
        norm = normalize_hf_repo(hf_repo_override)
        if not is_valid_hf_repo(norm):
            console.print(
                f"[red]Invalid --hf-repo value ({hf_repo_override!r}).[/red] "
                "Expected a public Hugging Face repo like [cyan]unsloth/Qwen3-8B-GGUF[/cyan] "
                "or full URL [cyan]https://huggingface.co/unsloth/Qwen3-8B-GGUF[/cyan]."
            )
            raise typer.Exit(code=2)
        detected.model.hf_repo = norm
        return

    norm = normalize_hf_repo(detected.model.hf_repo)
    if is_valid_hf_repo(norm):
        detected.model.hf_repo = norm
        return

    console.print(
        f"[red]Missing Hugging Face repository (detected {detected.model.hf_repo!r}).[/red]\n"
        "A public Hugging Face repo (`owner/repo`) is required so other users can download and run this setup.\n"
        f"Re-run with [cyan]{cmd_hint} --hf-repo <owner/repo>[/cyan] "
        "(for example: [cyan]--hf-repo unsloth/Qwen3-8B-GGUF[/cyan])."
    )
    raise typer.Exit(code=2)


def _print_detected_config(detected: DetectedConfig, hf_user: str | None = None) -> None:
    cfg = detected.engine_config
    m = detected.model
    arch = f"MoE ({m.active_params_b}B active)" if m.architecture == "moe" and m.active_params_b else m.architecture
    user_line = f"\n[bold]HF User:[/bold] @{hf_user} (verified on submit)" if hf_user else ""
    console.print(
        Panel(
            f"[bold]Source:[/bold] {detected.config_source}\n"
            f"[bold]Model:[/bold]  {m.name} · [cyan]{m.quant}[/cyan] · {m.params_b}B {arch} ({m.file_size_gb:.1f} GB)\n"
            f"[bold]HF Repo:[/bold] https://huggingface.co/{m.hf_repo}{user_line}\n"
            f"[bold]Engine:[/bold] {cfg.engine} · ctx {cfg.ctx_size} · ngl {cfg.gpu_layers} · "
            f"FA {'on' if cfg.flash_attn else 'off'} · KV {cfg.kv_cache_k or 'f16'}"
            + (f"\n[bold]Offload:[/bold] {', '.join(cfg.override_tensors)}" if cfg.override_tensors else ""),
            title="Auto-Detected Configuration",
            border_style="cyan",
        )
    )


def _finalize_capture(
    payload: PresetCreate,
    out: Path | None,
    submit: bool,
    api_url: str,
    hf_token: str | None = None,
) -> None:
    m = payload.metrics
    digest = payload.attestation.payload_sha256[:12] if payload.attestation else "none"
    pp_var = f" ± {m.pp_tps_std:.1f}" if m.pp_tps_std is not None else ""
    tg_var = f" ± {m.tg_tps_std:.1f}" if m.tg_tps_std is not None else ""
    mem_src = f" ({m.memory_source})" if m.memory_source else ""
    sanity_line = ""
    if m.sanity_passed is not None:
        badge = "[green]PASS[/green]" if m.sanity_passed else "[red]FAIL[/red]"
        sanity_line = f"\nSanity:      {badge} ({m.sanity_note or 'ok'})"
    conc_line = (
        f"\nConcurrency: {m.concurrency}x → [bold yellow]{m.aggregate_tg_tps:.1f} tok/s[/bold yellow] aggregate"
        if m.aggregate_tg_tps is not None
        else ""
    )
    curve_line = ""
    if len(m.context_curve) > 1:
        pts = " → ".join(
            f"{'0k' if pt.ctx_tokens == 0 else f'{pt.ctx_tokens // 1024}k'}: {pt.tg_tps:.1f} t/s"
            for pt in m.context_curve
        )
        curve_line = f"\nCtx Scaling: {pts}"

    latency_parts: list[str] = []
    if m.ttft_ms is not None:
        latency_parts.append(f"TTFT {m.ttft_ms:.0f}ms")
    if m.tpot_ms is not None:
        latency_parts.append(f"TPOT {m.tpot_ms:.1f}ms")
    if m.itl_p50_ms is not None:
        p95_txt = f" / p95 {m.itl_p95_ms:.1f}ms" if m.itl_p95_ms is not None else ""
        latency_parts.append(f"ITL p50 {m.itl_p50_ms:.1f}ms{p95_txt}")
    latency_line = f"\nLatency:     {' · '.join(latency_parts)}" if latency_parts else ""

    delta_txt = (
        f" (Δ{m.delta_power_watts:.0f}W over {m.idle_power_watts:.0f}W idle)"
        if m.delta_power_watts is not None and m.idle_power_watts is not None
        else ""
    )
    eff_line = (
        f"\nEfficiency:  [bold green]{m.tokens_per_watt:.2f} tok/s/W[/bold green] · "
        f"{m.power_watts:.0f}W{delta_txt} ({m.power_source or 'measured'}) · {m.joules_per_token:.2f} J/tok"
        if m.tokens_per_watt is not None and m.power_watts is not None and m.joules_per_token is not None
        else ""
    )
    iqr_line = (
        f"\nSpread (IQR): pp IQR {m.pp_tps_iqr:.1f} t/s · tg IQR {m.tg_tps_iqr:.2f} t/s"
        if m.pp_tps_iqr is not None and m.tg_tps_iqr is not None and m.trials >= 2
        else ""
    )
    env_line = ""
    if m.environment is not None:
        e = m.environment
        parts = [f"power={e.power_mode}", f"thermal={e.thermal_state}"]
        if e.gpu_temp_c is not None:
            parts.append(f"gpu={e.gpu_temp_c:.0f}C")
        if e.cpu_load_1m is not None:
            parts.append(f"load={e.cpu_load_1m:.1f}/{e.cpu_cores or '?'}")
        warn = " [bold yellow](HOST BUSY)[/bold yellow]" if e.host_busy else ""
        env_line = f"\nEnvironment: {' · '.join(parts)}{warn}"
    quality_parts: list[str] = []
    if m.perplexity is not None:
        std_txt = f" ± {m.perplexity_std:.3f}" if m.perplexity_std is not None else ""
        quality_parts.append(f"PPL {m.perplexity:.3f}{std_txt}")
    if m.kl_divergence is not None:
        quality_parts.append(f"KLD {m.kl_divergence:.4f}")
    if m.niah_recall is not None:
        ctx_k = f"@{(m.niah_ctx_tokens or 0) // 1024}k" if m.niah_ctx_tokens else ""
        quality_parts.append(f"NIAH {m.niah_recall * 100:.0f}%{ctx_k}")
    quality_line = f"\nQuality:     {' · '.join(quality_parts)}" if quality_parts else ""

    console.print(
        Panel(
            f"[bold]{payload.title}[/bold]\n"
            f"Hardware:    {payload.hardware.summary}\n"
            f"Profile:     {m.profile or 'custom'} ({m.trials} trials)\n"
            f"Metrics:     pp [green]{m.pp_tps:.1f}{pp_var} t/s[/green] · "
            f"tg [yellow]{m.tg_tps:.1f}{tg_var} t/s[/yellow] · "
            f"peak VRAM {m.peak_vram_gb:.1f} GB{mem_src}"
            f"{latency_line}{iqr_line}{eff_line}{env_line}{quality_line}{curve_line}{conc_line}{sanity_line}\n"
            f"Attestation: [cyan]{digest}[/cyan] ({payload.attestation.capture_method if payload.attestation else 'none'})",
            title="Benchmark Captured & Attested",
            border_style="green" if m.sanity_passed is not False else "yellow",
        )
    )

    if out:
        out.write_text(payload.model_dump_json(indent=2), encoding="utf-8")
        console.print(f"[cyan]Saved attested report to {out}[/cyan]")

    if submit:
        _post_preset(payload, api_url, hf_token=hf_token)


def _post_preset(payload: PresetCreate, api_url: str, hf_token: str | None = None) -> None:
    headers = {"X-LMFind-Client": f"lmfind-cli/{__version__}"}
    if hf_token:
        headers["Authorization"] = f"Bearer {hf_token}"
    try:
        resp = httpx.post(
            f"{api_url.rstrip('/')}/api/presets",
            json=payload.model_dump(mode="json"),
            headers=headers,
            timeout=15.0,
        )
        resp.raise_for_status()
        created = PresetRecord.model_validate(resp.json())
        action_txt = (
            f"Confirmed existing recipe (now {created.confirmations} setups)!"
            if created.confirmations > 1
            else "Submitted directly from client!"
        )
        console.print(
            f"[bold green]{action_txt}[/bold green] "
            f"Preset ID: [cyan]{created.id}[/cyan] · by [bold]@{created.author}[/bold] · tier: [bold]{created.verification}[/bold] ({api_url})"
        )
    except httpx.HTTPStatusError as exc:
        detail = exc.response.text
        try:
            detail = exc.response.json().get("detail", detail)
        except Exception:
            pass
        console.print(f"[red]Submission rejected ({exc.response.status_code}):[/red] {detail}")
        raise typer.Exit(code=1)
    except Exception as exc:
        console.print(f"[yellow]API unreachable ({exc}); saving to local SQLite DB instead.[/yellow]")
        try:
            created = _local_store().create(payload)
        except ValueError as val_err:
            console.print(f"[red]Cannot save submission:[/red] {val_err}")
            raise typer.Exit(code=1)
        conf_txt = f" (now confirmed on {created.confirmations} setups)" if created.confirmations > 1 else ""
        console.print(f"[bold green]Saved locally![/bold green] Preset ID: [cyan]{created.id}[/cyan]{conf_txt}")
