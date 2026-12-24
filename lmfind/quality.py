"""Quality & long-context fidelity probes: llama-perplexity / KLD parser + live NIAH recall."""

from __future__ import annotations

import random
import re
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from lmfind.prompts import build_varied_prompt
from lmfind.schemas import EngineConfig

_PPL_RE = re.compile(
    r"(?:Final estimate:\s*)?PPL\s*=\s*(\d+(?:\.\d+)?)(?:\s*\+/-\s*(\d+(?:\.\d+)?))?",
    re.IGNORECASE,
)
_KLD_RE = re.compile(
    r"(?:Mean\s+KLD|KL\s*divergence)\s*[:=]\s*(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def parse_llama_perplexity_output(output: str) -> dict[str, float | None]:
    """Parse stdout/stderr from `llama-perplexity` for PPL, +/- std, and KL-divergence."""
    ppl: float | None = None
    ppl_std: float | None = None
    kld: float | None = None

    for m in _PPL_RE.finditer(output):
        ppl = round(float(m.group(1)), 4)
        if m.group(2):
            ppl_std = round(float(m.group(2)), 4)

    for m in _KLD_RE.finditer(output):
        kld = round(float(m.group(1)), 5)

    if ppl is None and kld is None:
        raise ValueError("Could not find PPL or KLD estimate in llama-perplexity output.")

    return {
        "perplexity": ppl,
        "perplexity_std": ppl_std,
        "kl_divergence": kld,
    }


def run_llama_perplexity(
    model_path: str | Path,
    text_file: str | Path,
    cfg: EngineConfig,
    chunks: int = 32,
    kl_base_logits: str | Path | None = None,
) -> dict[str, float | None]:
    """Run `llama-perplexity` using the exact detected EngineConfig flags."""
    ppl_bin = shutil.which("llama-perplexity")
    if not ppl_bin:
        raise FileNotFoundError("`llama-perplexity` was not found in PATH.")
    if not Path(model_path).is_file():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not Path(text_file).is_file():
        raise FileNotFoundError(f"Perplexity corpus file not found: {text_file}")

    cmd = [
        ppl_bin,
        "-m",
        str(model_path),
        "-f",
        str(text_file),
        "-c",
        str(min(cfg.ctx_size, 4096)),
        "--chunks",
        str(max(1, chunks)),
    ]
    if cfg.gpu_layers is not None:
        cmd.extend(["-ngl", str(cfg.gpu_layers)])
    if cfg.threads is not None:
        cmd.extend(["-t", str(cfg.threads)])
    if cfg.flash_attn:
        cmd.extend(["-fa", "on"])
    if cfg.kv_cache_k:
        cmd.extend(["-ctk", cfg.kv_cache_k])
    if cfg.kv_cache_v:
        cmd.extend(["-ctv", cfg.kv_cache_v])
    if cfg.tensor_split:
        cmd.extend(["-ts", cfg.tensor_split])
    for ot in cfg.override_tensors:
        cmd.extend(["-ot", ot])
    if kl_base_logits:
        cmd.extend(["--kl-divergence", "--kl-divergence-base", str(kl_base_logits)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0 and "PPL =" not in combined and "KLD" not in combined:
        raise RuntimeError(f"llama-perplexity failed (exit {proc.returncode}): {combined[-400:]}")
    return parse_llama_perplexity_output(combined)


def build_niah_prompt(
    target_tokens: int,
    needle_code: str,
    depth_fraction: float,
    trial_id: str,
) -> str:
    """Embed a unique passkey needle at `depth_fraction` (0.0..1.0) inside a varied haystack."""
    haystack = build_varied_prompt(max(512, target_tokens - 96), trial_id=f"niah-{trial_id}")
    lines = haystack.splitlines()
    # Keep header (first 2 lines) and replace the generic closing lines
    body = lines[2:-3] if len(lines) > 6 else lines
    insert_at = max(0, min(len(body), int(len(body) * depth_fraction)))
    needle_line = (
        f"\n[CRITICAL RECORD {trial_id}] The secret verification passkey is {needle_code}. "
        f"Remember {needle_code} exactly.\n"
    )
    body.insert(insert_at, needle_line)
    question = (
        "\n--- Question ---\n"
        f"What is the exact 6-digit secret verification passkey from CRITICAL RECORD {trial_id}?\n"
        "Exact 6-digit passkey: "
    )
    return "\n".join(lines[:2] + body) + question


def run_niah_probe(
    ask_fn: Callable[[str, int], str],
    ctx_size: int,
    target_ctx: int | None = None,
    depths: tuple[float, ...] = (0.15, 0.5, 0.85),
    seed: int = 42,
) -> dict[str, object]:
    """Run a 3-depth Needle-in-a-Haystack recall check against any live server."""
    safe_max = max(512, ctx_size - 512)
    chosen_ctx = min(target_ctx or min(8192, safe_max), safe_max)
    rng = random.Random(seed)

    hits = 0
    details: list[dict[str, object]] = []
    for idx, depth in enumerate(depths):
        code = str(rng.randint(100000, 999999))
        trial_id = f"d{int(depth * 100)}-{idx}"
        prompt = build_niah_prompt(
            target_tokens=chosen_ctx,
            needle_code=code,
            depth_fraction=depth,
            trial_id=trial_id,
        )
        reply = ask_fn(prompt, 48)
        found = code in reply
        if found:
            hits += 1
        details.append({"depth": depth, "expected": code, "hit": found})

    recall = round(hits / max(len(depths), 1), 3)
    return {
        "niah_recall": recall,
        "niah_ctx_tokens": chosen_ctx,
        "hits": hits,
        "total": len(depths),
        "details": details,
    }
