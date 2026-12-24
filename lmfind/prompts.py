"""Non-repetitive benchmark prompt builder, token calibration, and output sanity checks."""

from __future__ import annotations

import re
import uuid
from collections import Counter

import httpx

# Distinct technical paragraphs covering different domains so speculative decoding /
# prompt-lookup caches cannot exploit repeated text.
_CORPUS_PARAGRAPHS: list[str] = [
    (
        "Modern transformer inference splits into two distinct computational regimes: "
        "prefill, which processes the entire input prompt in parallel matrix-matrix "
        "multiplications and is typically compute-bound on GPUs, and autoregressive decode, "
        "which streams model weights and the key-value cache once per generated token and "
        "is overwhelmingly memory-bandwidth-bound at batch size one."
    ),
    (
        "Quantization compresses linear projection weights from sixteen-bit floating point "
        "down to eight, four, or even two bits per parameter using block-wise scale factors "
        "and asymmetric zero points. Importance-matrix calibration weights reconstruction "
        "error by activation magnitudes measured on representative text, preserving salient "
        "channels while compressing less sensitive weights aggressively."
    ),
    (
        "Mixture-of-Experts architectures decouple total parameter capacity from per-token "
        "floating-point operations by routing each hidden state through a learned gating "
        "network to only a small subset of feed-forward experts. On consumer hardware, placing "
        "shared attention layers and KV caches in fast GPU VRAM while streaming cold routed "
        "experts from dual-channel DDR5 dramatically improves throughput over naive layer splits."
    ),
    (
        "Flash Attention eliminates materialization of the quadratic attention score matrix "
        "in high-bandwidth memory by tiling queries, keys, and values inside on-chip SRAM "
        "with online softmax rescaling. Combined with grouped-query attention and quantized "
        "KV caches such as q8_0 or fp8, long-context memory overhead shrinks by an order of "
        "magnitude with minimal perplexity degradation."
    ),
    (
        "Unified memory architectures such as Apple Silicon and AMD Strix Halo share a single "
        "physical address space between CPU cores and GPU shader units. Because tensors do not "
        "traverse a PCIe bottleneck, large models up to one hundred gigabytes can execute "
        "silently at low wattage, though decode speed remains governed by LPDDR5X bus width."
    ),
    (
        "Continuous batching schedulers like vLLM and SGLang organize KV caches into fixed-size "
        "non-contiguous memory pages analogous to virtual memory in operating systems. When "
        "multiple agents share a repository system prompt, radix prefix caching reuses computed "
        "key-value blocks across concurrent streams, collapsing time-to-first-token."
    ),
    (
        "Thermal throttling, power limits, and background display compositors introduce real "
        "variance into local hardware measurements. Discarding a short warmup pass and taking "
        "the median across multiple seeded trials separates steady-state kernel throughput "
        "from one-time shader compilation or host page-fault overhead."
    ),
    (
        "Accurate benchmarking across long context windows requires realistic, non-repeating "
        "input tokens. Synthetic prompts built by repeating a single sentence distort results "
        "on engines using n-gram speculative decoding, sliding-window attention heuristics, "
        "or aggressive prefix-matching caches."
    ),
]


def build_varied_prompt(target_tokens: int, trial_id: str | None = None) -> str:
    """Build a non-repetitive prompt calibrated roughly to target_tokens (~3.8 chars/token).

    Each section injects unique deterministic identifiers and distinct facts so neither
    prefix caches nor prompt-lookup decoders can shortcut prefill or generation.
    """
    run_tag = trial_id or uuid.uuid4().hex[:8]
    target_chars = max(256, int(target_tokens * 3.8))

    parts: list[str] = [
        f"[Benchmark Session {run_tag} | Target Context ~{target_tokens} tokens]\n"
        "You are reviewing an engineering telemetry dossier. Read all notes carefully.\n"
    ]
    total_len = len(parts[0])
    idx = 0

    while total_len < target_chars - 240:
        para = _CORPUS_PARAGRAPHS[idx % len(_CORPUS_PARAGRAPHS)]
        # Inject unique structured telemetry lines so every chunk is genuinely distinct
        node_id = (idx * 37 + 11) % 997
        bw = 256 + ((idx * 53) % 1536)
        ctx_k = 4 + ((idx * 7) % 124)
        temp_c = 52 + ((idx * 13) % 31)
        block = (
            f"\n--- Entry #{idx + 1} (node-{node_id:03d}, run-{run_tag}) ---\n"
            f"Observed bandwidth {bw} GB/s at {ctx_k}k window, die temp {temp_c}C.\n"
            f"{para}\n"
        )
        parts.append(block)
        total_len += len(block)
        idx += 1

    closing = (
        f"\n--- Final Task ({run_tag}) ---\n"
        "Write a concise, well-structured engineering summary of the main memory-bandwidth "
        "and KV-cache trade-offs discussed across the entries above. Do not repeat sentences."
    )
    parts.append(closing)
    text = "".join(parts)
    if len(text) > target_chars + 400:
        # Keep head + tail intact while trimming middle cleanly
        trim_to = max(200, target_chars - len(closing))
        text = text[:trim_to] + "\n" + closing
    return text


def calibrate_prompt_for_llama_server(
    server_url: str,
    target_tokens: int,
    trial_id: str | None = None,
) -> tuple[str, int]:
    """Use llama-server `/tokenize` when available to hit target_tokens accurately."""
    prompt = build_varied_prompt(target_tokens, trial_id=trial_id)
    base = server_url.rstrip("/")
    try:
        r = httpx.post(f"{base}/tokenize", json={"content": prompt}, timeout=10.0)
        if r.status_code != 200:
            return prompt, target_tokens
        tokens = r.json().get("tokens", [])
        n_tok = len(tokens)
        if n_tok <= 0:
            return prompt, target_tokens

        # One proportional adjustment pass if we're off by > 12%
        if abs(n_tok - target_tokens) / max(target_tokens, 1) > 0.12:
            scaled_target = max(64, int(target_tokens * (target_tokens / n_tok)))
            prompt = build_varied_prompt(scaled_target, trial_id=trial_id)
            r2 = httpx.post(f"{base}/tokenize", json={"content": prompt}, timeout=10.0)
            if r2.status_code == 200:
                n_tok = len(r2.json().get("tokens", [])) or n_tok
        return prompt, n_tok
    except Exception:
        return prompt, target_tokens


def check_output_sanity(text: str, min_chars: int = 20) -> tuple[bool, str]:
    """Detect degenerate benchmark outputs (empty, replacement-char corruption, repetition loops)."""
    cleaned = text.strip()
    if len(cleaned) < min_chars:
        return False, f"Output too short ({len(cleaned)} chars)"

    bad_chars = cleaned.count("\ufffd")
    if bad_chars / max(len(cleaned), 1) > 0.05:
        return False, f"Corrupted UTF-8 replacement characters ({bad_chars})"

    words = re.findall(r"\S+", cleaned.lower())
    if len(words) >= 24:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        counts = Counter(ngrams)
        most_common_freq = counts.most_common(1)[0][1]
        unique_ratio = len(counts) / max(len(ngrams), 1)
        if most_common_freq >= 6 and unique_ratio < 0.35:
            return False, f"Repetition loop detected (unique 4-gram ratio {unique_ratio:.2f})"

    return True, "coherent"
