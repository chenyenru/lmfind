"""Standard benchmark prompt builders: WikiText-2, Coding/Long-Context (RULER), and Random."""

from __future__ import annotations

import hashlib
import os
import random
import re
import uuid
from collections import Counter
from pathlib import Path

import httpx

_WIKITEXT_CACHE_PATH = Path.home() / ".cache" / "lmfind" / "wikitext-2-test.txt"
_WIKITEXT_MEM_CACHE: str | None = None

# Clean factual encyclopedia fallback used only when offline or HF Datasets Server is unreachable.
_WIKITEXT_FALLBACK_PASSAGES: list[str] = [
    (
        "= Robert Boulter =\n"
        "Robert Boulter is an English film, television and theatre actor. He had a guest-starring "
        "role on the television series The Bill in 2000. This was followed by a starring role in "
        "the play Herons written by Simon Stephens, which was performed in 2001 at the Royal "
        "Court Theatre. He had a guest role in the television series Judge John Deed in 2002."
    ),
    (
        "= Du Fu =\n"
        "Du Fu was a prominent Chinese poet of the Tang dynasty. Along with Li Bai, he is "
        "frequently called the greatest of the Chinese poets. His greatest ambition was to serve "
        "his country as a successful civil servant, but he proved unable to make the necessary "
        "accommodations. His life, like the whole country, was devastated by the An Lushan "
        "Rebellion of 755, and his last 15 years were a time of almost constant unrest."
    ),
    (
        "= Tropical Storm Barry (2007) =\n"
        "Tropical Storm Barry was a rapidly forming tropical cyclone that made landfall on "
        "Florida in early June 2007. The second named storm of the 2007 Atlantic hurricane "
        "season, Barry developed from a trough of low pressure in the southeastern Gulf of "
        "Mexico on June 1. It tracked rapidly northeastward, reaching peak winds of 60 mph "
        "before weakening to a tropical depression and making landfall near Tampa Bay."
    ),
    (
        "= Valkyria Chronicles III =\n"
        "Senjō no Valkyria 3: Unrecorded Chronicles, commonly referred to as Valkyria Chronicles "
        "III outside Japan, is a tactical role-playing video game developed by Sega and "
        "Media.Vision for the PlayStation Portable. Released in January 2011 in Japan, it is "
        "the third game in the Valkyria series. Employing the same fusion of tactical and "
        "real-time gameplay as its predecessors, the story runs parallel to the first game."
    ),
    (
        "= Tower Building of the Little Rock Arsenal =\n"
        "The Tower Building of the Little Rock Arsenal, also known as the U.S. Arsenal Building, "
        "is a building located in MacArthur Park in downtown Little Rock, Arkansas. Built in "
        "1840, it was part of Little Rock's first military installation. Since its decommissioning, "
        "The Tower Building has housed two museums. It was home to the Arkansas Museum of Natural "
        "History and Antiquities from 1942 to 1997 and the MacArthur Museum of Arkansas Military "
        "History since 2001."
    ),
    (
        "= Homarus gammarus =\n"
        "Homarus gammarus, known as the European lobster or common lobster, is a species of "
        "clawed lobster from the eastern Atlantic Ocean, Mediterranean Sea and parts of the "
        "Black Sea. It is closely related to the American lobster, H. americanus. It may grow "
        "to a length of 60 cm and a mass of 6 kilograms, and bears a conspicuous pair of claws. "
        "In life, the lobsters are blue, only becoming lobster red on cooking."
    ),
]

# 192 common, non-stopword English tokens for uniform random kernel-speed benchmarking
# (mirrors `vllm bench serve --dataset-name random` and `llama-bench` token streams).
_RANDOM_VOCAB: list[str] = [
    "alpha", "anchor", "archive", "array", "atlas", "audio", "aurora", "badge",
    "balance", "banner", "barrel", "basin", "beacon", "binary", "blade", "block",
    "board", "border", "branch", "bridge", "bronze", "buffer", "bundle", "cable",
    "cache", "canyon", "carbon", "cargo", "castle", "cedar", "center", "chain",
    "channel", "chapter", "chart", "cipher", "circuit", "citadel", "cliff", "clock",
    "cloud", "cluster", "cobalt", "column", "comet", "compass", "copper", "coral",
    "core", "corner", "corridor", "counter", "crater", "crest", "crystal", "current",
    "cursor", "cycle", "dagger", "delta", "depot", "desert", "device", "dial",
    "digest", "domain", "driver", "dune", "dynamo", "echo", "eclipse", "editor",
    "element", "ember", "engine", "epoch", "equator", "fabric", "falcon", "fiber",
    "field", "filter", "fjord", "flame", "flint", "flux", "forest", "forge",
    "format", "fossil", "frame", "frost", "fusion", "galaxy", "garden", "gateway",
    "gauge", "glacier", "globe", "granite", "graph", "gravel", "grid", "grove",
    "harbor", "harvest", "hazard", "header", "helix", "horizon", "hub", "hydra",
    "index", "indigo", "ingot", "input", "island", "ivory", "jacket", "jasper",
    "journal", "junction", "kernel", "keypad", "kinetic", "ladder", "lagoon", "lantern",
    "laser", "lattice", "layer", "ledger", "lens", "lever", "library", "linen",
    "linker", "liquid", "lodge", "logic", "lumen", "magnet", "manifold", "mantle",
    "maple", "marble", "margin", "marine", "marker", "matrix", "meadow", "memory",
    "mercury", "mesh", "meteor", "metric", "mineral", "mirror", "module", "monarch",
    "monitor", "mortar", "motion", "nebula", "needle", "network", "neutron", "nexus",
    "nickel", "nimbus", "node", "nomad", "nordic", "nozzle", "nucleus", "oasis",
    "obelisk", "object", "obsidian", "octave", "offset", "olive", "omega", "opacity",
    "optics", "oracle", "orbit", "orchard", "origin", "osprey", "output", "oxide",
]


def _seed_int(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:12], 16)


def _load_wikitext2_corpus() -> str:
    """Load real Salesforce/wikitext (wikitext-2-raw-v1 test split), cached on disk."""
    global _WIKITEXT_MEM_CACHE
    if _WIKITEXT_MEM_CACHE:
        return _WIKITEXT_MEM_CACHE

    if _WIKITEXT_CACHE_PATH.is_file():
        try:
            text = _WIKITEXT_CACHE_PATH.read_text(encoding="utf-8")
            if len(text) > 4000:
                _WIKITEXT_MEM_CACHE = text
                return text
        except OSError:
            pass

    # Skip network in pytest / explicit offline mode
    if not os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get("LMFIND_OFFLINE") != "1":
        try:
            url = (
                "https://datasets-server.huggingface.co/rows"
                "?dataset=Salesforce/wikitext&config=wikitext-2-raw-v1&split=test&offset=0&length=100"
            )
            resp = httpx.get(url, timeout=4.0, headers={"User-Agent": "lmfind-cli/0.1"})
            if resp.status_code == 200:
                rows = resp.json().get("rows") or []
                lines = [
                    str((r.get("row") or {}).get("text") or "").strip()
                    for r in rows
                    if str((r.get("row") or {}).get("text") or "").strip()
                ]
                joined = "\n\n".join(lines)
                if len(joined) > 4000:
                    try:
                        _WIKITEXT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
                        _WIKITEXT_CACHE_PATH.write_text(joined, encoding="utf-8")
                    except OSError:
                        pass
                    _WIKITEXT_MEM_CACHE = joined
                    return joined
        except Exception:
            pass

    _WIKITEXT_MEM_CACHE = "\n\n".join(_WIKITEXT_FALLBACK_PASSAGES)
    return _WIKITEXT_MEM_CACHE


def build_wikitext2_prompt(target_tokens: int, trial_id: str | None = None) -> str:
    """Build a deterministic slice from the WikiText-2 test split calibrated to target_tokens."""
    run_tag = trial_id or uuid.uuid4().hex[:8]
    corpus = _load_wikitext2_corpus()
    target_chars = max(256, int(target_tokens * 3.9))

    rng = random.Random(_seed_int(f"wikitext2:{run_tag}"))
    paragraphs = [p.strip() for p in corpus.split("\n\n") if len(p.strip()) > 40]
    if not paragraphs:
        paragraphs = list(_WIKITEXT_FALLBACK_PASSAGES)

    start_idx = rng.randrange(len(paragraphs))
    parts: list[str] = [
        f"[WikiText-2 Benchmark · trial={run_tag}]\n"
        "Read the following encyclopedia excerpts and continue with a concise factual summary.\n\n"
    ]
    total_len = len(parts[0])
    step = 0
    while total_len < target_chars - 160:
        para = paragraphs[(start_idx + step) % len(paragraphs)]
        chunk = f"{para}\n\n"
        parts.append(chunk)
        total_len += len(chunk)
        step += 1

    closing = f"[Summary for trial {run_tag}]:"
    parts.append(closing)
    text = "".join(parts)
    if len(text) > target_chars + 350:
        trim_to = max(200, target_chars - len(closing))
        text = text[:trim_to] + "\n\n" + closing
    return text


def build_ruler_coding_prompt(target_tokens: int, trial_id: str | None = None) -> str:
    """Build a RULER-style multi-file coding & variable-tracking long-context prompt."""
    run_tag = trial_id or uuid.uuid4().hex[:8]
    rng = random.Random(_seed_int(f"ruler:{run_tag}"))
    target_chars = max(300, int(target_tokens * 3.6))

    target_key = f"CFG_{rng.randint(100, 999)}"
    target_val = f"RULER-{rng.randint(10000, 99999)}"

    parts: list[str] = [
        f"# RULER Coding & Long-Context Benchmark (trial={run_tag})\n"
        "# Inspect the repository modules below and track configuration bindings accurately.\n\n"
    ]
    total_len = len(parts[0])
    mod_idx = 0
    inserted_needle = False
    needle_pos = int(target_chars * rng.uniform(0.35, 0.7))

    while total_len < target_chars - 240:
        mod_name = f"pkg_{mod_idx:03d}_{_RANDOM_VOCAB[(mod_idx * 7 + rng.randint(0, 15)) % len(_RANDOM_VOCAB)]}"
        fn_name = f"compute_{_RANDOM_VOCAB[(mod_idx * 11 + 3) % len(_RANDOM_VOCAB)]}"
        port = 8000 + (mod_idx * 17) % 1000
        batch = 16 * (1 + (mod_idx % 8))
        lr = round(1e-5 * (1 + (mod_idx % 9)), 6)
        needle_line = ""
        if not inserted_needle and total_len >= needle_pos:
            needle_line = f'    {target_key}: str = "{target_val}"  # authoritative binding\n'
            inserted_needle = True

        block = (
            f"# --- File: src/{mod_name}.py ---\n"
            f"from dataclasses import dataclass\n\n"
            f"@dataclass(frozen=True)\n"
            f"class {mod_name.title().replace('_', '')}Config:\n"
            f"    port: int = {port}\n"
            f"    batch_size: int = {batch}\n"
            f"    learning_rate: float = {lr}\n"
            f"{needle_line}\n"
            f"def {fn_name}(values: list[float], scale: float = {round(1.0 + (mod_idx % 5) * 0.25, 2)}) -> float:\n"
            f"    acc = 0.0\n"
            f"    for idx, v in enumerate(values):\n"
            f"        acc += (v * scale) / (idx + 1)\n"
            f"    return round(acc, 4)\n\n"
        )
        parts.append(block)
        total_len += len(block)
        mod_idx += 1

    if not inserted_needle:
        parts.append(f'# Authoritative binding: {target_key} = "{target_val}"\n\n')

    closing = (
        f"# Task ({run_tag}):\n"
        f"# 1. State the exact value assigned to `{target_key}` above.\n"
        f"# 2. Summarize how `batch_size` and `scale` vary across the modules without repeating lines.\n"
    )
    parts.append(closing)
    text = "".join(parts)
    if len(text) > target_chars + 350:
        # Preserve the needle by trimming only after closing check if needed
        if target_val in text[: max(200, target_chars - len(closing))]:
            text = text[: max(200, target_chars - len(closing))] + "\n\n" + closing
    return text


def build_random_token_prompt(target_tokens: int, trial_id: str | None = None) -> str:
    """Build a deterministic uniform random word stream (mirrors `vllm bench serve --dataset-name random`)."""
    run_tag = trial_id or uuid.uuid4().hex[:8]
    rng = random.Random(_seed_int(f"random:{run_tag}"))
    # ~1.05 tokens per simple English vocabulary word on modern BPE tokenizers
    n_words = max(32, int(target_tokens * 0.96))
    words = [rng.choice(_RANDOM_VOCAB) for _ in range(n_words)]
    return f"[{run_tag}] " + " ".join(words)


def build_varied_prompt(
    target_tokens: int,
    trial_id: str | None = None,
    dataset: str = "wikitext-2",
) -> str:
    """Dispatch to the selected standard benchmark dataset (`wikitext-2`, `ruler`, or `random`)."""
    ds = (dataset or "wikitext-2").strip().lower()
    if ds == "ruler":
        return build_ruler_coding_prompt(target_tokens, trial_id=trial_id)
    if ds == "random":
        return build_random_token_prompt(target_tokens, trial_id=trial_id)
    return build_wikitext2_prompt(target_tokens, trial_id=trial_id)


def calibrate_prompt_for_llama_server(
    server_url: str,
    target_tokens: int,
    trial_id: str | None = None,
    dataset: str = "wikitext-2",
) -> tuple[str, int]:
    """Use llama-server `/tokenize` when available to hit target_tokens accurately."""
    prompt = build_varied_prompt(target_tokens, trial_id=trial_id, dataset=dataset)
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
            prompt = build_varied_prompt(scaled_target, trial_id=trial_id, dataset=dataset)
            r2 = httpx.post(f"{base}/tokenize", json={"content": prompt}, timeout=10.0)
            if r2.status_code == 200:
                n_tok = len(r2.json().get("tokens", [])) or n_tok
        return prompt, n_tok
    except Exception:
        return prompt, target_tokens


def check_output_sanity(
    text: str,
    min_chars: int = 20,
    dataset: str = "wikitext-2",
) -> tuple[bool, str]:
    """Detect degenerate benchmark outputs (empty, replacement-char corruption, repetition loops)."""
    cleaned = text.strip()
    if len(cleaned) < min_chars:
        return False, f"Output too short ({len(cleaned)} chars)"

    bad_chars = cleaned.count("\ufffd")
    if bad_chars / max(len(cleaned), 1) > 0.05:
        return False, f"Corrupted UTF-8 replacement characters ({bad_chars})"

    # Random-token kernel benchmarks do not ask for natural-language prose
    if dataset == "random":
        return True, "valid (random)"

    words = re.findall(r"\S+", cleaned.lower())
    if len(words) >= 24:
        ngrams = [tuple(words[i : i + 4]) for i in range(len(words) - 3)]
        counts = Counter(ngrams)
        most_common_freq = counts.most_common(1)[0][1]
        unique_ratio = len(counts) / max(len(ngrams), 1)
        if most_common_freq >= 6 and unique_ratio < 0.35:
            return False, f"Repetition loop detected (unique 4-gram ratio {unique_ratio:.2f})"

    return True, "coherent"
