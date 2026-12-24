"""Tests for deterministic preset exporters."""

from lmfind.exporters import build_export_bundle, quick_command_for
from lmfind.seed import SEED_PRESETS


def _by_id(preset_id: str):
    return next(p for p in SEED_PRESETS if p.id == preset_id)


def test_llama_cpp_export_formats_and_flags():
    preset = _by_id("lmf-3060moe")
    bundle = build_export_bundle(preset)
    assert bundle.primary_format == "llama-server"
    assert set(bundle.formats.keys()) == {"llama-server", "preset.ini", "llama-bench", "Modelfile"}

    cli = bundle.formats["llama-server"]
    assert "llama-server" in cli
    assert "--ctx-size 32768" in cli
    assert "--cache-type-k q8_0" in cli
    assert "-ot" in cli
    assert "ffn_.*_exps" in cli

    ini = bundle.formats["preset.ini"]
    assert "override-tensor =" in ini
    assert "flash-attn = on" in ini

    bench = bundle.formats["llama-bench"]
    assert "llama-bench" in bench
    assert "-o json" in bench

    modelfile = bundle.formats["Modelfile"]
    assert modelfile.startswith("# lmfind preset lmf-3060moe")
    assert "PARAMETER num_ctx 32768" in modelfile


def test_vllm_and_mlx_exports():
    vllm_preset = _by_id("lmf-5090vllm")
    vllm_bundle = build_export_bundle(vllm_preset)
    assert vllm_bundle.primary_format == "vllm serve"
    assert "--kv-cache-dtype fp8" in vllm_bundle.formats["vllm serve"]
    assert "--enable-prefix-caching" in vllm_bundle.formats["vllm serve"]

    mlx_preset = _by_id("lmf-m4maxmlx")
    mlx_bundle = build_export_bundle(mlx_preset)
    assert mlx_bundle.primary_format == "mlx_lm.server"
    assert "--kv-bits" in mlx_bundle.formats["mlx_lm.server"]
    assert "mlx_lm.server" in quick_command_for(mlx_preset)
