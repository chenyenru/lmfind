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


def test_vllm_and_mlx_exports(tmp_path):
    from lmfind.config_detect import parse_preset_file

    vllm_preset = _by_id("lmf-5090vllm")
    vllm_bundle = build_export_bundle(vllm_preset)
    assert vllm_bundle.primary_format == "vllm serve"
    assert set(vllm_bundle.formats.keys()) == {"vllm serve", "config.yaml"}
    assert "--kv-cache-dtype fp8" in vllm_bundle.formats["vllm serve"]
    assert "--enable-prefix-caching" in vllm_bundle.formats["vllm serve"]

    yaml_text = vllm_bundle.formats["config.yaml"]
    assert "model: Qwen/Qwen3-30B-A3B-FP8" in yaml_text
    assert "max-model-len: 65536" in yaml_text
    assert "kv-cache-dtype: fp8" in yaml_text
    assert "enable-prefix-caching: true" in yaml_text

    # Round-trip exported config.yaml back through parse_preset_file
    yaml_file = tmp_path / "vllm-5090.yaml"
    yaml_file.write_text(yaml_text, encoding="utf-8")
    parsed = parse_preset_file(yaml_file)
    assert parsed.config_source == "yaml_file"
    assert parsed.engine_config.engine == "vllm"
    assert parsed.model.hf_repo == "Qwen/Qwen3-30B-A3B-FP8"
    assert parsed.engine_config.ctx_size == 65536
    assert parsed.engine_config.kv_cache_k == "fp8"
    assert "--enable-prefix-caching" in parsed.engine_config.extra_flags

    mlx_preset = _by_id("lmf-m4maxmlx")
    mlx_bundle = build_export_bundle(mlx_preset)
    assert mlx_bundle.primary_format == "mlx_lm.server"
    assert "--kv-bits" in mlx_bundle.formats["mlx_lm.server"]
    assert "mlx_lm.server" in quick_command_for(mlx_preset)
