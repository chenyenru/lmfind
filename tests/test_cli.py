"""Tests for llama-bench JSON parsing and auto-detect Typer CLI commands."""

import json
from pathlib import Path
from typer.testing import CliRunner

from lmfind.bench import parse_llama_bench_json
from lmfind.cli import app
from tests.test_auto_detect import _write_synthetic_gguf

runner = CliRunner()


def test_parse_llama_bench_json():
    sample = json.dumps(
        [
            {
                "build_commit": "a8f3c1e999",
                "build_number": 5412,
                "model_size": int(5.0 * (1024**3)),
                "model_n_params": int(8.2e9),
                "model_type": "qwen3 8B Q4_K - Medium",
                "n_prompt": 512,
                "n_gen": 0,
                "avg_ts": 1420.34,
            },
            {
                "build_commit": "a8f3c1e999",
                "build_number": 5412,
                "model_size": int(5.0 * (1024**3)),
                "model_n_params": int(8.2e9),
                "model_type": "qwen3 8B Q4_K - Medium",
                "n_prompt": 0,
                "n_gen": 128,
                "avg_ts": 84.56,
            },
        ]
    )
    parsed = parse_llama_bench_json(sample)
    assert parsed["pp_tps"] == 1420.34
    assert parsed["tg_tps"] == 84.56
    assert parsed["engine_version"] == "b5412 (a8f3c1e)"
    assert parsed["file_size_gb"] == 5.0
    assert parsed["params_b"] == 8.2


def test_cli_detect_pull_and_auto_bench_flows(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("LMFIND_DB_PATH", str(tmp_path / "cli.db"))

    res_detect = runner.invoke(app, ["detect", "--json"])
    assert res_detect.exit_code == 0
    assert "hardware" in res_detect.stdout
    assert "running_servers" in res_detect.stdout

    out_ini = tmp_path / "preset.ini"
    res_pull = runner.invoke(
        app,
        ["pull", "lmf-3090q30", "--format", "preset.ini", "--out", str(out_ini), "--api", "http://127.0.0.1:9"],
    )
    assert res_pull.exit_code == 0
    assert out_ini.is_file()
    assert "ctx-size = 32768" in out_ini.read_text(encoding="utf-8")

    # 1) Auto-detect directly from a GGUF binary header
    gguf_file = tmp_path / "Qwen3-30B-A3B-UD-Q4_K_XL.gguf"
    _write_synthetic_gguf(gguf_file)
    out_json = tmp_path / "bench_gguf.json"
    res_gguf = runner.invoke(
        app,
        ["bench", str(gguf_file), "--dry-run", "--no-submit", "--out", str(out_json)],
    )
    assert res_gguf.exit_code == 0, res_gguf.stdout
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["model"]["name"] == "Qwen3-30B-A3B"
    assert data["model"]["architecture"] == "moe"
    assert data["attestation"]["config_source"] == "gguf_header"
    assert len(data["attestation"]["payload_sha256"]) == 64

    # 2) Auto-detect directly from a wrapped launch command
    out_wrap = tmp_path / "bench_wrap.json"
    res_wrap = runner.invoke(
        app,
        [
            "bench",
            "--dry-run",
            "--no-submit",
            "--out",
            str(out_wrap),
            "--",
            "llama-server",
            "-m",
            str(gguf_file),
            "-c",
            "32768",
            "-ngl",
            "99",
            "-fa",
            "on",
            "-ctk",
            "q8_0",
            "-ot",
            ".ffn_.*_exps.=CPU",
        ],
    )
    assert res_wrap.exit_code == 0, res_wrap.stdout
    wrap_data = json.loads(out_wrap.read_text(encoding="utf-8"))
    assert wrap_data["config"]["ctx_size"] == 32768
    assert wrap_data["config"]["override_tensors"] == [".ffn_.*_exps.=CPU"]
    assert wrap_data["model"]["name"] == "Qwen3-30B-A3B"
    assert wrap_data["attestation"]["config_source"] == "wrapped_cmd"

    # Non-loopback remote capture URL must be refused
    res_remote = runner.invoke(app, ["capture", "--url", "http://10.0.0.5:8080", "--no-submit"])
    assert res_remote.exit_code == 1
    assert "Refusing to capture remote endpoint" in res_remote.stdout

    # 3) Auto-detect directly from a preset.ini file
    out_from_ini = tmp_path / "bench_ini.json"
    res_ini = runner.invoke(
        app,
        ["bench", "--preset", str(out_ini), "--dry-run", "--no-submit", "--out", str(out_from_ini)],
    )
    assert res_ini.exit_code == 0, res_ini.stdout
    ini_data = json.loads(out_from_ini.read_text(encoding="utf-8"))
    assert ini_data["attestation"]["config_source"] == "ini_file"

    # 4) Missing HF repo fails fast, while `--hf-repo <url>` normalizes to `owner/repo`
    res_no_hf = runner.invoke(
        app,
        ["bench", str(tmp_path / "custom-local-8B-Q4_K_M.gguf"), "--dry-run", "--no-submit"],
    )
    assert res_no_hf.exit_code == 2
    assert "Missing Hugging Face repository" in res_no_hf.stdout

    out_with_hf = tmp_path / "bench_with_hf.json"
    res_with_hf = runner.invoke(
        app,
        [
            "bench",
            str(tmp_path / "custom-local-8B-Q4_K_M.gguf"),
            "--hf-repo",
            "https://huggingface.co/unsloth/Qwen3-8B-GGUF",
            "--tags",
            "coding,custom",
            "--dry-run",
            "--no-submit",
            "--out",
            str(out_with_hf),
        ],
    )
    assert res_with_hf.exit_code == 0, res_with_hf.stdout
    hf_data = json.loads(out_with_hf.read_text(encoding="utf-8"))
    assert hf_data["model"]["hf_repo"] == "unsloth/Qwen3-8B-GGUF"
    assert "coding" in hf_data["tags"]
    assert "custom" in hf_data["tags"]

    # 5) Auto-detect directly from a vLLM config.yaml preset file
    vllm_yaml = tmp_path / "vllm-preset.yaml"
    vllm_yaml.write_text(
        "model: Qwen/Qwen3-14B-FP8\nmax-model-len: 32768\nkv-cache-dtype: fp8\nenable-prefix-caching: true\n",
        encoding="utf-8",
    )
    out_from_yaml = tmp_path / "bench_yaml.json"
    res_yaml = runner.invoke(
        app,
        ["bench", "--preset", str(vllm_yaml), "--dry-run", "--no-submit", "--out", str(out_from_yaml)],
    )
    assert res_yaml.exit_code == 0, res_yaml.stdout
    yaml_data = json.loads(out_from_yaml.read_text(encoding="utf-8"))
    assert yaml_data["config"]["engine"] == "vllm"
    assert yaml_data["model"]["hf_repo"] == "Qwen/Qwen3-14B-FP8"
    assert yaml_data["attestation"]["config_source"] == "yaml_file"
    assert ini_data["config"]["ctx_size"] == 32768

    # 4) Unreachable --url fails cleanly without printing fake Unknown-Model
    res_unreach = runner.invoke(app, ["capture", "--url", "http://127.0.0.1:9", "--no-submit"])
    assert res_unreach.exit_code == 1
    assert "Unknown-Model" not in res_unreach.stdout
    assert "Cannot inspect server" in res_unreach.stdout

    # 5) Recommend & run --dry-run
    res_rec = runner.invoke(
        app,
        ["recommend", "--gpu", "RTX 3090", "--vram", "24", "--ram", "64", "--api", "http://127.0.0.1:9"],
    )
    assert res_rec.exit_code == 0, res_rec.stdout
    assert "Best Overall" in res_rec.stdout
    assert "lmfind run" in res_rec.stdout

    res_run = runner.invoke(
        app,
        ["run", "lmf-3090q30", "--port", "9090", "--dry-run", "--api", "http://127.0.0.1:9"],
    )
    assert res_run.exit_code == 0, res_run.stdout
    assert "llama-server" in res_run.stdout
    assert "9090" in res_run.stdout
