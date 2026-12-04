"""Tests of src/chess_lab/pipeline.sh: valid bash, a dry run and a failed model."""

import os
import subprocess

from tests.paths import ROOT

SCRIPT = ROOT / "src" / "chess_lab" / "pipeline.sh"
PIPELINE_MODELS = "net_pst_threats_w128_ob8_both"


def test_pipeline_is_valid_bash():
    subprocess.run(["bash", "-n", str(SCRIPT)], check=True)


def test_pipeline_dry_run_prints_the_pipeline_and_writes_nothing(tmp_path):
    state = tmp_path / "state"
    env = {**os.environ, "DRY_RUN": "1", "STATE_DIR": str(state)}
    result = subprocess.run(
        ["bash", str(SCRIPT)], env=env, capture_output=True, text=True, check=True
    )
    assert f"=== repository {ROOT}" in result.stdout
    lines = [line for line in result.stdout.splitlines() if line.startswith("+ ")]
    for model in PIPELINE_MODELS.split():
        assert any(
            "training.train" in line and f"--model {model} " in line and "--effort 100" in line
            for line in lines
        ), model
    assert not any("--model h1" in line for line in lines)
    assert "tournament" not in result.stdout
    assert "mlp_features" not in result.stdout and "cnn_resnet" not in result.stdout
    assert not state.exists() or not list(state.glob("*.done"))


def test_a_failed_model_fails_the_pipeline_after_the_others(tmp_path):
    python = tmp_path / "python"
    python.write_text('#!/bin/sh\ncase "$*" in *"--model bad "*) exit 1 ;; esac\n')
    python.chmod(0o755)
    state = tmp_path / "state"
    env = {**os.environ, "PYTHON": str(python), "STATE_DIR": str(state), "STEPS": "train"}
    env |= {"MODELS": "bad good", "RAW": "raw", "SIDECAR": "sidecar"}
    result = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True)
    assert result.returncode == 1
    assert "train good" in result.stdout
    assert not (state / "train.done").exists()


def test_help_prints_the_header_and_an_argument_is_refused(tmp_path):
    env = {**os.environ, "STATE_DIR": str(tmp_path / "state")}
    help_ = subprocess.run(["bash", str(SCRIPT), "--help"], env=env, capture_output=True, text=True)
    assert help_.returncode == 0 and help_.stdout.startswith("The reproducible pipeline")
    assert "=== repository" not in help_.stdout and not (tmp_path / "state").exists()
    other = subprocess.run(["bash", str(SCRIPT), "train"], env=env, capture_output=True, text=True)
    assert other.returncode == 2 and not (tmp_path / "state").exists()
