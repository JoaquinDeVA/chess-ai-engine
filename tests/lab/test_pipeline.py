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


def _fake_python(tmp_path, log):
    """A ``python`` that records its arguments; ``trained`` succeeds only for names in ``ok``."""
    python = tmp_path / "python"
    python.write_text(
        f'#!/bin/sh\necho "$*" >> {log}\n'
        'case "$*" in *"sys.argv"*) case "$*" in *"$TRAINED"*) exit 0 ;; esac; exit 1 ;; esac\n'
    )
    python.chmod(0o755)
    return python


def _env(tmp_path, **extra):
    base = {**os.environ, "STATE_DIR": str(tmp_path / "state"), "RAW": "raw", "SIDECAR": "side"}
    base |= {"MODELS": "good", "TRAINED": "good", "CARDS": "cards"}
    return base | {"PYTHON": str(_fake_python(tmp_path, tmp_path / "calls.log"))} | extra


def _run(tmp_path, **extra):
    return subprocess.run(
        ["bash", str(SCRIPT)], env=_env(tmp_path, **extra), capture_output=True, text=True
    )


def test_a_step_with_a_matching_done_is_skipped_and_force_runs_it_again(tmp_path):
    first = _run(tmp_path, STEPS="report")
    assert first.returncode == 0 and (tmp_path / "state" / "report.done").exists()
    calls = (tmp_path / "calls.log").read_text().count("measure.report")
    assert calls == 1
    second = _run(tmp_path, STEPS="report")
    assert "skip report: done" in second.stdout
    assert (tmp_path / "calls.log").read_text().count("measure.report") == 1
    forced = _run(tmp_path, STEPS="report", FORCE="1")
    assert "skip report" not in forced.stdout
    assert (tmp_path / "calls.log").read_text().count("measure.report") == 2


def test_training_invalidates_the_evaluation_and_the_report(tmp_path):
    state = tmp_path / "state"
    state.mkdir()
    for step in ("evaluate", "report"):
        (state / f"{step}.done").write_text("old\n")
    result = _run(tmp_path, STEPS="train")
    assert result.returncode == 0
    assert not (state / "evaluate.done").exists() and not (state / "report.done").exists()
    assert (state / "train.done").exists()
    assert f"--checkpoint {state}/ckpt_good.npz" in (tmp_path / "calls.log").read_text()


def test_the_dry_run_of_training_passes_the_checkpoint(tmp_path):
    result = _run(tmp_path, STEPS="train", DRY_RUN="1")
    assert "--checkpoint" in result.stdout and "ckpt_good.npz" in result.stdout


def test_evaluate_fails_without_trained_artifacts_and_names_the_missing_models(tmp_path):
    result = _run(tmp_path, STEPS="evaluate", MODELS="ghost", TRAINED="none")
    assert result.returncode == 1
    assert "ghost" in result.stdout and "no trained model" in result.stdout
    assert not (tmp_path / "state" / "evaluate.done").exists()


def test_evaluate_runs_the_present_models_and_reports_the_missing_ones(tmp_path):
    result = _run(tmp_path, STEPS="evaluate", MODELS="good ghost")
    assert result.returncode == 0
    assert "no trained artifact" in result.stdout and "ghost" in result.stdout
    assert "--model good@e100" in (tmp_path / "calls.log").read_text()


def test_an_unknown_step_is_refused_before_running_anything(tmp_path):
    result = _run(tmp_path, STEPS="report bogus")
    assert result.returncode == 2 and "unknown step: bogus" in result.stderr
    assert not (tmp_path / "state" / "report.done").exists()
    assert "measure.report" not in (tmp_path / "calls.log").read_text()


def test_trained_passes_its_arguments_by_argv_not_in_the_code(tmp_path):
    _run(tmp_path, STEPS="evaluate", MODELS="a'b")
    calls = (tmp_path / "calls.log").read_text()
    assert "a'b@e" not in calls and "sys.argv[1]" in calls
