"""Tests of the saved models through the core: tagged specs and the shipped artifacts."""

import numpy as np
import pytest

from chess_lab.models.definitions import load_evaluator
from chess_lab.models.store import loader
from chess_lab.models.store.loader import split_spec
from tests.conftest import SmallModel, untrained_model

NAME = "net_pst_threats_w128_ob8_both"
SHIPPED = f"{NAME}@e100-lr1e-3"

WHITE_UP_A_QUEEN = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
BLACK_UP_A_QUEEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1"

# data/models/ is outside git: the tests of the trained files only run where they are installed.
needs_trained_models = pytest.mark.skipif(
    not (loader.ARTIFACTS_DIR / f"{SHIPPED}.json").exists(),
    reason="the trained models are not installed (data/models/ is outside git)",
)


def save_network(path, output_bias=0.0):
    """An untrained small network file whose output bias is ``output_bias``."""
    model = untrained_model(SmallModel)
    weights, _ = model.layers[-1]
    model.layers[-1] = (np.zeros_like(weights), np.full(1, output_bias))
    return model.save(path)


@needs_trained_models
def test_shipped_model_is_installed():
    assert (loader.ARTIFACTS_DIR / f"{SHIPPED}.json").exists()


def test_missing_artifact_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_evaluator(NAME, tmp_path / "missing.json")


@needs_trained_models
def test_core_scores_white_point_of_view():
    evaluator = load_evaluator(SHIPPED)
    assert evaluator.evaluate(WHITE_UP_A_QUEEN, True) > evaluator.evaluate(BLACK_UP_A_QUEEN, True)


def test_tagged_spec_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "ARTIFACTS_DIR", tmp_path)
    save_network(tmp_path / f"{NAME}.json")
    save_network(tmp_path / f"{NAME}@x.json", output_bias=1.0)

    assert split_spec(f"{NAME}@x") == (NAME, "x")
    assert split_spec(NAME) == (NAME, None)
    with pytest.raises(ValueError):
        split_spec("net_pst_threats_w128_ob8_both@")
    assert load_evaluator(f"{NAME}@x").evaluate(WHITE_UP_A_QUEEN, True) > 0.5
    assert load_evaluator(NAME).evaluate(WHITE_UP_A_QUEEN, True) == 0.5
    with pytest.raises(FileNotFoundError):
        load_evaluator(f"{NAME}@missing")


@pytest.mark.parametrize(
    "spec", ["../x", "a/b", "a\\b", f"{NAME}@../x", f"{NAME}@a/b", f"{NAME}@a..b", "a@b@c", "a@@b"]
)
def test_specs_with_path_separators_or_several_at_signs_are_refused(spec):
    with pytest.raises(ValueError):
        split_spec(spec)
    with pytest.raises(ValueError):
        loader.artifact_path(spec)
