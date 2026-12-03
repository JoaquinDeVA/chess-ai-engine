"""Tests of the model definition: its shapes, saved files and tagged specs."""

import json

import numpy as np
import pytest

from chess_lab.models.definitions import (
    NeuralEvalModel,
    available_models,
    get_model_class,
    load_model,
)
from chess_lab.models.store import loader
from chess_lab.models.target import Representation
from tests.conftest import SmallModel, untrained_model

NAME = "net_pst_threats_w128_ob8_both"


def test_the_only_model_is_the_one_that_plays():
    assert available_models() == [NAME]
    assert get_model_class(NAME) is NeuralEvalModel


@pytest.mark.parametrize(("width", "buckets"), [(128, 8), (64, 1), (256, 4)])
def test_the_width_and_the_buckets_set_the_shapes_and_come_back_from_the_file(
    tmp_path, width, buckets
):
    cls = type("Sized", (NeuralEvalModel,), {"width": width, "output_buckets": buckets})
    assert cls.layer_shapes() == [(773, width), (2 * width, buckets)]
    model = untrained_model(cls, Representation())
    assert model.count_parameters() == 773 * width + width + 2 * width * buckets + buckets
    loaded = NeuralEvalModel.load(model.save(tmp_path / "m.npz"))
    assert [w.shape for w, _ in loaded.layers] == cls.layer_shapes()


def save_arrays(path, arrays, features="pst_threats"):
    meta = {"features": features, "rep": {}}
    with open(path, "wb") as handle:
        np.savez(handle, meta=np.array(json.dumps(meta)), **arrays)
    return path


def test_a_file_with_another_number_of_layers_is_refused(tmp_path):
    arrays = {"W0": np.zeros((773, 8)), "b0": np.zeros(8)}
    arrays |= {"W1": np.zeros((16, 4)), "b1": np.zeros(4)}
    arrays |= {"W2": np.zeros((4, 1)), "b2": np.zeros(1)}
    with pytest.raises(ValueError, match="has 3 layers, expected 2"):
        NeuralEvalModel.load(save_arrays(tmp_path / "m.npz", arrays))


@pytest.mark.parametrize(("width", "buckets"), [(12, 1), (8, 33)])
def test_a_file_of_shapes_the_core_does_not_have_is_refused(tmp_path, width, buckets):
    arrays = {"W0": np.zeros((773, width)), "b0": np.zeros(width)}
    arrays |= {"W1": np.zeros((2 * width, buckets)), "b1": np.zeros(buckets)}
    with pytest.raises(ValueError, match="multiple of 8"):
        NeuralEvalModel.load(save_arrays(tmp_path / "m.npz", arrays))


def test_a_file_of_another_feature_set_is_refused(tmp_path):
    with pytest.raises(ValueError, match="features"):
        NeuralEvalModel.load(save_arrays(tmp_path / "m.npz", {}, features="pst_slotted"))


def test_unknown_model_lists_the_valid_names():
    with pytest.raises(KeyError, match=f"available:.*{NAME}"):
        get_model_class("nope")


def test_missing_artifact_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(NAME, tmp_path / "missing.npz")


def test_a_saved_model_keeps_its_representation_and_its_weights(tmp_path):
    model = untrained_model(SmallModel, Representation())
    model.rep = {"x": 1}
    loaded = SmallModel.load(model.save(tmp_path / "m.npz"))
    assert loaded.rep == {"x": 1}
    for (w, b), (w2, b2) in zip(loaded.layers, model.layers, strict=True):
        assert np.array_equal(w, w2) and np.array_equal(b, b2)
    assert loaded.count_parameters() == 773 * 64 + 64 + 128 + 1


def test_tagged_spec_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "ARTIFACTS_DIR", tmp_path)
    plain = untrained_model(SmallModel, Representation())
    plain.save(tmp_path / f"{NAME}.npz")
    tagged_model = untrained_model(SmallModel, Representation())
    tagged_model.layers[-1] = (tagged_model.layers[-1][0], np.full(1, 0.5))
    tagged_model.save(tmp_path / f"{NAME}@x.npz")

    assert load_model(f"{NAME}@x").layers[-1][1][0] == 0.5
    assert load_model(NAME).layers[-1][1][0] == 0.0
    with pytest.raises(FileNotFoundError):
        load_model(f"{NAME}@missing")
    with pytest.raises(KeyError):
        load_model("no_such_model@x")
