"""Tests of the model definition: its shapes, saved files and tagged specs."""

import json

import numpy as np
import pytest

from chess_engine import _core
from chess_lab.models.definitions import HeadModel, NeuralEvalModel, load_model, model_class
from chess_lab.models.store import loader
from chess_lab.models.target import Representation
from tests.conftest import SmallModel, untrained_model

NAME = "net_pst_threats_w128_ob8_both"


@pytest.mark.parametrize(("width", "buckets"), [(128, 8), (64, 1), (256, 4)])
def test_the_width_and_the_buckets_set_the_shapes_and_come_back_from_the_file(
    tmp_path, width, buckets
):
    cls = type("Sized", (NeuralEvalModel,), {"width": width, "output_buckets": buckets})
    assert cls.layer_shapes() == [(773, width), (2 * width, buckets)]
    model = untrained_model(cls, Representation())
    assert model.count_parameters() == 773 * width + width + 2 * width * buckets + buckets
    loaded = NeuralEvalModel.load(model.save(tmp_path / "m.json"))
    assert [w.shape for w, _ in loaded.layers] == cls.layer_shapes()


def test_a_head_gives_every_bucket_its_own_hidden_layer_and_comes_back_from_the_file(tmp_path):
    assert HeadModel.layer_shapes() == [(773, 128), (256, 8 * 16), (16, 8)]
    model = untrained_model(HeadModel, Representation())
    assert model.count_parameters() == 773 * 128 + 128 + 256 * 128 + 128 + 16 * 8 + 8
    loaded = load_model(HeadModel.name, model.save(tmp_path / "m.json"))
    assert type(loaded) is HeadModel
    assert [w.shape for w, _ in loaded.layers] == HeadModel.layer_shapes()


def test_models_are_looked_up_by_name():
    assert model_class(NAME) is NeuralEvalModel
    assert model_class("net_pst_threats_w128_ob8h16_both") is HeadModel
    with pytest.raises(KeyError, match="available"):
        model_class("net_pst_w64_both")


def test_the_file_is_the_one_the_core_reads(tmp_path):
    path = untrained_model(SmallModel, Representation()).save(tmp_path / "m.json")
    data = json.loads(path.read_text())
    assert data["schema"] == _core.MODEL_SCHEMA and data["features"] == _core.FEATURES
    assert data["rep"] == Representation().to_dict()
    _core.Evaluator.from_json(path.read_text())


def test_a_file_the_core_refuses_is_refused(tmp_path):
    path = untrained_model(SmallModel, Representation()).save(tmp_path / "m.json")
    data = json.loads(path.read_text())
    path.write_text(json.dumps({**data, "features": "pst_slotted"}))
    with pytest.raises(ValueError, match="features"):
        NeuralEvalModel.load(path)


def test_missing_artifact_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(NAME, tmp_path / "missing.json")


def test_a_saved_model_keeps_its_representation_and_its_weights(tmp_path):
    model = untrained_model(SmallModel, Representation())
    model.rep = {"x": 1}
    loaded = SmallModel.load(model.save(tmp_path / "m.json"))
    assert loaded.rep == {"x": 1}
    for (w, b), (w2, b2) in zip(loaded.layers, model.layers, strict=True):
        assert np.array_equal(w, w2) and np.array_equal(b, b2)
    assert loaded.count_parameters() == 773 * 64 + 64 + 128 + 1


def test_tagged_spec_round_trip(tmp_path, monkeypatch):
    monkeypatch.setattr(loader, "ARTIFACTS_DIR", tmp_path)
    plain = untrained_model(SmallModel, Representation())
    plain.save(tmp_path / f"{NAME}.json")
    tagged_model = untrained_model(SmallModel, Representation())
    tagged_model.layers[-1] = (tagged_model.layers[-1][0], np.full(1, 0.5))
    tagged_model.save(tmp_path / f"{NAME}@x.json")

    assert load_model(f"{NAME}@x").layers[-1][1][0] == 0.5
    assert load_model(NAME).layers[-1][1][0] == 0.0
    with pytest.raises(FileNotFoundError):
        load_model(f"{NAME}@missing")
