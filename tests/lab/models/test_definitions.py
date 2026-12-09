"""Tests of the model definition: its shapes, saved files and tagged specs."""

import json

import numpy as np
import pytest

from chess_engine import _core
from chess_lab.models.definitions import (
    MODELS,
    KingPawnZoneModel,
    NeuralEvalModel,
    load_model,
    model_class,
)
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


KPZ = "net_pst_threats_kpz_w128_ob8_both"


def test_the_registry_lists_the_two_models_by_name():
    assert list(MODELS) == [NAME, KPZ]
    assert model_class(NAME) is NeuralEvalModel and model_class(KPZ) is KingPawnZoneModel
    with pytest.raises(KeyError, match=NAME):
        model_class("net_unknown")


def test_the_kpz_model_has_the_rows_of_its_inputs_and_the_size_of_the_one_that_plays():
    sets = _core.FEATURE_SETS
    assert KingPawnZoneModel.feature_set == "pst_threats_kpz"
    assert KingPawnZoneModel.layer_shapes() == [(sets["pst_threats_kpz"]["inputs"], 128), (256, 8)]
    assert NeuralEvalModel.layer_shapes()[0][0] == sets["pst_threats"]["inputs"] == 773
    assert (KingPawnZoneModel.width, KingPawnZoneModel.output_buckets) == (128, 8)
    assert KingPawnZoneModel.name != NeuralEvalModel.name


def test_a_kpz_model_is_saved_with_its_features_and_comes_back_through_its_name(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(loader, "ARTIFACTS_DIR", tmp_path)
    model = untrained_model(KingPawnZoneModel, Representation())
    path = model.save(tmp_path / f"{KPZ}@x.json")
    assert json.loads(path.read_text())["features"] == "pst_threats_kpz"

    loaded = load_model(f"{KPZ}@x")
    assert isinstance(loaded, KingPawnZoneModel)
    for (w, b), (w2, b2) in zip(loaded.layers, model.layers, strict=True):
        assert np.array_equal(w, w2) and np.array_equal(b, b2)
    fen = "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"
    assert model.evaluator().evaluate(fen, True) == pytest.approx(
        _core.Evaluator.from_json(path.read_text()).evaluate(fen, True)
    )


def test_a_file_of_other_inputs_is_refused_with_both_names(tmp_path):
    plain = untrained_model(SmallModel, Representation()).save(tmp_path / "plain.json")
    kpz = untrained_model(KingPawnZoneModel, Representation()).save(tmp_path / "kpz.json")
    with pytest.raises(ValueError, match="pst_threats_kpz.*net_pst_threats_w128_ob8_both"):
        NeuralEvalModel.load(kpz)
    with pytest.raises(ValueError, match="pst_threats.*net_pst_threats_kpz_w128_ob8_both"):
        KingPawnZoneModel.load(plain)
    with pytest.raises(ValueError):
        load_model(KPZ, plain)


def test_every_registered_name_is_derived_from_its_shape():
    for name, cls in MODELS.items():
        assert name == f"net_{cls.feature_set}_w{cls.width}_ob{cls.output_buckets}_both"


def test_save_with_nan_keeps_the_previous_artifact(tmp_path):
    path = untrained_model(SmallModel).save(tmp_path / "net.json")
    before = path.read_bytes()
    model = untrained_model(SmallModel)
    weights, bias = model.layers[0]
    weights[0, 0] = np.nan
    with pytest.raises(ValueError):
        model.save(path)
    assert path.read_bytes() == before
    assert not list(tmp_path.glob("*.tmp"))


def test_save_with_a_value_the_core_rejects_writes_nothing(tmp_path):
    model = untrained_model(SmallModel)
    weights, bias = model.layers[0]
    weights[0, 0] = 1e40
    with pytest.raises(ValueError):
        model.save(tmp_path / "net.json")
    assert not (tmp_path / "net.json").exists()


def test_the_evaluator_refuses_huge_weights_and_a_zero_width():
    huge = untrained_model(SmallModel)
    huge.layers[0][0][0, 0] = 1e40
    with pytest.raises(ValueError):
        huge.evaluator()
    empty = untrained_model(SmallModel)
    weights, _ = empty.layers[0]
    empty.layers[0] = (np.zeros((weights.shape[0], 0)), np.zeros(0))
    with pytest.raises(ValueError):
        empty.evaluator()


def test_a_file_whose_rep_is_not_an_object_is_refused(tmp_path):
    path = untrained_model(SmallModel).save(tmp_path / "net.json")
    data = json.loads(path.read_text())
    data["rep"] = [1, 2]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="rep"):
        SmallModel.load(path)
