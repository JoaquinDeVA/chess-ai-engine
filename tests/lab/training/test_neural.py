"""Tests of the sparse-input neural evaluation core."""

import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from chess_lab import atomic
from chess_lab.models.definitions import KingPawnZoneModel, NeuralEvalModel
from chess_lab.models.target import Representation
from chess_lab.training import neural
from chess_lab.training.epochs import FitConfig
from chess_lab.training.neural import checkpoint_config, fit_stream, new_model, warm_layers
from tests.conftest import SmallModel, random_net, random_positions, white_score_of
from tests.lab.models.positions import frame

NAME = "net_pst_threats_w128_ob8_both"


def test_the_second_layer_reads_both_sides_so_its_input_is_twice_the_accumulator():
    model = new_model(SmallModel, Representation())
    assert [weights.shape for weights, _ in model.layers] == [(773, 64), (128, 1)]
    assert model.count_parameters() == 773 * 64 + 64 + 128 + 1


def test_a_warm_start_scores_as_its_source_in_the_core():
    source = random_net(seed=6, model_class=NeuralEvalModel)
    (weights, bias), (output_weights, output_bias) = source.layers
    source.layers = [(weights, bias), (0.1 * output_weights, output_bias)]  # off the score clip
    warm = NeuralEvalModel(layers=warm_layers(source, NeuralEvalModel), rep=source.rep)
    assert [w.shape for w, _ in warm.layers] == NeuralEvalModel.layer_shapes()
    boards = random_positions(40, seed=17)
    scores = [white_score_of(source, board) for board in boards]
    assert 0.05 < min(scores) and max(scores) < 0.95
    assert [white_score_of(warm, board) for board in boards] == pytest.approx(scores, abs=1e-6)


def test_a_warm_start_refuses_another_size():
    with pytest.raises(ValueError, match="cannot start"):
        warm_layers(random_net(model_class=SmallModel), NeuralEvalModel)


def test_mirror_complement_holds_for_random_weights():
    model = random_net(seed=3)
    for board in random_positions(20, seed=11):
        assert white_score_of(model, board) == pytest.approx(
            1.0 - white_score_of(model, board.mirror())
        )


def test_fit_stream_rejects_empty_validation():
    model = new_model(SmallModel, Representation())
    with pytest.raises(ValueError, match="validation set is empty"):
        fit_stream(model, lambda: [frame(random_positions(10, seed=1))], frame([]), FitConfig())


class CutAfterOneEpoch:
    """Training frames whose second reading fails, as a run killed during its second epoch."""

    def __init__(self, frames):
        self.frames, self.readings = frames, 0

    def __call__(self):
        self.readings += 1
        if self.readings > 1:
            raise RuntimeError("cut")
        return self.frames


@pytest.mark.parametrize("model_class", [SmallModel, NeuralEvalModel, KingPawnZoneModel])
def test_a_fit_cut_after_an_epoch_resumes_as_if_it_had_not_stopped(tmp_path, model_class):
    boards = random_positions(64, seed=21)
    training, validation = [frame(boards[:48])], frame(boards[48:])
    config = FitConfig(max_epochs=2, patience=5, batch_size=16)
    whole = new_model(model_class, Representation())
    expected = fit_stream(whole, lambda: training, validation, config)

    checkpoint = tmp_path / "fit.npz"
    with pytest.raises(RuntimeError, match="cut"):
        fit_stream(
            new_model(model_class, Representation()),
            CutAfterOneEpoch(training),
            validation,
            config,
            checkpoint=checkpoint,
        )
    assert checkpoint_config(checkpoint)["max_epochs"] == 2
    resumed = new_model(model_class, Representation())
    summary = fit_stream(resumed, lambda: training, validation, config, checkpoint=checkpoint)

    for key in ("epochs", "best_epoch", "train_rows"):
        assert summary[key] == expected[key]
    for key in ("train_losses", "val_losses"):
        assert np.allclose(summary[key], expected[key])
    for (weights, bias), (want_weights, want_bias) in zip(
        resumed.layers, whole.layers, strict=True
    ):
        assert np.allclose(weights, want_weights, atol=1e-6)
        assert np.allclose(bias, want_bias, atol=1e-6)


def test_save_load_round_trip_gives_identical_scores(tmp_path):
    rep = Representation(k=0.005)
    model = random_net(seed=4, rep=rep)
    path = model.save(tmp_path / f"{NAME}.json")

    loaded = SmallModel.load(path)

    assert Representation.from_dict(loaded.rep) == rep
    assert loaded.count_parameters() == model.count_parameters()
    for board in random_positions(10, seed=2):
        assert white_score_of(loaded, board) == pytest.approx(white_score_of(model, board))


def test_core_rejects_a_mismatching_input_layer(tmp_path):
    path = new_model(SmallModel, Representation()).save(tmp_path / "wrong.json")
    data = json.loads(path.read_text())
    data["layers"][0].update(fan_in=10, weights=[0.0] * 10 * 64)
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="773"):
        SmallModel.load(path)


def test_play_path_does_not_import_tensorflow(tmp_path):
    path = random_net(seed=7, model_class=SmallModel).save(tmp_path / f"{NAME}.json")
    script = (
        "import sys, chess\n"
        "from chess_lab.models.definitions import load_evaluator\n"
        f"evaluator = load_evaluator('{NAME}', {str(path)!r})\n"
        "score = evaluator.evaluate(chess.Board().fen(), True)\n"
        "print(0.0 < score < 1.0, 'tensorflow' in sys.modules, 'keras' in sys.modules)\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, check=True, timeout=120
    )
    assert result.stdout.split() == ["True", "False", "False"]


def test_a_cut_between_writing_and_renaming_a_checkpoint_keeps_the_previous_one(
    tmp_path, monkeypatch
):
    network = SimpleNamespace(
        get_weights=lambda: [np.ones(2)], optimizer=SimpleNamespace(variables=[np.zeros(1)])
    )
    path = tmp_path / "fit.npz"
    best = [(np.ones((1, 1)), np.ones(1))]
    neural._save_checkpoint(path, network, {"epoch": 1}, best)

    def cut(*_):
        raise OSError("cut")

    monkeypatch.setattr(atomic.os, "replace", cut)
    with pytest.raises(OSError):
        neural._save_checkpoint(path, network, {"epoch": 2}, best)
    with np.load(path) as data:
        assert json.loads(str(data["loop"])) == {"epoch": 1}


def test_a_damaged_checkpoint_is_a_clean_value_error(tmp_path):
    path = tmp_path / "ckpt.npz"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="not a readable checkpoint"):
        checkpoint_config(path)
    np.savez(path, other=np.zeros(1))  # a valid archive without the loop
    with pytest.raises(ValueError, match="not a readable checkpoint"):
        checkpoint_config(path)


def test_a_thread_setting_that_could_not_be_applied_is_reported(monkeypatch, capsys):
    pytest.importorskip("tensorflow")
    import tensorflow as tf

    def refuse(threads):
        raise RuntimeError("already initialized")

    monkeypatch.setattr(tf.config.threading, "set_intra_op_parallelism_threads", refuse)
    monkeypatch.setattr(tf.config.threading, "get_intra_op_parallelism_threads", lambda: 7)
    neural._training_keras(3)
    assert "threads=3 could not be applied" in capsys.readouterr().out
