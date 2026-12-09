"""Effort-to-configuration curves, sidecar row counts, cost estimate and random-search trials."""

from pathlib import Path

import chess
import pandas as pd
import pytest

from chess_lab.datasets.sidecar import Selection, count_rows, load_sample
from chess_lab.datasets.split import TRAIN, VALIDATION, assign_split
from chess_lab.models.definitions import NeuralEvalModel
from chess_lab.models.target import Representation
from chess_lab.training import effort
from chess_lab.training.effort import (
    MIN_POSITIONS,
    TRIAL_MAX_ROWS,
    Data,
    Plan,
    Timing,
    effort_config,
    estimated_seconds,
    search,
    trial_rows,
)
from chess_lab.training.epochs import FitConfig
from tests.conftest import fixture_record, material_cp, random_positions, write_fixture_shard

#: Data of the searches whose fit is replaced: nothing is read.
DATA = Data(Path("."), Path("."), None)


def write_fixture_shards(raw: Path, side: Path, count: int, seed: int) -> list[str]:
    """One raw shard with ``count`` random positions, and its sidecar. Returns the FENs."""
    boards = random_positions(count, seed=seed)
    fens = [" ".join(b.fen().split()[:4]) for b in boards]
    records = [fixture_record(fen, material_cp(b)) for fen, b in zip(fens, boards, strict=True)]
    write_fixture_shard(raw, side, records)
    return fens


def test_effort_bounds():
    assert effort_config(0, 10**9).positions == MIN_POSITIONS
    assert effort_config(100, 10**9).positions == 10**9


def test_effort_is_a_percentage_of_the_available_rows():
    assert effort_config(30, 200_000_000).positions == 60_000_000
    assert effort_config(70, 200_000_000).positions == 140_000_000
    assert effort_config(100, 200_000_000).positions == 200_000_000


def test_effort_floors_positions_at_the_minimum():
    assert effort_config(0, 10**9).positions == MIN_POSITIONS
    assert effort_config(1, 10**8).positions == MIN_POSITIONS


def test_effort_is_monotonic():
    previous = None
    for effort_level in range(101):
        config = effort_config(effort_level, 10**9)
        if previous is not None:
            for key in ("positions", "trials"):
                assert getattr(config, key) >= getattr(previous, key), (effort_level, key)
        previous = config


def test_effort_caps_positions_at_available_rows():
    assert effort_config(0, 5_000).positions == 5_000
    assert effort_config(100, 5_000).positions == 5_000


def test_trials_start_at_effort_40():
    assert [effort_config(e, 10**9).trials for e in (0, 39, 40, 55, 100)] == [0, 0, 1, 2, 5]


def test_trial_rows_are_a_tenth_capped():
    assert trial_rows(30_000_000) == 3_000_000
    assert trial_rows(190_000_000) == TRIAL_MAX_ROWS
    assert trial_rows(5) == 1


@pytest.mark.parametrize("effort_level", [-1, 101])
def test_effort_rejects_out_of_range(effort_level):
    with pytest.raises(ValueError):
        effort_config(effort_level, 10**6)


def test_count_rows_counts_exact_train_rows_from_sidecars(tmp_path):
    fens = write_fixture_shards(tmp_path / "raw", tmp_path / "side", 150, seed=5)
    train = [
        f for f, split in zip(fens, assign_split(pd.Series(fens)), strict=True) if split == TRAIN
    ]
    quiet = [f for f in train if not chess.Board(f).is_check()]
    raw, side = tmp_path / "raw", tmp_path / "side"
    assert count_rows(Selection(raw, side, TRAIN)) == len(train) > 0
    assert count_rows(Selection(raw, side, TRAIN, quiet_only=True)) == len(quiet)
    assert count_rows(Selection(tmp_path / "empty", side, TRAIN)) == 0


def test_estimate_formula_on_fixed_timing():
    timing = Timing(seconds_per_position=1e-3, encode_seconds=2.0, score_seconds=0.5)
    # Final fit only: 1000 positions * 1 epoch * 1e-3 s, plus encode 2.0 and one score of 0.5.
    no_trials = Plan(1000, trials=0)
    assert estimated_seconds(no_trials, timing, 1) == pytest.approx(1.0 + 2.0 + 0.5)
    # Two random trials and the defaults, each on 10% of 10000 positions: training
    # (1 + 0.3) * 10000 * 3 * 1e-3 = 39 s; four fits each with encode 2.0 and 3 epochs of
    # 0.5 s scoring: 4 * (2.0 + 1.5) = 14 s.
    with_trials = Plan(10_000, trials=2)
    assert estimated_seconds(with_trials, timing, 3) == pytest.approx(39.0 + 14.0)


def test_search_keeps_the_trial_with_the_lowest_validation_loss(monkeypatch):
    calls = []
    losses = iter([0.9, 0.4, 0.6, 0.5])

    def fake_fit(model_class, rep, data, positions, config, **kwargs):
        calls.append(config)
        return None, {"val_losses": [next(losses)]}

    monkeypatch.setattr(effort, "fit", fake_fit)
    plan = Plan(1000, trials=3)
    best = search(NeuralEvalModel, Representation(), DATA, plan, FitConfig(), log=lambda line: None)
    assert len(calls) == 4  # the defaults and three random candidates
    assert (calls[0].l2, calls[0].lr) == (1e-6, 0.01)
    assert best == {"l2": calls[1].l2, "lr": calls[1].lr}
    assert all(1e-7 <= c.l2 <= 1e-3 and 1e-3 <= c.lr <= 3e-2 for c in calls[1:])


def test_search_keeps_the_defaults_when_the_only_draw_is_worse(monkeypatch):
    losses = iter([0.3, 0.8])
    monkeypatch.setattr(effort, "fit", lambda *a, **k: (None, {"val_losses": [next(losses)]}))
    plan = Plan(1000, trials=1)
    best = search(NeuralEvalModel, Representation(), DATA, plan, FitConfig(), log=lambda line: None)
    assert best == {"l2": 1e-6, "lr": 0.01}


def test_trial_path_reads_only_the_train_split(tmp_path, monkeypatch):
    raw, side = tmp_path / "raw", tmp_path / "side"
    write_fixture_shards(raw, side, 900, seed=4)
    validation = load_sample(Selection(raw, side, VALIDATION), 500, seed=42)
    plan = effort_config(40, count_rows(Selection(raw, side, TRAIN)))
    assert plan.trials == 1

    splits = []
    real_iter_batches = effort.iter_batches

    def recording_iter_batches(selection, *args, **kwargs):
        splits.append(selection.split)
        return real_iter_batches(selection, *args, **kwargs)

    def reading_fit_stream(model, batches, validation, config, **kwargs):
        list(batches())  # reads the stream as the fit would, without training
        return {"val_losses": [0.5]}

    monkeypatch.setattr(effort, "iter_batches", recording_iter_batches)
    monkeypatch.setattr(effort, "fit_stream", reading_fit_stream)
    lines = []
    data = Data(raw, side, validation)
    search(NeuralEvalModel, Representation(), data, plan, FitConfig(), log=lines.append)
    assert splits and set(splits) == {TRAIN}
    assert len(lines) == 2 and lines[1].startswith("trial 2/2")


def write_mate_fixture_shards(raw: Path, side: Path, count: int, seed: int) -> None:
    """One raw shard with ``count`` random positions, every third one a mate, and its sidecar."""
    records = []
    for index, board in enumerate(random_positions(count, seed=seed)):
        fen = " ".join(board.fen().split()[:4])
        mate = index % 3 == 0
        cp = None if mate else material_cp(board)
        records.append(fixture_record(fen, cp, 2 if mate else None))
    write_fixture_shard(raw, side, records)


def test_count_rows_counts_mates_after_the_mate_keep_filter(tmp_path):
    raw, side = tmp_path / "raw", tmp_path / "side"
    write_mate_fixture_shards(raw, side, 300, seed=4)
    full = count_rows(Selection(raw, side, TRAIN))
    kept = count_rows(Selection(raw, side, TRAIN, mate_keep=0.2))
    assert 0 < kept < full
    # The planned count is the number of rows the TRAIN stream yields.
    assert kept == len(load_sample(Selection(raw, side, TRAIN, mate_keep=0.2), 10**6))
    assert count_rows(Selection(raw, side, TRAIN, mate_keep=1.0)) == full


def test_search_passes_use_cache_to_every_trial(monkeypatch):
    seen = []

    def fake_fit(*args, **kwargs):
        seen.append(kwargs.get("use_cache"))
        return None, {"val_losses": [0.5]}

    monkeypatch.setattr(effort, "fit", fake_fit)
    plan = Plan(1000, trials=2)
    search(NeuralEvalModel, Representation(), DATA, plan, FitConfig(), lambda line: None, False)
    assert seen == [False, False, False]


def test_calibrate_never_reads_or_writes_the_cache(monkeypatch):
    seen = []

    class Evaluator:
        def evaluate(self, fen, white):
            return 0.0

    class Model:
        def evaluator(self):
            return Evaluator()

    def fake_fit(*args, **kwargs):
        seen.append(kwargs.get("use_cache"))
        return Model(), {"seconds": 1.0, "train_rows": 10}

    monkeypatch.setattr(effort, "fit", fake_fit)
    monkeypatch.setattr(effort, "encode_frame", lambda *a, **k: None)
    data = Data(Path("."), Path("."), pd.DataFrame({"fen": ["x"]}))
    effort.calibrate(NeuralEvalModel, Representation(), data, Plan(1000, 0), FitConfig())
    assert seen == [False]


def test_a_diverged_trial_counts_as_infinite_loss_and_the_search_goes_on(monkeypatch):
    outcomes = iter([ValueError("loss is NaN"), 0.7, 0.4])

    def fake_fit(*args, **kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return None, {"val_losses": [outcome]}

    monkeypatch.setattr(effort, "fit", fake_fit)
    lines = []
    best = search(
        NeuralEvalModel, Representation(), DATA, Plan(1000, trials=2), FitConfig(), lines.append
    )
    assert any("diverged" in line and "inf" in line for line in lines)
    assert any("warning" in line and "default" in line for line in lines)  # the default one failed
    assert len(lines) == 4  # failure, warning and the two other trials
    assert best != {"l2": 1e-6, "lr": 0.01}


def test_search_keeps_the_config_when_every_trial_diverges(monkeypatch):
    def diverging(*args, **kwargs):
        raise ValueError("loss is NaN")

    monkeypatch.setattr(effort, "fit", diverging)
    best = search(
        NeuralEvalModel,
        Representation(),
        DATA,
        Plan(1000, trials=1),
        FitConfig(),
        lambda line: None,
    )
    assert best == {"l2": 1e-6, "lr": 0.01}
