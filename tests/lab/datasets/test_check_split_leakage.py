"""Tests of src/chess_lab/datasets/check_split_leakage.py with a handful of positions."""

import importlib

import chess
import pytest

from chess_lab.datasets.split import TEST, TRAIN, VALIDATION
from chess_lab.datasets.split_index import has_train_child, load_index
from tests.conftest import write_fixture_shard


@pytest.fixture(scope="module")
def script():
    return importlib.import_module("chess_lab.datasets.check_split_leakage")


def key(*ucis):
    board = chess.Board()
    for uci in ucis:
        board.push_uci(uci)
    return " ".join(board.fen().split()[:4])


def write_shard(tmp_path, rows):
    """One shard ``part-00000`` and its sidecar from ``[(fen key, split)]``."""
    raw, side = tmp_path / "raw", tmp_path / "side"
    write_fixture_shard(
        raw, side, [{"fen": k} for k, _ in rows], splits=[split for _, split in rows]
    )
    return raw, side


def test_a_position_repeated_inside_one_split_is_not_a_leak(script, tmp_path):
    raw, side = write_shard(tmp_path, [(key(), TRAIN), (key("e2e4"), TRAIN), (key(), TRAIN)])
    hashes, splits = load_index(raw, side)
    assert script.duplicate_report(hashes, splits) == {
        "rows": 3,
        "repeated_rows": 2,
        "cross_split_rows": 0,
    }


def test_a_position_in_two_splits_is_reported(script, tmp_path):
    raw, side = write_shard(tmp_path, [(key(), TRAIN), (key(), TEST), (key("e2e4"), VALIDATION)])
    hashes, splits = load_index(raw, side)
    report = script.duplicate_report(hashes, splits)
    assert report["cross_split_rows"] == 2 and report["repeated_rows"] == 2


def test_neighbours_and_mirror_images_of_a_test_position(script, tmp_path):
    mirrored_start = " ".join(chess.Board().mirror().fen().split()[:4])
    raw, side = write_shard(
        tmp_path,
        [(key(), TEST), (key("e2e4"), TRAIN), (mirrored_start, TRAIN), (key("d2d4"), VALIDATION)],
    )
    hashes, splits = load_index(raw, side)
    report = script.neighbour_report(hashes, splits, [chess.STARTING_FEN])
    assert report["positions"] == 1
    assert report["mirror_in_data"] == 1.0 and report["mirror_in_train"] == 1.0
    assert report["child_in_data"] == 1.0 and report["child_in_train"] == 1.0


def test_a_test_position_without_relatives_reports_zero(script, tmp_path):
    raw, side = write_shard(tmp_path, [(key(), TEST), (key("e2e4", "e7e5"), TRAIN)])
    hashes, splits = load_index(raw, side)
    report = script.neighbour_report(hashes, splits, [chess.STARTING_FEN])
    assert report["child_in_data"] == 0.0 and report["mirror_in_data"] == 0.0


def test_sample_test_fens_returns_only_test_rows(script, tmp_path):
    rows = [(key(), TRAIN), (key("e2e4"), TEST), (key("d2d4"), TEST), (key("c2c4"), VALIDATION)]
    raw, side = write_shard(tmp_path, rows)
    fens = script.sample_test_fens(raw, side, count=10, seed=1)
    assert sorted(fens) == sorted([key("e2e4"), key("d2d4")])


def test_has_train_child_flags_only_positions_with_a_child_in_train(script, tmp_path):
    after_e4 = chess.Board()
    after_e4.push_uci("e2e4")
    raw, side = write_shard(
        tmp_path,
        [
            (key(), TEST),
            (key("e2e4"), TRAIN),
            (key("e2e4", "e7e5"), VALIDATION),
            (key("d2d4"), TEST),
        ],
    )
    hashes, splits = load_index(raw, side)
    flags = has_train_child(
        hashes, splits, [chess.STARTING_FEN, after_e4.fen(), chess.Board().fen()]
    )
    # the start has the child e4 in train; after 1.e4 the only child in the data is in validation
    assert flags.tolist() == [True, False, True]


def write_numbered_shards(tmp_path, count):
    """``count`` shards of one test row each (``part-00000`` ...), plus their sidecars."""
    raw, side = tmp_path / "raw", tmp_path / "side"
    for index in range(count):
        write_fixture_shard(raw, side, [{"fen": f"fen-{index}"}], index=index, splits=[TEST])
    return raw, side


def test_sample_test_fens_without_shards_is_empty(script, tmp_path):
    raw, side = tmp_path / "raw", tmp_path / "side"
    raw.mkdir()
    side.mkdir()
    assert script.sample_test_fens(raw, side, count=5, seed=1) == []


def test_sample_test_fens_with_more_shards_than_count_is_not_biased(script, tmp_path):
    raw, side = write_numbered_shards(tmp_path, 40)
    picks = [script.sample_test_fens(raw, side, count=3, seed=seed) for seed in range(30)]
    assert all(len(p) == 3 and len(set(p)) == 3 for p in picks)
    seen = {fen for p in picks for fen in p}
    assert len(seen) > 3 and any(int(fen.split("-")[1]) >= 3 for fen in seen)


def test_report_carries_the_data_fingerprint(script, tmp_path):
    raw, side = write_shard(tmp_path, [(key(), TEST), (key("e2e4"), TRAIN)])
    report = tmp_path / "report.md"
    assert script.main(["--raw", str(raw), "--sidecar", str(side), "--report", str(report)]) == 0
    from chess_lab.datasets.sidecar import data_fingerprint

    assert data_fingerprint(raw, side)["sha12"] in report.read_text()
