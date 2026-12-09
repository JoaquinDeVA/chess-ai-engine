"""Tests of src/chess_lab/datasets/build_opening_book.py with a fake evaluation table (no shards)."""

import importlib

import chess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from chess_lab.datasets.book import BOOK_MATE_CP


@pytest.fixture(scope="module")
def script():
    return importlib.import_module("chess_lab.datasets.build_opening_book")


def key_after(script, *ucis):
    board = chess.Board()
    for uci in ucis:
        board.push_uci(uci)
    return script.position_key(board)


def table(script, entries):
    """Lookup over ``{(moves...): white score}``."""
    scores = {key_after(script, *moves): score for moves, score in entries.items()}
    return scores.get


def test_ranking_scores_turn_mates_into_large_signed_scores(script):
    cp = np.array([35.0, np.nan, np.nan])
    mate = np.array([np.nan, 3.0, -2.0])
    result = script.ranking_scores(cp, mate)
    assert result[0] == 35.0
    assert result[1] == BOOK_MATE_CP - 3 and result[2] == -(BOOK_MATE_CP - 2)


def test_each_side_takes_the_move_that_is_best_for_itself(script):
    lookup = table(
        script,
        {("e2e4",): 30, ("d2d4",): 25, ("e2e4", "e7e5"): 20, ("e2e4", "c7c5"): 35},
    )
    book = script.build_book(lookup, plies=2, margin=30, top=3, eval_limit=150, cap_per_ply=100)
    assert book[key_after(script)] == "e2e4"  # White prefers the higher score
    assert book[key_after(script, "e2e4")] == "e7e5"  # Black prefers the lower one


def test_only_moves_within_the_margin_are_followed(script):
    lookup = table(
        script,
        {("e2e4",): 30, ("c2c4",): 5, ("e2e4", "e7e5"): 25, ("c2c4", "e7e5"): 5},
    )
    book = script.build_book(lookup, plies=2, margin=10, top=3, eval_limit=150, cap_per_ply=100)
    assert key_after(script, "e2e4") in book
    assert key_after(script, "c2c4") not in book


def test_lines_beyond_the_evaluation_limit_are_not_followed(script):
    lookup = table(script, {("e2e4",): 30, ("d2d4",): 400, ("d2d4", "d7d5"): 390})
    book = script.build_book(lookup, plies=2, margin=1000, top=3, eval_limit=150, cap_per_ply=100)
    assert key_after(script, "d2d4") not in book


def test_a_level_keeps_the_most_balanced_positions_up_to_the_cap(script):
    lookup = table(
        script,
        {("e2e4",): 40, ("d2d4",): 10, ("e2e4", "e7e5"): 30, ("d2d4", "d7d5"): 5},
    )
    book = script.build_book(lookup, plies=2, margin=100, top=3, eval_limit=150, cap_per_ply=1)
    assert key_after(script, "d2d4") in book and key_after(script, "e2e4") not in book


def test_positions_without_evaluated_moves_or_with_only_losing_moves_get_no_entry(script):
    book = script.build_book(lambda key: None, 3, 30, 3, 150, 100)
    assert book == {}
    losing = table(script, {("e2e4",): -300, ("d2d4",): -400})
    assert script.build_book(losing, 2, 30, 3, 150, 100) == {}


def test_a_transposition_is_expanded_once(script):
    lookups = []
    base = table(
        script,
        {
            ("e2e4",): 20,
            ("d2d4",): 20,
            ("e2e4", "d7d5"): 20,
            ("d2d4", "d7d5"): 20,
            ("e2e4", "d7d5", "d2d4"): 20,
            ("d2d4", "d7d5", "e2e4"): 20,
            ("e2e4", "d7d5", "d2d4", "g8f6"): 20,
        },
    )

    def counting(key):
        lookups.append(key)
        return base(key)

    book = script.build_book(counting, plies=4, margin=100, top=5, eval_limit=150, cap_per_ply=100)
    transposed = key_after(script, "e2e4", "d7d5", "d2d4")
    assert transposed == key_after(script, "d2d4", "d7d5", "e2e4")
    assert transposed in book
    # the children of the transposed position were looked up once, not once per route
    assert lookups.count(key_after(script, "e2e4", "d7d5", "d2d4", "g8f6")) == 1


def test_lookup_finds_indexed_keys_and_misses_others(script):
    order = sorted(["a b c d", "e f g h"], key=hash)
    hashes = np.array([hash(k) for k in order], dtype=np.int64)
    scores = np.array([1.0, 2.0], dtype=np.float32)
    lookup = script.make_lookup(hashes, scores)
    assert lookup(order[0]) == 1.0 and lookup(order[1]) == 2.0
    assert lookup("not indexed") is None


def test_mate_zero_ranks_as_a_loss_for_white(script):
    scores = script.ranking_scores(np.array([np.nan, np.nan]), np.array([0.0, 2.0]))
    assert scores[0] == np.float32(-100_000.0) and scores[1] == np.float32(99_998.0)


def write_shard(path, perspective):
    table = pa.table(
        {
            "fen": [chess.Board().fen()],
            "cp": [10.0],
            "mate": [np.nan],
            "depth": [20],
        }
    )
    pq.write_table(table.replace_schema_metadata({"perspective": f'"{perspective}"'}), path)


def test_a_shard_that_is_not_from_whites_point_of_view_is_refused(script, tmp_path):
    write_shard(tmp_path / "part-00000.parquet", "side-to-move")
    with pytest.raises(ValueError, match="perspective"):
        script.load_index(tmp_path, min_pieces=0, min_depth=0)


def test_a_white_perspective_shard_is_indexed(script, tmp_path):
    write_shard(tmp_path / "part-00000.parquet", "white")
    hashes, scores = script.load_index(tmp_path, min_pieces=0, min_depth=0)
    assert len(hashes) == 1 and scores[0] == np.float32(10.0)
