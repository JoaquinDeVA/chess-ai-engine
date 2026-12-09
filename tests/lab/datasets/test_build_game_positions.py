"""Tests of the game-position set builder, with a small PGN and a fake engine."""

import chess
import chess.engine
import numpy as np
import pandas as pd
import pytest

from chess_lab.datasets import build_game_positions
from chess_lab.datasets.build_game_positions import game_positions, label_position, main, unique
from chess_lab.datasets.raw_shards import WHITE, list_shards, read_metadata

PGN = """[Event "a"]
[Result "0-1"]

1. f3 e5 2. g4 Qh4# 0-1

[Event "b"]
[Result "*"]

1. e4 e5 2. Nf3 Nc6 *
"""


class FakeEngine:
    """Answers with a fixed score from the side to move's point of view and its first legal move."""

    def __init__(self, score):
        self.score = score

    def analyse(self, board, limit, game):
        move = next(iter(board.legal_moves))
        return {"score": chess.engine.PovScore(self.score, board.turn), "pv": [move]}


def test_game_positions_skip_the_finished_position_and_cap_each_game(tmp_path):
    pgn = tmp_path / "match.pgn"
    pgn.write_text(PGN)
    fens = game_positions(pgn, 10, np.random.default_rng(0))
    assert len(fens) == 3 + 4  # the mate after Qh4# is left out
    assert not any(chess.Board(fen).is_game_over() for fen in fens)
    assert len(game_positions(pgn, 2, np.random.default_rng(0))) == 4


def test_unique_ignores_the_move_counters():
    fen = chess.STARTING_FEN
    later = fen.replace(" 0 1", " 4 9")
    assert unique([fen, later, fen]) == [fen]


def test_label_position_is_from_whites_point_of_view():
    black_to_move = "4k3/8/8/8/8/8/8/4K2R b K -"
    record = label_position(FakeEngine(chess.engine.Cp(50)), black_to_move, 1)
    assert record["fen"] == black_to_move and record["cp"] == -50 and record["mate"] is None
    record = label_position(FakeEngine(chess.engine.Mate(2)), black_to_move, 1)
    assert record["cp"] is None and record["mate"] == -2 and record["best_move"] is not None


def test_main_writes_four_field_shards_and_resumes(tmp_path, monkeypatch):
    pgn = tmp_path / "match.pgn"
    pgn.write_text(PGN)
    labelled = []

    def fake_label_parallel(path, nodes, fens, jobs, label):
        labelled.extend(fens)
        return [(fen, label(FakeEngine(chess.engine.Cp(10)), fen, nodes)) for fen in fens]

    monkeypatch.setattr(build_game_positions, "label_parallel", fake_label_parallel)
    monkeypatch.setattr(build_game_positions, "SHARD_ROWS", 4)
    out = tmp_path / "shards"
    arguments = ["--engine", "sf", "--pgn", str(pgn), "--out", str(out), "--nodes", "5000"]
    main(arguments)
    first, second = list_shards(out)
    assert read_metadata(first)["perspective"] == WHITE
    table = pd.concat([pd.read_parquet(first), pd.read_parquet(second)])
    assert table["fen"].tolist() == labelled
    assert all(len(fen.split()) == 4 for fen in labelled)

    second.unlink()
    labelled.clear()
    main(arguments)
    assert second.exists() and labelled == table["fen"].tolist()[4:]
    with pytest.raises(SystemExit):
        main([*arguments[:-1], "6000"])


def test_limit_without_out_is_refused(tmp_path):
    pgn = tmp_path / "match.pgn"
    pgn.write_text(PGN)
    with pytest.raises(SystemExit) as error:
        main(["--engine", "sf", "--pgn", str(pgn), "--limit", "2"])
    assert error.value.code != 0


def test_empty_pgn_glob_fails_without_writing(tmp_path, monkeypatch):
    monkeypatch.setattr(build_game_positions, "GAMES", tmp_path)
    out = tmp_path / "shards"
    assert main(["--engine", "sf", "--out", str(out)]) != 0
    assert not out.exists()
