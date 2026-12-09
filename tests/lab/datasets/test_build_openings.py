"""Tests of src/chess_lab/datasets/build_openings.py with a fake engine (no Stockfish)."""

import importlib

import chess
import chess.engine
import pytest


@pytest.fixture(scope="module")
def script():
    return importlib.import_module("chess_lab.datasets.build_openings")


class FakeEngine:
    """Scores a position by its count of white pieces, in centipawns above 16."""

    def __init__(self):
        self.games = []

    def analyse(self, board, limit, game=None):
        self.games.append(game)
        pieces = len(board.pieces(chess.PAWN, chess.WHITE)) + 8
        return {"score": chess.engine.PovScore(chess.engine.Cp((pieces - 16) * 100), chess.WHITE)}


def test_playouts_are_distinct_8_to_10_plies_deep_and_repeat_with_the_seed(script):
    fens = script.playouts(30, seed=3)
    assert len(set(fens)) == 30
    assert all(script.MIN_PLY <= chess.Board(fen).ply() <= script.MAX_PLY for fen in fens)
    assert fens == script.playouts(30, seed=3)
    assert fens != script.playouts(30, seed=4)


def test_balanced_keeps_only_scores_inside_the_limit(script):
    even = chess.STARTING_FEN
    pawn_down = chess.Board()
    pawn_down.remove_piece_at(chess.E2)
    kept = script.balanced([even, pawn_down.fen()], FakeEngine(), depth=1, limit=0.5)
    assert kept == [even]


def test_balanced_passes_the_fen_as_game_and_skips_repeated_positions(script):
    start = chess.STARTING_FEN
    later_counters = start.replace(" 0 1", " 4 9")
    engine = FakeEngine()
    kept = script.balanced([start, later_counters, start], engine, depth=1, limit=0.5)
    assert kept == [start]
    assert engine.games == [start]


def test_main_writes_each_position_once_through_an_atomic_file(script, tmp_path, monkeypatch):
    start = chess.STARTING_FEN
    monkeypatch.setattr(
        script, "playouts", lambda pool, seed: [start, start.replace(" 0 1", " 2 5")]
    )

    class Open:
        def __enter__(self):
            return FakeEngine()

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(script, "open_engine", lambda *args, **kwargs: Open())
    out = tmp_path / "sub" / "openings.epd"
    script.main(["--out", str(out)])
    assert out.read_text().splitlines() == [start]
    assert [p.name for p in out.parent.iterdir()] == ["openings.epd"]
