"""Tests of src/chess_lab/datasets/stockfish.py with fake engines (no external binary)."""

import math

import chess
import chess.engine
import pytest

from chess_lab.datasets import stockfish


class FakeEngine:
    def __init__(self, infos=None, quit_error=None):
        self.infos, self.quit_error, self.calls, self.options = infos or [], quit_error, [], None

    def configure(self, options):
        self.options = options

    def analyse(self, board, limit, multipv=1, game=None):
        self.calls.append({"multipv": multipv, "game": game})
        return self.infos

    def quit(self):
        if self.quit_error:
            raise self.quit_error


def info(uci, cp=None, mate=None, turn=chess.WHITE):
    score = chess.engine.Cp(cp) if mate is None else chess.engine.Mate(mate)
    pv = [chess.Move.from_uci(uci)] if uci else []
    return {"pv": pv, "score": chess.engine.PovScore(score, turn)}


def test_label_position_passes_game_so_the_result_does_not_depend_on_the_process():
    engine = FakeEngine([info("e2e4", cp=30), info("d2d4", mate=2)])
    fen = chess.Board().fen()
    rows = stockfish.label_position(engine, fen, 5)
    assert engine.calls == [{"multipv": 20, "game": fen}]
    assert rows[0] == ("e2e4", 30.0, pytest.approx(math.nan, nan_ok=True))
    assert rows[1][0] == "d2d4" and math.isnan(rows[1][1]) and rows[1][2] == 2.0


def test_a_line_without_pv_is_skipped():
    engine = FakeEngine([info(None, cp=0), info("e2e4", cp=10)])
    rows = stockfish.label_position(engine, chess.Board().fen(), 5)
    assert [row[0] for row in rows] == ["e2e4"]


def test_open_engine_configures_and_quits(monkeypatch):
    engine = FakeEngine()
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: engine)
    with stockfish.open_engine("x", threads=2, hash_mb=None) as opened:
        assert opened is engine
    assert engine.options == {"Threads": 2}


def test_a_failing_quit_does_not_hide_the_original_error(monkeypatch):
    engine = FakeEngine(quit_error=chess.engine.EngineTerminatedError())
    monkeypatch.setattr(chess.engine.SimpleEngine, "popen_uci", lambda path: engine)
    with pytest.raises(ValueError, match="boom"), stockfish.open_engine("x"):
        raise ValueError("boom")


def label_len(engine, fen, limit):
    return len(fen) + limit


def fake_chunk_runner(monkeypatch):
    """Run the workers in-process with a fake engine, and record the chunks."""
    chunks = []

    class InlinePool:
        def __init__(self, max_workers):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def map(self, function, items):
            items = list(items)
            chunks.extend(items)
            return [function(item) for item in items]

    monkeypatch.setattr(stockfish, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(stockfish.chess.engine.SimpleEngine, "popen_uci", lambda p: FakeEngine())
    return chunks


def test_label_parallel_makes_no_empty_chunks_when_there_are_few_positions(monkeypatch):
    chunks = fake_chunk_runner(monkeypatch)
    fens = ["a", "bb", "ccc"]
    result = stockfish.label_parallel("x", 1, fens, jobs=4, label=label_len)
    assert len(chunks) == 3 and all(chunk[2] for chunk in chunks)
    assert sorted(result) == [("a", 2), ("bb", 3), ("ccc", 4)]


def test_label_parallel_with_no_positions_returns_nothing(monkeypatch):
    fake_chunk_runner(monkeypatch)
    assert stockfish.label_parallel("x", 1, [], jobs=2, label=label_len) == []
