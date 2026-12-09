"""Tests of the search-speed timing, against a fake UCI engine."""

import stat
import sys

import pytest

from chess_engine import uci
from chess_lab.measure import search_speed

FAKE_ENGINE = """#!{python}
import sys
log = open({log!r}, "a")
for line in sys.stdin:
    log.write(line)
    log.flush()
    if line.startswith("uci") and not line.startswith("ucinewgame"):
        print("uciok", flush=True)
    elif line.startswith("isready"):
        print("readyok", flush=True)
    elif line.startswith("go") and {dies}:
        break
    elif line.startswith("go"):
        print("info depth 1", flush=True)
        print("bestmove e2e4", flush=True)
"""


def test_seconds_to_depth_sends_the_options_and_one_search_per_position(tmp_path, monkeypatch):
    log = tmp_path / "received.txt"
    engine = tmp_path / "fake_uci"
    engine.write_text(FAKE_ENGINE.format(python=sys.executable, log=str(log), dies=False))
    engine.chmod(engine.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(uci, "ENGINE", engine)

    fens = ["8/8/8/8/8/8/8/K6k w - - 0 1", "8/8/8/8/8/8/8/k6K b - - 0 1"]
    seconds = search_speed.seconds_to_depth(threads=2, fens=fens, depth=5, hash_mb=16)

    assert 0.0 <= seconds < 5.0
    received = log.read_text().splitlines()
    assert received[:4] == [
        "uci",
        "setoption name Threads value 2",
        "setoption name Hash value 16",
        "isready",
    ]
    assert received.count("go depth 5") == 2
    assert [line for line in received if line.startswith("position")] == [
        f"position fen {fen}" for fen in fens
    ]


def test_a_dead_engine_is_an_error_not_a_mean_of_nothing(tmp_path, monkeypatch):
    engine = tmp_path / "fake_uci"
    engine.write_text(
        FAKE_ENGINE.format(python=sys.executable, log=str(tmp_path / "log"), dies=True)
    )
    engine.chmod(engine.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setattr(uci, "ENGINE", engine)

    with pytest.raises(RuntimeError, match="bestmove"):
        search_speed.seconds_to_depth(1, ["8/8/8/8/8/8/8/K6k w - - 0 1"], 5, 16)


def test_read_fens_skips_blank_lines_and_comments(tmp_path):
    epd = tmp_path / "o.epd"
    epd.write_text(
        "# header\n\n"
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - bm e4;\n"
        "   \n# another\n"
        "8/8/8/8/8/8/8/K6k w - - bm Kb1;\n"
    )
    fens = search_speed.read_fens(epd, 10)
    assert fens == [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "8/8/8/8/8/8/8/K6k w - - 0 1",
    ]
    assert len(search_speed.read_fens(epd, 1)) == 1


def test_a_position_without_moves_is_skipped_not_timed(tmp_path, monkeypatch, capsys):
    class Engine:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def new_game(self):
            pass

        def bestmove(self, board, limits):
            return None if board.is_game_over() else next(iter(board.legal_moves))

    monkeypatch.setattr(search_speed, "UciEngine", Engine)
    mated = "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1"
    playable = "4k3/8/8/8/8/8/8/R3K3 w - - 0 1"
    assert search_speed.seconds_to_depth(1, [mated, playable], 3, 16) >= 0.0
    assert "skipped" in capsys.readouterr().err
    with pytest.raises(ValueError, match="legal move"):
        search_speed.seconds_to_depth(1, [mated], 3, 16)


def test_the_engine_option_replaces_the_default_binary(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(uci, "ENGINE", uci.ENGINE)  # restored by monkeypatch afterwards
    monkeypatch.setattr(search_speed, "read_fens", lambda *a: ["8/8/8/8/8/8/8/K6k w - - 0 1"])
    monkeypatch.setattr(search_speed, "seconds_to_depth", lambda *a: seen.append(uci.ENGINE) or 0.0)
    monkeypatch.setattr(sys, "argv", ["x", "--engine", str(tmp_path / "mine"), "--threads", "1"])
    search_speed.main()
    assert seen == [tmp_path / "mine"]
