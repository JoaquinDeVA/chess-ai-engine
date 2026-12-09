"""Tests of src/chess_lab/datasets/check_opening_book.py with a fake engine (no network)."""

import importlib
import io
import json
import urllib.error

import chess
import pytest

START = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"


@pytest.fixture(scope="module")
def script():
    return importlib.import_module("chess_lab.datasets.check_opening_book")


def engine(pvs):
    return lambda fen, lines: {"pvs": pvs}


def test_a_move_among_the_best_lines_loses_the_difference(script):
    fetch = engine([{"moves": "e2e4 e7e5", "cp": 30}, {"moves": "d2d4 d7d5", "cp": 20}])
    assert script.judge_entry(START, "d2d4", fetch) == ("ok", 10.0)


def test_a_move_outside_the_lines_is_judged_by_its_child_position(script):
    def fetch(fen, lines):
        if fen.startswith("rnbqkbnr/pppppppp/8/8/8/7P"):  # after h2h3, Black to move
            return {"pvs": [{"moves": "e7e5", "cp": 10}]}  # Black +10, so White -10
        return {"pvs": [{"moves": "e2e4", "cp": 30}]}

    assert script.judge_entry(START, "h2h3", fetch) == ("ok", 40.0)


def test_an_illegal_move_and_an_unknown_position_are_reported_apart(script):
    assert script.judge_entry(START, "e2e5", engine([]))[0] == "illegal"
    assert script.judge_entry(START, "e2e4", lambda fen, lines: None)[0] == "missing"


def test_a_mate_counts_as_a_huge_score(script):
    assert script.line_score({"mate": 3}) > 90_000
    assert script.line_score({"mate": -3}) < -90_000


def test_sampling_is_reproducible_and_check_book_collects_failures(script):
    book = {}
    for first in list(chess.Board().legal_moves)[:10]:
        board = chess.Board()
        board.push(first)
        book[" ".join(board.fen().split()[:4])] = next(iter(board.legal_moves)).uci()
    assert script.sample_entries(book, 0.3, 1) == script.sample_entries(book, 0.3, 1)
    assert len(script.sample_entries(book, 0.3, 1)) == 3
    book_move = {"moves": "zzzz", "cp": 100}

    def fetch(fen, lines):
        played = next(iter(chess.Board(fen).legal_moves)).uci()
        return {"pvs": [book_move, {"moves": played, "cp": 0}]}

    result = script.check_book(book, 0.5, 1, 50.0, fetch)
    assert (result["sampled"], result["judged"], len(result["failed"])) == (5, 5, 5)
    assert result["mean_loss"] == 100.0


def test_a_mate_in_zero_is_a_loss_like_in_the_book_builder(script):
    assert script.line_score({"mate": 0}) == -100_000.0


def test_a_line_with_empty_moves_is_ignored(script):
    fetch = engine([{"moves": "", "cp": 500}, {"moves": "e2e4", "cp": 30}])
    assert script.judge_entry(START, "e2e4", fetch) == ("ok", 0.0)
    assert script.judge_entry(START, "e2e4", engine([{"moves": "", "cp": 5}]))[0] == "missing"


@pytest.mark.parametrize(
    "error", [urllib.error.URLError("down"), TimeoutError("slow")], ids=["URLError", "TimeoutError"]
)
def test_network_errors_are_retried_and_not_raised(script, monkeypatch, error):
    calls = []

    class Response(io.StringIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def urlopen(url, timeout):
        calls.append(url)
        if len(calls) == 1:
            raise error
        return Response(json.dumps({"pvs": []}))

    monkeypatch.setattr(script.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(script.time, "sleep", lambda seconds: None)
    assert script.fetch_cloud_eval(START, 1) == {"pvs": []}
    assert len(calls) == 2


def test_prune_removes_entries_whose_book_key_has_six_fields(script, tmp_path):
    start = chess.Board()
    other = chess.Board()
    other.push_uci("e2e4")
    book = {start.fen(): "zzzz", other.fen(): "e7e5"}  # keys with six fields
    path = tmp_path / "book.json"
    out = tmp_path / "pruned.json"
    args = script.parse_args(
        [str(path), "--prune", "--out", str(out), "--report", str(tmp_path / "report.md")]
    )
    result = {
        "sampled": 1,
        "judged": 1,
        "missing": 0,
        "illegal": 0,
        "failed": [(script.fen_key(start.fen()), "zzzz", 100.0)],  # the check reports four fields
        "mean_loss": 100.0,
    }
    assert script.write_report(args, book, result) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == {other.fen(): "e7e5"}
