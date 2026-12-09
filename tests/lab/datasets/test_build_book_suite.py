"""Tests of src/chess_lab/datasets/build_book_suite.py with tiny books."""

import chess

from chess_lab.datasets.book import position_key
from chess_lab.datasets.build_book_suite import suite


def keys(*lines):
    """Book holding every position along the lines (the move stored does not matter here)."""
    book = {}
    for line in lines:
        board = chess.Board()
        book[position_key(board)] = line[0]
        for uci in line:
            board.push_uci(uci)
            book[position_key(board)] = uci
    return book


def test_only_positions_held_by_every_book_at_the_given_ply():
    old = keys(["e2e4", "e7e5"], ["d2d4", "d7d5"])
    new = keys(["e2e4", "e7e5"], ["e2e4", "c7c5"])
    fens = suite([old, new], plies=2)
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    assert fens == [board.fen()]


def test_no_positions_if_a_book_lacks_the_start():
    assert suite([{}], plies=2) == []


def run_main(monkeypatch, tmp_path, fens):
    from chess_lab.datasets import build_book_suite

    monkeypatch.setattr(build_book_suite, "load_book", lambda path: {})
    monkeypatch.setattr(build_book_suite, "suite", lambda books, plies: fens)
    out = tmp_path / "out" / "suite.epd"
    code = build_book_suite.main(["--book", "a.json", "--out", str(out)])
    return code, out


def test_main_writes_each_position_once(monkeypatch, tmp_path):
    fen = chess.STARTING_FEN
    code, out = run_main(monkeypatch, tmp_path, [fen, fen.replace(" 0 1", " 3 7")])
    assert code == 0
    assert out.read_text().splitlines() == [fen]
    assert [p.name for p in out.parent.iterdir()] == ["suite.epd"]


def test_main_fails_and_writes_nothing_if_the_suite_is_empty(monkeypatch, tmp_path):
    code, out = run_main(monkeypatch, tmp_path, [])
    assert code != 0
    assert not out.exists()
