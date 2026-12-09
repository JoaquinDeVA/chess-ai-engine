"""Tests of src/chess_lab/measure/book_exits.py with tiny books and logs."""

import chess

from chess_lab.datasets.book import position_key
from chess_lab.measure import book_exits


def book_of(*lines):
    """Book holding every position along the given lines, with the line's next move."""
    book = {}
    for line in lines:
        board = chess.Board()
        for uci in line:
            book.setdefault(position_key(board), uci)
            board.push_uci(uci)
    return book


def test_read_games_keeps_only_the_longest_command_of_each_game():
    log = [
        "x << position startpos moves e2e4",
        "x << position startpos moves e2e4 e7e5 g1f3",
        "noise",
        "x << position startpos moves d2d4",
        "x << position startpos moves d2d4 d7d5 c2c4",
    ]
    assert book_exits.read_games(log) == [["e2e4", "e7e5", "g1f3"], ["d2d4", "d7d5", "c2c4"]]


def test_the_opponent_leaves_when_its_answer_is_out_of_the_book():
    book = book_of(["e2e4", "e7e5", "g1f3", "b8c6"])
    # Lista par: el motor juega con blancas.
    moves = ["e2e4", "c7c5", "g1f3", "d7d6"]
    assert book_exits.book_exit(book, moves) == (2, "opponent")


def test_the_line_ends_when_the_position_before_the_answer_is_not_in_the_book():
    book = book_of(["e2e4"])
    moves = ["e2e4", "e7e5", "g1f3", "b8c6"]
    assert book_exits.book_exit(book, moves) == (2, "line")


def test_summary_counts_reasons_and_median():
    book = book_of(["e2e4", "e7e5", "g1f3", "b8c6"])
    games = [["e2e4", "c7c5"], ["e2e4", "e7e5", "g1f3", "b8c6", "f1b5", "a7a6"]]
    result = book_exits.summary(book, games)
    assert result["games"] == 2
    assert result["reasons"] == {"opponent": 1, "line": 1}
    assert result["median"] == 3


def test_read_games_keeps_an_empty_position_and_identical_consecutive_games():
    # a bare ``position startpos`` followed by ``moves e2e4`` is the same game, not an empty one
    log = [
        "x << position startpos",
        "x << position startpos",
        "x << position startpos moves e2e4",
        "x << position startpos moves e2e4",
        "x << position startpos",
    ]
    assert book_exits.read_games(log) == [[], ["e2e4"], ["e2e4"], []]


def test_summary_discards_games_with_an_illegal_move():
    book = book_of(["e2e4", "e7e5"])
    result = book_exits.summary(book, [["e2e4", "e2e4"], ["zzzz"], ["e2e4", "c7c5"]])
    assert (result["games"], result["discarded"]) == (1, 2)


def test_rotated_logs_are_read_by_modification_time(tmp_path, monkeypatch):
    import os

    book_path = tmp_path / "book.json"
    book_path.write_text("{}", encoding="utf-8")
    old, new = tmp_path / "bot.log.1", tmp_path / "bot.log"
    old.write_text("<< position startpos moves e2e4\n", encoding="utf-8")
    new.write_text("<< position startpos moves e2e4 e7e5\n", encoding="utf-8")
    os.utime(old, (1, 1))
    seen = []
    monkeypatch.setattr(book_exits, "read_games", lambda lines: seen.extend(lines) or [])
    # Alfabéticamente ``bot.log`` iría primero; por mtime va antes el rotado.
    book_exits.main(["--book", str(book_path), "--log", str(new), str(old)])
    assert [line.split("moves ")[1] for line in seen] == ["e2e4", "e2e4 e7e5"]
