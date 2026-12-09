"""Tests of what the opening-book scripts share: keys, the book file and JSON lines."""

import json

import chess

from chess_lab.datasets.book import (
    append_jsonl,
    fen_key,
    load_book,
    mate_score,
    position_key,
    read_jsonl,
)
from chess_lab.datasets.check_opening_book import load_cache


def test_the_key_drops_the_clocks_so_a_transposition_hits_the_same_entry():
    board = chess.Board()
    assert (
        position_key(board)
        == fen_key(board.fen())
        == "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq -"
    )
    assert fen_key(board.fen()) == fen_key(" ".join(board.fen().split()[:4]))


def test_a_book_is_read_with_its_keys_reduced_to_four_fields(tmp_path):
    path = tmp_path / "book.json"
    path.write_text(json.dumps({chess.Board().fen(): "e2e4"}), encoding="utf-8")
    assert load_book(path) == {position_key(chess.Board()): "e2e4"}


def test_a_cut_last_line_is_skipped_and_a_missing_file_is_empty(tmp_path):
    path = tmp_path / "cache.jsonl"
    assert read_jsonl(path) == []
    with path.open("a", encoding="utf-8") as handle:
        append_jsonl(handle, {"key": "a", "answer": 1})
        handle.write('{"key": "b", "ans')  # a write cut by a Ctrl-C
    assert read_jsonl(path) == [{"key": "a", "answer": 1}]
    assert load_cache(path) == {"a": 1}


def test_a_line_cut_without_newline_does_not_swallow_the_next_record(tmp_path):
    path = tmp_path / "cache.jsonl"
    path.write_text('{"key": "a", "answer": 1}\n{"key": "b", "ans', encoding="utf-8")
    with path.open("a", encoding="utf-8") as handle:
        append_jsonl(handle, {"key": "c", "answer": 3})
    assert read_jsonl(path) == [{"key": "a", "answer": 1}, {"key": "c", "answer": 3}]


def test_append_jsonl_adds_no_blank_line_to_a_clean_or_new_file(tmp_path):
    path = tmp_path / "cache.jsonl"
    for key in "ab":
        with path.open("a", encoding="utf-8") as handle:
            append_jsonl(handle, {"key": key})
    assert path.read_text(encoding="utf-8") == '{"key": "a"}\n{"key": "b"}\n'


def test_mate_score_is_signed_by_who_is_mated_and_zero_is_a_loss():
    assert mate_score(3) == 100_000.0 - 3
    assert mate_score(-3) == -(100_000.0 - 3)
    assert mate_score(0) == -100_000.0
    assert list(mate_score([2.0, 0.0])) == [99_998.0, -100_000.0]
