#!/usr/bin/env python3
"""Build the opening suite of a book match: early positions that every book holds.

python -m chess_lab.datasets.build_book_suite --book data/knowledge/opening_book/opening_book.json \
    data/knowledge/opening_book/opening_book_deep.json --out data/openings/book_suite.epd

The usual suite (``build_openings``) holds random playouts that no book has, so an engine never
uses its book in those matches. This one walks every legal move from the start position for
``--plies`` half-moves, keeping the positions that all the given books hold, and writes those at
exactly ``--plies`` half-moves: each game starts inside both books and the engines follow them from
there. The positions are written in walk order (fastchess shuffles them with ``order=random``).
"""

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import chess

from chess_engine.paths import ROOT
from chess_lab.atomic import atomic_path
from chess_lab.datasets.book import fen_key, load_book, position_key


def suite(books: Sequence[Dict[str, str]], plies: int) -> List[str]:
    """Positions ``plies`` half-moves in, reached only through positions every book holds.

    :param books: ``{position key: uci}`` books.
    :param plies: Half-moves from the start position.
    :return: FENs (with move counters).
    """
    held = lambda board: all(position_key(board) in book for book in books)  # noqa: E731
    frontier = [chess.Board()] if held(chess.Board()) else []
    for _ in range(plies):
        seen, nxt = set(), []
        for board in frontier:
            for move in board.legal_moves:
                child = board.copy(stack=False)
                child.push(move)
                key = position_key(child)
                if key not in seen and held(child):
                    seen.add(key)
                    nxt.append(child)
        frontier = nxt
    return [board.fen() for board in frontier]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    :param argv: Arguments (default: ``sys.argv[1:]``).
    :return: Parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--book", type=Path, nargs="+", required=True, help="books (JSON)")
    parser.add_argument("--plies", type=int, default=4)
    parser.add_argument("--out", type=Path, default=ROOT / "data/openings/book_suite.epd")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Write the suite, each position once.

    :param argv: Arguments (default: ``sys.argv[1:]``).
    :return: Exit code; 1 (nothing written) if no position is held by every book.
    """
    args = parse_args(argv)
    books = [load_book(p) for p in args.book]
    fens, seen = [], set()
    for fen in suite(books, args.plies):
        if fen_key(fen) not in seen:
            seen.add(fen_key(fen))
            fens.append(fen)
    if not fens:
        print("no position held by every book: nothing written", file=sys.stderr)
        return 1
    with atomic_path(args.out) as tmp:
        tmp.write_text("".join(fen + "\n" for fen in fens), encoding="utf-8")
    print(f"{len(fens)} positions -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
