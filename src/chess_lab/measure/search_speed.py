"""Time of the Rust engine to a fixed depth with 1, 2, 4... search threads.

``python -m chess_lab.measure.search_speed --threads 1,2,4,6``: for each thread count it runs
``go depth N`` on the first positions of the opening file and prints the mean seconds per position.
Run it on an otherwise idle machine; the numbers of a busy one mean nothing.
"""

import argparse
import statistics
import sys
import time
from pathlib import Path

import chess

from chess_engine import uci
from chess_engine.paths import ROOT
from chess_engine.uci import ENGINE, UciEngine
from chess_lab.datasets.book import fen_key

POSITIONS = ROOT / "data" / "openings" / "openings.epd"


def seconds_to_depth(threads: int, fens: list[str], depth: int, hash_mb: int) -> float:
    """Mean seconds the engine takes to finish depth ``depth`` on each position.

    :param threads: Value of the ``Threads`` option.
    :param fens: Positions to search.
    :param depth: Depth of every search.
    :param hash_mb: Value of the ``Hash`` option.
    :return: Mean wall-clock seconds per position.
    :raises ValueError: If no position has a legal move to search.
    """
    times = []
    with UciEngine(threads, hash_mb=hash_mb) as engine:
        for fen in fens:
            engine.new_game()
            board = chess.Board(fen)
            start = time.perf_counter()
            move = engine.bestmove(board, f"depth {depth}")
            elapsed = time.perf_counter() - start
            if move is None:
                print(f"skipped (no legal move): {fen}", file=sys.stderr)
                continue
            times.append(elapsed)
    if not times:
        raise ValueError("no position had a legal move to search")
    return statistics.fmean(times)


def read_fens(path: Path, limit: int) -> list[str]:
    """First ``limit`` positions of an EPD file, skipping blank lines and ``#`` comments."""
    lines = [line.strip() for line in Path(path).read_text().splitlines()]
    lines = [line for line in lines if line and not line.startswith("#")]
    return [fen_key(line) + " 0 1" for line in lines[:limit]]


def main() -> None:
    """Print the table of mean seconds to depth for each thread count."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", default="1,2,4,6", help="thread counts, comma separated")
    parser.add_argument("--positions", type=int, default=60)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--hash", type=int, default=256, help="megabytes of the shared table")
    parser.add_argument("--engine", type=Path, default=ENGINE, help="UCI binary to time")
    args = parser.parse_args()
    uci.ENGINE = args.engine  # UciEngine launches the module-level path
    fens = read_fens(POSITIONS, args.positions)
    print("| threads | seconds to depth", args.depth, "|")
    print("|---|---|")
    for threads in (int(t) for t in args.threads.split(",")):
        print(f"| {threads} | {seconds_to_depth(threads, fens, args.depth, args.hash):.3f} |")


if __name__ == "__main__":
    main()
