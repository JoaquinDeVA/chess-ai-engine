#!/usr/bin/env python3
"""Label positions of engine games with Stockfish, as raw shards.

The Lichess data holds positions people reached; the engine evaluates the positions its own search
reaches. This draws them from the fixed-node screening games of the round robin (fastchess PGN
files, which start from ``openings.epd`` and use no opening book): up to ``--per-game`` positions
per game, chosen at random among those reached after the starting position, skipping finished
positions and repeats. Stockfish scores each one at a fixed node count from White's point of view.

The output is a folder of ``part-NNNNN.parquet`` shards with the schema of the Lichess export
(:data:`~.raw_shards.RAW_SCHEMA`, four-field FEN), written one at a time: a run that is cut resumes
at the first shard it had not written. ``build_sidecars`` and ``measure.evaluate --games`` read it.

    python -m chess_lab.datasets.build_game_positions --engine /usr/games/stockfish --jobs 6
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import chess
import chess.engine
import chess.pgn
import numpy as np

from chess_engine.paths import ROOT
from chess_lab.datasets.book import fen_key
from chess_lab.datasets.raw_shards import (
    ROW_GROUP_SIZE,
    WHITE,
    list_shards,
    read_metadata,
    shard_path,
    write_shard,
)
from chess_lab.datasets.sidecar import sample_hash
from chess_lab.datasets.stockfish import cp_mate, label_parallel

#: Default PGN files: the fixed-node screenings fetched from the node.
GAMES = ROOT / "data" / "results" / "roundrobin"
GAMES_GLOB = "nodes_*/match.pgn"
#: Default output folder.
OUT = ROOT / "data" / "results" / "game_positions"
#: Seed of the choice of positions within each game.
SEED = 0
#: Positions per shard: what a cut run can lose.
SHARD_ROWS = ROW_GROUP_SIZE


def game_positions(pgn: Path, per_game: int, rng: np.random.Generator) -> List[str]:
    """Up to ``per_game`` unfinished positions of every game of a PGN file, as FENs.

    :param pgn: PGN file.
    :param per_game: Maximum positions taken from one game.
    :param rng: Random generator of the choice within each game.
    :return: The FENs, game after game.
    """
    fens: List[str] = []
    with open(pgn, encoding="utf-8") as handle:
        while (game := chess.pgn.read_game(handle)) is not None:
            board = game.board()
            reached = []
            for move in game.mainline_moves():
                board.push(move)
                if not board.is_game_over():
                    reached.append(board.fen())
            if reached:
                take = min(per_game, len(reached))
                fens.extend(
                    reached[i] for i in sorted(rng.choice(len(reached), take, replace=False))
                )
    return fens


def unique(fens: Iterable[str]) -> List[str]:
    """The FENs in their first order, each once (counters ignored: same position, same score).

    :param fens: FENs.
    :return: The first FEN of every position.
    """
    seen, kept = set(), []
    for fen in fens:
        key = fen_key(fen)
        if key not in seen:
            seen.add(key)
            kept.append(fen)
    return kept


def label_position(engine: chess.engine.SimpleEngine, fen: str, nodes: int) -> Dict[str, Any]:
    """Stockfish score and best move of a position, as a raw record.

    :param engine: Open UCI engine.
    :param fen: Position to analyse (four fields are enough).
    :param nodes: Node limit.
    :return: A record of :data:`~.raw_shards.RAW_SCHEMA`, from White's point of view; ``cp`` is
        None on a mate score and ``mate`` is None otherwise (positive when White mates);
        ``best_move`` is None when the engine gives no line.
    """
    # A new ``game`` per position makes the engine forget the previous one: the score does not
    # depend on how the positions were shared between processes.
    info = engine.analyse(chess.Board(fen), chess.engine.Limit(nodes=nodes), game=fen)
    cp, mate = cp_mate(info["score"].white())
    pv = info.get("pv")
    return {
        "fen": fen,
        "cp": None if np.isnan(cp) else int(cp),
        "mate": None if np.isnan(mate) else int(mate),
        "depth": info.get("depth", 0),
        "knodes": info.get("nodes", 0) // 1000,
        "best_move": pv[0].uci() if pv else None,
        "n_evals": 1,
        "n_pvs": 1,
    }


def write_shards(engine: str, nodes: int, fens: List[str], jobs: int, out: Path) -> None:
    """Label the positions shard by shard, skipping the shards already written.

    :param engine: Path of the engine binary.
    :param nodes: Node limit per position.
    :param fens: Positions, in the order they are stored.
    :param jobs: Engine processes.
    :param out: Output folder.
    :raises SystemExit: If the folder holds shards of other positions or another node limit.
    """
    out.mkdir(parents=True, exist_ok=True)
    metadata = {"perspective": WHITE, "nodes": nodes, "positions": sample_hash(fens)}
    for path in list_shards(out):
        if read_metadata(path) != metadata:
            raise SystemExit(f"{path} holds other positions or another node limit: use a new --out")
    for index, start in enumerate(range(0, len(fens), SHARD_ROWS)):
        path = shard_path(out, index)
        if path.exists():
            continue
        chunk = fens[start : start + SHARD_ROWS]
        labels = dict(label_parallel(engine, nodes, chunk, jobs, label_position))
        write_shard(path, [labels[fen] for fen in chunk], metadata)
        print(f"{path.name}: {start + len(chunk)}/{len(fens)} positions", flush=True)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Command-line options.

    :param argv: Arguments; None reads ``sys.argv``.
    :return: The parsed options.
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--engine", required=True, help="path of a UCI engine (Stockfish)")
    parser.add_argument("--nodes", type=int, default=200_000, help="Stockfish nodes per position")
    parser.add_argument("--per-game", type=int, default=4, help="maximum positions per game")
    parser.add_argument("--jobs", type=int, default=4, help="engine processes")
    parser.add_argument(
        "--pgn", type=Path, nargs="*", help=f"PGN files (default: {GAMES}/{GAMES_GLOB})"
    )
    parser.add_argument("--limit", type=int, help="label only the first N positions (dry run)")
    parser.add_argument(
        "--out", type=Path, help=f"output folder (default: {OUT}; required with --limit)"
    )
    args = parser.parse_args(argv)
    if args.limit and args.out is None:
        parser.error(
            "--limit needs an explicit --out, so a dry run does not fill the default folder"
        )
    if args.out is None:
        args.out = OUT
    return args


def main(argv: Optional[List[str]] = None) -> int:
    """Draw the positions and label them into shards.

    :param argv: Arguments; None reads ``sys.argv``.
    :return: Exit code.
    """
    args = parse_args(argv)
    pgns = args.pgn or sorted(GAMES.glob(GAMES_GLOB))
    if not pgns:
        print(f"no PGN files found in {GAMES}/{GAMES_GLOB}", file=sys.stderr)
        return 1
    rng = np.random.default_rng(SEED)
    fens = unique(fen for pgn in pgns for fen in game_positions(pgn, args.per_game, rng))
    fens = [fen_key(fen) for fen in (fens[: args.limit] if args.limit else fens)]
    write_shards(args.engine, args.nodes, fens, args.jobs, args.out)
    print(f"{len(pgns)} PGN files, {len(fens)} positions, {args.nodes} nodes -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
