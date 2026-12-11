#!/usr/bin/env python3
"""Move by move, how the Lichess bot used its clock: one table per game of its debug log.

python -m chess_lab.measure.game_log --log data/results/lichess/lichess-bot.log*

``clock`` is the bot's time before the move, ``own`` what the move took from it (from ``go`` or
``ponderhit`` to ``bestmove``) and ``pondered`` what was searched during the opponent's turn, all in
seconds. ``depth``, ``eval`` (pawns, for the engine) and ``stable`` (iterations in a row with the same
best move before the last one; 0: it has just changed) come from the last iteration. ``target``,
``stop`` and ``outvoted`` come from the engine's ``info string clock`` and are empty in older logs:
the seconds the search wanted, why it ended (``ponderhit``: played at once because it had pondered
enough) and whether the helper threads replaced the move of the main one.
"""

import argparse
import re
from datetime import datetime
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import chess

_GAME = re.compile(r"\+\+\+ (https://lichess\.org/\w+)")
_ENGINE = re.compile(r"^(\S+ \S+) chess\.engine .*?\(pid=(\d+)\)>: (<<|>>) (.*)$")
_ITERATION = re.compile(r"info depth (\d+) score (cp|mate) (-?\d+) .* pv (\S+)")
_COLUMNS = (
    "move",
    "played",
    "clock",
    "own",
    "pondered",
    "depth",
    "eval",
    "stable",
    "target",
    "stop",
    "outvoted",
)


def read_games(lines: Iterable[str]) -> Dict[str, List[Dict[str, object]]]:
    """Moves the engine played in each game of the log.

    The bot starts one engine process per game, after logging the game's address. A pondering search
    that gets ``stop`` instead of ``ponderhit`` played no move and is left out.

    :param lines: Lines of the bot's debug log, in order.
    :return: ``{game address: [row, ...]}``, a row per move with the columns of the table it has.
    """
    games: Dict[str, List[Dict[str, object]]] = {}
    address = "unknown game"
    positions: Dict[str, List[str]] = {}
    searches: Dict[str, dict] = {}
    for line in lines:
        if found := _GAME.search(line):
            address = found[1]
        if not (found := _ENGINE.match(line)):
            continue
        stamp, engine, direction, text = found.groups()
        at = datetime.strptime(stamp, "%Y-%m-%d %H:%M:%S,%f")
        words = text.split()
        search = searches.get(engine)
        if direction == "<<":
            if words[0] == "position":
                positions[engine] = words
            elif words[0] == "go":
                searches[engine] = {
                    "go": words,
                    "start": at,
                    "hit": None,
                    "iterations": [],
                    "extra": {},
                }
            elif words[0] == "ponderhit" and search:
                search["hit"] = at
        elif search is None:
            continue
        elif found := _ITERATION.match(text):
            depth, kind, score, first = found.groups()
            value = f"{int(score) / 100:+.2f}" if kind == "cp" else f"#{score}"
            search["iterations"].append((int(depth), value, first))
        elif text.startswith("info string clock "):
            fields = dict(zip(words[3::2], words[4::2], strict=True))
            search["extra"] = {name: fields[name] for name in ("target", "stop", "outvoted")}
        elif text in ("info string book", "info string tablebase"):
            search["extra"] = {"stop": words[2]}
        elif words[0] == "bestmove":
            del searches[engine]
            if "ponder" not in search["go"] or search["hit"]:
                games.setdefault(address, []).append(_row(positions[engine], search, words[1], at))
    return games


def _row(position: Sequence[str], search: dict, best: str, end: datetime) -> Dict[str, object]:
    """The row of a search that ended in ``best``, given the ``position`` command it searched."""
    moves = position.index("moves") if "moves" in position else len(position)
    board = chess.Board() if position[1] == "startpos" else chess.Board(" ".join(position[2:moves]))
    for uci in position[moves + 1 :]:
        board.push_uci(uci)
    go, hit = search["go"], search["hit"]
    own_clock = "wtime" if board.turn == chess.WHITE else "btime"
    row: Dict[str, object] = {
        "move": board.fullmove_number,
        "played": board.san(chess.Move.from_uci(best)),
        "own": (end - (hit or search["start"])).total_seconds(),
        "pondered": (hit - search["start"]).total_seconds() if hit else 0.0,
        **search["extra"],
    }
    if own_clock in go:
        row["clock"] = int(go[go.index(own_clock) + 1]) / 1000
    if iterations := search["iterations"]:
        depth, value, first = iterations[-1]
        stable = 0
        for *_, earlier in reversed(iterations[:-1]):
            if earlier != first:
                break
            stable += 1
        row.update(depth=depth, eval=value, stable=stable)
    return row


def table(rows: Sequence[Dict[str, object]]) -> str:
    """The rows of one game as aligned text, ``-`` where a row lacks a column."""
    cells = [list(_COLUMNS)]
    for row in rows:
        values = (row.get(name, "-") for name in _COLUMNS)
        cells.append(
            [f"{value:.1f}" if isinstance(value, float) else str(value) for value in values]
        )
    return "\n".join("".join(f"{cell:>10}" for cell in line) for line in cells)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the table of every game in the logs."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--log", type=Path, nargs="+", required=True, help="debug logs of the bot")
    args = parser.parse_args(argv)
    lines: List[str] = []
    # Rotated logs in the order they were written, not the alphabetical one.
    for path in sorted(args.log, key=lambda log: log.stat().st_mtime):
        lines += path.read_text(encoding="utf-8", errors="replace").splitlines()
    for address, rows in read_games(lines).items():
        print(f"{address}\n{table(rows)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
