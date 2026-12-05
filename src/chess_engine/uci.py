"""Client of the UCI engine (``rust/target/release/uci``): the AI players of the game page."""

import subprocess
from pathlib import Path
from typing import Dict, Optional

import chess

from chess_engine.paths import ROOT

#: The engine binary, built with ``cargo build --release --bin uci`` in ``rust/``.
ENGINE = ROOT / "rust" / "target" / "release" / "uci"
#: The opening book and the endgame tablebases shipped with the project.
BOOK = ROOT / "data" / "knowledge" / "opening_book" / "opening_book.json"
TABLEBASE = ROOT / "data" / "knowledge" / "endgame_tablebase"
#: Seconds per move when there is no clock and no fixed time.
NO_CLOCK_MOVE_TIME = 3.0


def _ms(seconds: float) -> int:
    return max(0, round(seconds * 1000))


class UciEngine:
    """One engine process, driven in UCI; a game keeps its table between moves.

    :param threads: Threads that search.
    :param book: Opening book the engine follows, or None for none.
    :param tablebase: Folder of the endgame tablebases the engine plays, or None for none.
    :param hash_mb: Megabytes of the transposition table, or None for the engine's default.
    """

    def __init__(
        self,
        threads: int,
        book: Optional[Path] = None,
        tablebase: Optional[Path] = None,
        hash_mb: Optional[int] = None,
    ):
        if not ENGINE.exists():
            raise FileNotFoundError(
                f"{ENGINE} is missing: build it with `cargo build --release --bin uci` in rust/"
            )
        self._process = subprocess.Popen(
            [str(ENGINE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        self._send("uci")
        self._wait_for("uciok")
        self._send(f"setoption name Threads value {threads}")
        if hash_mb is not None:
            self._send(f"setoption name Hash value {hash_mb}")
        if book is not None:
            self._send(f"setoption name Book value {book}")
        if tablebase is not None:
            self._send(f"setoption name Tablebase value {tablebase}")
        self._send("isready")
        self._wait_for("readyok")

    def new_game(self) -> None:
        """Forget what the previous game left in the table."""
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def bestmove(self, board: chess.Board, limits: str) -> Optional[chess.Move]:
        """Search the position the board shows.

        :param board: Position; its move stack is the game so far.
        :param limits: The arguments of ``go`` (depth, movetime or clock).
        :return: The move, or None if the engine found none.
        """
        command = f"position fen {board.root().fen()}"
        if board.move_stack:
            command += " moves " + " ".join(move.uci() for move in board.move_stack)
        self._send(command)
        self._send(f"go {limits}")
        uci = self._wait_for("bestmove").split()[1]
        return None if uci == "0000" else chess.Move.from_uci(uci)

    def stop(self) -> None:
        """Cut the search in progress, from another thread than the one waiting for its move."""
        self._send("stop")

    def close(self) -> None:
        """Let the engine exit: closing its input makes it finish and quit."""
        self._process.stdin.close()
        self._process.wait()

    def _send(self, line: str) -> None:
        self._process.stdin.write(line + "\n")
        self._process.stdin.flush()

    def _wait_for(self, word: str) -> str:
        for line in self._process.stdout:
            if line.startswith(word):
                return line
        raise RuntimeError(f"the engine stopped before answering {word!r}")


class UciBot:
    """An AI player: the engine, with the opening book and the tablebases it consults first.

    :param settings: How the AI thinks (an :class:`~chess_engine.gui.settings.AISettings`).
    """

    def __init__(self, settings):
        self.settings = settings
        self.engine = UciEngine(
            settings.threads,
            book=BOOK if settings.opening_book and BOOK.exists() else None,
            tablebase=TABLEBASE if settings.tablebase and TABLEBASE.exists() else None,
        )

    def on_game_start(self) -> None:
        """Start a game: the engine forgets the last one and follows the book again."""
        self.engine.new_game()

    def get_move(
        self,
        board: chess.Board,
        clocks: Optional[Dict[chess.Color, float]],
        increment: float,
    ) -> Optional[chess.Move]:
        """The move for the position.

        :param board: Current position.
        :param clocks: Seconds left for each colour, or None without a clock.
        :param increment: Seconds added after each move.
        :return: The move, or None if the engine found none.
        """
        return self.engine.bestmove(board, self._limits(clocks, increment))

    def stop(self) -> None:
        """Cut the search in progress."""
        self.engine.stop()

    def close(self) -> None:
        """Stop the engine process."""
        self.engine.close()

    def _limits(self, clocks: Optional[Dict[chess.Color, float]], increment: float) -> str:
        parts = []
        if self.settings.max_depth is not None:
            parts.append(f"depth {self.settings.max_depth}")
        if self.settings.move_time is not None:
            parts.append(f"movetime {_ms(self.settings.move_time)}")
        elif clocks is not None:
            white, black = clocks[chess.WHITE], clocks[chess.BLACK]
            parts.append(
                f"wtime {_ms(white)} btime {_ms(black)} winc {_ms(increment)} binc {_ms(increment)}"
            )
        else:
            parts.append(f"movetime {_ms(NO_CLOCK_MOVE_TIME)}")
        return " ".join(parts)
