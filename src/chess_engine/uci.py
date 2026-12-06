"""Client of the UCI engine (``rust/target/release/uci``): the AI players of the game page."""

import subprocess
import threading
from pathlib import Path
from typing import Dict, Optional, Protocol

import chess

from chess_engine.gui.settings import NO_CLOCK_MOVE_TIME, AISettings
from chess_engine.paths import ROOT

#: The engine binary, built with ``cargo build --release --bin uci`` in ``rust/``.
ENGINE = ROOT / "rust" / "target" / "release" / "uci"
#: The opening book and the endgame tablebases shipped with the project.
BOOK = ROOT / "data" / "knowledge" / "opening_book" / "opening_book.json"
TABLEBASE = ROOT / "data" / "knowledge" / "endgame_tablebase"
#: Seconds the engine gets to exit by itself before it is killed.
CLOSE_TIMEOUT = 5.0


class EngineError(RuntimeError):
    """The engine process stopped or answered something that is not UCI."""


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
        self._write_lock = threading.Lock()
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
        answer = self._wait_for("bestmove").split()
        if len(answer) < 2:
            raise EngineError("the engine answered bestmove without a move")
        return None if answer[1] == "0000" else chess.Move.from_uci(answer[1])

    def stop(self) -> None:
        """Cut the search in progress, from another thread than the one waiting for its move."""
        self._send("stop")

    def close(self) -> None:
        """Let the engine exit: closing its input makes it finish and quit (killed if it hangs)."""
        self._process.stdin.close()
        try:
            self._process.wait(CLOSE_TIMEOUT)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def __enter__(self) -> "UciEngine":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def _send(self, line: str) -> None:
        # ``stop`` comes from the thread of the window while another one is writing its search.
        with self._write_lock:
            try:
                self._process.stdin.write(line + "\n")
                self._process.stdin.flush()
            except (BrokenPipeError, ValueError) as error:
                raise EngineError("the engine is not running") from error

    def _wait_for(self, word: str) -> str:
        for line in self._process.stdout:
            if line.startswith(word):
                return line
        raise EngineError(f"the engine stopped before answering {word!r}")


class Bot(Protocol):
    """What the game page asks of an AI player: :class:`UciBot`, or a stand-in in the tests."""

    def on_game_start(self) -> None:
        """Start a game."""

    def get_move(
        self,
        board: chess.Board,
        clocks: Optional[Dict[chess.Color, float]],
        increment: float,
    ) -> Optional[chess.Move]:
        """The move for the position, or None if there is none."""

    def stop(self) -> None:
        """Cut the search in progress."""

    def close(self) -> None:
        """Release the player."""


class UciBot:
    """An AI player: the engine, with the opening book and the tablebases it consults first.

    :param settings: How the AI thinks (an :class:`~chess_engine.gui.settings.AISettings`).
    """

    def __init__(self, settings: AISettings):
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
