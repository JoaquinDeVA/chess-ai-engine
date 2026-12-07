"""Client of the UCI engine (``rust/target/release/uci``): the AI players of the game page."""

import subprocess
import threading
from pathlib import Path
from typing import Optional

import chess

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


class UciEngine:
    """One engine process, driven in UCI; a game keeps its table between moves.

    One thread at a time reads its output (the constructor, :meth:`new_game` and :meth:`bestmove`
    wait for answers); the only call that may come from another thread while :meth:`bestmove`
    waits is :meth:`stop`.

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
        #: The last ``info string`` the engine printed: why it has no move, if it has none.
        self._note = ""
        self._process = subprocess.Popen(
            [str(ENGINE)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        try:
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
        except BaseException:
            # A process that never greeted must not be left running.
            self.close()
            raise

    def new_game(self) -> None:
        """Forget what the previous game left in the table."""
        self._send("ucinewgame")
        self._send("isready")
        self._wait_for("readyok")

    def bestmove(self, board: chess.Board, limits: str) -> Optional[chess.Move]:
        """Search the position the board shows.

        :param board: Position; its move stack is the game so far.
        :param limits: The arguments of ``go`` (depth, movetime or clock).
        :return: The move, or None if the position has no legal move.
        :raises EngineError: If the engine stopped, or refused the search (its reason is the text).
        """
        command = f"position fen {board.root().fen()}"
        if board.move_stack:
            command += " moves " + " ".join(move.uci() for move in board.move_stack)
        self._send(command)
        self._send(f"go {limits}")
        answer = self._wait_for("bestmove").split()
        if len(answer) < 2:
            raise EngineError("the engine answered bestmove without a move")
        if answer[1] == "0000":
            # `bestmove 0000` is also what the engine says when it could not search.
            if self._note and any(board.legal_moves):
                raise EngineError(self._note)
            return None
        try:
            return chess.Move.from_uci(answer[1])
        except ValueError as error:
            raise EngineError(
                f"the engine answered a move that is not UCI: {answer[1]!r}"
            ) from error

    def stop(self) -> None:
        """Cut the search in progress, from another thread than the one waiting for its move."""
        self._send("stop")

    def close(self) -> None:
        """Let the engine exit: closing its input makes it finish and quit (killed if it hangs)."""
        try:
            self._process.stdin.close()
        except OSError:
            pass  # already broken: the process is waited for and killed below
        try:
            self._process.wait(CLOSE_TIMEOUT)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()

    def kill(self) -> None:
        """Kill the process at once: for an engine that does not answer ``stop``."""
        self._process.kill()
        self.close()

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
        self._note = ""
        for line in self._process.stdout:
            if line.startswith(word):
                return line
            if line.startswith("info string "):
                self._note = line[len("info string ") :].strip()
        raise EngineError(f"the engine stopped before answering {word!r}")
