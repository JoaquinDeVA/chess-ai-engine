"""The AI players of the game page: the engine behind the :class:`Bot` interface."""

from typing import Dict, Optional, Protocol

import chess

from chess_engine.gui.settings import NO_CLOCK_MOVE_TIME, AISettings
from chess_engine.uci import BOOK, TABLEBASE, UciEngine


def _ms(seconds: float) -> int:
    return max(0, round(seconds * 1000))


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

    def kill(self) -> None:
        """Release the player at once, even if it is in the middle of a search."""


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

    def kill(self) -> None:
        """Kill the engine process: its search ends with an :class:`EngineError`."""
        self.engine.kill()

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
