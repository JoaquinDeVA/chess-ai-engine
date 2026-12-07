"""The window: setup page and game page, and the entry point of the GUI."""

import sys
from typing import Optional

from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QWidget,
)

from chess_engine.gui import theme
from chess_engine.gui.game_window import GamePage
from chess_engine.gui.settings import MatchSetup
from chess_engine.gui.setup_dialog import SetupPage
from chess_engine.uci import EngineError


class MainWindow(QMainWindow):
    """Shows the setup page, and a game page while a game is on."""

    def __init__(self):
        """Create the window on the setup page."""
        super().__init__()
        self.setWindowTitle("ChessAIEngine")
        self.resize(1080, 720)
        self.stack = QStackedWidget()
        self.setCentralWidget(self.stack)
        self.setup_page = SetupPage()
        self.setup_page.start.connect(self.start_game)
        centred = QWidget()
        row = QHBoxLayout(centred)
        row.addStretch(1)
        row.addWidget(self.setup_page)
        row.addStretch(1)
        self.stack.addWidget(centred)
        self.centred = centred
        self.game: Optional[GamePage] = None

    def start_game(self, setup: MatchSetup, rematch: bool = False) -> None:
        """Replace any game with a new one.

        :param setup: Players, clock and position of the game.
        :param rematch: The same setup again: the engines of the last game play it, if they
            still serve; if not, new ones start.
        """
        bots = self.game.bots if rematch and self.game is not None else None
        if not self._drop_game(keep_bots=bots is not None):
            bots = None  # an engine that did not stop was killed
        try:
            self.game = self._new_page(setup, bots)
        except (OSError, EngineError) as error:  # no binary, or the engine does not start
            QMessageBox.warning(self, "Engine error", str(error))
            self.stack.setCurrentWidget(self.centred)
            return
        self.game.new_game.connect(self.show_setup)
        self.game.rematch.connect(lambda: self.start_game(setup, rematch=True))
        self.stack.addWidget(self.game)
        self.stack.setCurrentWidget(self.game)

    @staticmethod
    def _new_page(setup: MatchSetup, bots) -> GamePage:
        """The page of the game; engines that fail the new game are replaced by new ones."""
        try:
            return GamePage(setup, bots)
        except (OSError, EngineError):
            if bots is None:
                raise
            for bot in bots.values():
                bot.close()
            return GamePage(setup, None)

    def show_setup(self) -> None:
        """Go back to the player selection."""
        self._drop_game()
        self.stack.setCurrentWidget(self.centred)

    def _drop_game(self, keep_bots: bool = False) -> bool:
        """Close the game; whether its engines are still usable (True without a game)."""
        usable = True
        if self.game is not None:
            usable = self.game.close_game(keep_bots)
            self.stack.removeWidget(self.game)
            self.game.deleteLater()
            self.game = None
        return usable

    def closeEvent(self, event) -> None:  # noqa: N802
        """Wait for a running search before closing."""
        self._drop_game()
        super().closeEvent(event)


def main() -> int:
    """Open the window and run until it is closed.

    :return: Exit code.
    """
    app = QApplication.instance() or QApplication(sys.argv)
    app.setStyleSheet(theme.STYLESHEET)
    window = MainWindow()
    window.show()
    return app.exec()
