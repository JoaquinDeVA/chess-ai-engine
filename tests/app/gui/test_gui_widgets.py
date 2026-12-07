"""Widgets of the GUI, drawn offscreen (skipped when PySide6 is not installed)."""

import os
import threading

import chess
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from PySide6.QtCore import QEvent, QPointF, Qt  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from chess_engine.gui.board_widget import BoardWidget, format_clock  # noqa: E402
from chess_engine.gui.game_window import GamePage  # noqa: E402
from chess_engine.gui.settings import AISettings, MatchSetup, PlayerSetup  # noqa: E402
from chess_engine.uci import EngineError  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


class FakeBot:
    """An AI that plays the first legal move (or fails), without an engine process."""

    def __init__(self, error: bool = False):
        self.error = error

    def on_game_start(self) -> None:
        pass

    def get_move(self, board, clocks, increment):
        if self.error:
            raise EngineError("the engine stopped before answering 'bestmove'")
        return next(iter(board.legal_moves))

    def stop(self) -> None:
        pass

    def close(self) -> None:
        pass

    def kill(self) -> None:
        pass


class BlockingBot(FakeBot):
    """An AI that searches until it is stopped (or killed); one that ignores ``stop`` hangs."""

    def __init__(self, obeys_stop: bool = True):
        self.obeys_stop = obeys_stop
        self.searching, self.release = threading.Event(), threading.Event()
        self.stops = self.closes = self.kills = 0

    def get_move(self, board, clocks, increment):
        self.searching.set()
        if not self.release.wait(10):
            raise EngineError("never released")
        return next(iter(board.legal_moves))

    def stop(self) -> None:
        self.stops += 1
        if self.obeys_stop:
            self.release.set()

    def close(self) -> None:
        self.closes += 1

    def kill(self) -> None:
        self.kills += 1
        self.release.set()


class FlakyBot(FakeBot):
    """An AI whose engine died: it cannot start another game."""

    def __init__(self):
        self.games = self.closes = 0

    def on_game_start(self) -> None:
        self.games += 1
        if self.games > 1:
            raise EngineError("the engine is not running")

    def close(self) -> None:
        self.closes += 1


def wait_until(condition, milliseconds: int) -> None:
    """Run the event loop until ``condition()`` holds (the answer of a bot comes by signal)."""
    for _ in range(milliseconds // 10):
        if condition():
            return
        QTest.qWait(10)


def discard(window) -> None:
    """Delete a window now: one left to the garbage collector dies in the middle of a later test."""
    window.deleteLater()
    QApplication.sendPostedEvents(None, QEvent.DeferredDelete)


def ai_setup(**kwargs) -> MatchSetup:
    return MatchSetup(white=PlayerSetup(), black=PlayerSetup(AISettings()), base=None, **kwargs)


def click(widget: BoardWidget, square: chess.Square) -> None:
    rect = widget._rect(square)
    QTest.mouseClick(widget, Qt.LeftButton, pos=rect.center().toPoint())


def test_format_clock():
    assert format_clock(125) == "2:05"
    assert format_clock(3725) == "1:02:05"
    assert format_clock(7.34) == "0:07.3"
    assert format_clock(-1) == "0:00.0"


def test_board_click_to_move(app):
    model_board = chess.Board()
    board = BoardWidget(lambda sq: [m for m in model_board.legal_moves if m.from_square == sq])
    board.resize(400, 400)
    board.set_board(model_board, None)
    board.set_movable(chess.WHITE)
    got = []
    board.move_requested.connect(got.append)
    click(board, chess.E2)
    click(board, chess.E4)
    assert got == [chess.Move.from_uci("e2e4")]


def test_board_ignores_other_colour_and_orientation(app):
    model_board = chess.Board()
    board = BoardWidget(lambda sq: [m for m in model_board.legal_moves if m.from_square == sq])
    board.resize(400, 400)
    board.set_board(model_board, None)
    board.set_movable(chess.WHITE)
    got = []
    board.move_requested.connect(got.append)
    click(board, chess.E7)
    click(board, chess.E5)
    assert got == []
    board.set_orientation(chess.BLACK)
    assert board._square_at(QPointF(5, 5)) == chess.H1
    board.grab()  # paints without raising


def test_game_page_human_move_and_undo(app):
    page = GamePage(ai_setup(), {chess.BLACK: FakeBot()})
    try:
        page.resize(900, 600)
        page._human_move(chess.Move.from_uci("e2e4"))
        wait_until(lambda: len(page.model.board.move_stack) == 2, 5000)
        assert len(page.model.board.move_stack) == 2
        page._undo()
        assert len(page.model.board.move_stack) == 0
        page._navigate("end")
    finally:
        page.close_game()


def test_game_page_resign(app):
    page = GamePage(
        MatchSetup(white=PlayerSetup(), black=PlayerSetup(AISettings()), base=60.0),
        {chess.BLACK: FakeBot()},
    )
    try:
        page._resign()
        assert page.model.outcome().score == "0-1"
        assert page.banner.isVisibleTo(page)
    finally:
        page.close_game()


def test_an_engine_failure_is_shown_with_its_text(app, monkeypatch):
    shown = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda parent, title, text: shown.append((title, text))
    )
    page = GamePage(ai_setup(), {chess.BLACK: FakeBot(error=True)})
    try:
        page._human_move(chess.Move.from_uci("e2e4"))
        wait_until(lambda: bool(shown), 5000)
        assert shown == [("Engine error", "the engine stopped before answering 'bestmove'")]
    finally:
        page.close_game()


def test_setup_page_builds_the_match(app):
    from chess_engine.gui.setup_dialog import AI, HUMAN, SetupPage

    page = SetupPage()
    setup = page.match_setup()
    assert setup.white.is_human and not setup.black.is_human
    assert (setup.base, setup.increment) == (600.0, 5.0)
    page._kind[chess.WHITE].setCurrentText(AI)
    page._kind[chess.BLACK].setCurrentText(HUMAN)
    page.time_control.setCurrentText("No clock")
    setup = page.match_setup()
    assert not setup.white.is_human and setup.black.is_human and setup.base is None
    page._kind[chess.WHITE].setCurrentText(HUMAN)
    assert not page.play.isEnabled()


def test_settings_dialog_round_trip(app):
    from chess_engine.gui.settings_dialog import AISettingsDialog

    original = AISettings(max_depth=5, move_time=None, tablebase=False)
    dialog = AISettingsDialog(original)
    assert dialog.settings() == original
    dialog.depth.setValue(7)
    changed = dialog.settings()
    assert changed.max_depth == 7


def test_main_window_starts_and_drops_a_game(app, monkeypatch):
    from chess_engine.gui import game_window
    from chess_engine.gui.app import MainWindow

    monkeypatch.setattr(game_window, "UciBot", lambda settings: FakeBot())

    window = MainWindow()
    window.start_game(
        MatchSetup(
            white=PlayerSetup(),
            black=PlayerSetup(AISettings(max_depth=1, move_time=0.1)),
            base=None,
        )
    )
    assert window.stack.currentWidget() is window.game
    window.show_setup()
    assert window.game is None and window.stack.currentWidget() is window.centred
    discard(window)


def start_search(page: GamePage, bot: BlockingBot) -> None:
    """Play a move as the human and wait until the bot is thinking."""
    page._human_move(chess.Move.from_uci("e2e4"))
    wait_until(bot.searching.is_set, 5000)
    assert bot.searching.is_set()


def test_leaving_a_game_stops_the_search_and_keeps_the_engine(app):
    bot = BlockingBot()
    page = GamePage(ai_setup(), {chess.BLACK: bot})
    start_search(page, bot)
    assert page.close_game(keep_bots=True)
    assert (bot.stops, bot.kills, bot.closes) == (1, 0, 0)


def test_an_engine_that_does_not_stop_is_killed_and_not_kept(app, monkeypatch):
    from chess_engine.gui import game_window

    monkeypatch.setattr(game_window, "STOP_WAIT_MS", 100)
    bot = BlockingBot(obeys_stop=False)
    page = GamePage(ai_setup(), {chess.BLACK: bot})
    start_search(page, bot)
    assert not page.close_game(keep_bots=True)
    assert (bot.kills, bot.closes) == (1, 1)


def test_resigning_stops_the_search_and_its_answer_is_discarded(app):
    bot = BlockingBot()
    page = GamePage(ai_setup(), {chess.BLACK: bot})
    try:
        start_search(page, bot)
        page._resign()
        assert bot.stops >= 1
        wait_until(lambda: page._thread is None, 5000)
        assert page._thread is None
        assert len(page.model.board.move_stack) == 1  # the answer did not play
        assert page.model.outcome().score == "0-1"
    finally:
        page.close_game()


def test_an_error_without_text_is_shown_with_its_type(app, monkeypatch):
    shown = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda parent, title, text: shown.append((title, text))
    )

    class Failing(FakeBot):
        def get_move(self, board, clocks, increment):
            raise AssertionError()

    page = GamePage(ai_setup(), {chess.BLACK: Failing()})
    try:
        page._human_move(chess.Move.from_uci("e2e4"))
        wait_until(lambda: bool(shown), 5000)
        assert shown == [("Engine error", "AssertionError")]
        assert page.model.outcome().score == "1-0"  # resigned before the warning
    finally:
        page.close_game()


def test_a_rematch_with_an_engine_that_died_starts_new_ones(app, monkeypatch):
    from chess_engine.gui import game_window
    from chess_engine.gui.app import MainWindow

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: shown.append(args))
    engines = [FlakyBot(), FlakyBot()]
    monkeypatch.setattr(game_window, "UciBot", lambda settings: engines.pop(0))
    window = MainWindow()
    window.start_game(ai_setup())
    first = window.game.bots[chess.BLACK]
    window.start_game(ai_setup(), rematch=True)
    assert window.game is not None and window.stack.currentWidget() is window.game
    assert window.game.bots[chess.BLACK] is not first
    assert first.closes == 1 and shown == []
    window.show_setup()
    discard(window)


def test_an_engine_that_does_not_start_is_a_warning_and_the_setup_stays(app, monkeypatch):
    from chess_engine.gui import game_window
    from chess_engine.gui.app import MainWindow

    shown = []
    monkeypatch.setattr(QMessageBox, "warning", lambda parent, title, text: shown.append(text))

    def missing(settings):
        raise FileNotFoundError("the binary is missing")

    monkeypatch.setattr(game_window, "UciBot", missing)
    window = MainWindow()
    window.start_game(ai_setup())
    assert window.game is None and window.stack.currentWidget() is window.centred
    discard(window)
    assert shown == ["the binary is missing"]


def test_a_page_that_cannot_start_closes_the_engines_it_started(app, monkeypatch):
    from chess_engine.gui import game_window

    started = [FlakyBot()]

    def factory(settings):
        if started:
            return started.pop()
        raise FileNotFoundError("the binary is missing")

    monkeypatch.setattr(game_window, "UciBot", factory)
    first = started[0]
    both = MatchSetup(white=PlayerSetup(AISettings()), black=PlayerSetup(AISettings()), base=None)
    with pytest.raises(FileNotFoundError):
        GamePage(both)
    assert first.closes == 1
