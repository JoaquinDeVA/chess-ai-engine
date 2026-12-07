"""The UCI client: the limits it sends and the moves the engine binary answers with."""

import json
import threading
import time

import chess
import pytest

from chess_engine.gui.bots import UciBot
from chess_engine.gui.settings import AISettings
from chess_engine.uci import ENGINE, EngineError, UciEngine

pytestmark = pytest.mark.skipif(not ENGINE.exists(), reason="the uci binary is not built")


@pytest.fixture
def bot():
    player = UciBot(AISettings(max_depth=2, move_time=0.2, opening_book=False, tablebase=False))
    yield player
    player.close()


def test_the_engine_answers_with_a_legal_move(bot):
    board = chess.Board()
    move = bot.get_move(board, None, 0.0)
    assert move in board.legal_moves


def test_the_engine_knows_the_game_so_far(bot):
    board = chess.Board()
    board.push_uci("e2e4")
    board.push_uci("e7e5")
    move = bot.get_move(board, None, 0.0)
    assert move in board.legal_moves


def test_limits_fixed_time_or_clock(bot):
    assert bot._limits(None, 0.0) == "depth 2 movetime 200"
    clocks = {chess.WHITE: 60.0, chess.BLACK: 58.5}
    bot.settings = AISettings(move_time=None)
    assert bot._limits(clocks, 0.1) == "wtime 60000 btime 58500 winc 100 binc 100"
    assert bot._limits(None, 0.0) == "movetime 3000"
    assert AISettings().move_time is None  # by default the clock decides


def test_the_engine_plays_the_book_it_is_given(tmp_path):
    book = tmp_path / "book.json"
    book.write_text(json.dumps({chess.STARTING_FEN: "d2d4"}))
    with UciEngine(1, book=book) as engine:
        assert engine.bestmove(chess.Board(), "movetime 200") == chess.Move.from_uci("d2d4")


def test_a_closed_engine_is_an_engine_error():
    engine = UciEngine(1)
    engine.close()
    with pytest.raises(EngineError):
        engine.new_game()


def test_a_stop_from_another_thread_ends_a_long_search_with_helper_threads():
    with UciEngine(2) as engine:
        timer = threading.Timer(0.3, engine.stop)
        timer.start()
        begun = time.monotonic()
        move = engine.bestmove(chess.Board(), "movetime 10000")
        timer.join()
        assert move in chess.Board().legal_moves
        assert time.monotonic() - begun < 2


def test_a_position_the_engine_cannot_read_is_an_engine_error_with_its_reason():
    board = chess.Board("8/8/8/8/8/8/8/R6k w - - 0 1")  # without the white king
    with UciEngine(1) as engine:
        with pytest.raises(EngineError, match="king"):
            engine.bestmove(board, "depth 2")


def test_closing_an_engine_that_is_already_dead_does_not_raise():
    engine = UciEngine(1)
    engine._process.kill()
    with pytest.raises(EngineError):
        engine.new_game()
    engine.close()
    engine.close()


def test_killing_an_engine_ends_the_search_that_waits_for_it():
    engine = UciEngine(1)
    errors = []

    def search():
        try:
            engine.bestmove(chess.Board(), "movetime 10000")
        except EngineError as error:
            errors.append(error)

    thread = threading.Thread(target=search)
    thread.start()
    time.sleep(0.3)
    engine.kill()
    thread.join(5)
    assert not thread.is_alive() and len(errors) == 1
