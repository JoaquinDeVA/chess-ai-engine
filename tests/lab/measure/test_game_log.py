"""Tests of src/chess_lab/measure/game_log.py with a tiny log."""

from chess_lab.measure import game_log


def engine(second, direction, text):
    """A line of the bot's debug log with a command to the engine or its answer."""
    return f"2026-01-01 10:00:{second} chess.engine (engine.py:1) DEBUG <UciProtocol (pid=7)>: {direction} {text}"


LOG = [
    "2026-01-01 10:00:00,000 lib.lichess_bot (x.py:1) INFO +++ https://lichess.org/abcd1234/white Blitz",
    engine("00,000", "<<", "position startpos"),
    engine("00,000", "<<", "go wtime 60000 btime 60000 winc 2000 binc 2000"),
    engine("01,000", ">>", "info depth 1 score cp 20 nodes 10 pv e2e4"),
    engine(
        "02,000",
        ">>",
        "info string clock time 2.00 pondered 0.00 soft 1.01 target 1.90 stop budget outvoted 1",
    ),
    engine("02,000", ">>", "bestmove d2d4 ponder d7d5"),
    # The opponent plays something else: this ponder gives no move.
    engine("02,000", "<<", "position startpos moves d2d4 d7d5"),
    engine("02,000", "<<", "go ponder wtime 60000 btime 60000"),
    engine("03,000", "<<", "stop"),
    engine("03,000", ">>", "bestmove c2c4"),
    # A ponderhit answered at once, with a move that had just changed.
    engine("03,000", "<<", "position startpos moves d2d4 g8f6"),
    engine("03,000", "<<", "go ponder wtime 59000 btime 60000"),
    engine("04,000", ">>", "info depth 1 score cp 94 nodes 10 pv c2c4"),
    engine("05,000", ">>", "info depth 2 score cp 90 nodes 20 pv c2c4"),
    engine("08,000", ">>", "info depth 3 score cp 72 nodes 30 pv g1f3"),
    engine("11,000", "<<", "ponderhit"),
    engine("11,000", ">>", "bestmove g1f3"),
]


def test_one_row_per_move_played_with_what_the_log_knows_of_it():
    rows = game_log.read_games(LOG)["https://lichess.org/abcd1234"]
    assert rows[0] == {
        "move": 1,
        "played": "d4",
        "clock": 60.0,
        "own": 2.0,
        "pondered": 0.0,
        "depth": 1,
        "eval": "+0.20",
        "stable": 0,
        "target": "1.90",
        "stop": "budget",
        "outvoted": "1",
    }
    assert rows[1] == {
        "move": 2,
        "played": "Nf3",
        "clock": 59.0,
        "own": 0.0,
        "pondered": 8.0,
        "depth": 3,
        "eval": "+0.72",
        "stable": 0,
    }
    assert len(rows) == 2


def test_the_table_marks_the_columns_a_row_lacks():
    lines = game_log.table(game_log.read_games(LOG)["https://lichess.org/abcd1234"]).splitlines()
    assert lines[0].split()[:2] == ["move", "played"]
    assert lines[2].split() == ["2", "Nf3", "59.0", "0.0", "8.0", "3", "+0.72", "0", "-", "-", "-"]
