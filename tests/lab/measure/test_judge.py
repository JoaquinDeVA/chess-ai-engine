"""Tests of the judge: static accuracy and 1-ply best-move agreement."""

import chess
import numpy as np
import pandas as pd
import pytest

from chess_lab.measure.judge import judge, one_ply_choice, predictions, static_metrics
from tests.conftest import MATE_IN_ONE, MaterialStubModel, material_cp, random_positions


def test_spearman_perfect_and_reversed():
    truth = np.array([0.1, 0.4, 0.5, 0.9])
    assert static_metrics(truth * 2, truth)["spearman"] == pytest.approx(1.0)
    assert static_metrics(-truth, truth)["spearman"] == pytest.approx(-1.0)


def test_excess_is_zero_for_the_label_and_positive_otherwise():
    # Hard labels (0 and 1) have no entropy; the 0.5 label has ln 2.
    truth = np.array([0.0, 0.3, 0.5, 1.0])
    perfect = static_metrics(truth, truth)
    assert perfect["excess"] == pytest.approx(0.0)
    assert perfect["label_entropy"] > 0
    off = static_metrics(np.array([0.1, 0.3, 0.6, 0.9]), truth)
    assert off["excess"] > 0
    assert off["cross_entropy"] == pytest.approx(off["label_entropy"] + off["excess"])


def test_one_ply_takes_mate_in_one():
    board = chess.Board(MATE_IN_ONE)
    assert one_ply_choice(MaterialStubModel(), board).uci() == "a1a8"


def test_one_ply_prefers_winning_the_queen():
    # White queen on d1 takes the hanging black queen on d4.
    board = chess.Board("4k3/8/8/8/3q4/8/8/3QK3 w - - 0 1")
    assert one_ply_choice(MaterialStubModel(), board).uci() == "d1d4"


def test_judge_reports_slices():
    boards = random_positions(40, seed=7, max_plies=20)
    test = pd.DataFrame(
        {
            "fen": [b.fen() for b in boards],
            "cp": [float(material_cp(b)) for b in boards],
            "mate": [np.nan] * len(boards),
            "best_move": [next(iter(b.legal_moves)).uci() for b in boards],
            "quiet": [i % 3 != 0 for i in range(len(boards))],
            "white_to_move": [b.turn == chess.WHITE for b in boards],
        }
    )
    report = judge(MaterialStubModel(), test, agreement_n=10)
    assert set(report) == {"all", "quiet", "non_quiet"}
    assert report["all"]["n"] == len(boards)
    assert report["quiet"]["n"] + report["non_quiet"]["n"] == report["all"]["n"]
    assert "spearman" in report["quiet"] and "best_move_agreement" in report["non_quiet"]


class _RejectingEvaluator:
    """Evaluator whose core rejects every position."""

    def evaluate(self, fen, white):
        raise ValueError("bad position")


def test_a_core_error_names_the_row_and_the_fen():
    fen = chess.Board().fen()
    table = pd.DataFrame({"fen": [fen], "cp": [0.0], "mate": [np.nan]})
    with pytest.raises(ValueError, match=r"row 0: cannot evaluate .*bad position"):
        predictions(_RejectingEvaluator(), table)


def test_pd_na_best_move_is_skipped_and_an_empty_sample_does_not_fail():
    board = chess.Board()
    test = pd.DataFrame(
        {
            "fen": [board.fen()],
            "cp": [0.0],
            "mate": [np.nan],
            "best_move": pd.array([pd.NA], dtype="string"),
            "quiet": [True],
        }
    )
    report = judge(MaterialStubModel(), test, agreement_n=5)
    assert report["all"]["agreement_n"] == 0 and np.isnan(report["all"]["best_move_agreement"])
    empty = judge(MaterialStubModel(), test.iloc[:0], agreement_n=5)
    assert empty["all"]["n"] == 0
