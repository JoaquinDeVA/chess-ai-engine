"""Tests of the accuracy-by-neighbour measurement."""

import numpy as np
import pandas as pd

from chess_lab.measure import split_leakage
from tests.conftest import material_cp, random_positions


def test_each_model_is_judged_on_the_positions_with_and_without_a_neighbour(
    stub_model, monkeypatch
):
    monkeypatch.setattr(split_leakage, "load_evaluator", lambda name: stub_model)
    boards = random_positions(12, seed=5)
    sample = pd.DataFrame(
        {
            "fen": [b.fen() for b in boards],
            "cp": [material_cp(b) for b in boards],
            "mate": np.nan,
            "best_move": [next(iter(b.legal_moves)).uci() if b.legal_moves else "" for b in boards],
            "quiet": True,
        }
    )
    flags = np.array([i % 4 == 0 for i in range(12)])
    report = split_leakage.stratified_accuracy(["net_x"], sample, flags)
    groups = report["net_x"]
    assert (groups["with neighbour"]["rows"], groups["without neighbour"]["rows"]) == (3, 9)
    lines = split_leakage.report_lines(report, len(sample), flags.mean())
    assert lines[0].startswith("## Accuracy") and "`net_x`" in lines[-1]


def test_main_reuses_the_cached_test_sample(stub_model, monkeypatch, tmp_path):
    boards = random_positions(6, seed=3)
    sample = pd.DataFrame(
        {
            "fen": [b.fen() for b in boards],
            "cp": [material_cp(b) for b in boards],
            "mate": np.nan,
            "best_move": "",
            "quiet": True,
        }
    )
    calls = []
    monkeypatch.setattr(split_leakage, "load_test_sample", lambda *a: calls.append(a) or sample)
    monkeypatch.setattr(split_leakage, "load_index", lambda *a: ({}, {}))
    monkeypatch.setattr(
        split_leakage, "has_train_child", lambda *a: np.array([i % 2 == 0 for i in range(6)])
    )
    monkeypatch.setattr(split_leakage, "load_evaluator", lambda name: stub_model)
    report = tmp_path / "r.md"
    assert split_leakage.main(["--models", "net_x", "--report", str(report)]) == 0
    assert len(calls) == 1 and "`net_x`" in report.read_text(encoding="utf-8")
