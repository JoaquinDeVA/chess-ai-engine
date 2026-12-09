"""Tests of the evaluation CLI on the game-position set."""

import numpy as np
import pandas as pd
import pytest

from chess_lab.datasets.raw_shards import shard_path, write_shard
from chess_lab.measure import evaluate as evaluate_cli
from chess_lab.measure.evaluate import games_benchmark
from chess_lab.models.store import cards, loader
from tests.conftest import ACCURACY, material_cp, random_positions


def test_games_benchmark_judges_each_quiet_slice(stub_model, tmp_path):
    boards = random_positions(12, seed=3)
    table = pd.DataFrame(
        {
            "fen": [b.fen() for b in boards],
            "cp": [material_cp(b) for b in boards],
            "mate": np.nan,
            "quiet": [i % 3 != 0 for i in range(len(boards))],
        }
    )
    games = tmp_path / "games.parquet"
    table.to_parquet(games, index=False)
    report = games_benchmark(stub_model, games)
    assert report["file"] == "games.parquet"
    assert (report["all"]["n"], report["quiet"]["n"], report["non_quiet"]["n"]) == (12, 8, 4)
    assert report["all"]["excess"] < 1e-3  # the stub scores exactly its label, up to the clip


def test_games_benchmark_reads_shards_and_derives_the_quiet_flag(stub_model, tmp_path):
    # a capture and a king move from the same position, as the shard records them
    fen = "4k3/8/8/3p4/4P3/8/8/4K3 w - -"
    for index, best in enumerate(("e4d5", "e1d1")):
        record = {"fen": fen, "cp": 10, "mate": None, "depth": 1, "knodes": 0}
        record |= {"best_move": best, "n_evals": 1, "n_pvs": 1}
        write_shard(shard_path(tmp_path, index), [record], {})
    report = games_benchmark(stub_model, tmp_path)
    assert (report["all"]["n"], report["quiet"]["n"], report["non_quiet"]["n"]) == (2, 1, 1)


def test_evaluation_with_a_tag_writes_the_tagged_card(isolated_cards, stub_model, monkeypatch):
    metrics = {
        "accuracy": ACCURACY | {"sample": {"rows": 100, "seed": 1, "agreement_n": 10}},
        "cost": {"us_per_eval": 5.0},
    }
    monkeypatch.setattr(loader, "ARTIFACTS_DIR", isolated_cards / "artifacts")
    monkeypatch.setattr(evaluate_cli, "load_model", lambda *a, **k: stub_model)
    monkeypatch.setattr(evaluate_cli, "sample_benchmark", lambda *a, **k: metrics)
    # sin conjunto de ordenación: el real tiene miles de posiciones
    ranking = isolated_cards / "no-ranking.parquet"
    assert (
        evaluate_cli.main(["--model", "net_pst_threats_w128_ob8_both@x", "--ranking", str(ranking)])
        == 0
    )
    assert (
        cards.load_card("net_pst_threats_w128_ob8_both@x")["accuracy"]["all"]["spearman"] == 0.912
    )
    assert cards.load_card("net_pst_threats_w128_ob8_both") == {
        "name": "net_pst_threats_w128_ob8_both"
    }


def test_evaluation_keeps_the_identity_that_training_wrote(isolated_cards, stub_model, monkeypatch):
    metrics = {"accuracy": ACCURACY | {"sample": {"rows": 1}}, "cost": {"us_per_eval": 5.0}}
    monkeypatch.setattr(loader, "ARTIFACTS_DIR", isolated_cards / "artifacts")
    monkeypatch.setattr(evaluate_cli, "load_model", lambda *a, **k: stub_model)
    monkeypatch.setattr(evaluate_cli, "sample_benchmark", lambda *a, **k: metrics)
    ranking = isolated_cards / "no-ranking.parquet"
    cards.update_card(
        "net_pst_threats_w128_ob8_both", architecture="written-by-train", parameters=7
    )
    assert (
        evaluate_cli.main(["--model", "net_pst_threats_w128_ob8_both", "--ranking", str(ranking)])
        == 0
    )
    card = cards.load_card("net_pst_threats_w128_ob8_both")
    assert card["architecture"] == "written-by-train" and card["parameters"] == 7
    assert card["features"] == stub_model.feature_set  # missing, so filled in


def test_only_registered_models_are_accepted():
    for name in ("h1", "nope"):
        with pytest.raises(SystemExit):
            evaluate_cli.parse_args(["--model", name])


def test_the_sample_section_records_the_hash_of_the_sample(stub_model, monkeypatch):
    boards = random_positions(6, seed=5)
    sample = pd.DataFrame({"fen": [b.fen() for b in boards]})
    monkeypatch.setattr(evaluate_cli, "load_test_sample", lambda *a: sample)
    monkeypatch.setattr(evaluate_cli, "judge", lambda *a: {})
    result = evaluate_cli.sample_benchmark(stub_model, None, None, 3)
    recorded = result["accuracy"]["sample"]
    assert recorded["hash"] == evaluate_cli.sample_hash(sample["fen"])
    assert recorded["rows"] == 6


def test_an_empty_sample_gives_no_cost_instead_of_failing(stub_model, monkeypatch):
    sample = pd.DataFrame({"fen": []})
    monkeypatch.setattr(evaluate_cli, "load_test_sample", lambda *a: sample)
    monkeypatch.setattr(evaluate_cli, "judge", lambda *a: {})
    result = evaluate_cli.sample_benchmark(stub_model, None, None, 3)
    assert result["cost"]["us_per_eval"] is None and result["cost"]["samples"] == 0


def test_a_core_error_in_the_cost_names_the_position():
    class Rejecting:
        def evaluate(self, fen, white):
            raise ValueError("bad")

    with pytest.raises(ValueError, match=r"warm-up 0: cannot evaluate 'zz'"):
        evaluate_cli._median_us(Rejecting(), ["zz"], 1)


def test_games_benchmark_without_shards_says_so(stub_model, tmp_path):
    with pytest.raises(ValueError, match="no game-position shards"):
        games_benchmark(stub_model, tmp_path)
