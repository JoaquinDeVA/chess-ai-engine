import json

import pytest

from chess_lab.measure import spsa

PARAMS = spsa.parse_params(
    "margin, int, 80, 40, 160, 8, 0.002\ndepth, int, 3, 1, 6, 1, 0.002\n",
)


def _tuner(directory, play, pairs=200, nodes=100):
    return spsa.Tuner(directory, PARAMS, pairs, {"nodes": nodes}, play)


def test_the_schedule_ends_at_the_final_perturbation_and_ratio():
    c_first, r_first = spsa.schedule(PARAMS[0], 1, 1000)
    c_last, r_last = spsa.schedule(PARAMS[0], 1000, 1000)
    assert (c_last, r_last) == pytest.approx((8, 0.002))
    assert c_first > c_last
    assert r_first * c_first > r_last * c_last


def test_the_score_of_a_pair_counts_both_colours():
    lines = "Finished game 1 (plus vs minus): 1-0 {{White mates}}\nFinished game 2 (minus vs plus): {} {{x}}"
    assert spsa.pair_score(lines.format("0-1")) == 2
    assert spsa.pair_score(lines.format("1-0")) == 0
    assert spsa.pair_score(lines.format("1/2-1/2")) == 1
    assert spsa.pair_score("Finished game 1 (plus vs minus): 1-0 {White mates}") is None
    assert spsa.pair_score(lines.format("0-1") + " {White loses on time}") is None


def test_the_values_move_towards_the_side_that_wins(tmp_path):
    def play(plus, minus, seed, worker):
        # the stronger side is the one with the larger margin
        return (plus["margin"] > minus["margin"]) - (plus["margin"] < minus["margin"])

    tuner = _tuner(tmp_path, play)
    tuner.run(concurrency=2, report_seconds=5)
    assert tuner.done == 200
    assert tuner.values["margin"] > 80
    history = (tmp_path / "history.csv").read_text().splitlines()
    assert history[0] == "time,pairs,margin,depth"
    assert history[-1].split(",")[1] == "200"


def test_a_stopped_run_resumes_where_it_was(tmp_path):
    tuner = _tuner(tmp_path, lambda *_: 1)
    for _ in range(3):
        tuner.step()
    resumed = _tuner(tmp_path, lambda *_: 1)
    assert (resumed.done, resumed.values) == (3, tuner.values)
    assert json.loads((tmp_path / "state.json").read_text())["launched"] == 3
    with pytest.raises(ValueError, match="another run"):
        _tuner(tmp_path, lambda *_: 1, nodes=200)


def test_broken_pairs_move_nothing_and_stop_the_run(tmp_path):
    tuner = _tuner(tmp_path, lambda *_: None)
    tuner.run(concurrency=1, report_seconds=5)
    assert (tuner.done, tuner.failures) == (0, spsa.MAX_FAILURES)
    assert tuner.values == {"margin": 80, "depth": 3}


def test_each_side_gets_its_own_values(tmp_path):
    play = spsa.Fastchess(tmp_path / "fc", tmp_path / "uci", tmp_path / "o.epd", tmp_path, 25_000)
    command = play.command({"margin": 88}, {"margin": 72}, seed=7)
    assert command.index("option.margin=88") < command.index("name=minus")
    assert command.index("option.margin=72") > command.index("name=minus")
    assert "nodes=25000" in command
