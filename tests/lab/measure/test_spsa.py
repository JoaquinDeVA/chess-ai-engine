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


def test_parse_params_names_the_offending_line():
    with pytest.raises(ValueError, match="bad, int, x"):
        spsa.parse_params("margin, int, 80, 40, 160, 8, 0.002\nbad, int, x, 1, 2, 1, 0.1\n")
    with pytest.raises(ValueError, match="broken line"):
        spsa.parse_params("broken line\n")


def test_save_uses_a_unique_temporary_and_cleans_up_on_error(tmp_path, monkeypatch):
    names = []
    real = spsa.os.replace

    def replace(source, destination):
        names.append(spsa.Path(source).name)
        real(source, destination)

    monkeypatch.setattr(spsa.os, "replace", replace)
    spsa.write_atomic(tmp_path / "state.json", "1")
    spsa.write_atomic(tmp_path / "state.json", "2")
    assert names[0] != names[1] and str(spsa.os.getpid()) in names[0]

    def broken(source, destination):
        raise OSError("disk")

    monkeypatch.setattr(spsa.os, "replace", broken)
    with pytest.raises(OSError):
        spsa.write_atomic(tmp_path / "state.json", "3")
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_a_stopped_fastchess_launches_nothing(tmp_path, monkeypatch):
    play = spsa.Fastchess(tmp_path / "fc", tmp_path / "uci", tmp_path / "o.epd", tmp_path, 100)
    monkeypatch.setattr(spsa.subprocess, "Popen", lambda *a, **k: pytest.fail("launched"))
    play.stop()
    assert play({"m": 1}, {"m": 2}, 1, 0) is None


def test_stop_signals_the_registered_children(tmp_path, monkeypatch):
    play = spsa.Fastchess(tmp_path / "fc", tmp_path / "uci", tmp_path / "o.epd", tmp_path, 100)
    sent = []

    class Child:
        def communicate(self):
            play.stop()  # arrives while the pair is running
            return "", None

        def send_signal(self, number):
            sent.append(number)

    monkeypatch.setattr(spsa.subprocess, "Popen", lambda *a, **k: Child())
    assert play({"m": 1}, {"m": 2}, 1, 0) is None
    assert sent == [spsa.signal.SIGINT] and play.children == {}


@pytest.mark.parametrize("pairs", ["0", "-5"])
def test_pairs_must_be_positive(tmp_path, pairs, capsys):
    with pytest.raises(SystemExit):
        spsa.main(["--engine", "x", "--dir", str(tmp_path), "--pairs", pairs])
    assert "--pairs" in capsys.readouterr().err


def test_an_engine_without_the_tune_feature_gets_a_hint(tmp_path, capsys):
    engine = tmp_path / "uci"
    engine.write_text("#!/bin/sh\nexit 2\n")
    engine.chmod(0o755)
    with pytest.raises(SystemExit):
        spsa.main(["--engine", str(engine), "--dir", str(tmp_path / "d"), "--pairs", "10"])
    assert "--features tune" in capsys.readouterr().err
