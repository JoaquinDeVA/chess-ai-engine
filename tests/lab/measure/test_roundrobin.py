"""Tests of src/chess_lab/measure/roundrobin.py: pure parts only (no fastchess is run)."""

import importlib
import json
from pathlib import Path

import pytest


@pytest.fixture(scope="module")
def script():
    return importlib.import_module("chess_lab.measure.roundrobin")


LOG = """Elo: 1.23 +/- 4.50, nElo: 2.1 +/- 9.0
LOS: 70.00 %, DrawRatio: 40.00 %, PairsRatio: 1.02
Games: 400, Wins: 150, Losses: 140, Draws: 110, Points: 205.0 (51.25 %)
LLR: 0.53 (18.0%) (-2.94, 2.94) [0.00, 5.00]
"""


def test_parse_log_takes_the_last_block(script):
    text = "Games: 100,\nLLR: 0.10 (3%) (-2.94, 2.94) [0.00, 5.00]\n" + LOG
    out = script.parse_log(text)
    assert out["games"] == 400 and out["llr"] == 0.53 and out["elo"] == 1.23 and out["err"] == 4.5
    assert out["verdict"] is None


def test_parse_log_verdict_and_colours(script):
    text = "\x1b[32m" + LOG + "\x1b[0mSPRT ([0.00, 5.00]) completed - H1 was accepted\n"
    assert script.parse_log(text)["verdict"] == "H1"


def test_parse_log_empty(script):
    assert script.parse_log("")["llr"] is None


def test_rounds_played_and_next_rounds(script):
    config = {"stats": {"A vs B": {"wins": 10, "losses": 6, "draws": 4}}}
    assert script.rounds_played(config) == 10
    assert script.rounds_played({}) == 0
    assert script.next_rounds(10, 100, 6000) == 110
    assert script.next_rounds(5950, 100, 6000) == 6000


def test_command_adjudicates_only_the_jobs_that_ask(script):
    job = {"name": "m", "uci": "bin/uci", "elo0": 0, "elo1": 5}
    plain = script.command(job, 100, 4, Path("c"), Path("p"), False)
    asked = script.command({**job, "adjudicate": True}, 100, 4, Path("c"), Path("p"), False)
    assert "-resign" not in plain and "-draw" not in plain
    assert "-resign" in asked and "-draw" in asked


def test_a_job_without_elo_bounds_runs_no_sprt(script, tmp_path):
    job = {"name": "m", "uci": "bin/uci"}
    args = script.command(job, 10, 1, tmp_path / "c.json", tmp_path / "g.pgn", False)
    assert "-sprt" not in args and args[args.index("-rounds") + 1] == "10"


def test_command_first_turn_and_resume(script):
    job = {
        "name": "x",
        "uci": "bin/ab12/uci",
        "a": ["option.Threads=2"],
        "b": [],
        "elo0": 0,
        "elo1": 5,
    }
    cmd = script.command(job, 100, 4, Path("c.json"), Path("m.pgn"), resume=False)
    assert cmd[0] == "./fastchess" and "option.Threads=2" in cmd and "elo1=5" in cmd
    assert cmd.count("cmd=./bin/ab12/uci") == 2
    assert cmd[cmd.index("-rounds") + 1] == "100"
    assert "file=openings.epd" in cmd
    own = script.command({**job, "openings": "book_suite.epd"}, 100, 4, Path("c"), Path("p"), False)
    assert "file=book_suite.epd" in own
    two = script.command(
        {**job, "uci_b": "bin/cd34/uci"}, 100, 4, Path("c.json"), Path("m.pgn"), False
    )
    assert two[two.index("name=A") - 1] == "cmd=./bin/ab12/uci"
    assert two[two.index("name=B") - 1] == "cmd=./bin/cd34/uci"
    assert script.command(job, 100, 4, Path("c.json"), Path("m.pgn"), resume=True) == [
        "./fastchess",
        "-config",
        "file=c.json",
        "outname=c.json",
    ]


def test_a_job_may_set_its_own_concurrency(script, tmp_path, monkeypatch):
    runner = script.Queue(tmp_path / "queue.json", tmp_path, chunk=1, concurrency=7)
    played = []

    def fake_command(job, rounds, concurrency, *args):
        played.append(concurrency)
        raise InterruptedError

    monkeypatch.setattr(script, "command", fake_command)
    for job in ({"name": "own", "concurrency": 8}, {"name": "queue"}):
        with pytest.raises(InterruptedError):
            runner.play(job, 100, tmp_path, resume=False)
    assert played == [8, 7]


def test_job_removed_from_the_queue_loses_its_turn(script, tmp_path):
    queue = tmp_path / "queue.json"
    queue.write_text('{"jobs": [{"name": "first"}, {"name": "second"}]}')
    runner = script.Queue(queue, tmp_path, chunk=1, concurrency=1)
    played = []

    def turn(job):
        played.append(job["name"])
        queue.write_text('{"jobs": []}')

    runner.turn = turn
    runner.run()
    assert played == ["first"]


def test_job_closed_before_its_turn_is_not_played(script, tmp_path):
    queue = tmp_path / "queue.json"
    queue.write_text('{"jobs": [{"name": "first"}, {"name": "second"}]}')
    runner = script.Queue(queue, tmp_path, chunk=1, concurrency=1)
    played = []

    def turn(job):
        played.append(job["name"])
        runner.save_state("second", {"status": "stopped"})
        runner.stopping = len(played) == 2

    runner.turn = turn
    runner.run()
    assert played == ["first", "first"]


def test_an_unreadable_queue_keeps_the_last_one_read(script, tmp_path):
    queue = tmp_path / "queue.json"
    queue.write_text('{"jobs": [{"name": "first"}, {"name": "second"}]}')
    runner = script.Queue(queue, tmp_path, chunk=1, concurrency=1)
    played = []

    def turn(job):
        played.append(job["name"])
        queue.write_text('{"jobs": [')
        runner.stopping = len(played) == 2

    runner.turn = turn
    runner.run()
    assert played == ["first", "second"]


@pytest.mark.parametrize(
    ("job", "expected"),
    [({"name": "x"}, 4), ({"name": "x", "concurrency": 8}, 7)],
    ids=["queue concurrency", "own concurrency"],
)
def test_resuming_applies_the_round_robin_concurrency_to_config(
    script, tmp_path, monkeypatch, job, expected
):
    runner = script.Queue(tmp_path / "queue.json", tmp_path, chunk=1, concurrency=4)
    config = tmp_path / "config.json"
    config.write_text(json.dumps({"concurrency": 7, "force_concurrency": False, "rounds": 50}))
    monkeypatch.setattr(script, "command", lambda *a: (_ for _ in ()).throw(InterruptedError))
    with pytest.raises(InterruptedError):
        runner.play(job, 100, tmp_path, resume=True)
    assert json.loads(config.read_text()) == {
        "concurrency": expected,
        "force_concurrency": False,
        "rounds": 50,
    }


def test_a_job_closed_while_it_plays_stays_stopped(script, tmp_path, monkeypatch):
    runner = script.Queue(tmp_path / "queue.json", tmp_path, chunk=1, concurrency=1)

    class Match:
        def __init__(self, *args, **kwargs):
            pass

        def wait(self):
            runner.save_state("x", {"status": "stopped", "reason": "no gain"})
            return 0

    monkeypatch.setattr(script.subprocess, "Popen", Match)
    runner.turn({"name": "x", "uci": "bin/ab12/uci", "elo0": 0, "elo1": 5})
    state = runner.state("x")
    assert state["status"] == "stopped" and state["reason"] == "no gain"


def test_a_changed_job_does_not_resume_the_saved_match(script, tmp_path, monkeypatch):
    runner = script.Queue(tmp_path / "queue.json", tmp_path, chunk=1, concurrency=1)
    job = {"name": "x", "uci": "bin/ab12/uci", "elo0": 0, "elo1": 5}
    directory = tmp_path / "results" / "x"
    directory.mkdir(parents=True)
    assert script.saved_config(job, directory) is None
    (directory / "config.json").write_text('{"rounds": 1}')
    assert script.saved_config({**job, "max_rounds": 9}, directory) == {"rounds": 1}
    monkeypatch.setattr(script.subprocess, "Popen", lambda *a, **k: pytest.fail("played"))
    runner.turn({**job, "uci": "bin/cd34/uci"})
    assert runner.state("x")["status"] == "error"


@pytest.mark.parametrize(
    "files",
    [{"config.json": "{}"}, {"job.json": "{}", "config.json": '{"rounds": '}],
    ids=["no job.json", "truncated config"],
)
def test_a_match_that_cannot_be_resumed_is_an_error(script, tmp_path, monkeypatch, files):
    runner = script.Queue(tmp_path / "queue.json", tmp_path, chunk=1, concurrency=1)
    directory = tmp_path / "results" / "x"
    directory.mkdir(parents=True)
    for name, text in files.items():
        (directory / name).write_text(text)
    monkeypatch.setattr(script.subprocess, "Popen", lambda *a, **k: pytest.fail("played"))
    runner.turn({"name": "x"})
    assert runner.state("x")["status"] == "error"


def test_settle_counts_failures_and_a_verdict_wins(script):
    none = {"verdict": None}
    state = {"status": "running", "failures": 0}
    for _ in range(script.MAX_FAILURES - 1):
        script.settle(state, True, none, False)
    assert state == {"status": "running", "failures": script.MAX_FAILURES - 1}
    script.settle(state, True, none, False)
    assert state["status"] == "error"
    state = {"status": "running", "failures": 2}
    script.settle(state, False, {"verdict": "H1"}, True)
    assert state == {"status": "H1", "failures": 0}
    script.settle(state := {"status": "running"}, False, none, True)
    assert state["status"] == "cap"


def test_append_llr_writes_the_header_once(script, tmp_path):
    path = tmp_path / "llr.csv"
    found = {"llr": 1.5, "elo": 3.0, "err": 2.0}
    script.append_llr(path, 200, found, "running")
    script.append_llr(path, 400, found, "H1")
    lines = path.read_text().splitlines()
    assert lines[0] == "utc,games,llr,elo,err,status"
    assert [line.split(",")[1:] for line in lines[1:]] == [
        ["200", "1.5", "3.0", "2.0", "running"],
        ["400", "1.5", "3.0", "2.0", "H1"],
    ]


def test_write_atomic_uses_a_unique_temporary_and_cleans_up_on_error(script, tmp_path, monkeypatch):
    target = tmp_path / "state.json"
    seen = []
    real_replace = script.os.replace

    def replace(source, destination):
        seen.append(Path(source).name)
        real_replace(source, destination)

    monkeypatch.setattr(script.os, "replace", replace)
    script.write_atomic(target, "1")
    script.write_atomic(target, "2")
    assert target.read_text() == "2"
    assert seen[0] != seen[1] and all(name.endswith(".tmp") for name in seen)
    assert str(script.os.getpid()) in seen[0]

    def broken(source, destination):
        raise OSError("disk")

    monkeypatch.setattr(script.os, "replace", broken)
    with pytest.raises(OSError):
        script.write_atomic(target, "3")
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"] and target.read_text() == "2"


def test_a_clean_stop_is_not_a_failure(script):
    state = {"status": "running", "failures": 2}
    script.settle(state, True, {"verdict": None}, False, stopping=True)
    assert state == {"status": "running", "failures": 2}


def test_sigint_arriving_before_the_child_is_set_is_forwarded(script, tmp_path, monkeypatch):
    runner = script.Queue(tmp_path / "queue.json", tmp_path, chunk=1, concurrency=1)
    signals = []

    class Match:
        def __init__(self, *args, **kwargs):
            runner.stopping = True  # the handler ran while child was still None

        def send_signal(self, number):
            signals.append(number)

        def wait(self):
            return 0

    monkeypatch.setattr(script.subprocess, "Popen", Match)
    (tmp_path / "x").mkdir()
    runner.play({"name": "x", "uci": "bin/u"}, 10, tmp_path / "x", resume=False)
    assert signals == [script.signal.SIGINT]


def test_a_corrupt_state_closes_only_that_job(script, tmp_path):
    queue = tmp_path / "queue.json"
    queue.write_text('{"jobs": [{"name": "bad"}, {"name": "good"}]}')
    runner = script.Queue(queue, tmp_path, chunk=1, concurrency=1)
    bad = tmp_path / "results" / "bad"
    bad.mkdir(parents=True)
    (bad / "state.json").write_text("{not json")
    played = []

    def turn(job):
        played.append(job["name"])
        runner.save_state(job["name"], {"status": "H1"})

    runner.turn = turn
    runner.run()
    assert played == ["good"]
    state = json.loads((bad / "state.json").read_text())
    assert state["status"] == "error" and "state.json" in state["reason"]


def test_a_turn_that_raises_marks_the_job_as_error(script, tmp_path):
    queue = tmp_path / "queue.json"
    queue.write_text('{"jobs": [{"name": "a"}, {"name": "b"}]}')
    runner = script.Queue(queue, tmp_path, chunk=1, concurrency=1)
    played = []

    def turn(job):
        played.append(job["name"])
        if job["name"] == "a":
            raise KeyError("uci")
        runner.save_state("b", {"status": "H0"})

    runner.turn = turn
    runner.run()
    assert played == ["a", "b"]
    assert runner.state("a")["status"] == "error" and "uci" in runner.state("a")["reason"]


def test_a_failed_turn_does_not_repeat_old_figures_in_llr_csv(script, tmp_path, monkeypatch):
    runner = script.Queue(tmp_path / "queue.json", tmp_path, chunk=1, concurrency=1)
    directory = tmp_path / "results" / "x"
    directory.mkdir(parents=True)
    (directory / "match.log").write_text(LOG)  # block of an earlier turn

    class Match:
        def __init__(self, *args, **kwargs):
            pass

        def wait(self):
            return 1

    monkeypatch.setattr(script.subprocess, "Popen", Match)
    runner.turn({"name": "x", "uci": "bin/u"})
    row = (directory / "llr.csv").read_text().splitlines()[1].split(",")
    assert row[2:5] == ["", "", ""]
    assert runner.state("x")["failures"] == 1


def test_llr_accepts_inf_and_nan(script):
    for value in ("inf", "-inf", "nan"):
        text = f"LLR: {value} (0.0%) (-2.94, 2.94) [0.00, 5.00]\n"
        assert str(script.parse_log(text)["llr"]) == value


def test_absolute_engine_paths_get_no_dot_slash(script):
    job = {"name": "m", "uci": "/opt/bin/uci", "uci_b": "bin/cd/uci"}
    args = script.command(job, 1, 1, Path("c"), Path("p"), False)
    assert "cmd=/opt/bin/uci" in args and "cmd=./bin/cd/uci" in args
