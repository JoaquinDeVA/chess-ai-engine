#!/usr/bin/env python3
"""Play several SPRT matches in turns, a fixed number of rounds each, on the worker.

python roundrobin.py queue.json --chunk-rounds 100 --concurrency 6

Runs on the worker (standard library only), from ``~/chessai/roundrobin`` where ``bin/``, ``fastchess`` and ``openings.epd`` are.
Each turn resumes one match for ``--chunk-rounds`` rounds (or the ``chunk_rounds`` of the job) (2 games per round) and appends a line to
``results/<name>/llr.csv``. A match stops getting turns when fastchess ends its SPRT (H0 or H1 accepted) or when it reaches
``max_rounds`` (status ``cap``): ``roundrobin.py`` only runs entries whose ``state.json`` has ``status == "running"``,
leaving finished entries in ``queue.json`` (until closed or cleaned via ``cola.py``) and never deleting ``results/`` automatically. A job without ``elo0``/``elo1`` runs no SPRT and plays its ``max_rounds``. A job may set its own ``concurrency`` (taken on its first turn; one without it takes the ``--concurrency`` of the round robin
also when resumed, rewritten into its ``config.json``; only a match at a fixed
node count should run more games than cores, because the clock does not decide its moves). The queue file is read again before every pass, so jobs can be added while it runs; a job removed from it
loses its next turn, and while it cannot be read the last one read stands. To close a job without a verdict, set ``"status": "stopped"``
(and a ``reason``) in its ``state.json``: it gets no more turns, even if it is being played.
``touch results/STOP`` finishes the current turn and exits; SIGTERM does the same at once (fastchess gets SIGINT, which
keeps the state of its SPRT: never kill it with SIGKILL).
Each result keeps the ``job.json`` it was started with. A job that no longer matches it (or a ``config.json`` without it), and a
``config.json`` that cannot be read, end as ``error`` with a ``reason``: a changed job needs a new name.

Queue file::

    {"jobs": [{"name": "new_vs_old", "uci": "bin/0123abcd4567/uci", "uci_b": "bin/89abcdef0123/uci",
               "a": [], "b": [], "each": ["tc=10+0.1", "proto=uci", "option.Hash=16"],
               "elo0": 0, "elo1": 5, "max_rounds": 6000, "chunk_rounds": 100}]}

``uci`` is the binary both engines run, or only A's when the job names B's in ``uci_b`` (the node installs each build
in its own ``bin/<hash>/``, so a long match keeps its binary when a new one arrives); ``a`` and ``b`` are extra fastchess options of each engine; ``each`` defaults
to the screening control; ``adjudicate`` (false by default) adds the draw and resign adjudication of ``ADJUDICATION``;
``openings`` (an EPD file in ``~/chessai/roundrobin``) defaults to ``openings.epd``. Resuming edits ``rounds`` in the ``config.json`` that fastchess writes on a clean exit.
"""

import argparse
import csv
import json
import os
import re
import signal
import subprocess
import sys
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

DEFAULT_EACH = ["tc=10+0.1", "proto=uci", "option.Hash=16"]
DEFAULT_MAX_ROUNDS = 6000
# fastchess adjudication, only for the jobs that ask for it with ``"adjudicate": true``
ADJUDICATION = [
    *["-draw", "movenumber=40", "movecount=8", "score=10"],
    *["-resign", "movecount=3", "score=600"],
]
MAX_FAILURES = 3
# what a match measures: it cannot change under a started one (cola.py on the node keeps the same list)
DEFINITION = ("uci", "uci_b", "a", "b", "each", "openings", "elo0", "elo1", "srand", "adjudicate")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
_LLR = re.compile(r"LLR: (-?[\d.]+|-?inf|nan) .*\[(-?[\d.]+), (-?[\d.]+)\]")
_ELO = re.compile(r"(?<!n)Elo: (-?[\d.]+|inf|-inf|nan) \+/- ([\d.]+|inf|nan)")
_GAMES = re.compile(r"Games: (\d+),")
_VERDICT = re.compile(r"completed - (H[01]) was accepted")


def parse_log(text: str) -> Dict[str, Any]:
    """Last figures and verdict in the log of fastchess.

    :param text: Log of the match (it can be the tail only).
    :return: ``games``, ``llr``, ``elo``, ``err`` (None when the log has no block yet) and ``verdict``
        (``"H0"``, ``"H1"`` or None).
    """
    text = _ANSI.sub("", text)
    out: Dict[str, Any] = {"games": None, "llr": None, "elo": None, "err": None, "verdict": None}
    for key, rx in (("games", _GAMES), ("llr", _LLR), ("elo", _ELO)):
        found = rx.findall(text)
        if not found:
            continue
        last = found[-1]
        if key == "games":
            out["games"] = int(last)
        elif key == "llr":
            out["llr"] = float(last[0])
        else:
            out["elo"], out["err"] = (float(v) for v in last)
    verdict = _VERDICT.findall(text)
    out["verdict"] = verdict[-1] if verdict else None
    return out


def rounds_played(config: Dict[str, Any]) -> int:
    """Rounds already played according to the statistics saved by fastchess.

    :param config: Content of ``config.json``.
    :return: Games of the match divided by two.
    """
    stats = next(iter(config.get("stats", {}).values()), {})
    return (stats.get("wins", 0) + stats.get("losses", 0) + stats.get("draws", 0)) // 2


def next_rounds(played: int, chunk: int, max_rounds: int) -> int:
    """Value of ``rounds`` for the coming turn.

    :param played: Rounds played so far.
    :param chunk: Rounds per turn.
    :param max_rounds: Cap of the job.
    :return: ``played + chunk`` without passing the cap.
    """
    return min(played + chunk, max_rounds)


def sprt_arguments(job: Dict[str, Any]) -> List[str]:
    """``-sprt`` of a job with ``elo0`` and ``elo1``; a job without them just plays its rounds."""
    if "elo0" not in job:
        return []
    bounds = [f"elo0={job['elo0']}", f"elo1={job['elo1']}"]
    return ["-sprt", *bounds, "alpha=0.05", "beta=0.05", "model=normalized"]


def engine_path(path: str) -> str:
    """Engine path for ``cmd=``: relative to the root unless it is absolute."""
    return path if os.path.isabs(path) else f"./{path}"


def command(
    job: Dict[str, Any], rounds: int, concurrency: int, config: Path, pgn: Path, resume: bool
) -> List[str]:
    """Command line of fastchess for one turn.

    :param job: Entry of the queue.
    :param rounds: Total rounds to reach at the end of the turn (first turn only).
    :param concurrency: Games at the same time (first turn only).
    :param config: ``config.json`` of the match.
    :param pgn: Output PGN.
    :param resume: True to continue from ``config``.
    :return: Arguments, ``./fastchess`` first.
    """
    if resume:
        return ["./fastchess", "-config", f"file={config}", f"outname={config}"]
    return [
        "./fastchess",
        *["-engine", f"cmd={engine_path(job['uci'])}", "name=A", *job.get("a", [])],
        *[
            "-engine",
            f"cmd={engine_path(job.get('uci_b', job['uci']))}",
            "name=B",
            *job.get("b", []),
        ],
        *["-each", *job.get("each", DEFAULT_EACH)],
        *(ADJUDICATION if job.get("adjudicate") else []),
        *["-openings", f"file={job.get('openings', 'openings.epd')}", "format=epd", "order=random"],
        *["-pgnout", f"file={pgn}"],
        *sprt_arguments(job),
        *["-rounds", str(rounds), "-games", "2", "-concurrency", str(concurrency)],
        *[
            "-ratinginterval",
            "20",
            "-srand",
            str(job.get("srand", 1)),
            "-config",
            f"outname={config}",
        ],
    ]


def write_atomic(path: Path, text: str) -> None:
    """Write a file whole or not at all.

    This script runs alone on the worker (stdlib only, no ``PYTHONPATH``), so it cannot import
    ``chess_lab.atomic`` and keeps its own copy, with a temporary name unique to the process.

    :param path: Final file.
    :param text: Its contents.
    """
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        temporary.write_text(text)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def saved_config(job: Dict[str, Any], directory: Path) -> Optional[Dict[str, Any]]:
    """The ``config.json`` of the match of this job, saving ``job.json`` when it starts.

    :param job: Entry of the queue.
    :param directory: ``results/<name>``.
    :return: None when there is no match to resume.
    :raises ValueError: If the saved match is of another job or cannot be read.
    """
    config, saved = directory / "config.json", directory / "job.json"
    if saved.exists():
        before = json.loads(saved.read_text())
        if any(before.get(key) != job.get(key) for key in DEFINITION):
            raise ValueError("the saved match is of another job (job.json): use a new name")
    elif config.exists():
        raise ValueError("config.json without job.json: use a new name")
    else:
        write_atomic(saved, json.dumps(job, indent=1))
    return json.loads(config.read_text()) if config.exists() else None


def utcnow() -> datetime:
    """Current UTC time (``datetime.UTC`` does not exist in the Python 3.10 of the worker)."""
    return datetime.now(timezone.utc)  # noqa: UP017


def settle(
    state: Dict[str, Any],
    failed: bool,
    found: Dict[str, Any],
    capped: bool,
    stopping: bool = False,
) -> None:
    """Update the failures and the status of a job after a turn.

    :param state: Its state, changed in place.
    :param failed: True when fastchess failed without playing a round.
    :param found: Output of :func:`parse_log`.
    :param capped: True when the match reached ``max_rounds``.
    :param stopping: True when a clean stop was asked: fastchess was interrupted, not broken.
    """
    if failed and stopping:
        pass  # neither a failure nor a recovery
    elif failed:
        state["failures"] = state.get("failures", 0) + 1
        if state["failures"] >= MAX_FAILURES:
            state["status"] = "error"
    else:
        state["failures"] = 0
    if found["verdict"]:
        state["status"] = found["verdict"]
    elif capped:
        state["status"] = "cap"


def append_llr(path: Path, games: int, found: Dict[str, Any], status: str) -> None:
    """Append a line to ``llr.csv``, with its header when the file is new.

    :param path: ``results/<name>/llr.csv``.
    :param games: Games played so far.
    :param found: Output of :func:`parse_log`.
    :param status: Status of the job after the turn.
    """
    new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.writer(handle)
        if new:
            writer.writerow(["utc", "games", "llr", "elo", "err", "status"])
        writer.writerow(
            [
                utcnow().isoformat(timespec="seconds"),
                games,
                found["llr"],
                found["elo"],
                found["err"],
                status,
            ]
        )


class Queue:
    """The jobs, their state files and the turn loop."""

    def __init__(self, queue_file: Path, root: Path, chunk: int, concurrency: int) -> None:
        self.queue_file = queue_file
        self.root = root
        self.chunk = chunk
        self.concurrency = concurrency
        self.child: Optional[subprocess.Popen] = None
        self.stopping = False
        self.last_jobs: Optional[List[Dict[str, Any]]] = None

    def jobs(self) -> List[Dict[str, Any]]:
        """Jobs of the queue file; the last ones read while it cannot be read.

        :raises OSError: If it was never read; ``ValueError`` or ``KeyError`` if it was never valid.
        """
        try:
            self.last_jobs = json.loads(self.queue_file.read_text())["jobs"]
        except (OSError, ValueError, KeyError) as error:
            if self.last_jobs is None:
                raise
            self.log(f"unreadable queue, keeping the last one read: {error!r}")
        return self.last_jobs

    def state_file(self, name: str) -> Path:
        """``state.json`` of a job."""
        return self.root / "results" / name / "state.json"

    def state(self, name: str) -> Dict[str, Any]:
        """Saved state of a job (``running`` when it has none yet)."""
        path = self.state_file(name)
        return (
            json.loads(path.read_text()) if path.exists() else {"status": "running", "failures": 0}
        )

    def save_state(self, name: str, state: Dict[str, Any]) -> None:
        """Write the state of a job."""
        path = self.state_file(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomic(path, json.dumps(state, indent=1))

    def mark_error(self, name: str, reason: str) -> None:
        """Close a job as ``error`` (replacing a state file that cannot be read)."""
        self.log(f"{name}: {reason}")
        try:
            self.save_state(name, {"status": "error", "reason": reason})
        except OSError as error:
            self.log(f"{name}: cannot save its state: {error!r}")

    def is_running(self, job: Dict[str, Any]) -> bool:
        """True when the job has status ``running``; a job whose state fails is closed as ``error``."""
        name = job.get("name") if isinstance(job, dict) else None
        if not isinstance(name, str):
            self.log(f"job without a name: {job!r}")
            return False
        try:
            return self.state(name)["status"] == "running"
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.mark_error(name, f"unreadable state.json: {error!r}")
            return False

    def guarded_turn(self, job: Dict[str, Any]) -> None:
        """One turn that cannot take the other jobs down: its failure closes this job as ``error``."""
        try:
            self.turn(job)
        except (OSError, ValueError, KeyError, TypeError) as error:
            self.mark_error(job["name"], f"turn failed: {error!r}")

    def log(self, message: str) -> None:
        """Print a line with the UTC time."""
        line = f"{utcnow():%Y-%m-%d %H:%M:%S} {message}"
        print(line, flush=True)

    def turn(self, job: Dict[str, Any]) -> None:
        """One turn of one job: resume (or start) the match, then record the LLR and decide."""
        name = job["name"]
        directory = self.root / "results" / name
        directory.mkdir(parents=True, exist_ok=True)
        config = directory / "config.json"
        max_rounds = job.get("max_rounds", DEFAULT_MAX_ROUNDS)
        try:
            data = saved_config(job, directory)
        except ValueError as error:
            self.save_state(name, {**self.state(name), "status": "error", "reason": str(error)})
            self.log(f"{name}: {error}")
            return
        played = rounds_played(data) if data is not None else 0
        target = next_rounds(played, job.get("chunk_rounds", self.chunk), max_rounds)
        if data is not None:
            data["rounds"] = target
            write_atomic(config, json.dumps(data))
        code = self.play(job, target, directory, resume=data is not None)
        state = self.state(name)  # read after the match: it may have been closed meanwhile
        tail = (directory / "match.log").read_bytes()[-200_000:]
        found = parse_log(tail.decode("utf-8", "replace"))
        try:
            played_now = (
                rounds_played(json.loads(config.read_text())) if config.exists() else played
            )
        except ValueError as error:
            played_now = played
            state.update(status="error", reason=f"unreadable config.json: {error}")
        failed = code != 0 and played_now == played
        settle(state, failed, found, played_now >= max_rounds, self.stopping)
        if failed:
            # no new block was written: the figures in the log are those of an earlier turn
            found = {**found, "llr": None, "elo": None, "err": None}
        state.update(rounds=played_now, llr=found["llr"], elo=found["elo"], err=found["err"])
        self.save_state(name, state)
        append_llr(directory / "llr.csv", 2 * played_now, found, state["status"])
        self.log(
            f"{name}: {2 * played_now} games, LLR {found['llr']}, Elo {found['elo']} +/- {found['err']}, {state['status']}"
        )

    def play(self, job: Dict[str, Any], rounds: int, directory: Path, resume: bool) -> int:
        """Run fastchess for one turn, appending its output to ``match.log``.

        :param job: Entry of the queue.
        :param rounds: Rounds to reach (see :func:`command`).
        :param directory: ``results/<name>``.
        :param resume: True to continue from its ``config.json``.
        :return: Exit code of fastchess.
        """
        config, pgn = directory / "config.json", directory / "match.pgn"
        if resume and "concurrency" not in job:
            # fastchess resumes with the concurrency saved in config.json: put the round robin's there
            try:
                saved = json.loads(config.read_text())
            except (OSError, ValueError):
                saved = None
            if isinstance(saved, dict) and saved.get("concurrency") != self.concurrency:
                write_atomic(
                    config, json.dumps({**saved, "concurrency": self.concurrency}, indent=2)
                )
        with (directory / "match.log").open("ab") as out:
            self.child = subprocess.Popen(
                command(job, rounds, job.get("concurrency", self.concurrency), config, pgn, resume),
                cwd=self.root,
                stdout=out,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
            )
            if self.stopping:  # the signal came before ``child`` was set: forward it now
                self.child.send_signal(signal.SIGINT)
            code = self.child.wait()
        self.child = None
        return code

    def run(self) -> None:
        """Turns until no queued job has status ``running`` or a stop is asked."""
        stop_file = self.root / "results" / "STOP"
        while not self.stopping and not stop_file.exists():
            pending = [job for job in self.jobs() if self.is_running(job)]
            if not pending:
                self.log("queue finished")
                return
            for job in pending:
                if self.stopping or stop_file.exists():
                    break
                # removed or closed since the pass began: no turn
                name = job["name"]
                queued = {other.get("name") for other in self.jobs()}
                if name in queued and self.is_running(job):
                    self.guarded_turn(job)
        self.log("stopped")

    def interrupt(self, *_: Any) -> None:
        """Signal handler: ask fastchess to stop cleanly and leave the loop."""
        self.stopping = True
        if self.child is not None:
            self.child.send_signal(signal.SIGINT)


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point: run the queue until it is empty or a stop is asked."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("queue", type=Path, help="JSON file with the jobs")
    parser.add_argument(
        "--chunk-rounds", type=int, default=100, help="rounds (2 games each) per turn"
    )
    parser.add_argument("--concurrency", type=int, default=4, help="games at the same time")
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="folder with bin/, fastchess, openings.epd, results/",
    )
    args = parser.parse_args(argv)
    queue = Queue(args.queue.resolve(), args.root.resolve(), args.chunk_rounds, args.concurrency)
    signal.signal(signal.SIGTERM, queue.interrupt)
    signal.signal(signal.SIGINT, queue.interrupt)
    (queue.root / "results").mkdir(exist_ok=True)
    queue.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
