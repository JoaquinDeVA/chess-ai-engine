#!/usr/bin/env python3
"""Tune the search constants of a ``tune`` build by SPSA, one game pair per perturbation.

python spsa.py --engine bin/0123abcd4567/uci --dir results/spsa/pruning --pairs 30000

Standard library only, like the round robin: it runs on the worker beside ``fastchess`` and ``openings.epd``.
``--engine`` is a ``cargo build --profile tune --features tune`` binary; ``uci spsa`` gives each parameter its start, range,
final perturbation ``c_end`` and final step ratio ``r_end``. Each of the ``--concurrency`` workers moves every value by
``±c`` at random, plays one opening with both colours between the two sides at ``--nodes`` per move, and moves the values
by ``r · c · (wins − losses)`` towards the side that scored more. ``c`` and ``r`` shrink over ``--pairs`` as in fishtest,
so ``--pairs`` is fixed for the whole run.

``<dir>/state.json`` is saved after every pair: SIGINT or SIGTERM stop the games, and the same command resumes (it refuses
if what is tuned changed). Every ``--report-seconds`` it prints the progress and appends a row to ``<dir>/history.csv``.
"""

import argparse
import csv
import json
import math
import os
import random
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Callable, Dict, List, NamedTuple, Optional

ALPHA, GAMMA = 0.602, 0.101
# stability constant of the step schedule, as a fraction of the pairs
A_FRACTION = 0.1
MAX_FAILURES = 5
_FINISHED = re.compile(r"Finished game \d+ \((plus|minus) vs (?:plus|minus)\): (1-0|0-1|1/2-1/2)")
# endings that say the engine broke, not that it played badly
_BROKEN = re.compile(r"disconnect|stall|illegal move|loses on time", re.IGNORECASE)


class Param(NamedTuple):
    """One line of ``uci spsa``."""

    name: str
    start: float
    low: int
    high: int
    c_end: float
    r_end: float


def write_atomic(path: Path, text: str) -> None:
    """Write a file whole or not at all.

    This script runs alone on the worker (stdlib only, no ``PYTHONPATH``), so it cannot import
    ``chess_lab.atomic`` and keeps its own copy, with a temporary name unique to the process.
    """
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        temporary.write_text(text)
        os.replace(temporary, path)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def parse_params(text: str) -> List[Param]:
    """Parameters in the output of ``uci spsa`` (``name, int, value, min, max, c_end, r_end``).

    :raises ValueError: With the offending line if one cannot be parsed.
    """
    params = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            name, _, start, low, high, c_end, r_end = (field.strip() for field in line.split(","))
            params.append(
                Param(name, float(start), int(low), int(high), float(c_end), float(r_end))
            )
        except ValueError as error:
            raise ValueError(f"cannot parse the `uci spsa` line {line!r}: {error}") from error
    return params


def schedule(param: Param, k: int, pairs: int) -> "tuple[float, float]":
    """Perturbation ``c`` and ratio ``r`` of a parameter at pair ``k`` (from 1) of ``pairs``.

    At ``k = pairs`` they are ``c_end`` and ``r_end``.
    """
    stability = A_FRACTION * pairs
    c = param.c_end * (pairs / k) ** GAMMA
    a = param.r_end * param.c_end**2 * ((stability + pairs) / (stability + k)) ** ALPHA
    return c, a / c**2


def pair_score(output: str) -> Optional[int]:
    """Wins minus losses of ``plus`` in the output of one pair.

    :return: Between -2 and 2, or None unless both games ended by chess.
    """
    games = _FINISHED.findall(output)
    if len(games) != 2 or _BROKEN.search(output):
        return None
    score = 0
    for white, result in games:
        if result != "1/2-1/2":
            score += 1 if (result == "1-0") == (white == "plus") else -1
    return score


# (values of plus, values of minus, seed, worker) -> wins - losses of plus, or None
Play = Callable[[Dict[str, int], Dict[str, int], int, int], Optional[int]]


class Tuner:
    """The values being tuned and the pairs played, saved in ``state.json``.

    :param directory: Folder of the run.
    :param params: What is tuned.
    :param pairs: Game pairs of the whole run.
    :param definition: What the run measures; a saved run with another one is not resumed.
    :param play: Plays one pair.
    :param seed: Seed of the perturbations.
    """

    def __init__(
        self,
        directory: Path,
        params: List[Param],
        pairs: int,
        definition: Dict[str, object],
        play: Play,
        seed: int = 1,
    ) -> None:
        self.directory, self.params, self.pairs, self.play, self.seed = (
            directory,
            params,
            pairs,
            play,
            seed,
        )
        self.definition = {**definition, "pairs": pairs, "params": [list(p) for p in params]}
        directory.mkdir(parents=True, exist_ok=True)
        saved = directory / "state.json"
        if saved.exists():
            state = json.loads(saved.read_text())
            if state["definition"] != self.definition:
                raise ValueError(f"{saved} is of another run: use a new --dir")
            self.done, self.launched, self.values = (
                state["done"],
                state["launched"],
                state["values"],
            )
        else:
            self.done, self.launched = 0, 0
            self.values = {p.name: p.start for p in params}
        self.running, self.failures = 0, 0
        self.stopping = threading.Event()
        self.lock = threading.Lock()

    def claim(self) -> Optional["tuple[int, int, Dict[str, int]]"]:
        """Next pair to play: its index in the schedule, its seed and the values now."""
        with self.lock:
            if self.stopping.is_set() or self.done + self.running >= self.pairs:
                return None
            self.running += 1
            self.launched += 1
            return self.done + self.running, self.launched, dict(self.values)

    def step(self, worker: int = 0) -> bool:
        """Play one pair and move the values.

        :return: False when there is nothing left to play.
        """
        claimed = self.claim()
        if claimed is None:
            return False
        k, number, values = claimed
        rng = random.Random(self.seed * 1_000_003 + number)
        plus: Dict[str, int] = {}
        minus: Dict[str, int] = {}
        moves = {}
        for p in self.params:
            c, r = schedule(p, k, self.pairs)
            delta = rng.choice((-1, 1))
            moves[p.name] = r * c * delta
            for side, sign in ((plus, delta), (minus, -delta)):
                # stochastic rounding: the engine takes integers and the mean stays on the value
                value = math.floor(values[p.name] + sign * c + rng.random())
                side[p.name] = min(max(value, p.low), p.high)
        score = self.play(plus, minus, number, worker)
        with self.lock:
            self.running -= 1
            if score is None:
                if not self.stopping.is_set():
                    self.failures += 1
                    if self.failures >= MAX_FAILURES:
                        self.stopping.set()
                return True
            self.failures = 0
            for p in self.params:
                moved = self.values[p.name] + moves[p.name] * score
                self.values[p.name] = min(max(moved, p.low), p.high)
            self.done += 1
            self.save()
        return True

    def save(self) -> None:
        """Write ``state.json`` whole or not at all."""
        state = {
            "definition": self.definition,
            "done": self.done,
            "launched": self.launched,
            "values": self.values,
        }
        write_atomic(self.directory / "state.json", json.dumps(state, indent=1))

    def report(self, rate: float) -> str:
        """Progress line; also appended to ``history.csv``.

        :param rate: Pairs per second of this launch.
        """
        with self.lock:
            done, values = self.done, dict(self.values)
        path = self.directory / "history.csv"
        new = not path.exists()
        with path.open("a", newline="") as handle:
            writer = csv.writer(handle)
            if new:
                writer.writerow(["time", "pairs", *values])
            writer.writerow(
                [time.strftime("%F %T"), done, *(f"{value:.2f}" for value in values.values())]
            )
        left = f"{(self.pairs - done) / rate / 3600:.1f} h left" if rate > 0 else "rate unknown"
        shown = " ".join(f"{name}={value:.2f}" for name, value in values.items())
        return (
            f"{time.strftime('%T')} pairs {done:,}/{self.pairs:,} ({done / self.pairs:.1%}), "
            f"{2 * rate:.2f} games/s, {left} | {shown}"
        )

    def run(self, concurrency: int, report_seconds: float) -> None:
        """Play until every pair is done or a stop is asked."""

        def work(worker: int) -> None:
            while self.step(worker):
                pass

        started, first = time.monotonic(), self.done
        threads = [threading.Thread(target=work, args=(i,)) for i in range(concurrency)]
        for thread in threads:
            thread.start()
        while any(thread.is_alive() for thread in threads):
            deadline = time.monotonic() + report_seconds
            for thread in threads:
                thread.join(max(0.0, deadline - time.monotonic()))
            elapsed = max(time.monotonic() - started, 1e-9)
            with self.lock:
                done = self.done
            print(self.report((done - first) / elapsed), flush=True)


class Fastchess:
    """Plays one pair per call; each worker has its own folder for the files of fastchess."""

    def __init__(
        self, fastchess: Path, engine: Path, openings: Path, directory: Path, nodes: int
    ) -> None:
        self.fastchess, self.engine, self.openings = fastchess, engine, openings
        self.directory, self.nodes = directory, nodes
        self.children: Dict[int, subprocess.Popen] = {}
        self.stopped = False
        self.lock = threading.Lock()

    def command(self, plus: Dict[str, int], minus: Dict[str, int], seed: int) -> List[str]:
        """Command line of the pair."""
        engines = []
        for name, values in (("plus", plus), ("minus", minus)):
            options = [f"option.{key}={value}" for key, value in values.items()]
            engines += ["-engine", f"cmd={self.engine}", f"name={name}", *options]
        # the clock is only a guard against a hung game: the node count decides every move
        each = ["-each", "tc=60+1", f"nodes={self.nodes}", "proto=uci", "option.Hash=16"]
        openings = ["-openings", f"file={self.openings}", "format=epd", "order=random"]
        return [
            str(self.fastchess),
            *engines,
            *each,
            *openings,
            *["-rounds", "1", "-games", "2", "-concurrency", "1", "-srand", str(seed)],
        ]

    def __call__(
        self, plus: Dict[str, int], minus: Dict[str, int], seed: int, worker: int
    ) -> Optional[int]:
        """Play the pair; see :data:`Play`."""
        folder = self.directory / f"worker{worker}"
        folder.mkdir(exist_ok=True)
        # the check and the registration are one step: ``stop`` cannot slip between them
        with self.lock:
            if self.stopped:
                return None
            child = subprocess.Popen(
                self.command(plus, minus, seed),
                cwd=folder,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                text=True,
                errors="replace",
                start_new_session=True,
            )
            self.children[worker] = child
        output, _ = child.communicate()
        with self.lock:
            del self.children[worker]
        score = pair_score(output)
        if score is None and not self.stopped:
            (folder / "failed.log").write_text(output)
            print(f"pair {seed} failed: see {folder / 'failed.log'}", flush=True)
        return score

    def stop(self) -> None:
        """SIGINT to the games running (never SIGKILL)."""
        with self.lock:
            self.stopped = True
            children = list(self.children.values())
        for child in children:
            child.send_signal(signal.SIGINT)


def main(argv: Optional[List[str]] = None) -> int:
    """Entry point: tune until the pairs are played or a stop is asked."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--engine", type=Path, required=True, help="uci built with the tune feature"
    )
    parser.add_argument("--dir", type=Path, required=True, help="folder of the run")
    parser.add_argument(
        "--pairs", type=int, required=True, help="game pairs of the whole run (fixed)"
    )
    parser.add_argument("--concurrency", type=int, default=6, help="pairs at the same time")
    parser.add_argument("--nodes", type=int, default=25_000, help="nodes per move")
    parser.add_argument("--only", help="comma-separated parameter names (default: all)")
    parser.add_argument("--fastchess", type=Path, default=Path("fastchess"))
    parser.add_argument("--openings", type=Path, default=Path("openings.epd"))
    parser.add_argument("--report-seconds", type=float, default=60.0)
    args = parser.parse_args(argv)
    if args.pairs <= 0:
        parser.error("--pairs must be greater than 0")
    engine = args.engine.resolve()
    hint = "is it a `cargo build --profile tune --features tune` binary?"
    try:
        listed = subprocess.run([str(engine), "spsa"], capture_output=True, text=True, check=True)
    except OSError as error:
        parser.error(f"cannot run {engine}: {error}")
    except subprocess.CalledProcessError as error:
        parser.error(f"`{engine} spsa` failed ({error.returncode}); {hint}\n{error.stderr}")
    try:
        params = parse_params(listed.stdout)
    except ValueError as error:
        parser.error(f"{error}; {hint}")
    if not params:
        parser.error(f"`{engine} spsa` listed no parameters; {hint}")
    if args.only:
        wanted = args.only.split(",")
        unknown = sorted(set(wanted) - {p.name for p in params})
        if unknown:
            parser.error(f"unknown parameters: {', '.join(unknown)}")
        params = [p for p in params if p.name in wanted]
    directory = args.dir.resolve()
    play = Fastchess(
        args.fastchess.resolve(), engine, args.openings.resolve(), directory, args.nodes
    )
    definition = {"engine": str(engine), "nodes": args.nodes, "openings": args.openings.name}
    try:
        tuner = Tuner(directory, params, args.pairs, definition, play)
    except ValueError as error:
        parser.error(str(error))

    def interrupt(*_: object) -> None:
        tuner.stopping.set()
        play.stop()

    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    print(
        f"SPSA of {len(params)} parameters, {args.pairs:,} pairs at {args.nodes:,} nodes, "
        f"{args.concurrency} at a time; {tuner.done:,} already played",
        flush=True,
    )
    tuner.run(args.concurrency, args.report_seconds)
    rounded = " ".join(f"{name}={round(value)}" for name, value in tuner.values.items())
    print(f"{'finished' if tuner.done >= args.pairs else 'stopped'}: {rounded}", flush=True)
    return 0 if tuner.done >= args.pairs else 1


if __name__ == "__main__":
    sys.exit(main())
