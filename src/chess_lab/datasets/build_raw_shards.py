#!/usr/bin/env python3
"""Convert the public Lichess evaluation database (CC0) into sharded raw Parquet files.

The input is the compressed file, either a local ``.zst`` (``--input``, e.g. downloaded with
``aria2c``) or a URL streamed over HTTP (``--url``). It is never stored by this script: it is
decompressed on the fly. Without ``--rows`` the whole file is converted. Output is split in
shards of ``--shard-rows`` lines (``part-00000.parquet``, ...); shards that already exist are
skipped (their lines are still decompressed, not parsed), so an interrupted run can be repeated
with the same options. Only legal standard-chess positions are kept (``chess.Board.is_valid``);
parsing and the legality check run in ``--workers`` processes.

    python -m chess_lab.datasets.build_raw_shards --input data/LichessPositions/lichess_db_eval.jsonl.zst
"""

import argparse
import io
import itertools
import multiprocessing
import os
import resource
import time
import urllib.request
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import pyarrow as pa
import zstandard

from chess_lab.datasets import raw_shards
from chess_lab.datasets.raw_shards import (
    DETECTION_SAMPLE,
    ShardWriter,
    detect_perspective,
    parse_chunk,
    read_metadata,
    shard_path,
)
from chess_lab.defaults import RAW_DIR, format_duration

DEFAULT_URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
#: Database lines per unit of work sent to a worker process.
CHUNK_LINES = 20_000
#: Seconds between progress lines.
PROGRESS_SECONDS = 60


class CountingReader(io.RawIOBase):
    """Wrap a binary stream and count the bytes read from it."""

    def __init__(self, stream):
        """Wrap ``stream``.

        :param stream: Binary file-like object.
        """
        self.stream = stream
        self.count = 0

    def readable(self) -> bool:
        """Report that the stream can be read.

        :return: Always True.
        """
        return True

    def readinto(self, buffer) -> int:
        """Read into ``buffer`` and count the bytes.

        :param buffer: Writable bytes-like object.
        :return: Number of bytes read.
        """
        read = self.stream.readinto(buffer)
        self.count += read or 0
        return read


def open_source(source: str):
    """Open a local file or a URL for binary reading.

    :param source: Path of a local file or ``http(s)``/``file`` URL.
    :return: Binary stream and its size in bytes (0 if unknown).
    """
    if "://" not in source:
        return open(source, "rb"), os.path.getsize(source)  # noqa: SIM115 (closed by the caller)
    response = urllib.request.urlopen(source, timeout=60)  # noqa: S310 (given by the user)
    return response, int(response.headers.get("Content-Length") or 0)


def read_chunks(lines, total: int):
    """Cut the next ``total`` lines (or the rest of the stream) in chunks.

    :param lines: Iterator of text lines.
    :param total: Maximum number of lines.
    :return: Generator of lists of lines.
    """
    while total > 0:
        chunk = list(itertools.islice(lines, min(CHUNK_LINES, total)))
        if not chunk:
            return
        total -= len(chunk)
        yield chunk


def parse_in_order(pool, chunks, window: int, min_depth: int = 0):
    """Parse chunks keeping the order, with at most ``window`` chunks in flight.

    :param pool: Process pool, or None to parse in this process.
    :param chunks: Iterable of lists of lines.
    :param window: Maximum number of chunks being parsed (bounds the memory).
    :param min_depth: Shallowest depth accepted; shallower lines count as unusable.
    :return: Generator of :func:`~chess_lab.datasets.raw_shards.parse_chunk` results.
    """
    pending = deque()
    for chunk in chunks:
        if pool is None:
            yield parse_chunk(chunk, min_depth)
            continue
        pending.append(pool.apply_async(parse_chunk, (chunk, min_depth)))
        if len(pending) >= window:
            yield pending.popleft().get()
    while pending:
        yield pending.popleft().get()


@dataclass
class Counts:
    """Database lines read so far and what became of them."""

    lines: int = 0
    kept: int = 0
    dropped: int = 0
    illegal: int = 0


class Progress:
    """Prints a progress line every ``seconds`` (and appends it to ``log_file``)."""

    def __init__(
        self,
        counts: Counts,
        counter: CountingReader,
        total_bytes: int,
        seconds: float,
        log_file: Path | None,
    ):
        """Report on ``counts`` and on the bytes read through ``counter``.

        :param counts: Lines of the conversion so far.
        :param counter: Reader of the compressed input.
        :param total_bytes: Size of the input in bytes (0 if unknown).
        :param seconds: Seconds between progress lines.
        :param log_file: File where the lines are also appended, or None.
        """
        self.counts, self.counter, self.total_bytes = counts, counter, total_bytes
        self.seconds, self.log_file = seconds, log_file
        self.start = self.last = time.perf_counter()

    def __call__(self, force: bool = False) -> None:
        """Print the progress line if ``seconds`` have passed since the last one, or if ``force``."""
        now = time.perf_counter()
        if not force and now - self.last < self.seconds:
            return
        self.last, elapsed = now, now - self.start
        c, done, total = self.counts, self.counter.count, self.total_bytes
        rate = done / elapsed
        eta = format_duration((total - done) / rate) if total and rate else "?"
        text = (
            f"{c.lines:>12,} lines  {done / 1e9:7.2f}/{total / 1e9:.2f} GB "
            f"({100 * done / max(total, 1):5.1f}%)  {rate / 1e6:6.2f} MB/s  "
            f"{c.lines / elapsed:8.0f} lines/s  elapsed {format_duration(elapsed)}  "
            f"ETA {eta}  kept {c.kept:,}  unusable {c.dropped:,}  illegal {c.illegal:,}"
        )
        print(text, flush=True)
        if self.log_file is not None:
            with self.log_file.open("a") as handle:
                handle.write(text + "\n")


def skip_shard(path: Path, lines, expected: int, counts: Counts, min_depth: int = 0) -> bool:
    """Skip a shard that an earlier run wrote whole: its lines are read, not parsed.

    :param path: Shard file.
    :param lines: Iterator of database lines, positioned at the start of the shard.
    :param expected: Lines the shard holds when whole.
    :param counts: Totals, to which the shard's are added.
    :param min_depth: Shallowest depth of this run; a shard written with another one is redone.
    :return: True if the shard was whole and its lines were skipped.
    """
    meta = read_metadata(path) if path.exists() else {}
    if meta.get("lines") != expected or meta.get("min_depth", 0) != min_depth:
        return False
    for _ in zip(range(expected), lines, strict=False):
        pass
    counts.lines += expected
    counts.kept += meta["kept"]
    counts.dropped += meta["dropped"]
    counts.illegal += meta.get("illegal", 0)
    return True


def convert_shard(
    path: Path,
    lines,
    expected: int,
    pool,
    window: int,
    min_depth: int,
    perspective: str | None,
    counts: Counts,
    report: Progress,
) -> tuple[int, str | None]:
    """Parse the next ``expected`` lines into the shard ``path``.

    :param path: Shard file.
    :param lines: Iterator of database lines, positioned at the start of the shard.
    :param expected: Lines the shard holds when whole.
    :param pool: Process pool, or None to parse in this process.
    :param window: Chunks being parsed at most (see :func:`parse_in_order`).
    :param min_depth: Shallowest depth kept.
    :param perspective: Perspective of cp and mate, or None to detect it on the first rows.
    :param counts: Totals, to which the shard's are added.
    :param report: Progress line, called after each chunk.
    :return: Lines read (fewer than ``expected`` if the stream ended) and the perspective.
    """
    with ShardWriter(path) as writer:
        return write_shard_lines(
            writer, lines, expected, pool, window, min_depth, perspective, counts, report
        )


def write_shard_lines(
    writer: ShardWriter,
    lines,
    expected: int,
    pool,
    window: int,
    min_depth: int,
    perspective: str | None,
    counts: Counts,
    report: Progress,
) -> tuple[int, str | None]:
    """Parse the next ``expected`` lines into ``writer`` (see :func:`convert_shard`).

    No shard is created if the stream has no more lines.

    :param writer: Open writer of the shard.
    :param lines: Iterator of database lines, positioned at the start of the shard.
    :param expected: Lines the shard holds when whole.
    :param pool: Process pool, or None to parse in this process.
    :param window: Chunks being parsed at most (see :func:`parse_in_order`).
    :param min_depth: Shallowest depth kept.
    :param perspective: Perspective of cp and mate, or None to detect it on the first rows.
    :param counts: Totals, to which the shard's are added.
    :param report: Progress line, called after each chunk.
    :return: Lines read and the perspective.
    """
    tables, buffered, sample = [], 0, []
    count = bad = bad_position = saved = 0
    for table, unusable, not_legal in parse_in_order(
        pool, read_chunks(lines, expected), window, min_depth
    ):
        count += table.num_rows + unusable + not_legal
        bad, bad_position = bad + unusable, bad_position + not_legal
        tables.append(table)
        buffered += table.num_rows
        if perspective is None:
            sample += table.to_pylist()
            if len(sample) >= DETECTION_SAMPLE:
                perspective = detect_perspective(sample[:DETECTION_SAMPLE])
        if buffered >= raw_shards.ROW_GROUP_SIZE:
            writer.write_table(pa.concat_tables(tables))
            saved, tables, buffered = saved + buffered, [], 0
        counts.lines += table.num_rows + unusable + not_legal
        report()
    if count == 0:
        writer.abort()
        return 0, perspective
    if perspective is None:
        perspective = detect_perspective(sample)
    if tables:
        writer.write_table(pa.concat_tables(tables))
    saved += buffered
    writer.close(
        {
            "perspective": perspective,
            "lines": count,
            "kept": saved,
            "dropped": bad,
            "illegal": bad_position,
            "min_depth": min_depth,
        }
    )
    counts.kept += saved
    counts.dropped += bad
    counts.illegal += bad_position
    return count, perspective


def fetch(
    source: str,
    rows: int | None,
    output_dir: Path,
    shard_rows: int,
    workers: int = 1,
    log_file: Path | None = None,
    progress_seconds: float = PROGRESS_SECONDS,
    min_depth: int = 0,
) -> dict:
    """Run the conversion and return the measurements.

    :param source: Path of a local ``.zst`` file or URL of the database.
    :param rows: Database lines to read (the first ones), or None for the whole file.
    :param output_dir: Directory for the shards.
    :param shard_rows: Database lines per shard.
    :param workers: Parsing processes (1 parses in this process).
    :param log_file: File where the progress lines are also appended.
    :param progress_seconds: Seconds between progress lines.
    :param min_depth: Shallowest depth kept; lines evaluated shallower count as unusable.
    :return: Measurement summary.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    start, cpu_start = time.perf_counter(), time.process_time()
    counts = Counts()
    existing = shard_path(output_dir, 0)
    perspective = read_metadata(existing).get("perspective") if existing.exists() else None
    raw, total_bytes = open_source(source)
    counter = CountingReader(raw)
    report = Progress(counts, counter, total_bytes, progress_seconds, log_file)
    pool = multiprocessing.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        reader = zstandard.ZstdDecompressor().stream_reader(io.BufferedReader(counter))
        lines = io.TextIOWrapper(reader, encoding="utf-8")
        index, ended = 0, False
        while rows is None or counts.lines < rows:
            expected = shard_rows if rows is None else min(shard_rows, rows - counts.lines)
            path = shard_path(output_dir, index)
            index += 1
            if skip_shard(path, lines, expected, counts, min_depth):
                report()
                continue
            count, perspective = convert_shard(
                path, lines, expected, pool, 2 * workers, min_depth, perspective, counts, report
            )
            if count < expected:
                ended = True
                break
    finally:
        if pool is not None:
            pool.terminate()
        raw.close()
    report(force=True)
    truncated = ended and total_bytes > 0 and counter.count < total_bytes
    wall, cpu = time.perf_counter() - start, time.process_time() - cpu_start
    size = sum(p.stat().st_size for p in output_dir.glob("part-*.parquet"))
    return {
        "lines": counts.lines,
        "kept": counts.kept,
        "dropped": counts.dropped,
        "illegal": counts.illegal,
        "perspective": perspective,
        "truncated": truncated,
        "wall_s": wall,
        "cpu_s": cpu,
        "compressed_mb": counter.count / 1e6,
        "parquet_bytes": size,
        "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }


def main() -> int:
    """Parse the options, run the conversion and print the measurements.

    :return: Process exit code.
    """
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--rows", type=int, default=None, help="lines to read (default: all)")
    parser.add_argument("--output-dir", type=Path, default=RAW_DIR)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--input", help="local .zst file")
    source.add_argument("--url", default=DEFAULT_URL)
    parser.add_argument("--shard-rows", type=int, default=1_000_000, help="lines per shard")
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count() or 1,
        help="parsing processes (default: all cores; the reading process uses ~0.2 of one)",
    )
    parser.add_argument("--log-file", type=Path, default=None, help="also append the progress")
    parser.add_argument("--progress-seconds", type=float, default=PROGRESS_SECONDS)
    parser.add_argument(
        "--min-depth", type=int, default=0, help="drop lines whose deepest evaluation is shallower"
    )
    args = parser.parse_args()

    m = fetch(
        args.input or args.url,
        args.rows,
        args.output_dir,
        args.shard_rows,
        args.workers,
        args.log_file,
        args.progress_seconds,
        args.min_depth,
    )
    print("\n== Measurements ==")
    print(f"lines read                  : {m['lines']:,}")
    print(f"kept / unusable / illegal   : {m['kept']:,} / {m['dropped']:,} / {m['illegal']:,}")
    print(f"perspective of cp and mate  : {m['perspective']}")
    print(
        f"wall time                   : {m['wall_s']:.1f} s  (main process cpu {m['cpu_s']:.1f} s)"
    )
    print(f"compressed read             : {m['compressed_mb']:.1f} MB")
    print(f"input throughput            : {m['compressed_mb'] / m['wall_s']:.2f} MB/s")
    print(f"parse rate                  : {m['lines'] / m['wall_s']:,.0f} lines/s")
    print(f"parquet size                : {m['parquet_bytes'] / 1e6:.1f} MB")
    print(f"bytes per position          : {m['parquet_bytes'] / max(m['kept'], 1):.1f}")
    print(f"peak memory (main process)  : {m['peak_rss_mb']:.0f} MB")
    if m["truncated"]:
        print(
            f"WARNING: the stream ended after {m['compressed_mb']:.1f} MB, before the whole input "
            "was read; repeat to resume."
        )
        return 1
    if args.rows is not None and m["lines"] < args.rows:
        print(f"WARNING: the stream ended after {m['lines']:,} lines; repeat to resume.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
