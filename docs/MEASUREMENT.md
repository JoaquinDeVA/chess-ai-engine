# How a change is measured

> **What it is:** The methodology used to decide whether a search or evaluation change is kept: paired-opening engine matches with `fastchess`, SPRT bounds, anti-peeking rules, A/A calibration, and speed benchmarks.
>
> **Read it when:** You are about to test a search change or a candidate network, or want to interpret an Elo interval or LLR in [Results](RESULTS.md).

## Why games

Node counts and time per move show what a change costs, not whether the engine plays better. A change can search fewer nodes, reach greater depth, and still lose: an early late-move-reductions implementation searched half a ply deeper and scored 48.76 % against the engine without it. Every strength claim is therefore judged by games against the current engine, while node and depth counts only explain the result.

## The instrument

- **Two builds of the same engine.** `fastchess` plays engine A (the binary with the change) against engine B (the baseline binary), or one binary against itself with a different UCI option such as `Model`. Everything else is held constant: hardware, time control, `Hash`, and thread count.
- **Paired openings.** Every game starts from a position in an opening EPD suite and every position is played twice with colours swapped, so an imbalanced opening favours both sides equally. Each pair scores `0`, `½`, `1`, `1½`, or `2` points for A.
- **Time control vs fixed nodes.** At a time control (for example `tc=10+0.2`) the result includes speed: a change that slows down each node must earn that cost back in quality. At a fixed node count (for example `nodes=190000`) speed plays no part and evaluation or search quality alone is compared.
- **Dedicated idle host.** Timed matches are run on an otherwise idle multi-core machine so that the clock of one game is not disturbed by unrelated load.

## Reading a result

`fastchess` prints a summary block at each rating interval and at the end of a match, such as this block from the A/A match `aa_s12`:

```text
Elo: 9.04 +/- 25.04, nElo: 11.01 +/- 30.45
Games: 500, Wins: 227, Losses: 214, Draws: 59, Points: 256.5 (51.30 %)
Ptnml(0-2): [37, 16, 129, 33, 35], WL/DD Ratio: 24.80
LLR: 0.28 (9.5%) (-2.94, 2.94) [-5.00, 0.00]
```

- **Score and Elo.** A scored 51.30 %; the corresponding Elo estimate is +9.04 with a 95 % confidence interval of ±25.04. An interval containing 0 does not separate the two engines.
- **Pentanomial.** Across 250 opening pairs, 37 scored `0` for A, 16 scored `½`, 129 scored `1`, 33 scored `1½`, and 35 scored `2`. Variance is computed over pairs rather than individual games because the two games of an opening are not independent.
- **LLR.** Progress of the sequential probability ratio test (next section).

## The SPRT

A fixed game count is either too small to resolve a modest gain or unnecessarily large for a clear one. The sequential probability ratio test (SPRT) runs until the evidence favours one of two hypotheses:

- **H0:** A is `elo0` Elo stronger than B (for non-regression tests `elo0 = −5`: A is 5 Elo weaker; for gain tests `elo0 = 0`).
- **H1:** A is `elo1` Elo stronger than B (`elo1 = 0` for non-regression; `elo1 = 5` for gain tests).

After each pair, `fastchess` updates the log-likelihood ratio (LLR): how much more likely the observed pairs are under H1 than under H0. With error rates `alpha = beta = 0.05`, the stopping bounds are `ln(0.05 / 0.95) = −2.94` and `ln(0.95 / 0.05) = +2.94`. Crossing −2.94 accepts H0; crossing +2.94 accepts H1. A preset round cap ends a match that crosses neither bound, indicating that the true difference is smaller than the test can resolve within that budget.

**Worked example:** an early late-move-reductions test at 20,000 nodes per move (`[−5, 0]`). A scored slightly below 49 % from the start and the LLR fell steadily:

| Games | 200 | 2,200 | 4,200 | 6,200 | 8,200 | 10,200 | 10,244 |
|---|---:|---:|---:|---:|---:|---:|---:|
| LLR | −0.19 | −0.67 | −1.16 | −1.65 | −2.13 | −2.62 | −2.94 |

At 10,244 games the LLR crossed −2.94 and the match stopped with H0 accepted (48.76 %, −8.6 ± 6.1 Elo), with a 5 % false-rejection rate.

Required sample size grows with the square of the desired precision: the 500-game A/A matches below have intervals near ±25 Elo, so ±5 Elo requires roughly 25 times as many games (~12,000 games, or 6,000 rounds).

## Stopping before the verdict

The 95 % interval printed by `fastchess` is a fixed-sample interval: its 5 % false-positive rate holds only when checked once at a sample size chosen in advance. Checking the interval repeatedly and stopping as soon as it excludes 0 turns it into a different test that rejects equal engines far more often than 5 % of the time. The SPRT exists precisely to control sequential error.

**Monte Carlo simulation (10,000 matches per row, seed 0):** Two equal engines (true Elo 0), 40 % draw rate, two games per round, two-sided normal 95 % interval on the mean round score checked from round 20 onward, stopping at the first look that excludes 0:

| `max_rounds` | One look, at the end | A look every 100 rounds | A look every 10 rounds |
|---:|---:|---:|---:|
| 500 | 5.4 % | 18.0 % | 32.3 % |
| 1,000 | 4.9 % | 23.5 % | 37.8 % |
| 3,000 | 5.0 % | 32.3 % | 45.8 % |
| 6,000 | 5.4 % | 37.6 % | 50.6 % |

At a 70 % draw rate the false-positive rates stay within 1 percentage point (4.9–5.4 % with one look, 18.1–37.4 % every 100 rounds, 32.7–49.6 % every 10 rounds). Mean stopping time among stopped matches ranges from 306 games (cap 500 rounds) to 2,457 games (cap 6,000 rounds). Binomial standard error at 10,000 simulated matches is ±0.4 percentage points near 5 % (±1.0 at 50 %).

Accordingly, a match has a valid verdict only in two cases:

- the SPRT crosses H0 or H1 (±2.94); or
- a fixed `max_rounds` chosen **before** the match starts is reached and read once at the end.

A match stopped manually because its running interval excluded 0 is **no verdict**—at most a hint motivating a full run. Older rows in [Results](RESULTS.md) closed before this rule are marked *interval at stop* and are not counted as 5 %-level evidence.

## The A/A check

Before trusting the setup, the same engine plays itself under real test conditions. The expected score is 50 % with an interval covering 0, and the SPRT should not cross H0; a systematic skew would reveal bias in the openings, pairing, or execution environment.

Three A/A matches at `tc=10+0.1`, `Hash=16`, SPRT `[−5, 0]`, 3 concurrent games (seeds 11, 12, and 13; `fastchess` options for `aa_s12`: `-each tc=10+0.1 proto=uci option.Hash=16 -sprt elo0=-5 elo1=0 alpha=0.05 beta=0.05 model=normalized -rounds 250 -games 2 -concurrency 3 -ratinginterval 20 -srand 12`):

| Match | Games | Score | Elo (95 %) | LLR | Verdict |
|---|---:|---:|---:|---:|---|
| `aa_s11` | 400 counted | 50.5 % | +3.5 ± 26.8 | +0.11 | No bound crossed |
| `aa_s12` | 500 | 51.3 % | +9.0 ± 25.0 | +0.28 | No bound crossed |
| `aa_s13` | 500 | 50.7 % | +4.9 ± 23.9 | +0.18 | No bound crossed |

All three intervals contain 0 and none approached −2.94. At a fixed node count, an A/A match is trivial because the single-threaded engine is deterministic: both games of every pair are identical with colours swapped, yielding 1–1 on every pair (0.00 ± 0.00 Elo over 16 and 32 games). Variance in fixed-node matches arises solely from differences between A and B.

## Time controls and fixed nodes

Because resolving ±5 Elo requires roughly 12,000 games, match cost scales directly with game duration:

| Level | Control | Purpose |
|---|---|---|
| Screening | `tc=10+0.1` or `tc=10+0.2`, SPRT `[−5, 0]` / `[0, 5]` | Routine verification of search and network changes |
| Confirmation | `tc=60+0.6` or `tc=60+1`, SPRT `[0, 5]` | Longer-horizon validation for candidates that pass screening |
| Reference | `tc=600+5` | External strength benchmarking, not per-change testing |

**Fixed nodes favour node-saving changes.** Under an equal node budget, a change that prunes more searches deeper at no time penalty. A change that loses at equal nodes will not win at equal time unless it also makes each node cheaper; conversely, a win at fixed nodes proves nothing about timed play until confirmed under a clock. Fixed nodes are therefore a quality filter, never the final verdict for a slower evaluation or search change.

## Speed benchmarks: bench and ttd

Two built-in CLI subcommands measure search speed and tree identity without playing games:

- `uci bench [depth]` searches a fixed set of positions with a single thread and prints deterministic node counts and nodes per second. It serves as the search fingerprint: a pure speed optimization must preserve the exact node count.
- `uci ttd <depth> <positions> [limit_s]` searches every FEN in `<positions>` (`#` starts a comment) to `<depth>` with one thread and fresh memory, printing per-position nodes and time, median time, and (when enabled) search diagnostics: branching factor, quiescence node share, first-move and killer cutoff rates, table hits, and evictions. The standard 20-position middlegame suite is `bench/middlegame.epd`.

Both subcommands use the engine's 64 MB lock-free transposition table; `uci bench` clears it outside its timer so initial memory touch is excluded.

```bash
cargo build --release --bin uci && ./target/release/uci ttd 9 bench/middlegame.epd
```

Detailed diagnostic counters beyond nodes and depth are compiled out by default; enable them with `--features search-diagnostics`. In an alternated 12-run check on `uci ttd 9 bench/middlegame.epd 30`, node counts were identical (`3,989,480`) and throughput showed no measurable overhead (`1,010,980` nodes/s before gating, `1,007,256` default [−0.4 % ± 0.6 %], `1,014,098` with diagnostics [+0.3 % ± 0.5 %]).

For historical context, the initial `0f1fff3` baseline with the lock-free table (only table since `621d0c2`, retired width-32 network) completed depth 9 on 20/20 positions in `118,614,205` nodes (median `4.58 s`, `974,990` nodes/s; compared to `122,806,437` nodes, `4.30 s`, `1,006,294` nodes/s, branching factor `2.70`, quiescence `22.0 %`, TT hits `3.9 %` before the lock-free rewrite).

## How to measure a change

1. Build the candidate binary (`cargo build --release --bin uci`) and prepare a balanced opening EPD suite.
2. Build the baseline commit in a separate worktree (for example `git worktree add /tmp/base HEAD~1 && cargo build --manifest-path /tmp/base/Cargo.toml --release --bin uci`): the search has no runtime technique switches, so changes are measured binary against binary.
3. Run an SPRT with `fastchess` (`[−5, 0]` for a simplification/removal, `[0, 5]` for an addition):

   ```bash
   fastchess -engine cmd=target/release/uci name=A \
       -engine cmd=/tmp/base/target/release/uci name=B \
       -each proto=uci tc=10+0.2 option.Hash=16 \
       -openings file=<openings.epd> format=epd order=random \
       -sprt elo0=0 elo1=5 alpha=0.05 beta=0.05 model=normalized \
       -rounds 6000 -games 2 -concurrency 8 -srand 21
   ```

4. Record the final `fastchess` block, conditions, and verdict in [Results](RESULTS.md) and [CHANGELOG.md](../CHANGELOG.md).

## Loading models and screening networks

`uci` embeds `net_pst_threats_kb8_w128_ob8_both@e100` as its default fallback and loads external `schema 4` networks at runtime without recompiling:

- **Package directory (`ModelsDir` / `CHESS_MODELS_DIR`):** Set `setoption name ModelsDir value <dir>` (or export `CHESS_MODELS_DIR=<dir>`) and select a model package by folder name with `setoption name Model value <spec>`. The engine loads `<dir>/<spec>/model.json`.
- **Direct file path:** `setoption name Model value /path/to/model.json` loads a `schema 4` JSON file directly. Setting `Model` back to `net_pst_threats_kb8_w128_ob8_both@e100` restores the embedded network.
- **Verification:** The UCI command `eval` prints the static evaluation of the current position. Every network uses the incremental accumulator; the 5 threat inputs are computed at each leaf and account for most of the evaluation cost. The engine reads networks matching the current input family (6,144 piece-square king-bucket + 5 threat inputs); accumulator width and output-bucket count are read from the file.

**Screening a candidate network.** Lower validation loss does not guarantee stronger play: `net_ctx_mpk_w128_both@e15` beat its baseline on validation loss yet lost −104.9 ± 23.7 Elo at `10+0.2` ([Results](RESULTS.md#evaluation-progression)). Candidates are therefore screened with quality and speed separated:

1. **Speed:** Measure nodes per second with `uci bench 5 <model.json>` and `uci ttd`.
2. **Quality at fixed nodes:** Play a fixed-node match at `nodes=190000` (with a generous safety clock such as `tc=60+1` solely to prevent hung games). The 190,000-node budget matches the empirical median nodes per move of `net_pst_threats_w128_ob8_both@e100-lr1e-3` at `10+0.2`: `192,302` nodes over `9,199` non-mate moves across 56 self-play games (`Hash=16`, quartiles `128,876` and `298,489`, median `0.214 s/move`).
3. **Timed SPRT:** Only candidates whose fixed-node interval is not below 0 and whose speed cost is justified advance to a timed `fastchess` SPRT.

Since `e91f436` (2026-12-05), `go nodes N` bounds the total nodes of the entire move (single-threaded; with multiple threads, helper threads add theirs). Earlier fixed-node matches (such as the 135,000-node runs in [Results](RESULTS.md)) bounded each deepening iteration individually and are not directly comparable on node budget.
