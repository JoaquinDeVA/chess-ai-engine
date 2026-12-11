# Changelog

Every behaviour change (`feat`, `fix`, `perf`, retirements) is one row: date, commit, change, the metric measured and its
value before → after with the percentage change. Refactors, tests and documentation are counted at the end of each
milestone. Milestones are dated; no git tags exist. The newest are first.

How the numbers were measured (all single thread unless stated; `docs/MEASUREMENT.md` has the procedure):

- **ttd 9 / ttd 11**: `uci ttd <depth> rust/bench/middlegame.epd 30` — nodes and time to fixed depth over the 20 middlegame
  positions. Nodes are deterministic with one thread, so the change in nodes is exact; time is the median of alternated runs.
- **bench**: `uci bench` (the `bench 5`/`bench 6` variants search to that depth) — nodes per second, median of alternated runs.
- **Elo SPRT**: fastchess matches with a sequential probability ratio test; the bounds, games and time control are in the
  metric; the full table is in `docs/RESULTS.md`. «No verdict» means the test was stopped before it reached a bound.
- Rows measured on 2026-11-14 compare the parent commit with the commit, 6 alternated runs of each (3 for `7fd40b5` and
  `ac56301`, whose tree has no pruning and takes two minutes per run), on a laptop; differences under about 2 % in nodes
  per second are within the noise of that machine.
- «estimated» marks a figure taken from a single run; «not measured» means no benchmark or match exists for the change.


## [5.0.0] - 2026-12-11

The Rust UCI core is now its own repository (`chess_core` 5.0.0). The Python window and the training laboratory live in
sibling repositories and talk to the engine only through the UCI binary and a model directory.

- **Separation.** PyO3/maturin bindings, the GUI and the `pst_threats_kpz` feature set are removed. The search tree is
  unchanged: `uci bench 1` still searches 58,087 nodes.
- **Model loading frontier.** A model is a directory `<model-dir>/<spec>/` with `model.json` (explicit `schema 3`) and
  `card.json`. The new UCI option `ModelsDir` (or the `CHESS_MODELS_DIR` environment variable) names the directory and
  `Model` selects a package by folder; the embedded network stays as the fallback.
- **CLI subcommands.** `uci schema` prints the feature schema, `uci encode [--stream]` encodes FENs to the network
  inputs and `uci eval-batch <model> [--format bin|text]` scores FENs with a network and reports the time per row.
- **Ponder and clock.** `Ponder` adds a time bonus to the search, and `info string clock` reports the time budget used.
- **Fix.** Positions covered by the endgame tablebases no longer lose the mate: the search keeps the mating line
  (`audit/mate-en-tablas`).
- **CI/CD.** Releases publish two Linux binaries, `x86-64-v3` (AVX2/BMI2) and a portable `x86-64` baseline, and a weekly
  workflow refreshes the Lichess bot statistics shown in the README.

## Unreleased

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-12-10 | `48e9944` | fix | Futility pruning no longer skips the quiet moves while every move searched so far is mated or lost in the tables, which returned that loss as the value of the node | `uci bench 1` nodes<br>`uci ttd 12 rust/bench/middlegame.epd 30` nodes<br>Elo SPRT [−5, 0] against `3b58758`, stopped at 800 rounds / 1,600 games | 58,087 → 58,087<br>11,620,513 → 11,620,514<br>+9.1 ± 11.6 (LLR +1.05, no verdict) | 0 %<br>0 %<br>— |
| 2026-12-10 | `d59a4bb` | perf | A transposition table slot takes 16 bytes instead of 32, so the same `Hash` holds twice the entries | `uci bench 1` nodes<br>`uci ttd 12 rust/bench/middlegame.epd 30` nodes<br>Elo SPRT [−5, 0] against `3b58758`, stopped at 800 rounds / 1,600 games | 58,087 → 58,087<br>11,258,294 → 11,620,513<br>+10.4 ± 12.2 (LLR +1.13, no verdict) | 0 %<br>+3.2 %<br>— |
| 2026-12-10 | `f089b3c` | fix | `setoption` with an empty `Tablebase` or `Book` value turns it off, changing `Tablebase` or `Model` clears the transposition table, and a root drawn by the 50-move or repetition rule keeps `searchmoves` (with `8d8a91f`) | `uci bench 1` nodes<br>nodes per second (`uci bench 3`, single run, estimated) | 58,087 → 58,087<br>2.14 M → 2.26 M | 0 %<br>— |
| 2026-12-10 | `7083b63` | perf | The accumulator changes are inlined and the quiescence move picker is built in place; the search tree is identical | `uci bench 1` nodes<br>`uci ttd 12 rust/bench/middlegame.epd 30` nodes<br>nodes per second, gain over the previous commit | 58,087 → 58,087<br>11,258,294 → 11,258,294<br>2.38 M → 2.48 M | 0 %<br>0 %<br>+3.9 % |
| 2026-12-10 | `93e4ac3` | perf | At depth one only the captures are listed, and the move picker is filled in place; the search tree is identical | `uci bench 1` nodes<br>`uci ttd 12 rust/bench/middlegame.epd 30` nodes<br>nodes per second, gain over the previous commit | 58,087 → 58,087<br>11,258,294 → 11,258,294<br>2.20 M → 2.39 M | 0 %<br>0 %<br>+8.6 % |
| 2026-12-10 | `ef5a58d` | perf | The quiescence move list is filled in place instead of copied; the search tree is identical | `uci bench 1` nodes<br>`uci ttd 12 rust/bench/middlegame.epd 30` nodes<br>nodes per second, gain over the previous commit | 58,087 → 58,087<br>11,258,294 → 11,258,294<br>— | 0 %<br>0 %<br>+1.5 % |
| 2026-12-10 | `3e9b42e` | perf | Move selection keeps the best key at hand; the search tree is identical | `uci bench 1` nodes<br>`uci ttd 12 rust/bench/middlegame.epd 30` nodes<br>nodes per second, gain over the previous commit | 58,087 → 58,087<br>11,258,294 → 11,258,294<br>— | 0 %<br>0 %<br>+1.5 % |
| 2026-12-10 | `4ef9e07` | perf | The move picker is built without the intermediate grouping pass; the search tree is identical | `uci bench 1` nodes<br>`uci ttd 12 rust/bench/middlegame.epd 30` nodes<br>nodes per second, gain over the previous commit | 58,087 → 58,087<br>11,258,294 → 11,258,294<br>— | 0 %<br>0 %<br>+3.5 % |
| 2026-12-10 | `f903256` | perf | The quiet moves that futility pruning skips are no longer ordered; the search tree is identical | `uci bench 1` nodes<br>`uci ttd 12 rust/bench/middlegame.epd 30` nodes<br>nodes per second, gain over the previous commit | 58,087 → 58,087<br>11,258,294 → 11,258,294<br>— | 0 %<br>0 %<br>+5.3 % |
| 2026-12-10 | `65d72cf` | perf | The moves of a node are passed by reference; the search tree is identical | `uci bench 1` nodes<br>`uci ttd 12 rust/bench/middlegame.epd 30` nodes per second, measured together with `817f830` | 58,087 → 58,087<br>within layout noise | 0 %<br>−0.69 % |
| 2026-12-10 | `817f830` | fix | Positions with more material than a game allows no longer panic the engine, neither in the null move nor in move ordering (up to 270 legal moves) | `uci bench 1` nodes<br>`uci ttd 12 rust/bench/middlegame.epd 30` nodes per second, measured together with `65d72cf` | 58,087 → 58,087<br>within layout noise | 0 %<br>−0.69 % |
| 2026-12-09 | `3b58758` | perf | Killer moves are quiet moves only, and quiet promotions are ordered with the noisy moves | `uci bench 1` nodes<br>Elo SPRT [−5, 0] against `6f55e63`, stopped at 1,195 rounds / 2,390 games | 53,349 → 58,087<br>+13.7 ± 9.8 (LLR +2.16, no verdict) | +8.9 %<br>— |
| 2026-12-09 | — | fix | Laboratory writes are atomic with unique temporary names (`atomic.py`, raw shards, dataset builders, `roundrobin.py`, `spsa.py`): two writers or an interrupted run no longer leave a half-written or clobbered file | not measured | — | — |
| 2026-12-09 | — | fix | Model, card and loader hardening: `save()` in `definitions.py` rejects `NaN` weights and validates before it overwrites a model, `target.py` and `defaults.py` checks, the card directory no longer counts as a dirty tree in `cards.py`, and `loader.py` rejects path traversal in model names | not measured | — | — |
| 2026-12-09 | — | fix | Dataset and sidecar fixes: `sidecar.iter_batches` keeps the native pandas 3.0 dtypes, `knodes` is clamped to int32, `build_raw_shards` records `min_depth` in the shard metadata and detects a truncated stream, `fen_key` is normalised in `split_index`, `check_opening_book --prune`, `build_openings` and `build_book_suite`, Stockfish labelling isolates each `game=fen`, and one `mate_score` helper is shared | not measured | — | — |
| 2026-12-09 | — | fix | Training and pipeline fixes: `--no-cache` is propagated and forces an uncached calibration, `effort.search` survives a divergent trial, cards are written before checkpoints are unlinked, a corrupt cache or checkpoint is recovered instead of aborting, and `pipeline.sh` invalidates stale stages and passes `--checkpoint` through | not measured | — | — |
| 2026-12-09 | — | fix | Measurement fixes: `roundrobin.py` stops cleanly and isolates the error of each job, `spsa.py` has a stop lock and validates its input, `book_exits.py` handles empty and identical games, `report.py` orders its markers and adds an accuracy footnote, `judge.py` and `evaluate.py` give error context and guard against an empty sample, `split_leakage.py` reuses the cached sample, and `search_speed.py` takes `--engine` and skips comments and terminal positions | not measured | — | — |
| 2026-12-09 | `66c4cfb` | feat | Probe endgame tablebases inside the search tree and report `tbhits`; without tables the tree is the same | `uci bench 1` nodes (no tables)<br>Elo SPRT [0, 5] against the SPSA base, stopped at 2,600 rounds / 5,200 games | 91,665 → 91,665<br>+5.08 ± 6.89 (LLR +0.96, no verdict) | 0 %<br>— |
| 2026-12-09 | `983dbba` | perf | Under a repetition in the history, the transposition table still orders the node with its move but does not cut it | `uci bench 1` nodes<br>Elo SPRT [0, 5] against the SPSA base, stopped at 2,689 rounds / 5,378 games | 91,665 → 91,665<br>+8.27 ± 6.66 (LLR +2.01, no verdict) | 0 %<br>— |
| 2026-12-09 | `3cc861a` | perf | SPSA-tuned pruning constants in `rust/src/search/params.rs` | `uci bench 1` nodes<br>Elo SPRT [0, 5] against the previous series, stopped at 2,900 rounds / 5,800 games | 91,665 → 53,349<br>+4.79 ± 6.65 (LLR +0.95, no verdict) | −41.8 %<br>— |
| 2026-12-09 | `ca3e4fc` | fix | Harden the core evaluation (`NaN`/`Inf`, width 0, more than 32 pieces raise `ValueError`), stop a truncated `move_loop` before `reward_cutoff`, parallel `TT::clear` (≥ 32 MB), lazy noisy picker, and UCI CLI `--help` and unknown-argument handling | `uci bench 1` nodes<br>`uci bench 5` nodes/s | 91,665 → 91,665<br>1,937,019 → 1,940,673 | 0 %<br>+0.2 % |
| 2026-12-07 | `af92c9b` | retire | the hidden head per output bucket (`net_pst_threats_w128_ob8h16_both`, added in `ed137c0` and `193b2ba`): the core and the laboratory no longer read or train a third layer, and `schema` 2 files have the accumulator and the output only; the network that plays keeps its path. Retired for quality (it does not win per node) and for cost; reopened only if the cost falls | Elo SPRT [−5, 0] against `net_pst_threats_w128_ob8_both@e100-lr1e-3`, 2,000 games at 190,000 nodes<br>`uci bench 5` nodes/s with the head net<br>evaluation time per position | −6.6 ± 12.0 (LLR −0.49, no verdict at the cap)<br>1,160,000 → 831,000<br>3.84 → 4.33 µs | —<br>−28 %<br>+13 % |
| 2026-12-07 | `0d30492` | fix | Leaving a game, resigning, agreeing a draw or losing on time stops the engine's search at once (it kept searching its whole time with all its threads); an engine that does not stop one second after `stop` is killed instead of freezing the window, and a rematch then starts new engines; an engine that fails to start (no binary, dead process) is a warning and the window stays on the setup instead of going back silently; the error warning comes after the resignation, and an error without text shows its type | Search wasted after the end of a game, 10+5 clock (10.8 s of search with up to 4 threads, from the audit) | not measured after the fix; `close_game` with a search running takes 0.02 s (tests, fake engine) | not measured |
| 2026-12-07 | `1987d50` | fix | The UCI client of the window turns an engine that refuses a search (`bestmove 0000` with legal moves) into an error that carries the engine's own `info string` (it said «did not return a legal move»), an unreadable move into an `EngineError`, a dead process closes without raising and a failed greeting closes the process; the AI no longer spends a fixed 3 s per move by default but a share of the clock (3 s only without a clock) | Time left of an AI with the default settings and a 1 min clock | the default gave 3 s per move (about 20 moves to lose on time); now `wtime`/`btime` decide | not measured |
| 2026-12-07 | `416fad9` | fix | `go`, `ucinewgame` and `setoption` stop a running search and attend the order at once (a bounded search blocked the engine, `isready` and `stop` included, until it ended); `go searchmoves a b` restricts the root to the moves named (two or more gave no `bestmove`), `go mate n` ends at 2n plies, `go depth 30` or more counts as a limit, `go movetime` searches exactly that long (it stopped at about half); a `go` that cannot be read and a `position` that cannot be read answer `info string …` + `bestmove 0000`; the book and the tables no longer answer `go infinite`; `setoption Threads` keeps the table | `uci bench 1` nodes | 91,665 → 91,665 (same per position) | 0 % |
| 2026-12-07 | `3d6efa6` | fix | The `bestmove` of a `go ponder` search carries its own `ponder` move (it was dropped, so a GUI that pondered every move got one ponder move in two), and a `ponderhit` that finds more time already thought than the soft budget stops the search and plays the last completed iteration instead of searching another full budget | `uci bench 1` nodes | 91,665 → 91,665 (same per position) | 0 % |
| 2026-12-07 | `48c2072` | feat | The engine prints an `info depth … score … nodes … nps … hashfull … time … pv …` line after each completed iteration, with the principal variation, instead of one line at the end; the tree is the same | `uci bench 1` nodes; `uci ttd 9 bench/middlegame.epd 30` nodes | 91,665 → 91,665; 3,369,308 → 3,369,308 (nodes/s unchanged: 1.96 M in three runs against 1.97 M) | 0 % |
| 2026-12-06 | `c7f75b9` | perf | The quiescence search generates only the captures and promotions (bit masks, same order as the legal moves) instead of every legal move and filtering them; the tree is the same | `uci ttd 9 bench/middlegame.epd 30` nodes/s, median of 5 alternated runs; nodes 3,369,308 → 3,369,308, `uci bench 1` 91,665 → 91,665 | 1,810,892 → 1,968,449 nodes/s | +8.7 % |
| 2026-12-06 | `cdeceb1` | fix | `uci bench 0` and `uci bench abc` print the usage and exit with code 1 instead of printing empty statistics | `uci bench 1` nodes | 91,665 → 91,665 (same per position) | 0 % |
| 2026-12-06 | `b5f031f` | fix | The engine survives a line that is not UTF-8 (read as an unknown command) and a panic in the search thread (`info string the search failed` and `bestmove 0000`, table kept) instead of exiting | `uci bench 1` nodes | 91,665 → 91,665 (same per position) | 0 % |
| 2026-12-06 | `cf660e0` | fix | `setoption` rejects `Hash` and `Threads` values outside the range `uci` announces (`Hash 0` was accepted) and option names ignore the case | `uci bench 1` nodes | 91,665 → 91,665 (same per position) | 0 % |
| 2026-12-06 | `2fc9a95` | fix | `go` rejects a value that is not a number (`go wtime abc`, `go depth inf`) instead of searching with no limit; a negative clock counts as no time | `uci bench 1` nodes | 91,665 → 91,665 (same per position) | 0 % |
| 2026-12-06 | `4b74f3e` | feat | `uci spsa` lists two more constants of the tree, the null-move base reduction and the continuation-history halving threshold, with their current values; the LMR table is rebuilt when a `tune` build changes `lmr_base` or `lmr_divisor` | `uci bench 1` nodes, production build | 52,219 → 52,219 (same per position) | 0 % |
| 2026-12-06 | `2d45a2a` | fix | Lazy SMP helper threads find their root by ply instead of by remaining depth, so the check extension no longer turns a ply-1 node into a root (which lost its table move) nor leaves a root in check unrotated | bench 1 nodes, single thread | 52,219 → 52,219 (same per position); not measured with several threads | 0 % |
| 2026-12-05 | `193b2ba` | feat | the core reads a model file with a third layer: a hidden head of its own per output bucket, eight hidden units at a time; a file without it keeps the linear path | bench 5 nps, default net (3 alternated runs) | 1,185,000 → 1,175,000; nodes 52,219 → 52,219 | −0.8 % |
| 2026-12-05 | `ed137c0` | feat | laboratory: `net_pst_threats_w128_ob8h16_both`, the playing network with a `256 → 16 → 1` head in each of its 8 buckets | not measured | — | — |
| 2026-12-05 | `0dfb6fc` | feat | measure: an SPSA tuner of the search constants of a `tune` build over fastchess game pairs (`measure/spsa.py`), resumable and with a progress line every minute | not measured | — | — |
| 2026-12-05 | `f79593c` | feat | training prints rows, mean loss and rows per second every minute inside an epoch | not measured | — | — |
| 2026-12-05 | `07ac8f3` | feat | datasets: game positions are labelled at a Stockfish node limit (`--nodes`, replacing `--depth`) into resumable shards with the schema of the Lichess export; `evaluate --games` reads the folder | not measured | — | — |
| 2026-12-05 | `36baa77` | feat | measure: a match job without `elo0`/`elo1` runs no SPRT (all its rounds are played) | not measured | — | — |
| 2026-12-05 | `e6d7673` | feat | a `tune` build (`cargo build --profile tune --features tune`) sets 13 search parameters over UCI and prints their SPSA specification (`uci spsa`); the production binary has no new options | `uci bench` nodes, production and tune builds | 91,665 → 91,665 | 0 |
| 2026-12-05 | `6694ea2` | fix | `go nodes N` bounds the nodes of the whole move instead of each iteration: fixed-node games from here on are not comparable with earlier ones | not measured | — | — |
| 2026-12-05 | `27d9f29` | perf | measure: the fixed test sample is drawn once per data and split and then read from `data/cache`; a match job may set its own `concurrency` | time to get the 200,000-row test sample, draw then cached read, laptop | 122 s → 0.55 s | −99.5 % |
| 2026-12-05 | `53f49e4` | perf | training: the batch cache stores padded 16-bit indices, the 5 threat values and a float32 target per row (cache version 3: earlier caches are encoded again); `_core.encode_many` returns the padded matrices; same tensors reach the network | disk per cached row: 115 GiB for the 195,204,918 rows of the effort-100 cache before (`du`), `np.savez` of 4,096 rows after | 633 B → 98 B | −84 % |
| 2026-12-05 | `0a58b3d` | perf | training: once a whole pass has filled the batch cache, later epochs read it without opening the data shards; subsampling mates turns only the FENs of mate rows into Python strings; same rows selected | picking the training rows of one shard (`part-00000`, mate subsampling and quiet only), splits 0/1/2, one run on a laptop | 0.29 / 0.27 / 0.26 s → 0.18 / 0.13 / 0.14 s | about −50 % (estimated) |
| 2026-12-05 | `0a5dac1` | feat | the engine prints `score cp`/`score mate`, keeps the game between `position` commands and parses the built-in network only when it plays it; the app stops a running search on leaving a game and reuses the engines on a rematch; a match job can ask for draw and resign adjudication (off by default) | not measured | — | — |
| 2026-12-05 | `a8c9e18` | perf | the pieces en prise come from attack bitboards per piece class, check included, and the stack of accumulators starts with two frames; same evaluation and node counts | `uci bench 20` nodes/s, median of 5 alternated runs (laptop); µs per eval from a FEN | 1.774 M → 1.907 M; 4.33 → 2.86 µs | +7.5 %; −34 % |
| 2026-12-04 | `c07b2a8` | perf | the Zobrist key is updated from the move also for castlings, en passant, promotions, king moves and after a double pawn push, without copying the board; same node counts | `uci bench 20` nodes/s, median of 5 alternated runs (laptop) | 1.747 M → 1.782 M | +2.0 % |
| 2026-12-04 | `224aa89` | perf | less repeated work per node (check computed once, no move list at quiescence leaves, no board copy to ask whether a quiet move checks, one copy for a null move); same node counts | `uci bench 20` nodes/s, median of 3 (laptop) | 1.455 M → 1.723 M | +18 % |
| 2026-12-04 | `4dbbed8` | perf | `ttd` clears one table outside the clock instead of allocating one per position and waits for `ucinewgame`; with `search-diagnostics` it also counts evaluations of positions already in the table | not measurable (measuring tool) | — | — |
| 2026-12-04 | `0d78919` | feat | `pipeline.sh --help` prints the header with its variables; any other argument exits with code 2 instead of being ignored | not measurable (laboratory) | — | — |
| 2026-12-04 | `db82391` | feat | the `effort_config` of a new model card keeps only `positions` and `trials` (the epoch limit is in `training.config`); `FitConfig.threads` sets the TensorFlow threads of the training process, and a checkpoint resumes with other `workers` or `threads` | not measurable (laboratory; the `RESULTS.md` model table is unchanged) | — | — |
| 2026-12-04 | `7ddedb3` | retire | a trained model is one JSON file, `data/models/<name>.json` with `schema` 2 (`features`, `rep`, `layers`), that the engine reads as it is; `models/export_uci.py` and the model registry are removed, the old `.npz` files are no longer loaded, and checkpoints of earlier runs are refused (their recipe changed). The engine still reads `schema` 1 | `uci bench` nodes and `eval` of the reference positions | unchanged (91,665 nodes) | 0 % |
| 2026-12-04 | `1ce40a9` | perf | SEE and the threat inputs share one least-valuable-attacker ladder (with `bda9507`), built piece by piece only as far as needed; same node counts | `uci bench 5` nodes/s (laptop) | 1.452 M → 1.438 M | −0.9 % |
| 2026-12-03 | `32b545d` | fix | `roundrobin.py` keeps `job.json` with each result: a changed job, a `config.json` without it or an unreadable one end as `error` instead of resuming another match | not measurable (laboratory) | — | — |
| 2026-12-03 | `8987aa5` | fix | UCI engine: the end of the input or a new order stops a search that would not end by itself (`go infinite`, pondering without `ponderhit`) instead of waiting for it; a pondering search keeps the moves of the endgame tables | not measurable (protocol behaviour; `rust/tests/uci.rs`) | — | — |
| 2026-12-03 | `91e98e6` | fix | `roundrobin.py` gives no turn to a match closed as `stopped` while another one of the same pass was being played | not measurable (laboratory) | — | — |
| 2026-12-03 | `3d485ef` | feat | `CHESS_LAB_COMMIT` gives the commit written in the model cards, for a copy of the code that is not a git checkout | not measurable (card metadata) | — | — |
| 2026-12-03 | `d899b35` | fix | `roundrobin.py` keeps the last queue it could read and does not turn a `stopped` match back into a running one; `pipeline.sh` trains at effort 100 by default and its `train` and `evaluate` steps fail when a model fails; `queue.json` is no longer in git | not measurable (laboratory) | — | — |
| 2026-12-03 | `686f7fc` | fix | the search is a negamax and stores values from the side to move; before, the transposition table kept values seen by the colour that started the search under a key without that colour | `uci bench` nodes (nine positions): unchanged; median nodes/s (laptop, 5 runs) | 91,665 → 91,665 nodes; 1.43 → 1.47 M nodes/s | 0 % nodes; +3 % |
| 2026-12-03 | `9aedf7d` | retire | only the network that plays is supported (768 piece-square inputs and 5 threats, one output layer; width and output buckets come from the file): the engine and the laboratory no longer load the other networks, their input families or the hidden layer per bucket | `uci bench` moves and evaluation of the reference positions | unchanged | — |
| 2026-11-28 | `90f3c96` | fix | a node is a draw by repetition only when its own position has occurred three times; before, a side that could repeat scored 0 even when it was winning, so the engine could play into a loss believing it was a draw | not measured | — | — |
| 2026-11-27 | `14493f6` | feat | the engine plays `net_pst_threats_w128_ob8_both@e100-lr1e-3` (width 128, eight output buckets) instead of `net_pst_threats_w64_both@e100` | SPRT [0, 5] at 10 s + 0.2 s, 464 games, binary `4e5ee36b8107` (H1) | — → +166.7 ± 29.0 Elo | +166.7 Elo |
| 2026-11-27 | `e887258` | perf | the core computes the hidden units of an output head eight at a time instead of one by one; same node counts | `uci bench 5` nodes/s with `net_pst_w128_ob8h16_both@e100-lr1e-3` (laptop, median of 3 alternated passes) | 1,052,029 → 1,330,735 | +26 % |
| 2026-11-26 | `5202248` | feat | `train --l2 X` fixes the L2 penalty of the final fit instead of the searched one (with `--trials 0`, the values of an earlier run are reused without a search) | not measured | — | — |
| 2026-11-26 | `cb3ea82` | feat | `train --trials N` replaces the hyper-parameter trials the effort sets; new model `net_pst_threats_w128_ob8_both` (eight output buckets with the threat inputs) | not measured | — | — |
| 2026-11-25 | `f49d7f3` | feat | the model table of `RESULTS.md` has the columns Positions (M) and Max epochs, read from `training.effort_config`, and marks with ‡ an effort of the old meaning (millions of positions, trained before 2026-11-16); the table is regenerated by `python -m chess_lab.measure.report` | not measurable (presentation) | — | — |
| 2026-11-25 | `fc77344` | fix | at equal effort the table takes the plain `name@e<effort>` card and not a labelled variant, whatever the order the cards are read in; `ranking.py` says why `white_score` scores the mover | not measurable (no table row changes) | — | — |
| 2026-11-25 | `b6431d2` | feat | `measure.evaluate` records `accuracy.sample.hash` (16 hex digits of the SHA-256 of the sample FENs in order) and the table marks with † the rows judged on another sample than most rows or with none recorded; `net_pst_threats_w64_both@e30` was re-evaluated on the current sample (139,604 quiet rows instead of 138,657) | time to hash 200,000 FENs, one run, estimated | — → 0.03 s | — |
| 2026-11-25 | `f4469a9` | perf | `load_sample` computes the eligible rows of each shard once instead of twice, and the training batches read only the columns the encoder uses (`fen`, `cp`, `mate`, `white_to_move`; no `best_move`, `depth` or, without quiet-only, `quiet`); batch content and order are unchanged (checked against the previous code on a synthetic dataset), so the cache indices do not change | not measured | — | — |
| 2026-11-25 | `0f15bc8` | fix | the key of the encoded-batch cache holds the fingerprint of the shards and sidecars, `SPLIT_SEED` and the split fractions (`CACHE_VERSION` 2): every existing `data/cache/<hash>` is orphaned on purpose and is re-encoded with `_core.encode_many`; the frames are read and written by `load_frame`/`save_frame` in `training/cache.py` (same `.npz` format) | not measurable (other data or split now gets another directory) | — | — |
| 2026-11-25 | `0471957` | feat | the exported model JSON carries `schema` (1), `name` and `source_sha256`; `Net::from_json` rejects a file without `schema` or with a newer one; `export_uci` checks that the core reads the file before writing it and rejects NaN weights; the embedded `net_pst_threats_w64_both@e100.json` is regenerated (`48d823a`, +139 bytes, same weights) | `uci bench 5` nodes (`depth 4 nodes 9183`, `depth 5 nodes 18999`, `depth 6 nodes 36424`) and nps (median 1.57 M, 1.50 M and 1.51 M, 1.46 M to 1.52 M over 3 alternated runs of `bench 30`: noise) | same nodes before → after | 0 % nodes |
| 2026-11-25 | `7d48d96` | feat | `_core.encode_many(fens, features)` is the one encoder of the laboratory; `encode_frame` uses it and `features.py` stays as the reference of a slow parity test over 1216 versioned FENs; the cache indices do not change | encoding, µs per position (3,000 random positions; python-chess `features.py` including `chess.Board(fen)`, best of 5 for the core, a single pass for Python, estimated): `pst_slotted` / `pst_threats` / `pst_ctx` | 80.2 / 140.5 / 104.9 → 1.17 / 1.40 / 1.63 | −98.5 % / −99.0 % / −98.4 % |
| 2026-11-25 | `216ac60` | feat | one training recipe at every effort (100 epochs, patience 3, lr decay 0.5; effort fixes only the positions and the trials); `--epochs`, `--patience` and `--lr-decay` are removed; the search tries the defaults as trial 0; the card keeps the recipe, a fingerprint of the data and the environment | not measurable (tooling, no model retrained) | — | — |
| 2026-11-25 | `ad8abe4` | fix | models, cards, exports, reports and parquet files are written to a temporary file and renamed, so a cut leaves the previous file whole; `evaluate` no longer rewrites `RESULTS.md` (only `report` does) | not measurable | — | — |
| 2026-11-23 | `9dad1a7` | feat | `train --checkpoint F` saves the final fit after every epoch (weights, Adam state, best layers, loop) and resumes from it after a cut, without repeating the calibration or the hyper-parameter trials; the file is removed once the model is saved | not measured (tooling) | — | — |
| 2026-11-19 | `82b4f28` | perf | generate the legal moves after reverse futility and the null move | nodes, ttd 11 (same tree)<br>nodes/s, ttd 11 (median of 6 alternated runs, `9fb4faa` → `82b4f28`, together with the commit below)<br>Elo SPRT [0,5] vs `7104df4`, 4,664 games 10+0.2 | 14,067,315 → 14,067,315<br>1,369,453 → 1,587,209<br>+13.8 ± 7.7 (LLR +2.96, H1) | +0.0 %<br>+15.9 %<br>— |
| 2026-11-19 | `7104df4` | perf | pass the move list to the quiescence by reference; with it `233d849` (compute `move_id` once per move in the picker), `a0f69fa` (reuse the zobrist key that `play` computes) and `94cc8c7` (skip defended pawns and zero rows in the threat features) | nodes, bench 5 | 70,408 → 70,408 | +0.0 % (speed: row above) |
| 2026-11-19 | `4c59054` | feat | play `net_pst_threats_w64_both` trained at effort 100; the file name keeps the effort, `<model>@e<effort>` (`e4b83c9`) | nodes, bench 5<br>Elo SPRT [0,5] e100 vs e30, 2,722 games 10+0.2 | 77,329 → 70,408<br>+10.0 ± 11.5 (LLR +1.00, no verdict; interval includes 0) | -9.0 %<br>— |
| 2026-11-19 | `ec990da` | revert | retire the null-move reduction by static margin (`63c4b0d`): back to 3 plies from depth 6, else 2 | nodes, bench 5<br>Elo SPRT [0,5] of `63c4b0d` vs `6f23616`, 4,300 games | 75,659 → 77,329<br>+1.5 ± 9.1 (LLR −0.15, no verdict) | +2.2 %<br>— |
| 2026-11-17 | `d95e722` | perf | index the history by origin and target square only (32 KB instead of 256 KB; promotions are noisy and never enter it) | nodes/s, bench 5 (single run, estimated)<br>nodes, ttd 11 (`6c9819c` → `d95e722`, all four commits)<br>nodes/s, ttd 11 (median of 6 alternated runs, same range)<br>nodes/s, bench 5 (median of 6 alternated runs, same range)<br>nodes, bench 5 | 1,348,000 → 1,371,000 (noise)<br>11,200,516 → 11,149,585<br>1,056,738 → 1,324,778<br>1,155,665 → 1,384,193<br>75,659 → 75,659 | +1.7 % (estimated)<br>−0.5 %<br>+25.4 %<br>+19.8 %<br>+0.0 % |
| 2026-11-17 | `14ed06e` | perf | prefetch the table slot of a child before updating the evaluation | nodes/s, bench 5 (single run, estimated; 16 MB table, a larger one should gain more) | 1,348,000 → 1,370,000 | +1.5 % (estimated) |
| 2026-11-17 | `a84658a` | perf | skip the repetition scan in `can_claim_threefold` when no position has repeated | nodes/s, bench 5 (single run; the bench has no endgames, so no gain is expected there) | 1,350,000 → 1,348,000 | +0.0 % (estimated) |
| 2026-11-17 | `178dead` | perf | build the move picker after reverse futility and null move, so a node that cuts there no longer scores its quiet moves | nodes/s, bench 5 (single run, estimated)<br>nodes, bench 5 | 1,150,000 → 1,350,000<br>75,659 → 75,659 | +17 % (estimated)<br>+0.0 % |
| 2026-11-16 | `d75439c` | feat | each hyper-parameter trial uses 10 % of the positions but at most 5 M rows (effort 100 on ~190 M rows: 5 M instead of 19 M) | — | not measured | — |
| 2026-11-16 | `1d79fe1` | feat | effort is a percentage of the available TRAIN rows again; the epoch limit uses effort + 10 (effort 100: 12 epochs) and patience goes from 3 (effort 0) to 5 (effort 100) | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-11-16 | `bd7adcf` | feat | raw conversion of the whole Lichess evaluation database with `--min-depth 20` and all cores: 417,862,375 lines → 391,000,241 positions (before 124,923,027) | `python -m chess_lab.datasets.build_raw_shards --input data/LichessPositions/lichess_db_eval.jsonl.zst --min-depth 20` (6,075 s, 68,784 lines/s) | 124.9 M → 391.0 M positions | +213 % |
| 2026-11-16 | `c3ff94c` | revert | retire countermove ordering and put the reverse futility margin back to 80 per ply (both were still running their SPRT and drifting negative; final figures: countermove −2.9 ± 17.6, LLR −0.28, 1,200 games, rfp 60 −16.0 ± 14.1, LLR −1.64, 2,000 games; hash 256 is only a run-time option, nothing to revert) | bench 5 total nodes<br>Elo SPRT [0,5] 10+0.2, binaries 2fdb9a9cdc81 vs 7c27ecf5ed6c, 800 games (countermove)<br>Elo SPRT [0,5] 10+0.2, binaries c2bc273f7f34 vs 679bf1852d8a, 1,600 games (rfp 60) | 65,462 → 75,659<br>−14.3 ± 21.5 (LLR −0.62, no verdict)<br>−26.5 ± 15.6 (LLR −2.08, no verdict) | +15.6 %<br>—<br>— |
| 2026-11-16 | `3081a48` | fix | search the root when a legal move would claim threefold repetition (it returned the first legal move without searching, losing a queen in game 0X5XjbEr) | bench 5 total nodes<br>`uci bench 5` on the game position, nodes | 65,462 → 65,462<br>30 → 735,816 (depth 30 → 13, best move e8e5) | +0.0 %<br>— |
| 2026-11-15 | `57bf14d` | retire | delete the weights and cards of the retired models (width 32, hybrid, king buckets, three layers) | Elo SPRT [0,5] net_pst_k4_w64 vs net_pst_w64, 988 games 10+0.1 (orientative)<br>Elo SPRT [0,5] net_pst_w64x16 vs net_pst_w64, 1,600 games 10+0.1 (orientative) | -31.9 ± 21.5 (LLR -1.39)<br>-38.8 ± 15.9 (LLR -2.91) | —<br>— |
| 2026-11-15 | `a01a938` | retire | retire the hybrid, king-bucket and classical-term feature sets | Elo SPRT [0,5] net_hybrid_w64 vs net_pst_w32, 2,666 games 10+0.1 (before 2026-11-13: orientative) | +26.5 ± 11.9 (H1); vs net_pst_w64 no verdict | — |
| 2026-11-15 | `4e82cc7` | feat | play net_pst_threats_w64_both by default and let the bot follow the binary's model | Elo SPRT [0,5] threats_both vs net_pst_w64, 1,092 games 10+0.2 (Network matches)<br>Elo SPRT [0,5] threats_both vs net_pst_w64_both, binary 5d862f1d7451, 1,200 games 10+0.2<br>nodes, bench 5 (the default model changes, so the fingerprint changes) | +62.1 ± 18.5 (LLR +2.97, H1)<br>+40.7 ± 18.5 (LLR +2.02, no verdict; accepted as valid)<br>77,589 → 65,462 | —<br>—<br>−15.6 % |
| 2026-11-15 | `8402069` | perf | take the fast output path also when the net has dense inputs | nodes, ttd 11<br>nodes/s, ttd 11 (threats_both, median) | 11,589,046 → 11,589,046<br>909,826 → 978,991 | +0.0 %<br>+7.6 % |
| 2026-11-15 | `2272d51` | perf | compute the threat inputs from one attack map per side | nodes, bench 5<br>nodes/s, bench (median) | 65,462 → 65,462<br>925,000 → 1,000,000 | +0.0 %<br>+8.1 % |
| 2026-11-15 | `7d4712c` | feat | let uci ttd measure any model file | — | not measured | — |
| 2026-11-14 | `61bc5aa` | fix | use as_chunks in the clipped dot product (clippy chunks_exact_to_as_chunks) | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median) | 3,989,480 → 3,989,480<br>1,135,065 → 1,136,709<br>1,327,826 → 1,328,686 | +0.0 %<br>+0.1 %<br>+0.1 % |
| 2026-11-14 | `d5ead4d` | feat | threat inputs (pst_threats, pst_k4_threats) and both perspectives with king buckets | — | not measured | — |
| 2026-11-14 | `40bb83e` | perf | cache the pawn-structure terms by pawn placement | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median) | 3,989,480 → 3,989,480<br>1,127,892 → 1,129,553<br>1,321,936 → 1,322,626 | +0.0 %<br>+0.1 %<br>+0.1 % |
| 2026-11-14 | `9a1431d` | perf | one-pass accumulator update, fused first-layer dot and a single check test per futility move | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median) | 3,989,480 → 3,989,480<br>1,059,501 → 1,131,966<br>1,230,055 → 1,319,300 | +0.0 %<br>+6.8 %<br>+7.3 % |
| 2026-11-14 | `e2e1d9c` | feat | model card of net_pst_w64_both@e30 | — | — | — |
| 2026-11-14 | `b9f62a3` | perf | read and pad training frames in a thread ahead of the training step | — | — | — |
| 2026-11-14 | `0c1f92d` | feat | net_pst_w64_both, a network that reads both sides' accumulators over shared weights | — | not measured | — |
| 2026-11-14 | `4658873` | feat | per-position move-ordering metric against Stockfish | — | — | — |
| 2026-11-14 | `24835ae` | feat | UCI pondering with go ponder, ponderhit and a search_job module | — | — | — |
| 2026-11-14 | `20fa44d` | feat | search limits that a running search can change, with a budget start for the soft scale | — | — | — |
| 2026-11-14 | `52a0e2b` | perf | gate detailed search counters behind the search-diagnostics feature | nodes/s, ttd 9 (12 alternated runs) | 1,010,980 → 1,007,256 | -0.4 % |
| 2026-11-14 | `2055295` | feat | history gravity and penalty for the quiet moves that did not cut | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median)<br>Elo SPRT [0,5] vs `0f1ac06`, binary 51f7528a2689, 1,336 games 10+0.2 | 5,527,170 → 3,989,480<br>1,130,127 → 1,051,756<br>1,306,930 → 1,216,308<br>+50.5 ± 16.6 (LLR +2.95, H1; 1,336 games) | -27.8 %<br>-6.9 %<br>-6.9 %<br>— |
| 2026-11-14 | `0f1ac06` | feat | continuation history in the quiet move order | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median)<br>Elo SPRT [0,5] vs the build with countermove (`99d0ba5`, retired later), binary 5384ce3664cd, 3,400 games 10+0.2 | 5,808,947 → 5,527,170<br>1,155,329 → 1,131,296<br>1,321,429 → 1,309,442<br>+3.0 ± 10.4 (LLR +0.12, no verdict; 3,400 games) | -4.9 %<br>-2.1 %<br>-0.9 %<br>— |
| 2026-11-14 | `99d0ba5` | feat | countermove ordering | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median) | 6,071,291 → 5,808,947<br>1,187,962 → 1,154,336<br>1,344,424 → 1,320,930 | -4.3 %<br>-2.8 %<br>-1.7 % |
| 2026-11-14 | `940b6d9` | feat | futility margin 90 per ply | nodes, ttd 9<br>Elo SPRT [0,5] margin 90 vs 120 (binaries built on countermove and rfp 60), 4,010 games 10+0.2 | 6,450,756 → 6,071,291<br>+12.9 ± 9.2 (LLR +2.09, no verdict) | -5.9 %<br>— |
| 2026-11-14 | `bfd3f44` | feat | reverse futility margin 60 per ply | nodes, ttd 9 | 7,099,976 → 6,450,756 | -9.1 % |
| 2026-11-14 | `63c4b0d` | feat | null-move reduction by depth and static margin | nodes, ttd 9<br>Elo SPRT [0,5] vs `6f23616`, binary 679bf1852d8a, 4,300 games 10+0.2 | 7,416,608 → 7,099,976<br>+1.5 ± 9.1 (LLR −0.15, no verdict; reverted in `ec990da`) | -4.3 %<br>— |
| 2026-11-14 | `6f23616` | feat | search check evasions at the horizon | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median)<br>Elo SPRT [0,5] check extension vs the parent `0fbd5a5`, binary 0f40c6e9c0b1, 2,376 games 10+0.2<br>Elo SPRT [0,5] check evasions at the horizon vs the extension alone, binary d401c34a5e8e, 2,616 games 10+0.2 | 7,251,582 → 7,416,608<br>1,229,193 → 1,199,128<br>1,350,301 → 1,329,456<br>+29.2 ± 12.5 (LLR +2.96, H1)<br>+27.2 ± 12.1 (LLR +2.97, H1) | +2.3 %<br>-2.4 %<br>-1.5 %<br>—<br>— |
| 2026-11-14 | `0fbd5a5` | fix | do not cut a restricted root with the transposition table | — | not measured | — |
| 2026-11-14 | `2f8b646` | fix | keep only the fastest winning root moves from the endgame tables | — | — | — |
| 2026-11-14 | `8831543` | feat | restrict the root moves to those the endgame tables keep winning | self-play wins vs draws, mate without repetition | 100/100 (3 seeds, 20 ms/move) | — |
| 2026-11-14 | `8036a4e` | fix | rank winning zeroing moves first in the endgame tables | — | — | — |
| 2026-11-13 | `d49298a` | retire | fixed search techniques; retire lmp, aspiration, history_malus and qs_tt | nodes, bench 5 (lmr, rfp, iir and futility fixed)<br>LLR SPRT 60+1 of lmp / aspiration / history_malus / qs_tt | 139,252 → 106,583<br>-0.48 / 0.01 / 0.07 / -0.06 of ±2.94 (600, 600, 236, 200 games) | -23.5 %<br>— |
| 2026-11-13 | `6bf589a` | fix | index killer moves by search ply | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median)<br>Elo SPRT [0,5] killers by ply vs `953501b`, binary 6426867e75ed, 5,900 games 10+0.2 | 7,829,138 → 7,251,582<br>1,217,183 → 1,225,274<br>1,334,105 → 1,344,128<br>+9.3 ± 7.9 (LLR +1.94, no verdict; 5,900 games) | -7.4 %<br>+0.7 %<br>+0.8 %<br>— |
| 2026-11-13 | `953501b` | feat | apply late move reductions in null-window nodes | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median)<br>Elo SPRT [0,5] lmr in null-window nodes vs without, binaries 1a362ef8a5cd / c949b1a25a45, 970 games 10+0.2 (Search technique matches) | 14,784,110 → 7,829,138<br>1,172,827 → 1,214,925<br>1,302,008 → 1,334,076<br>+73.1 ± 20.6 (LLR +2.95, H1) | -47.0 %<br>+3.6 %<br>+2.5 %<br>— |
| 2026-11-13 | `b7176bf` | feat | clock horizon 60 minus the move, iteration cost 3.5, skip iterations ending 4x past the soft limit | — | not measured | — |
| 2026-11-13 | `dd4bf59` | feat | clock horizon 50 to 20 by move, soft share 0.4, skip iterations the hard limit would cut | seconds left on the clock at move 30 (300+3 game) | 49 → 173 | +253.1 % |
| 2026-11-13 | `ae9135e` | other | Mejorada legibilidad bench.rs | — | — | — |
| 2026-11-13 | `f9b6231` | fix | dot product with as_chunks for the new clippy lint | — | — | — |

Internal, not itemised: 10 docs, 10 refactor, 1 test, 1 ci (`4f859e3`…`23696c0`).

## 4.0.0 (2026-11-11)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-11 | `2e63224` | feat | soft time limit scaled by best-move stability and node share | Elo SPRT [0,5] 60+1 vs the previous clock, 1,020 games | +31.8 ± 17.3 (54.56 %, LLR +1.53 of ±2.94, no verdict) | — |
| 2026-11-11 | `7ea1849` | feat | clock limits from the increment, movestogo and a move overhead | Elo SPRT [0,5] 60+1 vs the previous clock, 1,020 games | +31.8 ± 17.3 (54.56 %, LLR +1.53 of ±2.94, no verdict) | — |
| 2026-11-11 | `1e3b203` | feat | book match suite and an opening file per round robin job | — | — | — |
| 2026-11-11 | `edccccd` | feat | deep book at depth 16 by default (depth 20 with four lines is four times slower) | — | — | — |
| 2026-11-11 | `44e85c9` | feat | opening book built with a UCI engine, most likely positions first | — | — | — |
| 2026-11-11 | `fa602b8` | feat | measure where and why the engine leaves the opening book in the bot's games | — | — | — |
| 2026-11-11 | `53fcd11` | feat | queue the SPRT of the eight techniques with a switch | — | — | — |
| 2026-11-11 | `af88217` | feat | aspiration, history_malus and qs_tt come back as switches on the integer search | — | not measured | — |
| 2026-11-11 | `c3f650b` | feat | round robin jobs can give engine B its own binary (uci_b) | — | — | — |
| 2026-11-11 | `345c3ff` | perf | integer scores, f32 network with accumulator stack and a single lock-free table | median s, ttd 11<br>nodes/s, ttd 11<br>nodes, bench 5 (the tree changes)<br>Elo SPRT [-5,0] vs 4.0.0 (`rust_cleanup_vs_v4`), 896 games 10+0.1 | 5.06 → 4.19<br>919,477 → 1,268,761<br>145,163 → 139,252<br>+73.6 ± 21.0 (LLR +2.97, H1) | -17.2 %<br>+38.0 %<br>-4.1 %<br>— |
| 2026-11-11 | `8a8370a` | feat | script that saves offscreen screenshots of the window | — | — | — |
| 2026-11-11 | `818b315` | fix | CI mirror-symmetry test compares indices and values apart; actions on Node 24 | — | — | — |

Internal, not itemised: 9 docs, 4 refactor, 3 chore (`d0fb6f5`…`c5029ab`).

## 3.7.0 (2026-11-10)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-10 | `052f390` | fix | Lichess bot at four threads, the measured count | — | — | — |
| 2026-11-10 | `17b8dec` | feat | Lichess bot on the compute node with a supervisor that resumes the round robin | — | — | — |
| 2026-11-10 | `4d8dfc4` | feat | net_pst_w64 as the default model of the UCI binary | — | not measured | — |
| 2026-11-10 | `e3c99c4` | feat | internal iterative reduction, on by default | nodes, ttd 11<br>median s, ttd 11<br>Elo SPRT [-5,0] 60+1 without iir, 400 games | 215,120,644 → 108,502,704<br>8.22 → 4.15<br>+34.9 ± 30.8 (LLR +0.68, no verdict) | -49.6 %<br>-49.5 %<br>— |
| 2026-11-10 | `9a783d9` | feat | futility and late move pruning as switches, off by default until their SPRT | nodes, ttd 11 (futility)<br>nodes, ttd 11 (lmp)<br>Elo SPRT 60+1 with futility, 400 games | 215,120,644 → 144,499,072<br>215,120,644 → 66,027,302<br>+44.5 ± 32.0 (LLR +0.82, no verdict) | -32.8 %<br>-69.3 %<br>— |
| 2026-11-10 | `d51b3c8` | feat | reverse futility pruning, on by default | nodes, ttd 11 (with lmr)<br>median s, ttd 11<br>Elo SPRT [-5,0] 60+1 without rfp, 400 games | 324,595,891 → 215,120,644<br>11.13 → 8.58<br>+62.3 ± 31.4 (LLR +1.13, no verdict) | -33.7 %<br>-22.9 %<br>— |
| 2026-11-10 | `fe09c6c` | feat | late move reductions, on by default, with the TTD_TECHNIQUES switch of the bench | nodes, ttd 11<br>median s, ttd 11<br>Elo SPRT [-5,0] 60+1 without lmr, 600 games | 1,004,922,392 → 324,595,891<br>23.53 → 10.82<br>+42.6 ± 25.5 (LLR +1.25, no verdict; 644 games, final) | -67.7 %<br>-54.0 %<br>— |
| 2026-11-10 | `ed609a1` | perf | try the captures of the quiescence search by gain | nodes, ttd 9 | 113,050,947 → 107,372,423 | -5.0 % |
| 2026-11-10 | `ac56301` | perf | raise the single-thread table to 2,000,000 entries | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median) | 117,358,262 → 113,050,947<br>1,411,930 → 1,355,338<br>1,469,831 → 1,445,233 | -3.7 %<br>-4.0 %<br>-1.7 % |
| 2026-11-10 | `a0c25dd` | feat | key the transposition table by position alone, with mate distance and fifty-move guards | nodes, ttd 9 | 122,806,437 → 117,358,262 | -4.4 % |
| 2026-11-10 | `7fd40b5` | feat | scale the mate preference to 0.0001 per ply | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median) | 122,806,437 → 122,806,437<br>1,298,650 → 1,273,714<br>1,371,155 → 1,339,314 | +0.0 %<br>-1.9 %<br>-2.3 % |
| 2026-11-10 | `97e209f` | perf | update the Zobrist key from the move instead of hashing the position again | nodes/s, bench (3 commits together) | 1,088,861 → 1,316,298 | +20.9 % |
| 2026-11-10 | `b9a5021` | perf | order the moves on the stack with a stable in-place sort, no Vec per node | nodes/s, bench (3 commits together) | 1,088,861 → 1,316,298 | +20.9 % |
| 2026-11-10 | `98a471f` | perf | read the clock every 2,048 nodes instead of at every node | nodes/s, bench (3 commits together) | 1,088,861 → 1,316,298 | +20.9 % |
| 2026-11-10 | `252be26` | feat | add uci ttd, the time-to-depth bench, and search counters | nodes, bench (same tree) | 349,598 → 349,598 | +0.0 % |
| 2026-11-10 | `0bc7b69` | feat | run the round robin with 6 concurrent games | — | — | — |
| 2026-11-10 | `59a33dd` | feat | add the GPU-trained net_pst_w64, net_pst_w64x16 and net_pst_k4_w64 and re-time every model | — | — | — |
| 2026-11-10 | `d2c029b` | feat | let entrenar.sh resume only the models in SOLO | — | — | — |

Internal, not itemised: 5 docs, 1 chore (`95c7ed0`…`ceed09e`).

## 3.6.0 (2026-11-09)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-09 | `efb595e` | retire | retire pvs, aspiration, history, history_malus and qs_tt switches | Elo SPRT [-5,0] without aspiration, 2,200 games 10+0.1<br>Elo SPRT [-5,0] with history_malus, 2,200 games 10+0.1<br>Elo SPRT [-5,0] with qs_tt, 2,134 games 10+0.1 | +10.7 ± 12.5 (no verdict: retired)<br>+9.2 ± 12.0 (no verdict: retired)<br>-0.3 ± 12.5 (no verdict: retired) | —<br>—<br>— |
| 2026-11-09 | `8700e6f` | feat | the UCI binary plays the piece-square network net_pst_w32 instead of linear_pst_terms | Elo SPRT [0,5] net_pst_w32 vs linear_pst_terms@e30, 504 games 10+0.1<br>nodes/s, bench 5, laptop | +165.1 ± 32.9 (H1)<br>1,020,805 | —<br>— |
| 2026-11-09 | `6d15f3a` | feat | chain the node work after training and queue the 10+5 match alone | — | — | — |
| 2026-11-09 | `70701f7` | feat | make pvs and history part of the core; aspiration, history_malus and qs_tt stay retired | Elo SPRT [-5,0] without pvs, 2,424 games 10+0.1<br>Elo SPRT [-5,0] without history, 2,778 games 10+0.1 | +22.8 ± 11.6 (LLR +2.98, H1; 2,424 games)<br>+20.0 ± 11.1 (LLR +2.97, H1; 2,778 games) | —<br>— |
| 2026-11-09 | `3719da0` | revert | restore pvs, aspiration, history, history_malus and qs_tt behind their switches | — | not measured | — |
| 2026-11-09 | `9aade78` | feat | make the uci binary play the opening book and the endgame tablebases | — | — | — |
| 2026-11-09 | `91f807f` | feat | add the entrenar task that sets up and trains the candidate networks on the node | — | — | — |
| 2026-11-09 | `a7b19e4` | feat | add the pst_k4 king-bucket feature set and net_pst_k4_w64 | — | not measured | — |
| 2026-11-09 | `75a8071` | feat | incremental accumulator for bucketed and hybrid networks | nodes/s, bench 5, net_hybrid_w64 | 521,915 → 635,828 | +21.8 % |
| 2026-11-09 | `a1bdf60` | feat | install each engine build in its own path and queue the last linear measurements | — | — | — |

Internal, not itemised: 5 docs, 2 refactor (`107b9e7`…`d7ca746`).

## 3.5.0 (2026-11-07)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-07 | `3147519` | feat | add a stop task for the round robin on the compute node | — | — | — |
| 2026-11-06 | `d2d03ba` | feat | also play the best networks directly against the linear model | — | — | — |
| 2026-11-06 | `88c31c3` | feat | compare the models in steps instead of all against the linear one | — | — | — |
| 2026-11-06 | `3d8c467` | feat | start the round robin from the compute node and tolerate a missing log when collecting | — | — | — |
| 2026-11-06 | `35387f0` | feat | delegate the uci upload and the SPRT collection to the compute node | — | — | — |
| 2026-11-06 | `b531f9a` | feat | load networks and linear models from a JSON file in the uci binary | — | — | — |
| 2026-11-06 | `4654821` | feat | add a round-robin scheduler for SPRT matches on the worker | — | — | — |

Internal, not itemised: 2 docs (`63427fb`…`20c6fb7`).

## 3.4.0 (2026-11-05)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-05 | `696a14e` | feat | add the trained net_hybrid_w64 and linear_pst_terms@e30 models | Spearman, hybrid networks vs the logistic model<br>Elo SPRT [0,5] hybrid vs piece network, 672 games 10+0.1 | 0.646 → 0.702-0.722<br>-105.5 ± 25.5 (H0) | —<br>— |
| 2026-11-05 | `65eca04` | feat | add hybrid network features with classical terms and king buckets | — | — | — |

Internal, not itemised: 3 docs, 1 refactor (`8c79749`…`ec58665`).

## 3.3.0 (2026-11-04)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-04 | `274a911` | retire | remove the rejected lmr, qs_evasions and TimeRules switches | Elo SPRT [-5,0] 20,000 nodes with lmr, 10,244 games<br>Elo SPRT [-5,0] 20,000 nodes with qs_evasions, 3,428 games | -8.6 ± 6.1 (H0: retired)<br>-21.3 ± 10.6 (H0: retired) | —<br>— |
| 2026-11-04 | `ae126c0` | perf | follow the piece-square part of linear_pst_terms move by move, 17 % more nodes per second | nodes/s, bench<br>Elo vs el binary previo al 2.6x (without see), 280 games 10+0.1 | 788,000 → 928,000<br>+180.2 ± 36.0 (73.83 %) | +17.8 %<br>— |
| 2026-11-04 | `1f6b2c7` | perf | build for x86-64-v3 (AVX2, BMI2), same nodes, about 5 % more nodes per second | nodes/s, bench | 750,000 → 788,000 | +5.1 % |
| 2026-11-04 | `cd31e87` | feat | helper threads with their own deepening and a vote, shared history, cache-aligned table slots | s to depth 8, 4 threads<br>s to depth 8, 6 threads<br>Elo 6 threads vs 4, 280 games 10+0.1 | 0.788 → 0.638<br>0.871 → 0.627<br>+5.0 ± 37.5 (no verdict) | -19.0 %<br>-28.0 %<br>— |
| 2026-11-04 | `57a23aa` | feat | add the pst_kings feature set and the net_kings_w32 model | — | — | — |
| 2026-11-04 | `80628d5` | feat | add the history_malus switch, off by default after an SPRT with no verdict | — | not measured | — |
| 2026-11-04 | `5dfeb8d` | feat | switch static exchange evaluation on by default after its SPRT at fixed nodes | Elo SPRT [0,5] 20,000 nodes, 1,188 games<br>Elo SPRT [-5,0] without see, 992 games 10+0.1 | +56.4 ± 17.5 (H1)<br>+64.5 ± 19.5 (H1: keep) | —<br>— |
| 2026-11-04 | `360e5c2` | fix | apply --patience to the training plan that is printed and saved in the card | — | — | — |
| 2026-11-04 | `33497b7` | feat | stop training after N epochs without improvement (--patience) | — | — | — |
| 2026-11-04 | `67f413a` | perf | speed up the Rust search 2.6x with identical nodes (packed move-order key, bitboard pawns, no per-node allocations) | nodes/s, bench<br>Elo vs el binary anterior, 300 games 10+0.1 | 304,000 → 784,000<br>+130.9 ± 39.8 | +157.9 %<br>— |

Internal, not itemised: 10 docs, 4 refactor (`78de930`…`9b0d00b`).

## 3.2.0 (2026-11-03)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-03 | `30cba50` | feat | restore the share-of-time clock and add the TimeRules option (single, half, stab, nodes) | — | not measured | — |
| 2026-11-03 | `6caf4dc` | feat | add the see technique (static exchange evaluation, off by default) | — | no change (off by default) | — |
| 2026-11-03 | `2e848cb` | feat | add passed-pawn and king-attack term models (linear_pst_passed, linear_pst_king) | — | — | — |
| 2026-11-03 | `7cd6e18` | feat | ship the model trained on quiet positions as linear_pst_terms | Elo SPRT [0,5] 60+1 vs the model trained on all positions, 362 games | +284 ± 43 (H1) | — |
| 2026-11-02 | `542e4e0` | feat | spend the time left over the moves to go plus 75 % of the increment | Elo SPRT 60+1 vs the previous clock, 720 games | -64 ± 24 (no verdict, the new one is worse) | — |
| 2026-11-02 | `e2cea5b` | feat | add the qs_evasions and qs_tt quiescence switches, off by default | — | not measured | — |

Internal, not itemised: 3 docs (`1865170`…`ab3ca2d`).

## 3.1.0 (2026-11-01)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-01 | `67d76c1` | fix | run the full pipeline from the repository root, not from src/chess_lab | — | — | — |
| 2026-11-01 | `cbc067a` | feat | keepalive script that restarts the laptop wifi when the worker connection drops | — | — | — |

Internal, not itemised: 10 docs, 6 refactor, 1 test (`319b8b6`…`a8bff93`).

## 3.0.0 (2026-10-31)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-10-31 | `bcf2169` | feat | worker matches run detached with stop, resume, status and fetch, per-engine options | — | — | — |
| 2026-10-31 | `1a12cdb` | feat | remote worker scripts to deploy the UCI binary and run fastchess matches over SSH | — | — | — |
| 2026-10-31 | `fa2f45c` | feat | opening suite generator for engine matches, balanced positions filtered with Stockfish | — | — | — |
| 2026-10-31 | `f972d78` | feat | bench command with fixed positions and depth, deterministic node counts | — | — | — |
| 2026-10-31 | `0f920bc` | feat | uci binary with go nodes/movetime/clock, stop and setoption, node limit per iteration | — | — | — |
| 2026-10-31 | `111867e` | feat | the clock decides the search depth (no default max_depth, min_depth 1) | — | — | — |

Internal, not itemised: 13 refactor, 3 docs, 1 chore (`59b9db8`…`6162db8`).

## 2.1.0 (2026-10-30)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-10-30 | `7c6d1be` | fix | Keras models in the window search with one thread | — | — | — |
| 2026-10-30 | `fc4723d` | feat | player selection, AI settings dialog and main window; main.py opens the GUI | — | — | — |
| 2026-10-30 | `3e9efa7` | feat | Qt board, game page with clocks and move list, cburnett pieces | — | — | — |
| 2026-10-30 | `c49c872` | feat | game model and AI settings of the GUI, without Qt | — | — | — |
| 2026-10-30 | `635704a` | fix | get_info of the model bot works without an opening book | — | — | — |
| 2026-10-30 | `e3c9655` | fix | list the incremental technique in Techniques::NAMES; drop stale port comments | — | — | — |

Internal, not itemised: 4 refactor, 1 docs (`f9b97e3`…`6055277`).

## 2.0.0 (2026-10-26)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-10-26 | `ae86998` | fix | unknown --model exits with code 2 and lists the models; help no longer mentions the tournament mode | — | — | — |
| 2026-10-26 | `c928842` | feat | tournament records carry the core version and a file is not resumed with another one | — | — | — |
| 2026-10-26 | `e73be3e` | feat | main.py plays you against the default bot; the duplicate tournament mode is removed | — | — | — |
| 2026-10-25 | `f5e368a` | feat | null move and LMR; the bots use all techniques but lmr by default (+205 Elo in 100 games), measurements keep the reference search | Elo of the bots with techniques vs the reference search, 100 games<br>Elo SPRT [-5,0] without null move, 710 games 10+0.1 | +205 (76.5 %)<br>+97.4 ± 24.5 (H1: keep) | —<br>— |
| 2026-10-25 | `8c274f0` | feat | tt_move, history, pvs and aspiration techniques (each behind its switch; values equal to the reference) | Elo SPRT [-5,0] without tt_move, 1,098 games 10+0.1 | +56.5 ± 18.3 (H1: keep) | — |
| 2026-10-25 | `c6a7e0e` | feat | incremental accumulator for net4_pst (technique 'incremental'), same values up to rounding | Elo SPRT [-5,0] without incremental, 1,690 games 10+0.1 | +35.5 ± 14.7 (H1: keep) | — |
| 2026-10-25 | `6efb56a` | feat | engine-version comparison script and technique suffix in player specs; ablation script covers the selective techniques | — | — | — |
| 2026-10-25 | `5fef49d` | feat | switches for six selective-search techniques (all off = reference) and the real ply in the search | — | not measurable (first Rust port, no comparable command) | — |
| 2026-10-25 | `b65f80f` | feat | helper threads search ahead of the main thread; thread scaling measured; docs of the Rust move | — | not measurable (first Rust port, no comparable command) | — |
| 2026-10-25 | `9a998c3` | feat | Lazy SMP threads with a lock-free shared table, book and tablebase delegate to the core, CI builds Rust, speed measurement script | — | — | — |
| 2026-10-25 | `e6c45cb` | feat | the Rust core lists legal moves in the order python-chess generates them; goldens made by the unmodified Python engine; recorded games replay move for move | — | not measurable (first Rust port, no comparable command) | — |
| 2026-10-25 | `67c556c` | feat | the search bots run the Rust core (evaluation native for h1, linear models and the network); ablation switches in the core | — | — | — |
| 2026-10-25 | `940ba2c` | feat | Rust opening book and endgame tables, Python bindings (chess_engine._core), maturin build; the core matches every golden file | — | not measurable (first Rust port, no comparable command) | — |
| 2026-10-25 | `006f394` | feat | Rust alpha-beta search with iterative deepening, transposition table, killers and quiescence; matches the Python golden searches node for node | times faster than the Python search | 8-35x (same moves and nodes) | — |
| 2026-10-25 | `1558f4f` | feat | Rust core with the rules, the h1 heuristic, linear and network evaluations (not wired yet) | — | not measurable (first Rust port, no comparable command) | — |

Internal, not itemised: 7 docs, 4 test, 3 refactor, 1 chore (`148b86d`…`1f00b91`).

## 1.1.0 (2026-10-22)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-10-22 | `8b49014` | feat | the opening book and the endgame tables are part of the search bots unless switched off; measurement players switch them off | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-22 | `2ecb50f` | feat | opening book as an option of every search bot (--opening-book), off by default | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-22 | `ef364f6` | fix | the model bot defaults to linear_pst_terms, which ships with the repository | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `f939f30` | feat | opening book of 121,868 positions, checked by sampling against Stockfish | book entries within 50 cp of the best line (2,438 sampled) | 98.7 % | — |
| 2026-10-21 | `6dc604a` | feat | the book check can use a local UCI engine instead of the Lichess service | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `8270725` | fix | the book check waits out rate limits and resumes from saved answers | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `aeb9f0c` | feat | script that checks a sample of the opening book against the Lichess cloud evaluation | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `d3e848c` | feat | the default estimator of the next iteration is geometric_growth; tournaments record and check it (--estimator) | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `9ae5227` | feat | the opening book is built from the Lichess evaluations (23,239 positions, 16 plies) | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `c0c9c42` | feat | the leakage check also compares accuracy with and without a neighbour in train | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `3ad5962` | feat | script that checks the split for duplicates, mirror images and neighbours | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `4f22ca5` | feat | the estimator comparison also reports the moves that overrun the budget | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `19c859e` | feat | script that builds the one opening book from the Lichess evaluations | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `820aa32` | feat | script that measures the conversion of won endgames with and without tablebases | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `2fc0f86` | feat | optional Syzygy endgame tablebases for the search bots (--endgame-db); the bots accept every search option | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `1dd5d78` | feat | script that replays the stopping rules of the deepening on recorded iteration times | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `d53b64a` | feat | script that records the duration of every iteration in replayed game positions | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `349ec4b` | feat | the five models retrained at effort 30 with 10 % of the mates; the variant models and their cards are removed | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `a27aa4b` | feat | per-iteration times and stop reason in the search statistics; monotonic clock; selectable estimator of the next iteration | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `b6c63fd` | feat | script that summarizes the search depth per move from tournament logs | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `e14cf12` | feat | script that measures what each search technique saves | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `0cdf404` | fix | iterative deepening always completes depth 3; the time estimate could stop at depth 2 | moves with the iteration stopped at depth 2 (10 min + 5 s), % | 12 → 0 | -100.0 % |
| 2026-10-21 | `b1581f7` | feat | versioned quiescence comparison script | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `85beb50` | feat | the card keeps one tournament entry per time control | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `a33fa8e` | feat | retraining clears the measurements of the previous model; evaluate accepts h1 | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `9bbf2d0` | fix | truthful CLI help, Ctrl-C leaves the human player, drop unused bot helpers | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-21 | `b0cb157` | feat | skip the calibration when the number of openings is given | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-19 | `347b0ba` | feat | --max-depth for the tournament; depth-matched result explains the speed advantage | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-18 | `1dd8cb8` | feat | learning-rate decay on plateau, --lr-decay; duration estimate counts the cache | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-18 | `8ec1034` | feat | cache encoded training batches on disk | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-18 | `a403fd6` | feat | 10 % of the mate positions is the default training | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-18 | `fe7723e` | feat | quiescence search on by default for search bots (4 plies) | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `40571a4` | feat | optional quiescence search at the horizon | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `ec28d04` | feat | --seed for the TRAIN sample of the training CLI | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `5656f3d` | feat | effort is one million positions per point | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `fa412d6` | feat | effort is a percentage of the training rows | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `6a765d6` | feat | tournament report shows how the games ended | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `989dfd4` | feat | per-move logs for every tournament game | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `db4f659` | other | tournament defaults include nn4 (registered) | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `9c2095c` | feat | sparse-input neural evaluation model nn4 | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `d8086ef` | other | night-1 model list, skip unregistered models, explicit profile and tournament players | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `6a9de62` | fix | perspective-aware slotted entry bound, bound checks on random positions | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `3639b41` | feat | slotted and king-bucket features, king-bucket linear model | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `5b8f9b9` | fix | tournament defaults drop the unregistered nn8 player | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-17 | `519dbfe` | feat | h3t, the tuned classical reference, and the h3t-anchored tournament defaults | — | not measurable (Python engine, no command reproduces it) | — |

Internal, not itemised: 24 docs, 9 refactor, 5 chore, 4 results, 3 test, 2 data, 2 style (`1ab1001`…`eea7a02`).

## 1.0.0 (2026-10-16)

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-10-16 | `d1e0849` | fix | bake-off tag prefix, refuse to overwrite existing tagged models | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `27a9f12` | feat | representation bake-off script | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `2c3f555` | fix | mate-keep guard, mate-aware row count, tagged evaluate, rebuild reset on played games | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `5e62519` | feat | profile and tournament results are stored in the model cards | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `2cfe7db` | feat | mate-undersampled model variants and tagged model specs | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `36d36d7` | feat | model cards and history table for the trade-off comparison | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `9ac6254` | feat | piece-square tables plus classical terms model | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `e3c7a77` | feat | effort-based training for linear models: validation-aware estimate, trial tests | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `8c61b72` | feat | material linear model; remove linear_baseline | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `0a3a06b` | fix | requeue games of a dead pool, repair partial tails, reject bad script args | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `ee879a2` | feat | effort-based training for linear models | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `02c29a3` | feat | judge with rank correlation and best-move agreement by slice | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `3d4f8d4` | fix | harden tournament against crashes, truncated files and mixed time controls | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `25c6df1` | fix | validate validation loss, parallel featurization, clearer load and base-class errors | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `44d4eaf` | feat | linear evaluation core and tapered piece-square-table model | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `a942b79` | feat | parallel round-robin tournament | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `9023bbd` | fix | report skipped players, single-thread parallel workers in profiler | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `db28627` | fix | bounded-memory load_sample, n=0 batches, join-consistency test | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `7420f29` | feat | depth-accuracy profiler at fixed time per move | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `55a866d` | feat | dataset sidecar with split and quiet flag, sampler | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `ca04d9e` | other | Convert a local Lichess dump in parallel, drop illegal positions | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `ecd13ed` | feat | record the deepest completed iteration | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `fff8eff` | feat | data representation and training targets | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `574eb32` | other | Raw Lichess evaluations in Parquet: fetch script and 1M-position trial | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `ea86b20` | other | Fast transposition key and make/unmake in the advanced search | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `ba3d5cb` | other | Fast terminal detection with the same draw rules; search benchmark | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `2fd8de7` | other | Move the code into a src/chess_engine package and the docs into docs/ | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `6ad36e6` | other | Engine tests; record forfeits in PGN; compute SAN before pushing the move | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `21f6f60` | other | Package evaluation and knowledge; lint | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `f30d04c` | other | Fix model signs in the shipped CNN weights, NumPy MLP inference, strength match, more tests, lint-clean | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `ab20c20` | other | Refactor bots onto shared bases; restore tactical bot; CLI --model/--depth; normalize line endings | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `d8b3fd1` | other | Add models and training packages: extractors, registry, adapters, pipeline CLIs | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `f470fdf` | other | Move features/heuristics to an evaluation package; add OpeningBook | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `1ee37d6` | other | Refactor advanced search: shared helpers, bounded TT, faster-win bonus and truncation handling | — | not measurable (Python engine, no command reproduces it) | — |
| 2026-10-16 | `c35ef31` | other | Import from coursework (cleaned) | — | not measurable (Python engine, no command reproduces it) | — |

Internal, not itemised: 2 refactor (`a72312e`…`baad7d7`).
