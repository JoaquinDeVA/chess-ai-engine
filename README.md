<h1 align="center">Chess AI Engine</h1>

<p align="center">A pure-Rust UCI chess engine with integer alpha-beta search and an incremental NNUE evaluation network.<br>
Plug it into any UCI interface, load external <code>schema 4</code> networks, or reproduce every benchmark.</p>

<p align="center">
  <a href="https://github.com/JoaquinDeVA/chess-ai-engine/actions/workflows/ci.yml"><img src="https://github.com/JoaquinDeVA/chess-ai-engine/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
  <img src="https://img.shields.io/badge/engine-Rust-b7410e" alt="Rust">
  <img src="https://img.shields.io/badge/protocol-UCI-769656" alt="UCI">
  <a href="https://lichess.org/@/JdVA-CI"><img src="https://img.shields.io/badge/Lichess%20Bot-JdVA--CI-black" alt="Lichess Bot JdVA-CI"></a>
  <a href="https://lichess.org/@/JdVA-CI"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2FJoaquinDeVA%2Fchess-ai-engine%2Fmain%2Fdocs%2Flichess_stats.json&query=%24.perfs.bullet.badge&label=Lichess%20Bullet&color=blue" alt="Lichess Bullet"></a>
  <a href="https://lichess.org/@/JdVA-CI"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2FJoaquinDeVA%2Fchess-ai-engine%2Fmain%2Fdocs%2Flichess_stats.json&query=%24.perfs.blitz.badge&label=Lichess%20Blitz&color=blue" alt="Lichess Blitz"></a>
  <a href="https://lichess.org/@/JdVA-CI"><img src="https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fraw.githubusercontent.com%2FJoaquinDeVA%2Fchess-ai-engine%2Fmain%2Fdocs%2Flichess_stats.json&query=%24.perfs.rapid.badge&label=Lichess%20Rapid&color=blue" alt="Lichess Rapid"></a>
</p>

`chess_core` is a standalone UCI chess engine written in pure Rust (latest release: v5.0.0). It pairs an integer
alpha-beta search with a compact NNUE evaluation network: **6,149 inputs** (piece-square features for 8 king buckets
plus `5` dense threat inputs), an incremental **`128 × 2` accumulator** (both perspectives sharing the same first-layer
weights, `SCReLU` activation, `i16` with AVX2), and **8 output buckets** selected by piece count (`789,256`
parameters), trained on Stockfish evaluations from the [Lichess evaluation database](https://database.lichess.org)
(CC0).

> **Note:** `main` is ahead of v5.0.0 (version `6.0.0`, pending release; `schema 4`, `i16` AVX2 evaluation, trained `kb8` epoch-25 network; Elo SPRT
> against v5.0.0 pending). For the last tagged release, see [v5.0.0](https://github.com/JoaquinDeVA/chess-ai-engine/releases).

This repository holds only the engine: board representation and move generation, search, NNUE evaluation, opening book,
Syzygy endgame tablebases, and the `uci` binary.

## Lichess Bot (`JdVA-CI`)

The engine plays live on Lichess as [`JdVA-CI`](https://lichess.org/@/JdVA-CI). The table below and the rating badges
above are refreshed weekly from the Lichess API by the `lichess-stats.yml` workflow.

<!-- BEGIN LICHESS STATS -->
| Time control | Rating | Games | Recent trend |
|---|---:|---:|---:|
| Bullet | — | 0 | — |
| Blitz | 2513 | 958 | -1 |
| Rapid | 2300? | 1 | 0 |
| Classical | — | 0 | — |

*Updated 2026-12-15 · 424W / 229D / 321L in 974 games · [JdVA-CI on Lichess](https://lichess.org/@/JdVA-CI)*
<!-- END LICHESS STATS -->

## Quick start

### Prebuilt binaries

[GitHub Releases](https://github.com/JoaquinDeVA/chess-ai-engine/releases) ship `uci-linux-x86_64-v3`, built for
`x86-64-v3` (requires AVX2/BMI2: x86-64 CPUs from ~2015 onward). On older processors, build from source.

### Build from source

Only a Rust toolchain ([`rustup`](https://rustup.rs)) is required:

```bash
git clone https://github.com/JoaquinDeVA/chess-ai-engine.git
cd chess-ai-engine
cargo build --release --bin uci
```

The build targets `x86-64-v3` (`.cargo/config.toml`). For a processor without AVX2, override it (slower):

```bash
RUSTFLAGS="-C target-cpu=x86-64" cargo build --release --bin uci
```

### Verify UCI output

```bash
printf 'uci\nisready\nposition startpos\ngo movetime 1000\n' | target/release/uci
```

The binary lists all UCI options and plays a move (depth, node count, and PV vary with hardware):

```text
id name chess_core
option name Hash type spin default 64 min 1 max 65536
option name Threads type spin default 1 min 1 max 64
option name Ponder type check default false
option name Book type string default
option name Tablebase type string default
option name ModelsDir type string default
option name Model type string default net_pst_threats_kb8_w128_ob8_both@e100
uciok
readyok
info depth 12 score cp 20 nodes 996464 nps 2065750 hashfull 44 tbhits 0 time 482 pv e2e4 c7c5 b1c3 b8c6 g1f3 e7e6 d2d4 c5d4 f3d4 g8f6 c1e3 f8b4
bestmove e2e4 ponder c7c5
```

Any UCI-compatible GUI or tournament manager (fastchess, Cute Chess, Arena, En Croissant) can run the binary directly.

## Architecture

### From the board to a move

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/path-of-a-move-dark.svg">
  <img src="docs/img/path-of-a-move-light.svg" alt="From the board to a move: opening book, Syzygy endgame tablebases, and iterative-deepening alpha-beta search with NNUE">
</picture>

When asked for a move, the engine checks the opening book first, then filters root moves through Syzygy endgame
tablebases whenever five or fewer pieces remain (playing immediately if a single optimal move is left). Otherwise it
runs iterative-deepening alpha-beta search and returns the best move from the deepest completed iteration when time
expires.

Active search components:

- **Search & pruning:** Principal Variation Search (PVS), null-move pruning, reverse futility pruning (RFP), futility
  pruning, late move reductions (LMR), internal iterative reductions (IIR), check extensions, and quiescence search with
  check evasions.
- **Move ordering:** transposition-table move first, static exchange evaluation (SEE) for captures, killer moves,
  history heuristic with gravity and malus, and continuation history.
- **Storage & endgames:** 16-byte lock-free transposition table; Syzygy tablebases (`shakmaty-syzygy`) for root move
  filtering and in-tree WDL probing.
- **Parallelism:** Lazy SMP across `Threads` workers with root move rotation and depth/score voting among threads
  reaching the main thread's depth.

### Evaluation network (NNUE)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/nnue-architecture-dark.svg">
  <img src="docs/img/nnue-architecture-light.svg" alt="NNUE architecture: 6,149 inputs (piece-square features for 8 king buckets plus 5 dense threat inputs) into a shared 128 x 2 SCReLU incremental accumulator and 8 piece-count output buckets">
</picture>

The embedded default network is `net_pst_threats_kb8_w128_ob8_both@e100`:

- **Inputs (6,149):** 6,144 sparse piece-square features (8 king buckets × 6 piece types × 2 colors × 64 squares),
  with the board mirrored left-right when the viewing side's king stands on files e–h, updated incrementally on
  make/unmake (a king move that changes bucket or side refreshes through a Finny table), plus 5 dense threat inputs
  (best capture per side, en-prise count per side, in-check flag) computed at each leaf and added to the side-to-move
  accumulator.
- **Hidden layer (`128 × 2`):** two 128-unit accumulators (side-to-move and opponent perspectives) sharing the same
  first-layer weights, concatenated after `SCReLU` activation, `clamp(x, 0, 1)²` (`256` features). Weights are
  quantized to `i16` when a model is loaded.
- **Output (8 buckets):** eight linear output heads selected by total piece count (`789,256` parameters in total),
  trained on Stockfish evaluations from the Lichess database (CC0).

## Key results

Every measurement, methodology detail, and command is documented in [Results](docs/RESULTS.md) and
[Measurement](docs/MEASUREMENT.md); release history is in [Changelog](CHANGELOG.md).

| Milestone | Measured result | Details |
|---|---|---|
| Rust engine & integer search optimizations | 2.58× initial speedup in `uci bench` (304k → 784k nps), progressing to 2.48M nps in `uci ttd 12` | [Speed benchmarks](docs/RESULTS.md#speed-benchmarks), [Changelog](CHANGELOG.md) |
| Core search techniques (SPRT validated) | Null-move +97.4, LMR (null-window) +73.1, SEE +64.5, TT move +56.5, history gravity +50.5, incremental accumulator +35.5, check extensions +29.2, quiescence evasions +27.2, PVS +22.8, history +20.0 Elo | [Search techniques](docs/RESULTS.md#search-techniques) |
| Linear model → NNUE | +165.1 ± 32.9 Elo (504 games, SPRT H1) | [Evaluation progression](docs/RESULTS.md#evaluation-progression) |
| Dual-perspective accumulator & threat inputs | `w64_both` with threats vs single-perspective `w64`: +62.1 ± 18.5 Elo (1,092 games, H1); vs `w64_both`: +40.7 ± 18.5 Elo (1,200 games) | [Evaluation progression](docs/RESULTS.md#evaluation-progression) |
| Width 128 + 8 output buckets (`w128_ob8_both`) | +166.7 ± 29.0 Elo vs `net_pst_threats_w64_both@e100` (464 games, SPRT H1) | [Evaluation progression](docs/RESULTS.md#evaluation-progression) |

## Model loading frontier (`schema 4`)

The engine exchanges networks with external training pipelines through a directory of self-contained model packages,
each named after its spec:

```text
<model-dir>/<spec>/
  model.json    network weights and metadata ("schema": 4)
  card.json     training recipe and evaluation metrics
```

- `setoption name ModelsDir value <model-dir>` configures the package directory (`CHESS_MODELS_DIR` provides the
  default when the option is unset).
- `setoption name Model value <spec>` loads `<model-dir>/<spec>/model.json`; passing a direct file path also works.
- Without a directory (or with the embedded spec), the binary falls back to its compiled-in network.
- Unsupported `schema` versions are rejected explicitly rather than guessed. Changing `Model` or `Tablebase` clears
  the transposition table.

## CLI tools

All utilities are subcommands of the single `target/release/uci` binary:

| Command | Purpose |
|---|---|
| `uci` | Runs the UCI protocol loop on stdin/stdout |
| `uci bench [repetitions] [model]` | Measures total nodes and nodes/s across a fixed benchmark suite |
| `uci ttd <depth> <positions> [limit_s] [model]` | Measures nodes and time-to-depth over an EPD suite (e.g. `bench/middlegame.epd`) |
| `uci schema` | Prints the network feature schema supported by the binary |
| `uci encode [--features pst_threats_kb8] [--stream]` | Encodes FENs from stdin into network input vectors (`--stream` processes line by line) |
| `uci eval-batch <model> [--format bin\|text]` | Evaluates FENs with a network and reports median microseconds per position |
| `uci spsa` | SPSA parameter tuning harness (requires `--features tune`) |

## Development

| Task | Command |
|---|---|
| Release build | `cargo build --release --bin uci` |
| Run test suite | `cargo test --release` |
| Lint | `cargo clippy --all-targets -- -D warnings` |
| Format check | `cargo fmt --check` |
| Full local verification | `bash scripts/check.sh` |

## Repository map

```text
src/
  board/        board representation, legal move generation, attack maps
  search/       alpha-beta search, move ordering, lock-free TT, Lazy SMP, time control
  eval/         NNUE network, incremental accumulator, threat features, schema 4 loader
  knowledge/    opening book and Syzygy endgame tablebases
  bin/uci/      UCI protocol handler and CLI subcommands
models/         embedded default network (`model.json`)
bench/          middlegame EPD positions used by `uci ttd`
tests/          unit and integration test suite
scripts/        local verification (`check.sh`), doc validator (`check_docs.py`), and Lichess stats updater
docs/           RESULTS.md, MEASUREMENT.md, Lichess stats JSON, and SVG diagrams
```

## Ecosystem

- **Training lab** (sibling repository): dataset preparation, NNUE training, static evaluation, and fastchess SPRT
  orchestration that produce the `schema 4` model packages loaded by this engine.
- **[Search visualizer demo](https://github.com/JoaquinDeVA/chess-search-visualizer)**: interactive web visualizer for
  exploring search trees and evaluations (interface and README in Spanish).

## Glossary

<details>
<summary>Terms used in this README and in the benchmark reports</summary>

- **UCI (Universal Chess Interface):** text protocol used by chess GUIs and tournament managers to control engines.
- **NNUE (Efficiently Updatable Neural Network):** a shallow neural network whose first layer is updated incrementally
  as pieces move, keeping per-node evaluation cheap.
- **Alpha-beta / PVS:** minimax search with pruning that skips branches proven worse than an already-found line; PVS
  searches non-principal moves with a zero-width window first.
- **Quiescence search:** tactical search of captures and check evasions at the search horizon to avoid horizon-effect
  blunders.
- **Transposition table (TT):** lock-free hash table caching previously searched positions across different move orders.
- **SEE (Static Exchange Evaluation):** fast estimate of the material outcome of a capture sequence on a single square.
- **SPRT (Sequential Probability Ratio Test):** statistical test that stops a match as soon as the log-likelihood ratio
  (LLR) proves a change stronger (H1) or not stronger (H0).
- **Syzygy tablebases:** precomputed exact endgame databases (up to 5 pieces here) used to filter root moves and probe
  WDL outcomes during search.

</details>

## Credits

Created by Joaquín De Vicente Abad. The search, UCI engine, NNUE implementation, and tooling are original work.

This project builds on [shakmaty](https://github.com/niklasf/shakmaty) and
[shakmaty-syzygy](https://github.com/niklasf/shakmaty-syzygy), trains on Stockfish evaluations from the
[Lichess evaluation database](https://database.lichess.org) (CC0), and measures engine strength with
[fastchess](https://github.com/Disservin/fastchess) and [Stockfish](https://stockfishchess.org).

## License

[MIT](LICENSE)
