<h1 align="center">Chess AI Engine</h1>

<p align="center">A Rust alpha-beta chess engine with a small neural network (NNUE) that learned to imitate Stockfish.<br>
Speaks UCI: plug it into any chess interface, or rerun every measurement.</p>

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

The engine (`chess_core` v5.0.0) asks an evaluation function how good each position is. That function is a network of
768 inputs, one hidden layer and one output, trained on the [Lichess evaluation database](https://database.lichess.org)
(Stockfish evaluations, CC0). This repository holds only the engine: the rules, the search, the network evaluation, the
opening book and the endgame tablebases, behind a UCI binary.

## What it found

Every figure has its command or file in [Results](docs/RESULTS.md).

| Finding | Figure | Source |
|---|---|---|
| Moving the search to Rust made it faster | 2.58x in `uci bench` on one build (304 k to 784 k nodes per second; later speed-ups are in the changelog) | [Changelog](CHANGELOG.md) |
| Four techniques each won an SPRT against the search without them | null move +97, static exchange evaluation +64, table move first +57, incremental accumulator +35 Elo | [Round robin](docs/RESULTS.md#round-robin-rust-engine-fastchess) |
| The network beat the logistic model that played before it | +165.1 ± 32.9 Elo, 504 games (before the 2026-11-13 binary: orientative) | [Results](docs/RESULTS.md#retired-models) |
| Threat inputs and both sides' views each made the network stronger | `net_pst_threats_w64_both` against the retired `net_pst_w64`: +62.1 ± 18.5 Elo (1,092 games, H1); against `net_pst_w64_both`: +40.7 ± 18.5 (1,200 games) | [Results](docs/RESULTS.md#network-matches) |
| A wider network with output buckets replaced the playing one | `net_pst_threats_w128_ob8_both` against `net_pst_threats_w64_both`: +166.7 ± 29.0 Elo (464 games, H1) | [Results](docs/RESULTS.md#network-matches) |
| Four search techniques reached no verdict and were retired | `lmp`, `aspiration`, `history_malus`, `qs_tt` | [Results](docs/RESULTS.md#the-short-answer) |

The engine plays with the **piece-square network with threat inputs and both sides' views, width 128 and eight output
buckets** (`net_pst_threats_w128_ob8_both`) and eight search techniques, all fixed: see
[Results](docs/RESULTS.md#the-short-answer).

## Lichess Bot (`JdVA-CI`)

The engine plays on Lichess as [`JdVA-CI`](https://lichess.org/@/JdVA-CI). The block below is refreshed every week by
the `lichess-stats.yml` workflow from the Lichess API (the same data feeds the rating badges above).

<!-- BEGIN LICHESS STATS -->
| Time control | Rating | Games | Recent trend |
|---|---:|---:|---:|
| Bullet | — | 0 | — |
| Blitz | 2461 | 880 | -12 |
| Rapid | — | 0 | — |
| Classical | — | 0 | — |

*Updated 2026-12-11 · 384W / 209D / 300L in 893 games · [JdVA-CI on Lichess](https://lichess.org/@/JdVA-CI)*
<!-- END LICHESS STATS -->

## Quick start

A Rust toolchain ([`rustup`](https://rustup.rs)) is all that is needed.

```bash
git clone https://github.com/JoaquinDeVA/chess-ai-engine.git
cd chess-ai-engine
cargo build --release --bin uci
```

Check the engine answers UCI:

```bash
printf 'uci\nisready\nposition startpos\ngo movetime 1000\n' | target/release/uci
```

It lists its options and plays a move; the depth, nodes and move depend on the machine:

```text
id name chess_core
option name Hash type spin default 64 min 1 max 65536
option name Threads type spin default 1 min 1 max 64
option name Ponder type check default false
option name Book type string default
option name Tablebase type string default
option name ModelsDir type string default
option name Model type string default net_pst_threats_w128_ob8_both@e100-lr1e-3
uciok
readyok
info depth 12 score cp 20 nodes 996464 nps 2065750 hashfull 44 tbhits 0 time 482 pv e2e4 c7c5 b1c3 b8c6 g1f3 e7e6 d2d4 c5d4 f3d4 g8f6 c1e3 f8b4
bestmove e2e4 ponder c7c5
```

Any UCI interface (fastchess, Cute Chess, Arena) can play the binary.

**Release binaries.** Each Release ships two Linux builds: `x86-64-v3` (needs AVX2/BMI2, the fastest on any CPU from
about 2015 on) and `x86-64` (the portable baseline, for older processors).

## Model loading frontier (`schema 3`)

The engine and the code that trains the networks meet at a directory of model packages. A package is a folder named
after the model spec:

```text
<model-dir>/<spec>/
  model.json    the network, with "schema": 3 stated explicitly
  card.json     the model card: recipe and measurements
```

- `setoption name ModelsDir value <model-dir>` sets the directory; the `CHESS_MODELS_DIR` environment variable is the
  default when the option is not set.
- `setoption name Model value <spec>` loads `<model-dir>/<spec>/model.json`; a file path also works.
- With no directory, or the embedded spec, the engine plays with the network compiled into the binary, so it always
  has one to fall back on.
- A file with another `schema` is refused instead of guessed at; changing `Model` or `Tablebase` clears the
  transposition table.

## CLI tools

All are subcommands of the same binary (`target/release/uci`):

| Command | What it does |
|---|---|
| `uci` | Speaks the UCI protocol on stdin/stdout |
| `uci bench [repetitions] [model]` | Nodes and nodes per second over a fixed set of searches |
| `uci ttd <depth> <positions> [limit_s] [model]` | Nodes and time to a fixed depth over an EPD file (`bench/middlegame.epd`) |
| `uci schema` | Prints the network feature schema the binary understands |
| `uci encode [--stream]` | Encodes FENs from stdin into network inputs; `--stream` keeps reading line by line |
| `uci eval-batch <model> [--format bin\|text]` | Scores FENs with a network and reports the median time per row |
| `uci spsa` | Parameter tuning; built with `--features tune` |

## The path of one move

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/path-of-a-move-dark.svg">
  <img src="docs/img/path-of-a-move-light.svg" alt="From the board to a move: opening book, then endgame tablebases, then iterative-deepening search with the network">
</picture>

The book answers while the game follows it; with five pieces or fewer the tablebases keep the root moves that hold the
best result (when only one is left it is played at once); otherwise the search deepens one ply at a time (alpha-beta
with a transposition table, quiescence and the network) and plays the move of the deepest depth that finished when the
time runs out. With several threads, each one searches the same position; those that reached the depth of the main one
vote for their move, weighted by depth and score, and the main thread's move wins a tie.

## Where the data comes from

- **Positions and labels.** The Lichess evaluation database, one line per position with Stockfish's evaluation, read
  by the training repository.
- **Opening book and endgame tablebases.** The book is built from the same database; the tablebases are Syzygy tables
  up to five pieces, read by `shakmaty-syzygy`: they filter the moves at the root and give the result of covered
  positions inside the search.
- **Measurements.** Engine matches with [fastchess](https://github.com/Disservin/fastchess) and the SPRT test,
  described in [How a change is measured](docs/MEASUREMENT.md).

## Glossary

<details>
<summary>Terms used in this page and in the results</summary>

- **UCI**: the text protocol chess GUIs use to talk to an engine.
- **NNUE**: a small network whose first layer is updated incrementally as pieces move, so it is cheap to evaluate.
- **Alpha-beta**: minimax search that skips lines that cannot change the result.
- **Quiescence**: a short search of captures at the end of the main one, so the evaluation is not taken mid-exchange.
- **Transposition table**: a cache of positions already searched, shared by every move order that reaches them.
- **SPRT**: a match that stops as soon as the score proves a change better or not worse, instead of at a fixed number of games.
- **Elo / LLR**: the strength difference measured, and the log-likelihood ratio that tells the SPRT when to stop.
- **Spearman**: how well the order a model gives to positions matches Stockfish's order.

</details>

## Commands

| To | Run |
|---|---|
| Build | `cargo build --release --bin uci` |
| Use the engine from a GUI | `target/release/uci` |
| Test | `cargo test --release` |
| Lint | `cargo clippy --all-targets -- -D warnings` and `cargo fmt --check` |

The history of changes is the [changelog](CHANGELOG.md).

## Repository map

```text
src/
  board/        the rules and move generation
  search/       alpha-beta search, transposition table, time control
  eval/         the network and its incremental accumulator
  knowledge/    opening book and endgame tablebases
  bin/uci/      the UCI binary and its CLI subcommands
models/         the embedded network package
bench/          the middlegame positions used by `uci ttd`
tests/          the test suite
scripts/        local check and Lichess statistics refresh
docs/           RESULTS.md, MEASUREMENT.md, the Lichess statistics and the images
```

Sibling repositories: the **training lab** (datasets, training, model evaluation and the round robin of SPRTs; it
produces the model packages this engine loads) and the
[search visualizer demo](https://github.com/JoaquinDeVA/chess-search-visualizer).

## Credits

Joaquín De Vicente Abad. The search, the UCI engine, the models and the tools are original work. The project uses
[shakmaty](https://github.com/niklasf/shakmaty) and [shakmaty-syzygy](https://github.com/niklasf/shakmaty-syzygy)
(Rust), [Stockfish](https://stockfishchess.org), the [Lichess evaluation database](https://database.lichess.org) (CC0)
and [fastchess](https://github.com/Disservin/fastchess).

## License

[MIT](LICENSE)
