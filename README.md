<h1 align="center">Chess AI Engine</h1>

<p align="center">A Rust alpha-beta chess engine with a small neural network (NNUE) that learned to imitate Stockfish.<br>
Play it in a window, plug it into any UCI interface, or rerun every measurement.</p>

<p align="center">
  <a href="https://github.com/JoaquinDeVA/chess-ai-engine/actions/workflows/ci.yml"><img src="https://github.com/JoaquinDeVA/chess-ai-engine/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <img src="https://img.shields.io/badge/license-MIT-green" alt="License">
  <img src="https://img.shields.io/badge/engine-Rust-b7410e" alt="Rust">
  <img src="https://img.shields.io/badge/protocol-UCI-769656" alt="UCI">
</p>

<p align="center"><img src="docs/img/gui-game.png" alt="The game window: an Italian game against the AI" width="720"></p>

The engine asks an evaluation function how good each position is. That function is a network of 768 inputs, one
hidden layer and one output, trained on the [Lichess evaluation database](https://database.lichess.org)
(Stockfish evaluations, CC0). A Python window plays against it, and a Python laboratory holds the rest of the
experiment: the data pipeline, the training and the matches that decide what stays.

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

The engine that plays is the Rust UCI binary with the **Piece-square network with threat inputs and both sides' views,
width 128 and eight output buckets** (`net_pst_threats_w128_ob8_both`) and eight search techniques, all fixed: see
[Results](docs/RESULTS.md#the-short-answer).

## Quick start

Python 3.11 or newer and a Rust toolchain ([`rustup`](https://rustup.rs)); `pip` compiles the Rust core
(a minute or two the first time).

```bash
git clone https://github.com/JoaquinDeVA/chess-ai-engine.git
cd chess-ai-engine
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,gui]"
cargo build --release --manifest-path rust/Cargo.toml --bin uci
```

Check the engine answers UCI:

```bash
printf 'uci\nisready\nposition startpos\ngo movetime 1000\n' | rust/target/release/uci
```

It lists its options and plays a move; the depth, nodes and move depend on the machine:

```text
id name chess_core
option name Hash type spin default 64 min 1 max 65536
option name Threads type spin default 1 min 1 max 64
option name Ponder type check default false
option name Book type string default
option name Tablebase type string default
option name Model type string default net_pst_threats_w128_ob8_both@e100-lr1e-3
uciok
readyok
info depth 12 score cp 20 nodes 996464 nps 2065750 hashfull 44 tbhits 0 time 482 pv e2e4 c7c5 b1c3 b8c6 g1f3 e7e6 d2d4 c5d4 f3d4 g8f6 c1e3 f8b4
bestmove e2e4 ponder c7c5
```

Any UCI interface (fastchess, Cute Chess) can play the binary. `pip install -e ".[ml,data]"` adds Keras and the
data tools for training.

## Play a game

```bash
python main.py
```

<table>
  <tr>
    <td width="50%"><img src="docs/img/gui-setup.png" alt="Player selection: who plays each colour and the time control"></td>
    <td width="50%"><img src="docs/img/gui-settings.png" alt="AI settings: depth, time per move, opening book, tablebases"></td>
  </tr>
  <tr>
    <td>Choose who plays each colour (human or AI) and the time control.</td>
    <td>The <b>Settings</b> button of every AI sets its depth, time per move, opening book and endgame tablebases.</td>
  </tr>
</table>

The window only passes the paths of the opening book and the endgame tablebases to the UCI binary, which plays
them itself, and asks it for every move.
The captures come from `python -m chess_lab.screenshots`, which draws the window offscreen.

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

- **Positions and labels.** The Lichess evaluation database, one line per position with Stockfish's evaluation.
  The project reads its first 126,000,000 lines, drops the illegal positions and keeps 124,923,027 rows
  (`src/chess_lab/datasets/build_raw_shards.py`, Parquet shards under `data/`, ignored by git).
- **Opening book.** Built from the same database by `src/chess_lab/datasets/build_opening_book.py`.
- **Endgame tablebases.** Syzygy tables up to five pieces, read by `shakmaty-syzygy`: they filter the moves at the root and give the result of covered positions inside the search.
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
| Play | `python main.py` |
| Use the engine from a GUI | `rust/target/release/uci` |
| See every step of the pipeline without running it | `DRY_RUN=1 bash src/chess_lab/pipeline.sh` |
| Rebuild the model table of the results | `python -m chess_lab.measure.report` |
| Refresh the window captures | `QT_QPA_PLATFORM=offscreen python -m chess_lab.screenshots` |
| Test | `pytest -m "not slow"` |
| Lint | `ruff check . && ruff format --check .` |
| Test the Rust core | `cargo test --release --manifest-path rust/Cargo.toml` |

The history of changes is the [changelog](CHANGELOG.md).

## Repository map

```text
rust/           the core: rules, search, evaluations, opening book and endgame tables (Rust)
src/chess_engine/
  uci.py        the UCI client the window plays through
  gui/          the window: board, game page, player selection and AI settings
src/chess_lab/  the laboratory (not needed to play)
  models/       the network, its cards and the export to the binary
  datasets/     the Lichess shards, their sidecars, the split and the opening book
  training/     fitting the networks and the training command
  measure/      judge, model evaluation, the results table and the round robin of SPRTs
  pipeline.sh   every stage, from training to the results table
docs/           RESULTS.md, MEASUREMENT.md and the images
tests/          the test suite
```

## Credits

Joaquín De Vicente Abad. The base framework (game loop, bot interface) and the first test suite come from the
course *Inteligencia Artificial e Ingeniería del Conocimiento* (Universidad CEU San Pablo). The search, the UCI
engine, the models and the tools are original work. The project uses
[python-chess](https://python-chess.readthedocs.io), [shakmaty](https://github.com/niklasf/shakmaty) and
[shakmaty-syzygy](https://github.com/niklasf/shakmaty-syzygy) (Rust), [PyO3](https://pyo3.rs),
[Stockfish](https://stockfishchess.org), the [Lichess evaluation database](https://database.lichess.org) (CC0) and
[fastchess](https://github.com/Disservin/fastchess). The pieces of the window are the cburnett set.

## License

[MIT](LICENSE)
