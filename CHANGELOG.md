# Changelog

Every behaviour change (`feat`, `fix`, `perf`, `retire`, `revert`) is listed with its date, commit, summary, measured metric, and before → after delta. Refactors, tests, and documentation commits are tallied at the end of each milestone. Releases are tagged (`v1.0.0`–`v5.0.0`), newest first.

How the numbers were measured (single thread unless noted; see `docs/MEASUREMENT.md` for the procedure):

- **ttd 9 / ttd 11 / ttd 12**: `uci ttd <depth> bench/middlegame.epd 30` — nodes and time to fixed depth over the 20 middlegame positions. Single-threaded node counts are deterministic; times and nodes/s are medians of alternated runs.
- **bench**: `uci bench` (and `bench 5` / `bench 6` variants) — deterministic node counts and median nodes/s of alternated runs.
- **Elo SPRT**: `fastchess` matches with a sequential probability ratio test; bounds, game counts, and time controls are noted per row, with full tables in `docs/RESULTS.md`. "No verdict" means the match was stopped before crossing ±2.94.
- Rows measured on 2026-11-14 compare parent vs commit across 6 alternated runs (3 for `4039739` and `7366a6b`, which search without pruning); differences below ~2 % in nodes/s are within single-machine measurement noise.
- "estimated" marks a single-run measurement; "not measured" means no benchmark or match was run for the change.
- Git tags exist for v1.0.0–v3.1.0 and from v6.0.0 onward; versions 3.2.0–5.0.0 were listed here but never tagged.

## [Unreleased]

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-12-29 | `9f22599` | perf | Post-`shakmaty` throughput & staged move generation overhaul (`fc15f8d`, `fb3d5a5`, `ef2a0b6`, `9e15ede`, `9f22599`; new search signature): const empty-board slider rays, inline BMI2 slider table with unchecked lookups, cached `kings` and shrunk `UndoInfo`, panic-free pawn shifts and pin-free fast path, `Position::is_legal` / `is_legal_with_pinned`, unified 16-bit `Move` (retiring `MoveId`, `Move(0)` = `None` in TT), explicit 2×-unrolled aligned AVX2 accumulator kernels, zero-copy `apply_null` via slot aliasing, 2×-unrolled dense SCReLU, cached `pos.is_check()` in threats, true staged `MovePicker` with newest-first killers and lazy `pinned` cache, pooled `i16` quiescence scores (dropping `ORDER_BITS`), and stalemate-free quiescence (`drawn_by_rule` only); lazy NNUE accumulator updates tested and discarded (−7.8 % to −9.2 % nps) | `uci bench 5` nodes (new signature)<br>`uci bench 5` nps (5× alt., `x86-64-v3`)<br>`uci ttd 11` nps / wall (5× alt.)<br>`uci ttd 12` nodes / nps / wall (5× alt.)<br>`uci ttd 13` nodes / nps / wall (3× alt.)<br>first-move cuts (`ttd 11` diagnostics)<br>Elo | 51,021 → 54,463<br>3,287,335 → 3,519,920<br>3,459,364 / 1.471 s → 3,728,877 / 1.457 s<br>8.73M / 3.39M / 2.724 s → 7.33M / 3.70M / 2.130 s<br>14.67M / 3.33M / 4.560 s → 13.06M / 3.62M / 3.756 s<br>77.8 % → 80.3 %<br>pending SPRT | +6.7 %<br>+7.1 %<br>+7.8 % / −1.0 %<br>−16.0 % / +9.1 % / −21.8 %<br>−11.0 % / +8.9 % / −17.6 %<br>+2.5 pp<br>— |
| 2026-12-29 | `0355a34` | perf | Remove `shakmaty` completely (`9315577`, `4ca4561`, `0355a34`) and replace `board/` with a self-contained pure-Rust chess layer: bitboards + 64 B mailbox, in-place make/unmake (`UndoInfo`, zero `Chess::clone()`), 16-bit packed `Move` (`MoveList` 2.2 KB → 544 B), BMI2 `_pext_u64` slider attacks with portable magic bitboard fallback, unified legal movegen, compile-time SplitMix64 Zobrist, and standard FEN/UCI; adds standalone 6-position `tests/perft.rs` | `uci bench 5` nodes<br>`uci bench 5` nps (`x86-64-v3`, estimated)<br>`uci ttd 11` median time (`x86-64-v3`, estimated)<br>`uci ttd 11` nps (`x86-64-v3`, estimated)<br>Elo | 51,021 → 51,021<br>1,495,405 → 2,855,491<br>0.08 s → 0.06 s<br>2,270,376 → 3,403,645 (4.62M → 4.55M nodes)<br>not measured | 0<br>+90.9 %<br>−25.0 %<br>+49.9 %<br>— |
| 2026-12-28 | `8df1999` | feat | Add UCI `Contempt` option (`spin`, default `0`, range `-100..=100`): zero-sum draw score (`-contempt` for the root side, `+contempt` for the opponent, inverted on `go ponder` to stay consistent with the TT; clears TT on change) | `uci bench` nodes<br>Elo | 51,021 → 51,021<br>not measured | 0<br>— |
| 2026-12-27 | `b38a5ee` | perf | Cache/SMT and Lazy SMP optimizations: `History` and `ContinuationHistory` stored as `i16` (`dfb0acd`, halving `ContinuationHistory` to 576 KiB/thread), single-pass fused dense threat addition (`f872f79`), persistent helper `Memory` reused across moves (`15dd386`), and docs/comment sync (`b38a5ee`); `_MM_HINT_T1`/`T2` prefetch hints measured slower than `T0` and discarded | `uci bench` nodes<br>`ttd 12` `t=1`<br>`ttd 13` `t=4`<br>`ttd 13` `t=6`<br>Elo `t=4` vs `t=6` (10 s + 0.2 s, [0, 5]) | 51,021 → 51,021<br>4.03 s → 4.03 s<br>5.83 s → 3.88 s (vs `760b23f`)<br>7.28 s → 4.12 s (vs `760b23f`)<br>no verdict (stopped, 682 g, LLR +1.59) | 0<br>0.0 %<br>+33.6 %<br>+43.4 %<br>+34.86 ± 14.96 |
| 2026-12-27 | `6a9896b` | feat | Mop-up bonus band (`NET_EVAL_LIMIT = 1248`, `EVAL_LIMIT = 1600`) for pawnless winning endgames with ≤ 6 pieces (keeps network scale and TT 12-bit slot unchanged) | `KQK`/`KRK`/`KBBK` vs Stockfish (250 ms/move)<br>Elo `t=1` vs `760b23f` (10 s + 0.2 s, [−5, 0]) | 0/6 (all threefold draws) → 6/6 checkmate (7–31 plies)<br>no verdict (stopped, 1,558 g, LLR +2.65) | +6/6<br>+22.78 ± 10.17 |
| 2026-12-27 | `dcbea5f` | fix | Keep table move first in Lazy SMP helper roots and rotate only remaining moves (`len > 2`) | `ttd 13` `t=4` vs `760b23f`<br>`ttd 13` `t=6` vs `760b23f`<br>Elo `t=4` vs `760b23f` (10 s + 0.2 s, [0, 5]) | 5.83 s → 3.78 s<br>7.28 s → 4.94 s<br>no verdict (stopped, 700 g, LLR +2.86) | +35.3 %<br>+32.2 %<br>+67.86 ± 15.5 |
| 2026-12-27 | `760b23f` | perf | Search and clock-policy constants tuned via two sequential SPSA runs at 60 s + 2 s (1,000 pairs each; `null_move_reduction_base` 2→3, `rfp_margin_per_ply` 81→80, `futility_margin_per_ply` 63→65, `lmr_base` 90→89, `lmr_divisor` 223→222, `lmr_history_threshold` 175→162, `history_bound` 16384→15951; `tm_next_iteration_cost` 350→348, `tm_soft_share` 400→407, `tm_stability_0` 250→251, `tm_stability_2` 90→91, `tm_stability_3` 80→79, `tm_stability_4` 75→77, `tm_node_share_pivot` 150→154, `tm_node_share_scale` 135→136, `tm_hard_mult` 300→302) | `uci bench` nodes<br>Elo `both` (10 s + 0.2 s, [0, 5])<br>Elo `search` (10 s + 0.2 s, [0, 5])<br>Elo `tm` (10 s + 0.2 s, [0, 5]) | 52,587 → 51,021<br>baseline → H1 (1,610 g, LLR +2.95)<br>baseline → H1 (1,790 g, LLR +2.95)<br>baseline → no verdict (stopped, 2,522 g, LLR +1.41) | −3.0 %<br>+30.07 ± 10.86<br>+27.82 ± 10.35<br>+9.92 ± 8.41 |

## [7.0.0] - 2026-12-17

This version embeds `net_pst_threats_kb8_w256_ob8_both@e100` (trained to epoch 56, validation loss `0.62155`, test excess `0.0583`). This epoch has not been played in an Elo match; epoch 25 of the same recipe passed an SPRT `[0, 5]` against v5.0.0 at 10 s + 0.2 s.

Endgame tablebases are removed. The UCI options `SyzygyPath` and `Tablebase` no longer exist (`setoption` answers `info string unknown option`), `info` lines no longer carry `tbhits`, and `chess_core::knowledge::tablebase`, `search::TB_WIN` and `search::TB_BOUND` are gone from the library API.

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-12-17 | `c439336` | retire | Syzygy endgame tablebases (root and in-tree probing, `SyzygyPath`/`Tablebase` options, `tbhits`, the `shakmaty-syzygy` dependency and the versioned test tables); removed by decision, not on Elo evidence | `uci bench` nodes<br>Elo | 51,655 → 51,655<br>not measured | 0<br>— |
| 2026-12-16 | `064d0c6` | feat | Embedded network widened to `256 × 2` (epoch 56, weights clipped during training, weight decay `2e-3`), replacing `net_pst_threats_kb8_w128_ob8_both@e100` | `uci bench` nodes<br>`uci bench 5` nodes/s (estimated)<br>Test excess<br>Spearman<br>Elo | 54,036 → 51,655<br>2.21M → 1.92M<br>0.0638 → 0.0583<br>0.7714 → 0.7965<br>not measured | —<br>−13 %<br>−0.0055<br>+0.0251<br>— |

## [6.0.0] - 2026-12-15

Model files move to `schema 4`; `schema 3` files are rejected. This version embeds `net_pst_threats_kb8_w128_ob8_both@e100` (trained to epoch 25, validation loss `0.62563`, test excess `0.0638`; Elo SPRT against v5.0.0 not yet measured). Releases no longer publish the portable `x86-64` binary; processors without AVX2 need a build from source.

Schema 4 files and i16/AVX2 quantization are incompatible with v5.0.0.

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-12-12 | `04de086` | perf | Transposition table backed by Linux transparent huge pages (`MADV_HUGEPAGE`, zero new dependencies) | `uci ttd 10` (`Hash 64`, 4 alternated)<br>`depth 13` (`Hash 2048`, 3 alternated) | 2,371,704 → 2,398,368 nps<br>1,945,599 → 2,123,864 nps | +1.1 %<br>+9.2 % |
| 2026-12-12 | `0ec4e86` | feat | Embedded trained `net_pst_threats_kb8_w128_ob8_both@e100` (epoch 25, `val 0.62563`, test excess `0.0638`, Spearman `0.7714`) | `uci bench 5` nodes<br>Elo | placeholder → 51,643<br>not measured | —<br>— |
| 2026-12-12 | `cc7bcfb` | perf | Evaluation quantized to `i16` (accumulator ×181, output weights ×512) with an AVX2 SCReLU kernel; the accumulator width must be a multiple of 16; model files stay `f32` and are quantized on load; speeds measured with output weights ×64 | `uci ttd 12` nodes/s, `x86-64-v3`<br>`uci ttd 12` nodes/s, portable `x86-64`<br>`uci eval-batch`, `x86-64-v3`<br>Elo | 2,018,024 → 2,130,282<br>1,682,293 → 1,372,881<br>2.863 → 2.444 µs<br>not measured | +5.6 %<br>−18.4 %<br>−14.6 %<br>— |
| 2026-12-12 | `9a4d114` | feat | Standard UCI options (`Move Overhead`, `UCI_ShowWDL`, `SyzygyPath`/`SyzygyProbeDepth`), `seldepth` and WDL output, and 50-move-aware root tablebase probing with `TB_WIN` distance scores | Elo | not measured | — |
| 2026-12-12 | `410432a` | feat | `schema 4`: inputs `pst_threats_kb8` (6,149 with 8 king buckets, board mirrored by the king's side), SCReLU activation, Finny table for king refreshes, scores on the Lichess scale (logit × 271.59, clipped to ±1248) with pruning margins rescaled ×1.5634 pending re-tuning | Elo | not measured | — |

## [5.0.0] - 2026-12-11

The Rust UCI core is now a standalone repository (`chess_core` 5.0.0). The training laboratory and demo are kept outside it (the training code is not published) and interact with the engine solely through the UCI binary and a model directory.

- **Separation.** PyO3/maturin bindings, the GUI, and the `pst_threats_kpz` feature set are removed. The search tree is unchanged (`uci bench 1` still searches 58,087 nodes).
- **Model loading frontier.** A model package is a directory `<model-dir>/<spec>/` containing `model.json` (`schema 3`) and `card.json`. The UCI option `ModelsDir` (or `CHESS_MODELS_DIR`) sets the directory and `Model` selects a package by folder name or direct `.json` path; the embedded network remains the fallback.
- **CLI subcommands.** Added `uci schema` (prints the feature schema), `uci encode [--stream]` (encodes FENs to network inputs), and `uci eval-batch <model> [--format bin|text]` (scores FENs and reports evaluation time per row).
- **Ponder and clock.** `Ponder` adds a time bonus to the search, and `info string clock` reports the allocated time budget.
- **Fix.** Positions covered by endgame tablebases no longer drop mating lines: the search preserves the mating line.
- **CI/CD.** Releases publish two Linux binaries (`x86-64-v3` with AVX2/BMI2 and a portable `x86-64` baseline), and a weekly workflow refreshes the Lichess bot ratings in the README.

### Engine changes included since 4.0.0

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-12-10 | `b3c0a25` | fix | Futility pruning no longer skips quiet moves while every move searched so far is mated or lost in tablebases | `uci bench 1` nodes<br>`uci ttd 12 bench/middlegame.epd 30` nodes<br>Elo SPRT [−5, 0] vs `13cfe05`, stopped at 800 rounds / 1,600 games | 58,087 → 58,087<br>11,620,513 → 11,620,514<br>+9.1 ± 11.6 (LLR +1.05, no verdict) | 0 %<br>0 %<br>— |
| 2026-12-10 | `505ba26` | perf | Transposition table slot shrunk from 32 to 16 bytes, doubling entries for the same `Hash` | `uci bench 1` nodes<br>`uci ttd 12 bench/middlegame.epd 30` nodes<br>Elo SPRT [−5, 0] vs `13cfe05`, stopped at 800 rounds / 1,600 games | 58,087 → 58,087<br>11,258,294 → 11,620,513<br>+10.4 ± 12.2 (LLR +1.13, no verdict) | 0 %<br>+3.2 %<br>— |
| 2026-12-10 | `5e766ed` | fix | Empty `Tablebase`/`Book` disables them, changing `Tablebase`/`Model` clears the TT, and a drawn root preserves `searchmoves` (with `88c7eec`) | `uci bench 1` nodes<br>nodes/s (`uci bench 3`, single run, estimated) | 58,087 → 58,087<br>2.14 M → 2.26 M | 0 %<br>— |
| 2026-12-10 | `6a9e07a` | perf | Inline accumulator updates and build the quiescence move picker in place; identical search tree | `uci bench 1` nodes<br>`uci ttd 12 bench/middlegame.epd 30` nodes<br>nodes/s vs previous commit | 58,087 → 58,087<br>11,258,294 → 11,258,294<br>2.38 M → 2.48 M | 0 %<br>0 %<br>+3.9 % |
| 2026-12-10 | `e257883` | perf | Generate captures only at depth 1 and fill the move picker in place; identical search tree | `uci bench 1` nodes<br>`uci ttd 12 bench/middlegame.epd 30` nodes<br>nodes/s vs previous commit | 58,087 → 58,087<br>11,258,294 → 11,258,294<br>2.20 M → 2.39 M | 0 %<br>0 %<br>+8.6 % |
| 2026-12-10 | `0b109f0` | perf | Fill the quiescence move list in place instead of copying; identical search tree | `uci bench 1` nodes<br>`uci ttd 12 bench/middlegame.epd 30` nodes<br>nodes/s vs previous commit | 58,087 → 58,087<br>11,258,294 → 11,258,294<br>— | 0 %<br>0 %<br>+1.5 % |
| 2026-12-10 | `fd0989b` | perf | Keep the best sort key at hand during move selection; identical search tree | `uci bench 1` nodes<br>`uci ttd 12 bench/middlegame.epd 30` nodes<br>nodes/s vs previous commit | 58,087 → 58,087<br>11,258,294 → 11,258,294<br>— | 0 %<br>0 %<br>+1.5 % |
| 2026-12-10 | `ec827e4` | perf | Build the move picker without an intermediate grouping pass; identical search tree | `uci bench 1` nodes<br>`uci ttd 12 bench/middlegame.epd 30` nodes<br>nodes/s vs previous commit | 58,087 → 58,087<br>11,258,294 → 11,258,294<br>— | 0 %<br>0 %<br>+3.5 % |
| 2026-12-10 | `e09553b` | perf | Skip ordering quiet moves that futility pruning will skip; identical search tree | `uci bench 1` nodes<br>`uci ttd 12 bench/middlegame.epd 30` nodes<br>nodes/s vs previous commit | 58,087 → 58,087<br>11,258,294 → 11,258,294<br>— | 0 %<br>0 %<br>+5.3 % |
| 2026-12-10 | `286912f` | perf | Pass a node's move list by reference; identical search tree | `uci bench 1` nodes<br>`uci ttd 12 bench/middlegame.epd 30` nodes/s (measured with `31b4461`) | 58,087 → 58,087<br>within layout noise | 0 %<br>−0.69 % |
| 2026-12-10 | `31b4461` | fix | Positions with extra material no longer panic in null-move or move ordering (up to 270 legal moves) | `uci bench 1` nodes<br>`uci ttd 12 bench/middlegame.epd 30` nodes/s (measured with `286912f`) | 58,087 → 58,087<br>within layout noise | 0 %<br>−0.69 % |
| 2026-12-09 | `13cfe05` | perf | Killer moves are quiet moves only, and quiet promotions are ordered with noisy moves | `uci bench 1` nodes<br>Elo SPRT [−5, 0] vs `afb79f2`, stopped at 1,195 rounds / 2,390 games | 53,349 → 58,087<br>+13.7 ± 9.8 (LLR +2.16, no verdict) | +8.9 %<br>— |
| 2026-12-09 | `49d77bc` | feat | Probe endgame tablebases inside the search tree and report `tbhits`; without tables the tree is unchanged | `uci bench 1` nodes (no tables)<br>Elo SPRT [0, 5] vs SPSA base, stopped at 2,600 rounds / 5,200 games | 91,665 → 91,665<br>+5.08 ± 6.89 (LLR +0.96, no verdict) | 0 %<br>— |
| 2026-12-09 | `2b8b9ad` | perf | Under a repetition in history, the transposition table still orders the node with its move without cutting | `uci bench 1` nodes<br>Elo SPRT [0, 5] vs SPSA base, stopped at 2,689 rounds / 5,378 games | 91,665 → 91,665<br>+8.27 ± 6.66 (LLR +2.01, no verdict) | 0 %<br>— |
| 2026-12-09 | `976c3ec` | perf | SPSA-tuned pruning constants in `src/search/params.rs` | `uci bench 1` nodes<br>Elo SPRT [0, 5] vs previous series, stopped at 2,900 rounds / 5,800 games | 91,665 → 53,349<br>+4.79 ± 6.65 (LLR +0.95, no verdict) | −41.8 %<br>— |
| 2026-12-09 | `066479b` | fix | Harden core evaluation (`NaN`/`Inf`, width 0, >32 pieces), guard truncated `move_loop` before `reward_cutoff`, parallel `TT::clear` (≥ 32 MB), lazy noisy picker, and UCI CLI `--help` | `uci bench 1` nodes<br>`uci bench 5` nodes/s | 91,665 → 91,665<br>1,937,019 → 1,940,673 | 0 %<br>+0.2 % |
| 2026-12-07 | `48e23d5` | retire | Retire the hidden head per output bucket (`net_pst_threats_w128_ob8h16_both`, added in `d0cb83b`); retired for quality and cost | Elo SPRT [−5, 0] vs `net_pst_threats_w128_ob8_both@e100-lr1e-3`, 2,000 games at 190,000 nodes<br>`uci bench 5` nodes/s<br>evaluation time per position | −6.6 ± 12.0 (LLR −0.49, no verdict at cap)<br>1,160,000 → 831,000<br>3.84 → 4.33 µs | —<br>−28 %<br>+13 % |
| 2026-12-07 | `8794393` | fix | `go`, `ucinewgame`, and `setoption` stop a running search immediately; fix `go searchmoves`, `go mate`, `go depth 30+`, `go movetime`, malformed `go`/`position`, `go infinite` with book/tables, and `setoption Threads` preserving TT | `uci bench 1` nodes | 91,665 → 91,665 | 0 % |
| 2026-12-07 | `7c76159` | fix | Preserve the `ponder` move in `bestmove` after `go ponder`, and stop immediately on `ponderhit` if elapsed time already exceeds the soft budget | `uci bench 1` nodes | 91,665 → 91,665 | 0 % |
| 2026-12-07 | `c288005` | feat | Print `info depth … score … nodes … nps … hashfull … time … pv …` after each completed iteration; identical tree | `uci bench 1` nodes; `uci ttd 9 bench/middlegame.epd 30` nodes | 91,665 → 91,665; 3,369,308 → 3,369,308 (1.96 M vs 1.97 M nodes/s) | 0 % |
| 2026-12-06 | `4b30d36` | perf | Generate only captures and promotions in quiescence using bitmasks (same move order); identical tree | `uci ttd 9 bench/middlegame.epd 30` nodes/s, median of 5 alternated runs; nodes 3,369,308 → 3,369,308 | 1,810,892 → 1,968,449 nodes/s | +8.7 % |
| 2026-12-06 | `a39598b` | fix | `uci bench 0` and `uci bench abc` print usage and exit with code 1 | `uci bench 1` nodes | 91,665 → 91,665 | 0 % |
| 2026-12-06 | `777586b` | fix | Survive non-UTF-8 input lines and search-thread panics (`info string the search failed` + `bestmove 0000`, keeping TT) | `uci bench 1` nodes | 91,665 → 91,665 | 0 % |
| 2026-12-06 | `0c696c5` | fix | Validate `Hash` and `Threads` option ranges and match option names case-insensitively | `uci bench 1` nodes | 91,665 → 91,665 | 0 % |
| 2026-12-06 | `4ecd58d` | fix | Reject non-numeric `go` arguments and treat negative clocks as zero time | `uci bench 1` nodes | 91,665 → 91,665 | 0 % |
| 2026-12-06 | `76f632a` | feat | `uci spsa` lists null-move base reduction and continuation-history halving threshold; rebuild LMR table in `tune` builds | `uci bench 1` nodes (production build) | 52,219 → 52,219 | 0 % |
| 2026-12-06 | `ecd4016` | fix | Lazy SMP helper threads identify the root by ply instead of remaining depth | `uci bench 1` nodes (single thread) | 52,219 → 52,219 | 0 % |
| 2026-12-05 | `d0cb83b` | feat | Support a third-layer hidden head per output bucket in the core evaluator (linear path unchanged when absent) | `uci bench 5` nodes/s (default net, 3 alternated runs) | 1,185,000 → 1,175,000; nodes 52,219 → 52,219 | −0.8 % |
| 2026-12-05 | `f17a323` | feat | `tune` build (`cargo build --profile tune --features tune`) exposes 13 search parameters over UCI and `uci spsa` | `uci bench` nodes (production and tune builds) | 91,665 → 91,665 | 0 % |
| 2026-12-05 | `e91f436` | fix | `go nodes N` bounds the whole move instead of each deepening iteration | not measured | — | — |
| 2026-12-05 | `650b3be` | feat | Print `score cp`/`score mate`, preserve game history across `position` commands, and parse the embedded network lazily | not measured | — | — |
| 2026-12-05 | `773b8cc` | perf | Compute en-prise threat inputs from per-piece-class attack bitboards and start accumulator stack with two frames; identical eval and nodes | `uci bench 20` nodes/s (median of 5 alternated runs); µs per eval from FEN | 1.774 M → 1.907 M; 4.33 → 2.86 µs | +7.5 %; −34 % |
| 2026-12-04 | `b148868` | perf | Incremental Zobrist key updates for castlings, en passant, promotions, king moves, and double pawn pushes without copying the board; identical nodes | `uci bench 20` nodes/s (median of 5 alternated runs) | 1.747 M → 1.782 M | +2.0 % |
| 2026-12-04 | `33132b2` | perf | Reduce per-node work (single check test, no move list at quiescence leaves, no board copy for quiet check test, single copy for null move); identical nodes | `uci bench 20` nodes/s (median of 3) | 1.455 M → 1.723 M | +18 % |
| 2026-12-04 | `217f0e5` | perf | `uci ttd` clears one shared table outside the timer instead of reallocating per position | not measurable (measuring tool) | — | — |
| 2026-12-04 | `5bb15c9` | retire | Read single JSON model files (`schema` 2: `features`, `rep`, `layers`) directly in the core; retain `schema` 1 support | `uci bench` nodes and reference `eval` | unchanged (91,665 nodes) | 0 % |
| 2026-12-04 | `ef5c492` | perf | Share a lazy least-valuable-attacker ladder between SEE and threat inputs (with `7373d41`); identical nodes | `uci bench 5` nodes/s | 1.452 M → 1.438 M | −0.9 % |
| 2026-12-03 | `dc764b2` | fix | EOF or a new UCI command stops `go infinite`/pondering; pondering preserves tablebase root moves (`tests/uci.rs`) | not measurable (protocol behaviour) | — | — |
| 2026-12-03 | `0c03a18` | fix | Store negamax transposition table scores from the side-to-move perspective | `uci bench` nodes; median nodes/s (5 runs) | 91,665 → 91,665; 1.43 → 1.47 M nodes/s | 0 % nodes; +3 % |
| 2026-12-03 | `00804c8` | retire | Restrict engine model support to the playing input family (768 piece-square + 5 threats, single output layer; width and output buckets read from file) | `uci bench` moves and reference `eval` | unchanged | — |
| 2026-11-28 | `db69162` | fix | Score threefold repetition draws only when the current position has occurred three times | not measured | — | — |
| 2026-11-27 | `7b44e32` | feat | Switch default embedded network to `net_pst_threats_w128_ob8_both@e100-lr1e-3` (width 128, 8 output buckets) | SPRT [0, 5] at 10 s + 0.2 s, 464 games (H1) | — → +166.7 ± 29.0 Elo | +166.7 Elo |
| 2026-11-27 | `19943a8` | perf | Compute output-head hidden units 8-wide instead of scalar; identical nodes | `uci bench 5` nodes/s with `net_pst_w128_ob8h16_both@e100-lr1e-3` (median of 3 alternated passes) | 1,052,029 → 1,330,735 | +26 % |
| 2026-11-25 | `941397a` | feat | Validate `schema` 1, `name`, and `source_sha256` in `Net::from_json` and reject `NaN` weights | `uci bench 5` nodes (depth 4: 9,183; depth 5: 18,999; depth 6: 36,424) | unchanged | 0 % |
| 2026-11-19 | `e23d8f5` | perf | Generate legal moves after reverse futility pruning and null-move pruning | nodes, ttd 11 (same tree)<br>nodes/s, ttd 11 (median of 6 alternated runs, `31c15f6` → `e23d8f5`, with commit below)<br>Elo SPRT [0, 5] vs `4dd5aa9`, 4,664 games 10+0.2 | 14,067,315 → 14,067,315<br>1,369,453 → 1,587,209<br>+13.8 ± 7.7 (LLR +2.96, H1) | 0 %<br>+15.9 %<br>— |
| 2026-11-19 | `4dd5aa9` | perf | Pass move list to quiescence by reference; with `5b1fff2` (single `move_id`), `4773f1b` (reuse Zobrist key from `play`), and `3ecd725` (skip defended pawns/zero rows in threats) | nodes, bench 5 | 70,408 → 70,408 | 0 % (speed in row above) |
| 2026-11-19 | `0ba6bc1` | feat | Embed effort-100 weights for `net_pst_threats_w64_both` (`<model>@e<effort>`, `f51a2da`) | nodes, bench 5<br>Elo SPRT [0, 5] e100 vs e30, 2,722 games 10+0.2 | 77,329 → 70,408<br>+10.0 ± 11.5 (LLR +1.00, no verdict) | −9.0 %<br>— |
| 2026-11-19 | `c96bcfd` | revert | Revert null-move reduction by static margin (`89d1a49`); restore 3 plies from depth 6, else 2 | nodes, bench 5<br>Elo SPRT [0, 5] of `89d1a49` vs `43962c0`, 4,300 games | 75,659 → 77,329<br>+1.5 ± 9.1 (LLR −0.15, no verdict) | +2.2 %<br>— |
| 2026-11-17 | `f3c3fc1` | perf | Index history table by origin and target square only (32 KB instead of 256 KB) | nodes, ttd 11 (`3bd543d` → `f3c3fc1`, 4 commits)<br>nodes/s, ttd 11 (median of 6 alternated runs)<br>nodes/s, bench 5 (median of 6 alternated runs)<br>nodes, bench 5 | 11,200,516 → 11,149,585<br>1,056,738 → 1,324,778<br>1,155,665 → 1,384,193<br>75,659 → 75,659 | −0.5 %<br>+25.4 %<br>+19.8 %<br>0 % |
| 2026-11-17 | `6d0916d` | perf | Prefetch child transposition table slot before updating evaluation | nodes/s, bench 5 (single run, estimated; 16 MB table) | 1,348,000 → 1,370,000 | +1.5 % (estimated) |
| 2026-11-17 | `d2fef2c` | perf | Skip repetition scan in `can_claim_threefold` when no position has repeated | nodes/s, bench 5 (single run, estimated) | 1,350,000 → 1,348,000 | 0 % (estimated) |
| 2026-11-17 | `bdb75b9` | perf | Build move picker after reverse futility and null-move pruning | nodes/s, bench 5 (single run, estimated)<br>nodes, bench 5 | 1,150,000 → 1,350,000<br>75,659 → 75,659 | +17 % (estimated)<br>0 % |
| 2026-11-16 | `1a228e2` | revert | Retire countermove ordering and restore reverse futility margin to 80 per ply | bench 5 nodes<br>Elo SPRT [0, 5] 10+0.2 countermove (1,200 games)<br>Elo SPRT [0, 5] 10+0.2 RFP margin 60 (2,000 games) | 65,462 → 75,659<br>−2.9 ± 17.6 (LLR −0.28, no verdict)<br>−16.0 ± 14.1 (LLR −1.64, no verdict) | +15.6 %<br>—<br>— |
| 2026-11-16 | `2f11223` | fix | Search the root when a legal move would claim threefold repetition | bench 5 nodes<br>`uci bench 5` on the game position | 65,462 → 65,462<br>30 → 735,816 (depth 30 → 13, best move `e8e5`) | 0 %<br>— |
| 2026-11-15 | `6d6bd76` | retire | Retire hybrid, king-bucket, and classical-term feature sets | Elo SPRT [0, 5] `net_hybrid_w64` vs `net_pst_w32`, 2,666 games 10+0.1 (orientative) | +26.5 ± 11.9 (H1); vs `net_pst_w64` no verdict | — |
| 2026-11-15 | `3dc0a10` | feat | Switch default network to `net_pst_threats_w64_both` | Elo SPRT [0, 5] vs `net_pst_w64`, 1,092 games 10+0.2<br>Elo SPRT [0, 5] vs `net_pst_w64_both` (`sp_threats_both_vs_both_opt`), 1,200 games 10+0.2<br>nodes, bench 5 | +62.1 ± 18.5 (LLR +2.97, H1)<br>+40.7 ± 18.5 (LLR +2.02, interval at stop)<br>77,589 → 65,462 | —<br>—<br>−15.6 % |
| 2026-11-15 | `d3b34f5` | perf | Use fast output path when the network has dense inputs | nodes, ttd 11<br>nodes/s, ttd 11 (`threats_both`, median) | 11,589,046 → 11,589,046<br>909,826 → 978,991 | 0 %<br>+7.6 % |
| 2026-11-15 | `17d1fe7` | perf | Compute threat inputs from one attack map per side | nodes, bench 5<br>nodes/s, bench (median) | 65,462 → 65,462<br>925,000 → 1,000,000 | 0 %<br>+8.1 % |
| 2026-11-15 | `027ed50` | feat | Allow `uci ttd` to benchmark any external model file | not measured | — | — |
| 2026-11-14 | `0fdfa98` | fix | Use `as_chunks` in the clipped dot product | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median) | 3,989,480 → 3,989,480<br>1,135,065 → 1,136,709<br>1,327,826 → 1,328,686 | 0 %<br>+0.1 %<br>+0.1 % |
| 2026-11-14 | `45e3da0` | feat | Add threat inputs (`pst_threats`, `pst_k4_threats`) and dual-perspective king buckets | not measured | — | — |
| 2026-11-14 | `0d0dd85` | perf | Cache pawn-structure terms by pawn placement | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median) | 3,989,480 → 3,989,480<br>1,127,892 → 1,129,553<br>1,321,936 → 1,322,626 | 0 %<br>+0.1 %<br>+0.1 % |
| 2026-11-14 | `54d8eab` | perf | One-pass accumulator update, fused first-layer dot product, single check test per futility move | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median) | 3,989,480 → 3,989,480<br>1,059,501 → 1,131,966<br>1,230,055 → 1,319,300 | 0 %<br>+6.8 %<br>+7.3 % |
| 2026-11-14 | `7b8b6ce` | feat | Dual-perspective shared-weight accumulator (`net_pst_w64_both`) | not measured | — | — |
| 2026-11-14 | `ecc4cb2` | feat | UCI pondering (`go ponder`, `ponderhit`) and `search_job` module | — | — | — |
| 2026-11-14 | `e5cb9c4` | feat | Mutable search limits with soft-scale budget start | — | — | — |
| 2026-11-14 | `e97a3d2` | perf | Gate detailed search counters behind `--features search-diagnostics` | nodes/s, ttd 9 (12 alternated runs) | 1,010,980 → 1,007,256 | −0.4 % |
| 2026-11-14 | `b8be380` | feat | History gravity and quiet-move malus for moves that did not cause a cutoff | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median)<br>Elo SPRT [0, 5] vs `fdc9b36`, 1,336 games 10+0.2 | 5,527,170 → 3,989,480<br>1,130,127 → 1,051,756<br>1,306,930 → 1,216,308<br>+50.5 ± 16.6 (LLR +2.95, H1) | −27.8 %<br>−6.9 %<br>−6.9 %<br>— |
| 2026-11-14 | `fdc9b36` | feat | Continuation history in quiet move ordering | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median)<br>Elo SPRT [0, 5] vs `f50f797`, 3,400 games 10+0.2 | 5,808,947 → 5,527,170<br>1,155,329 → 1,131,296<br>1,321,429 → 1,309,442<br>+3.0 ± 10.4 (LLR +0.12, no verdict) | −4.9 %<br>−2.1 %<br>−0.9 %<br>— |
| 2026-11-14 | `f50f797` | feat | Countermove ordering (later reverted in `1a228e2`) | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median) | 6,071,291 → 5,808,947<br>1,187,962 → 1,154,336<br>1,344,424 → 1,320,930 | −4.3 %<br>−2.8 %<br>−1.7 % |
| 2026-11-14 | `f161c5e` | feat | Futility margin 90 per ply | nodes, ttd 9<br>Elo SPRT [0, 5] margin 90 vs 120, 4,010 games 10+0.2 | 6,450,756 → 6,071,291<br>+12.9 ± 9.2 (LLR +2.09, no verdict) | −5.9 %<br>— |
| 2026-11-14 | `8fe75dd` | feat | Reverse futility margin 60 per ply (later reverted in `1a228e2`) | nodes, ttd 9 | 7,099,976 → 6,450,756 | −9.1 % |
| 2026-11-14 | `89d1a49` | feat | Null-move reduction by depth and static margin (later reverted in `c96bcfd`) | nodes, ttd 9<br>Elo SPRT [0, 5] vs `43962c0`, 4,300 games 10+0.2 | 7,416,608 → 7,099,976<br>+1.5 ± 9.1 (LLR −0.15, no verdict) | −4.3 %<br>— |
| 2026-11-14 | `43962c0` | feat | 1-ply check extension and check evasions at the horizon | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median)<br>Elo SPRT [0, 5] check extension vs `f25ef2a`, 2,376 games 10+0.2<br>Elo SPRT [0, 5] check evasions vs extension alone, 2,616 games 10+0.2 | 7,251,582 → 7,416,608<br>1,229,193 → 1,199,128<br>1,350,301 → 1,329,456<br>+29.2 ± 12.5 (LLR +2.96, H1)<br>+27.2 ± 12.1 (LLR +2.97, H1) | +2.3 %<br>−2.4 %<br>−1.5 %<br>—<br>— |
| 2026-11-14 | `f25ef2a` | fix | Do not cut a restricted root with the transposition table | not measured | — | — |
| 2026-11-14 | `7a2c798` | fix | Keep only the fastest winning root moves from endgame tablebases | — | — | — |
| 2026-11-14 | `0f5e5b6` | feat | Restrict root moves to tablebase-winning moves | self-play wins vs draws (3 seeds, 20 ms/move) | 100/100 | — |
| 2026-11-14 | `4b36bdf` | fix | Rank winning zeroing moves first in endgame tablebases | — | — | — |
| 2026-11-13 | `5019a11` | retire | Fix search techniques in the binary; retire `lmp`, `aspiration`, standalone `history_malus`, and `qs_tt` | nodes, bench 5 (`lmr`, `rfp`, `iir`, `futility` fixed)<br>LLR SPRT 60+1 (`lmp` / `aspiration` / `history_malus` / `qs_tt`) | 139,252 → 106,583<br>−0.48 / 0.01 / 0.07 / −0.06 of ±2.94 (600, 600, 236, 200 games) | −23.5 %<br>— |
| 2026-11-13 | `fb6beb0` | fix | Index killer moves by search ply | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median)<br>Elo SPRT [0, 5] vs `5ccbdee`, 5,900 games 10+0.2 | 7,829,138 → 7,251,582<br>1,217,183 → 1,225,274<br>1,334,105 → 1,344,128<br>+9.3 ± 7.9 (LLR +1.94, no verdict) | −7.4 %<br>+0.7 %<br>+0.8 %<br>— |
| 2026-11-13 | `5ccbdee` | feat | Apply late move reductions in null-window nodes | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median)<br>Elo SPRT [0, 5] vs without, 970 games 10+0.2 | 14,784,110 → 7,829,138<br>1,172,827 → 1,214,925<br>1,302,008 → 1,334,076<br>+73.1 ± 20.6 (LLR +2.95, H1) | −47.0 %<br>+3.6 %<br>+2.5 %<br>— |
| 2026-11-13 | `050aa7a` | feat | Clock horizon `60 − move`, iteration cost 3.5, skip iterations ending 4× past soft limit | not measured | — | — |
| 2026-11-13 | `6cfff11` | feat | Clock horizon 50 to 20 by move, soft share 0.4, skip iterations the hard limit would cut | seconds left on clock at move 30 (300+3 game) | 49 → 173 | +253.1 % |
| 2026-11-13 | `638ee4f` | other | Improve `bench.rs` readability | — | — | — |
| 2026-11-13 | `1783ce9` | fix | Use `as_chunks` in dot product for clippy lint | — | — | — |

Internal, not itemised: 10 docs, 10 refactor, 1 test, 1 ci (`7cc9bad`…`7133d9e`).

## [4.0.0] - 2026-11-11

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-11 | `9ab4f07` | feat | Soft time limit scaled by best-move stability and node share | Elo SPRT [0, 5] 60+1 vs previous clock, 1,020 games | +31.8 ± 17.3 (54.56 %, LLR +1.53 of ±2.94, no verdict) | — |
| 2026-11-11 | `acf8d19` | feat | Clock limits from increment, `movestogo`, and move overhead | Elo SPRT [0, 5] 60+1 vs previous clock, 1,020 games | +31.8 ± 17.3 (54.56 %, LLR +1.53 of ±2.94, no verdict) | — |
| 2026-11-11 | `7ee73a9` | feat | Book match suite and per-job opening file | — | — | — |
| 2026-11-11 | `9cb6986` | feat | Deep book at depth 16 by default | — | — | — |
| 2026-11-11 | `e697566` | feat | Opening book built with a UCI engine, most likely positions first | — | — | — |
| 2026-11-11 | `4567a14` | feat | Measure where and why the engine leaves the opening book in logged games | — | — | — |
| 2026-11-11 | `156c921` | feat | Queue SPRTs for the eight switchable search techniques | — | — | — |
| 2026-11-11 | `6e1db44` | feat | Re-enable `aspiration`, `history_malus`, and `qs_tt` as switches on the integer search | not measured | — | — |
| 2026-11-11 | `d6b63b7` | feat | Allow match jobs to specify a distinct binary for engine B | — | — | — |
| 2026-11-11 | `621d0c2` | perf | Integer scores, `f32` network with accumulator stack, and single lock-free transposition table | median s, ttd 11<br>nodes/s, ttd 11<br>nodes, bench 5 (tree changes)<br>Elo SPRT [−5, 0] vs 4.0.0 (`rust_cleanup_vs_v4`), 896 games 10+0.1 | 5.06 → 4.19<br>919,477 → 1,268,761<br>145,163 → 139,252<br>+73.6 ± 21.0 (LLR +2.97, H1) | −17.2 %<br>+38.0 %<br>−4.1 %<br>— |
| 2026-11-11 | `c88a37d` | feat | Script for offscreen window screenshots (pre-separation) | — | — | — |
| 2026-11-11 | `ceb0d37` | fix | CI mirror-symmetry test compares indices and values separately; GitHub Actions on Node 24 | — | — | — |

Internal, not itemised: 9 docs, 4 refactor, 3 chore (`d2952d7`…`fe3d52b`).

## [3.7.0] - 2026-11-10

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-10 | `ee30469` | fix | Lichess bot configured at four threads | — | — | — |
| 2026-11-10 | `3262b1e` | feat | Lichess bot supervisor that resumes scheduled matches | — | — | — |
| 2026-11-10 | `36de202` | feat | `net_pst_w64` as the default model of the UCI binary | not measured | — | — |
| 2026-11-10 | `20f3ef7` | feat | Internal iterative reduction, on by default | nodes, ttd 11<br>median s, ttd 11<br>Elo SPRT [−5, 0] 60+1 without `iir`, 400 games | 215,120,644 → 108,502,704<br>8.22 → 4.15<br>+34.9 ± 30.8 (LLR +0.68, no verdict) | −49.6 %<br>−49.5 %<br>— |
| 2026-11-10 | `a137bc0` | feat | Futility and late move pruning as switches, off by default until SPRT | nodes, ttd 11 (`futility`)<br>nodes, ttd 11 (`lmp`)<br>Elo SPRT 60+1 with `futility`, 400 games | 215,120,644 → 144,499,072<br>215,120,644 → 66,027,302<br>+44.5 ± 32.0 (LLR +0.82, no verdict) | −32.8 %<br>−69.3 %<br>— |
| 2026-11-10 | `31c1793` | feat | Reverse futility pruning, on by default | nodes, ttd 11 (with `lmr`)<br>median s, ttd 11<br>Elo SPRT [−5, 0] 60+1 without `rfp`, 400 games | 324,595,891 → 215,120,644<br>11.13 → 8.58<br>+62.3 ± 31.4 (LLR +1.13, no verdict) | −33.7 %<br>−22.9 %<br>— |
| 2026-11-10 | `fb5d4cf` | feat | Late move reductions, on by default, with `TTD_TECHNIQUES` bench switch | nodes, ttd 11<br>median s, ttd 11<br>Elo SPRT [−5, 0] 60+1 without `lmr`, 644 games | 1,004,922,392 → 324,595,891<br>23.53 → 10.82<br>+42.6 ± 25.5 (LLR +1.25, no verdict) | −67.7 %<br>−54.0 %<br>— |
| 2026-11-10 | `ab0c57f` | perf | Order quiescence captures by gain | nodes, ttd 9 | 113,050,947 → 107,372,423 | −5.0 % |
| 2026-11-10 | `7366a6b` | perf | Raise single-thread transposition table to 2,000,000 entries | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median) | 117,358,262 → 113,050,947<br>1,411,930 → 1,355,338<br>1,469,831 → 1,445,233 | −3.7 %<br>−4.0 %<br>−1.7 % |
| 2026-11-10 | `6f2c32c` | feat | Key transposition table by position alone, with mate-distance and 50-move guards | nodes, ttd 9 | 122,806,437 → 117,358,262 | −4.4 % |
| 2026-11-10 | `4039739` | feat | Scale mate preference to 0.0001 per ply | nodes, ttd 9<br>nodes/s, ttd 9 (median)<br>nodes/s, bench (median) | 122,806,437 → 122,806,437<br>1,298,650 → 1,273,714<br>1,371,155 → 1,339,314 | 0 %<br>−1.9 %<br>−2.3 % |
| 2026-11-10 | `8b3f624` | perf | Update Zobrist key from the move instead of re-hashing the position | nodes/s, bench (3 commits together) | 1,088,861 → 1,316,298 | +20.9 % |
| 2026-11-10 | `d2f7e6e` | perf | Order moves on the stack with a stable in-place sort, no `Vec` per node | nodes/s, bench (3 commits together) | 1,088,861 → 1,316,298 | +20.9 % |
| 2026-11-10 | `10eccb4` | perf | Poll the clock every 2,048 nodes instead of every node | nodes/s, bench (3 commits together) | 1,088,861 → 1,316,298 | +20.9 % |
| 2026-11-10 | `041e8e5` | feat | Add `uci ttd` time-to-depth benchmark and search counters | nodes, bench (same tree) | 349,598 → 349,598 | 0 % |
| 2026-11-10 | `820d321` | feat | Run scheduled matches with 6 concurrent games | — | — | — |
| 2026-11-10 | `ef37831` | feat | Add GPU-trained `net_pst_w64`, `net_pst_w64x16`, and `net_pst_k4_w64` | — | — | — |
| 2026-11-10 | `d0c8071` | feat | Allow batch training script to resume selected models | — | — | — |

Internal, not itemised: 5 docs, 1 chore (`df4d3a7`…`412a061`).

## [3.6.0] - 2026-11-09

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-09 | `59697d2` | retire | Retire `pvs`, `aspiration`, `history`, `history_malus`, and `qs_tt` switches | Elo SPRT [−5, 0] without `aspiration`, 2,200 games 10+0.1<br>Elo SPRT [−5, 0] with `history_malus`, 2,200 games 10+0.1<br>Elo SPRT [−5, 0] with `qs_tt`, 2,134 games 10+0.1 | +10.7 ± 12.5 (no verdict: retired)<br>+9.2 ± 12.0 (no verdict: retired)<br>−0.3 ± 12.5 (no verdict: retired) | —<br>—<br>— |
| 2026-11-09 | `541de1d` | feat | Switch UCI binary default model from `linear_pst_terms` to `net_pst_w32` | Elo SPRT [0, 5] `net_pst_w32` vs `linear_pst_terms@e30`, 504 games 10+0.1<br>nodes/s, bench 5 | +165.1 ± 32.9 (H1)<br>1,020,805 | —<br>— |
| 2026-11-09 | `991fd08` | feat | Chain post-training match scheduling and queue the 10+5 match | — | — | — |
| 2026-11-09 | `e29754a` | feat | Make `pvs` and `history` permanent in core; `aspiration`, `history_malus`, and `qs_tt` remain retired | Elo SPRT [−5, 0] without `pvs`, 2,424 games 10+0.1<br>Elo SPRT [−5, 0] without `history`, 2,778 games 10+0.1 | +22.8 ± 11.6 (LLR +2.98, H1)<br>+20.0 ± 11.1 (LLR +2.97, H1) | —<br>— |
| 2026-11-09 | `b06ae66` | revert | Restore `pvs`, `aspiration`, `history`, `history_malus`, and `qs_tt` behind switches | not measured | — | — |
| 2026-11-09 | `317f3b5` | feat | Enable opening book and Syzygy endgame tablebases in the UCI binary | — | — | — |
| 2026-11-09 | `09ec8be` | feat | Add batch task to set up and train candidate networks | — | — | — |
| 2026-11-09 | `83bdefd` | feat | Add `pst_k4` king-bucket feature set and `net_pst_k4_w64` | not measured | — | — |
| 2026-11-09 | `ced828c` | feat | Incremental accumulator for bucketed and hybrid networks | nodes/s, bench 5 (`net_hybrid_w64`) | 521,915 → 635,828 | +21.8 % |
| 2026-11-09 | `2d0e47d` | feat | Versioned engine binary paths and final linear model matches | — | — | — |

Internal, not itemised: 5 docs, 2 refactor (`b19f742`…`9d7c802`).

## [3.5.0] - 2026-11-07

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-07 | `f1927ef` | feat | Add a stop command for scheduled match queues | — | — | — |
| 2026-11-06 | `26c8e9c` | feat | Match top candidate networks directly against the linear model | — | — | — |
| 2026-11-06 | `7214426` | feat | Compare models in incremental steps instead of all against the linear baseline | — | — | — |
| 2026-11-06 | `d4ee42a` | feat | Start scheduled matches remotely and tolerate missing logs when collecting | — | — | — |
| 2026-11-06 | `59f797c` | feat | Automate UCI binary upload and SPRT result collection | — | — | — |
| 2026-11-06 | `01e8018` | feat | Load networks and linear models from JSON in the UCI binary | — | — | — |
| 2026-11-06 | `6d0b16e` | feat | Add a round-robin scheduler for SPRT matches | — | — | — |

Internal, not itemised: 2 docs (`a631a04`…`1175289`).

## [3.4.0] - 2026-11-05

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-05 | `97128cc` | feat | Add trained `net_hybrid_w64` and `linear_pst_terms@e30` models | Spearman (hybrids vs logistic)<br>Elo SPRT [0, 5] hybrid vs piece-square net, 672 games 10+0.1 | 0.646 → 0.702–0.722<br>−105.5 ± 25.5 (H0) | —<br>— |
| 2026-11-05 | `f14e6d7` | feat | Add hybrid network features with classical terms and king buckets | — | — | — |

Internal, not itemised: 3 docs, 1 refactor (`f46c51c`…`b3a3556`).

## [3.3.0] - 2026-11-04

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-04 | `4f4a280` | retire | Remove rejected `lmr`, `qs_evasions`, and `TimeRules` switches | Elo SPRT [−5, 0] 20,000 nodes with `lmr`, 10,244 games<br>Elo SPRT [−5, 0] 20,000 nodes with `qs_evasions`, 3,428 games | −8.6 ± 6.1 (H0: retired)<br>−21.3 ± 10.6 (H0: retired) | —<br>— |
| 2026-11-04 | `86c7c59` | perf | Incremental piece-square updates for `linear_pst_terms` | nodes/s, bench<br>Elo vs the binary before the 2.6× speed-up (without `see`), 280 games 10+0.1 | 788,000 → 928,000<br>+180.2 ± 36.0 (73.83 %) | +17.8 %<br>— |
| 2026-11-04 | `f2d90f8` | perf | Build targeting `x86-64-v3` (AVX2, BMI2); identical nodes | nodes/s, bench | 750,000 → 788,000 | +5.1 % |
| 2026-11-04 | `738cdfb` | feat | Lazy SMP helper threads with own deepening and voting, shared history, cache-aligned TT slots | s to depth 8, 4 threads<br>s to depth 8, 6 threads<br>Elo 6 threads vs 4, 280 games 10+0.1 | 0.788 → 0.638<br>0.871 → 0.627<br>+5.0 ± 37.5 (no verdict) | −19.0 %<br>−28.0 %<br>— |
| 2026-11-04 | `5c00b83` | feat | Add `pst_kings` feature set and `net_kings_w32` model | — | — | — |
| 2026-11-04 | `270cf83` | feat | Add `history_malus` switch, off by default | not measured | — | — |
| 2026-11-04 | `00362e7` | feat | Enable static exchange evaluation (`see`) by default after fixed-node SPRT | Elo SPRT [0, 5] 20,000 nodes, 1,188 games<br>Elo SPRT [−5, 0] without `see`, 992 games 10+0.1 | +56.4 ± 17.5 (H1)<br>+64.5 ± 19.5 (H1: keep) | —<br>— |
| 2026-11-04 | `cbe3d93` | fix | Apply `--patience` to the training plan saved in model cards | — | — | — |
| 2026-11-04 | `7a09d99` | feat | Early stopping after N epochs without improvement (`--patience`) | — | — | — |
| 2026-11-04 | `6cc2cd7` | perf | Speed up Rust search 2.6× with identical nodes (packed move-order key, bitboard pawns, zero per-node allocations) | nodes/s, bench<br>Elo vs the previous binary, 300 games 10+0.1 | 304,000 → 784,000<br>+130.9 ± 39.8 | +157.9 %<br>— |

Internal, not itemised: 10 docs, 4 refactor (`b97bf69`…`03a04ea`).

## [3.2.0] - 2026-11-03

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-03 | `587d7a4` | feat | Restore share-of-time clock and add `TimeRules` option (`single`, `half`, `stab`, `nodes`) | not measured | — | — |
| 2026-11-03 | `6da24e4` | feat | Add static exchange evaluation (`see`, off by default) | no change (off by default) | — | — |
| 2026-11-03 | `e396e3c` | feat | Add passed-pawn and king-attack term models (`linear_pst_passed`, `linear_pst_king`) | — | — | — |
| 2026-11-03 | `cacb07d` | feat | Ship model trained on quiet positions as `linear_pst_terms` | Elo SPRT [0, 5] 60+1 vs all-positions model, 362 games | +284 ± 43 (H1) | — |
| 2026-11-02 | `468d81a` | feat | Spend time left over moves-to-go plus 75 % of increment | Elo SPRT 60+1 vs previous clock, 720 games | −64 ± 24 (no verdict, worse) | — |
| 2026-11-02 | `7f2ccbc` | feat | Add `qs_evasions` and `qs_tt` quiescence switches, off by default | not measured | — | — |

Internal, not itemised: 3 docs (`96269d8`…`f9bf9e1`).

## [3.1.0] - 2026-11-01

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-11-01 | `d401cc9` | fix | Run the full pipeline from the repository root | — | — | — |
| 2026-11-01 | `c461633` | feat | Network keepalive script for long-running remote matches | — | — | — |

Internal, not itemised: 10 docs, 6 refactor, 1 test (`ec45b39`…`d1f7f67`).

## [3.0.0] - 2026-10-31

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-10-31 | `05c531e` | feat | Detached match runner with stop, resume, status, fetch, and per-engine options | — | — | — |
| 2026-10-31 | `8018f36` | feat | Remote deployment scripts to run `fastchess` matches over SSH | — | — | — |
| 2026-10-31 | `f714382` | feat | Opening suite generator for engine matches, balanced positions filtered with Stockfish | — | — | — |
| 2026-10-31 | `0cb42b0` | feat | `bench` command with fixed positions and depth, deterministic node counts | — | — | — |
| 2026-10-31 | `cb6e68f` | feat | `uci` binary with `go nodes`/`movetime`/clock, `stop`, `setoption`, and per-iteration node limit | — | — | — |
| 2026-10-31 | `c1042ad` | feat | Let the clock decide search depth (no default `max_depth`, `min_depth 1`) | — | — | — |

Internal, not itemised: 13 refactor, 3 docs, 1 chore (`83e990b`…`0887c52`).

## [2.1.0] - 2026-10-30

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-10-30 | `29caed5` | fix | Keras models in the GUI search with one thread (pre-separation) | — | — | — |
| 2026-10-30 | `1acebd4` | feat | Player selection, AI settings dialog, and main window (pre-separation) | — | — | — |
| 2026-10-30 | `919298c` | feat | GUI board, game page with clocks and move list, cburnett pieces (pre-separation) | — | — | — |
| 2026-10-30 | `b5ef10c` | feat | Game model and AI settings for the GUI (pre-separation) | — | — | — |
| 2026-10-30 | `a746252` | fix | `get_info` of the model bot works without an opening book | — | — | — |
| 2026-10-30 | `0e31f20` | fix | List `incremental` in `Techniques::NAMES`; drop stale port comments | — | — | — |

Internal, not itemised: 4 refactor, 1 docs (`71a9723`…`9264005`).

## [2.0.0] - 2026-10-26

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-10-26 | `ed3460d` | fix | Unknown `--model` exits with code 2 and lists available models | — | — | — |
| 2026-10-26 | `c050b6d` | feat | Tournament records carry the core version and refuse mismatched resume | — | — | — |
| 2026-10-26 | `636ca0c` | feat | Remove duplicate tournament mode from CLI entry point | — | — | — |
| 2026-10-25 | `7b2ba9c` | feat | Null move and LMR; default techniques (+205 Elo in 100 games vs reference search) | Elo with techniques vs reference search, 100 games<br>Elo SPRT [−5, 0] without `null_move`, 710 games 10+0.1 | +205 (76.5 %)<br>+97.4 ± 24.5 (H1: keep) | —<br>— |
| 2026-10-25 | `132e145` | feat | `tt_move`, `history`, `pvs`, and `aspiration` behind switches | Elo SPRT [−5, 0] without `tt_move`, 1,098 games 10+0.1 | +56.5 ± 18.3 (H1: keep) | — |
| 2026-10-25 | `aac8bfc` | feat | Incremental accumulator for `net4_pst` (`incremental` switch) | Elo SPRT [−5, 0] without `incremental`, 1,690 games 10+0.1 | +35.5 ± 14.7 (H1: keep) | — |
| 2026-10-25 | `0944b4a` | feat | Engine-version comparison and ablation scripts | — | — | — |
| 2026-10-25 | `ddc1396` | feat | Switches for six selective-search techniques and real ply tracking | not measurable (first Rust port) | — | — |
| 2026-10-25 | `d20714e` | feat | Helper threads search ahead of main thread; thread scaling measured | not measurable (first Rust port) | — | — |
| 2026-10-25 | `4dc09b8` | feat | Lazy SMP threads with lock-free shared TT; book and tablebase delegate to core; Rust CI | — | — | — |
| 2026-10-25 | `dd5f81a` | feat | Match legal move order against Python golden searches | not measurable (first Rust port) | — | — |
| 2026-10-25 | `be5e888` | feat | Wire search bots to Rust core (native `h1`, linear, and network evaluation) | — | — | — |
| 2026-10-25 | `8f5c02c` | feat | Rust opening book, endgame tablebases, and Python bindings (pre-separation) | not measurable (first Rust port) | — | — |
| 2026-10-25 | `c9caade` | feat | Rust alpha-beta search with iterative deepening, TT, killers, and quiescence matching Python goldens node for node | speed-up vs Python search | 8–35× (same moves and nodes) | — |
| 2026-10-25 | `d2ba1cb` | feat | Initial Rust core with chess rules, `h1` heuristic, linear, and network evaluators | not measurable (first Rust port) | — | — |

Internal, not itemised: 7 docs, 4 test, 3 refactor, 1 chore (`56e1a87`…`664bda3`).

## [1.1.0] - 2026-10-22

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-10-22 | `98f6809` | feat | Enable opening book and endgame tablebases by default in search bots | not measurable (Python engine) | — | — |
| 2026-10-22 | `b5c999d` | feat | Optional opening book for search bots (`--opening-book`) | not measurable (Python engine) | — | — |
| 2026-10-22 | `832f5db` | fix | Default model bot to `linear_pst_terms` | not measurable (Python engine) | — | — |
| 2026-10-21 | `07a8690` | feat | Opening book of 121,868 positions, sampled against Stockfish | entries within 50 cp of best line (2,438 sampled) | 98.7 % | — |
| 2026-10-21 | `ef28e9e` | feat | Local UCI engine support for opening book verification | not measurable (Python engine) | — | — |
| 2026-10-21 | `eb8b177` | fix | Handle rate limits and resume in opening book check | not measurable (Python engine) | — | — |
| 2026-10-21 | `5e55be3` | feat | Verify opening book sample against Lichess cloud evaluations | not measurable (Python engine) | — | — |
| 2026-10-21 | `674c982` | feat | Default next-iteration estimator `geometric_growth` | not measurable (Python engine) | — | — |
| 2026-10-21 | `9d3ca07` | feat | Build opening book from Lichess evaluations (23,239 positions, 16 plies) | not measurable (Python engine) | — | — |
| 2026-10-21 | `3f090b2` | feat | Leakage check compares accuracy with and without training neighbours | not measurable (Python engine) | — | — |
| 2026-10-21 | `87681e7` | feat | Split leakage check for duplicates, mirrors, and neighbours | not measurable (Python engine) | — | — |
| 2026-10-21 | `e707f6a` | feat | Report budget overruns in estimator comparison | not measurable (Python engine) | — | — |
| 2026-10-21 | `20e6d51` | feat | Opening book builder from Lichess evaluations | not measurable (Python engine) | — | — |
| 2026-10-21 | `f553a54` | feat | Measure won-endgame conversion with and without tablebases | not measurable (Python engine) | — | — |
| 2026-10-21 | `1d59b46` | feat | Optional Syzygy endgame tablebases (`--endgame-db`) | not measurable (Python engine) | — | — |
| 2026-10-21 | `8688552` | feat | Replay deepening stopping rules on recorded iteration times | not measurable (Python engine) | — | — |
| 2026-10-21 | `6ef7acb` | feat | Record per-iteration durations in replayed positions | not measurable (Python engine) | — | — |
| 2026-10-21 | `cf8d6f2` | feat | Retrain five models at effort 30 with 10 % mate retention | not measurable (Python engine) | — | — |
| 2026-10-21 | `3347871` | feat | Per-iteration timing, monotonic clock, and selectable time estimator | not measurable (Python engine) | — | — |
| 2026-10-21 | `2d179af` | feat | Summarize search depth per move from tournament logs | not measurable (Python engine) | — | — |
| 2026-10-21 | `c48c00e` | feat | Measure node savings per search technique | not measurable (Python engine) | — | — |
| 2026-10-21 | `7169fb8` | fix | Always complete depth 3 in iterative deepening | moves stopped at depth 2 (10 min + 5 s), % | 12 → 0 | −100.0 % |
| 2026-10-21 | `fd04fc6` | feat | Versioned quiescence comparison script | not measurable (Python engine) | — | — |
| 2026-10-21 | `b7f6452` | feat | Store one tournament entry per time control in model cards | not measurable (Python engine) | — | — |
| 2026-10-21 | `8982ffa` | feat | Clear previous measurements on retraining; evaluate `h1` | not measurable (Python engine) | — | — |
| 2026-10-21 | `92e446b` | fix | CLI help cleanup and Ctrl-C handling | not measurable (Python engine) | — | — |
| 2026-10-21 | `6654b74` | feat | Skip calibration when opening count is explicit | not measurable (Python engine) | — | — |
| 2026-10-19 | `0f35b7c` | feat | `--max-depth` option for tournaments | not measurable (Python engine) | — | — |
| 2026-10-18 | `d8ffcd6` | feat | Learning-rate decay on plateau (`--lr-decay`) | not measurable (Python engine) | — | — |
| 2026-10-18 | `227dca4` | feat | Disk cache for encoded training batches | not measurable (Python engine) | — | — |
| 2026-10-18 | `d451bef` | feat | 10 % mate position retention by default | not measurable (Python engine) | — | — |
| 2026-10-18 | `790769a` | feat | Enable quiescence search by default (4 plies) | not measurable (Python engine) | — | — |
| 2026-10-17 | `c34487f` | feat | Optional quiescence search at the horizon | not measurable (Python engine) | — | — |
| 2026-10-17 | `ef0f877` | feat | `--seed` for training data sampling | not measurable (Python engine) | — | — |
| 2026-10-17 | `0b9dec3` | feat | Define effort as one million positions per point | not measurable (Python engine) | — | — |
| 2026-10-17 | `c4b60ed` | feat | Define effort as percentage of training rows | not measurable (Python engine) | — | — |
| 2026-10-17 | `b6b45bf` | feat | Report game termination reasons in tournament summary | not measurable (Python engine) | — | — |
| 2026-10-17 | `d365549` | feat | Per-move logging for tournament games | not measurable (Python engine) | — | — |
| 2026-10-17 | `eab7795` | other | Include registered `nn4` in tournament defaults | not measurable (Python engine) | — | — |
| 2026-10-17 | `3102246` | feat | Sparse-input neural evaluation model `nn4` | not measurable (Python engine) | — | — |
| 2026-10-17 | `9514b2c` | other | Nightly model list and explicit tournament players | not measurable (Python engine) | — | — |
| 2026-10-17 | `4fe7e2c` | fix | Perspective-aware slotted feature bounds | not measurable (Python engine) | — | — |
| 2026-10-17 | `80d3f41` | feat | Slotted and king-bucket features; king-bucket linear model | not measurable (Python engine) | — | — |
| 2026-10-17 | `8a019d1` | fix | Drop unregistered `nn8` from tournament defaults | not measurable (Python engine) | — | — |
| 2026-10-17 | `0e0a9a7` | feat | Tuned classical reference `h3t` and anchored tournament defaults | not measurable (Python engine) | — | — |

Internal, not itemised: 24 docs, 9 refactor, 5 chore, 4 results, 3 test, 2 data, 2 style (`f7e37c4`…`05871e0`).

## [1.0.0] - 2026-10-16

| Date | Commit | Type | Change | Metric | Before → after | Δ |
|---|---|---|---|---|---|---|
| 2026-10-16 | `50a5c48` | fix | Bake-off tag prefix and overwrite guard for tagged models | not measurable (Python engine) | — | — |
| 2026-10-16 | `c7b9544` | feat | Representation bake-off script | not measurable (Python engine) | — | — |
| 2026-10-16 | `903136d` | fix | Mate-keep guard, mate-aware row count, tagged evaluate | not measurable (Python engine) | — | — |
| 2026-10-16 | `4d923fe` | feat | Store profile and tournament results in model cards | not measurable (Python engine) | — | — |
| 2026-10-16 | `d87f182` | feat | Mate-undersampled model variants and tagged model specs | not measurable (Python engine) | — | — |
| 2026-10-16 | `53954ed` | feat | Model cards and trade-off comparison table | not measurable (Python engine) | — | — |
| 2026-10-16 | `f9c7510` | feat | Piece-square tables plus classical terms model | not measurable (Python engine) | — | — |
| 2026-10-16 | `c51cab6` | feat | Validation-aware effort training for linear models | not measurable (Python engine) | — | — |
| 2026-10-16 | `d2c6fae` | feat | Material linear model; remove `linear_baseline` | not measurable (Python engine) | — | — |
| 2026-10-16 | `797683e` | fix | Requeue games of dead pools and repair partial tails | not measurable (Python engine) | — | — |
| 2026-10-16 | `9528ab6` | feat | Effort-based training for linear models | not measurable (Python engine) | — | — |
| 2026-10-16 | `03ef304` | feat | Evaluator with rank correlation and best-move agreement by slice | not measurable (Python engine) | — | — |
| 2026-10-16 | `e5debcd` | fix | Harden tournament against crashes, truncated files, and mixed time controls | not measurable (Python engine) | — | — |
| 2026-10-16 | `fe8f4a2` | fix | Validate validation loss, parallel featurization, clearer load errors | not measurable (Python engine) | — | — |
| 2026-10-16 | `a368154` | feat | Linear evaluation core and tapered piece-square-table model | not measurable (Python engine) | — | — |
| 2026-10-16 | `52a4241` | feat | Parallel round-robin tournament | not measurable (Python engine) | — | — |
| 2026-10-16 | `811b5c1` | fix | Report skipped players; single-thread parallel processes in profiler | not measurable (Python engine) | — | — |
| 2026-10-16 | `4126229` | fix | Bounded-memory `load_sample` and join-consistency test | not measurable (Python engine) | — | — |
| 2026-10-16 | `3bf98a4` | feat | Depth-accuracy profiler at fixed time per move | not measurable (Python engine) | — | — |
| 2026-10-16 | `3448ff0` | feat | Dataset sidecar with split, quiet flag, and sampler | not measurable (Python engine) | — | — |
| 2026-10-16 | `56bed5a` | other | Convert local Lichess dump in parallel, dropping illegal positions | not measurable (Python engine) | — | — |
| 2026-10-16 | `3e0d3c4` | feat | Record deepest completed iteration | not measurable (Python engine) | — | — |
| 2026-10-16 | `6e9a410` | feat | Data representation and training targets | not measurable (Python engine) | — | — |
| 2026-10-16 | `0dad13c` | other | Raw Lichess evaluations in Parquet: fetch script and 1M-position trial | not measurable (Python engine) | — | — |
| 2026-10-16 | `b7349e6` | other | Fast transposition key and make/unmake in advanced search | not measurable (Python engine) | — | — |
| 2026-10-16 | `882f37a` | other | Fast terminal detection with identical draw rules; search benchmark | not measurable (Python engine) | — | — |
| 2026-10-16 | `589475c` | other | Package engine code and move documentation to `docs/` | not measurable (Python engine) | — | — |
| 2026-10-16 | `7bedf21` | other | Engine tests, PGN forfeit recording, SAN before pushing move | not measurable (Python engine) | — | — |
| 2026-10-16 | `4638b32` | other | Package evaluation and knowledge modules; lint | not measurable (Python engine) | — | — |
| 2026-10-16 | `60cb015` | other | Fix model signs, NumPy MLP inference, strength match, tests | not measurable (Python engine) | — | — |
| 2026-10-16 | `09d28bc` | other | Refactor bots onto shared bases; CLI `--model`/`--depth` | not measurable (Python engine) | — | — |
| 2026-10-16 | `70e4dd6` | other | Add models and training packages | not measurable (Python engine) | — | — |
| 2026-10-16 | `1788564` | other | Move features/heuristics to evaluation package; add `OpeningBook` | not measurable (Python engine) | — | — |
| 2026-10-16 | `44c0078` | other | Refactor advanced search: bounded TT, faster-win bonus, truncation handling | not measurable (Python engine) | — | — |
| 2026-10-16 | `97fa48e` | other | Initial import | not measurable (Python engine) | — | — |

Internal, not itemised: 2 refactor (`b07018d`…`ca22df4`).
