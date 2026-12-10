# Results

> **What it is:** What was measured, what was only estimated, which model plays best, and the command or file behind every number.
>
> **Read it when:** You want to compare models or techniques, check a claim of the other pages, or repeat a measurement.
>

All numbers are from this project, on a six-core CPU. Commands are run from the repository root. Two engines produced them: the Python engine, until
2026-10-25, and the Rust engine since (the changelog has its speed-ups); every section says which
one. Scripts under `scripts/bench/` and `play_tournament` were removed in `6162db8` and are in the git history.

## The short answer

- **The engine that plays is the Rust UCI binary** with its search techniques all fixed (none can be switched
  off). Six won an SPRT against the set without them: incremental accumulator, table move, null move and static
  exchange evaluation (+35.5 to +97.4 Elo), `pvs` and `history` (+22.8 and +20.0; "Round robin" below). `lmr`,
  `rfp`, `iir` and `futility` were added by their node count at a fixed depth; their SPRTs at 60 s + 1 s were stopped
  without a verdict (LLR +0.68 to +1.27, all positive), and they stay on that evidence ("Search techniques at
  60 s + 1 s" below). An earlier `lmr` lost 8.6 ± 6.1 Elo at 20,000 nodes per move (`lmr_nodes` below), so that
  conflict is still open. Four others (`lmp`, `aspiration`, `history_malus`, `qs_tt`) reached no verdict and were
  retired.
- **The model that plays is `net_pst_threats_w128_ob8_both`** (effort 100, tag `lr1e-3`): piece-square inputs plus five threat inputs,
  width 128, a second layer that reads the accumulators of both sides over the same weights and eight output buckets by
  piece count. It is the default of the binary since `14493f6`. Against the previous default
  `net_pst_threats_w64_both@e100` it scored +166.7 ± 29.0 Elo in 464 games at 10 s + 0.2 s (H1, "Network matches"
  below); an estimate taken when the SPRT stops tends to be high. The match changes the width, the output buckets and
  the training recipe at once, so it does not say how much each gives.
- **The previous default `net_pst_threats_w64_both`** (since `4e82cc7`, effort-100 weights since `4c59054`) scored
  +62.1 ± 18.5 Elo (H1) against `net_pst_w64` (retired), and against `net_pst_w64_both` (the same network without the
  threat inputs) +12.1 ± 9.4 in 4,300 games and +40.7 ± 18.5 with the optimised binary. Neither of those two matches
  reached an SPRT bound (LLR 1.93 and 2.02 of 2.94); the intervals exclude 0, and the threats are kept on that
  evidence. Its effort-100 weights against the effort-30 ones: +10.0 ± 11.5 in 2,722 games, LLR +1.00, no verdict.
- **Retired networks.** The width-32 network, the hybrids (classical terms as inputs), the king-bucket networks, the
  three-layer network and the logistic model were retired on 2026-11-15 and their weights deleted. Their figures
  are in "Retired models" below; those measured before 2026-11-13 are orientative (some played without the
  accumulator, against the search of then).

## Measured and estimated

| Claim | How it is known | Engine | Strength of the evidence |
|---|---|---|---|
| The measuring instrument has no bias | Three A/A matches of 400 to 500 games, fastchess ([Measurement](MEASUREMENT.md#the-aa-check)) | Rust | Measured; intervals ±24 to ±27 Elo |
| Each of the four default techniques makes the engine stronger | SPRT [−5, 0] removing it from the default set of then, 710 to 1,690 games at 10 s + 0.1 s ("Round robin" below) | Rust | Measured; H1 accepted for each. The set of four has no SPRT against the set of seven |
| `pvs` and `history` make the engine stronger | Same round robin, 2,424 and 2,778 games | Rust | Measured; H1 accepted (+22.8 ± 11.6, +20.0 ± 11.1) |
| `aspiration`, `history_malus` and `qs_tt` help | Same round robin, 2,134 to 2,200 games each | Rust | Not shown: no verdict (LLR 0.19 to 1.37); retired |
| `lmr`, `rfp`, `iir` and `futility` make the engine stronger | SPRT [−5, 0] at 60 s + 1 s, 400 to 644 games each ("Search techniques at 60 s + 1 s" below) | Rust | Not shown: +34.9 to +62.3 Elo, LLR 0.68 to 1.27, stopped without a verdict; kept in the engine |
| `lmp`, `aspiration`, `history_malus` and `qs_tt` help on top of `lmr,rfp,iir` | Same SPRTs, 200 to 600 games each | Rust | Not shown: LLR −0.48 to 0.07, stopped; retired |
| The network plays better than the logistic model (retired) | SPRT [0, 5] of 504 games at 10 s + 0.1 s, +165.1 ± 32.9 Elo | Rust | Orientative (measured before 2026-11-13); H1 accepted |
| Adding the classical terms to the network makes it weaker (retired) | SPRT [0, 5] of 672 games at 10 s + 0.1 s, −105.5 ± 25.5 Elo | Rust | Orientative: H0 accepted, but it mixes quality and speed (the hybrids had no accumulator) |
| The threat inputs make the network stronger | `sp_threats_both_vs_both_opt`, SPRT [0, 5], 1,200 games at 10 s + 0.2 s, +40.7 ± 18.5 Elo | Rust | Measured; LLR 2.02, no bound reached, interval excludes 0 (interval at stop; the same match with the binary before the speed-ups: 4,300 games, +12.1 ± 9.4, LLR 1.93). `sp_threats_both_vs_w64` against the older network reached H1 (+62.1 ± 18.5) |
| The effort-100 weights play better than the effort-30 ones | `sp_threats_e100_vs_e30`, SPRT [0, 5], 2,722 games at 10 s + 0.2 s, +10.0 ± 11.5 Elo | Rust | Not shown: LLR +1.00, interval includes 0; the weights that play, with the lower error of their card |
| Late move reductions made the engine weaker (removed) | SPRT of 10,244 games at 20,000 nodes per move: 48.76 %, −8.6 ± 6.1 Elo | Rust | Measured at 20,000 nodes; H0 accepted. Applying it only in null-window nodes later reached H1 at 10 s + 0.2 s ("Search technique matches") |
| The integer search of `345c3ff` is faster than 4.0.0 | `uci ttd 11 bench/middlegame.epd 60` (one thread, desktop, alternated with the build before the change): median 5.06 s to 4.19 s, 919,477 to 1,268,761 nodes/s; `uci bench 5` 0.127 s to 0.105 s | Rust | Measured speed; the tree changed (branching factor 2.12 to 2.38), so strength was judged by `rust_cleanup_vs_v4`, SPRT [−5, 0] against `v4.0.0`, 896 games at 10 s + 0.1 s: +73.6 ± 21.0 Elo, LLR +2.97, H1 accepted |
| `224aa89` is faster than the build before it with the same tree | `uci bench 20` (laptop, median of 3, load average about 2.9 in both): 1,455,236 nodes/s at `3eb70d2` to 1,722,853; `uci bench` node counts unchanged | Rust | Measured speed; same moves and values, so no match was played |
| Median nodes per move of the playing net at 10+0.2 on the compute node, the screening budget | `net_pst_threats_w128_ob8_both@e100-lr1e-3` (binary of `1a33ebb`) against itself, 56 games, 7 at a time, `Hash` 16, `n=` of each move in the PGN, mate scores left out: median 192,302 over 9,199 moves, quartiles 128,876 and 298,489; median time 0.214 s | Measurement | Screening now plays at `nodes=190000` ([Measurement](MEASUREMENT.md)) |
| The engine of `4121b47` searches the same tree faster than `3eb70d2` | `uci bench 5` and `uci ttd 11 rust/bench/middlegame.epd`, 5 alternated runs, medians, laptop (load average about 1), both built with `.cargo/config.toml`: 1,414,209 to 1,873,643 nodes/s (+32 %); the 20 positions take 7.42 s to 5.79 s (−22 %), median per position 0.31 s to 0.24 s, 10,608,770 nodes in both. `uci bench 20`: 1,407,437 to 1,885,405 nodes/s (+34 %). One evaluation from a FEN: 4.3 µs to 2.9 µs (2 runs) | Rust | Measured speed; same nodes, so no match was played |
| The engine of `6160ba2` searches the same tree faster than `66ff69d` (2026-12-06) | `uci ttd 11 bench/middlegame.epd 60`, one thread, laptop (load average about 2), 8 rounds alternating which binary goes first, medians: 1,760,186 to 1,956,540 nodes/s (+11.2 %), 10,608,770 nodes in both; per round +10.3 % to +12.2 % (two rounds above it, slowed by the load on the older build). The changelog has the steps: the quiescence move generation (`c7f75b9`) and the accumulator updates (`43461bd`) | Rust | Measured speed; same nodes, so no match was played |
| The engine of `ef5a58d` searches the same tree faster than `c87be46` (2026-12-10) | `uci ttd 12 rust/bench/middlegame.epd 30`, one thread, Ryzen 5 4500U, median of 7 alternated runs: 1.95 M to 2.19 M nodes/s (+12.2 %), 11,258,294 nodes in both; `uci bench 1` 58,087 nodes in both. The changelog has the steps: the four move ordering changes (`f903256`, `4ef9e07`, `3e9b42e`, `ef5a58d`) | Rust | Measured speed; same nodes, so no match was played |
| The engine of `93e4ac3` searches the same tree faster than the commit before it (2026-12-10) | `uci ttd 12 rust/bench/middlegame.epd 30`, one thread, Ryzen 5 4500U, median of 7 alternated runs: 2.20 M to 2.39 M nodes/s (+8.6 %), 11,258,294 nodes in both; `uci bench 1` 58,087 nodes in both. The changelog has the change | Rust | Measured speed; same nodes, so no match was played |
| The engine of `7083b63` searches the same tree faster than the commit before it (2026-12-10) | `uci ttd 12 rust/bench/middlegame.epd 30`, one thread, Ryzen 5 4500U, median of 7 alternated runs: 2.38 M to 2.48 M nodes/s (+3.9 %), 11,258,294 nodes in both; `uci bench 1` 58,087 nodes in both. The changelog has the change | Rust | Measured speed; same nodes, so no match was played |
| `0a58b3d` picks the training rows faster | One shard (`part-00000`, mate subsampling at 0.1, quiet only), splits 0/1/2, before and after in one process on a laptop: 0.29 / 0.27 / 0.26 s to 0.18 / 0.13 / 0.14 s, same rows | — | Estimated (one run); effect on the time of an epoch not measured |
| `53f49e4` shrinks the training cache | Before: `du` of the effort-100 cache, 115 GiB for 195,204,918 rows (633 B per row). After: `np.savez` of a 4,096-row batch, 98 B per row, so about 19 GB at effort 100. Training tolerance check: lowest validation loss 0.646719 against 0.646617 | — | Measured size per row; total at effort 100 estimated; effect on the time of an epoch not measured |
| `27d9f29` draws the test sample once | `load_test_sample` on the real shards, twice in a row, on a laptop: draw, then read of the cached parquet (200,000 rows, 7.7 MB, sample hash `e104181c1bb6b7df` both times) | — | Measured (one run) |
| Reading the batch cache does not limit training on the compute node | One full epoch at effort 100 (cache v2, `4017c05`): 980 s, GPU ≈ 75 % busy (`nvidia-smi dmon`), disk 55–59 % busy at ≈ 125 MB/s (`iostat`); `py-spy` at 20 Hz: the training thread waits for a batch 1.6 % of its samples, the thread that reads is blocked on a full queue 33 % | — | Measured (one epoch) |
| A hand-written compiled training step would not train faster | 1,000 steps of 4,096 synthetic rows on the node GPU: `train_on_batch` 16.6 ms per step; own `tf.function` step 26.2–28.3 ms; the same with `jit_compile=True` 16.3 ms (Keras already compiles with XLA). Discarded: a duplicate of Keras's step for ≤ 2 % | — | Measured (micro-benchmark, not a full epoch) |
| Several threads search faster | Time to depth 8 on 60 positions (Lazy SMP) | Rust | Measured speed; effect in games not measured |
| Training on quiet positions makes the model stronger | SPRT of 362 games at 60 s + 1 s, +284 ± 43 Elo (logistic model) | Rust | Measured; H1 accepted |
| Quiescence, endgame tables and the opening book help | Position suites ("Decisions that are settled") | Python | Measured on positions, not in games |

## Round robin (Rust engine, fastchess)

From 2026-11-06 to 2026-11-09 the compute node played every job of `src/chess_lab/measure/queue.json` at
`d2d03ba` in turns (`src/chess_lab/measure/roundrobin.py`): 10 s + 0.1 s, `Hash` 16, one thread, the 10,000
openings of `data/openings/openings.epd`, LLR bounds ±2.94. Technique jobs used the default set of then
(`incremental,tt_move,history,pvs,aspiration,null_move,see`) and `linear_pst_terms`; `abl_` removes one switch from
it (A is the full set, so a positive Elo is what the switch gains), `add_` adds one. Model jobs used the default
techniques. It was stopped on 2026-11-09 with jobs still running; their figures are the last report. Measured on the compute node with `src/chess_lab/measure/roundrobin.py`; the per-job `llr.csv` files were removed from the node on 2026-11-19, so the figures are the last state of each job.

| job | A against B | SPRT | games | Elo (95 %) | LLR | verdict |
|---|---|---|---|---|---|---|
| `abl_null_move` | default against default without `null_move` | [−5, 0] | 710 | +97.4 ± 24.5 | +2.95 | H1: keep |
| `abl_see` | default against default without `see` | [−5, 0] | 992 | +64.5 ± 19.5 | +2.96 | H1: keep |
| `abl_tt_move` | default against default without `tt_move` | [−5, 0] | 1,098 | +56.5 ± 18.3 | +2.96 | H1: keep |
| `abl_incremental` | default against default without `incremental` | [−5, 0] | 1,690 | +35.5 ± 14.7 | +2.96 | H1: keep |
| `abl_pvs` | default against default without `pvs` | [−5, 0] | 2,424 | +22.8 ± 11.6 | +2.98 | H1: keep |
| `abl_history` | default against default without `history` | [−5, 0] | 2,778 | +20.0 ± 11.1 | +2.97 | H1: keep |
| `abl_aspiration` | default against default without `aspiration` | [−5, 0] | 2,200 | +10.7 ± 12.5 | +1.37 | no verdict; retired |
| `add_history_malus` | default + `history_malus` against default | [−5, 0] | 2,200 | +9.2 ± 12.0 | +1.24 | no verdict; retired |
| `add_qs_tt` | default + `qs_tt` against default | [−5, 0] | 2,134 | −0.3 ± 12.5 | +0.19 | no verdict; retired |

The model jobs of that round robin are in "Retired models" below.

## Search techniques at 60 s + 1 s

From 2026-11-11 the compute node played one SPRT [−5, 0] per technique at 60 s + 1 s in a new round robin, with
the binary `db98489bd531` (the last one with switches) on both sides, `Hash` 16, one thread. `abl_` removes one
technique from the default set of then, `lmr,rfp,iir` (A is the full set, so a positive Elo is what the technique
gains); `add_` adds one to it. On 2026-11-13 the four `add_` jobs that did not move were stopped and their techniques
retired; the other four were stopped as well, without a verdict, while the engine already had them fixed. Measured on the compute node with `src/chess_lab/measure/roundrobin.py`; the per-job `llr.csv` files were removed from the node on 2026-11-19, so the figures are the last state of each job.

| job | A against B | games | Elo (95 %) | LLR | state |
|---|---|---|---|---|---|
| `abl_lmr_60s` | `lmr,rfp,iir` against `rfp,iir` | 644 | +42.6 ± 25.5 | +1.25 | stopped; `lmr` fixed |
| `abl_rfp_60s` | `lmr,rfp,iir` against `lmr,iir` | 400 | +62.3 ± 31.4 | +1.13 | stopped; `rfp` fixed |
| `abl_iir_60s` | `lmr,rfp,iir` against `lmr,rfp` | 400 | +34.9 ± 30.8 | +0.68 | stopped; `iir` fixed |
| `add_futility_60s` | `lmr,rfp,iir,futility` against `lmr,rfp,iir` | 400 | +44.5 ± 32.0 | +0.82 | stopped; `futility` fixed |
| `add_lmp_60s` | `lmr,rfp,iir,lmp` against `lmr,rfp,iir` | 600 | −19.1 ± 24.5 | −0.48 | stopped; retired |
| `add_aspiration_60s` | `lmr,rfp,iir,aspiration` against `lmr,rfp,iir` | 600 | −1.7 ± 23.9 | +0.01 | stopped; retired |
| `add_history_malus_60s` | `lmr,rfp,iir,history_malus` against `lmr,rfp,iir` | 236 | +4.4 ± 39.2 | +0.07 | stopped; retired |
| `add_qs_tt_60s` | `lmr,rfp,iir,qs_tt` against `lmr,rfp,iir` | 200 | −8.7 ± 43.7 | −0.06 | stopped; retired |

The engine with the eight fixed techniques has no SPRT against the one with switches; `uci bench 5` counts 23.5 %
fewer nodes (139,252 to 106,583).

## Network matches

From 2026-11-14 the compute node played the networks against each other with the binary `242475e64e00` (the one of
`both` and `threats` before the speed-ups): 10 s + 0.2 s, `Hash` 16, one thread, SPRT [0, 5], LLR bounds ±2.94. A
is the first network. Measured on the compute node with `src/chess_lab/measure/roundrobin.py`; the per-job `llr.csv` files were removed from the node on 2026-11-19, so the figures are the last state of each job.

| job | A against B | games | Elo (95 %) | LLR | state |
|---|---|---|---|---|---|
| `sp_both_vs_w64` | `net_pst_w64_both` against the retired `net_pst_w64` | 1,486 | +45.1 ± 15.7 | +2.95 | H1 (2026-11-16) |
| `sp_threats_both_vs_w64` | `net_pst_threats_w64_both` against the retired `net_pst_w64` | 1,092 | +62.1 ± 18.5 | +2.97 | H1 (2026-11-16) |
| `sp_threats_both_vs_both` | `net_pst_threats_w64_both` against `net_pst_w64_both` | 4,300 | +12.1 ± 9.4 | +1.93 | no verdict (stopped 2026-11-19); the next row repeats it with the binary after the speed-ups of the threat inputs |
| `sp_threats_both_vs_both_opt` | the same, with the binary `5d862f1d7451` (`2272d51`) | 1,200 | +40.7 ± 18.5 | +2.02 | stopped by hand; accepted as valid; interval at stop |
| `sp_threats_e100_vs_e30` | `net_pst_threats_w64_both` trained at effort 100 against the same network at effort 30, binary `242475e64e00` | 2,722 | +10.0 ± 11.5 | +1.00 | no verdict (stopped 2026-11-19); interval includes 0; the effort-100 weights play since `4c59054` |
| `sp_threats_both_vs_w64_nodes` | `net_pst_threats_w64_both` against the retired `net_pst_w64` at 250,000 nodes per move | 652 | +112.5 ± 25.7 | +2.96 | H1: stronger per node |
| `sprt_mpk_w128_e15_vs_pst_w128_e15` | `net_ctx_mpk_w128_both@e15` (material, pawn files and king buckets) against `net_pst_w128_both@e15`, binary `9f3075cebf16` | 628 | −104.9 ± 23.7 | −2.96 | H0 (2026-11-22): its lower validation loss (0.62928 against 0.63002) did not carry into play |
| `sprt_mpk_w128_e100_vs_mpk_w128_e15` | `net_ctx_mpk_w128_both` at effort 100 against effort 15, binary `9f3075cebf16` | 4,600 | +6.2 ± 8.7 | +0.89 | no verdict (stopped 2026-11-23 after the H0 above) |
| `sprt_pst_w256_e15_vs_pst_w128_e15` | `net_pst_w256_both@e15` against `net_pst_w128_both@e15`, binary `9f3075cebf16` | 4,800 | +6.6 ± 8.3 | +1.06 | no verdict (stopped 2026-11-23); interval includes 0 |
| `nodes_ctx_mpk_w128_e15_vs_pst_w128_e15` | the first `ctx` row at 135,000 nodes per move | 200 | −75.9 ± 42.9 | −0.72 | worse per node (stopped 2026-11-23: the interval excludes 0; interval at stop) |
| `nodes_ctx_m_w128_e15_vs_pst_w128_e15` | `net_ctx_m_w128_both@e15` (material only) against `net_pst_w128_both@e15` at 135,000 nodes per move | 176 | −86.4 ± 53.7 | −0.58 | worse per node (stopped 2026-11-23: the interval excludes 0; interval at stop) |
| `nodes_ctx_p_w128_e15_vs_pst_w128_e15` | `net_ctx_p_w128_both@e15` (pawn files only) against `net_pst_w128_both@e15` at 135,000 nodes per move | 1,000 | −30.7 ± 18.0 | −1.61 | worse per node (stopped 2026-11-23: the interval excludes 0; interval at stop) |
| `nodes_ctx_k_w128_e15_vs_pst_w128_e15` | `net_ctx_k_w128_both@e15` (king buckets only) against `net_pst_w128_both@e15` at 135,000 nodes per move | 920 | −53.7 ± 20.0 | −2.36 | worse per node (stopped 2026-11-23: the interval excludes 0; interval at stop) |
| `nodes_ob8_w128_e15_vs_pst_w128_e15` | `net_pst_w128_ob8_both@e15` (eight output buckets by piece count, binary `b425eef37187`) against `net_pst_w128_both@e15` at 135,000 nodes per move | 600 | −15.7 ± 23.7 | −0.52 | no verdict (stopped 2026-11-23 before its 2,000-game cap); interval includes 0 |
| `nodes_warm_ob8_vs_warm_ctl` | `net_pst_w128_ob8_both@e15-warm-lr1e-4-ep100` against the warm control `net_pst_w128_both@e15-warm-lr1e-4-ep100` at 135,000 nodes per move; both started from `net_pst_w128_both@e15` (`train.py --init`, lr 1e-4, halved on every epoch without improvement, patience 3, 100-epoch cap), binary `b425eef37187` | 2,000 | +7.3 ± 12.6 | +0.53 | no verdict (2,000-game cap, 2026-11-24); interval includes 0 |
| `nodes_warm_k_vs_warm_ctl` | `net_ctx_k_w128_both@e15-warm-lr1e-4-ep100` against the same warm control, same recipe | 2,000 | +1.9 ± 12.9 | −0.02 | no verdict (cap, 2026-11-24); interval includes 0 |
| `nodes_warm_mpk_vs_warm_ctl` | `net_ctx_mpk_w128_both@e15-warm-lr1e-4-ep100` against the same warm control, same recipe | 2,000 | +11.0 ± 12.8 | +0.88 | no verdict (cap, 2026-11-24); interval includes 0 |
| `sprt_threats_w128_ob8_e100_vs_threats_w64_e100` | `net_pst_threats_w128_ob8_both@e100-lr1e-3` against `net_pst_threats_w64_both@e100`, binary `4e5ee36b8107` (`1311ef8`) | 464 | +166.7 ± 29.0 | +2.95 | H1 (2026-11-27): 279 wins, 72 losses, 113 draws; the new network plays since `14493f6` |
| `nodes_threats_h16_e100_vs_threats_ob8_e100` | `net_pst_threats_w128_ob8h16_both@e100-lr1e-3` (a `256 → 16 → 1` head in each of 8 buckets) against `net_pst_threats_w128_ob8_both@e100-lr1e-3` at 190,000 nodes per move, SPRT [−5, 0] | 2,000 (1,000 rounds) | −6.6 ± 12.0 | −0.49 | no verdict (round cap, 2026-12-07); interval includes 0; retired for quality (it does not win per node) and for cost, see "Retired models" |
| — | `net_pst_threats_kpz_w128_ob8_both@e100-lr0.001` against `net_pst_threats_w128_ob8_both@e100-lr1e-3` at 190,000 nodes per move, binary of `main` (`6f55e63`), fixed-node screening | 2,200 (1,100 rounds) | −8.69 ± 11.57 | — | discarded (2026-12-09): it does not beat the baseline at equal nodes and costs −19.2 % nodes/s at equal time |

**`net_pst_threats_kpz_w128_ob8_both@e100-lr0.001` against `net_pst_threats_w128_ob8_both@e100-lr1e-3`** (measured 2026-12-09 on `main`, `6f55e63`). Offline, on the 200,000-row test sample and the 5,000-position ranking sample, the candidate is slightly better: `excess` 0.0636 against 0.0654 (quiet 0.0425 against 0.0445), `spearman` 0.7804 against 0.7715, `tau` 0.3396 against 0.3264. It costs more to run: 3.283 µs against 2.934 µs per evaluation (+11.9 %, 5 × 1,000 openings); `uci bench 5` (5 alternating pairs) 1.400 M against 1.654 M nodes/s (−15.3 %); `uci ttd 7 data/openings/openings.epd 15` (10,000 positions) 1.426 M against 1.764 M nodes/s (−19.2 %, 122.87 M against 126.25 M nodes). The fixed-node screening (`nodes=190000`, 1,100 rounds) gave −8.69 ± 11.57 Elo. Discarded for quality (it does not beat the baseline at equal nodes) and for cost (−19.2 % nodes/s at equal time); the offline gain did not carry into play. It would be reopened only if the cost fell.

Only H0, H1 or a `max_rounds` fixed before the match is a verdict ([Measurement](MEASUREMENT.md#stopping-before-the-verdict)): stopping when the 95 % interval first excludes 0 is a repeated look, which at these sizes rejects equal engines in 18 % to 38 % of the matches, not 5 %. The rows marked *interval at stop* were closed that way (up to 2026-11-23); they are kept as measured, with the interval as the evidence of the day, and are not reopened. A match stopped by hand without a bound or a preset cap is no verdict.
All four `ctx` families lose per node (and `mpk` at 10 s + 0.2 s as well), so the `ctx` inputs lose on quality, not on the cost of the evaluation.
The `ctx` rows (2026-11-22 on) and `sprt_threats_w128_ob8_e100_vs_threats_w64_e100` keep their `llr.csv` in `data/results/roundrobin/<job>/`. The row with the optimised binary has its own file because that binary was then the one that played; the speed-up of the threats
(`2272d51`, `8402069`) is in the changelog. `net_pst_w64_both` reaches depth 11 in 20 % less time than `net_pst_w64`
(`uci ttd 11`), and `net_pst_threats_w64_both` costs 13 % more time than `net_pst_w64_both` over the 20 positions (`uci ttd 11 bench/middlegame.epd 60`, laptop, 2026-11-23: 9.0 s against 8.0 s, 1,559,605 against 1,787,601 nodes/s; the median, 0.42 s against 0.32 s, mixes different trees). Computing the threats twice in `uci bench 20` drops the nodes per second from about 1,555 k to 1,400 k: about 72 ns of the 96 ns a node costs more are the threats themselves.

## Search technique matches

From 2026-11-14 the compute node played each search change against the build before it: 10 s + 0.2 s, `Hash` 16, one
thread, `net_pst_w64`, SPRT [0, 5], LLR bounds ±2.94. A is the build with the change, built from the commit in the
changelog. Measured on the compute node with `src/chess_lab/measure/roundrobin.py`; the per-job `llr.csv` files were removed from the node on 2026-11-19, so the figures are the last state of each job.

| job | A against B | games | Elo (95 %) | LLR | state |
|---|---|---|---|---|---|
| `lmr_null_window` | late move reductions in null-window nodes (`953501b`) against without | 970 | +73.1 ± 20.6 | +2.95 | H1 (2026-11-14) |
| `check_extension` | extension by one ply in check (part of `6f23616`) against its parent `0fbd5a5` | 2,376 | +29.2 ± 12.5 | +2.96 | H1 (2026-11-15) |
| `qs_evasions` | check evasions at the horizon (`6f23616`) against the extension alone | 2,616 | +27.2 ± 12.1 | +2.97 | H1 (2026-11-16) |
| `killers_by_ply` | killers by ply (`6bf589a`) against `953501b` | 5,900 | +9.3 ± 7.9 | +1.94 | no verdict (stopped 2026-11-19); kept |
| `null_r_by_eval` | null-move reduction by depth and margin (`63c4b0d`) against `6f23616` | 4,300 | +1.5 ± 9.1 | −0.15 | no verdict (stopped 2026-11-19); reverted in `ec990da` |
| `cont_history` | continuation history (`0f1ac06`) against the build with countermove | 3,400 | +3.0 ± 10.4 | +0.12 | no verdict (stopped 2026-11-19); kept |
| `history_gravity` | history gravity (`2055295`) against `0f1ac06` | 1,336 | +50.5 ± 16.6 | +2.95 | H1 (2026-11-18) |
| `futility_margin_90` | futility margin 90 (`940b6d9`) against 120 | 4,010 | +12.9 ± 9.2 | +2.09 | no verdict (stopped 2026-11-19); kept |
| `legal_after_prune` | legal moves generated after reverse futility and the null move (`82b4f28`) against `7104df4`, with `net_pst_threats_w64_both@e100` | 4,664 | +13.8 ± 7.7 | +2.96 | H1 (2026-11-23) |

From 2026-12-09, four more SPRTs [0, 5] ran on the compute node, 10 s + 0.2 s, `Hash` 16, one thread; all four were stopped without a verdict. Figures are the last `state.json` and `llr.csv` of each job in `data/results/roundrobin/`.

| job | A against B | games | Elo (95 %) | LLR | state |
|---|---|---|---|---|---|
| `sprt_spsa_poda_vs_serie` | SPSA-tuned pruning constants (`3cc861a`) against the previous series | 5,800 (2,900 rounds) | +4.79 ± 6.65 | +0.95 | no verdict (stopped 2026-12-09); kept |
| `sprt_tt_repeticion_vs_spsa` | table move under a repetition without cutting (`983dbba`) against the SPSA base | 5,378 (2,689 rounds) | +8.27 ± 6.66 | +2.01 | no verdict (stopped 2026-12-09); kept |
| `sprt_tablas_arbol_vs_spsa` | tablebases inside the search tree (`66c4cfb`) against the SPSA base | 5,200 (2,600 rounds) | +5.08 ± 6.89 | +0.96 | no verdict (stopped 2026-12-09); kept |
| `sprt_cont_gravedad_vs_spsa` | continuation-history gravity change against the SPSA base | 5,600 (2,800 rounds) | −2.23 ± 6.28 | −1.33 | no verdict (stopped 2026-12-09); discarded |

Two more SPRTs, both [−5, 0] against `6f55e63` at the same time control, `Hash` and thread count, were also stopped by hand on 2026-12-09 without a verdict. Figures are the last `state.json` and `llr.csv` of each job in `data/results/roundrobin/`.

| job | A against B | games | Elo (95 %) | LLR | state |
|---|---|---|---|---|---|
| `sprt_carril_c_ordenacion_vs_base` | quiet-only killers and quiet promotions ordered with the noisy moves (`3b58758`) against `6f55e63` | 2,390 (1,195 rounds) | +13.7 ± 9.8 | +2.16 | no verdict (stopped 2026-12-09); kept |
| `sprt_carril_c_tt_exact_vs_base` | transposition-table bounds classified against the window narrowed by the table, against `6f55e63` | 2,200 (1,100 rounds) | −12.6 ± 10.3 | −1.39 | no verdict (stopped 2026-12-09); discarded |

Five more SPRTs [−5, 0] against `3b58758`, same time control, `Hash` and thread count, were stopped by hand on 2026-12-10 without a verdict; the two with a positive estimate were kept. Neither of the two was measured together with the other. Figures are the last `state.json` and `llr.csv` of each job in `data/results/roundrobin/`.

| job | A against B | games | Elo (95 %) | LLR | state |
|---|---|---|---|---|---|
| `sprt_audit_tt_16b_vs_base` | 16-byte transposition table slot (`d59a4bb`) | 1,600 (800 rounds) | +10.4 ± 12.2 | +1.13 | no verdict (stopped 2026-12-10); kept |
| `sprt_audit_futility_mate_vs_base` | no futility pruning while every searched move is mated (`48e9944`) | 1,600 (800 rounds) | +9.1 ± 11.6 | +1.05 | no verdict (stopped 2026-12-10); kept |
| `sprt_audit_una_jugada_vs_base` | a forced move is played after depth 4 on a game clock | 1,800 (900 rounds) | −1.5 ± 10.8 | +0.02 | no verdict (stopped 2026-12-10); discarded |
| `sprt_audit_iteracion_parcial_vs_base` | the better move of a cut iteration is kept, and `movetime` is used in full | 1,994 (997 rounds) | −9.4 ± 10.3 | −0.93 | no verdict (stopped 2026-12-10); discarded |
| `sprt_audit_evasiones_ordenadas_vs_base` | check evasions ordered in the quiescence search | 2,000 (1,000 rounds) | −13.2 ± 10.9 | −1.33 | no verdict (stopped 2026-12-10); discarded |

`legal_after_prune` (2026-11-22 on) keeps its `llr.csv` in `data/results/roundrobin/legal_after_prune/`.

The binaries of `cont_history`, `history_gravity` and `futility_margin_90` were built on top of countermove ordering and
a reverse futility margin of 60, both retired in `c3ff94c` after their own SPRTs drifted negative (`countermove`
−2.9 ± 17.6, LLR −0.28, 1,200 games; `rfp_margin_60` −16.0 ± 14.1, LLR −1.64, 2,000 games; both stopped). The engine
that plays today is therefore not exactly the one these three matches measured. The same retirement stopped `hash_256`
(`Hash` 256 against 16; −7.2 ± 16.3, LLR −0.56, 1,200 games): it is a run-time option and there was nothing to revert.

## Retired models

Retired on 2026-11-15; the weights were deleted (the code is in the history before `23696c0`). The hidden head of 2026-12-07 is the last row, with its own match and cost. All matches: SPRT [0, 5],
10 s + 0.1 s, binary `cc258520bbdb` unless said (the node's configurations name `62998381c19b` for the `acc_` and `pst_` jobs and the unhashed `./uci` for the `model_` ones, which cannot be checked now). Measured on the compute node with `src/chess_lab/measure/roundrobin.py`; the per-job `llr.csv` files were removed from the node on 2026-11-19, so the figures are the last state of each job. **Orientative:**
they are earlier than 2026-11-13 and some played without the accumulator (the hybrids and the king buckets until
2026-11-09) or with the search of then.

| Model | What it looked at | Match | Games | Elo (95 %) | LLR |
|---|---|---|---|---|---|
| `linear_pst_terms` (logistic) | piece squares and classical terms, no hidden layer | `model_net_vs_linear`, `net_pst_w32` against it | 504 | +165.1 ± 32.9 | +2.95 |
| `net_pst_w32` | piece squares, width 32 | `pst_w64_vs_w32`, `net_pst_w64` against it | 1,028 | +73.4 ± 21.5 | +2.95 |
| `net_hybrid_*` | piece squares plus 11 classical terms | `acc_hybrid_w64_vs_pst_w32`, `net_hybrid_w64` against `net_pst_w32` | 2,666 | +26.5 ± 11.9 | +2.95 |
| | | `acc_hybrid_k4_vs_w64`, `net_hybrid_k4_w64` against `net_hybrid_w64` | 5,010 | −9.4 ± 8.8 | −2.65 |
| `net_pst_k4_w64`, `net_pst_k4_threats_w64_both` | piece squares by the rival king's bucket (4 buckets) | `pst_k4_w64_vs_w32` / `pst_k4_w64_vs_w64` | 1,600 / 988 | +26.8 ± 16.0 / −31.9 ± 21.5 | +1.72 / −1.39 |
| `net_pst_w64x16` | a third layer of 16 units | `pst_w64x16_vs_w32` / `pst_w64x16_vs_w64` | 1,970 / 1,600 | +23.5 ± 14.4 / −38.8 ± 15.9 | +1.84 / −2.91 |
| `net_hybrid_w64` | width 64 against width 32 of the hybrid | `model_width_64_vs_32`, `net_hybrid_w64` against `net_hybrid_w32` | 1,612 | +44.0 ± 15.9 | +2.95 |
| | the hybrid at 250,000 nodes per move | `model_terms_in_net_nodes`, `net_hybrid_w64` against `net_pst_w32` | 784 | +89.2 ± 22.5 | +2.95 |
| `net_hybrid_w64`, `net_hybrid_k4_w64` | against the logistic model | `best_net_hybrid_w64_vs_linear` / `best_net_hybrid_k4_w64_vs_linear` against `linear_pst_terms@e30` | 888 / 900 | +82.1 ± 22.2 / +78.9 ± 21.6 | +2.95 / +2.95 |
| `net_pst_threats_w128_ob8h16_both` | the playing network with a `256 → 16 → 1` head in each of its 8 buckets (retired 2026-12-07, code removed; reopened only if its cost falls) | `nodes_threats_h16_e100_vs_threats_ob8_e100` against `net_pst_threats_w128_ob8_both@e100-lr1e-3` at 190,000 nodes per move, SPRT [−5, 0] | 2,000 | −6.6 ± 12.0 | −0.49 |

Rows with two matches give the network against `net_pst_w32` and against `net_pst_w64`; an LLR short of ±2.94 is a
stopped match. Rule for retiring a model: for quality, when against the current one with the same binary and time
control its interval excludes a gain above +5 Elo and it ties or loses; for cost, when the nodes per second it
loses outweigh the quality it brings. A cost retirement can be reopened if the cost falls.

The hidden head of `net_pst_threats_w128_ob8h16_both` was retired for both reasons. Quality: 1,000 rounds at a fixed 190,000 nodes per move ended with no verdict (LLR −0.49 of the bounds ±2.94), so it does not win per node. Cost: `uci bench 5` goes from 1,160,000 to 831,000 nodes/s (−28 %) and the evaluation from 3.84 to 4.33 µs (+13 %). It is reopened only if the cost falls. The stored card `net_pst_w128_ob8h16_both@e100-lr1e-3` and the static figures above are kept.

## Engine matches (Rust engine, fastchess)

Earlier matches of the UCI binary against itself, one change at a time, as explained in
[How a change is measured](MEASUREMENT.md). Logs in `data/results/matches/<name>/match.log`.

| match | A against B | conditions | games | score | Elo (95 %) | LLR | verdict |
|---|---|---|---|---|---|---|---|
| `aa_s11` | default against default | 10 s + 0.1 s, SPRT [−5, 0] | 400 counted | 50.5 % | +3.5 ± 26.8 | +0.11 | no bias |
| `aa_s12` | default against default | 10 s + 0.1 s, SPRT [−5, 0] | 500 | 51.3 % | +9.0 ± 25.0 | +0.28 | no bias |
| `aa_s13` | default against default | 10 s + 0.1 s, SPRT [−5, 0] | 500 | 50.7 % | +4.9 ± 23.9 | +0.18 | no bias |
| `lmr_nodes` | default + `lmr` against default | 20,000 nodes per move, SPRT [−5, 0] | 10,244 | 48.76 % | −8.6 ± 6.1 | −2.94 | H0: regresses |
| `qs_evasions` | default + `qs_evasions` against default | 20,000 nodes per move, SPRT [−5, 0] | 3,428 | 46.94 % | −21.3 ± 10.6 | −2.96 | H0: regresses (the switch of 2026-11-04, retired; the evasions in check at the horizon of `6f23616` reached H1 at 10 s + 0.2 s, "Search technique matches") |
| `see_nodes` | default + `see` against default | 20,000 nodes per move, SPRT [0, 5] | 1,188 | 58.04 % | +56.4 ± 17.5 | +2.97 | H1: stronger (fixed nodes) |
| `history_malus_nodes` | default + `history_malus` against default | 20,000 nodes per move, SPRT [0, 5] | 2,404 | 50.56 % | +3.9 ± 9.3 | +0.33 | no verdict (stopped by hand at 2,556 games; Elo as of the last report, 2,404 games) |
| `qs_tt` | default + `qs_tt` against default | 20,000 nodes per move, SPRT [−5, 0] | 10,000 | 50.10 % | +0.7 ± 3.9 | +1.55 | no verdict (round cap) |
| `quiet_vs_actual` | `linear_pst_terms` trained on quiet positions against the same trained on all positions | 60 s + 1 s, SPRT [0, 5] | 362 | 83.70 % | +284 ± 43 | +2.96 | H1: stronger |
| `q_k65_vs_quiet` | quiet model with `k` 0.0065 against the quiet model | 60 s + 1 s, SPRT [0, 5] | 280 | 48.93 % | −7 ± 35 | −0.13 | no verdict (round cap) |
| `q_m05_vs_quiet` | quiet model with 0.5 % of the mates against the quiet model | 60 s + 1 s, SPRT [0, 5] | 280 | 43.75 % | −44 ± 36 | −0.59 | no verdict (round cap) |
| `q30_vs_quiet` | quiet model with 30 M positions against the quiet model | 60 s + 1 s, SPRT [0, 5] | 240 | 53.33 % | +23 ± 41 | +0.22 | no verdict (stopped by hand) |
| `reloj_nuevo` | new clock against the old clock, same model and techniques | 60 s + 1 s, SPRT [0, 5] | 720 | 40.83 % | −64 ± 24 | −2.06 | no verdict (stopped by hand); the new clock is worse |
| `tm_vs_legacy` | new time manager (soft and hard limit, increment, scaling by best-move stability and node share) against the old one (`1e3b203`), same model and techniques | 60 s + 1 s, SPRT [0, 5], `Hash` 16, one thread | 1,020 | 54.56 % | +31.8 ± 17.3 | +1.53 | no verdict (stopped by hand at 1,030 games; figures as of the last report, 1,020 games; 441-348-231, 0 losses on time) |
| `see_vs_base` | default + `see` against default | 10 s + 0.1 s, 300 games (screening) | 300 | 56.83 % | +47.8 ± 34.3 | - | screening only |
| `see_sprt` | default + `see` against default | 60 s + 1 s, SPRT [0, 5] | 160 | 55.94 % | +41.5 ± 46.1 | +0.30 | no verdict (stopped by hand) |
| `see_sprt10` | default + `see` against default | 60 s + 1 s, SPRT [0, 10] | 282 | 57.27 % | +50.9 ± 38.6 | +1.13 | no verdict (stopped by hand at 303 games; Elo as of the last report, 282 games) |
| `passed_vs_base` | `linear_pst_terms` plus passed-pawn features against `linear_pst_terms` | 10 s + 0.1 s, 300 games (screening) | 300 | 54.17 % | +29.0 ± 35.2 | - | screening only |
| `king_vs_base` | `linear_pst_terms` plus passed-pawn and king-attack features against `linear_pst_terms` | 10 s + 0.1 s, 300 games (screening) | 300 | 50.00 % | 0.0 ± 35.3 | - | screening only |
| `e30_vs_base` | `linear_pst_terms` with 30 M positions (`linear_pst_terms@e30`) against `linear_pst_terms` | 10 s + 0.1 s, 300 games (screening) | 300 | 55.67 % | +39.6 ± 33.8 | - | screening only |

## How the models are measured

| Judge | What it measures | Command |
|---|---|---|
| Static | Spearman correlation and error of the model against Stockfish on 200,000 test positions (seed 42), scored by the Rust core as the engine plays it (clipped to 0.01–0.99); µs per eval is the median of one core evaluation from a FEN over 1,000 positions (the playing network was re-timed on 2026-12-05 with `a8c9e18`; the other rows keep their 2026-11-27 timings and are not comparable with it) | `python -m chess_lab.measure.evaluate --model net_pst_threats_w128_ob8_both@e100-lr1e-3` |
| Match | Games of the UCI binary against itself with fastchess, Elo with a 95 % interval | [Measurement](MEASUREMENT.md) |
| Game positions | The same static metrics on 12,310 positions of the fixed-node screening games, scored by Stockfish at depth 14, saved as the `games` section of the card. The builder now labels at a node limit (`07ac8f3`): a new set is not comparable with this one | `python -m chess_lab.measure.evaluate --model <name> --games data/results/game_positions.parquet` (that file was built by `build_game_positions` before `07ac8f3`) |

Static accuracy does not rank close networks by strength. Against `net_pst_w128_both@e15` on the game positions
(paired, 95 %), `net_ctx_m_w128_both` has a lower mean error (−0.0024 ± 0.0010) and `net_ctx_mpk_w128_both` too
(−0.0017 ± 0.0011), yet they lose −86 ± 54 and −76 ± 43 Elo at fixed nodes; the four `ctx` families do not differ
from the base in excess (cross-entropy over the label entropy). The fixed-node screening stays the judge.

## What each change adds (2026-11-27)

Fifteen store networks, judged on the same 200,000 test positions (sample hash `e104181c1bb6b7df`) and on the game
positions (model table below; `python -m chess_lab.measure.evaluate --model <name@tag>`). Static figures do not
rank close networks (above), and of the effort-100 networks with output buckets only `threats_w128_ob8` has played a match.

| Change | Static evidence (Spearman; excess in nats, lower is better) | Games | Reading |
|---|---|---|---|
| Threat inputs | width 64, 30 M, same recipe: 0.7340 → 0.7489, excess 0.0776 → 0.0701. Width 128 with `ob8`, 195 M: 0.7579 → 0.7715, 0.0714 → 0.0654 (different learning rate); quiet excess unchanged (0.0444 → 0.0445), non-quiet 0.134 → 0.114 | +12.1 ± 9.4 and +40.7 ± 18.5 (no SPRT bound) | helps, on non-quiet positions |
| Hidden head per bucket (`h16`) | against `ob8`: 0.7579 → 0.7678, quiet excess 0.0444 → 0.0415 (different learning rate and trials; a first run with a searched L2 got 0.7244) | −6.6 ± 12.0 per node, with the threat inputs (`nodes_threats_h16_e100_vs_threats_ob8_e100`) | retired: no gain in play and the slowest |
| Output buckets (`ob8`) | 29 M, same recipe, against `net_pst_w128_both`: 0.7440 → 0.7389. There is no effort-100 network without buckets to compare with | −15.7 ± 23.7 per node; +7.3 ± 12.6 warm-started | no gain shown |
| Width 128 → 256 | 29 M: 0.7440 → 0.7475, excess 0.0748 → 0.0742 | +6.6 ± 8.3 | little, at a lower speed |
| Material, pawn-file and king inputs (`ctx_*`) | 29 M: 0.7372 to 0.7439 against 0.7440 | −31 to −86 per node from scratch; +1.9 and +11.0 warm-started, intervals include 0 | no gain shown |
| More positions | 30 M → 195 M: +0.0018 (`threats_w64`), 29 M → 195 M: +0.0022 (`ctx_mpk_w128`); both long runs ended at their 12-epoch cap | +10.0 ± 11.5 and +6.2 ± 8.7 | small at these widths; the epoch cap may hide part of it |

`net_pst_threats_w128_ob8_both@e100-lr1e-3` was stopped by hand after epoch 50 of 100 (best 49, validation loss
0.62689, learning rate down to 3.1e-5); its weights are the best epoch of the checkpoint. It has the best Spearman
and excess on both position sets; `ob8h16` has the lowest validation loss (0.62503) and quiet excess.

Search speed (`uci bench 5 <exported model.json>`, laptop, median of 3 alternated passes; each network searches its
own tree, so the node mix differs too):

| Network | nodes/s | against `threats_w64` |
|---|---:|---:|
| `net_pst_threats_w64_both@e100` (played then) | 1,557,648 | — |
| `net_pst_threats_w128_ob8_both@e100-lr1e-3` (plays) | 1,437,260 | −8 % |
| `net_pst_w128_ob8h16_both@e100-lr1e-3` | 1,063,544 | −32 % |
| `net_pst_w128_ob8_both@e100` | 1,684,584 | +8 % |
| `net_pst_w128_both@e15` | 1,711,430 | +10 % |
| `net_pst_w256_both@e15` | 1,409,421 | −10 % |
| `net_ctx_mpk_w128_both@e100` | 1,404,048 | −10 % |
| `net_pst_w64_both@e30` | 1,818,981 | +17 % |

Since `e887258` the core computes the hidden units of a head eight at a time, with the same node counts: `ob8h16` goes
from 1,052,029 to 1,330,735 nodes/s (+26 %), 12 % below `threats_w64` and 20 % below `ob8` in that run
(median of 3 alternated passes, binaries before and after; the other networks do not change beyond 1 %). The table
above is the speed before it.

## Search techniques in games

The Rust engine reaches 2 to 3 plies more than the Python one in the same time (the changelog has its speed-ups). The six techniques on by default before
`see` (search techniques) scored 76.5 % against the plain search with the same model in 100
games at 4 s + 0.05 s, reaching 5.54 plies against 4.68 (`scripts/bench/compare_engine_versions.py --candidate
incremental,tt_move,history,pvs,aspiration,null_move --openings 50 --base 4 --increment 0.05`, removed in `6162db8`).

## Decisions that are settled

| Question | Answer | Where it comes from |
|---|---|---|
| Keep every mate position in training? | No: 10 % of them. `linear_pst_terms` trained that way scored 71.0 % against 29.0 % for the all-mates version (100 games, effort 15, 60 s + 1 s, Python engine). Keeping 0.5 % instead did not differ beyond the error (−44 ± 36 Elo, `q_m05_vs_quiet`). | `DEFAULT_MATE_KEEP = 0.10`; `python -m chess_lab.training.train --model linear_pst_terms --effort 15 --mate-keep 1.0 --tag mates100` (at `a1bdf60`, before the logistic model was retired) and a match against the default model |
| Train on quiet positions only? | Yes: +284 ± 43 Elo against the all-positions model (362 games, SPRT [0, 5] accepted). Three variants (`k` 0.0065, 0.5 % of the mates, 30 M positions) did not differ from it beyond the error (−7 ± 35, −44 ± 36, +23 ± 41 Elo). | `data/results/matches/quiet_vs_actual/match.log`, `q_k65_vs_quiet`, `q_m05_vs_quiet`, `q30_vs_quiet`; Models |
| Is quiescence worth its cost? | Yes: at depth 3 it adds +0.047 (`h1`) and +0.096 (`linear_pst_terms`) to the share of positions where the move is Stockfish's (standard error 0.015), at 2.5 to 3.6 times the nodes. | `scripts/bench/compare_quiescence.py --players h1,linear_pst_terms` (removed in `6162db8`); Quiescence |
| Why did games stop at depth 2? | The original rule that predicts the next iteration (last duration squared over the previous one) over-estimated it. It was replaced by `geometric_growth`, with a floor of depth 3. | `scripts/bench/compare_time_estimators.py` (removed in `6162db8`); Iterative deepening |
| Do the endgame tables help? | Yes: from 60 won endgames of 3 to 5 pieces the search with the tables converts 52 and without them 8. | `scripts/bench/compare_endgame_tablebase.py --positions 60 --seconds 0.5` (removed in `6162db8`); Endgame tablebases |
| Is the opening book good? | 98.7 % of 2,438 sampled moves are within 50 centipawns of Stockfish's best line, none illegal. | `python src/chess_lab/datasets/check_opening_book.py data/opening_book.json --fraction 0.02 --engine /usr/games/stockfish --depth 16` |

## Limits and leakage

- **Positions, not games.** The data has no game identifiers, so the split is by a hash of the position.
  `python src/chess_lab/datasets/check_split_leakage.py` found no duplicate position among the 124,923,027
  rows; 1.1 % of the test positions have their colour-swapped image in the data and 72.0 % have a
  position one move away (60.2 % in train).
- **The neighbours do not flatter the models.** Judged separately on test positions with and without a neighbour
  in train, the Spearman correlation is not higher with it for `linear_pst_terms` (table in Data).
- **Statistical power.** Read every match with its interval; the screenings of 300 games have about ±35 Elo.
- **One machine, one run.** The figures depend on the CPU (the 1 s depth in particular).

## Model table

Generated by `python -m chess_lab.measure.report` from the model cards; do not edit by hand. It holds what can
be measured again (accuracy and cost); the model cards carried depth and search-agreement figures until 2026-11-01.
Since 2026-12-03 the code defines only `net_pst_threats_w128_ob8_both`: the other rows are kept from their cards as
history, and measuring them again needs the code before `9aedf7d`.

<!-- BEGIN GENERATED TABLES -->
| Model | Params | Representation | Effort | Positions (M) | Max epochs | Spearman | MAE | Excess (nats) | Best move, all / non-quiet | µs per eval |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `net_ctx_k_w128_both` | 393,601 | winprob-k0.00368-stm-quiet | 15 | 29.3 | 40 | 0.741 | 0.106 | 0.0760 | 21.6% / 56.9% | 3.8 |
| `net_ctx_m_w128_both` | 102,529 | winprob-k0.00368-stm-quiet | 15 | 29.3 | 40 | 0.740 | 0.105 | 0.0748 | 22.1% / 57.7% | 4.3 |
| `net_ctx_mpk_w128_both` | 401,537 | winprob-k0.00368-stm-quiet | 100 | 195.2 | 12 | 0.746 | 0.103 | 0.0738 | 21.7% / 56.9% | 4.8 |
| `net_ctx_mpk_w256_both` | 803,073 | winprob-k0.00368-stm-quiet | 30 | 58.6 | 40 | 0.742 | 0.105 | 0.0747 | 21.8% / 56.9% | 7.5 |
| `net_ctx_p_w128_both` | 102,785 | winprob-k0.00368-stm-quiet | 15 | 29.3 | 40 | 0.737 | 0.107 | 0.0765 | 21.9% / 57.7% | 4.3 |
| `net_pst_threats_w128_ob8_both` | 101,128 | winprob-k0.00368-stm-quiet | 100 | 195.2 | 100 | 0.772 | 0.098 | 0.0654 | 26.0% / 61.1% | 2.9 |
| `net_pst_threats_w64_both` | 49,665 | winprob-k0.00368-stm-quiet | 100 | 195.2 | 12 | 0.751 | 0.103 | 0.0696 | 24.7% / 60.0% | 3.3 |
| `net_pst_w128_both` | 98,689 | winprob-k0.00368-stm-quiet | 15 | 29.3 | 40 | 0.744 | 0.105 | 0.0748 | 22.4% / 57.8% | 3.8 |
| `net_pst_w128_ob8_both` | 100,488 | winprob-k0.00368-stm-quiet | 100 | 195.2 | 100 | 0.758 | 0.101 | 0.0714 | 23.3% / 58.4% | 4.2 |
| `net_pst_w128_ob8h16_both` | 131,464 | winprob-k0.00368-stm-quiet | 100 | 195.2 | 100 | 0.768 | 0.096 | 0.0694 | 23.2% / 58.7% | 4.3 |
| `net_pst_w256_both` | 197,377 | winprob-k0.00368-stm-quiet | 15 | 29.3 | 40 | 0.747 | 0.104 | 0.0742 | 22.6% / 58.0% | 5.8 |
| `net_pst_w64_both` | 49,345 | winprob-k0.00368-stm-quiet | 30 ‡ | 30.0 | 40 | 0.734 | 0.108 | 0.0776 | 22.2% / 58.2% | 3.4 |
| `h1` † | 6 | — | — | — | — | 0.561 | 0.149 | — | 19.6% / 49.8% | 2.8 |

† Judged on another test sample than most rows, or before the sample hash was recorded: its accuracy columns are not comparable with the unmarked rows.

‡ Effort of the old meaning (millions of positions, until 2026-11-16); since then it is a share of the TRAIN rows, so the number of positions behind it depends on the data. Compare the Positions column, not the Effort one.
<!-- END GENERATED TABLES -->

## Reproduce

The pipeline rebuilds the sidecars, trains the models, evaluates them and regenerates the model table; it plays no
games (games are played with fastchess, [Measurement](MEASUREMENT.md)).

```bash
DRY_RUN=1 bash src/chess_lab/pipeline.sh   # prints every command
nohup setsid bash src/chess_lab/pipeline.sh > data/results/pipeline/pipeline.log 2>&1 &
```

It trains at effort 100 unless `EFFORT` says otherwise. A model that fails does not stop the others; the step fails
after them and the pipeline stops there.
