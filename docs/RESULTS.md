# Results

> **What it is:** Measured engine strength, search-technique SPRTs, network progression, speed benchmarks, and frozen pre-v5.0.0 model metrics.
>
> **Read it when:** You want to verify a strength or speed claim, see why a technique or architecture was kept or discarded, or reproduce a benchmark.

All measurements were produced by the Rust UCI engine unless noted otherwise. Unmarked Elo intervals are 95 % pentanomial intervals reported by `fastchess`. Match methodology, SPRT bounds, and the rule on stopping before a verdict are documented in [Measurement](MEASUREMENT.md).

## Current engine and model

- **Engine:** Single Rust UCI binary (`uci`) with integer search scores, a lock-free shared transposition table (16-byte slots), Lazy SMP multithreading, optional opening book, and a neural network with an incremental accumulator (`f32` up to v5.0.0, `i16` on `main`). All search techniques are fixed in the binary (no runtime technique switches).
- **Embedded on `main` (v7.0.0, `schema 4`):** `net_pst_threats_kb8_w256_ob8_both@e100` — `6,149` inputs (8 king buckets × 768 mirrored piece-square features plus 5 threat features), `256×2` SCReLU accumulator quantized to `i16` (`QA=181, QB=512`), `8` output buckets. Trained on 195.2 M quiet positions (epoch 56, weights clipped during training, weight decay `2e-3`, validation loss `0.62155`, test excess `0.0583`, Spearman `0.7965`); this epoch has not been played in an Elo match (epoch 25 of the same recipe passed an SPRT `[0, 5]` against v5.0.0 at 10 s + 0.2 s). Syzygy endgame tablebases were removed in v7.0.0.
- **Released model (v5.0.0):** `net_pst_threats_w128_ob8_both@e100-lr1e-3` (default since `7b44e32`) — `773` inputs (768 piece-square features plus 5 threat features), a `128×2` CReLU accumulator reading both sides over shared weights, and `8` output buckets indexed by piece count (`101,128` parameters). Trained on 195.2 M quiet positions (best epoch 49 of 50 run, validation loss `0.62689`, learning rate decayed to `3.1e-5`).
- **Headline gain over the previous default:** Against `net_pst_threats_w64_both@e100`, `net_pst_threats_w128_ob8_both@e100-lr1e-3` scored **+166.7 ± 29.0 Elo** in 464 games at 10 s + 0.2 s (279 wins, 72 losses, 113 draws; LLR +2.95, SPRT [0, 5] H1). Because estimates taken when an SPRT crosses a bound tend to be inflated—and this match changed width, output buckets, and training recipe together—it measures the combined step rather than each factor alone.
- **Instrument calibration:** Three A/A matches of 400–500 games showed no bias (+3.5 ± 26.8 to +9.0 ± 25.0 Elo; see [The A/A check](MEASUREMENT.md#the-aa-check)). Fixed-node network screening uses `nodes=190000`, matching the median 192,302 nodes per move measured over 9,199 non-mate moves in 56 self-play games at 10 s + 0.2 s (quartiles 128,876 and 298,489; median 0.214 s/move).

## Search techniques

Active search techniques fall into two groups: those confirmed by an SPRT reaching H1, and those retained on positive but unfinished evidence (stopped without crossing ±2.94). All matches used `Hash` 16 and one thread.

### Confirmed by SPRT (H1)

| Job | Comparison (A vs B) | Control & SPRT | Games | Elo (95 %) | LLR | Verdict |
|---|---|---|---:|---:|---:|---|
| `abl_null_move` | default vs without `null_move` | 10 s + 0.1 s, [−5, 0] | 710 | +97.4 ± 24.5 | +2.95 | H1: keep |
| `abl_see` | default vs without `see` | 10 s + 0.1 s, [−5, 0] | 992 | +64.5 ± 19.5 | +2.96 | H1: keep |
| `abl_tt_move` | default vs without `tt_move` | 10 s + 0.1 s, [−5, 0] | 1,098 | +56.5 ± 18.3 | +2.96 | H1: keep |
| `abl_incremental` | default vs without `incremental` | 10 s + 0.1 s, [−5, 0] | 1,690 | +35.5 ± 14.7 | +2.96 | H1: keep |
| `abl_pvs` | default vs without `pvs` | 10 s + 0.1 s, [−5, 0] | 2,424 | +22.8 ± 11.6 | +2.98 | H1: keep |
| `abl_history` | default vs without `history` | 10 s + 0.1 s, [−5, 0] | 2,778 | +20.0 ± 11.1 | +2.97 | H1: keep |
| `rust_cleanup_vs_v4` | integer search + lock-free TT (`621d0c2`) vs `v4.0.0` | 10 s + 0.1 s, [−5, 0] | 896 | +73.6 ± 21.0 | +2.97 | H1: keep |
| `lmr_null_window` | LMR in null-window nodes (`5ccbdee`) vs without | 10 s + 0.2 s, [0, 5] | 970 | +73.1 ± 20.6 | +2.95 | H1: keep |
| `history_gravity` | history gravity + quiet-move malus (`b8be380`) vs `fdc9b36` | 10 s + 0.2 s, [0, 5] | 1,336 | +50.5 ± 16.6 | +2.95 | H1: keep |
| `check_extension` | 1-ply check extension (`43962c0`) vs `f25ef2a` | 10 s + 0.2 s, [0, 5] | 2,376 | +29.2 ± 12.5 | +2.96 | H1: keep |
| `qs_evasions` | check evasions at horizon (`43962c0`) vs extension alone | 10 s + 0.2 s, [0, 5] | 2,616 | +27.2 ± 12.1 | +2.97 | H1: keep |
| `legal_after_prune` | legal moves after RFP & null move (`e23d8f5`) vs `4dd5aa9` | 10 s + 0.2 s, [0, 5] | 4,664 | +13.8 ± 7.7 | +2.96 | H1: keep |
| `sprt_tc60_search_vs_base` | SPSA-tuned search constants (1,000 pairs at 60 s + 2 s) vs `bfb1f52` defaults | 10 s + 0.2 s, [0, 5] | 1,790 | +27.82 ± 10.35 | +2.95 | H1: keep |
| `sprt_tc60_both_vs_base` | SPSA-tuned search + clock constants (1,000 pairs each at 60 s + 2 s) vs `bfb1f52` defaults | 10 s + 0.2 s, [0, 5] | 1,610 | +30.07 ± 10.86 | +2.95 | H1: keep |

Static exchange evaluation was also confirmed at fixed nodes (`see_nodes`, 20,000 nodes/move, SPRT [0, 5], 1,188 games, +56.4 ± 17.5 Elo, LLR +2.97, H1).

### Kept on positive evidence without SPRT verdict

These techniques remain active after positive but unfinished tests (stopped before ±2.94):

- **Core pruning at 60 s + 1 s (SPRT [−5, 0]):** `lmr` (+42.6 ± 25.5, 644 games, LLR +1.25), `rfp` (+62.3 ± 31.4, 400 games, LLR +1.13), `iir` (+34.9 ± 30.8, 400 games, LLR +0.68), and `futility` (+44.5 ± 32.0, 400 games, LLR +0.82). Fixing these techniques cut `uci bench 5` nodes by 23.5 % (139,252 → 106,583).
- **Move ordering and pruning refinements at 10 s + 0.2 s:**
  - `killers_by_ply` (`fb6beb0`): +9.3 ± 7.9 (5,900 games, LLR +1.94).
  - `cont_history` (`fdc9b36`): +3.0 ± 10.4 (3,400 games, LLR +0.12).
  - `futility_margin_90` (`f161c5e`): +12.9 ± 9.2 (4,010 games, LLR +2.09). *(Note: `cont_history`, `history_gravity`, and `futility_margin_90` were tested on top of countermove ordering and RFP margin 60, both later reverted in `1a228e2`.)*
  - SPSA-tuned pruning constants (`976c3ec`): +4.79 ± 6.65 (5,800 games, LLR +0.95).
  - TT move ordering under repetition without cutting (`2b8b9ad`): +8.27 ± 6.66 (5,378 games, LLR +2.01).
  - Quiet-only killers and quiet promotions ordered with noisy moves (`13cfe05`): +13.7 ± 9.8 (2,390 games, LLR +2.16).
  - 16-byte transposition table slot (`505ba26`): +10.4 ± 12.2 (1,600 games, LLR +1.13).
  - No futility pruning when all searched moves are mated (`b3c0a25`): +9.1 ± 11.6 (1,600 games, LLR +1.05).
- **Time manager (`tm_vs_legacy`):** Soft/hard limits scaled by best-move stability and node share scored +31.8 ± 17.3 Elo (1,020 games at 60 s + 1 s, LLR +1.53, 441-348-231, 0 time losses).
- **SPSA-tuned clock constants (`sprt_tc60_tm_vs_base`):** 1,000 pairs at 60 s + 2 s against `bfb1f52` defaults, screened at 10 s + 0.2 s ([0, 5]): +9.92 ± 8.41 Elo (2,522 games, LLR +1.41, 568-496-1458, stopped before ±2.94).
- **Lazy SMP root rotation + mop-up (`sprt_smp03_t4_vs_base_t4`):** `6a9896b` vs `760b23f` at 10 s + 0.2 s (`Threads` 4, `Hash` 64, SPRT [0, 5]): +67.86 ± 15.5 Elo (700 games, LLR +2.86, stopped before +2.94).
- **Mop-up bonus + root rotation (`sprt_es01_vs_base`):** `6a9896b` vs `760b23f` at 10 s + 0.2 s (`Threads` 1, `Hash` 16, SPRT [−5, 0]): +22.78 ± 10.17 Elo (1,558 games, LLR +2.65, stopped before +2.94).
- **4 vs 6 threads on 4C/8T i7-7700HQ (`sprt_cache_t4_vs_t6`):** `b38a5ee` with `Threads` 4 vs `Threads` 6 at 10 s + 0.2 s (`Hash` 64, SPRT [0, 5]): +34.86 ± 14.96 Elo (682 games, LLR +1.59, stopped before ±2.94; `Threads` 4 used on that host).

### Retired or discarded techniques

- **Syzygy tablebases (root and in-tree probing, removed in 7.0.0):** removed by decision, not on Elo evidence. In-tree probing (`49d77bc`) measured +5.08 ± 6.89 at 10 s + 0.2 s (5,200 games, LLR +0.96, no verdict).
- **Retired switches:** `lmp` (−19.1 ± 24.5 at 60 s + 1 s, 600 games, LLR −0.48), `aspiration` (+10.7 ± 12.5 at 10 s + 0.1 s, 2,200 games, LLR +1.37; −1.7 ± 23.9 at 60 s + 1 s, 600 games, LLR +0.01), and `qs_tt` (−0.3 ± 12.5 at 10 s + 0.1 s, 2,134 games, LLR +0.19; −8.7 ± 43.7 at 60 s + 1 s, 200 games, LLR −0.06; +0.7 ± 3.9 at 20,000 fixed nodes, 10,000 games, LLR +1.55).
- **Standalone `history_malus` vs `history_gravity`:** The earlier standalone `history_malus` switch showed no verdict (+9.2 ± 12.0 at 10 s + 0.1 s, LLR +1.24; +4.4 ± 39.2 at 60 s + 1 s, LLR +0.07) and was retired in `5019a11`. Quiet-move history malus was subsequently reintroduced together with history gravity in `b8be380`, where the combined change passed SPRT H1 (+50.5 ± 16.6, LLR +2.95).
- **Earlier rejected implementations:** The 2026-11-04 switches for `lmr` and `qs_evasions` failed H0 at 20,000 fixed nodes (−8.6 ± 6.1 in 10,244 games, LLR −2.94; −21.3 ± 10.6 in 3,428 games, LLR −2.96) before their later rewrites (`5ccbdee` and `43962c0`) passed H1.
- **Reverted or discarded experiments (all stopped negative/flat):** `null_r_by_eval` (+1.5 ± 9.1, 4,300 games, LLR −0.15, reverted in `c96bcfd`), `countermove` (−2.9 ± 17.6, 1,200 games, LLR −0.28, `1a228e2`), `rfp_margin_60` (−16.0 ± 14.1, 2,000 games, LLR −1.64, `1a228e2`), continuation-history gravity (−2.23 ± 6.28, 5,600 games, LLR −1.33), TT bounds against narrowed window (−12.6 ± 10.3, 2,200 games, LLR −1.39), early forced-move stop (−1.5 ± 10.8, 1,800 games, LLR +0.02), partial-iteration move retention (−9.4 ± 10.3, 1,994 games, LLR −0.93), ordered check evasions in quiescence (−13.2 ± 10.9, 2,000 games, LLR −1.33), and 50-move evaluation damping (`sprt_rule50_vs_es01`, +0.25 ± 11.65, 1,400 games, LLR −0.12, +15.4 % nodes).

## Evaluation progression

Training on quiet positions only was established early (`quiet_vs_actual`, `linear_pst_terms` trained on quiet vs all positions: +284 ± 43 Elo in 362 games at 60 s + 1 s, LLR +2.96, H1). From there, the evaluation progressed through six generations (`Hash` 16, 1 thread, SPRT [0, 5]):

| Step | Job | Comparison (A vs B) | Control | Games | Elo (95 %) | LLR | Outcome |
|---|---|---|---|---:|---:|---:|---|
| 1 | `model_net_vs_linear` | `net_pst_w32` vs `linear_pst_terms` | 10 s + 0.1 s | 504 | +165.1 ± 32.9 | +2.95 | H1 *(orientative, pre-2026-11-13)* |
| 2 | `pst_w64_vs_w32` | `net_pst_w64` vs `net_pst_w32` | 10 s + 0.1 s | 1,028 | +73.4 ± 21.5 | +2.95 | H1 *(orientative, pre-2026-11-13)* |
| 3 | `sp_both_vs_w64` | `net_pst_w64_both` vs `net_pst_w64` | 10 s + 0.2 s | 1,486 | +45.1 ± 15.7 | +2.95 | H1 |
| 4 | `sp_threats_both_vs_w64` | `net_pst_threats_w64_both` vs `net_pst_w64` | 10 s + 0.2 s | 1,092 | +62.1 ± 18.5 | +2.97 | H1 *(+112.5 ± 25.7 at 250k nodes, 652 games, H1)* |
| 4b | `sp_threats_both_vs_both` | `net_pst_threats_w64_both` vs `net_pst_w64_both` | 10 s + 0.2 s | 4,300 | +12.1 ± 9.4 | +1.93 | No verdict (pre-speedup binary) |
| 4c | `sp_threats_both_vs_both_opt` | `net_pst_threats_w64_both` vs `net_pst_w64_both` | 10 s + 0.2 s | 1,200 | +40.7 ± 18.5 | +2.02 | Interval at stop (after threat speedup `17d1fe7`) |
| 5 | `sprt_threats_w128_ob8_e100_vs_threats_w64_e100` | `net_pst_threats_w128_ob8_both@e100-lr1e-3` vs `net_pst_threats_w64_both@e100` | 10 s + 0.2 s | 464 | +166.7 ± 29.0 | +2.95 | H1; current default (`7b44e32`) |

Effort-100 weights for `net_pst_threats_w64_both` against effort-30 (`sp_threats_e100_vs_e30`) gave +10.0 ± 11.5 Elo in 2,722 games (LLR +1.00, no verdict) and were adopted in `0ba6bc1`. Rows marked *interval at stop* were stopped manually before the peeking rule in [Measurement](MEASUREMENT.md#stopping-before-the-verdict) was adopted; they are reported as recorded and are not treated as 5 %-level verdicts.

### Discarded architectures and variants

| Family / variant | Match evidence | Speed impact | Decision |
|---|---|---|---|
| Context inputs (`ctx_mpk`, `ctx_m`, `ctx_p`, `ctx_k` at width 128) | `ctx_mpk@e15` vs `pst_w128@e15`: −104.9 ± 23.7 (628 games, 10 s + 0.2 s, LLR −2.96, H0). At 135,000 fixed nodes (intervals at stop): `mpk` −75.9 ± 42.9 (200 g), `m` −86.4 ± 53.7 (176 g), `p` −30.7 ± 18.0 (1,000 g), `k` −53.7 ± 20.0 (920 g). Warm-started `ctx_k` (+1.9 ± 12.9) and `ctx_mpk` (+11.0 ± 12.8) gave no verdict at 2,000 games | −10 % nps (`ctx_mpk` vs `threats_w64`) | Discarded: loses per node (quality, not speed) |
| Hidden head per bucket (`net_pst_threats_w128_ob8h16_both@e100-lr1e-3`, `256 → 16 → 1`) | −6.6 ± 12.0 Elo vs default at 190,000 fixed nodes (2,000 games, LLR −0.49, cap) | −28 % nps (`uci bench 5`: 1,160,000 → 831,000); eval 3.84 → 4.33 µs (+13 %) | Retired (`48e23d5`) for both quality and cost |
| King-pawn-zone threats (`net_pst_threats_kpz_w128_ob8_both@e100-lr0.001`) | −8.69 ± 11.57 Elo vs default at 190,000 fixed nodes (2,200 games) | −19.2 % nps (`uci ttd 7`: 1.426 M vs 1.764 M); `uci bench 5` −15.3 % (1.400 M vs 1.654 M); eval 3.283 vs 2.934 µs (+11.9 %) | Discarded for quality and cost |
| Width 256 (`net_pst_w256_both@e15` vs `net_pst_w128_both@e15`) | +6.6 ± 8.3 Elo (4,800 games, 10 s + 0.2 s, LLR +1.06, no verdict) | −10 % nps vs `threats_w64` | Not adopted: gain too small for speed cost |
| Earlier retired nets (pre-2026-11-13, orientative) | Hybrids (`net_hybrid_w64`) −105.5 ± 25.5 vs piece-square net (672 games, H0, without accumulator); king buckets (`net_pst_k4_w64`) −31.9 ± 21.5 vs `w64` (988 games); 3-layer (`net_pst_w64x16`) −38.8 ± 15.9 vs `w64` (1,600 games, LLR −2.91) | Slower than flat PST nets | Retired |

**Key methodological finding:** Lower offline validation loss or higher static correlation does not predict Elo between close networks. `net_ctx_mpk_w128_both@e15` beat `net_pst_w128_both@e15` on validation loss (`0.62928` vs `0.63002`) and paired game-position error (`−0.0017 ± 0.0011`, and `−0.0024 ± 0.0010` for `ctx_m`), yet lost −104.9 Elo at time control and −75.9 to −86.4 Elo at fixed nodes. Likewise, `kpz` improved offline excess (`0.0636` vs `0.0654`), Spearman (`0.7804` vs `0.7715`), and Kendall's tau (`0.3396` vs `0.3264`), yet scored −8.69 ± 11.57 Elo at equal nodes. Played games remain the only judge.

## Speed benchmarks

Single-thread speed milestones measured with `uci bench` and `uci ttd` on `bench/middlegame.epd` (medians of alternated runs; identical node counts confirm an unchanged search tree):

| Milestone | Benchmark | Before → after | Δ | Tree |
|---|---|---|---:|---|
| `621d0c2` (integer search, `f32` accumulator stack, lock-free TT) | `uci ttd 11 bench/middlegame.epd 60` | 919,477 → 1,268,761 nodes/s (median 5.06 s → 4.19 s) | +38.0 % | Changed (confirmed H1 in `rust_cleanup_vs_v4`) |
| `c790799` vs `28a8b07` (per-node & attack-bitboard optimizations) | `uci ttd 11 bench/middlegame.epd` (5 alternated runs)<br>`uci bench 20`<br>Single FEN eval | 1,414,209 → 1,873,643 nodes/s (total 7.42 s → 5.79 s)<br>1,407,437 → 1,885,405 nodes/s<br>4.3 µs → 2.9 µs | +32 %<br>+34 %<br>−33 % | Identical (10,608,770 nodes) |
| `763971d` vs `da1d5a5` (quiescence capture-only gen `4b30d36` + accumulator updates `b8110aa`) | `uci ttd 11 bench/middlegame.epd 60` (8 alternated rounds) | 1,760,186 → 1,956,540 nodes/s | +11.2 % | Identical (10,608,770 nodes) |
| `0b109f0` vs `25e0f4e` (move-ordering optimizations `e09553b`..`0b109f0`) | `uci ttd 12 bench/middlegame.epd 30` (Ryzen 5 4500U, 7 alternated runs) | 1.95 M → 2.19 M nodes/s | +12.2 % | Identical (11,258,294 nodes) |
| `e257883` (depth-1 capture-only generation, in-place move picker) | `uci ttd 12 bench/middlegame.epd 30` (Ryzen 5 4500U, 7 alternated runs) | 2.20 M → 2.39 M nodes/s | +8.6 % | Identical (11,258,294 nodes) |
| `6a9e07a` (inlined accumulator updates, in-place quiescence picker) | `uci ttd 12 bench/middlegame.epd 30` (Ryzen 5 4500U, 7 alternated runs) | 2.38 M → 2.48 M nodes/s | +3.9 % | Identical (11,258,294 nodes) |
| `0355a34` vs `46a15db` (remove `shakmaty`, self-contained `board/` with make/unmake, mailbox, 16-bit `Move`, PEXT/magic attacks) | `uci bench 5` (`x86-64-v3`, single run, estimated)<br>`uci ttd 11 bench/middlegame.epd 30` (`x86-64-v3`, single run, estimated) | 1,495,405 → 2,855,491 nodes/s (median 0.034 s → 0.018 s)<br>2,270,376 → 3,403,645 nodes/s (median 0.08 s → 0.06 s) | +90.9 %<br>+49.9 % | Identical (51,021 nodes)<br>4,621,640 → 4,548,681 (SplitMix64 Zobrist, bf 1.82 → 1.78) |
| `9f22599` vs `800498a` (const rays, inline BMI2, cached `kings`, unified `Move`, AVX2 accumulator + unrolled dense SCReLU, zero-copy null, staged `MovePicker` + newest-first killers + lazy `pinned` cache, pooled qsearch) | `uci bench 5` (5 alternated runs, `x86-64-v3`)<br>`uci ttd 11 bench/middlegame.epd 30` (5 alternated runs)<br>`uci ttd 12 bench/middlegame.epd 30` (5 alternated runs)<br>`uci ttd 13 bench/middlegame.epd 30` (3 alternated runs) | 3,287,335 → 3,519,920 nodes/s (0.016 s → 0.015 s)<br>3,459,364 → 3,728,877 nodes/s (wall 1.471 s → 1.457 s)<br>3,388,304 → 3,698,142 nodes/s (wall 2.724 s → 2.130 s, median 0.11 s → 0.08 s)<br>3,328,482 → 3,624,189 nodes/s (wall 4.560 s → 3.756 s, median 0.19 s → 0.15 s) | +7.1 %<br>+7.8 % (−1.0 % wall)<br>+9.1 % (−21.8 % wall)<br>+8.9 % (−17.6 % wall) | Changed (51,021 → 54,463)<br>4,548,681 → 4,861,358 (bf 1.78 → 1.73, first-move cuts 77.8 % → 80.3 %)<br>8,729,236 → 7,328,961 (bf 1.88 → 1.36, −16.0 % nodes)<br>14,670,291 → 13,059,802 (bf 1.74 → 1.66, −11.0 % nodes) |

Relative network throughput (`uci bench 5`, median of 3 alternated passes on the same pre-v5.0.0 binary): `net_pst_threats_w128_ob8_both@e100-lr1e-3` runs at `1,437,260` nodes/s (−8 % compared to `net_pst_threats_w64_both@e100` at `1,557,648` nodes/s). Lazy SMP multithreading reduces time to depth 8 on 60 positions (4 threads: `0.638 s`, 6 threads: `0.627 s`); multithreaded Elo scaling has not been measured via SPRT.

### Lazy SMP root rotation and cache optimizations (4C/8T i7-7700HQ, 6 MiB L3, `w256`)

Measured on 2026-12-27 over the 20 positions of `bench/middlegame.epd` (`Hash 256`, AVX2, 2 alternated passes per thread count, mean total wall time; `bench 5` is median of 3 runs):

| Build | `t=1, d=12` | `t=4, d=13` | `t=6, d=13` | `bench 5` (nps) |
|---|---:|---:|---:|---:|
| `760b23f` (baseline) | 4.03 s | 5.83 s | 7.28 s | 2,058,252 |
| `6a9896b` (`dcbea5f` root fix + `6a9896b` mop-up) | 4.12 s (−2.2 %) | 3.78 s (+35.3 %) | 4.94 s (+32.2 %) | 2,044,511 |
| `b38a5ee` (+ `i16` history, fused dense, persistent helpers, `T0`) | 4.03 s (0.0 %) | 3.88 s (+33.6 %) | 4.12 s (+43.4 %) | 2,024,973 |
| `b38a5ee` + `_MM_HINT_T1` (discarded) | 4.04 s (−0.1 %) | 3.96 s (+32.2 %) | 4.31 s (+40.8 %) | 2,049,721 |
| `b38a5ee` + `_MM_HINT_T2` (discarded) | 4.09 s (−1.3 %) | 4.01 s (+31.2 %) | 4.45 s (+38.8 %) | 2,041,469 |

`i16` `ContinuationHistory` (`1.125 MiB` → `576 KiB`/thread) dropped 6-thread private footprint from `8.15 MiB` (135.8 % of 6 MiB L3) to `4.77 MiB` (fitting inside L3), cutting 6-thread time-to-depth from `4.94 s` to `4.12 s` (+19.8 % vs `6a9896b`, +43.4 % vs `760b23f`). `_MM_HINT_T0` beat both `T1` and `T2` at every thread count and was kept. In winning-endgame playouts (`KQK`×3, `KRK`×2, `KBBK`) against Stockfish at 250 ms/move, `760b23f` scored 0/6 (all threefold draws) while `6a9896b` scored 6/6 checkmates (7–31 plies).

### `schema 4` inference: `f32` against `i16` (preliminary network)

Measured on 2026-12-12 on a Ryzen 5 4500U with a preliminary `net_pst_threats_kb8_w128_ob8_both` (epoch 13 of a training run; the file is not in the repository), comparing `410432a` (`f32`) with `cc7bcfb` (`i16`, measured with `QB=64`, before it was raised to 512). `<model>` is that file. The portable binary is built with `RUSTFLAGS="-C target-cpu=x86-64"`, the other with the repository default (`x86-64-v3`). The machine was not idle, so only the alternated comparisons are meaningful.

| Measure | Command | `f32` | `i16` | Δ |
|---|---|---:|---:|---:|
| Speed, `x86-64-v3` | `uci ttd 12 bench/middlegame.epd 120 <model>`, median of 9 alternated rounds | 2,018,024 nodes/s | 2,130,282 nodes/s | +5.6 % |
| Speed, portable | same | 1,682,293 nodes/s | 1,372,881 nodes/s | −18.4 % |
| Evaluation, `x86-64-v3` | `uci eval-batch <model>` on 100,000 positions, median of 7 alternated runs | 2.863 µs | 2.444 µs | −14.6 % |
| Evaluation, portable | same | 3.282 µs | 2.864 µs | −12.7 % |

The two trees differ (14,702,791 against 13,828,071 nodes to depth 12) because the quantized scores differ, so only nodes/s compare.

Over 1,999,998 positions of the training data (`data/results/cuantizacion/medir.txt`, written by `medir.py` beside it), the quantized expected score differs from the `f32` one by 0.00252 on average, 0.01309 at the 99.9th percentile and 0.02630 at most. The largest accumulator value seen was 117.7, against the `i16` limit of 181.0 (32,767 / 181). Weights are not bounded by training, so this headroom has to be measured again for each new network.

## Historical model comparison (pre-v5.0.0)

These static accuracy and evaluation-time measurements were frozen before the training laboratory was split from this repository (it is not published) and are not regenerated here. Models were evaluated on 200,000 test positions (seed 42) scored by the Rust core (clipped to `0.01–0.99`), with µs per evaluation measured as the median over 1,000 FENs (`net_pst_threats_w128_ob8_both` was re-timed on 2026-12-05 with `773b8cc`; earlier rows keep their 2026-11-27 timings). Since `00804c8`, `core` supports only the `net_pst_threats_*` input schema; older architectures remain here as historical reference.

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

‡ Effort of the old meaning (millions of positions, until 2026-11-16); since then it is a share of the training rows, so the number of positions behind it depends on the dataset. Compare the Positions column, not the Effort column.

## Reproduce

Build the release UCI binary from this repository:

```bash
cargo build --release --bin uci
```

Run the deterministic search fingerprint and time-to-depth benchmarks:

```bash
./target/release/uci bench
./target/release/uci bench 5
./target/release/uci ttd 12 bench/middlegame.epd 30
```

Run head-to-head SPRT or fixed-node matches with `fastchess` as described in [Measurement](MEASUREMENT.md).
