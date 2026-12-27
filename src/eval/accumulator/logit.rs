//! What the accumulators say about a position: the logit of the network for the side to move, and
//! the two readings of it, the integer score of the search and the expected score of the `eval`
//! command. The dense inputs of the threats are added to the mover's accumulator and the output
//! layer is `Net::output`.

use shakmaty::{Chess, Color, Position, Square};

use super::{slot, NetState};
use crate::eval::features::{threats_q128, PIECE_INPUTS, THREAT_INPUTS};
use crate::eval::net::{Net, OUTPUT_SCALE, WIDTH_MULTIPLE};

/// Distance of the lowest and highest expected score from 0 and 1, to stay clear of the terminal
/// values 0 and 1.
const PROBABILITY_CLIP: f64 = 1e-2;

/// Fixed-point factor from the raw output to the score, with 32 fractional bits:
/// `round(271.5856255 * 2^32 / OUTPUT_SCALE)`. `271.5856` is the units of the score per unit of
/// log-odds, the inverse of the Lichess training curve slope (`1 / 0.00368208`), so search
/// centipawns share the exact scale of the training targets. Search pruning margins were rescaled
/// proportionally (`×1.5634`) pending SPSA re-tuning.
const SCORE_FACTOR: i64 = 69_541;

/// Highest centipawn magnitude produced by the network itself, matching the `±4.595` logit bound
/// of `PROBABILITY_CLIP` on `SCORE_FACTOR` (`1248`), so middlegame evaluations and tuned pruning
/// constants stay on the exact Lichess scale.
const NET_EVAL_LIMIT: i32 = 1248;

/// Highest score of an evaluation, leaving a dedicated mop-up band `NET_EVAL_LIMIT..=EVAL_LIMIT`
/// for pawnless winning endgames. Strictly below `EVAL_OFFSET` in the transposition table (`2048`)
/// and far below `MATE_BOUND`.
pub(crate) const EVAL_LIMIT: i32 = 1600;

/// The raw output in centipawns, clipped to `±NET_EVAL_LIMIT`, in integer arithmetic: the product
/// with `SCORE_FACTOR` is rounded half away from zero when its 32 fractional bits are dropped.
fn centipawns_raw(raw: i64) -> i32 {
    let scaled = i128::from(raw) * i128::from(SCORE_FACTOR);
    let half = 1i128 << 31;
    let rounded = if scaled >= 0 {
        (scaled + half) >> 32
    } else {
        -((-scaled + half) >> 32)
    };
    rounded.clamp(-i128::from(NET_EVAL_LIMIT), i128::from(NET_EVAL_LIMIT)) as i32
}

/// Center Manhattan distance of `sq`, in `0..=6` (higher is closer to the edge or corner).
fn center_manhattan(sq: Square) -> i32 {
    let f = sq.file() as i32;
    let r = sq.rank() as i32;
    (3 - f.min(7 - f)) + (3 - r.min(7 - r))
}

/// Manhattan distance between squares `a` and `b`, in `1..=14` for distinct squares.
fn king_manhattan(a: Square, b: Square) -> i32 {
    (a.file() as i32 - b.file() as i32).abs() + (a.rank() as i32 - b.rank() as i32).abs()
}

/// Mop-up bonus for pawnless winning endgames with at most 6 pieces, steering the losing king
/// toward the edge/corner and the winning king closer. Returns a signed centipawn adjustment from
/// the perspective of `pos.turn()`, or `0` when inactive.
fn mop_up_bonus(pos: &Chess, raw_cp: i32) -> i32 {
    let board = pos.board();
    if board.occupied().count() > 6 || !board.pawns().is_empty() {
        return 0;
    }

    let white_lone = board.by_color(Color::White).count() == 1;
    let black_lone = board.by_color(Color::Black).count() == 1;
    let winner = match (white_lone, black_lone) {
        (true, true) => return 0,
        (true, false) | (false, true) => {
            let winner = if white_lone {
                Color::Black
            } else {
                Color::White
            };
            let theirs = board.by_color(winner);
            let majors = (board.queens() | board.rooks()) & theirs;
            let minors = (board.bishops() | board.knights()) & theirs;
            if majors.is_empty() && minors.count() < 2 {
                return 0;
            }
            if raw_cp.abs() < 200 || (winner == pos.turn()) != (raw_cp > 0) {
                return 0;
            }
            winner
        }
        (false, false) => {
            if raw_cp.abs() < NET_EVAL_LIMIT {
                return 0;
            }
            if raw_cp > 0 {
                pos.turn()
            } else {
                !pos.turn()
            }
        }
    };

    let (Some(winner_king), Some(loser_king)) = (board.king_of(winner), board.king_of(!winner))
    else {
        return 0;
    };
    let bonus =
        30 * center_manhattan(loser_king) + 10 * (14 - king_manhattan(winner_king, loser_king));
    if winner == pos.turn() {
        bonus
    } else {
        -bonus
    }
}

/// Logistic function, stable for large magnitudes.
fn sigmoid(z: f64) -> f64 {
    0.5 * (1.0 + (0.5 * z).tanh())
}

impl NetState<'_> {
    /// Score of the side to move in `pos`, the position the state is following: its logit in
    /// centipawns clipped to `±NET_EVAL_LIMIT`, plus a mop-up bonus in pawnless winning endgames,
    /// clamped to `±EVAL_LIMIT`.
    pub(crate) fn score(&mut self, pos: &Chess) -> i32 {
        let raw = centipawns_raw(self.raw_output(pos));
        (raw + mop_up_bonus(pos, raw)).clamp(-EVAL_LIMIT, EVAL_LIMIT)
    }

    /// Expected score of `player` in `pos`, in `[0.01, 0.99]`.
    pub fn evaluate(&mut self, pos: &Chess, player: Color) -> f64 {
        let mover = sigmoid(f64::from(self.logit(pos)));
        let expected = if pos.turn() == player {
            mover
        } else {
            1.0 - mover
        };
        expected.clamp(PROBABILITY_CLIP, 1.0 - PROBABILITY_CLIP)
    }

    /// Network output before the logistic function, for the side to move in `pos`.
    pub(super) fn logit(&mut self, pos: &Chess) -> f32 {
        self.raw_output(pos) as f32 / OUTPUT_SCALE
    }

    /// The raw output, scaled by `OUTPUT_SCALE`, for the side to move in `pos`, the position the
    /// state is following. Both views read the same first layer: the mover's accumulator, with the
    /// dense inputs added (they have no opponent view), and the rival's.
    pub(super) fn raw_output(&mut self, pos: &Chess) -> i64 {
        let net = self.net;
        let width = self.width;
        let own = (2 * self.top + slot(pos.turn())) * width;
        let rival = (2 * self.top + slot(!pos.turn())) * width;
        let own = &self.stack[own..own + width];
        let rival = &self.stack[rival..rival + width];
        let pieces = pos.board().occupied().count();
        let q = threats_q128(pos);
        if q == [0; THREAT_INPUTS] {
            return net.output_raw(own, rival, pieces);
        }
        add_dense_fused(&mut self.with_dense, own, net, q);
        net.output_raw(&self.with_dense, rival, pieces)
    }
}

/// Writes `own` plus every non-zero dense input row scaled by its `1/128`-quantized value into
/// `out` in a single pass, preserving sequential `i16` saturation order.
#[inline(always)]
fn add_dense_fused(out: &mut [i16], own: &[i16], net: &Net, q: [i32; THREAT_INPUTS]) {
    let mut active: [(&[i16], i32); THREAT_INPUTS] = [(&[], 0); THREAT_INPUTS];
    let mut count = 0;
    for (offset, v_q) in q.into_iter().enumerate() {
        if v_q != 0 {
            active[count] = (net.first_row(PIECE_INPUTS + offset), v_q);
            count += 1;
        }
    }
    let active = &active[..count];

    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: AVX2 is enabled at compile time.
        unsafe { add_dense_fused_avx2(out, own, active) };
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime detection confirmed AVX2 support.
            unsafe { add_dense_fused_avx2(out, own, active) };
            return;
        }
        add_dense_fused_scalar(out, own, active);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        add_dense_fused_scalar(out, own, active);
    }
}

#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
fn add_dense_fused_scalar(out: &mut [i16], own: &[i16], active: &[(&[i16], i32)]) {
    debug_assert_eq!(out.len(), own.len());
    for (i, (dst, &base)) in out.iter_mut().zip(own).enumerate() {
        let mut h = base;
        for &(row, v_q) in active {
            let delta = ((i32::from(row[i]) * v_q + 64) >> 7)
                .clamp(i32::from(i16::MIN), i32::from(i16::MAX)) as i16;
            h = h.saturating_add(delta);
        }
        *dst = h;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_dense_fused_avx2(out: &mut [i16], own: &[i16], active: &[(&[i16], i32)]) {
    use std::arch::x86_64::*;
    debug_assert!(
        out.len() == own.len()
            && own.len().is_multiple_of(WIDTH_MULTIPLE)
            && active.iter().all(|&(row, _)| row.len() >= own.len())
    );
    let len = own.len();
    // SAFETY: caller ensures AVX2 is available, `out` and `own` contain `len` (a multiple of 16)
    // elements, and every active row contains at least `len` elements.
    unsafe {
        let half = _mm256_set1_epi32(64);
        let mut i = 0;
        while i + WIDTH_MULTIPLE <= len {
            let mut va = _mm256_loadu_si256(own.as_ptr().add(i).cast());
            for &(row, v_q) in active {
                let v_q_vec = _mm256_set1_epi32(v_q);
                let w_lo = _mm256_cvtepi16_epi32(_mm_loadu_si128(row.as_ptr().add(i).cast()));
                let w_hi = _mm256_cvtepi16_epi32(_mm_loadu_si128(row.as_ptr().add(i + 8).cast()));
                let d_lo =
                    _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(w_lo, v_q_vec), half), 7);
                let d_hi =
                    _mm256_srai_epi32(_mm256_add_epi32(_mm256_mullo_epi32(w_hi, v_q_vec), half), 7);
                let packed = _mm256_packs_epi32(d_lo, d_hi);
                let delta = _mm256_permute4x64_epi64(packed, 0xD8);
                va = _mm256_adds_epi16(va, delta);
            }
            _mm256_storeu_si256(out.as_mut_ptr().add(i).cast(), va);
            i += WIDTH_MULTIPLE;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_score_is_the_logit_in_centipawns_clipped_like_the_expected_score() {
        let logit = OUTPUT_SCALE as i64;
        assert_eq!(centipawns_raw(logit), 272);
        assert_eq!(centipawns_raw(-logit), -272);
        assert_eq!(centipawns_raw(10 * logit), NET_EVAL_LIMIT);
        assert_eq!(centipawns_raw(-10 * logit), -NET_EVAL_LIMIT);
        assert_eq!(centipawns_raw(0), 0);
        assert_eq!(centipawns_raw(i64::MAX), NET_EVAL_LIMIT);
        assert_eq!(centipawns_raw(i64::MIN), -NET_EVAL_LIMIT);
    }

    fn pos(fen: &str) -> Chess {
        fen.parse::<shakmaty::fen::Fen>()
            .expect("valid fen")
            .into_position(shakmaty::CastlingMode::Standard)
            .expect("legal position")
    }

    #[test]
    fn mop_up_bonus_guides_kqk_and_respects_bounds_and_turn() {
        let center_far = pos("8/8/8/4k3/8/8/8/K1Q5 w - - 0 1");
        let edge_far = pos("4k3/8/8/8/8/8/8/K1Q5 w - - 0 1");
        let corner_far = pos("k7/8/8/8/8/8/8/K1Q5 w - - 0 1");
        let corner_close_w = pos("k7/8/1K6/8/8/8/8/2Q5 w - - 0 1");
        let corner_close_b = pos("k7/8/1K6/8/8/8/8/2Q5 b - - 0 1");

        let b_center = mop_up_bonus(&center_far, NET_EVAL_LIMIT);
        let b_edge = mop_up_bonus(&edge_far, NET_EVAL_LIMIT);
        let b_corner_far = mop_up_bonus(&corner_far, NET_EVAL_LIMIT);
        let b_corner_close = mop_up_bonus(&corner_close_w, NET_EVAL_LIMIT);

        assert!(b_center > 0);
        assert!(b_edge > b_center, "edge {b_edge} <= center {b_center}");
        assert!(
            b_corner_far > b_edge,
            "corner_far {b_corner_far} <= edge {b_edge}"
        );
        assert!(
            b_corner_close > b_corner_far,
            "corner_close {b_corner_close} <= corner_far {b_corner_far}"
        );
        assert!(NET_EVAL_LIMIT + b_corner_close <= EVAL_LIMIT);
        assert!(NET_EVAL_LIMIT + b_center > NET_EVAL_LIMIT);

        // Flips sign when side to move switches.
        assert_eq!(
            mop_up_bonus(&corner_close_b, -NET_EVAL_LIMIT),
            -b_corner_close
        );
        // Rejects sign inversion or tiny raw evals for lone-king positions.
        assert_eq!(mop_up_bonus(&corner_close_w, -NET_EVAL_LIMIT), 0);
        assert_eq!(mop_up_bonus(&corner_close_w, 199), 0);
        assert!(mop_up_bonus(&corner_close_w, 200) > 0);

        // Symmetric when Black has the queen.
        let black_wins_w = pos("K7/8/1k6/8/8/8/8/2q5 w - - 0 1");
        let black_wins_b = pos("K7/8/1k6/8/8/8/8/2q5 b - - 0 1");
        assert_eq!(
            mop_up_bonus(&black_wins_w, -NET_EVAL_LIMIT),
            -b_corner_close
        );
        assert_eq!(mop_up_bonus(&black_wins_b, NET_EVAL_LIMIT), b_corner_close);
    }

    #[test]
    fn mop_up_bonus_skips_draws_pawns_and_large_positions() {
        // K vs K, KB vs K, KN vs K.
        assert_eq!(
            mop_up_bonus(&pos("k7/8/8/8/8/8/8/K7 w - - 0 1"), NET_EVAL_LIMIT),
            0
        );
        assert_eq!(
            mop_up_bonus(&pos("k7/8/8/8/8/8/8/KB6 w - - 0 1"), NET_EVAL_LIMIT),
            0
        );
        assert_eq!(
            mop_up_bonus(&pos("k7/8/8/8/8/8/8/KN6 w - - 0 1"), NET_EVAL_LIMIT),
            0
        );
        // K vs K with pawns or KQ vs K with a pawn.
        assert_eq!(
            mop_up_bonus(&pos("k7/8/8/8/8/8/P7/K1Q5 w - - 0 1"), NET_EVAL_LIMIT),
            0
        );
        assert_eq!(
            mop_up_bonus(&pos("k7/p7/8/8/8/8/8/K1Q5 w - - 0 1"), NET_EVAL_LIMIT),
            0
        );
        // More than 6 pieces (7 pieces, no pawns).
        assert_eq!(
            mop_up_bonus(&pos("k1r5/8/8/8/8/8/8/K1QRBN2 w - - 0 1"), NET_EVAL_LIMIT),
            0
        );
        // Non-lone-king position only triggers when strictly saturated.
        let kq_kr = pos("k1r5/8/8/8/8/8/8/K1Q5 w - - 0 1");
        assert_eq!(mop_up_bonus(&kq_kr, NET_EVAL_LIMIT - 1), 0);
        assert!(mop_up_bonus(&kq_kr, NET_EVAL_LIMIT) > 0);
        assert!(mop_up_bonus(&kq_kr, -NET_EVAL_LIMIT) < 0);
    }

    #[test]
    fn the_score_factor_is_the_lichess_scale() {
        let lichess_scale = 1.0 / 0.003_682_08_f64;
        let per_logit = SCORE_FACTOR as f64 * f64::from(OUTPUT_SCALE) / (1u64 << 32) as f64;
        assert!((per_logit - lichess_scale).abs() < 1e-3, "{per_logit}");
    }

    #[test]
    fn the_expected_score_of_both_players_adds_up_to_one() {
        assert!((sigmoid(0.7) + sigmoid(-0.7) - 1.0).abs() < 1e-12);
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn add_dense_avx2_matches_scalar_including_saturation() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        let mut rows: Vec<Vec<i16>> = (0..THREAT_INPUTS)
            .map(|r| {
                (0..32)
                    .map(|i| {
                        (((i + r * 7) as i32 * 2053) - 32768)
                            .clamp(i32::from(i16::MIN), i32::from(i16::MAX))
                            as i16
                    })
                    .collect()
            })
            .collect();
        // Force delta clamping and intermediate saturation followed by opposite-sign deltas.
        rows[0][0] = i16::MAX;
        rows[0][1] = i16::MIN;
        rows[0][2] = 20_000;
        rows[0][3] = -20_000;
        rows[0][15] = 20_000;
        rows[0][16] = -20_000;
        rows[1][2] = -20_000;
        rows[1][3] = 20_000;

        let mut base = vec![0i16; 32];
        for (i, h) in base.iter_mut().enumerate() {
            *h = ((i as i32 * 1999) - 30_000) as i16;
        }
        base[0] = i16::MAX - 10;
        base[1] = i16::MIN + 10;
        base[2] = i16::MAX - 10;
        base[3] = i16::MIN + 10;

        // Intermediate saturation order check: (MAX-10) + 20_000 -> MAX, then MAX - 20_000.
        let pair: [(&[i16], i32); 2] = [(&rows[0], 128), (&rows[1], 128)];
        let pair_rev: [(&[i16], i32); 2] = [(&rows[1], 128), (&rows[0], 128)];
        let mut simd = vec![0i16; 32];
        let mut scalar = vec![0i16; 32];
        let mut rev = vec![0i16; 32];
        // SAFETY: runtime detection confirmed AVX2 above.
        unsafe { add_dense_fused_avx2(&mut simd, &base, &pair) };
        add_dense_fused_scalar(&mut scalar, &base, &pair);
        add_dense_fused_scalar(&mut rev, &base, &pair_rev);
        assert_eq!(simd, scalar, "pair");
        assert_eq!(simd[2], i16::MAX - 20_000);
        assert_eq!(simd[3], i16::MIN + 20_000);
        assert_ne!(simd[2], rev[2], "order must matter on positive saturation");
        assert_ne!(simd[3], rev[3], "order must matter on negative saturation");

        // All THREAT_INPUTS active simultaneously with varying v_q values.
        let qs = [480, 128, 32, 256, 14];
        let active: Vec<(&[i16], i32)> = rows
            .iter()
            .zip(qs)
            .map(|(row, v_q)| (row.as_slice(), v_q))
            .collect();
        simd.fill(0);
        scalar.fill(0);
        // SAFETY: runtime detection confirmed AVX2 above.
        unsafe { add_dense_fused_avx2(&mut simd, &base, &active) };
        add_dense_fused_scalar(&mut scalar, &base, &active);
        assert_eq!(simd, scalar, "all active");
    }
}
