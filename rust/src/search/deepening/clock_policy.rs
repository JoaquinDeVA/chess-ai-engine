//! The clock policy of the deepening: how long the soft limit is stretched, and which iterations
//! are not worth starting.
//!
//! All the constants of the clock live here, as `const`: they are not in `params!` because the
//! tuner plays at fixed nodes and would not feel them.

use crate::search::control::Control;

/// Time of an iteration over the time of the one before it, rounded down (measured: median 2.4,
/// 46 % above 2.5, 23 % above 4).
const NEXT_ITERATION_COST: f64 = 3.5;
/// An iteration is not started either when it would end more than this many times past the scaled
/// soft limit: it would spend far more than the move was given (the cut it risks is the hard one).
const SOFT_OVERRUN: f64 = 4.0;
/// First completed depth whose best move scales the soft limit (the first ones are noise).
const SCALE_FROM_DEPTH: usize = 6;
/// Factor of the soft limit by the completed iterations in a row with the same best move: one that
/// has just changed gets more time, one that has held for four or more gets less.
const STABILITY_SCALE: [f64; 5] = [2.5, 1.2, 0.9, 0.8, 0.75];
/// Factor of the soft limit by the share `f` of the nodes spent under the best move:
/// `(NODE_SHARE_PIVOT - f) * NODE_SHARE_SCALE`, from 2.0 (f = 0) to 0.68 (f = 1).
const NODE_SHARE_PIVOT: f64 = 1.5;
/// Slope of that factor per unit of node share.
const NODE_SHARE_SCALE: f64 = 1.35;

/// Whether the deepening stops after completing `depth` in `seconds`: the soft limit, scaled by how
/// settled the best move is, has passed, or the next iteration is not worth starting. The caller
/// asks only from `control.min_depth` on, so the move always comes from a minimum of real search.
pub(super) fn budget_spent(
    control: &Control,
    depth: usize,
    stable_iterations: usize,
    best_share: f64,
    seconds: f64,
) -> bool {
    let clock = control.clock;
    let soft = control
        .limits
        .scaled_soft(soft_scale(depth, stable_iterations, best_share));
    clock() >= soft || !next_iteration_fits(clock(), seconds, control.limits.hard(), soft)
}

/// Factor of the soft limit after an iteration of `depth` whose best move has held `stable_iterations`
/// iterations in a row and took `share` of the nodes.
fn soft_scale(depth: usize, stable_iterations: usize, share: f64) -> f64 {
    if depth < SCALE_FROM_DEPTH {
        return 1.0;
    }
    STABILITY_SCALE[stable_iterations.min(STABILITY_SCALE.len() - 1)]
        * (NODE_SHARE_PIVOT - share)
        * NODE_SHARE_SCALE
}

/// Whether the next iteration is worth starting after one that took `last_seconds`, with `elapsed`
/// seconds spent since the start of the search. An iteration costs about `NEXT_ITERATION_COST` times
/// the last one: one that the hard limit would cut is not started (its work is thrown away), nor one
/// that would end `SOFT_OVERRUN` times past the (scaled) soft limit.
fn next_iteration_fits(elapsed: f64, last_seconds: f64, hard_limit: f64, soft: f64) -> bool {
    let predicted_end = elapsed + last_seconds * NEXT_ITERATION_COST;
    !(predicted_end >= hard_limit || predicted_end > soft * SOFT_OVERRUN)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_soft_limit_grows_for_a_new_move_and_shrinks_for_a_settled_one() {
        assert_eq!(soft_scale(SCALE_FROM_DEPTH - 1, 0, 0.0), 1.0);
        let fresh = soft_scale(SCALE_FROM_DEPTH, 0, 0.3);
        let settled = soft_scale(SCALE_FROM_DEPTH, 9, 0.9);
        assert!((fresh - 2.5 * 1.2 * 1.35).abs() < 1e-9, "{fresh}");
        assert!(settled < 0.65 && settled < fresh, "{settled}");
    }
}
