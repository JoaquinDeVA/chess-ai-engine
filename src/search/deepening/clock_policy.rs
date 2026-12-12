//! The clock policy of a search: how the time left is shared out among the moves, how long the soft
//! limit is stretched, and which iterations are not worth starting.
//!
//! All the constants of the clock live here, as `const`: they are not in `params!` because the
//! tuner plays at fixed nodes and would not feel them.

use crate::search::control::{Control, TimeLimits};

/// Time of an iteration over the time of the one before it, rounded down (measured: median 2.4,
/// 46 % above 2.5, 23 % above 4).
const NEXT_ITERATION_COST: f64 = 3.5;
/// Seconds kept back on every move for the GUI and the pipes, so that the move arrives in time.
const MOVE_OVERHEAD: f64 = 0.05;
/// Share of the base that is the soft limit. The deepening scales it (`soft_scale`: stability and
/// node share, 2.0 on average from `SCALE_FROM_DEPTH`), so the moves end up using about 0.8 of the
/// base.
const SOFT_SHARE: f64 = 0.4;
/// Factor of the soft limit with pondering on (0.5 of the base instead of 0.4): part of the search
/// runs on the opponent's time, so each move can spend more of its own.
const PONDER_SOFT_BONUS: f64 = 1.25;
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

impl TimeLimits {
    /// Soft and hard limits of one move, in seconds from its start, for a game clock with `time_left`
    /// seconds, an `increment` per move and, if the protocol says so, `moves_to_go` to the next
    /// time control. The base is the time left over the moves to go plus three quarters of the
    /// increment, minus the overhead; the soft limit is `SOFT_SHARE` of the base and the hard one
    /// three times the base, but never more than 40 % of the time left.
    pub fn for_clock(
        time_left: f64,
        increment: f64,
        moves_to_go: Option<u32>,
        move_number: u32,
    ) -> TimeLimits {
        Self::for_clock_with_overhead(
            time_left,
            increment,
            moves_to_go,
            move_number,
            MOVE_OVERHEAD,
        )
    }

    /// Like [`TimeLimits::for_clock`], using a caller-supplied `overhead` (in seconds) kept back
    /// for GUI and pipe latency (`Move Overhead` UCI option).
    pub fn for_clock_with_overhead(
        time_left: f64,
        increment: f64,
        moves_to_go: Option<u32>,
        move_number: u32,
        overhead: f64,
    ) -> TimeLimits {
        let horizon = moves_to_go.map_or(game_horizon(move_number), |n| {
            f64::from(n.max(1)).min(game_horizon(move_number))
        });
        let base = (time_left / horizon + increment * 0.75 - overhead).max(0.01);
        let hard = (base * 3.0)
            .min(time_left * 0.4)
            .min((time_left - overhead).max(0.01));
        TimeLimits::new((base * SOFT_SHARE).min(hard), hard)
    }

    /// These limits in a game with pondering on: a longer soft limit, never past the hard one. A
    /// search with no soft limit (`movetime`) keeps none.
    pub fn with_ponder_bonus(self) -> TimeLimits {
        let (soft, hard) = (self.soft(), self.hard());
        if !soft.is_finite() {
            return self;
        }
        TimeLimits::new((soft * PONDER_SOFT_BONUS).min(hard), hard)
    }

    /// Gives a pondering search its `soft` and `hard` budget on `ponderhit`, after `pondered`
    /// seconds, and says whether it has to stop at once. A ponder shorter than `soft` does not
    /// count: the whole budget starts now. A longer one counts as part of the move: the search
    /// stops if it has already taken the soft limit as the last iteration scaled it, and otherwise
    /// goes on until it does. The hard limit always runs from now.
    pub fn ponder_hit(&self, pondered: f64, soft: f64, hard: f64) -> bool {
        if pondered < soft {
            self.start_budget(pondered, soft, hard);
            return false;
        }
        self.start_budget(0.0, soft, pondered + hard);
        pondered >= self.scaled_soft(self.scale())
    }
}

/// Moves the time left is spread over when `movestogo` does not say (or says more): 59 on the first
/// move, one fewer every move, never fewer than 20.
fn game_horizon(move_number: u32) -> f64 {
    (60.0 - f64::from(move_number)).max(20.0)
}

/// Whether the deepening stops after an iteration that took `seconds`: the soft limit, scaled by how
/// settled the best move is (`soft_scale`), has passed, or the next iteration is not worth starting. The caller
/// asks only from `MIN_DEPTH` on, so the move always comes from a minimum of real search.
pub(super) fn budget_spent(control: &Control, scale: f64, seconds: f64) -> bool {
    let clock = control.clock;
    let soft = control.limits.scaled_soft(scale);
    clock() >= soft || !next_iteration_fits(clock(), seconds, control.limits.hard(), soft)
}

/// Factor of the soft limit after an iteration of `depth` whose best move has held `stable_iterations`
/// iterations in a row and took `share` of the nodes.
pub(super) fn soft_scale(depth: usize, stable_iterations: usize, share: f64) -> f64 {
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

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn spreads_time_and_counts_increment() {
        let limits = TimeLimits::for_clock(60.0, 1.0, None, 60);
        assert!(close(limits.soft(), 1.48) && close(limits.hard(), 11.1));

        let limits = TimeLimits::for_clock(60.0, 1.0, None, 1);
        assert!(close(limits.soft(), 0.4 * (60.0 / 59.0 + 0.7)));

        let limits = TimeLimits::for_clock(2.0, 1.0, None, 60);
        assert!(close(limits.soft(), 0.4 * 0.8));
    }

    #[test]
    fn pondering_games_get_a_longer_soft_limit() {
        let limits = TimeLimits::for_clock(60.0, 1.0, None, 60).with_ponder_bonus();
        assert!(close(limits.soft(), 1.85) && close(limits.hard(), 11.1));
        let move_time = TimeLimits::new(f64::INFINITY, 5.0).with_ponder_bonus();
        assert!(move_time.soft().is_infinite() && close(move_time.hard(), 5.0));
    }

    #[test]
    fn hard_limit_never_eats_the_clock() {
        for time_left in [0.02, 0.1, 1.0, 5.0] {
            let limits = TimeLimits::for_clock(time_left, 2.0, Some(1), 1);
            assert!(
                limits.soft() <= limits.hard() && limits.hard() <= time_left * 0.4 + 0.01,
                "{time_left}: {}",
                limits.hard()
            );
        }
    }
}
