//! The clock policy of a search: how the time left is shared out among the moves, how long the soft
//! limit is stretched, and which iterations are not worth starting.
//!
//! Tunable clock parameters live in `search::params` (`tm_*`) and compile to constants without the
//! `tune` feature; only `MOVE_OVERHEAD` and `PONDER_SOFT_BONUS` remain fixed constants here.

use crate::search::control::{Control, TimeLimits};
use crate::search::params;

/// Seconds kept back on every move for the GUI and the pipes, so that the move arrives in time.
const MOVE_OVERHEAD: f64 = 0.05;
/// Factor of the soft limit with pondering on (0.5 of the base instead of 0.4): part of the search
/// runs on the opponent's time, so each move can spend more of its own.
const PONDER_SOFT_BONUS: f64 = 1.25;

impl TimeLimits {
    /// Soft and hard limits of one move, in seconds from its start, for a game clock with `time_left`
    /// seconds, an `increment` per move and, if the protocol says so, `moves_to_go` to the next
    /// time control. The base is the time left over the moves to go plus `tm_increment_share` of
    /// the increment, minus the overhead; the soft limit is `tm_soft_share` of the base and the
    /// hard one `tm_hard_mult` times the base, but never more than `tm_hard_max_frac` of the time
    /// left.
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
        let increment_share = f64::from(params::tm_increment_share()) / 100.0;
        let hard_mult = f64::from(params::tm_hard_mult()) / 100.0;
        let hard_max_frac = f64::from(params::tm_hard_max_frac()) / 100.0;
        let soft_share = f64::from(params::tm_soft_share()) / 1000.0;
        let base = (time_left / horizon + increment * increment_share - overhead).max(0.01);
        let hard = (base * hard_mult)
            .min(time_left * hard_max_frac)
            .min((time_left - overhead).max(0.01));
        TimeLimits::new((base * soft_share).min(hard), hard)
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

/// Moves the time left is spread over when `movestogo` does not say (or says more):
/// `tm_horizon_base - move_number`, never fewer than `tm_horizon_min`.
fn game_horizon(move_number: u32) -> f64 {
    (f64::from(params::tm_horizon_base()) - f64::from(move_number))
        .max(f64::from(params::tm_horizon_min()))
}

/// Whether the deepening stops after an iteration that took `seconds`: the soft limit, scaled by how
/// settled the best move is (`soft_scale`), has passed, or the next iteration is not worth starting. The caller
/// asks only from `MIN_DEPTH` on, so the move always comes from a minimum of real search.
pub(super) fn budget_spent(control: &Control, scale: f64, seconds: f64) -> bool {
    let elapsed = (control.clock)();
    let soft = control.limits.scaled_soft(scale);
    elapsed >= soft || !next_iteration_fits(elapsed, seconds, control.limits.hard(), soft)
}

/// Factor of the soft limit after an iteration of `depth` whose best move has held `stable_iterations`
/// iterations in a row and took `share` of the nodes.
pub(super) fn soft_scale(depth: usize, stable_iterations: usize, share: f64) -> f64 {
    if depth < params::tm_scale_from_depth() as usize {
        return 1.0;
    }
    let stability = match stable_iterations {
        0 => params::tm_stability_0(),
        1 => params::tm_stability_1(),
        2 => params::tm_stability_2(),
        3 => params::tm_stability_3(),
        _ => params::tm_stability_4(),
    };
    let stability = f64::from(stability) / 100.0;
    let pivot = f64::from(params::tm_node_share_pivot()) / 100.0;
    let scale = f64::from(params::tm_node_share_scale()) / 100.0;
    stability * (pivot - share) * scale
}

/// Whether the next iteration is worth starting after one that took `last_seconds`, with `elapsed`
/// seconds spent since the start of the search. An iteration costs about `tm_next_iteration_cost`
/// times the last one: one that the hard limit would cut is not started (its work is thrown away),
/// nor one that would end `tm_soft_overrun` times past the (scaled) soft limit.
fn next_iteration_fits(elapsed: f64, last_seconds: f64, hard_limit: f64, soft: f64) -> bool {
    let next_iteration_cost = f64::from(params::tm_next_iteration_cost()) / 100.0;
    let soft_overrun = f64::from(params::tm_soft_overrun()) / 100.0;
    let predicted_end = elapsed + last_seconds * next_iteration_cost;
    !(predicted_end >= hard_limit || predicted_end > soft * soft_overrun)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "tune")]
    static TUNE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn with_params_lock<T>(f: impl FnOnce() -> T) -> T {
        #[cfg(feature = "tune")]
        let _guard = TUNE_LOCK
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        f()
    }

    #[test]
    fn the_soft_limit_grows_for_a_new_move_and_shrinks_for_a_settled_one() {
        with_params_lock(|| {
            let from_depth = params::tm_scale_from_depth() as usize;
            assert_eq!(soft_scale(from_depth - 1, 0, 0.0), 1.0);
            let fresh = soft_scale(from_depth, 0, 0.3);
            let settled = soft_scale(from_depth, 9, 0.9);
            assert!((fresh - 2.51 * 1.24 * 1.36).abs() < 1e-9, "{fresh}");
            assert!(settled < 0.70 && settled < fresh, "{settled}");
        });
    }

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn spreads_time_and_counts_increment() {
        with_params_lock(|| {
            let limits = TimeLimits::for_clock(60.0, 1.0, None, 60);
            assert!(close(limits.soft(), 1.5059) && close(limits.hard(), 11.174));

            let limits = TimeLimits::for_clock(60.0, 1.0, None, 1);
            assert!(close(limits.soft(), 0.407 * (60.0 / 59.0 + 0.7)));

            let limits = TimeLimits::for_clock(2.0, 1.0, None, 60);
            assert!(close(limits.soft(), 0.407 * 0.8));
        });
    }

    #[test]
    fn pondering_games_get_a_longer_soft_limit() {
        with_params_lock(|| {
            let limits = TimeLimits::for_clock(60.0, 1.0, None, 60).with_ponder_bonus();
            assert!(close(limits.soft(), 1.882375) && close(limits.hard(), 11.174));
            let move_time = TimeLimits::new(f64::INFINITY, 5.0).with_ponder_bonus();
            assert!(move_time.soft().is_infinite() && close(move_time.hard(), 5.0));
        });
    }

    #[test]
    fn hard_limit_never_eats_the_clock() {
        with_params_lock(|| {
            for time_left in [0.02, 0.1, 1.0, 5.0] {
                let limits = TimeLimits::for_clock(time_left, 2.0, Some(1), 1);
                assert!(
                    limits.soft() <= limits.hard() && limits.hard() <= time_left * 0.4 + 0.01,
                    "{time_left}: {}",
                    limits.hard()
                );
            }
        });
    }

    #[cfg(feature = "tune")]
    struct RestoreParam {
        name: &'static str,
        default: i32,
    }

    #[cfg(feature = "tune")]
    impl Drop for RestoreParam {
        fn drop(&mut self) {
            let _ = params::set_param(self.name, &self.default.to_string());
        }
    }

    #[cfg(feature = "tune")]
    #[test]
    fn tune_exposes_all_tm_params_and_updates_clock_policy() {
        with_params_lock(|| {
            const EXPECTED_TM_PARAMS: &[&str] = &[
                "tm_next_iteration_cost",
                "tm_soft_share",
                "tm_soft_overrun",
                "tm_scale_from_depth",
                "tm_stability_0",
                "tm_stability_1",
                "tm_stability_2",
                "tm_stability_3",
                "tm_stability_4",
                "tm_node_share_pivot",
                "tm_node_share_scale",
                "tm_horizon_base",
                "tm_horizon_min",
                "tm_increment_share",
                "tm_hard_mult",
                "tm_hard_max_frac",
            ];

            let tm_names: Vec<&str> = params::PARAMS
                .iter()
                .map(|p| p.name)
                .filter(|name| name.starts_with("tm_"))
                .collect();
            assert_eq!(tm_names, EXPECTED_TM_PARAMS);

            let default_soft_share = params::PARAMS
                .iter()
                .find(|p| p.name == "tm_soft_share")
                .unwrap()
                .default;
            let before_limits = TimeLimits::for_clock(60.0, 1.0, None, 60);
            let _restore_soft = RestoreParam {
                name: "tm_soft_share",
                default: default_soft_share,
            };
            params::set_param("tm_soft_share", "800").unwrap();
            let after_limits = TimeLimits::for_clock(60.0, 1.0, None, 60);
            assert!(
                close(
                    after_limits.soft(),
                    before_limits.soft() * (800.0 / f64::from(default_soft_share))
                ),
                "before={}, after={}",
                before_limits.soft(),
                after_limits.soft()
            );
            drop(_restore_soft);

            let default_stability_0 = params::PARAMS
                .iter()
                .find(|p| p.name == "tm_stability_0")
                .unwrap()
                .default;
            let before_scale = soft_scale(6, 0, 0.3);
            let _restore_stability = RestoreParam {
                name: "tm_stability_0",
                default: default_stability_0,
            };
            params::set_param("tm_stability_0", "400").unwrap();
            let after_scale = soft_scale(6, 0, 0.3);
            assert!(
                close(
                    after_scale,
                    before_scale * (400.0 / f64::from(default_stability_0))
                ),
                "before={before_scale}, after={after_scale}"
            );
            drop(_restore_stability);
        });
    }
}
