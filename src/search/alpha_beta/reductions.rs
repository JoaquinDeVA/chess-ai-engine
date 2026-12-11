//! Techniques that search less deep: late move reductions, internal iterative reduction and the
//! reduction of the null move.

use crate::board::MoveId;
use crate::search::params;

/// Plies a late quiet move is searched less: `lmr_base + ln(depth)·ln(index) / lmr_divisor` (see
/// `search/params.rs`), one less when the history says the move has cut before, and never so many
/// that the search falls below one ply.
pub(super) fn late_move_reduction(
    depth_remaining: i32,
    index: usize,
    favorable_history: bool,
) -> i32 {
    if depth_remaining < 2
        || depth_remaining < params::lmr_from_depth()
        || index < params::lmr_from_index() as usize
    {
        return 0;
    }
    let steps = params::lmr(depth_remaining, index) - i32::from(favorable_history);
    steps.clamp(0, depth_remaining - 2)
}

/// Plies the null-move search is reduced: `null_move_reduction_base` (2), one more from
/// `null_move_deep_from_depth`.
pub(super) fn null_move_reduction(depth_remaining: i32) -> i32 {
    params::null_move_reduction_base()
        + i32::from(depth_remaining >= params::null_move_deep_from_depth())
}

/// Internal iterative reduction: with no table move the order is poor, so search one ply
/// less; the next iteration, with the move stored, goes deeper.
pub(super) fn internal_iterative_reduction(
    depth_remaining: i32,
    ply: i32,
    table_move: Option<MoveId>,
) -> i32 {
    if table_move.is_none() && ply > 0 && depth_remaining >= params::iir_from_depth() {
        depth_remaining - 1
    } else {
        depth_remaining
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn late_move_reductions_follow_the_depth_and_the_position_in_the_order() {
        assert_eq!(
            late_move_reduction(3, 2, false),
            0,
            "too early in the order"
        );
        assert_eq!(late_move_reduction(2, 9, false), 0, "too shallow");
        assert_eq!(late_move_reduction(3, 3, false), 1);
        assert_eq!(late_move_reduction(6, 10, false), 2);
        assert_eq!(
            late_move_reduction(6, 10, true),
            1,
            "favorable history: one ply less"
        );
        assert_eq!(
            late_move_reduction(3, 100, false),
            1,
            "never below one ply of search"
        );
    }

    #[test]
    fn late_move_reductions_never_panic_below_two_plies() {
        for depth in [-1, 0, 1] {
            assert_eq!(late_move_reduction(depth, 100, false), 0);
            assert_eq!(late_move_reduction(depth, 100, true), 0);
        }
    }

    #[test]
    fn the_null_move_reduction_deepens_from_depth_six() {
        let base = params::null_move_reduction_base();
        assert_eq!(null_move_reduction(3), base);
        assert_eq!(null_move_reduction(5), base);
        assert_eq!(null_move_reduction(6), base + 1);
        assert_eq!(null_move_reduction(12), base + 1);
    }
}
