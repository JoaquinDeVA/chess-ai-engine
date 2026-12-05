//! Techniques that search less deep: late move reductions, internal iterative reduction and the
//! reduction of the null move.

#[cfg(not(feature = "tune"))]
use std::sync::LazyLock;

use crate::search::params;

/// Depths and move indices whose reduction is looked up instead of computed.
#[cfg(not(feature = "tune"))]
const LMR_DEPTHS: usize = 64;
#[cfg(not(feature = "tune"))]
const LMR_INDICES: usize = 256;

#[cfg(not(feature = "tune"))]
static LMR_TABLE: LazyLock<[[u8; LMR_INDICES]; LMR_DEPTHS]> = LazyLock::new(|| {
    std::array::from_fn(|depth| {
        std::array::from_fn(|index| raw_reduction(depth as i32, index) as u8)
    })
});

/// `lmr_base + ln(depth)·ln(index) / lmr_divisor`, truncated (0 where a logarithm has no value).
fn raw_reduction(depth: i32, index: usize) -> i32 {
    let base = f64::from(params::lmr_base()) / 100.0;
    let divisor = f64::from(params::lmr_divisor()) / 100.0;
    (base + f64::from(depth).ln() * (index as f64).ln() / divisor) as i32
}

#[cfg(not(feature = "tune"))]
fn tabled_reduction(depth: i32, index: usize) -> i32 {
    LMR_TABLE
        .get(depth as usize)
        .and_then(|row| row.get(index))
        .map_or_else(|| raw_reduction(depth, index), |&plies| i32::from(plies))
}

/// The tuner moves the constants while the engine runs, so no table holds them.
#[cfg(feature = "tune")]
fn tabled_reduction(depth: i32, index: usize) -> i32 {
    raw_reduction(depth, index)
}

/// Plies a late quiet move is searched less: `0.75 + ln(depth)·ln(index) / 2.25`, one less when
/// the history says the move has cut before, and never so many that the search falls below one ply.
pub(super) fn late_move_reduction(
    depth_remaining: i32,
    index: usize,
    favorable_history: bool,
) -> i32 {
    if depth_remaining < params::lmr_from_depth() || index < params::lmr_from_index() as usize {
        return 0;
    }
    let steps = tabled_reduction(depth_remaining, index) - i32::from(favorable_history);
    steps.clamp(0, depth_remaining - 2)
}

/// Plies the null-move search is reduced: 2, or 3 from `null_move_deep_from_depth`.
pub(super) fn null_move_reduction(depth_remaining: i32) -> i32 {
    if depth_remaining >= params::null_move_deep_from_depth() {
        3
    } else {
        2
    }
}

/// Internal iterative reduction: with no table move the order is poor, so search one ply
/// less; the next iteration, with the move stored, goes deeper.
pub(super) fn internal_iterative_reduction(
    depth_remaining: i32,
    ply: i32,
    table_move: Option<u32>,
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
    fn the_null_move_reduction_deepens_from_depth_six() {
        assert_eq!(null_move_reduction(3), 2);
        assert_eq!(null_move_reduction(5), 2);
        assert_eq!(null_move_reduction(6), 3);
        assert_eq!(null_move_reduction(12), 3);
    }
}
