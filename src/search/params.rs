//! Constants of the search that a tuner may move.
//!
//! Without the `tune` feature each one is a `const fn` that returns its value: the production
//! engine has no switches. With it (`cargo build --profile tune --features tune`) each is read
//! from an atomic that `setoption` writes, and `PARAMS` lists them.
//!
//! Only the constants that act in single-thread timed games are here — both the tree search and
//! the clock policy (`deepening/clock_policy.rs`). Fixed latency and ponder constants
//! (`MOVE_OVERHEAD`, `PONDER_SOFT_BONUS`) stay out, and so do `VOTE_MARGIN` and the skip tables
//! of `deepening/`, which act only with `Threads > 1` while the tuner plays with one.

#[cfg(feature = "tune")]
use std::sync::atomic::{AtomicI32, AtomicU8, Ordering::Relaxed};
use std::sync::LazyLock;

/// One tunable constant, as the tuner needs to know it.
#[cfg(feature = "tune")]
pub struct Param {
    pub name: &'static str,
    pub default: i32,
    pub min: i32,
    pub max: i32,
    /// Perturbation at the end of an SPSA run.
    pub step: i32,
}

macro_rules! params {
    ($($(#[$doc:meta])* $name:ident = $default:literal, $min:literal..=$max:literal, $step:literal;)*) => {
        $(
            $(#[$doc])*
            #[cfg(not(feature = "tune"))]
            pub(super) const fn $name() -> i32 {
                $default
            }

            $(#[$doc])*
            #[cfg(feature = "tune")]
            pub(super) fn $name() -> i32 {
                VALUES[Id::$name as usize].load(Relaxed)
            }
        )*

        #[cfg(feature = "tune")]
        #[allow(non_camel_case_types)]
        enum Id {
            $($name),*
        }

        #[cfg(feature = "tune")]
        static VALUES: [AtomicI32; [$($default),*].len()] = [$(AtomicI32::new($default)),*];

        #[cfg(feature = "tune")]
        pub const PARAMS: &[Param] = &[$(Param {
            name: stringify!($name),
            default: $default,
            min: $min,
            max: $max,
            step: $step,
        }),*];
    };
}

params! {
    /// The null move is tried from this depth on.
    null_move_from_depth = 3, 2..=6, 1;
    /// Plies the null-move search is reduced.
    null_move_reduction_base = 2, 1..=4, 1;
    /// From this depth on the null-move reduction is one ply deeper.
    null_move_deep_from_depth = 6, 3..=12, 1;
    /// Reverse futility pruning works up to this depth.
    rfp_up_to_depth = 6, 2..=10, 1;
    /// Reverse futility margin per ply left, in centipawns (rescaled from 52 on Elo scale).
    rfp_margin_per_ply = 81, 60..=250, 12;
    /// Futility pruning works up to this depth.
    shallow_up_to_depth = 5, 1..=6, 1;
    /// Futility margin per ply left, in centipawns (rescaled from 40 on Elo scale).
    futility_margin_per_ply = 63, 40..=280, 12;
    /// Internal iterative reduction works from this depth on.
    iir_from_depth = 4, 2..=8, 1;
    /// Late move reductions start at this depth.
    lmr_from_depth = 2, 2..=6, 1;
    /// Late move reductions start at this position in the move order.
    lmr_from_index = 3, 1..=8, 1;
    /// Constant term of the late move reduction, in hundredths of a ply.
    lmr_base = 90, 0..=200, 10;
    /// Divisor of `ln(depth)·ln(index)` in the late move reduction, in hundredths.
    lmr_divisor = 223, 100..=400, 15;
    /// A quiet move with a history above this is reduced one ply less.
    lmr_history_threshold = 175, -2000..=2000, 200;
    /// Bound of the history scores: a bonus pushes a score less the closer it is to it.
    history_bound = 16384, 4096..=65536, 2048;
    /// Predicted time of the next iteration over the last one, in hundredths.
    tm_next_iteration_cost = 350, 150..=600, 25;
    /// Share of the base time budget used as the soft limit, in thousandths.
    tm_soft_share = 400, 150..=800, 30;
    /// Maximum predicted end time over the scaled soft limit to start another iteration, in hundredths.
    tm_soft_overrun = 400, 150..=800, 30;
    /// First completed depth whose best move scales the soft limit, in plies.
    tm_scale_from_depth = 6, 3..=10, 1;
    /// Soft-limit factor when the best move just changed (0 stable iterations), in hundredths.
    tm_stability_0 = 250, 100..=400, 20;
    /// Soft-limit factor after 1 consecutive iteration with the same best move, in hundredths.
    tm_stability_1 = 120, 60..=250, 15;
    /// Soft-limit factor after 2 consecutive iterations with the same best move, in hundredths.
    tm_stability_2 = 90, 50..=180, 10;
    /// Soft-limit factor after 3 consecutive iterations with the same best move, in hundredths.
    tm_stability_3 = 80, 40..=150, 10;
    /// Soft-limit factor after 4 or more consecutive iterations with the same best move, in hundredths.
    tm_stability_4 = 75, 40..=140, 10;
    /// Pivot of the best-move node-share factor `(pivot - share) * scale`, in hundredths (`>= 105` keeps `pivot - share > 0`).
    tm_node_share_pivot = 150, 105..=250, 12;
    /// Slope of the best-move node-share factor per unit of node share, in hundredths.
    tm_node_share_scale = 135, 50..=250, 15;
    /// Base horizon used to spread the remaining clock when `movestogo` is absent, in moves.
    tm_horizon_base = 60, 35..=90, 4;
    /// Minimum horizon used to spread the remaining clock, in moves.
    tm_horizon_min = 20, 10..=40, 2;
    /// Share of the per-move increment added to the base time budget, in hundredths.
    tm_increment_share = 75, 30..=100, 6;
    /// Multiple of the base time budget used as the hard limit, in hundredths.
    tm_hard_mult = 300, 150..=600, 25;
    /// Maximum fraction of the remaining clock allowed for the hard limit, in hundredths.
    tm_hard_max_frac = 40, 20..=70, 5;
}

/// Depths and move indices whose late move reduction is looked up instead of computed.
const LMR_DEPTHS: usize = 64;
const LMR_INDICES: usize = 256;

/// `lmr_base + ln(depth)·ln(index) / lmr_divisor`, truncated (0 where a logarithm has no value).
fn raw_lmr(depth: i32, index: usize) -> i32 {
    let base = f64::from(lmr_base()) / 100.0;
    let divisor = f64::from(lmr_divisor()) / 100.0;
    (base + f64::from(depth).ln() * (index as f64).ln() / divisor) as i32
}

#[cfg(not(feature = "tune"))]
type LmrCell = u8;
/// With `tune` the cells are atomic: `set_param` rewrites them while searches read without a lock.
#[cfg(feature = "tune")]
type LmrCell = AtomicU8;

static LMR_TABLE: LazyLock<[[LmrCell; LMR_INDICES]; LMR_DEPTHS]> = LazyLock::new(|| {
    std::array::from_fn(|depth| {
        std::array::from_fn(|index| LmrCell::from(raw_lmr(depth as i32, index) as u8))
    })
});

#[cfg(not(feature = "tune"))]
fn plies(cell: &LmrCell) -> i32 {
    i32::from(*cell)
}

#[cfg(feature = "tune")]
fn plies(cell: &LmrCell) -> i32 {
    i32::from(cell.load(Relaxed))
}

/// The late move reduction of a move at `index` in the order with `depth` plies left, before the
/// history and the clamp of `late_move_reduction`.
pub(super) fn lmr(depth: i32, index: usize) -> i32 {
    usize::try_from(depth)
        .ok()
        .and_then(|depth| LMR_TABLE.get(depth))
        .and_then(|row| row.get(index))
        .map_or_else(|| raw_lmr(depth, index), plies)
}

/// Set the parameter `name`, inside its range.
#[cfg(feature = "tune")]
pub fn set_param(name: &str, value: &str) -> Result<(), String> {
    let (index, param) = PARAMS
        .iter()
        .enumerate()
        .find(|(_, param)| param.name.eq_ignore_ascii_case(name))
        .ok_or_else(|| format!("unknown option {name:?}"))?;
    let value: i32 = value
        .parse()
        .map_err(|_| format!("{name} needs a number"))?;
    VALUES[index].store(value.clamp(param.min, param.max), Relaxed);
    if param.name.starts_with("lmr_") {
        for (depth, row) in LMR_TABLE.iter().enumerate() {
            for (index, cell) in row.iter().enumerate() {
                cell.store(raw_lmr(depth as i32, index) as u8, Relaxed);
            }
        }
    }
    Ok(())
}

#[cfg(all(test, feature = "tune"))]
mod tests {
    use super::*;

    /// Puts `lmr_base` back when it goes out of scope, also if the test fails.
    struct Restore(i32);

    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = set_param("lmr_base", &self.0.to_string());
        }
    }

    #[test]
    fn set_param_rebuilds_the_table_whatever_the_case_of_the_name() {
        let _restore = Restore(lmr_base());
        // Both logarithms are 0 at (1, 1): only the base is left.
        set_param("LMR_Base", "200").unwrap();
        assert_eq!(lmr(1, 1), 2);
        set_param("LMR_Base", "0").unwrap();
        assert_eq!(lmr(1, 1), 0);
    }
}
