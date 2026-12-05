//! Constants of the search that a tuner may move.
//!
//! Without the `tune` feature each one is a `const fn` that returns its value: the production
//! engine has no switches. With it (`cargo build --profile tune --features tune`) each is read
//! from an atomic that `setoption` writes, and `PARAMS` lists them.

#[cfg(feature = "tune")]
use std::sync::atomic::{AtomicI32, Ordering::Relaxed};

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
    /// From this depth on the null-move reduction is one ply deeper.
    null_move_deep_from_depth = 6, 3..=12, 1;
    /// Reverse futility pruning works up to this depth.
    rfp_up_to_depth = 6, 2..=10, 1;
    /// Reverse futility margin per ply left, in centipawns (60 lost its SPRT).
    rfp_margin_per_ply = 80, 40..=160, 8;
    /// Futility pruning works up to this depth.
    shallow_up_to_depth = 3, 1..=6, 1;
    /// Futility margin per ply left, in centipawns (it was 120).
    futility_margin_per_ply = 90, 40..=180, 8;
    /// Internal iterative reduction works from this depth on.
    iir_from_depth = 4, 2..=8, 1;
    /// Late move reductions start at this depth.
    lmr_from_depth = 3, 2..=6, 1;
    /// Late move reductions start at this position in the move order.
    lmr_from_index = 3, 1..=8, 1;
    /// Constant term of the late move reduction, in hundredths of a ply.
    lmr_base = 75, 0..=200, 10;
    /// Divisor of `ln(depth)·ln(index)` in the late move reduction, in hundredths.
    lmr_divisor = 225, 100..=400, 15;
    /// A quiet move with a history above this is reduced one ply less.
    lmr_history_threshold = 0, -2000..=2000, 200;
    /// Bound of the history scores: a bonus pushes a score less the closer it is to it.
    history_bound = 16384, 4096..=65536, 2048;
}

/// Set the parameter `name`, inside its range.
#[cfg(feature = "tune")]
pub fn set_param(name: &str, value: &str) -> Result<(), String> {
    let (index, param) = PARAMS
        .iter()
        .enumerate()
        .find(|(_, param)| param.name == name)
        .ok_or_else(|| format!("unknown option {name:?}"))?;
    let value: i32 = value
        .parse()
        .map_err(|_| format!("{name} needs a number"))?;
    VALUES[index].store(value.clamp(param.min, param.max), Relaxed);
    Ok(())
}
