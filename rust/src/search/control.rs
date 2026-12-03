//! The time limits and switches of one running search.

use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

/// Seconds on the clock of the search.
pub type Clock<'a> = &'a (dyn Fn() -> f64 + Sync);

/// Soft and hard time limits, in seconds on the clock of the search (infinite: none). They can
/// change while the search runs: a pondering one gets its budget on `ponderhit`.
pub struct TimeLimits {
    soft: AtomicU64,
    hard: AtomicU64,
    /// Second at which the budget began: only what comes after it is scaled.
    budget_start: AtomicU64,
}

fn load(bits: &AtomicU64) -> f64 {
    f64::from_bits(bits.load(Ordering::Acquire))
}

fn store(bits: &AtomicU64, seconds: f64) {
    bits.store(seconds.to_bits(), Ordering::Release);
}

impl TimeLimits {
    pub fn new(soft: f64, hard: f64) -> TimeLimits {
        TimeLimits {
            soft: AtomicU64::new(soft.to_bits()),
            hard: AtomicU64::new(hard.to_bits()),
            budget_start: AtomicU64::new(0.0_f64.to_bits()),
        }
    }

    /// Gives a running search `soft` and `hard` seconds counted from second `now`.
    pub fn start_budget(&self, now: f64, soft: f64, hard: f64) {
        // The start goes first: whoever sees the new soft limit also sees it.
        store(&self.budget_start, now);
        store(&self.soft, now + soft);
        store(&self.hard, now + hard);
    }

    pub fn soft(&self) -> f64 {
        load(&self.soft)
    }

    pub fn hard(&self) -> f64 {
        load(&self.hard)
    }

    /// The soft limit with its budget (what comes after its start) scaled by `scale`.
    pub fn scaled_soft(&self, scale: f64) -> f64 {
        let soft = self.soft();
        let start = load(&self.budget_start);
        start + (soft - start) * scale
    }
}

/// What steers one search from outside: its limits, its clock and the switch that cuts it.
#[derive(Clone, Copy)]
pub struct Control<'a> {
    pub limits: &'a TimeLimits,
    pub clock: Clock<'a>,
    pub stop: Option<&'a AtomicBool>,
    /// Depth the main thread is searching, for the helpers of Lazy SMP.
    pub(crate) main_depth: Option<&'a AtomicUsize>,
    /// How far a helper rotates the moves of the root (0: the main thread).
    pub(crate) rotation: usize,
}

impl<'a> Control<'a> {
    /// A search of one thread with no stop switch.
    pub fn new(limits: &'a TimeLimits, clock: Clock<'a>) -> Control<'a> {
        Control {
            limits,
            clock,
            stop: None,
            main_depth: None,
            rotation: 0,
        }
    }
}
