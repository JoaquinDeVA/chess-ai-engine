//! The limits and switches of one running search: depths, nodes, time, threads and the stop flag.

use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use super::stats::Progress;

/// Seconds on the clock of the search.
pub type Clock<'a> = &'a (dyn Fn() -> f64 + Sync);

/// Soft and hard time limits, in seconds on the clock of the search (infinite: none). They can
/// change while the search runs: a pondering one gets its budget on `ponderhit`.
pub struct TimeLimits {
    soft: AtomicU64,
    hard: AtomicU64,
    /// Second at which the budget began: only what comes after it is scaled.
    budget_start: AtomicU64,
    /// Factor of the soft limit after the last completed iteration.
    scale: AtomicU64,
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
            scale: AtomicU64::new(1.0_f64.to_bits()),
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

    pub(crate) fn scale(&self) -> f64 {
        load(&self.scale)
    }

    pub(crate) fn set_scale(&self, scale: f64) {
        store(&self.scale, scale);
    }

    /// The soft limit with its budget (what comes after its start) scaled by `scale`.
    pub(crate) fn scaled_soft(&self, scale: f64) -> f64 {
        let soft = self.soft();
        let start = load(&self.budget_start);
        start + (soft - start) * scale
    }
}

/// Iterations that are always completed before the soft time limit may stop the deepening: the first,
/// so that there is always an answer; after it the clock decides.
pub(super) const MIN_DEPTH: usize = 1;
/// Technical cap of the iterations; the clock stops the deepening long before in a real game.
pub const MAX_DEPTH: usize = 30;

/// What steers one search from outside: its limits (depths, nodes, time), how many threads search,
/// its clock and the switch that cuts it.
#[derive(Clone, Copy)]
pub struct Control<'a> {
    /// Time limits.
    pub(crate) limits: &'a TimeLimits,
    pub(crate) clock: Clock<'a>,
    pub(crate) stop: Option<&'a AtomicBool>,
    /// Deepest iteration of the deepening.
    pub(crate) max_depth: usize,
    /// Nodes the move may visit, all iterations together (`None`: no limit): the iteration that
    /// reaches it is cut. With one thread a fixed-node search is deterministic whatever the
    /// machine. With more, the limit counts the main thread's nodes: each helper stops at the first
    /// of its iterations that reaches the limit on its own, and its nodes come on top. A direct
    /// `alpha_beta` call counts only its own nodes.
    pub(crate) node_limit: Option<u64>,
    /// Threads that search, the main one included (at least 1).
    pub(crate) threads: usize,
    /// Called by the main thread after each completed iteration (`None`: nobody listens).
    pub(crate) report: Option<&'a (dyn Fn(&Progress) + Sync)>,
}

impl<'a> Control<'a> {
    /// A search of one thread with no stop switch, up to `MAX_DEPTH` and with no node limit.
    pub fn new(limits: &'a TimeLimits, clock: Clock<'a>) -> Control<'a> {
        Control {
            limits,
            clock,
            stop: None,
            max_depth: MAX_DEPTH,
            node_limit: None,
            threads: 1,
            report: None,
        }
    }

    /// The switch that cuts the search when set.
    pub fn with_stop(mut self, stop: &'a AtomicBool) -> Self {
        self.stop = Some(stop);
        self
    }

    pub fn with_max_depth(mut self, max_depth: usize) -> Self {
        self.max_depth = max_depth;
        self
    }

    pub fn with_node_limit(mut self, limit: Option<u64>) -> Self {
        self.node_limit = limit;
        self
    }

    pub fn with_threads(mut self, threads: usize) -> Self {
        self.threads = threads.max(1);
        self
    }

    pub fn with_report(mut self, report: &'a (dyn Fn(&Progress) + Sync)) -> Self {
        self.report = Some(report);
        self
    }
}
