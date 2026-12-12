//! What a search measured and why the deepening ended.

use shakmaty::Move;

/// Why the deepening ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StopReason {
    MaxDepth,
    Budget,
    Truncated,
}

/// One iteration of the deepening: depth and nodes.
#[derive(Clone, Copy, Debug)]
pub struct IterationInfo {
    pub depth: usize,
    pub nodes: u64,
}

/// What the main thread knows when an iteration is completed, for whoever follows the search.
#[derive(Clone, Debug)]
pub struct Progress {
    pub depth: usize,
    /// Deepest ply reached during the iteration (including quiescence).
    pub seldepth: usize,
    /// Value of the root for the side to move (see `SearchResult::value`).
    pub value: i32,
    /// Nodes of the main thread so far, all iterations together.
    pub nodes: u64,
    /// Nodes of the main thread that the endgame tables answered.
    pub tablebase_hits: u64,
    /// Seconds on the clock of the search.
    pub seconds: f64,
    /// Permille of the table in use.
    pub hashfull: usize,
    pub pv: Vec<Move>,
}

/// What the search measured.
#[derive(Clone, Debug)]
pub struct Stats {
    pub nodes_visited: u64,
    pub completed_depth: usize,
    /// Value of the last completed iteration for the side to move (see `SearchResult::value`),
    /// `None` if no iteration was completed.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) value: Option<i32>,
    pub iterations: Vec<IterationInfo>,
    pub stop_reason: StopReason,
    /// Completed iterations in a row, before the last one, with the same best move.
    pub stable_iterations: usize,
    /// Factor the last completed iteration put on the soft limit.
    pub soft_scale: f64,
    /// Whether the vote of the helpers replaced the move of the main thread.
    pub outvoted: bool,
}
