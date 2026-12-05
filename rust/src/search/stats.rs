//! What a search measured and why the deepening ended.

/// Why the deepening ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum StopReason {
    MaxDepth,
    Budget,
    Truncated,
}

impl StopReason {
    pub fn as_str(self) -> &'static str {
        match self {
            StopReason::MaxDepth => "max_depth",
            StopReason::Budget => "budget",
            StopReason::Truncated => "truncated",
        }
    }
}

/// One iteration of the deepening: depth, nodes and whether it was cut.
#[derive(Clone, Copy, Debug)]
pub struct IterationInfo {
    pub depth: usize,
    pub nodes: u64,
    pub truncated: bool,
}

/// What the search measured.
#[derive(Clone, Debug)]
pub struct Stats {
    pub nodes_visited: u64,
    /// Whether the search was cut before it had any move.
    pub truncated: bool,
    pub completed_depth: usize,
    /// Value of the last completed iteration for the side to move (see `SearchResult::value`),
    /// `None` if no iteration was completed.
    pub value: Option<i32>,
    pub iterations: Vec<IterationInfo>,
    pub stop_reason: StopReason,
}
