//! Settings of a search that shape its tree (the limits are in `control`), and defaults.

use crate::board::MoveId;

/// Megabytes of the transposition table by default (the `Hash` option of the protocol).
pub const DEFAULT_HASH_MB: usize = 64;
/// Plies of quiescence search by default.
const DEFAULT_QUIESCENCE_PLIES: u32 = 4;

/// The shape of the tree of a search.
#[derive(Clone, Debug)]
pub struct Options {
    pub(crate) quiescence_plies: u32,
    /// Ids (`board::MoveId`) of the only moves the root may play (`None`: all of them). The endgame
    /// tables use it to leave out the moves that throw the result away.
    pub(crate) root_moves: Option<Vec<MoveId>>,
    /// Whether inner nodes probe the endgame tables. Disabled when the root itself is already
    /// filtered by the tables so the search distinguishes material and mates instead of cutting
    /// on flat `TB_WIN` scores.
    pub(crate) probe_tablebase: bool,
}

impl Options {
    /// Restricts the root to `moves` (`None`: all of them).
    pub fn with_root_moves(mut self, moves: Option<Vec<MoveId>>) -> Self {
        self.root_moves = moves;
        self
    }

    /// Enables or disables inner-node tablebase probing for this search.
    pub fn with_tablebase_probe(mut self, probe: bool) -> Self {
        self.probe_tablebase = probe;
        self
    }
}

impl Default for Options {
    fn default() -> Options {
        Options {
            quiescence_plies: DEFAULT_QUIESCENCE_PLIES,
            root_moves: None,
            probe_tablebase: true,
        }
    }
}
