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
    /// Ids (`board::MoveId`) of the only moves the root may play (`None`: all of them), as
    /// `go searchmoves` asks.
    pub(crate) root_moves: Option<Vec<MoveId>>,
    /// Draw penalty in centipawns for the side to move at the root (positive avoids draws,
    /// negative seeks them; strictly zero-sum across plies).
    pub(crate) contempt: i32,
}

impl Options {
    /// Restricts the root to `moves` (`None`: all of them).
    pub fn with_root_moves(mut self, moves: Option<Vec<MoveId>>) -> Self {
        self.root_moves = moves;
        self
    }

    /// Sets the root-side draw penalty in centipawns.
    pub fn with_contempt(mut self, contempt: i32) -> Self {
        self.contempt = contempt;
        self
    }
}

impl Default for Options {
    fn default() -> Options {
        Options {
            quiescence_plies: DEFAULT_QUIESCENCE_PLIES,
            root_moves: None,
            contempt: 0,
        }
    }
}
