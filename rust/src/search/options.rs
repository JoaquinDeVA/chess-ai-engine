//! Settings of a search that shape its tree (the limits are in `control`), and defaults.

/// Megabytes of the transposition table by default (the `Hash` option of the protocol).
pub const DEFAULT_HASH_MB: usize = 64;
/// Plies of quiescence search by default.
const DEFAULT_QUIESCENCE_PLIES: u32 = 4;

/// The shape of the tree of a search.
#[derive(Clone, Debug)]
pub struct Options {
    pub quiescence_plies: u32,
    /// Ids (`board::move_id`) of the only moves the root may play (`None`: all of them). The endgame
    /// tables use it to leave out the moves that throw the result away.
    pub root_moves: Option<Vec<u32>>,
}

impl Default for Options {
    fn default() -> Options {
        Options {
            quiescence_plies: DEFAULT_QUIESCENCE_PLIES,
            root_moves: None,
        }
    }
}
