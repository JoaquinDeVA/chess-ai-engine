//! Alpha-beta search with iterative deepening.
//!
//! The values are integer scores of the side to move: the evaluation of the network in centipawns
//! of the logistic scale, within `±EVAL_LIMIT`, and a mate `n` plies away as `±(MATE - n)`, so
//! that quicker wins and slower losses are preferred; a draw is 0. The search keeps a lock-free
//! transposition table, killers and history between iterations and between the moves of a game, and
//! ends every branch at the horizon with a quiescence search over captures and promotions.

mod alpha_beta;
mod control;
mod deepening;
mod diagnostics;
mod memory;
mod options;
mod ordering;
mod params;
mod scores;
mod stats;
mod transposition_table;

pub use control::{Control, TimeLimits, MAX_DEPTH};
pub use deepening::iterative_deepening;
pub use diagnostics::SearchDiagnostics;
pub use memory::Memory;
pub use options::{Options, DEFAULT_HASH_MB};
#[cfg(feature = "tune")]
pub use params::{set_param, Param, PARAMS};
pub use scores::{MATE, MATE_BOUND, TB_BOUND, TB_WIN};
pub use stats::{IterationInfo, Progress, Stats, StopReason};

// What the tests reach through `use crate::search::*` besides the public interface.
#[cfg(test)]
use alpha_beta::{alpha_beta, SearchResult};
#[cfg(test)]
#[cfg(test)]
mod tests;
