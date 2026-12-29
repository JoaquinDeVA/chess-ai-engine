//! Rules of the game for the search: a position with the history that repetitions need.
//!
//! The terminal test: checkmate, stalemate, insufficient material, a hundred halfmoves without a
//! capture or pawn move, and a position that has occurred three times. A move that would reach a
//! third occurrence ends nothing by itself: it is optional, and the search values it as any other.
//! Legal moves are listed in the order shakmaty generates them; among moves of equal value the
//! search plays the first.

mod game_state;
mod move_id;
mod movegen;
mod noisy;
mod notation;
mod tactics;
mod zobrist;

// Phase 1 self-contained board core (switched over in Phase 2).
#[allow(dead_code)]
mod attacks;
#[allow(dead_code)]
mod fen;
#[allow(dead_code)]
mod gen;
#[allow(dead_code)]
mod mv;
#[cfg(test)]
mod oracle_tests;
#[allow(dead_code)]
mod position;
#[allow(dead_code)]
mod types;
#[allow(dead_code)]
mod zobrist_table;

pub(crate) use game_state::FIFTY_MOVE_HALFMOVES;
pub use game_state::{GameState, Outcome};
pub use move_id::{move_id, MoveId};
pub use movegen::legal_moves;
pub(crate) use movegen::{has_legal_move, legal_moves_into};
pub(crate) use noisy::{noisy_moves, quiet_moves};
pub(crate) use notation::{fen_of, parse_move};
pub use notation::{position_from_fen, uci_string, START_FEN};
pub(crate) use tactics::{gives_check, is_noisy, least_valuable_attacker, piece_value};
pub(crate) use zobrist::{zobrist, zobrist_after_move, Key};
