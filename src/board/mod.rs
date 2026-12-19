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

pub(crate) use game_state::FIFTY_MOVE_HALFMOVES;
pub use game_state::{GameState, Outcome};
pub use move_id::{move_id, MoveId};
pub use movegen::legal_moves;
pub(crate) use movegen::{has_legal_move, legal_moves_into};
pub(crate) use noisy::{noisy_moves, quiet_moves};
pub(crate) use notation::{fen_of, parse_move, position_from_fen};
pub use notation::{uci_string, START_FEN};
pub(crate) use tactics::{gives_check, is_noisy, least_valuable_attacker, piece_value};
pub(crate) use zobrist::{zobrist, zobrist_after_move, Key};
