//! Self-contained rules and board layer for standard chess.
//!
//! Covers board primitives, attack tables (BMI2 PEXT with portable magic bitboard fallback),
//! compact 16-bit moves, compile-time Zobrist hashing, in-place make/unmake `Position`, unified
//! strictly-legal move generation, standard FEN/UCI notation, game history for repetitions and the
//! fifty-move rule, and shared tactical helpers.

mod attacks;
mod game_state;
mod movegen;
mod mv;
mod notation;
mod position;
mod tactics;
mod types;
mod zobrist;

pub use attacks::{
    aligned, between, bishop_attacks, bishop_rays, king_attacks, knight_attacks, line,
    pawn_attacks, queen_attacks, rook_attacks, rook_rays,
};
pub(crate) use game_state::FIFTY_MOVE_HALFMOVES;
pub use game_state::{GameState, Outcome};
#[cfg(test)]
pub(crate) use movegen::has_legal_move;
pub use movegen::legal_moves;
pub(crate) use movegen::{legal_moves_into, noisy_moves, noisy_moves_pinned, quiet_moves_pinned};
pub use mv::{Move, MoveList, MAX_MOVES};
pub use notation::{fen_key_of, fen_of, parse_move, position_from_fen, uci_string, START_FEN};
pub use position::{Position, UndoInfo};
pub(crate) use tactics::{gives_check, is_noisy, least_valuable_attacker, piece_value};
pub use types::{Bitboard, CastlingRights, CastlingSide, Color, File, Piece, Rank, Role, Square};
pub(crate) use zobrist::Key;
