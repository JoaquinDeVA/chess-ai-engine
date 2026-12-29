//! FEN and UCI text of positions and moves.

use shakmaty::fen::Fen;
use shakmaty::uci::UciMove;
use shakmaty::{CastlingMode, Chess, EnPassantMode, Move};

/// The FEN of the starting position.
pub const START_FEN: &str = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

/// Position of a FEN string.
#[allow(clippy::result_large_err)] // `shakmaty::PositionError` is large
pub fn position_from_fen(fen: &str) -> Result<Chess, String> {
    let parsed: Fen = fen
        .parse()
        .map_err(|e| format!("invalid FEN {fen:?}: {e}"))?;
    parsed
        .into_position(CastlingMode::Standard)
        .or_else(shakmaty::PositionError::ignore_too_much_material)
        .or_else(|e: shakmaty::PositionError<Chess>| e.ignore_impossible_check())
        .map_err(|e| format!("illegal position {fen:?}: {e}"))
}

/// The move with the given UCI string, if it is legal in `pos`.
pub(crate) fn parse_move(pos: &Chess, uci: &str) -> Result<Move, String> {
    let parsed: UciMove = uci
        .parse()
        .map_err(|e| format!("invalid UCI move {uci:?}: {e}"))?;
    parsed
        .to_move(pos)
        .map_err(|_| format!("illegal move {uci} in {}", fen_of(pos)))
}

/// FEN of a position.
pub(crate) fn fen_of(pos: &Chess) -> String {
    Fen::from_position(pos, EnPassantMode::Legal).to_string()
}

/// UCI string of a move (castling as the king's two-square move).
pub fn uci_string(m: &Move) -> String {
    UciMove::from_move(*m, CastlingMode::Standard).to_string()
}
