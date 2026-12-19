//! Zobrist keys of positions, computed from scratch or following a move.

use shakmaty::attacks::pawn_attacks;
use shakmaty::zobrist::{Zobrist64, ZobristValue};
use shakmaty::{
    Bitboard, CastlingSide, Chess, Color, EnPassantMode, Move, Position, Rank, Role, Square,
};

/// Key of a position in the transposition table: its Zobrist hash (placement, side to move,
/// castling rights, legal en passant square). The move counters are not part of it, so the same
/// position reached by two move orders shares its entry; the search guards the fifty-move clock.
pub(crate) type Key = u64;

/// Zobrist hash of the position (no counters), counting an en passant square only if it is legal.
pub(crate) fn zobrist(pos: &Chess) -> Key {
    pos.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0
}

/// Zobrist hash of the position after the legal move `m`, from the hash `current` of `pos`: the
/// terms the move changes are toggled. The board is only copied after a double pawn push next to
/// an enemy pawn, to ask whether capturing en passant is legal.
#[cfg(test)]
pub(crate) fn zobrist_after(pos: &Chess, current: Key, m: &Move) -> Key {
    zobrist_after_move(pos, current, m).0
}

/// Like [`zobrist_after`], also returning whether `pos` had a legal en passant square and the
/// already-played child position if a double pawn push forced cloning it.
pub(crate) fn zobrist_after_move(
    pos: &Chess,
    current: Key,
    m: &Move,
) -> (Key, bool, Option<Chess>) {
    let turn = pos.turn();
    let piece = |square, role: Role, color| Zobrist64::zobrist_for_piece(square, role.of(color)).0;
    let mut key = current ^ Zobrist64::zobrist_for_white_turn().0;
    let ep = pos.legal_ep_square();
    let had_legal_ep = ep.is_some();
    if let Some(square) = ep {
        key ^= Zobrist64::zobrist_for_en_passant_file(square.file()).0;
    }
    let mut preplayed = None;
    // The squares whose castling rook loses its right, and whether the king moves.
    let (touched, king_moves) = match *m {
        Move::Normal {
            role,
            from,
            capture,
            to,
            promotion,
        } => {
            key ^= piece(from, role, turn) ^ piece(to, promotion.unwrap_or(role), turn);
            if let Some(capture) = capture {
                key ^= piece(to, capture, !turn);
            }
            if role == Role::Pawn && Square::abs_diff(from, to) == 16 {
                let skipped = Square::from_coords(
                    from.file(),
                    Rank::new((from.rank() as u32 + to.rank() as u32) / 2),
                );
                let board = pos.board();
                if (pawn_attacks(turn, skipped) & board.pawns() & board.by_color(!turn)).any() {
                    let mut child = pos.clone();
                    child.play_unchecked(*m);
                    if let Some(square) = child.legal_ep_square() {
                        key ^= Zobrist64::zobrist_for_en_passant_file(square.file()).0;
                    }
                    preplayed = Some(child);
                }
            }
            (
                Bitboard::from(from) | Bitboard::from(to),
                role == Role::King,
            )
        }
        Move::EnPassant { from, to } => {
            let captured = Square::from_coords(to.file(), from.rank());
            key ^= piece(from, Role::Pawn, turn)
                ^ piece(to, Role::Pawn, turn)
                ^ piece(captured, Role::Pawn, !turn);
            (Bitboard::EMPTY, false)
        }
        Move::Castle { king, rook } => {
            let side = CastlingSide::from_king_side(rook.file() > king.file());
            key ^= piece(king, Role::King, turn)
                ^ piece(side.king_to(turn), Role::King, turn)
                ^ piece(rook, Role::Rook, turn)
                ^ piece(side.rook_to(turn), Role::Rook, turn);
            (Bitboard::EMPTY, true)
        }
        Move::Put { .. } => unreachable!("standard chess has no drops"),
    };
    let castles = pos.castles();
    let rights = castles.castling_rights();
    if rights.any() && (king_moves || (rights & touched).any()) {
        for color in Color::ALL {
            for side in CastlingSide::ALL {
                let lost = castles
                    .rook(color, side)
                    .is_some_and(|rook| touched.contains(rook) || (king_moves && color == turn));
                if lost {
                    key ^= Zobrist64::zobrist_for_castling_right(color, side).0;
                }
            }
        }
    }
    (key, had_legal_ep, preplayed)
}

/// Zobrist hash of the position after a null move, from the hash `current` of `pos`.
pub(super) fn zobrist_after_null(pos: &Chess, current: Key) -> Key {
    // The side to move changes and the en passant square, hashed only if legal, goes.
    let mut key = current ^ Zobrist64::zobrist_for_white_turn().0;
    if let Some(square) = pos.legal_ep_square() {
        key ^= Zobrist64::zobrist_for_en_passant_file(square.file()).0;
    }
    key
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{legal_moves, position_from_fen, GameState, START_FEN};

    #[test]
    fn the_key_that_follows_the_moves_is_the_one_computed_from_scratch() {
        // Playouts that take the move at a fixed stride, with a null move now and then.
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            START_FEN,
        ];
        let mut checked = 0;
        // Every move of every position met: castlings, en passant captures and promotions seen.
        let mut seen = [0usize; 3];
        for fen in fens {
            for stride in 1..8 {
                let mut s = GameState::new(position_from_fen(fen).unwrap());
                for ply in 0..80 {
                    let moves = legal_moves(s.pos());
                    if moves.is_empty() {
                        break;
                    }
                    for m in &moves {
                        let mut child = s.pos().clone();
                        child.play_unchecked(*m);
                        let after = zobrist_after(s.pos(), s.key(), m);
                        assert_eq!(
                            after,
                            zobrist(&child),
                            "{fen} stride {stride} ply {ply} {m}"
                        );
                        seen[0] += usize::from(m.is_castle());
                        seen[1] += usize::from(m.is_en_passant());
                        seen[2] += usize::from(m.is_promotion());
                    }
                    if ply % 11 == 10 && !s.pos().is_check() {
                        s.apply_null();
                    } else {
                        s.apply(moves[(ply * stride + stride) % moves.len()]);
                    }
                    let key = s.key();
                    assert_eq!(key, zobrist(s.pos()), "{fen} stride {stride} ply {ply}");
                    checked += 1;
                }
            }
        }
        assert!(checked > 1000);
        assert!(seen.iter().all(|&count| count > 0), "{seen:?}");
    }
}
