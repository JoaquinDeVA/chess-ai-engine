//! Legal move generation.

use shakmaty::attacks::{
    bishop_attacks, king_attacks, knight_attacks, queen_attacks, rook_attacks,
};
use shakmaty::{Bitboard, Chess, Color, File, MoveList, Position};

/// Legal moves of a position in the order shakmaty generates them: en passant, pawns, knights,
/// bishops, rooks, queens, king and castling, each from the lowest square to the highest.
/// Among moves of equal value the search plays the first.
pub fn legal_moves(pos: &Chess) -> MoveList {
    pos.legal_moves()
}

/// Fill `out` with the legal moves of `pos`, kept out-of-line so callers do not keep a temporary
/// `MoveList` on a recursive stack frame.
#[inline(never)]
pub(crate) fn legal_moves_into(pos: &Chess, out: &mut MoveList) {
    *out = pos.legal_moves();
}

/// Cold fallback when the fast unpinned-piece and king-step checks find no obvious legal move.
#[cold]
#[inline(never)]
fn any_legal_move(pos: &Chess) -> bool {
    !pos.legal_moves().is_empty()
}

/// Whether the side to move, which must not be in check, has some legal move. Most positions are
/// settled by a move of an unpinned piece or a king step, without generating the moves.
pub(crate) fn has_legal_move(pos: &Chess) -> bool {
    let board = pos.board();
    let us = pos.turn();
    let ours = board.by_color(us);
    let occupied = board.occupied();
    let king = board
        .king_of(us)
        .expect("a position has a king of each side");
    // A pinned piece is the first one on a line from its king, so the others are free to move.
    let free = ours & !queen_attacks(king, occupied);
    let pawns = free & board.pawns();
    let pushed = match us {
        Color::White => Bitboard(pawns.0 << 8),
        Color::Black => Bitboard(pawns.0 >> 8),
    };
    if (pushed & !occupied).any() {
        return true;
    }
    if (free & board.knights())
        .into_iter()
        .any(|from| (knight_attacks(from) & !ours).any())
    {
        return true;
    }
    let them = board.by_color(!us);
    let (cap_h, cap_a) = match us {
        Color::White => (pawns.0 << 9, pawns.0 << 7),
        Color::Black => (pawns.0 >> 7, pawns.0 >> 9),
    };
    let pawn_caps =
        Bitboard((cap_h & !Bitboard::from(File::A).0) | (cap_a & !Bitboard::from(File::H).0));
    if (pawn_caps & them).any() {
        return true;
    }
    if (free & board.bishops_and_queens())
        .into_iter()
        .any(|from| (bishop_attacks(from, occupied) & !ours).any())
        || (free & board.rooks_and_queens())
            .into_iter()
            .any(|from| (rook_attacks(from, occupied) & !ours).any())
    {
        return true;
    }
    let without_king = occupied ^ Bitboard::from_square(king);
    (king_attacks(king) & !ours)
        .into_iter()
        .any(|to| board.attacks_to(to, !us, without_king).is_empty())
        || any_legal_move(pos)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{gives_check, position_from_fen, GameState};

    #[test]
    fn the_short_tests_agree_with_the_moves_and_with_playing_them() {
        // Playouts at a fixed stride, plus stalemates and discovered checks to start from.
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
            "k7/P7/1K6/8/8/8/8/8 b - - 0 1",
            "4k3/8/8/8/4N3/8/8/4R1K1 w - - 0 1",
            "7k/8/8/4P3/3P4/8/1B6/K7 w - - 0 1",
        ];
        let (mut checks, mut stalemates) = (0, 0);
        for fen in fens {
            for stride in 1..5 {
                let mut s = GameState::new(position_from_fen(fen).unwrap());
                for ply in 0..80 {
                    let moves = legal_moves(s.pos());
                    if !s.pos().is_check() {
                        assert_eq!(has_legal_move(s.pos()), !moves.is_empty(), "{fen}");
                        stalemates += usize::from(moves.is_empty());
                    }
                    for m in &moves {
                        let mut after = s.pos().clone();
                        after.play_unchecked(*m);
                        assert_eq!(gives_check(s.pos(), m), after.is_check(), "{fen} {m:?}");
                        checks += usize::from(after.is_check());
                    }
                    if moves.is_empty() {
                        break;
                    }
                    s.apply(moves[(ply * stride + stride) % moves.len()]);
                }
            }
        }
        assert!(checks > 100 && stalemates > 0, "{checks} {stalemates}");
    }
}
