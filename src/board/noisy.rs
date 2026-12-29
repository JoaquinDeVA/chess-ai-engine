//! The captures and promotions of a position, and its quiet moves, each without the others.

use shakmaty::attacks::{
    aligned, bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks,
    rook_attacks,
};
use shakmaty::{
    Bitboard, CastlingSide, Chess, Color, File, Move, MoveList, Position, Rank, Role, Square,
};

/// The legal captures and promotions of a position whose side to move is not in check, in the
/// order of [`super::legal_moves`] (en passant, pawns, knights, bishops, rooks, queens, king), so
/// that a stable sort by value breaks ties the same way. They are added to `moves`, an empty list
/// of the caller, because returning it would copy it.
pub(crate) fn noisy_moves(pos: &Chess, moves: &mut MoveList) {
    debug_assert!(!pos.is_check());
    let board = pos.board();
    let us = pos.turn();
    let them = pos.them();
    let occupied = board.occupied();
    let king = board
        .king_of(us)
        .expect("a position has a king of each side");
    let blockers = pinned(pos, king);
    // A pinned piece may not leave the line of its king.
    let safe = |from: Square, to: Square| !blockers.contains(from) || aligned(from, to, king);

    let pawns = pos.our(Role::Pawn);
    if let Some(to) = pos.maybe_ep_square() {
        (pawns & pawn_attacks(!us, to)).for_each(|from| {
            let captured = Square::from_coords(to.file(), from.rank());
            let after = occupied.toggled(from).toggled(captured).with(to);
            if board
                .attacks_to(king, !us, after)
                .without(captured)
                .is_empty()
            {
                moves.push(Move::EnPassant { from, to });
            }
        });
    }

    let promotion_rank = Bitboard::BACKRANKS;
    let forward = match us {
        Color::White => 8,
        Color::Black => -8,
    };
    // The west capture first, then the east one; a shift must not wrap around the board.
    for step in [forward - 1, forward + 1] {
        let wraps = if step < forward { File::H } else { File::A };
        let captures = pawns.shift(step) & !Bitboard::from(wraps) & them;
        (captures & !promotion_rank).for_each(|to| {
            let from = to.offset(-step).expect("a pawn came from there");
            if safe(from, to) {
                moves.push(pawn_move(from, to, board.role_at(to), None));
            }
        });
        (captures & promotion_rank).for_each(|to| {
            let from = to.offset(-step).expect("a pawn came from there");
            if safe(from, to) {
                push_promotions(moves, from, to, board.role_at(to));
            }
        });
    }
    (pawns.shift(forward) & !occupied & promotion_rank).for_each(|to| {
        let from = to.offset(-forward).expect("a pawn came from there");
        if safe(from, to) {
            push_promotions(moves, from, to, None);
        }
    });

    push_piece_moves::<true, _>(
        pos,
        them,
        king,
        blockers,
        Role::Knight,
        moves,
        knight_attacks,
    );
    push_piece_moves::<true, _>(pos, them, king, blockers, Role::Bishop, moves, |from| {
        bishop_attacks(from, occupied)
    });
    push_piece_moves::<true, _>(pos, them, king, blockers, Role::Rook, moves, |from| {
        rook_attacks(from, occupied)
    });
    push_piece_moves::<true, _>(pos, them, king, blockers, Role::Queen, moves, |from| {
        queen_attacks(from, occupied)
    });

    (king_attacks(king) & them).for_each(|to| {
        if board.attacks_to(to, !us, occupied).is_empty() {
            moves.push(Move::Normal {
                role: Role::King,
                from: king,
                capture: board.role_at(to),
                to,
                promotion: None,
            });
        }
    });
}

/// The legal moves that are neither captures nor promotions of a position whose side to move is
/// not in check, in the order of [`super::legal_moves`] (pawn pushes, double pushes, knights,
/// bishops, rooks, queens, king, castling), added to `moves`.
pub(crate) fn quiet_moves(pos: &Chess, moves: &mut MoveList) {
    debug_assert!(!pos.is_check());
    let board = pos.board();
    let us = pos.turn();
    let occupied = board.occupied();
    let empty = !occupied;
    let king = board
        .king_of(us)
        .expect("a position has a king of each side");
    let blockers = pinned(pos, king);
    let safe = |from: Square, to: Square| !blockers.contains(from) || aligned(from, to, king);

    let (forward, double_rank) = match us {
        Color::White => (8, Rank::Fourth),
        Color::Black => (-8, Rank::Fifth),
    };
    let single = pos.our(Role::Pawn).shift(forward) & empty;
    (single & !Bitboard::BACKRANKS).for_each(|to| {
        let from = to.offset(-forward).expect("a pawn came from there");
        if safe(from, to) {
            moves.push(pawn_move(from, to, None, None));
        }
    });
    (single.shift(forward) & empty & Bitboard::from(double_rank)).for_each(|to| {
        let from = to.offset(-2 * forward).expect("a pawn came from there");
        if safe(from, to) {
            moves.push(pawn_move(from, to, None, None));
        }
    });

    push_piece_moves::<false, _>(
        pos,
        empty,
        king,
        blockers,
        Role::Knight,
        moves,
        knight_attacks,
    );
    push_piece_moves::<false, _>(pos, empty, king, blockers, Role::Bishop, moves, |from| {
        bishop_attacks(from, occupied)
    });
    push_piece_moves::<false, _>(pos, empty, king, blockers, Role::Rook, moves, |from| {
        rook_attacks(from, occupied)
    });
    push_piece_moves::<false, _>(pos, empty, king, blockers, Role::Queen, moves, |from| {
        queen_attacks(from, occupied)
    });

    let without_king = occupied ^ Bitboard::from_square(king);
    (king_attacks(king) & empty).for_each(|to| {
        if board.attacks_to(to, !us, without_king).is_empty() {
            moves.push(Move::Normal {
                role: Role::King,
                from: king,
                capture: None,
                to,
                promotion: None,
            });
        }
    });

    moves.extend(pos.castling_moves(CastlingSide::KingSide));
    moves.extend(pos.castling_moves(CastlingSide::QueenSide));
}

/// Add the moves of the pieces of `role` to the squares of `targets`.
fn push_piece_moves<const CAPTURE: bool, F: Fn(Square) -> Bitboard>(
    pos: &Chess,
    targets: Bitboard,
    king: Square,
    blockers: Bitboard,
    role: Role,
    moves: &mut MoveList,
    attacks: F,
) {
    let board = pos.board();
    pos.our(role).for_each(|from| {
        let dests = attacks(from) & targets;
        if blockers.contains(from) {
            dests.for_each(|to| {
                if aligned(from, to, king) {
                    moves.push(Move::Normal {
                        role,
                        from,
                        capture: if CAPTURE { board.role_at(to) } else { None },
                        to,
                        promotion: None,
                    });
                }
            });
        } else {
            dests.for_each(|to| {
                moves.push(Move::Normal {
                    role,
                    from,
                    capture: if CAPTURE { board.role_at(to) } else { None },
                    to,
                    promotion: None,
                });
            });
        }
    });
}

fn pawn_move(from: Square, to: Square, capture: Option<Role>, promotion: Option<Role>) -> Move {
    Move::Normal {
        role: Role::Pawn,
        from,
        capture,
        to,
        promotion,
    }
}

fn push_promotions(moves: &mut MoveList, from: Square, to: Square, capture: Option<Role>) {
    for promotion in [Role::Queen, Role::Rook, Role::Bishop, Role::Knight] {
        moves.push(pawn_move(from, to, capture, Some(promotion)));
    }
}

/// The pieces of the side to move that stand alone between its king and a slider of the enemy.
fn pinned(pos: &Chess, king: Square) -> Bitboard {
    let board = pos.board();
    let snipers = (rook_attacks(king, Bitboard(0)) & board.rooks_and_queens())
        | (bishop_attacks(king, Bitboard(0)) & board.bishops_and_queens());
    let mut blockers = Bitboard(0);
    (snipers & pos.them()).for_each(|sniper| {
        let between = shakmaty::attacks::between(king, sniper) & board.occupied();
        if !between.more_than_one() {
            blockers.add(between);
        }
    });
    blockers
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{is_noisy, legal_moves, position_from_fen};

    /// Every position within `depth` plies of `fen` that is not in check lists the same noisy and
    /// quiet moves, in the same order, as the filters of all the legal moves.
    fn same_as_the_filter(fen: &str, depth: u32) -> usize {
        fn walk(pos: &Chess, depth: u32, seen: &mut usize) {
            let all = legal_moves(pos);
            if !pos.is_check() {
                let expected: Vec<Move> = all.iter().copied().filter(is_noisy).collect();
                let mut noisy = MoveList::new();
                noisy_moves(pos, &mut noisy);
                assert_eq!(noisy.to_vec(), expected, "{pos:?}");
                let expected: Vec<Move> = all.iter().copied().filter(|m| !is_noisy(m)).collect();
                let mut quiets = MoveList::new();
                quiet_moves(pos, &mut quiets);
                assert_eq!(quiets.to_vec(), expected, "{pos:?}");
                *seen += 1;
            }
            if depth > 0 {
                for m in all {
                    let mut next = pos.clone();
                    next.play_unchecked(m);
                    walk(&next, depth - 1, seen);
                }
            }
        }
        let mut seen = 0;
        walk(&position_from_fen(fen).unwrap(), depth, &mut seen);
        seen
    }

    #[test]
    fn it_lists_what_the_filter_of_the_legal_moves_lists() {
        for (fen, depth) in [
            (crate::board::START_FEN, 3),
            // Kiwipete: pins, castling, captures everywhere.
            (
                "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
                2,
            ),
            // Pawns about to queen, with captures, and an en passant that exposes the king.
            ("n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1", 3),
            ("8/8/8/KPp4r/8/8/8/6k1 w - c6 0 1", 3),
            ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4),
            (
                "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
                3,
            ),
        ] {
            assert!(same_as_the_filter(fen, depth) > 0);
        }
    }
}
