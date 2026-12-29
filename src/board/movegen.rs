//! Unified strictly-legal move generation for standard chess.
//!
//! Moves are emitted in canonical order: en passant, pawns, knights, bishops, rooks, queens,
//! king, castling (promotions `Q, R, B, N`).

use super::attacks::{
    aligned, between, bishop_attacks, king_attacks, knight_attacks, pawn_attacks, queen_attacks,
    rook_attacks,
};
use super::mv::{Move, MoveList};
use super::position::Position;
use super::types::{Bitboard, CastlingSide, Color, Role, Square};

/// All legal moves of `pos`, returned in a new [`MoveList`].
pub fn legal_moves(pos: &Position) -> MoveList {
    let mut moves = MoveList::new();
    legal_moves_into(pos, &mut moves);
    moves
}

/// Fill `out` with all legal moves of `pos` (clearing `out` first).
#[inline(never)]
pub fn legal_moves_into(pos: &Position, out: &mut MoveList) {
    out.clear();
    if pos.is_check() {
        gen_evasions(pos, out);
    } else {
        gen_non_check::<true, true>(pos, out);
    }
}

/// Append legal captures and promotions of a position NOT in check to `out`.
pub fn noisy_moves(pos: &Position, out: &mut MoveList) {
    debug_assert!(!pos.is_check());
    gen_non_check_with_pinned::<true, false>(pos, pos.pinned(), out);
}

/// Append legal captures and promotions using a precomputed `pinned` bitboard.
#[inline]
pub fn noisy_moves_pinned(pos: &Position, pinned: Bitboard, out: &mut MoveList) {
    debug_assert!(!pos.is_check());
    gen_non_check_with_pinned::<true, false>(pos, pinned, out);
}

/// Append legal quiet moves (including castling) of a position NOT in check to `out`.
#[cfg(test)]
pub fn quiet_moves(pos: &Position, out: &mut MoveList) {
    debug_assert!(!pos.is_check());
    gen_non_check_with_pinned::<false, true>(pos, pos.pinned(), out);
}

/// Append legal quiet moves (including castling) using a precomputed `pinned` bitboard.
#[inline]
pub fn quiet_moves_pinned(pos: &Position, pinned: Bitboard, out: &mut MoveList) {
    debug_assert!(!pos.is_check());
    gen_non_check_with_pinned::<false, true>(pos, pinned, out);
}

/// Whether `pos` (which must not be in check) has at least one legal move, settled fast without
/// building the full move list in almost all positions.
#[cfg(test)]
pub fn has_legal_move(pos: &Position) -> bool {
    let us = pos.turn();
    let ours = pos.by_color(us);
    let them = pos.them();
    let occupied = pos.occupied();
    let Some(king) = pos.king_of(us) else {
        return false;
    };
    let free = ours & !pos.pinned();

    let pawns = free & pos.pawns();
    let pushed = match us {
        Color::White => Bitboard(pawns.0 << 8),
        Color::Black => Bitboard(pawns.0 >> 8),
    };
    if (pushed & !occupied).any() {
        return true;
    }
    let (cap_h, cap_a) = match us {
        Color::White => (pawns.0 << 9, pawns.0 << 7),
        Color::Black => (pawns.0 >> 7, pawns.0 >> 9),
    };
    let pawn_caps = Bitboard((cap_h & !Bitboard::FILE_A.0) | (cap_a & !Bitboard::FILE_H.0));
    if (pawn_caps & them).any() {
        return true;
    }
    for from in free & pos.knights() {
        if (knight_attacks(from) & !ours).any() {
            return true;
        }
    }
    for from in free & pos.bishops_and_queens() {
        if (bishop_attacks(from, occupied) & !ours).any() {
            return true;
        }
    }
    for from in free & pos.rooks_and_queens() {
        if (rook_attacks(from, occupied) & !ours).any() {
            return true;
        }
    }
    let without_king = occupied.toggled(king);
    for to in king_attacks(king) & !ours {
        if !pos.is_attacked_by(to, !us, without_king) {
            return true;
        }
    }
    // Only rare cases left (pinned piece moving along its pin line, or en passant).
    !legal_moves(pos).is_empty()
}

#[inline(always)]
fn push_promotions(out: &mut MoveList, from: Square, to: Square, capture: bool) {
    for promo in [Role::Queen, Role::Rook, Role::Bishop, Role::Knight] {
        out.push(Move::promotion_move(from, to, promo, capture));
    }
}

fn gen_non_check<const NOISY: bool, const QUIET: bool>(pos: &Position, out: &mut MoveList) {
    gen_non_check_with_pinned::<NOISY, QUIET>(pos, pos.pinned(), out);
}

fn gen_non_check_with_pinned<const NOISY: bool, const QUIET: bool>(
    pos: &Position,
    pinned: Bitboard,
    out: &mut MoveList,
) {
    let us = pos.turn();
    let ours = pos.by_color(us);
    let them = pos.them();
    let occupied = pos.occupied();
    let empty = !occupied;
    let Some(king) = pos.king_of(us) else {
        return;
    };
    let has_pins = pinned.any();
    let safe =
        |from: Square, to: Square| !has_pins || !pinned.contains(from) || aligned(from, to, king);

    let pawns = pos.our(Role::Pawn);
    let (forward, double_rank, promo_from_rank): (i32, Bitboard, Bitboard) = match us {
        Color::White => (8, Bitboard::RANK_4, Bitboard::RANK_7),
        Color::Black => (-8, Bitboard::RANK_5, Bitboard::RANK_2),
    };

    // 1. En passant (noisy).
    if NOISY {
        if let Some(ep_to) = pos.ep_square_if_present() {
            for from in pawns & pawn_attacks(!us, ep_to) {
                let captured = Square::from_coords(ep_to.file(), from.rank());
                let after = occupied.toggled(from).toggled(captured).with(ep_to);
                if (pos.attacks_to(king, !us, after).without(captured)).is_empty() {
                    out.push(Move::en_passant(from, ep_to));
                }
            }
        }
    }

    // 2. Pawns.
    if NOISY {
        for step in [forward - 1, forward + 1] {
            let wrap = if step < forward {
                Bitboard::FILE_H
            } else {
                Bitboard::FILE_A
            };
            let captures = pawns.shift(step) & !wrap & them;
            for to in captures & !Bitboard::BACKRANKS {
                let from = pawn_origin(to, -step);
                if safe(from, to) {
                    out.push(Move::capture(from, to));
                }
            }
            for to in captures & Bitboard::BACKRANKS {
                let from = pawn_origin(to, -step);
                if safe(from, to) {
                    push_promotions(out, from, to, true);
                }
            }
        }
    }

    let single = if QUIET {
        pawns.shift(forward) & empty
    } else if NOISY {
        (pawns & promo_from_rank).shift(forward) & empty
    } else {
        Bitboard::EMPTY
    };

    if QUIET {
        for to in single & !Bitboard::BACKRANKS {
            let from = pawn_origin(to, -forward);
            if safe(from, to) {
                out.push(Move::quiet(from, to));
            }
        }
    }
    if NOISY {
        for to in single & Bitboard::BACKRANKS {
            let from = pawn_origin(to, -forward);
            if safe(from, to) {
                push_promotions(out, from, to, false);
            }
        }
    }
    if QUIET {
        for to in single.shift(forward) & empty & double_rank {
            let from = pawn_origin(to, -2 * forward);
            if safe(from, to) {
                out.push(Move::double_pawn(from, to));
            }
        }
    }

    // 3..6. Knights, bishops, rooks, queens.
    let targets = match (NOISY, QUIET) {
        (true, true) => !ours,
        (true, false) => them,
        (false, true) => empty,
        (false, false) => return,
    };

    push_piece_moves::<NOISY, QUIET, _>(
        pos,
        targets,
        them,
        king,
        pinned,
        Role::Knight,
        out,
        knight_attacks,
    );
    push_piece_moves::<NOISY, QUIET, _>(
        pos,
        targets,
        them,
        king,
        pinned,
        Role::Bishop,
        out,
        |sq| bishop_attacks(sq, occupied),
    );
    push_piece_moves::<NOISY, QUIET, _>(pos, targets, them, king, pinned, Role::Rook, out, |sq| {
        rook_attacks(sq, occupied)
    });
    push_piece_moves::<NOISY, QUIET, _>(pos, targets, them, king, pinned, Role::Queen, out, |sq| {
        queen_attacks(sq, occupied)
    });

    // 7. King moves.
    let without_king = occupied.toggled(king);
    for to in king_attacks(king) & targets {
        if !pos.is_attacked_by(to, !us, without_king) {
            let is_cap = NOISY && them.contains(to);
            out.push(if is_cap {
                Move::capture(king, to)
            } else {
                Move::quiet(king, to)
            });
        }
    }

    // 8. Castling (quiet, only when not in check).
    if QUIET {
        gen_castling(pos, us, king, occupied, out);
    }
}

fn gen_evasions(pos: &Position, out: &mut MoveList) {
    let us = pos.turn();
    let ours = pos.by_color(us);
    let them = pos.them();
    let occupied = pos.occupied();
    let Some(king) = pos.king_of(us) else {
        return;
    };
    let checkers = pos.checkers();
    let without_king = occupied.toggled(king);
    let pawns = pos.our(Role::Pawn);

    // En passant evasions come first (matches canonical order).
    if !checkers.more_than_one() {
        if let Some(ep_to) = pos.ep_square_if_present() {
            for from in pawns & pawn_attacks(!us, ep_to) {
                let captured = Square::from_coords(ep_to.file(), from.rank());
                let after = occupied.toggled(from).toggled(captured).with(ep_to);
                if (pos.attacks_to(king, !us, after).without(captured)).is_empty() {
                    out.push(Move::en_passant(from, ep_to));
                }
            }
        }
    }

    // King moves next in check evasions.
    for to in king_attacks(king) & !ours {
        if !pos.is_attacked_by(to, !us, without_king) {
            out.push(if them.contains(to) {
                Move::capture(king, to)
            } else {
                Move::quiet(king, to)
            });
        }
    }

    // Double check: only king moves can escape.
    if checkers.more_than_one() {
        return;
    }

    let checker = checkers.first().expect("single checker");
    let block_or_capture = checkers | between(king, checker);
    let pinned = pos.pinned();
    let (forward, double_rank): (i32, Bitboard) = match us {
        Color::White => (8, Bitboard::RANK_4),
        Color::Black => (-8, Bitboard::RANK_5),
    };

    // 2. Pawns.
    for step in [forward - 1, forward + 1] {
        let wrap = if step < forward {
            Bitboard::FILE_H
        } else {
            Bitboard::FILE_A
        };
        let captures = pawns.shift(step) & !wrap & them & block_or_capture;
        for to in captures & !Bitboard::BACKRANKS {
            let from = pawn_origin(to, -step);
            if !pinned.contains(from) {
                out.push(Move::capture(from, to));
            }
        }
        for to in captures & Bitboard::BACKRANKS {
            let from = pawn_origin(to, -step);
            if !pinned.contains(from) {
                push_promotions(out, from, to, true);
            }
        }
    }
    let single = pawns.shift(forward) & !occupied;
    for to in single & !Bitboard::BACKRANKS & block_or_capture {
        let from = pawn_origin(to, -forward);
        if !pinned.contains(from) {
            out.push(Move::quiet(from, to));
        }
    }
    for to in single & Bitboard::BACKRANKS & block_or_capture {
        let from = pawn_origin(to, -forward);
        if !pinned.contains(from) {
            push_promotions(out, from, to, false);
        }
    }
    for to in single.shift(forward) & !occupied & double_rank & block_or_capture {
        let from = pawn_origin(to, -2 * forward);
        if !pinned.contains(from) {
            out.push(Move::double_pawn(from, to));
        }
    }

    // 3..6. Pieces (pinned pieces cannot capture/block a single checker off their pin line).
    push_evasion_piece(
        pos,
        block_or_capture,
        them,
        pinned,
        Role::Knight,
        out,
        knight_attacks,
    );
    push_evasion_piece(
        pos,
        block_or_capture,
        them,
        pinned,
        Role::Bishop,
        out,
        |sq| bishop_attacks(sq, occupied),
    );
    push_evasion_piece(pos, block_or_capture, them, pinned, Role::Rook, out, |sq| {
        rook_attacks(sq, occupied)
    });
    push_evasion_piece(
        pos,
        block_or_capture,
        them,
        pinned,
        Role::Queen,
        out,
        |sq| queen_attacks(sq, occupied),
    );
}

#[inline(always)]
fn pawn_origin(to: Square, delta: i32) -> Square {
    let idx = to as i32 + delta;
    debug_assert!((0..64).contains(&idx));
    Square::new(idx as u8)
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn push_piece_moves<const NOISY: bool, const QUIET: bool, F: Fn(Square) -> Bitboard>(
    pos: &Position,
    targets: Bitboard,
    them: Bitboard,
    king: Square,
    pinned: Bitboard,
    role: Role,
    out: &mut MoveList,
    attacks: F,
) {
    let has_pins = pinned.any();
    for from in pos.our(role) {
        let mut dests = attacks(from) & targets;
        if has_pins && pinned.contains(from) {
            dests &= super::attacks::line(king, from);
        }
        for to in dests {
            let m = if NOISY && (!QUIET || them.contains(to)) {
                Move::capture(from, to)
            } else {
                Move::quiet(from, to)
            };
            out.push(m);
        }
    }
}

#[inline(always)]
fn push_evasion_piece<F: Fn(Square) -> Bitboard>(
    pos: &Position,
    targets: Bitboard,
    them: Bitboard,
    pinned: Bitboard,
    role: Role,
    out: &mut MoveList,
    attacks: F,
) {
    for from in pos.our(role) & !pinned {
        for to in attacks(from) & targets {
            out.push(if them.contains(to) {
                Move::capture(from, to)
            } else {
                Move::quiet(from, to)
            });
        }
    }
}

#[inline(always)]
fn gen_castling(pos: &Position, us: Color, king: Square, occupied: Bitboard, out: &mut MoveList) {
    let expected_king = match us {
        Color::White => Square::E1,
        Color::Black => Square::E8,
    };
    if king != expected_king {
        return;
    }
    let rights = pos.castling();
    if rights.has(us, CastlingSide::KingSide) {
        let (f, g, h) = match us {
            Color::White => (Square::F1, Square::G1, Square::H1),
            Color::Black => (Square::F8, Square::G8, Square::H8),
        };
        let empty_mask = Bitboard::from_square(f) | Bitboard::from_square(g);
        if (occupied & empty_mask).is_empty()
            && pos.piece_at(h) == Some(Piece::new(us, Role::Rook))
            && !pos.is_attacked_by(f, !us, occupied)
            && !pos.is_attacked_by(g, !us, occupied)
        {
            out.push(Move::castle(king, g, CastlingSide::KingSide));
        }
    }
    if rights.has(us, CastlingSide::QueenSide) {
        let (a, b, c, d) = match us {
            Color::White => (Square::A1, Square::B1, Square::C1, Square::D1),
            Color::Black => (Square::A8, Square::B8, Square::C8, Square::D8),
        };
        let empty_mask =
            Bitboard::from_square(b) | Bitboard::from_square(c) | Bitboard::from_square(d);
        if (occupied & empty_mask).is_empty()
            && pos.piece_at(a) == Some(Piece::new(us, Role::Rook))
            && !pos.is_attacked_by(d, !us, occupied)
            && !pos.is_attacked_by(c, !us, occupied)
        {
            out.push(Move::castle(king, c, CastlingSide::QueenSide));
        }
    }
}

// Helper kept private to avoid exposing raw ep_square elsewhere without care.
trait EpInternal {
    fn ep_square_if_present(&self) -> Option<Square>;
}

impl EpInternal for Position {
    #[inline(always)]
    fn ep_square_if_present(&self) -> Option<Square> {
        self.maybe_ep_square()
    }
}

// Bring `Piece` into scope cleanly for castling rook check.
use super::types::Piece;
