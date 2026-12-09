//! The second family of inputs, `pst_threats_kpz`: the pieces of `pst_threats` in four blocks by
//! the king of the view (K), three pawn-structure inputs per pawn (P) and two dense inputs of the
//! king zone (Z) after the five of the threats.
//!
//! Rows of the first layer, for the view `v` (the color that owns that half of the accumulator):
//! - `[0, 3072)` pieces: `bucket(v) * 768 + input_index(v, color, role, square)`. The bucket is
//!   the square of the king of `v` seen from its home rank: f1-h1 is 0, a1-c1 is 1, d1-e1 is 2,
//!   any other 3.
//! - `[3072, 3456)` pawn structure: `3072 + kind * 128 + (color != v) * 64 + square` (the square
//!   seen from the home rank of the pawn's color), with kind 0 passed, 1 isolated, 2 doubled; a
//!   pawn can be of several kinds.
//! - `[3456, 3463)` dense, the mover's half alone: the five threats, then the squares of the king
//!   zone of the mover (its king and the squares it attacks) that the rival attacks and those of
//!   the zone of the rival that the mover attacks, each over 9.
//!
//! `tests/core/reference.py` is the slow reference of these inputs.

use arrayvec::ArrayVec;
use shakmaty::attacks::king_attacks;
use shakmaty::{Bitboard, Chess, Color, Position, Role, Square};

use super::threats::{attacks_of_both, threats_from, Attacks};
use super::{
    input_index, slot, too_many_entries, FeatureSet, MAX_PIECES, PIECE_INPUTS, THREAT_INPUTS,
};

/// Name of these inputs, the `features` of a model file.
pub const KPZ_FEATURES: &str = "pst_threats_kpz";
/// Blocks of the piece rows, by the king of the view.
pub const BUCKETS: usize = 4;
/// Kinds of pawn structure.
pub const PAWN_KINDS: usize = 3;
const PIECE_BLOCK: usize = PIECE_INPUTS;
const PAWN_BASE: usize = BUCKETS * PIECE_BLOCK;
const PAWN_COLOR_BLOCK: usize = 64;
const PAWN_KIND_BLOCK: usize = 2 * PAWN_COLOR_BLOCK;
const DENSE_BASE: usize = PAWN_BASE + PAWN_KINDS * PAWN_KIND_BLOCK;
const ZONE_INPUTS: usize = 2;
const ZONE_SCALE: f64 = 9.0;
const DENSE_INPUTS: usize = THREAT_INPUTS + ZONE_INPUTS;
/// Most entries of a position: every piece, three kinds for each of sixteen pawns, every dense one.
pub const KPZ_MAX_ENTRIES: usize = 32 + PAWN_KINDS * 16 + DENSE_INPUTS;

pub(super) const KPZ_SET: FeatureSet = FeatureSet {
    inputs: DENSE_BASE + DENSE_INPUTS,
    piece_inputs: PAWN_BASE,
    pawn_inputs: PAWN_KINDS * PAWN_KIND_BLOCK,
    dense_inputs: DENSE_INPUTS,
    max_entries: KPZ_MAX_ENTRIES,
    buckets: BUCKETS,
};
const _: () = assert!(KPZ_SET.inputs < u16::MAX as usize);

/// Pawn structure of both colors: `kinds[kind][slot(color)]` is the set of pawns of that color of
/// that kind.
pub(in crate::eval) type PawnKinds = [[Bitboard; 2]; PAWN_KINDS];

/// Block of the piece rows for the king of the view on `king`.
pub(in crate::eval) fn king_bucket(view: Color, king: Square) -> usize {
    let home = if view == Color::Black {
        king.flip_vertical()
    } else {
        king
    };
    match u32::from(home) {
        5..=7 => 0,
        0..=2 => 1,
        3 | 4 => 2,
        _ => 3,
    }
}

/// Row of a piece for the view `view` whose king is in block `bucket`.
pub(in crate::eval) fn piece_row(
    bucket: usize,
    view: Color,
    color: Color,
    role: Role,
    square: Square,
) -> usize {
    bucket * PIECE_BLOCK + input_index(view, color, role, square)
}

/// Row of a pawn of `color` on `square` in a kind of structure, for the view `view`.
pub(in crate::eval) fn pawn_row(view: Color, kind: usize, color: Color, square: Square) -> usize {
    let oriented = if color == Color::Black {
        square.flip_vertical()
    } else {
        square
    };
    PAWN_BASE
        + kind * PAWN_KIND_BLOCK
        + usize::from(color != view) * PAWN_COLOR_BLOCK
        + u32::from(oriented) as usize
}

/// The pawns of each color that are passed, isolated and doubled; `pawns` is by `slot(color)`.
pub(in crate::eval) fn pawn_kinds(pawns: [Bitboard; 2]) -> PawnKinds {
    const FILE_A: u64 = 0x0101_0101_0101_0101;
    let mut kinds = [[Bitboard::EMPTY; 2]; PAWN_KINDS];
    for color in Color::ALL {
        let (own, rival) = (pawns[slot(color)], pawns[slot(!color)]);
        for square in own {
            let file = u32::from(square.file()) as usize;
            let rank = u32::from(square.rank()) as usize;
            let column = Bitboard(FILE_A << file);
            let (low, high) = (file.saturating_sub(1), (file + 1).min(7));
            let neighbours = Bitboard(FILE_A * ((1 << (high + 1)) - (1 << low))) & !column;
            let ahead = if color == Color::White {
                Bitboard(u64::MAX.checked_shl(8 * (rank as u32 + 1)).unwrap_or(0))
            } else {
                Bitboard((1u64 << (8 * rank)) - 1)
            };
            let bit = Bitboard::from(square);
            if ((column | neighbours) & ahead & rival).is_empty() {
                kinds[0][slot(color)] |= bit;
            }
            if (neighbours & own).is_empty() {
                kinds[1][slot(color)] |= bit;
            }
            if (column & own).count() > 1 {
                kinds[2][slot(color)] |= bit;
            }
        }
    }
    kinds
}

/// The dense inputs of `pos`, each with its row of the first layer.
pub(in crate::eval) fn dense_inputs(pos: &Chess) -> impl Iterator<Item = (usize, f32)> {
    (DENSE_BASE..).zip(dense(pos))
}

/// The seven dense inputs of `pos`: the threats and the two king zones; the attacks are computed
/// once for all of them.
fn dense(pos: &Chess) -> [f32; DENSE_INPUTS] {
    let (mover_attacks, rival_attacks) = attacks_of_both(pos);
    let threats = threats_from(pos, &mover_attacks, &rival_attacks);
    let zones = zones(pos, &mover_attacks, &rival_attacks);
    let mut all = [0.0; DENSE_INPUTS];
    all[..THREAT_INPUTS].copy_from_slice(&threats);
    all[THREAT_INPUTS..].copy_from_slice(&zones);
    all
}

/// Squares of the zone of each king that the other side attacks, over 9: first the zone of the
/// mover's king against the rival's attacks, then the rival's zone against the mover's.
fn zones(pos: &Chess, mover_attacks: &Attacks, rival_attacks: &Attacks) -> [f32; ZONE_INPUTS] {
    let board = pos.board();
    let zone = |side| {
        let king = board.king_of(side).expect("a king per side");
        king_attacks(king) | Bitboard::from(king)
    };
    [
        (zone(pos.turn()) & rival_attacks.all).count(),
        (zone(!pos.turn()) & mover_attacks.all).count(),
    ]
    .map(|count| (count as f64 / ZONE_SCALE) as f32)
}

/// The active entries of `pos` (row and value) for the side to move, in the order of the
/// reference: the pieces from the highest square down, then the pawn structure by kind, the
/// mover's pawns before the rival's and from the highest square down, then the dense inputs; and
/// the block of the king of the rival, from which the laboratory builds the rival's rows.
/// A position with more entries than the family has room for (more than 32 pieces) is an error.
pub fn encode_kpz(pos: &Chess) -> Result<(ArrayVec<(usize, f32), KPZ_MAX_ENTRIES>, u8), String> {
    let mover = pos.turn();
    let board = pos.board();
    // KPZ_MAX_ENTRIES has room for the pawn structure, so the capacity alone would let through
    // positions of up to 48 pieces: the limit of pieces is checked on its own.
    if board.occupied().count() > MAX_PIECES {
        return Err(too_many_entries());
    }
    let bucket = |side| king_bucket(side, board.king_of(side).expect("a king per side"));
    let own_bucket = bucket(mover);
    let mut entries = ArrayVec::new();
    for square in board.occupied().into_iter().rev() {
        let piece = board.piece_at(square).expect("occupied");
        let row = piece_row(own_bucket, mover, piece.color, piece.role, square);
        entries
            .try_push((row, 1.0))
            .map_err(|_| too_many_entries())?;
    }
    let pawns = Color::ALL.map(|color| board.pawns() & board.by_color(color));
    let kinds = pawn_kinds(pawns);
    for (kind, by_color) in kinds.iter().enumerate() {
        for color in [mover, !mover] {
            for square in by_color[slot(color)].into_iter().rev() {
                let row = pawn_row(mover, kind, color, square);
                entries
                    .try_push((row, 1.0))
                    .map_err(|_| too_many_entries())?;
            }
        }
    }
    for entry in dense_inputs(pos) {
        entries.try_push(entry).map_err(|_| too_many_entries())?;
    }
    Ok((entries, bucket(!mover) as u8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::position_from_fen;

    fn bucket_of(fen: &str, view: Color) -> usize {
        let pos = position_from_fen(fen).unwrap();
        king_bucket(view, pos.board().king_of(view).unwrap())
    }

    #[test]
    fn the_bucket_is_the_king_square_from_the_home_rank_of_the_view() {
        // white king on g1, black king on g8: both bucket 0 in their own view
        let castled = "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1";
        assert_eq!(bucket_of(castled, Color::White), 0);
        assert_eq!(bucket_of(castled, Color::Black), 0);
        // long side, centre of the home rank, anywhere else
        assert_eq!(bucket_of("1k6/8/8/8/8/8/8/1K6 w - - 0 1", Color::White), 1);
        assert_eq!(bucket_of("2k5/8/8/8/8/8/8/2K5 w - - 0 1", Color::Black), 1);
        assert_eq!(bucket_of("3k4/8/8/8/8/8/8/4K3 w - - 0 1", Color::White), 2);
        assert_eq!(bucket_of("3k4/8/8/8/8/8/8/4K3 w - - 0 1", Color::Black), 2);
        // e2 is not on the home rank, and a king on g8 is not bucket 0 for White's view
        assert_eq!(bucket_of("4k3/8/8/8/8/8/4K3/8 w - - 0 1", Color::White), 3);
        assert_eq!(bucket_of("4k3/8/8/8/8/8/4K3/8 w - - 0 1", Color::Black), 2);
        assert_eq!(bucket_of("6k1/8/8/8/8/8/8/4K3 w - - 0 1", Color::Black), 0);
    }

    #[test]
    fn a_piece_row_is_its_row_of_pst_threats_in_the_block_of_the_bucket() {
        let row = piece_row(2, Color::White, Color::Black, Role::Rook, Square::H8);
        assert_eq!(
            row,
            2 * 768 + input_index(Color::White, Color::Black, Role::Rook, Square::H8)
        );
        assert_eq!(row, 2 * 768 + 384 + 3 * 64 + 7);
    }

    /// The kinds of the pawns of a position as `(color, square name)` lists.
    fn kinds_of(fen: &str) -> [Vec<String>; PAWN_KINDS] {
        let pos = position_from_fen(fen).unwrap();
        let board = pos.board();
        let pawns = Color::ALL.map(|c| board.pawns() & board.by_color(c));
        let kinds = pawn_kinds(pawns);
        kinds.map(|by_color| {
            let mut names: Vec<String> = Color::ALL
                .iter()
                .flat_map(|&c| {
                    by_color[slot(c)]
                        .into_iter()
                        .map(move |s| format!("{c:?}{s}"))
                })
                .collect();
            names.sort();
            names
        })
    }

    #[test]
    fn passed_isolated_and_doubled_pawns() {
        // White a2, b2 (next to each other), d4 and d5 (doubled), h2; Black b7, d6, g7. Each
        // pawn has a rival pawn ahead on its file or a neighbouring one: b7 against a2 and b2, d6
        // against d4 and d5, g7 against h2, and the other way round. None is passed.
        let kinds = kinds_of("4k3/1p4p1/3p4/3P4/3P4/8/PP5P/4K3 w - - 0 1");
        assert_eq!(kinds[0], Vec::<String>::new());
        // isolated: a2 and b2 protect each other's file; d4, d5, h2, b7, d6 and g7 have no pawn
        // of their color on a neighbouring file
        assert_eq!(
            kinds[1],
            ["Blackb7", "Blackd6", "Blackg7", "Whited4", "Whited5", "Whiteh2"]
        );
        assert_eq!(kinds[2], ["Whited4", "Whited5"]);
    }

    #[test]
    fn a_pawn_with_nothing_ahead_in_three_files_is_passed() {
        // White e5 has no black pawn ahead on the d, e or f files; Black a7 and c6 have no white
        // pawn below them on the files next to theirs. Nobody has a neighbour of its own color.
        let kinds = kinds_of("4k3/p7/2p5/4P3/8/8/8/4K3 w - - 0 1");
        assert_eq!(kinds[0], ["Blacka7", "Blackc6", "Whitee5"]);
        assert_eq!(kinds[1], ["Blacka7", "Blackc6", "Whitee5"]);
        assert_eq!(kinds[2], Vec::<String>::new());
    }

    #[test]
    fn the_start_position_has_its_pieces_in_the_block_of_the_castled_king_and_no_pawn_structure() {
        let (entries, rival_bucket) =
            encode_kpz(&position_from_fen(crate::board::START_FEN).unwrap()).unwrap();
        // Both kings on e1/e8: block 2. The h8 rook of the rival comes first, as in `encode`.
        assert_eq!(rival_bucket, 2);
        assert_eq!(entries.len(), 32 + DENSE_INPUTS);
        assert_eq!(entries[0].0, 2 * 768 + 384 + 3 * 64 + 7);
        assert_eq!(entries[32].0, DENSE_BASE);
    }

    #[test]
    fn the_king_zone_counts_the_attacked_squares_of_each_king() {
        // The black rook on e5 attacks e1 (the white king) and e2, two squares of the white zone;
        // nothing of White reaches the zone of the black king.
        let pos = position_from_fen("4k3/8/8/4r3/8/8/8/4K3 w - - 0 1").unwrap();
        let values = dense(&pos);
        assert_eq!(values[THREAT_INPUTS], (2.0f64 / 9.0) as f32);
        assert_eq!(values[THREAT_INPUTS + 1], 0.0);
    }

    #[test]
    fn more_than_32_pieces_is_an_error_not_a_panic() {
        let fen = "rnbqkbnr/pppppppp/pppppppp/8/8/PPPPPPPP/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let error = encode_kpz(&position_from_fen(fen).unwrap()).err().unwrap();
        assert!(error.contains("too many"), "{error}");
    }
}
