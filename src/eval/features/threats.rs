//! The five dense threat inputs: the best capture of each side, the pieces en prise
//! of each side and whether the mover is in check. They are computed from the board at every
//! evaluation and only reach the mover's half of the accumulator. `docs/RESULTS.md` has the
//! SPRT that decided them (`sp_threats_both_vs_both_opt`).

use shakmaty::attacks::{
    bishop_attacks, king_attacks, knight_attacks, queen_attacks, rook_attacks,
};
use shakmaty::{Bitboard, Board, Chess, Color, File, Position};

/// Dense threat inputs: two best capture gains, two en-prise counts and the check flag.
pub const THREAT_INPUTS: usize = 5;
const GAIN_SCALE: f64 = 9.0;
const EN_PRISE_SCALE: f64 = 4.0;

/// The squares the pieces of one side attack, own pieces included (so also the squares it
/// defends), by class of the attackers that can win something over a defended piece.
pub(super) struct Attacks {
    pawns: Bitboard,
    /// Knights and bishops.
    minors: Bitboard,
    rooks: Bitboard,
    /// Every attacker, the queens and the king with them.
    pub(super) all: Bitboard,
}

/// What `side` attacks. Pawns by shifting the whole set, each other piece by its attack table.
pub(super) fn attacked_by(board: &Board, side: Color) -> Attacks {
    let occupied = board.occupied();
    let mine = board.by_color(side);
    let pawns = (board.pawns() & mine).0;
    let (towards_h, towards_a) = if side == Color::White {
        (pawns << 9, pawns << 7)
    } else {
        (pawns >> 7, pawns >> 9)
    };
    let pawns = Bitboard(
        (towards_h & !Bitboard::from(File::A).0) | (towards_a & !Bitboard::from(File::H).0),
    );
    let mut minors = Bitboard::EMPTY;
    for from in board.knights() & mine {
        minors |= knight_attacks(from);
    }
    for from in board.bishops() & mine {
        minors |= bishop_attacks(from, occupied);
    }
    let mut rooks = Bitboard::EMPTY;
    for from in board.rooks() & mine {
        rooks |= rook_attacks(from, occupied);
    }
    let mut queens = Bitboard::EMPTY;
    for from in board.queens() & mine {
        queens |= queen_attacks(from, occupied);
    }
    let king = king_attacks(board.king_of(side).expect("a king per side"));
    Attacks {
        pawns,
        minors,
        rooks,
        all: pawns | minors | rooks | queens | king,
    }
}

/// What `attacker` can win at once: the best gain over the pieces (kings aside) of the other side
/// that it attacks, and how many of them it wins something on. A piece gains its value when no
/// piece defends it, else its value minus that of the cheapest attacker when that is positive.
/// Attacks are those on the board as it stands: no x-rays, pins or en passant. `attacks` are those
/// of `attacker` and `defences` the squares the other side attacks.
fn en_prise(board: &Board, attacker: Color, attacks: &Attacks, defences: Bitboard) -> (i32, i32) {
    let targets = board.by_color(!attacker) & !board.kings() & attacks.all;
    let free = targets & !defences;
    let defended = targets & defences;
    let (pawns, rooks, queens) = (board.pawns(), board.rooks(), board.queens());
    let minors = board.knights() | board.bishops();
    // The pieces something is won on, by gain from the largest: an undefended piece is worth its
    // value, a defended one its value minus the cheapest class that attacks it.
    let by_gain = [
        (9, free & queens),
        (8, defended & queens & attacks.pawns),
        (6, defended & queens & attacks.minors),
        (5, free & rooks),
        (
            4,
            defended & ((rooks & attacks.pawns) | (queens & attacks.rooks)),
        ),
        (3, free & minors),
        (
            2,
            defended & ((minors & attacks.pawns) | (rooks & attacks.minors)),
        ),
        (1, free & pawns),
    ];
    let mut best = 0;
    let mut won = Bitboard::EMPTY;
    for (gain, set) in by_gain {
        if best == 0 && set.any() {
            best = gain;
        }
        won |= set;
    }
    (best, won.count() as i32)
}

/// Exact `1/128` fixed-point values matching `((gain as f64 / 9.0) as f32 * 128.0).round() as i32`.
const GAIN_Q128: [i32; 10] = [0, 14, 28, 43, 57, 71, 85, 100, 114, 128];

/// The five threat inputs already quantized to `1/128` integer steps, avoiding float round-trips
/// in the hot evaluation path.
pub(in crate::eval) fn threats_q128(pos: &Chess) -> [i32; THREAT_INPUTS] {
    let (mover_attacks, opponent_attacks) = attacks_of_both(pos);
    let mover = pos.turn();
    let board = pos.board();
    let (mover_gain, mover_count) = en_prise(board, mover, &mover_attacks, opponent_attacks.all);
    let (opponent_gain, opponent_count) =
        en_prise(board, !mover, &opponent_attacks, mover_attacks.all);
    let king = board.king_of(mover).expect("a king per side");
    [
        GAIN_Q128[mover_gain as usize],
        GAIN_Q128[opponent_gain as usize],
        mover_count * 32,
        opponent_count * 32,
        if opponent_attacks.all.contains(king) {
            128
        } else {
            0
        },
    ]
}

/// The threat inputs: the mover's best capture, the opponent's, the pieces each side has en prise
/// to the other, and whether the mover is in check.
pub(super) fn threats(pos: &Chess) -> [f32; THREAT_INPUTS] {
    let (mover_attacks, opponent_attacks) = attacks_of_both(pos);
    threats_from(pos, &mover_attacks, &opponent_attacks)
}

/// What the side to move attacks and what its opponent does, in that order.
pub(super) fn attacks_of_both(pos: &Chess) -> (Attacks, Attacks) {
    let board = pos.board();
    (
        attacked_by(board, pos.turn()),
        attacked_by(board, !pos.turn()),
    )
}

/// The threat inputs from the attacks of the mover and of its opponent (see [`attacks_of_both`]).
pub(super) fn threats_from(
    pos: &Chess,
    mover_attacks: &Attacks,
    opponent_attacks: &Attacks,
) -> [f32; THREAT_INPUTS] {
    let mover = pos.turn();
    let board = pos.board();
    let (mover_gain, mover_count) = en_prise(board, mover, mover_attacks, opponent_attacks.all);
    let (opponent_gain, opponent_count) =
        en_prise(board, !mover, opponent_attacks, mover_attacks.all);
    let king = board.king_of(mover).expect("a king per side");
    [
        f64::from(mover_gain) / GAIN_SCALE,
        f64::from(opponent_gain) / GAIN_SCALE,
        f64::from(mover_count) / EN_PRISE_SCALE,
        f64::from(opponent_count) / EN_PRISE_SCALE,
        if opponent_attacks.all.contains(king) {
            1.0
        } else {
            0.0
        },
    ]
    .map(|value| value as f32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::START_FEN;
    use crate::board::{least_valuable_attacker, piece_value, position_from_fen};

    /// The five threat inputs of a position, in order.
    fn threat_values(fen: &str) -> [f32; THREAT_INPUTS] {
        threats(&position_from_fen(fen).unwrap())
    }

    /// The inputs are the values worked out by hand, rounded to `f32`.
    fn assert_rounded(actual: &[f32], wanted: &[f64]) {
        for (a, w) in actual.iter().zip(wanted) {
            assert_eq!(*a, *w as f32, "{actual:?} != {wanted:?}");
        }
    }

    #[test]
    fn an_undefended_piece_gains_its_whole_value() {
        // the pawn on e4 takes the queen; the queen takes the pawn
        let values = threat_values("4k3/8/8/3q4/4P3/8/8/4K3 w - - 0 1");
        assert_rounded(&values, &[1.0, 1.0 / 9.0, 0.25, 0.25, 0.0]);
    }

    #[test]
    fn a_defended_piece_gains_the_difference_with_the_cheapest_attacker() {
        // the pawn takes a rook that a pawn defends: 5 - 1
        let values = threat_values("4k3/8/4p3/3r4/4P3/8/8/4K3 w - - 0 1");
        assert_rounded(&values, &[4.0 / 9.0, 0.0, 0.25, 0.0, 0.0]);
    }

    #[test]
    fn a_check_sets_the_flag_and_the_king_can_take_what_is_undefended() {
        let values = threat_values("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1");
        assert_rounded(&values, &[5.0 / 9.0, 0.0, 0.25, 0.0, 1.0]);
    }

    /// The definition piece by piece, which the bitboard algebra of `en_prise` must give.
    fn en_prise_piece_by_piece(board: &Board, attacker: Color) -> (i32, i32) {
        let occupied = board.occupied();
        let defences = attacked_by(board, !attacker).all;
        let (mut best, mut count) = (0, 0);
        for square in board.by_color(!attacker) & !board.kings() {
            let Some((cheapest, _)) = least_valuable_attacker(board, square, attacker, occupied)
            else {
                continue;
            };
            let target = piece_value(board.role_at(square).expect("occupied"));
            let gain = if defences.contains(square) {
                target - piece_value(cheapest)
            } else {
                target
            };
            if gain > 0 {
                best = best.max(gain);
                count += 1;
            }
        }
        (best, count)
    }

    #[test]
    fn the_class_maps_give_what_the_pieces_give_one_by_one() {
        // Playouts that take the move at a fixed stride.
        let fens = [
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            START_FEN,
        ];
        for fen in fens {
            for stride in 1..8 {
                let mut pos = position_from_fen(fen).unwrap();
                for ply in 0..80 {
                    let board = pos.board();
                    for side in Color::ALL {
                        let attacks = attacked_by(board, side);
                        let defences = attacked_by(board, !side).all;
                        assert_eq!(
                            en_prise(board, side, &attacks, defences),
                            en_prise_piece_by_piece(board, side),
                            "{fen} stride {stride} ply {ply}"
                        );
                    }
                    assert_eq!(threats(&pos)[4] == 1.0, pos.is_check());
                    assert_eq!(
                        threats_q128(&pos),
                        threats(&pos).map(|v| (v * 128.0).round() as i32),
                        "{fen} stride {stride} ply {ply}"
                    );
                    let moves = pos.legal_moves();
                    if moves.is_empty() {
                        break;
                    }
                    pos.play_unchecked(moves[(ply * stride + stride) % moves.len()]);
                }
            }
        }
    }
}
