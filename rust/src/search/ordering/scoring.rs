//! Scores of captures and promotions: MVV-LVA for the main search, gain for the quiescence search.

use arrayvec::ArrayVec;
use shakmaty::{Move, MoveList, Role};

use super::picker::{MAX_MOVES, ORDER_BITS};
use crate::board::is_noisy;

fn piece_order(role: Role) -> i32 {
    role as i32
}

/// Most-Valuable-Victim / Least-Valuable-Attacker score of a capture or promotion, with what a
/// promotion gains added (0 for quiet moves).
pub fn mvv_lva_score(m: &Move) -> i32 {
    if is_noisy(m) {
        noisy_score(m)
    } else {
        0
    }
}

/// Score of a move of the quiescence search: ten times what it wins (the victim plus what a pawn
/// gains by promoting) minus the attacker, in the units of [`mvv_lva_score`]. Queening without
/// capture is `10 * (5 - 1) - 1 = 39`, between `NxR` (38) and `PxQ` (49).
fn noisy_score(m: &Move) -> i32 {
    let victim = match *m {
        Move::Normal {
            capture: Some(role),
            ..
        } => piece_order(role),
        Move::EnPassant { .. } => piece_order(Role::Pawn),
        _ => 0,
    };
    let promotion = m
        .promotion()
        .map_or(0, |role| piece_order(role) - piece_order(Role::Pawn));
    10 * (victim + promotion) - piece_order(m.role())
}

/// The captures and promotions of a position handed out most valuable first, selecting each move
/// when asked so a node that cuts early never orders the rest. Equal scores keep the incoming
/// order: the key carries the position before selecting, so keys never tie and the selection
/// gives the order of a stable sort.
pub struct NoisyPicker<'a> {
    moves: &'a mut MoveList,
    keys: ArrayVec<i32, MAX_MOVES>,
    cursor: usize,
}

impl<'a> NoisyPicker<'a> {
    /// A picker of `moves` yet to be scored with [`NoisyPicker::score`], where it stands:
    /// returning a scored one would copy its 1 KB.
    #[inline(always)]
    pub fn unscored(moves: &'a mut MoveList) -> NoisyPicker<'a> {
        NoisyPicker {
            moves,
            keys: ArrayVec::new(),
            cursor: 0,
        }
    }

    /// Give every move its key, once, before the first is asked for.
    pub fn score(&mut self) {
        let keys = self.moves.iter().enumerate().map(|(incoming, m)| {
            (noisy_score(m) << ORDER_BITS) | (MAX_MOVES - 1 - incoming) as i32
        });
        self.keys.extend(keys);
    }
}

impl Iterator for NoisyPicker<'_> {
    type Item = Move;

    fn next(&mut self) -> Option<Move> {
        if self.cursor >= self.moves.len() {
            return None;
        }
        let mut best = self.cursor;
        for i in self.cursor + 1..self.moves.len() {
            if self.keys[i] > self.keys[best] {
                best = i;
            }
        }
        self.moves.swap(self.cursor, best);
        self.keys.swap(self.cursor, best);
        self.cursor += 1;
        Some(self.moves[self.cursor - 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{is_noisy, noisy_moves};
    use crate::search::ordering::test_support::position;
    use shakmaty::{CastlingMode, Position};

    #[test]
    fn mvv_lva_scores_promotions_captures_and_quiet_moves() {
        let pos = position("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
        let score_of = |uci: &str| {
            let m = pos
                .legal_moves()
                .into_iter()
                .find(|m| m.to_uci(CastlingMode::Standard).to_string() == uci)
                .unwrap();
            mvv_lva_score(&m)
        };
        assert_eq!(score_of("a7a8q"), 39);
        assert_eq!(score_of("a7b8q"), 79);
        assert_eq!(score_of("e1e2"), 0);
    }

    #[test]
    fn the_quiescence_tries_the_biggest_gain_first() {
        // Capturing and queening (79), pawn takes queen (49) and queening alone (39), among others.
        let pos = position("1r2k3/P7/8/3q4/2P1N3/8/8/4K3 w - - 0 1");
        let mut moves = MoveList::new();
        noisy_moves(&pos, &mut moves);
        let mut picker = NoisyPicker::unscored(&mut moves);
        picker.score();
        let ordered: Vec<Move> = picker.collect();
        let names: Vec<String> = ordered
            .iter()
            .map(|m| m.to_uci(CastlingMode::Standard).to_string())
            .collect();
        let at = |uci: &str| names.iter().position(|n| n == uci).unwrap();
        assert_eq!(names[0], "a7b8q", "{names:?}");
        assert!(at("c4d5") < at("a7a8q"), "{names:?}");
        assert!(ordered
            .windows(2)
            .all(|w| noisy_score(&w[0]) >= noisy_score(&w[1])));
        assert!(ordered.iter().all(is_noisy), "{names:?}");
    }
}
