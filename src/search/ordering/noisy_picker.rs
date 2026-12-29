//! The move picker of the quiescence search: captures and promotions by MVV-LVA gain.

use arrayvec::ArrayVec;

use super::keys::select;
use super::mvv_lva_score;
use crate::board::{Move, MoveList, Position, MAX_MOVES};

/// The captures and promotions of a position handed out most valuable first, selecting each move
/// lazily from pooled buffers so quiescence recursion frames stay small.
pub struct NoisyPicker<'a> {
    moves: &'a mut MoveList,
    scores: &'a mut ArrayVec<i16, MAX_MOVES>,
    cursor: usize,
}

impl<'a> NoisyPicker<'a> {
    /// A picker borrowing `moves` and `scores` from the quiescence pool.
    #[inline(always)]
    pub fn unscored(
        moves: &'a mut MoveList,
        scores: &'a mut ArrayVec<i16, MAX_MOVES>,
    ) -> NoisyPicker<'a> {
        scores.clear();
        NoisyPicker {
            moves,
            scores,
            cursor: 0,
        }
    }

    /// Score every move by MVV-LVA once before selection starts.
    pub fn score(&mut self, pos: &Position) {
        self.scores
            .extend(self.moves.iter().map(|&m| mvv_lva_score(pos, m) as i16));
    }
}

impl Iterator for NoisyPicker<'_> {
    type Item = Move;

    fn next(&mut self) -> Option<Move> {
        if self.cursor >= self.moves.len() {
            return None;
        }
        let m = select(self.moves, self.scores, self.cursor);
        self.cursor += 1;
        Some(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{is_noisy, noisy_moves, uci_string};
    use crate::search::ordering::test_support::position;

    #[test]
    fn the_quiescence_tries_the_biggest_gain_first() {
        // Capturing and queening (79), pawn takes queen (49) and queening alone (39), among others.
        let pos = position("1r2k3/P7/8/3q4/2P1N3/8/8/4K3 w - - 0 1");
        let mut moves = MoveList::new();
        let mut scores = ArrayVec::new();
        noisy_moves(&pos, &mut moves);
        let mut picker = NoisyPicker::unscored(&mut moves, &mut scores);
        picker.score(&pos);
        let ordered: Vec<Move> = picker.collect();
        let names: Vec<String> = ordered.iter().copied().map(uci_string).collect();
        let at = |uci: &str| names.iter().position(|n| n == uci).unwrap();
        assert_eq!(names[0], "a7b8q", "{names:?}");
        assert!(at("c4d5") < at("a7a8q"), "{names:?}");
        assert!(ordered
            .windows(2)
            .all(|w| mvv_lva_score(&pos, w[0]) >= mvv_lva_score(&pos, w[1])));
        assert!(ordered.iter().copied().all(is_noisy), "{names:?}");
    }
}
