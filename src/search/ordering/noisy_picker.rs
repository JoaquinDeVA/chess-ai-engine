//! The move picker of the quiescence search: captures and promotions by gain.

use arrayvec::ArrayVec;
use shakmaty::{Move, MoveList};

use super::keys::{select, MAX_MOVES, ORDER_BITS};
use super::mvv_lva_score;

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
            (mvv_lva_score(m) << ORDER_BITS) | (MAX_MOVES - 1 - incoming) as i32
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
        let m = select(self.moves, &mut self.keys, self.cursor);
        self.cursor += 1;
        Some(m)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{is_noisy, noisy_moves};
    use crate::search::ordering::test_support::position;
    use shakmaty::CastlingMode;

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
            .all(|w| mvv_lva_score(&w[0]) >= mvv_lva_score(&w[1])));
        assert!(ordered.iter().all(is_noisy), "{names:?}");
    }
}
