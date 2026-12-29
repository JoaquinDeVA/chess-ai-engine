//! History heuristics: how often quiet moves caused a cut-off, alone and after the opponent's move.

use crate::board::{move_id, Color, Move, MoveId, Position};
use crate::search::params;

/// Origin and target squares: 64 by 64.
const SQUARE_PAIRS: usize = 64 * 64;

/// The scores of a thread-local history table: plain `i16` with zero cross-core atomic contention.
#[derive(Clone)]
struct Scores(Box<[i16]>);

impl Scores {
    fn new(len: usize) -> Scores {
        // SAFETY: all-zero bytes are valid `i16` values.
        Scores(unsafe { Box::<[i16]>::new_zeroed_slice(len).assume_init() })
    }

    fn clear(&mut self) {
        self.0.fill(0);
    }
}

impl std::ops::Deref for Scores {
    type Target = [i16];

    fn deref(&self) -> &[i16] {
        &self.0
    }
}

impl std::ops::DerefMut for Scores {
    fn deref_mut(&mut self) -> &mut [i16] {
        &mut self.0
    }
}

/// How often each quiet move (by mover, origin and target) caused a cut-off, weighted by depth.
/// Each thread owns its own copy so Lazy SMP helpers never ping-pong cache lines on cutoffs.
#[derive(Clone)]
pub struct History {
    scores: Scores,
}

impl Default for History {
    fn default() -> History {
        History {
            scores: Scores::new(2 * SQUARE_PAIRS),
        }
    }
}

impl History {
    fn slot(color: Color, id: MoveId) -> usize {
        // The pair of squares, without the promotion: promotions are noisy, so history never sees them.
        color.index() * SQUARE_PAIRS + id.square_pair()
    }

    pub fn clear(&mut self) {
        self.scores.clear();
    }

    pub fn score(&self, color: Color, id: MoveId) -> i32 {
        i32::from(self.scores[History::slot(color, id)])
    }

    /// A quiet move caused a cut-off with `depth` plies left.
    pub fn reward(&mut self, color: Color, m: Move, depth: i32) {
        self.add(color, m, depth * depth);
    }

    /// A quiet move was tried before the one that cut, and failed to.
    pub fn penalize(&mut self, color: Color, m: Move, depth: i32) {
        self.add(color, m, -depth * depth);
    }

    /// Move the score towards the bonus, the more slowly the closer it is to `history_bound`
    /// (history gravity): the scores stay inside `±history_bound` with no halving of the table.
    fn add(&mut self, color: Color, m: Move, amount: i32) {
        apply_gravity(&mut self.scores[History::slot(color, move_id(m))], amount);
    }
}

/// Move `*score` toward `amount` using history gravity, keeping it strictly inside
/// `±history_bound` (and clamped to `i16` when tuning pushes the bound above `i16::MAX`)
/// in O(1) without table-wide halving sweeps.
fn apply_gravity(score: &mut i16, amount: i32) {
    let bound = params::history_bound();
    let amount = amount.clamp(-bound, bound);
    let old = i32::from(*score);
    let decay = (i64::from(old) * i64::from(amount.abs()) / i64::from(bound)) as i32;
    let next = (old + amount - decay).clamp(i32::from(i16::MIN), i32::from(i16::MAX));
    *score = next as i16;
}

/// Piece-and-target squares: 6 roles by 64 squares.
pub const PIECE_TO: usize = 6 * 64;

/// Index of a move by the piece that moves (from `pos`) and where it lands.
#[inline(always)]
pub fn piece_to(pos: &Position, m: Move) -> usize {
    pos.mover_role(m).index() * 64 + m.to().index()
}

/// How often a quiet move (piece and target) caused a cut-off right after the opponent's move
/// (piece and target), weighted by depth. Thread-local like [`History`].
#[derive(Clone)]
pub struct ContinuationHistory {
    scores: Scores,
}

impl Default for ContinuationHistory {
    fn default() -> ContinuationHistory {
        ContinuationHistory {
            scores: Scores::new(2 * PIECE_TO * PIECE_TO),
        }
    }
}

impl ContinuationHistory {
    fn slot(color: Color, previous: usize, pt: usize) -> usize {
        (color.index() * PIECE_TO + previous) * PIECE_TO + pt
    }

    pub fn clear(&mut self) {
        self.scores.clear();
    }

    pub fn score(&self, color: Color, previous: usize, pt: usize) -> i32 {
        i32::from(self.scores[ContinuationHistory::slot(color, previous, pt)])
    }

    /// A quiet move caused a cut-off with `depth` plies left, right after the move `previous`.
    pub fn reward(&mut self, color: Color, previous: usize, pt: usize, depth: i32) {
        let idx = ContinuationHistory::slot(color, previous, pt);
        apply_gravity(&mut self.scores[idx], depth * depth);
    }

    /// A quiet move was tried before the one that cut after `previous`, and failed to.
    pub fn penalize(&mut self, color: Color, previous: usize, pt: usize, depth: i32) {
        let idx = ContinuationHistory::slot(color, previous, pt);
        apply_gravity(&mut self.scores[idx], -depth * depth);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{Role, Square};
    use crate::search::ordering::test_support::quiet;

    #[test]
    fn history_scores_each_color_apart_and_clears() {
        let c = quiet(Square::A2, Square::A3);
        let mut history = History::default();
        assert_eq!(
            size_of_val(&*history.scores),
            2 * SQUARE_PAIRS * size_of::<i16>()
        );
        history.reward(Color::White, c, 4);
        assert!(history.score(Color::White, move_id(c)) > 0);
        assert_eq!(
            history.score(Color::Black, move_id(c)),
            0,
            "the colors have their own scores"
        );
        history.clear();
        assert_eq!(history.score(Color::White, move_id(c)), 0);
    }

    #[test]
    fn history_gravity_clamps_huge_bonuses_without_flipping_sign() {
        let c = quiet(Square::A2, Square::A3);
        let mut history = History::default();
        let bound = params::history_bound();
        let expected = bound.min(i32::from(i16::MAX));
        history.reward(Color::White, c, 200);
        assert_eq!(history.score(Color::White, move_id(c)), expected);
        history.penalize(Color::White, c, 200);
        assert_eq!(history.score(Color::White, move_id(c)), -expected);

        let mut score = i16::MAX;
        apply_gravity(&mut score, i32::MAX);
        assert_eq!(i32::from(score), expected);
        let mut score = i16::MIN;
        apply_gravity(&mut score, i32::MIN);
        assert_eq!(i32::from(score), -expected);
    }

    #[test]
    fn continuation_history_uses_gravity_and_penalties() {
        let prev = Role::Knight.index() * 64 + Square::F6.index();
        let c = Role::Knight.index() * 64 + Square::C3.index();
        let mut cont = ContinuationHistory::default();
        assert_eq!(
            size_of_val(&*cont.scores),
            2 * PIECE_TO * PIECE_TO * size_of::<i16>()
        );
        let bound = params::history_bound();
        cont.reward(Color::White, prev, c, 200);
        assert_eq!(cont.score(Color::White, prev, c), bound);
        cont.penalize(Color::White, prev, c, 10);
        assert!(cont.score(Color::White, prev, c) < bound);
        cont.penalize(Color::White, prev, c, 200);
        assert_eq!(cont.score(Color::White, prev, c), -bound);
    }
}
