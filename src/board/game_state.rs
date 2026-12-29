//! A game in progress: the position, its history, and whether it is over.

use super::mv::Move;
use super::position::{Position, UndoInfo};
use super::types::{Color, Role};
use super::zobrist::Key;
use super::{parse_move, position_from_fen};

/// Halfmoves without a capture or pawn move at which the game is drawn.
pub(crate) const FIFTY_MOVE_HALFMOVES: u32 = 100;

/// The result of a finished game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Won(Color),
    Drawn,
}

#[derive(Clone, Copy)]
struct GameUndo {
    mv: Option<Move>,
    undo: UndoInfo,
    irreversible_from: usize,
    has_repeated: bool,
}

/// A position together with the keys of the positions since the last irreversible move.
pub struct GameState {
    pos: Position,
    keys: Vec<Key>,
    irreversible_from: usize,
    has_repeated: bool,
    undo_stack: Vec<GameUndo>,
}

/// A clone keeps room to search from it without reallocating.
impl Clone for GameState {
    fn clone(&self) -> GameState {
        let mut keys = Vec::with_capacity(self.keys.len() + 256);
        keys.extend_from_slice(&self.keys);
        let mut undo_stack = Vec::with_capacity(self.undo_stack.len() + 128);
        undo_stack.extend_from_slice(&self.undo_stack);
        GameState {
            pos: self.pos.clone(),
            keys,
            irreversible_from: self.irreversible_from,
            has_repeated: self.has_repeated,
            undo_stack,
        }
    }
}

impl GameState {
    /// A state whose history is just the position itself.
    pub(crate) fn new(pos: Position) -> GameState {
        let mut keys = Vec::with_capacity(256);
        keys.push(pos.key());
        GameState {
            keys,
            pos,
            irreversible_from: 0,
            has_repeated: false,
            undo_stack: Vec::with_capacity(128),
        }
    }

    /// The state reached from `root_fen` by playing `moves` (UCI), with the history of the game.
    pub fn from_moves(root_fen: &str, moves: &[String]) -> Result<GameState, String> {
        let mut state = GameState::new(position_from_fen(root_fen)?);
        state.play_moves(moves)?;
        Ok(state)
    }

    /// Play `moves` (UCI) as moves of the game: part of its history, not to be taken back.
    pub fn play_moves(&mut self, moves: &[String]) -> Result<(), String> {
        for uci in moves {
            let m = parse_move(&self.pos, uci)?;
            self.apply(m);
        }
        self.undo_stack.clear();
        Ok(())
    }

    /// The position.
    #[inline(always)]
    pub fn pos(&self) -> &Position {
        &self.pos
    }

    /// Side to move.
    #[inline(always)]
    pub fn turn(&self) -> Color {
        self.pos.turn()
    }

    /// Key for the transposition table.
    #[inline(always)]
    pub(crate) fn key(&self) -> Key {
        self.pos.key()
    }

    /// Whether some position of the history since the last irreversible move occurred twice.
    #[inline(always)]
    pub(crate) fn has_repeated(&self) -> bool {
        self.has_repeated
    }

    /// Play a legal move in place, extending the history.
    #[inline]
    pub(crate) fn apply(&mut self, m: Move) {
        let _ = self.apply_detailed(m);
    }

    /// Play a legal move in place, extending the history and returning `(moved_role, captured)`.
    #[inline]
    pub(crate) fn apply_detailed(&mut self, m: Move) -> (Role, Option<Role>) {
        let prev_irreversible = self.irreversible_from;
        let prev_repeated = self.has_repeated;
        let (undo, moved_role, captured) = self.pos.make_move_detailed(m);
        let zeroing = moved_role == Role::Pawn || captured.is_some();
        let key = self.pos.key();
        let irreversible = zeroing || undo.had_legal_ep() || self.pos.castling() != undo.castling();
        self.push(
            Some(m),
            undo,
            key,
            irreversible,
            prev_irreversible,
            prev_repeated,
        );
        (moved_role, captured)
    }

    /// Pass the turn (a null move): same position with the other side to move and no en passant
    /// square. It extends the history like a reversible move. Must not be used when in check.
    pub(crate) fn apply_null(&mut self) {
        let prev_irreversible = self.irreversible_from;
        let prev_repeated = self.has_repeated;
        let undo = self.pos.make_null();
        let key = self.pos.key();
        self.push(None, undo, key, false, prev_irreversible, prev_repeated);
    }

    #[inline(always)]
    fn push(
        &mut self,
        mv: Option<Move>,
        undo: UndoInfo,
        key: Key,
        irreversible: bool,
        prev_irreversible: usize,
        prev_repeated: bool,
    ) {
        self.undo_stack.push(GameUndo {
            mv,
            undo,
            irreversible_from: prev_irreversible,
            has_repeated: prev_repeated,
        });
        if irreversible {
            self.irreversible_from = self.keys.len();
            self.has_repeated = false;
        } else {
            self.has_repeated = self.has_repeated || self.occurred_before(key);
        }
        self.keys.push(key);
    }

    /// Whether `key`, the position about to follow the last of the history, is already in it.
    fn occurred_before(&self, key: Key) -> bool {
        self.keys[self.irreversible_from..]
            .iter()
            .rev()
            .skip(1)
            .step_by(2)
            .any(|&k| k == key)
    }

    /// Take back the last move played with [`GameState::apply`] or [`GameState::apply_null`].
    pub(crate) fn undo(&mut self) {
        self.keys.pop();
        let prev = self.undo_stack.pop().expect("undo without a move");
        match prev.mv {
            Some(m) => self.pos.unmake_move(m, prev.undo),
            None => self.pos.unmake_null(prev.undo),
        }
        self.irreversible_from = prev.irreversible_from;
        self.has_repeated = prev.has_repeated;
    }

    /// Whether the game is over and who won, given the legal moves of the position.
    pub fn outcome(&self, moves: &[Move]) -> Option<Outcome> {
        if moves.is_empty() {
            return Some(if self.pos.is_check() {
                Outcome::Won(!self.pos.turn())
            } else {
                Outcome::Drawn
            });
        }
        self.drawn_by_rule().then_some(Outcome::Drawn)
    }

    /// Like [`GameState::outcome`] for a side to move that is not in check, without listing moves.
    #[cfg(test)]
    pub(crate) fn is_drawn_out_of_check(&self) -> bool {
        self.drawn_by_rule() || !super::has_legal_move(&self.pos)
    }

    pub(crate) fn drawn_by_rule(&self) -> bool {
        self.pos.is_insufficient_material()
            || self.pos.halfmoves() >= FIFTY_MOVE_HALFMOVES
            || self.occurred_three_times()
    }

    fn occurred_three_times(&self) -> bool {
        if !self.has_repeated {
            return false;
        }
        let current = self.key();
        let history = &self.keys[self.irreversible_from..];
        let mut count = 0usize;
        for &k in history.iter().rev().step_by(2) {
            if k == current {
                count += 1;
                if count >= 3 {
                    return true;
                }
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::{legal_moves, START_FEN};

    fn state(fen: &str) -> GameState {
        GameState::new(position_from_fen(fen).unwrap())
    }

    fn outcome_of(s: &GameState) -> Option<Outcome> {
        s.outcome(&legal_moves(s.pos()))
    }

    #[test]
    fn moves_played_later_give_the_game_built_from_scratch() {
        let moves: Vec<String> = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6"
            .split(' ')
            .map(String::from)
            .collect();
        let mut extended = GameState::from_moves(START_FEN, &moves[..3]).unwrap();
        extended.play_moves(&moves[3..]).unwrap();
        let scratch = GameState::from_moves(START_FEN, &moves).unwrap();
        assert_eq!(extended.key(), scratch.key());
        assert_eq!(
            extended.is_drawn_out_of_check(),
            scratch.is_drawn_out_of_check()
        );
        assert!(extended.has_repeated() && scratch.has_repeated());
    }

    #[test]
    fn a_null_move_works_with_more_material_than_a_game_allows() {
        let mut s = state("4k3/8/8/8/8/8/PPPPPPPP/QQQQKQQQ w - - 0 1");
        let before = s.key();
        s.apply_null();
        assert_eq!(s.turn(), Color::Black);
        assert_eq!(s.key(), s.pos().compute_key());
        s.undo();
        assert_eq!(s.key(), before);
    }

    #[test]
    fn mate_stalemate_and_insufficient_material() {
        assert_eq!(
            outcome_of(&state("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 0 1")),
            Some(Outcome::Won(Color::White))
        );
        assert_eq!(
            outcome_of(&state("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1")),
            Some(Outcome::Drawn)
        );
        assert_eq!(
            outcome_of(&state("7k/8/6K1/8/8/8/8/N7 w - - 0 1")),
            Some(Outcome::Drawn)
        );
        assert_eq!(outcome_of(&state("7k/8/6K1/8/8/8/8/R7 w - - 0 1")), None);
        assert_eq!(outcome_of(&state(START_FEN)), None);
    }

    #[test]
    fn the_fifty_move_claim_needs_a_hundred_halfmoves_and_a_legal_move() {
        assert_eq!(outcome_of(&state("7k/8/6K1/8/8/8/8/R7 w - - 99 80")), None);
        assert_eq!(
            outcome_of(&state("7k/8/6K1/8/8/8/8/R7 w - - 100 80")),
            Some(Outcome::Drawn)
        );
        // checkmate wins over the clock
        assert_eq!(
            outcome_of(&state("R5k1/5ppp/8/8/8/8/5PPP/6K1 b - - 100 80")),
            Some(Outcome::Won(Color::White))
        );
    }

    #[test]
    fn threefold_repetition_ends_the_game_at_the_third_occurrence() {
        let shuffle: Vec<String> = "g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8"
            .split(' ')
            .map(String::from)
            .collect();
        let after_seven = GameState::from_moves(START_FEN, &shuffle[..7]).unwrap();
        assert_eq!(outcome_of(&after_seven), None);
        let after_eight = GameState::from_moves(START_FEN, &shuffle).unwrap();
        assert_eq!(outcome_of(&after_eight), Some(Outcome::Drawn));
        let after_four = GameState::from_moves(START_FEN, &shuffle[..4]).unwrap();
        assert_eq!(outcome_of(&after_four), None);
    }

    #[test]
    fn a_null_move_extends_the_history_like_a_reversible_move() {
        let mut s = state(START_FEN);
        let before = s.key();
        s.apply_null();
        assert_eq!(s.turn(), Color::Black);
        assert_ne!(s.key(), before);
        s.apply_null();
        assert_eq!(s.key(), before);
        let moves = legal_moves(s.pos());
        assert!(
            s.outcome(&moves).is_none(),
            "two occurrences are not yet a draw"
        );
        s.undo();
        s.undo();
        assert_eq!(s.key(), before);
    }

    #[test]
    fn a_null_move_does_not_advance_the_fifty_move_clock() {
        let mut s = state("4k3/8/8/8/8/8/8/R3K3 w - - 40 60");
        s.apply_null();
        assert_eq!(s.pos().halfmoves(), 40);
    }

    #[test]
    fn the_expiry_of_an_en_passant_capture_starts_the_history_over() {
        let mut s = state("4k3/8/8/8/3p4/8/4P3/4K3 w - - 0 1");
        s.play_moves(&["e2e4".into()]).unwrap();
        assert_eq!(s.irreversible_from, 1);
        s.play_moves(&["e8d8".into()]).unwrap();
        assert_eq!(s.irreversible_from, 2);
    }

    #[test]
    fn losing_a_castling_right_to_a_rook_capture_starts_the_history_over() {
        let mut s = state("r3k3/8/8/8/8/8/8/R3K3 w Qq - 0 1");
        let rights = s.pos().castling();
        s.play_moves(&["a1a8".into()]).unwrap();
        assert_ne!(s.pos().castling(), rights);
        assert_eq!(s.irreversible_from, 1);
    }

    #[test]
    fn a_null_move_clears_a_legal_en_passant_square_from_the_key() {
        let mut s = state("4k3/8/8/8/3pP3/8/8/4K3 b - e3 0 1");
        s.apply_null();
        assert_eq!(s.pos().maybe_ep_square(), None);
        assert_eq!(s.key(), state("4k3/8/8/8/3pP3/8/8/4K3 w - - 0 1").key());
    }
}
