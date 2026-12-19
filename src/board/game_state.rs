//! A game in progress: the position, its history and whether it is over.

use shakmaty::{Chess, Color, Move, Position, Role};

use super::zobrist::zobrist_after_null;
use super::{has_legal_move, parse_move, position_from_fen, zobrist, zobrist_after_move, Key};

/// Halfmoves without a capture or pawn move at which the game is drawn.
pub(crate) const FIFTY_MOVE_HALFMOVES: u32 = 100;

/// The result of a finished game.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    Won(Color),
    Drawn,
}

/// A position together with the keys of the positions since the last irreversible move.
pub struct GameState {
    pos: Chess,
    keys: Vec<Key>,
    irreversible_from: usize,
    has_repeated: bool,
    undo_stack: Vec<Undo>,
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

#[derive(Clone)]
struct Undo {
    pos: Chess,
    irreversible_from: usize,
    has_repeated: bool,
}

impl GameState {
    /// A state whose history is just the position itself.
    pub(crate) fn new(pos: Chess) -> GameState {
        let mut keys = Vec::with_capacity(256);
        keys.push(zobrist(&pos));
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
    pub fn pos(&self) -> &Chess {
        &self.pos
    }

    /// Side to move.
    pub fn turn(&self) -> Color {
        self.pos.turn()
    }

    /// Key for the transposition table.
    pub(crate) fn key(&self) -> Key {
        *self.keys.last().expect("the history is never empty")
    }

    /// Whether some position of the history since the last irreversible move occurred twice.
    pub(crate) fn has_repeated(&self) -> bool {
        self.has_repeated
    }

    /// Play a legal move, extending the history.
    pub(crate) fn apply(&mut self, m: Move) {
        let (key, had_legal_ep, preplayed) =
            zobrist_after_move(&self.pos, self.keys[self.keys.len() - 1], &m);
        self.apply_precomputed(m, key, had_legal_ep, preplayed);
    }

    /// Like apply, reusing the key, previous en-passant flag, and (when already cloned) child
    /// position computed by [`zobrist_after_move`].
    pub(crate) fn apply_precomputed(
        &mut self,
        m: Move,
        key: Key,
        had_legal_ep: bool,
        preplayed: Option<Chess>,
    ) {
        let rights = self.pos.castles().castling_rights();
        let zeroing = m.role() == Role::Pawn || m.is_capture();
        let previous = match preplayed {
            Some(child) => std::mem::replace(&mut self.pos, child),
            None => {
                let prev = self.pos.clone();
                self.pos.play_unchecked(m);
                prev
            }
        };
        debug_assert_eq!(
            key,
            zobrist(&self.pos),
            "the key is not that of the position"
        );
        let irreversible =
            zeroing || had_legal_ep || self.pos.castles().castling_rights() != rights;
        self.push(previous, key, irreversible);
    }

    /// Pass the turn (a null move): the same position with the other side to move and no en passant
    /// square. It extends the history like a reversible move. Must not be used when the side to
    /// move is in check.
    pub(crate) fn apply_null(&mut self) {
        let key = zobrist_after_null(&self.pos, self.key());
        let passed = self
            .pos
            .clone()
            .swap_turn()
            .or_else(shakmaty::PositionError::ignore_too_much_material)
            .expect("a null move is only played when the side to move is not in check");
        let previous = std::mem::replace(&mut self.pos, passed);
        self.push(previous, key, false);
    }

    /// Extend the history with `key`, the position after a move from `previous`; an irreversible
    /// move starts the history over.
    fn push(&mut self, previous: Chess, key: Key, irreversible: bool) {
        self.undo_stack.push(Undo {
            pos: previous,
            irreversible_from: self.irreversible_from,
            has_repeated: self.has_repeated,
        });
        if irreversible {
            self.irreversible_from = self.keys.len();
            self.has_repeated = false;
        } else {
            self.has_repeated = self.has_repeated || self.occurred_before(key);
        }
        self.keys.push(key);
    }

    /// Whether `key`, the position about to follow the last of the history, is already in it. Every
    /// ply changes the side to move, which the key includes, so only every second position back
    /// can match.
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
        let previous = self.undo_stack.pop().expect("undo without a move");
        self.pos = previous.pos;
        self.irreversible_from = previous.irreversible_from;
        self.has_repeated = previous.has_repeated;
    }

    /// Whether the game is over and who won, given the legal moves of the position.
    ///
    /// `None`: not over.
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

    /// Like [`GameState::outcome`] for a side to move that is not in check, which can only draw,
    /// without listing its moves.
    pub(crate) fn is_drawn_out_of_check(&self) -> bool {
        self.drawn_by_rule() || !has_legal_move(&self.pos)
    }

    /// Draws that do not depend on the legal moves.
    fn drawn_by_rule(&self) -> bool {
        self.pos.is_insufficient_material()
            || self.pos.halfmoves() >= FIFTY_MOVE_HALFMOVES
            || self.occurred_three_times()
    }

    /// Whether the current position has occurred three times.
    fn occurred_three_times(&self) -> bool {
        // Without a repeated position nothing can occur three times.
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
        // A repetition, so the history matters and not only the last position.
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
        assert_eq!(s.key(), zobrist(s.pos()));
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
        let start = START_FEN;
        let after_seven = GameState::from_moves(start, &shuffle[..7]).unwrap();
        // f6g8 would reach the start a third time, but until it is played the game goes on
        assert_eq!(outcome_of(&after_seven), None);
        let after_eight = GameState::from_moves(start, &shuffle).unwrap();
        assert_eq!(outcome_of(&after_eight), Some(Outcome::Drawn));
        let after_four = GameState::from_moves(start, &shuffle[..4]).unwrap();
        assert_eq!(outcome_of(&after_four), None);
    }

    #[test]
    fn a_null_move_extends_the_history_like_a_reversible_move() {
        let mut s = state(START_FEN);
        let before = s.key();
        s.apply_null();
        assert_eq!(s.turn(), Color::Black);
        assert_ne!(s.key(), before);
        // passing twice in a row repeats the first position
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
        // A king move, reversible but for the capture it gives up.
        s.play_moves(&["e8d8".into()]).unwrap();
        assert_eq!(s.irreversible_from, 2);
    }

    #[test]
    fn losing_a_castling_right_to_a_rook_capture_starts_the_history_over() {
        let mut s = state("r3k3/8/8/8/8/8/8/R3K3 w Qq - 0 1");
        let rights = s.pos().castles().castling_rights();
        s.play_moves(&["a1a8".into()]).unwrap();
        assert_ne!(s.pos().castles().castling_rights(), rights);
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
