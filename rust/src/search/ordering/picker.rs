//! The moves of a node handed out one at a time, best first, so a node that cuts on its first
//! moves never orders the rest.
//!
//! The sequence is the one a full sort would give: the table move; the captures that do not lose
//! material (captures and promotions, best MVV-LVA first); the quiet killers;
//! the other quiet moves by history score; and last the captures that lose material. Every key
//! carries the position the move had before sorting, so keys never tie and a selection gives the
//! same order as a stable sort. History scores are read when the picker is built: the subtrees
//! searched while it hands out moves change the history, and the order must not follow them.

use arrayvec::ArrayVec;
use shakmaty::{Chess, Color, Move, MoveList};

use super::{mvv_lva_score, see_ge, ContinuationHistory, History};
use crate::board::{is_noisy, move_id, MoveId};

/// Most moves of a position, the capacity of `MoveList`: a game reaches 218 at most, but a FEN
/// with too much material reaches 270.
pub(super) const MAX_MOVES: usize = 270;
/// Bits of a key that hold the position before sorting.
pub(super) const ORDER_BITS: u32 = 9;
// The position before sorting must fit in those bits.
const _: () = assert!(MAX_MOVES <= 1 << ORDER_BITS);
/// Key of a capture found to lose material, until the last stage hands it out.
const LOSING: i64 = i64::MIN;

#[derive(Clone, Copy)]
enum Stage {
    TableMove,
    GoodCaptures,
    QuietKillers,
    Quiets,
    LosingCaptures,
    /// A list built by the caller, handed out as it is.
    Listed,
}

pub struct MovePicker {
    /// Captures and promotions, then quiet killers, then the other quiet moves, each group in incoming order.
    moves: MoveList,
    /// Selection keys by position in `moves` (those of the quiet killers are not read). Only as
    /// long as the list, so no node clears room it does not use.
    keys: ArrayVec<i64, MAX_MOVES>,
    captures_end: usize,
    killers_end: usize,
    cursor: usize,
    stage: Stage,
    table_move: Option<Move>,
}

/// Key of the move that was `incoming`-th of its group: the higher `score`, the earlier; at equal
/// scores the lower `incoming`.
fn key(score: i32, incoming: usize) -> i64 {
    (i64::from(score) << ORDER_BITS) | (MAX_MOVES - 1 - incoming) as i64
}

impl MovePicker {
    /// The picker of `moves` (the legal moves of the position of `color` to move).
    pub fn new(
        moves: &[Move],
        killers: &[MoveId],
        table_id: Option<MoveId>,
        (history, color): (&History, Color),
        continuation_history: Option<(&ContinuationHistory, usize)>,
    ) -> MovePicker {
        let has_killers = !killers.is_empty();
        let need_id = has_killers || table_id.is_some();
        let mut table_move = None;
        // Group of a move: 0 captures and promotions (killers only hold quiet moves), 1 quiet
        // killers, 2 other quiet moves; the moves go to their group in incoming order. Each move is looked at once: its
        // group and whether it is the (first) table move.
        let mut groups: ArrayVec<u8, MAX_MOVES> = ArrayVec::new();
        let mut starts = [0usize; 4];
        for m in moves {
            let mut is_killer = false;
            if need_id {
                let id = move_id(m);
                is_killer = has_killers && killers.contains(&id);
                if table_move.is_none() && table_id.as_ref() == Some(&id) {
                    table_move = Some(*m);
                }
            }
            let group = if is_noisy(m) {
                0
            } else {
                1 + u8::from(!is_killer)
            };
            groups.push(group);
            starts[usize::from(group) + 1] += 1;
        }
        for g in 0..3 {
            starts[g + 1] += starts[g];
        }
        let mut picker = MovePicker {
            moves: moves.iter().copied().collect(),
            keys: ArrayVec::new(),
            captures_end: starts[1],
            killers_end: starts[2],
            cursor: 0,
            stage: Stage::TableMove,
            table_move,
        };
        let mut next = starts;
        for (m, &group) in moves.iter().zip(&groups) {
            let g = usize::from(group);
            picker.moves[next[g]] = *m;
            next[g] += 1;
        }
        picker.push_keys(0..picker.captures_end, mvv_lva_score);
        let killers = picker.killers_end - picker.captures_end;
        picker.keys.extend(std::iter::repeat_n(0, killers));
        picker.push_keys(picker.killers_end..picker.moves.len(), |m| {
            history.score(color, m)
                + continuation_history.map_or(0, |(cont, previous)| cont.score(color, previous, m))
        });
        picker
    }

    /// Add the keys of the moves in `range`, by `score` and position in the range.
    fn push_keys(&mut self, range: std::ops::Range<usize>, score: impl Fn(&Move) -> i32) {
        let moves = self.moves[range].iter().enumerate();
        self.keys
            .extend(moves.map(|(incoming, m)| key(score(m), incoming)));
    }

    /// The moves in exactly `list`, in that order (the root, which filters and rotates them).
    pub fn replace_with(&mut self, list: MoveList) {
        self.moves = list;
        self.cursor = 0;
        self.stage = Stage::Listed;
    }

    /// Drops the quiet moves still to be handed out that `keep` rejects. It does nothing outside
    /// that stage: killers, captures and a listed picker stay whole.
    pub fn retain_quiets(&mut self, keep: impl Fn(&Move) -> bool) {
        if !matches!(self.stage, Stage::Quiets) {
            return;
        }
        // Keys never tie, so moving the kept moves around does not change their order.
        let mut end = self.cursor;
        for i in self.cursor..self.moves.len() {
            if keep(&self.moves[i]) {
                self.moves.swap(end, i);
                self.keys.swap(end, i);
                end += 1;
            }
        }
        self.moves.truncate(end);
        self.keys.truncate(end);
    }

    /// The best of the moves from `cursor` to `end` by key, moved to `cursor`.
    fn select(&mut self, end: usize) -> Move {
        let mut best = self.cursor;
        for i in self.cursor + 1..end {
            if self.keys[i] > self.keys[best] {
                best = i;
            }
        }
        self.moves.swap(self.cursor, best);
        self.keys.swap(self.cursor, best);
        self.cursor += 1;
        self.moves[self.cursor - 1]
    }

    /// The next move of `pos` (the position the picker was built for), `None` when all were given.
    pub fn next(&mut self, pos: &Chess) -> Option<Move> {
        loop {
            match self.stage {
                Stage::TableMove => {
                    self.stage = Stage::GoodCaptures;
                    if self.table_move.is_some() {
                        return self.table_move;
                    }
                }
                Stage::GoodCaptures => {
                    while self.cursor < self.captures_end {
                        let m = self.select(self.captures_end);
                        if Some(m) == self.table_move {
                            continue;
                        }
                        if see_ge(pos, &m, 0) {
                            return Some(m);
                        }
                        self.keys[self.cursor - 1] = LOSING;
                    }
                    self.stage = Stage::QuietKillers;
                }
                Stage::QuietKillers => {
                    while self.cursor < self.killers_end {
                        self.cursor += 1;
                        let m = self.moves[self.cursor - 1];
                        if Some(m) != self.table_move {
                            return Some(m);
                        }
                    }
                    self.stage = Stage::Quiets;
                }
                Stage::Quiets => {
                    while self.cursor < self.moves.len() {
                        let m = self.select(self.moves.len());
                        if Some(m) != self.table_move {
                            return Some(m);
                        }
                    }
                    self.cursor = 0;
                    self.stage = Stage::LosingCaptures;
                }
                Stage::LosingCaptures => {
                    while self.cursor < self.captures_end {
                        self.cursor += 1;
                        let m = self.moves[self.cursor - 1];
                        if self.keys[self.cursor - 1] == LOSING && Some(m) != self.table_move {
                            return Some(m);
                        }
                    }
                    return None;
                }
                Stage::Listed => {
                    let m = self.moves.get(self.cursor).copied();
                    self.cursor += 1;
                    return m;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_support::{position, quiet};
    use super::*;
    use crate::board::gives_check;
    use shakmaty::{CastlingMode, Position, Role, Square};

    fn all(mut picker: MovePicker, pos: &Chess) -> Vec<Move> {
        std::iter::from_fn(|| picker.next(pos)).collect()
    }

    fn picker_of(moves: &[Move], killers: &[MoveId], history: &History) -> MovePicker {
        MovePicker::new(moves, killers, None, (history, Color::White), None)
    }

    #[test]
    fn history_orders_quiet_moves_by_cuts_after_the_killers() {
        let a = quiet(Square::B1, Square::C3);
        let b = quiet(Square::G1, Square::F3);
        let c = quiet(Square::A2, Square::A3);
        let history = History::default();
        history.reward(Color::White, &c, 4);
        history.reward(Color::White, &b, 2);
        let picker = picker_of(&[a, b, c], &[move_id(&a)], &history);
        assert_eq!(all(picker, &Chess::default()), vec![a, c, b]);
    }

    #[test]
    fn equal_scores_keep_the_incoming_order() {
        let moves: Vec<Move> = (0..6)
            .map(|i| quiet(Square::new(i), Square::new(i + 16)))
            .collect();
        let picker = picker_of(&moves, &[], &History::default());
        assert_eq!(all(picker, &Chess::default()), moves);
    }

    #[test]
    fn captures_come_first_best_victim_first_then_quiet_moves_with_killers_in_front() {
        let pawn_takes_queen = Move::Normal {
            role: Role::Pawn,
            from: Square::A2,
            capture: Some(Role::Queen),
            to: Square::B3,
            promotion: None,
        };
        let queen_takes_pawn = Move::Normal {
            role: Role::Queen,
            from: Square::D1,
            capture: Some(Role::Pawn),
            to: Square::D4,
            promotion: None,
        };
        let a = quiet(Square::B1, Square::C3);
        let b = quiet(Square::G1, Square::F3);
        let picker = picker_of(
            &[a, queen_takes_pawn, b, pawn_takes_queen],
            &[move_id(&b)],
            &History::default(),
        );
        let order = all(picker, &position("4k3/8/8/8/3p4/1q6/P7/3QK3 w - - 0 1"));
        assert_eq!(order, vec![pawn_takes_queen, queen_takes_pawn, b, a]);
    }

    #[test]
    fn a_capture_that_loses_material_comes_after_the_quiet_moves() {
        // The white queen takes a pawn that a pawn defends: SEE < 0.
        let pos = position("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1");
        let moves: Vec<Move> = pos.legal_moves().into_iter().collect();
        let losing = *moves.iter().find(|m| m.is_capture()).unwrap();
        let picker = picker_of(&moves, &[], &History::default());
        let order = all(picker, &pos);
        assert_eq!(order.len(), moves.len());
        assert_eq!(*order.last().unwrap(), losing);
    }

    fn uci(m: &Move) -> String {
        m.to_uci(CastlingMode::Standard).to_string()
    }

    #[test]
    fn a_promotion_without_capture_comes_before_quiet_moves_with_history() {
        let pos = position("7k/4P3/8/8/8/8/8/4K3 w - - 0 1");
        let moves: Vec<Move> = pos.legal_moves().into_iter().collect();
        let history = History::default();
        for m in moves.iter().filter(|m| !m.is_promotion()) {
            history.reward(Color::White, m, 6);
        }
        let order: Vec<String> = all(picker_of(&moves, &[], &history), &pos)
            .iter()
            .map(uci)
            .collect();
        assert_eq!(order.len(), moves.len());
        // Queen first, then the underpromotions by gain, all before the king moves.
        assert_eq!(
            &order[..4],
            ["e7e8q", "e7e8r", "e7e8b", "e7e8n"],
            "{order:?}"
        );
    }

    #[test]
    fn a_capturing_promotion_goes_before_a_promotion_without_capture() {
        let pos = position("1r2k3/P7/8/8/8/8/8/4K3 w - - 0 1");
        let moves: Vec<Move> = pos.legal_moves().into_iter().collect();
        let order: Vec<String> = all(picker_of(&moves, &[], &History::default()), &pos)
            .iter()
            .map(uci)
            .collect();
        assert_eq!(order.len(), moves.len());
        // The four capturing promotions (79/69/59/49) all go before queening alone (39).
        let at = |uci: &str| order.iter().position(|n| n == uci).unwrap();
        assert_eq!(order[0], "a7b8q", "{order:?}");
        for under in ["a7b8r", "a7b8b", "a7b8n"] {
            assert!(at(under) < at("a7a8q"), "{order:?}");
        }
        assert!(at("a7b8q") < at("a7a8q"), "{order:?}");
    }

    #[test]
    fn a_table_move_that_is_a_promotion_comes_first_and_is_not_repeated() {
        let pos = position("7k/4P3/8/8/8/8/8/4K3 w - - 0 1");
        let moves: Vec<Move> = pos.legal_moves().into_iter().collect();
        let table = *moves.iter().find(|m| uci(m) == "e7e8n").unwrap();
        let history = History::default();
        let picker = MovePicker::new(
            &moves,
            &[],
            Some(move_id(&table)),
            (&history, Color::White),
            None,
        );
        let order = all(picker, &pos);
        assert_eq!(order.len(), moves.len());
        assert_eq!(order[0], table);
        assert_eq!(order.iter().filter(|m| **m == table).count(), 1);
    }

    #[test]
    fn a_killer_id_that_matches_a_noisy_move_goes_to_the_noisy_group_once() {
        let pos = position("7k/4P3/8/8/8/8/8/4K3 w - - 0 1");
        let moves: Vec<Move> = pos.legal_moves().into_iter().collect();
        let queening = *moves.iter().find(|m| uci(m) == "e7e8q").unwrap();
        let history = History::default();
        let plain = all(picker_of(&moves, &[], &history), &pos);
        let killed = all(picker_of(&moves, &[move_id(&queening)], &history), &pos);
        assert_eq!(killed.len(), moves.len());
        assert_eq!(killed.iter().filter(|m| **m == queening).count(), 1);
        assert_eq!(killed, plain);
    }

    #[test]
    fn the_position_with_the_most_moves_hands_out_all_of_them_in_order() {
        let fen = "kBQQQQQQ/BR5Q/Q6Q/Q6Q/Q6Q/Q6Q/Q6Q/KQQQQQQQ w - - 0 1";
        let pos = crate::board::position_from_fen(fen).unwrap();
        let moves: Vec<Move> = pos.legal_moves().into_iter().collect();
        assert_eq!(moves.len(), 270);
        // No captures and no history: every key ties on score, so the incoming order stays.
        let picker = picker_of(&moves, &[], &History::default());
        assert_eq!(all(picker, &pos), moves);
    }

    #[test]
    fn dropping_quiet_moves_keeps_the_order_of_the_rest_and_the_losing_captures() {
        // The queen can give check in several ways, and taking the defended pawn loses her.
        let pos = position("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1");
        let moves: Vec<Move> = pos.legal_moves().into_iter().collect();
        let history = History::default();
        let whole = all(picker_of(&moves, &[], &history), &pos);
        let mut picker = picker_of(&moves, &[], &history);
        assert_eq!(picker.next(&pos), Some(whole[0]));
        picker.retain_quiets(|m| gives_check(&pos, m));
        let kept: Vec<Move> = whole[1..]
            .iter()
            .filter(|m| m.is_capture() || gives_check(&pos, m))
            .copied()
            .collect();
        assert!(kept.len() > 1 && kept.len() < whole.len() - 1);
        assert_eq!(all(picker, &pos), kept);
    }

    #[test]
    fn a_listed_picker_hands_out_the_list_as_it_is() {
        let a = quiet(Square::B1, Square::C3);
        let b = quiet(Square::G1, Square::F3);
        let mut picker = picker_of(&[a, b], &[], &History::default());
        picker.replace_with([b, a].into_iter().collect());
        assert_eq!(all(picker, &Chess::default()), vec![b, a]);
    }
}
