//! Staged move picker: generates and orders moves only as earlier stages fail to cut.
//!
//! Normal nodes: table move (validated via `is_legal`, zero movegen) → good captures and queen
//! promotions (MVV-LVA + SEE >= 0) → quiet killers (newest-first, validated via `is_legal`, zero
//! quiet movegen) → remaining quiet moves (history + continuation history) → losing captures and
//! quiet underpromotions.
//!
//! Check nodes: table move → all legal evasions ordered by captures/promotions, quiet killers
//! (newest-first), then history.

use arrayvec::ArrayVec;

use super::keys::select;
use super::{mvv_lva_score, piece_to, see_ge, ContinuationHistory, History, MAX_KILLERS_PER_PLY};
use crate::board::{
    gives_check, is_noisy, legal_moves_into, noisy_moves_pinned, quiet_moves_pinned, Bitboard,
    Color, Move, MoveList, Position, Role, MAX_MOVES,
};

/// Sentinel score marking a noisy move deferred to the losing-captures stage.
const LOSING: i32 = i32::MIN;
/// Offset keeping noisy evasions above quiet killer evasions.
const EVASION_NOISY_BONUS: i32 = 1_000_000;
/// Offset keeping quiet killer evasions above ordinary quiet evasions.
const EVASION_KILLER_BONUS: i32 = 500_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Stage {
    TableMove,
    GenNoisy,
    GoodCaptures,
    QuietKillers,
    GenQuiets,
    Quiets,
    LosingCaptures,
    GenEvasions,
    Evasions,
    Listed,
}

pub struct MovePicker {
    moves: MoveList,
    scores: ArrayVec<i32, MAX_MOVES>,
    captures_end: usize,
    cursor: usize,
    stage: Stage,
    table_move: Option<Move>,
    /// Killers stored newest-first (index 0 is most recent).
    killers: ArrayVec<Move, MAX_KILLERS_PER_PLY>,
    killer_idx: usize,
    /// Lazily computed `pos.pinned()` shared across TT, killer, noisy, and quiet stages.
    pinned: Option<Bitboard>,
    in_check: bool,
    skip_quiets: bool,
}

impl MovePicker {
    /// An empty picker to be initialized in place before the move loop starts.
    #[inline]
    pub fn empty() -> MovePicker {
        MovePicker {
            moves: MoveList::new(),
            scores: ArrayVec::new(),
            captures_end: 0,
            cursor: 0,
            stage: Stage::TableMove,
            table_move: None,
            killers: ArrayVec::new(),
            killer_idx: 0,
            pinned: None,
            in_check: false,
            skip_quiets: false,
        }
    }

    /// Reset internal buffers for reuse by another node.
    #[inline]
    pub fn clear(&mut self) {
        self.moves.clear();
        self.scores.clear();
        self.captures_end = 0;
        self.cursor = 0;
        self.stage = Stage::TableMove;
        self.table_move = None;
        self.killers.clear();
        self.killer_idx = 0;
        self.pinned = None;
        self.in_check = false;
        self.skip_quiets = false;
    }

    /// Initialize the picker for staged generation without touching movegen or history tables.
    /// `killers` arrives oldest-first and is stored newest-first.
    #[inline]
    pub fn init(&mut self, table_move: Option<Move>, killers: &[Move], in_check: bool) {
        debug_assert!(self.moves.is_empty() && self.scores.is_empty());
        self.table_move = table_move;
        self.killers.clear();
        self.killers.extend(killers.iter().rev().copied());
        self.killer_idx = 0;
        self.pinned = None;
        self.in_check = in_check;
        self.skip_quiets = false;
        self.stage = if table_move.is_some() {
            Stage::TableMove
        } else if in_check {
            Stage::GenEvasions
        } else {
            Stage::GenNoisy
        };
    }

    #[inline(always)]
    fn pinned(&mut self, pos: &Position) -> Bitboard {
        *self.pinned.get_or_insert_with(|| pos.pinned())
    }

    /// Hand out `list` verbatim (used by restricted or helper-rotated roots).
    pub fn replace_with(&mut self, list: MoveList) {
        self.moves = list;
        self.cursor = 0;
        self.stage = Stage::Listed;
    }

    /// Drop remaining non-check quiet moves once futility pruning triggers in this node.
    pub fn skip_non_check_quiets(&mut self, pos: &Position) {
        self.skip_quiets = true;
        if self.stage != Stage::Quiets {
            return;
        }
        let mut end = self.cursor;
        for i in self.cursor..self.moves.len() {
            if gives_check(pos, self.moves[i]) {
                self.moves.swap(end, i);
                self.scores.swap(end, i);
                end += 1;
            }
        }
        self.moves.truncate(end);
        self.scores.truncate(end);
    }

    #[inline(always)]
    fn select(&mut self, end: usize) -> Move {
        let m = select(&mut self.moves, &mut self.scores[..end], self.cursor);
        self.cursor += 1;
        m
    }

    /// Return the next move of `pos`, generating and scoring each stage lazily on demand.
    pub fn next(
        &mut self,
        pos: &Position,
        (history, color): (&History, Color),
        continuation_history: Option<(&ContinuationHistory, usize)>,
    ) -> Option<Move> {
        loop {
            match self.stage {
                Stage::TableMove => {
                    self.stage = if self.in_check {
                        Stage::GenEvasions
                    } else {
                        Stage::GenNoisy
                    };
                    if let Some(tm) = self.table_move {
                        let cached = &mut self.pinned;
                        if pos.is_legal_with_pinned(tm, || {
                            *cached.get_or_insert_with(|| pos.pinned())
                        }) {
                            return Some(tm);
                        }
                        self.table_move = None;
                    }
                }
                Stage::GenNoisy => {
                    let pinned = self.pinned(pos);
                    noisy_moves_pinned(pos, pinned, &mut self.moves);
                    let mut end = 0;
                    for i in 0..self.moves.len() {
                        let m = self.moves[i];
                        if Some(m) == self.table_move {
                            continue;
                        }
                        self.moves[end] = m;
                        self.scores.push(mvv_lva_score(pos, m));
                        end += 1;
                    }
                    self.moves.truncate(end);
                    self.captures_end = end;
                    self.cursor = 0;
                    self.stage = Stage::GoodCaptures;
                }
                Stage::GoodCaptures => {
                    while self.cursor < self.captures_end {
                        let m = self.select(self.captures_end);
                        let under = m.promotion().is_some_and(|role| role != Role::Queen);
                        if (!under || m.is_capture()) && see_ge(pos, m, 0) {
                            return Some(m);
                        }
                        self.scores[self.cursor - 1] = LOSING;
                    }
                    if self.skip_quiets {
                        self.cursor = 0;
                        self.stage = Stage::LosingCaptures;
                    } else {
                        self.killer_idx = 0;
                        self.stage = Stage::QuietKillers;
                    }
                }
                Stage::QuietKillers => {
                    while self.killer_idx < self.killers.len() {
                        let k = self.killers[self.killer_idx];
                        self.killer_idx += 1;
                        if Some(k) == self.table_move || is_noisy(k) {
                            continue;
                        }
                        let cached = &mut self.pinned;
                        if pos
                            .is_legal_with_pinned(k, || *cached.get_or_insert_with(|| pos.pinned()))
                        {
                            return Some(k);
                        }
                    }
                    if self.skip_quiets {
                        self.cursor = 0;
                        self.stage = Stage::LosingCaptures;
                    } else {
                        self.stage = Stage::GenQuiets;
                    }
                }
                Stage::GenQuiets => {
                    let start = self.captures_end;
                    let pinned = self.pinned(pos);
                    quiet_moves_pinned(pos, pinned, &mut self.moves);
                    let mut end = start;
                    for i in start..self.moves.len() {
                        let m = self.moves[i];
                        if Some(m) == self.table_move || self.killers.contains(&m) {
                            continue;
                        }
                        if self.skip_quiets && !gives_check(pos, m) {
                            continue;
                        }
                        let cont = continuation_history
                            .map_or(0, |(c, prev)| c.score(color, prev, piece_to(pos, m)));
                        self.moves[end] = m;
                        self.scores.push(history.score(color, m) + cont);
                        end += 1;
                    }
                    self.moves.truncate(end);
                    self.cursor = start;
                    self.stage = Stage::Quiets;
                }
                Stage::Quiets => {
                    if self.cursor < self.moves.len() {
                        return Some(self.select(self.moves.len()));
                    }
                    self.cursor = 0;
                    self.stage = Stage::LosingCaptures;
                }
                Stage::LosingCaptures => {
                    while self.cursor < self.captures_end {
                        let i = self.cursor;
                        self.cursor += 1;
                        if self.scores[i] == LOSING {
                            return Some(self.moves[i]);
                        }
                    }
                    return None;
                }
                Stage::GenEvasions => {
                    legal_moves_into(pos, &mut self.moves);
                    let mut end = 0;
                    for i in 0..self.moves.len() {
                        let m = self.moves[i];
                        if Some(m) == self.table_move {
                            continue;
                        }
                        let score = if is_noisy(m) {
                            EVASION_NOISY_BONUS + mvv_lva_score(pos, m)
                        } else if let Some(kpos) = self.killers.iter().position(|&k| k == m) {
                            EVASION_KILLER_BONUS + (MAX_KILLERS_PER_PLY - kpos) as i32
                        } else {
                            let cont = continuation_history
                                .map_or(0, |(c, prev)| c.score(color, prev, piece_to(pos, m)));
                            history.score(color, m) + cont
                        };
                        self.moves[end] = m;
                        self.scores.push(score);
                        end += 1;
                    }
                    self.moves.truncate(end);
                    self.cursor = 0;
                    self.stage = Stage::Evasions;
                }
                Stage::Evasions => {
                    if self.cursor < self.moves.len() {
                        return Some(self.select(self.moves.len()));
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
    use crate::board::{legal_moves, uci_string, Square};

    fn collect_all(
        pos: &Position,
        killers: &[Move],
        table_move: Option<Move>,
        history: &History,
    ) -> Vec<Move> {
        let mut picker = MovePicker::empty();
        picker.init(table_move, killers, pos.is_check());
        std::iter::from_fn(|| picker.next(pos, (history, pos.turn()), None)).collect()
    }

    #[test]
    fn killers_are_emitted_newest_first_then_history_quiets() {
        let pos = Position::default();
        let oldest = quiet(Square::A2, Square::A3);
        let newest = quiet(Square::B1, Square::C3);
        let fast = quiet(Square::G1, Square::F3);
        let slow = quiet(Square::E2, Square::E3);
        let mut history = History::default();
        history.reward(Color::White, fast, 5);
        history.reward(Color::White, slow, 2);
        let order = collect_all(&pos, &[oldest, newest], None, &history);
        assert_eq!(order.len(), legal_moves(&pos).len());
        assert_eq!(order[0], newest);
        assert_eq!(order[1], oldest);
        assert_eq!(order[2], fast);
        assert_eq!(order[3], slow);
    }

    #[test]
    fn good_captures_come_first_then_killers_quiets_and_losing_captures() {
        let pos = position("4k3/8/2p5/3p4/8/1q6/P7/3QK3 w - - 0 1");
        let pawn_takes_queen = Move::capture(Square::A2, Square::B3);
        let queen_takes_queen = Move::capture(Square::D1, Square::B3);
        let losing_queen_takes_pawn = Move::capture(Square::D1, Square::D5);
        let killer = quiet(Square::D1, Square::D2);
        let order = collect_all(&pos, &[killer], None, &History::default());
        assert_eq!(order.len(), legal_moves(&pos).len());
        assert_eq!(order[0], pawn_takes_queen);
        assert_eq!(order[1], queen_takes_queen);
        assert_eq!(order[2], killer);
        assert_eq!(*order.last().unwrap(), losing_queen_takes_pawn);
    }

    #[test]
    fn illegal_table_and_killer_moves_are_skipped_without_duplicates() {
        let pos = Position::default();
        let legal = legal_moves(&pos);
        let bogus_tt = Move::capture(Square::E1, Square::E8);
        let bogus_killer = Move::quiet(Square::A1, Square::H8);
        let valid_killer = quiet(Square::G1, Square::F3);
        let order = collect_all(
            &pos,
            &[bogus_killer, valid_killer],
            Some(bogus_tt),
            &History::default(),
        );
        assert_eq!(order.len(), legal.len());
        assert_eq!(order[0], valid_killer);
        assert!(!order.contains(&bogus_tt));
        assert!(!order.contains(&bogus_killer));
        assert_eq!(order.iter().filter(|&&m| m == valid_killer).count(), 1);
    }

    #[test]
    fn quiet_promotion_comes_before_quiets_and_underpromotions_last() {
        let pos = position("7k/4P3/8/8/8/8/8/4K3 w - - 0 1");
        let moves = legal_moves(&pos);
        let mut history = History::default();
        for &m in moves.iter().filter(|m| !m.is_promotion()) {
            history.reward(Color::White, m, 6);
        }
        let order: Vec<String> = collect_all(&pos, &[], None, &history)
            .into_iter()
            .map(uci_string)
            .collect();
        assert_eq!(order.len(), moves.len());
        assert_eq!(order[0], "e7e8q", "{order:?}");
        for under in ["e7e8r", "e7e8b", "e7e8n"] {
            assert!(order[order.len() - 3..].contains(&under.to_string()));
        }
    }

    #[test]
    fn table_move_as_underpromotion_comes_first_once() {
        let pos = position("7k/4P3/8/8/8/8/8/4K3 w - - 0 1");
        let moves = legal_moves(&pos);
        let table = *moves.iter().find(|&&m| uci_string(m) == "e7e8n").unwrap();
        let order = collect_all(&pos, &[], Some(table), &History::default());
        assert_eq!(order.len(), moves.len());
        assert_eq!(order[0], table);
        assert_eq!(order.iter().filter(|&&m| m == table).count(), 1);
    }

    #[test]
    fn noisy_killer_is_ignored_in_killer_stage() {
        let pos = position("7k/4P3/8/8/8/8/8/4K3 w - - 0 1");
        let moves = legal_moves(&pos);
        let queening = *moves.iter().find(|&&m| uci_string(m) == "e7e8q").unwrap();
        let history = History::default();
        let plain = collect_all(&pos, &[], None, &history);
        let killed = collect_all(&pos, &[queening], None, &history);
        assert_eq!(killed, plain);
    }

    #[test]
    fn max_270_moves_position_emits_all_moves_once() {
        let fen = "kBQQQQQQ/BR5Q/Q6Q/Q6Q/Q6Q/Q6Q/Q6Q/KQQQQQQQ w - - 0 1";
        let pos = crate::board::position_from_fen(fen).unwrap();
        let moves = legal_moves(&pos);
        assert_eq!(moves.len(), 270);
        let order = collect_all(&pos, &[], None, &History::default());
        assert_eq!(order.len(), 270);
    }

    #[test]
    fn skipping_non_check_quiets_keeps_checks_and_losing_captures() {
        let pos = position("4k3/8/2p5/3p4/8/8/8/3QK3 w - - 0 1");
        let moves = legal_moves(&pos);
        let history = History::default();
        let mut picker = MovePicker::empty();
        picker.init(None, &[], false);
        let first = picker.next(&pos, (&history, Color::White), None).unwrap();
        assert!(!is_noisy(first));
        picker.skip_non_check_quiets(&pos);
        let rest: Vec<Move> =
            std::iter::from_fn(|| picker.next(&pos, (&history, Color::White), None)).collect();
        for &m in &rest {
            assert!(
                is_noisy(m) || gives_check(&pos, m),
                "unexpected quiet {}",
                uci_string(m)
            );
        }
        let expected_count = moves
            .iter()
            .filter(|&&m| m != first && (is_noisy(m) || gives_check(&pos, m)))
            .count();
        assert_eq!(rest.len(), expected_count);
    }

    #[test]
    fn check_evasions_order_table_then_noisy_then_killers_then_quiets() {
        let pos = position("4k3/8/8/8/8/8/4r3/4K2R w - - 0 1");
        let legal = legal_moves(&pos);
        let capture = Move::capture(Square::E1, Square::E2);
        let quiet_evasion = quiet(Square::E1, Square::D1);
        let order = collect_all(&pos, &[quiet_evasion], None, &History::default());
        assert_eq!(order.len(), legal.len());
        assert_eq!(order[0], capture);
        assert_eq!(order[1], quiet_evasion);
    }
}
