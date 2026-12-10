//! The accumulator of the network followed move by move during the search. `mod.rs` keeps the
//! stack of accumulators and its update; [`changes`] says which pieces a move moves and [`logit`]
//! reads the output.

mod changes;
mod kpz;
mod logit;

pub(crate) use logit::EVAL_LIMIT;

use shakmaty::{Board, Chess, Color, Move, Position};

use super::features::{input_index, slot, Family};
use super::net::Net;
use changes::changes;
use kpz::KpzFrame;

/// Adds `row` to `acc`.
fn add_row(acc: &mut [f32], row: &[f32]) {
    for (a, w) in acc.iter_mut().zip(row) {
        *a += w;
    }
}

/// Takes `row` off `acc`.
fn sub_row(acc: &mut [f32], row: &[f32]) {
    for (a, w) in acc.iter_mut().zip(row) {
        *a -= w;
    }
}

/// Sets `to` to `from` plus `row`.
fn add_row_from(to: &mut [f32], from: &[f32], row: &[f32]) {
    for ((t, f), w) in to.iter_mut().zip(from).zip(row) {
        *t = f + w;
    }
}

/// Sets `to` to `from` minus `row`.
fn sub_row_from(to: &mut [f32], from: &[f32], row: &[f32]) {
    for ((t, f), w) in to.iter_mut().zip(from).zip(row) {
        *t = f - w;
    }
}

/// Frames the stack of accumulators starts with: enough to follow one move, so that a state built
/// for one evaluation allocates little. It doubles as the search goes deeper.
const FIRST_FRAMES: usize = 2;

/// The accumulator of the first layer for both sides to move, updated move by move.
///
/// The inputs depend on who moves, so two accumulators are kept, one for each side as the mover; the
/// position is evaluated with the one of the side to move. Playing a move touches the two to four
/// pieces that change, instead of adding the rows of every piece again.
///
/// The accumulators of every ply of the line being searched are kept in a stack: a move copies the
/// top frame into the next one and changes the copy, and taking it back only steps down.
///
/// The dense inputs (the threats) are not pieces: they are computed and added at every evaluation.
///
/// With the inputs of `pst_threats_kpz` ([`kpz`]) each frame also keeps the king blocks and the pawn
/// structure it was built with, in `kpz`; with those of `pst_threats` that stack is empty and no
/// move touches it.
///
/// The search calls `apply` for every move it plays and `undo` when it takes it back, and `score`
/// for the position it is in; the result equals that of a state built from scratch for the same
/// position, up to the rounding of `f32` sums.
pub struct NetState<'a> {
    net: &'a Net,
    width: usize,
    /// One frame of `2 * width` sums per ply, the white mover's accumulator first.
    stack: Vec<f32>,
    /// Frame of the current position.
    top: usize,
    /// The mover's accumulator with the dense inputs added.
    with_dense: Vec<f32>,
    /// What each frame of `stack` needs besides its sums, for the inputs of `pst_threats_kpz`;
    /// empty for those of `pst_threats`.
    kpz: Vec<KpzFrame>,
    /// Whether the net takes the inputs of `pst_threats_kpz`, so that `kpz` is in use.
    is_kpz: bool,
}

impl<'a> NetState<'a> {
    /// The accumulators of `pos`, built from the board.
    pub fn new(net: &'a Net, pos: &Chess) -> NetState<'a> {
        let width = net.width();
        let mut state = NetState {
            net,
            width,
            stack: vec![0.0; 2 * width * FIRST_FRAMES],
            top: 0,
            with_dense: vec![0.0; width],
            kpz: Vec::new(),
            is_kpz: net.family() == Family::PstThreatsKpz,
        };
        if state.is_kpz {
            state.start_kpz(pos.board());
        } else {
            for mover in [Color::White, Color::Black] {
                state.refresh(mover, pos.board());
            }
        }
        state
    }

    /// The accumulator of `mover` in the current frame.
    fn acc(&mut self, mover: Color) -> &mut [f32] {
        let start = (2 * self.top + slot(mover)) * self.width;
        &mut self.stack[start..start + self.width]
    }

    /// Build the accumulator of `mover` from the bias and the row of every piece of `board`.
    fn refresh(&mut self, mover: Color, board: &Board) {
        let net = self.net;
        self.acc(mover).copy_from_slice(net.first_bias());
        for (square, piece) in board {
            let row = input_index(mover, piece.color, piece.role, square);
            add_row(self.acc(mover), net.first_row(row));
        }
    }

    /// Step up one frame, with room for it in the stack; the new frame holds whatever was there.
    fn step_up(&mut self) {
        if (self.top + 2) * 2 * self.width > self.stack.len() {
            self.stack.resize(self.stack.len() * 2, 0.0);
        }
        self.top += 1;
    }

    /// The current frame and the one above it, to build the child from its parent.
    fn parent_and_child(&mut self) -> (&[f32], &mut [f32]) {
        let frame = 2 * self.width;
        let (below, above) = self.stack.split_at_mut(self.top * frame);
        (&below[(self.top - 1) * frame..], &mut above[..frame])
    }
}

impl NetState<'_> {
    /// The side to move in `pos` (the position before the move) plays `m`: each view adds the
    /// rows of the pieces that change.
    pub(crate) fn apply(&mut self, pos: &Chess, m: &Move) {
        if self.is_kpz {
            return self.apply_kpz(pos, m);
        }
        let (pieces, count) = changes(pos.turn(), m);
        self.step_up();
        let net = self.net;
        let width = self.width;
        let (parent, child) = self.parent_and_child();
        // The first change writes the child from its parent, the rest update it in place: the
        // frame is not copied first. Each element sees the same sums in the same order.
        for view in [Color::White, Color::Black] {
            let range = slot(view) * width..(slot(view) + 1) * width;
            let (from, to) = (&parent[range.clone()], &mut child[range]);
            let mut changes = pieces[..count].iter();
            if let Some(&(piece, square, put)) = changes.next() {
                let row = net.first_row(input_index(view, piece.color, piece.role, square));
                if put {
                    add_row_from(to, from, row);
                } else {
                    sub_row_from(to, from, row);
                }
            } else {
                to.copy_from_slice(from);
            }
            for &(piece, square, put) in changes {
                let row = net.first_row(input_index(view, piece.color, piece.role, square));
                if put {
                    add_row(to, row);
                } else {
                    sub_row(to, row);
                }
            }
        }
    }

    /// The side to move passes (a null move): the accumulators of both sides stay as they are.
    pub(crate) fn apply_null(&mut self) {
        self.step_up();
        let (parent, child) = self.parent_and_child();
        child.copy_from_slice(parent);
        if self.is_kpz {
            self.step_up_kpz();
        }
    }

    /// Take back the last move played with `apply` or `apply_null`.
    pub(crate) fn undo(&mut self) {
        self.top -= 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::START_FEN;
    use crate::board::{legal_moves, position_from_fen};
    use crate::eval::features::king_bucket;
    use crate::eval::net::dummy::net;
    use shakmaty::Role;

    /// The incremental and the full sums add the same `f32` terms in another order.
    const TOLERANCE: f32 = 1e-4;

    /// What the random games of `check_net` went through.
    #[derive(Default)]
    struct Seen {
        checked: usize,
        castles: usize,
        promotions: usize,
        en_passant: usize,
        captures: usize,
        /// Moves after which the king of a view was in another block.
        bucket_changes: usize,
        /// Null moves played between the moves.
        null_moves: usize,
    }

    /// Plays random games with null moves in between, checking the incremental value against the
    /// full one after every move and again after taking every move back; returns what the games
    /// went through.
    fn check_net(net: &Net) -> Seen {
        let mut seed = 12345u64;
        let mut pick = |n: usize| {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (seed >> 33) as usize % n
        };
        let starts = [
            START_FEN,
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 0 1",
            "r3k2r/1P4P1/8/3pP3/8/8/1p4p1/R3K2R w KQkq d6 0 1",
            "4k3/pp3ppp/8/2pPp3/8/8/PPP2PPP/4K3 w - e6 0 1",
        ];
        let blocks = |pos: &Chess| {
            Color::ALL.map(|c| king_bucket(c, pos.board().king_of(c).expect("a king per side")))
        };
        let mut seen = Seen::default();
        for start in starts {
            for _ in 0..40 {
                let mut pos = position_from_fen(start).unwrap();
                let mut state = NetState::new(net, &pos);
                let mut trail = Vec::new();
                for ply in 0..80 {
                    // Every few plies the side to move passes, when it is not in check, and the
                    // next move is played on top of the null one.
                    if ply % 7 == 3 && !pos.is_check() {
                        state.apply_null();
                        trail.push(pos.clone());
                        pos = pos.swap_turn().expect("not in check");
                        assert!(
                            (state.logit(&pos) - NetState::new(net, &pos).logit(&pos)).abs()
                                < TOLERANCE,
                            "{}",
                            crate::board::fen_of(&pos)
                        );
                        seen.null_moves += 1;
                    }
                    let moves = legal_moves(&pos);
                    if moves.is_empty() {
                        break;
                    }
                    let m = moves[pick(moves.len())];
                    seen.castles += usize::from(matches!(m, Move::Castle { .. }));
                    seen.en_passant += usize::from(matches!(m, Move::EnPassant { .. }));
                    seen.promotions += usize::from(m.promotion().is_some());
                    seen.captures += usize::from(m.is_capture());
                    let before = blocks(&pos);
                    state.apply(&pos, &m);
                    trail.push(pos.clone());
                    pos.play_unchecked(m);
                    seen.bucket_changes += usize::from(blocks(&pos) != before);
                    assert!(
                        (state.logit(&pos) - NetState::new(net, &pos).logit(&pos)).abs()
                            < TOLERANCE,
                        "{}",
                        crate::board::fen_of(&pos)
                    );
                    seen.checked += 1;
                }
                while let Some(before) = trail.pop() {
                    state.undo();
                    pos = before;
                    assert!(
                        (state.logit(&pos) - NetState::new(net, &pos).logit(&pos)).abs()
                            < TOLERANCE
                    );
                }
            }
        }
        assert!(seen.checked > 5000, "{}", seen.checked);
        assert!(seen.castles > 0 && seen.captures > 0);
        assert!(seen.null_moves > 100, "{}", seen.null_moves);
        seen
    }

    #[test]
    fn incremental_equals_full() {
        check_net(&net(Family::PstThreats));
    }

    #[test]
    fn incremental_equals_full_with_the_inputs_of_kpz() {
        let seen = check_net(&net(Family::PstThreatsKpz));
        assert!(seen.bucket_changes > 100, "{}", seen.bucket_changes);
        assert!(seen.promotions > 0 && seen.en_passant > 0);
    }

    /// Every underpromotion (also capturing, for both colors) keeps the incremental sums equal to
    /// the full ones, and taking it back restores them.
    fn check_underpromotions(net: &Net) {
        let roles = [Role::Knight, Role::Rook, Role::Bishop];
        let mut seen = [0usize; 3];
        for fen in [
            "r3k2r/1P4P1/8/3pP3/8/8/1p4p1/R3K2R w KQkq - 0 1",
            "r3k2r/1P4P1/8/3pP3/8/8/1p4p1/R3K2R b KQkq - 0 1",
        ] {
            let pos = position_from_fen(fen).unwrap();
            let before = NetState::new(net, &pos).logit(&pos);
            for m in legal_moves(&pos) {
                let Some(i) = m
                    .promotion()
                    .and_then(|r| roles.iter().position(|x| *x == r))
                else {
                    continue;
                };
                let mut state = NetState::new(net, &pos);
                state.apply(&pos, &m);
                let mut after = pos.clone();
                after.play_unchecked(m);
                assert!(
                    (state.logit(&after) - NetState::new(net, &after).logit(&after)).abs()
                        < TOLERANCE,
                    "{fen} {m}"
                );
                state.undo();
                assert!((state.logit(&pos) - before).abs() < TOLERANCE);
                seen[i] += 1;
            }
        }
        assert!(seen.iter().all(|&n| n >= 4), "{seen:?}");
    }

    #[test]
    fn underpromotions_keep_the_sums_of_pst_threats() {
        check_underpromotions(&net(Family::PstThreats));
    }

    #[test]
    fn underpromotions_keep_the_sums_of_kpz() {
        check_underpromotions(&net(Family::PstThreatsKpz));
    }

    #[test]
    fn a_null_move_keeps_the_sums_and_the_pawn_structure_of_kpz() {
        let net = net(Family::PstThreatsKpz);
        let pos = position_from_fen("4k3/pp3ppp/8/2pPp3/8/8/PPP2PPP/4K3 w - - 0 1").unwrap();
        let mut state = NetState::new(&net, &pos);
        let before = state.logit(&pos);
        state.apply_null();
        let swapped = position_from_fen("4k3/pp3ppp/8/2pPp3/8/8/PPP2PPP/4K3 b - - 0 1").unwrap();
        assert!(
            (state.logit(&swapped) - NetState::new(&net, &swapped).logit(&swapped)).abs()
                < TOLERANCE
        );
        state.undo();
        assert_eq!(state.logit(&pos), before);
    }
}
