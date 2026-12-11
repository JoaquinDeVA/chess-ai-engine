//! The accumulator of the network followed move by move during the search. `mod.rs` keeps the
//! stack of accumulators and its update; [`changes`] says which pieces a move moves and [`logit`]
//! reads the output.

mod changes;
mod logit;

pub(crate) use logit::EVAL_LIMIT;

use shakmaty::{Bitboard, Board, Chess, Color, Move, Piece, Position, Role, Square};

use super::features::{input_index, king_view, slot, KING_BUCKETS};
use super::net::Net;
use changes::changes;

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

/// Entries of a [`FinnyTable`]: per view, per mirror flag and king bucket.
const FINNY_ENTRIES: usize = 2 * 2 * KING_BUCKETS;

/// The "Finny table": for each view, mirror flag and king bucket, the accumulator of the last
/// board that was refreshed into it and the pieces that board had. Refreshing a view whose king
/// changed `(mirror, bucket)` then adds and removes only the pieces that differ from the cached
/// board, instead of every piece.
struct FinnyTable {
    /// `FINNY_ENTRIES` accumulators of `width` sums, starting at the first-layer bias.
    acc: Vec<f32>,
    /// The pieces of each entry by color and role (pawn first).
    pieces: [[[Bitboard; 6]; 2]; FINNY_ENTRIES],
}

impl FinnyTable {
    fn new(net: &Net) -> FinnyTable {
        FinnyTable {
            acc: net.first_bias().repeat(FINNY_ENTRIES),
            pieces: [[[Bitboard::EMPTY; 6]; 2]; FINNY_ENTRIES],
        }
    }

    /// Writes into `out` the accumulator of `view`, whose king stands on `king`, for `board`,
    /// through the entry of its `(mirror, bucket)`.
    fn refresh(&mut self, net: &Net, view: Color, king: Square, board: &Board, out: &mut [f32]) {
        let width = out.len();
        let (mirror, bucket) = king_view(view, king);
        let entry = (slot(view) * 2 + usize::from(mirror)) * KING_BUCKETS + bucket;
        let acc = &mut self.acc[entry * width..(entry + 1) * width];
        let cached = &mut self.pieces[entry];
        for color in [Color::White, Color::Black] {
            for role in Role::ALL {
                let held = &mut cached[slot(color)][role as usize - 1];
                let now = board.by_piece(Piece { color, role });
                for square in now & !*held {
                    add_row(
                        acc,
                        net.first_row(input_index(view, king, color, role, square)),
                    );
                }
                for square in *held & !now {
                    sub_row(
                        acc,
                        net.first_row(input_index(view, king, color, role, square)),
                    );
                }
                *held = now;
            }
        }
        out.copy_from_slice(acc);
    }
}

/// The accumulator of the first layer for both sides to move, updated move by move.
///
/// The inputs depend on the king of each side, so two accumulators are kept, one for each view
/// (the color whose king buckets the rows); the position is evaluated with the one of the side to
/// move. Playing a move touches the two to four pieces that change in each view, instead of adding
/// the rows of every piece again; when a king changes its mirror flag or bucket, its view is
/// refreshed through a lazily allocated [`FinnyTable`].
///
/// The accumulators of every ply of the line being searched are kept in a stack: a move copies the
/// top frame into the next one and changes the copy, and taking it back only steps down.
///
/// The dense inputs (the threats) are not pieces: they are computed and added at every evaluation.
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
    /// Allocated at the first refresh through it, so that a state built for one evaluation stays
    /// light.
    finny: Option<Box<FinnyTable>>,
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
            finny: None,
        };
        for view in [Color::White, Color::Black] {
            state.refresh(view, pos.board());
        }
        state
    }

    /// The accumulator of `view` in the current frame.
    fn acc(&mut self, view: Color) -> &mut [f32] {
        let start = (2 * self.top + slot(view)) * self.width;
        &mut self.stack[start..start + self.width]
    }

    /// Build the accumulator of `view` from the bias and the row of every piece of `board`.
    fn refresh(&mut self, view: Color, board: &Board) {
        let net = self.net;
        let king = board.king_of(view).expect("a king per side");
        self.acc(view).copy_from_slice(net.first_bias());
        for (square, piece) in board {
            let row = input_index(view, king, piece.color, piece.role, square);
            add_row(self.acc(view), net.first_row(row));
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
    /// `mover` has played `m`, and `after` is the board after it. Each view adds the rows of the
    /// pieces that change; the view of `mover` is refreshed through the Finny table instead when
    /// its king changed its mirror flag or bucket, since then every row of the view changes.
    pub(crate) fn apply(&mut self, mover: Color, m: &Move, after: &Board) {
        let (pieces, count) = changes(mover, m);
        let own_king = after.king_of(mover).expect("a king per side");
        // The origin of a castling king is `king`: its `to()` is the rook.
        let king_from = match *m {
            Move::Normal {
                role: Role::King,
                from,
                ..
            } => Some(from),
            Move::Castle { king, .. } => Some(king),
            _ => None,
        };
        let rebuilt =
            king_from.is_some_and(|from| king_view(mover, from) != king_view(mover, own_king));
        if rebuilt && self.finny.is_none() {
            self.finny = Some(Box::new(FinnyTable::new(self.net)));
        }
        self.step_up();
        let net = self.net;
        let width = self.width;
        let frame = 2 * width;
        let (below, above) = self.stack.split_at_mut(self.top * frame);
        let (parent, child) = (&below[(self.top - 1) * frame..], &mut above[..frame]);
        let finny = &mut self.finny;
        // The first change writes the child from its parent, the rest update it in place: the
        // frame is not copied first. Each element sees the same sums in the same order.
        for view in [Color::White, Color::Black] {
            let range = slot(view) * width..(slot(view) + 1) * width;
            let (from, to) = (&parent[range.clone()], &mut child[range]);
            let king = after.king_of(view).expect("a king per side");
            if rebuilt && view == mover {
                let table = finny.as_mut().expect("allocated above");
                table.refresh(net, view, king, after, to);
                continue;
            }
            let mut changes = pieces[..count].iter();
            if let Some(&(piece, square, put)) = changes.next() {
                let row = net.first_row(input_index(view, king, piece.color, piece.role, square));
                if put {
                    add_row_from(to, from, row);
                } else {
                    sub_row_from(to, from, row);
                }
            } else {
                to.copy_from_slice(from);
            }
            for &(piece, square, put) in changes {
                let row = net.first_row(input_index(view, king, piece.color, piece.role, square));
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
        /// Null moves played between the moves.
        null_moves: usize,
        /// Moves after which the mover's king had another mirror flag or bucket.
        king_refreshes: usize,
    }

    /// Whether the king of the side that moved from `before` to `after` changed its view.
    fn king_view_changed(before: &Chess, after: &Chess) -> bool {
        let mover = before.turn();
        let (from, to) = (
            before.board().king_of(mover).unwrap(),
            after.board().king_of(mover).unwrap(),
        );
        king_view(mover, from) != king_view(mover, to)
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
                    let mover = pos.turn();
                    trail.push(pos.clone());
                    pos.play_unchecked(m);
                    state.apply(mover, &m, pos.board());
                    seen.king_refreshes +=
                        usize::from(king_view_changed(&trail[trail.len() - 1], &pos));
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
        assert!(seen.king_refreshes > 100, "{}", seen.king_refreshes);
        seen
    }

    /// A king move that changes only the mirror flag, or the bucket, or neither, or both keeps the
    /// incremental sums equal to the full ones, also when the Finny table is reused by a later
    /// refresh, and taking it back restores them.
    #[test]
    fn king_moves_that_change_the_view_keep_the_sums() {
        let net = net();
        // e1 -> d1: bucket 1 both times, the mirror flag goes from true to false; e1 -> f1: the
        // mirror stays; e1 -> e2: the bucket changes; e8 -> d8 is the same for Black.
        let cases = [
            ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "e1d1", true),
            ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "e1f1", false),
            ("4k3/8/8/8/8/8/8/R3K3 w - - 0 1", "e1e2", true),
            ("r3k3/8/8/8/8/8/8/4K3 b - - 0 1", "e8d8", true),
            ("r3k3/8/8/8/8/8/8/4K3 b - - 0 1", "e8f8", false),
            ("4k3/8/8/8/8/8/8/R3K3 w Q - 0 1", "e1c1", true),
        ];
        for (fen, uci, changes) in cases {
            let pos = position_from_fen(fen).unwrap();
            let m = legal_moves(&pos)
                .into_iter()
                .find(|m| crate::board::uci_string(m) == uci)
                .unwrap_or_else(|| panic!("{uci} is not legal in {fen}"));
            let mut after = pos.clone();
            after.play_unchecked(m);
            assert_eq!(king_view_changed(&pos, &after), changes, "{uci}");
            let mut state = NetState::new(&net, &pos);
            let before = state.logit(&pos);
            state.apply(pos.turn(), &m, after.board());
            let full = NetState::new(&net, &after).logit(&after);
            assert!((state.logit(&after) - full).abs() < TOLERANCE, "{uci}");
            state.undo();
            assert!((state.logit(&pos) - before).abs() < TOLERANCE, "{uci}");
            assert_eq!(state.finny.is_some(), changes, "{uci}");
        }
        // the mirror changes while the bucket stays
        assert_eq!(king_view(Color::White, Square::E1), (true, 1));
        assert_eq!(king_view(Color::White, Square::D1), (false, 1));
    }

    /// `fen` with the colors swapped and the board flipped vertically: the same position seen from
    /// the other side.
    fn color_mirror(fen: &str) -> String {
        let swap = |c: char| {
            if c.is_ascii_uppercase() {
                c.to_ascii_lowercase()
            } else {
                c.to_ascii_uppercase()
            }
        };
        let parts: Vec<&str> = fen.split(' ').collect();
        let board: Vec<String> = parts[0]
            .split('/')
            .rev()
            .map(|rank| rank.chars().map(swap).collect())
            .collect();
        let turn = if parts[1] == "w" { "b" } else { "w" };
        let castling: String = if parts[2] == "-" {
            "-".into()
        } else {
            let mut flags: Vec<char> = parts[2].chars().map(swap).collect();
            flags.sort_by_key(|c| "KQkq".find(*c));
            flags.into_iter().collect()
        };
        let en_passant = match parts[3].as_bytes() {
            [file, b'3'] => format!("{}6", *file as char),
            [file, b'6'] => format!("{}3", *file as char),
            _ => "-".into(),
        };
        format!(
            "{} {turn} {castling} {en_passant} {} {}",
            board.join("/"),
            parts[4],
            parts[5]
        )
    }

    /// A position and its color mirror (colors swapped, board flipped, side to move swapped) have
    /// the same logit for their side to move: the network sees the same position.
    #[test]
    fn the_color_mirror_of_a_position_has_the_same_logit() {
        let net = net();
        for fen in [
            START_FEN,
            "r3k2r/pppq1ppp/2npbn2/2b1p3/2B1P3/2NP1N2/PPPQ1PPP/R3K2R w KQkq - 0 1",
            "4k3/pp3ppp/8/2pPp3/8/8/PPP2PPP/4K3 w - e6 0 1",
            "6k1/5ppp/8/8/3q4/8/5PPP/3R2K1 b - - 0 1",
        ] {
            let pos = position_from_fen(fen).unwrap();
            let mirrored = position_from_fen(&color_mirror(fen)).unwrap();
            let a = NetState::new(&net, &pos).logit(&pos);
            let b = NetState::new(&net, &mirrored).logit(&mirrored);
            assert!((a - b).abs() < TOLERANCE, "{fen}: {a} {b}");
        }
    }

    #[test]
    fn incremental_equals_full() {
        let seen = check_net(&net());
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
                let mut after = pos.clone();
                after.play_unchecked(m);
                state.apply(pos.turn(), &m, after.board());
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
    fn underpromotions_keep_the_sums() {
        check_underpromotions(&net());
    }
}
