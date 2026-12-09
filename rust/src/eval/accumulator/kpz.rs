//! The accumulator for the inputs of `pst_threats_kpz` (`features/kpz.rs`): the rows of the pieces
//! depend on the block of the king of the view, and the rows of the pawn structure on the pawns of
//! both colors, so each frame also keeps those. A move that leaves the block of a king alone and
//! does not touch a pawn costs what it does with `pst_threats`; one that moves, takes or promotes
//! a pawn adds and takes off the rows of the pawns whose structure changes; one that moves a king
//! to another block rebuilds the view of that king from the board.

use shakmaty::{Bitboard, Board, Chess, Color, Move, Position, Role};

use super::{add_row, changes, slot, sub_row, NetState, FIRST_FRAMES};
use crate::eval::features::{king_bucket, pawn_kinds, pawn_row, piece_row, PawnKinds};

/// What a frame of the accumulator was built with, besides its sums.
#[derive(Clone, Copy, Default)]
pub(super) struct KpzFrame {
    /// Block of the king of each view, by `slot` of its color.
    buckets: [u8; 2],
    /// The pawns of each color.
    pawns: [Bitboard; 2],
    /// Their structure.
    kinds: PawnKinds,
}

impl NetState<'_> {
    /// The first frame of the stack, built from `board`.
    pub(super) fn start_kpz(&mut self, board: &Board) {
        let pawns = Color::ALL.map(|color| board.pawns() & board.by_color(color));
        let frame = KpzFrame {
            buckets: Color::ALL.map(|color| {
                king_bucket(color, board.king_of(color).expect("a king per side")) as u8
            }),
            pawns,
            kinds: pawn_kinds(pawns),
        };
        self.kpz = vec![frame; FIRST_FRAMES];
        for view in Color::ALL {
            self.refresh_kpz(view, board, &frame);
        }
    }

    /// Builds the accumulator of `view` in the current frame from the bias, the rows of the pieces
    /// of `board` in the block of `frame` and the rows of its pawn structure.
    fn refresh_kpz(&mut self, view: Color, board: &Board, frame: &KpzFrame) {
        let net = self.net;
        let bucket = usize::from(frame.buckets[slot(view)]);
        self.acc(view).copy_from_slice(net.first_bias());
        for (square, piece) in board {
            let row = piece_row(bucket, view, piece.color, piece.role, square);
            add_row(self.acc(view), net.first_row(row));
        }
        for (kind, by_color) in frame.kinds.iter().enumerate() {
            for color in Color::ALL {
                for square in by_color[slot(color)] {
                    add_row(
                        self.acc(view),
                        net.first_row(pawn_row(view, kind, color, square)),
                    );
                }
            }
        }
    }

    /// Room for the top frame in `kpz`; the frame holds whatever was there.
    #[inline(never)]
    fn grow_kpz(&mut self) {
        if self.top >= self.kpz.len() {
            self.kpz.resize(2 * self.kpz.len(), KpzFrame::default());
        }
    }

    /// The new top frame of `kpz` is the one below it, as `apply_null` leaves the sums.
    #[inline(never)]
    pub(super) fn step_up_kpz(&mut self) {
        self.grow_kpz();
        self.kpz[self.top] = self.kpz[self.top - 1];
    }

    /// `apply` for the inputs of `pst_threats_kpz`; kept out of line so that `apply` of the network
    /// that plays stays as small as it was.
    #[inline(never)]
    pub(super) fn apply_kpz(&mut self, pos: &Chess, m: &Move) {
        let (pieces, count) = changes(pos.turn(), m);
        let pieces = &pieces[..count];
        self.step_up();
        self.grow_kpz();
        let parent = self.kpz[self.top - 1];
        let mut frame = parent;
        for &(piece, square, put) in pieces {
            match piece.role {
                Role::King if put => {
                    frame.buckets[slot(piece.color)] = king_bucket(piece.color, square) as u8;
                }
                Role::Pawn => frame.pawns[slot(piece.color)] ^= Bitboard::from(square),
                _ => {}
            }
        }
        let pawns_changed = frame.pawns != parent.pawns;
        if pawns_changed {
            frame.kinds = pawn_kinds(frame.pawns);
        }
        let rebuilt = [0, 1].map(|view| frame.buckets[view] != parent.buckets[view]);
        let board = rebuilt.contains(&true).then(|| {
            let mut board = pos.board().clone();
            // Everything comes off before anything goes on: a capture takes the piece off the
            // square the mover's piece lands on.
            for &(_, square, put) in pieces {
                if !put {
                    board.discard_piece_at(square);
                }
            }
            for &(piece, square, put) in pieces {
                if put {
                    board.set_piece_at(square, piece);
                }
            }
            board
        });
        // The pawns that leave and come into each structure, the same for both views.
        let moved = pawns_changed.then(|| {
            let mut gone = PawnKinds::default();
            let mut came = PawnKinds::default();
            for (kind, (g, c)) in gone.iter_mut().zip(&mut came).enumerate() {
                let (old, new) = (parent.kinds[kind], frame.kinds[kind]);
                *g = [0, 1].map(|color| old[color] & !new[color]);
                *c = [0, 1].map(|color| new[color] & !old[color]);
            }
            (gone, came)
        });
        let net = self.net;
        let width = self.width;
        for view in Color::ALL {
            if let Some(board) = board.as_ref().filter(|_| rebuilt[slot(view)]) {
                self.refresh_kpz(view, board, &frame);
                continue;
            }
            let bucket = usize::from(frame.buckets[slot(view)]);
            let range = slot(view) * width..(slot(view) + 1) * width;
            let (from, to) = self.parent_and_child();
            let to = &mut to[range.clone()];
            to.copy_from_slice(&from[range]);
            for &(piece, square, put) in pieces {
                let row = net.first_row(piece_row(bucket, view, piece.color, piece.role, square));
                if put {
                    add_row(to, row);
                } else {
                    sub_row(to, row);
                }
            }
            if let Some((gone, came)) = &moved {
                for kind in 0..gone.len() {
                    for color in Color::ALL {
                        for square in gone[kind][slot(color)] {
                            sub_row(to, net.first_row(pawn_row(view, kind, color, square)));
                        }
                        for square in came[kind][slot(color)] {
                            add_row(to, net.first_row(pawn_row(view, kind, color, square)));
                        }
                    }
                }
            }
        }
        self.kpz[self.top] = frame;
    }
}
