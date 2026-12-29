//! The principal variation: the line each node of the search believes best, kept as a triangular table.

use crate::board::Move;

/// Plies the table holds; a node deeper than this (check extensions on top of the depth) adds nothing.
pub(super) const MAX_PLY: usize = 128;

pub(super) struct PrincipalVariation {
    /// `lines[ply]` is the line found from the node at `ply`, `lengths[ply]` its moves.
    lines: Box<[[Move; MAX_PLY]]>,
    lengths: [usize; MAX_PLY],
}

impl PrincipalVariation {
    pub(super) fn new() -> PrincipalVariation {
        PrincipalVariation {
            lines: vec![[Move::NONE; MAX_PLY]; MAX_PLY].into_boxed_slice(),
            lengths: [0; MAX_PLY],
        }
    }

    /// Forget the previous iteration's root line while keeping the allocation.
    pub(super) fn reset(&mut self) {
        self.lengths[0] = 0;
    }

    /// The node at `ply` starts with no line (it may end before it finds one).
    pub(super) fn clear(&mut self, ply: i32) {
        if let Some(length) = self.lengths.get_mut(ply as usize) {
            *length = 0;
        }
    }

    /// The node at `ply` found `m` best: its line is `m` followed by the line of the child.
    pub(super) fn set(&mut self, ply: i32, m: Move) {
        let ply = ply as usize;
        if ply >= MAX_PLY {
            return;
        }
        let child = if ply + 1 < MAX_PLY {
            self.lengths[ply + 1].min(MAX_PLY - 1)
        } else {
            0
        };
        let (head, tail) = self.lines.split_at_mut(ply + 1);
        head[ply][0] = m;
        if child > 0 {
            head[ply][1..=child].copy_from_slice(&tail[0][..child]);
        }
        self.lengths[ply] = child + 1;
    }

    /// The line found from the root.
    pub(super) fn root_line(&self) -> &[Move] {
        &self.lines[0][..self.lengths[0]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_its_move_followed_by_the_line_of_the_child() {
        let mut pv = PrincipalVariation::new();
        let moves: Vec<Move> = (1..=3).map(Move::from_raw).collect();
        pv.set(2, moves[2]);
        pv.set(1, moves[1]);
        pv.set(0, moves[0]);
        assert_eq!(pv.root_line(), moves.as_slice());
        // A child that ends without a line leaves only the move.
        pv.clear(1);
        pv.set(0, moves[0]);
        assert_eq!(pv.root_line(), &moves[..1]);
    }

    #[test]
    fn plies_beyond_the_table_are_ignored() {
        let mut pv = PrincipalVariation::new();
        pv.clear(MAX_PLY as i32 + 5);
        pv.set(MAX_PLY as i32 - 1, Move::from_raw(7));
        pv.set(MAX_PLY as i32, Move::from_raw(8));
    }
}
