//! The principal variation: the line each node of the search believes best, kept as a triangular table.

use crate::board::MoveId;

/// Plies the table holds; a node deeper than this (check extensions on top of the depth) adds nothing.
pub(super) const MAX_PLY: usize = 128;

pub(super) struct PrincipalVariation {
    /// `lines[ply]` is the line found from the node at `ply`, `lengths[ply]` its moves.
    lines: Box<[[MoveId; MAX_PLY]]>,
    lengths: [usize; MAX_PLY],
}

impl PrincipalVariation {
    pub(super) fn new() -> PrincipalVariation {
        PrincipalVariation {
            lines: vec![[MoveId::default(); MAX_PLY]; MAX_PLY].into_boxed_slice(),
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

    /// The node at `ply` found `id` best: its line is `id` followed by the line of the child.
    pub(super) fn set(&mut self, ply: i32, id: MoveId) {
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
        head[ply][0] = id;
        if child > 0 {
            head[ply][1..=child].copy_from_slice(&tail[0][..child]);
        }
        self.lengths[ply] = child + 1;
    }

    /// The line found from the root.
    pub(super) fn root_line(&self) -> &[MoveId] {
        &self.lines[0][..self.lengths[0]]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_is_its_move_followed_by_the_line_of_the_child() {
        let mut pv = PrincipalVariation::new();
        let ids: Vec<MoveId> = (1..=3).map(MoveId::from_bits).collect();
        pv.set(2, ids[2]);
        pv.set(1, ids[1]);
        pv.set(0, ids[0]);
        assert_eq!(pv.root_line(), ids.as_slice());
        // A child that ends without a line leaves only the move.
        pv.clear(1);
        pv.set(0, ids[0]);
        assert_eq!(pv.root_line(), &ids[..1]);
    }

    #[test]
    fn plies_beyond_the_table_are_ignored() {
        let mut pv = PrincipalVariation::new();
        pv.clear(MAX_PLY as i32 + 5);
        pv.set(MAX_PLY as i32 - 1, MoveId::from_bits(7));
        pv.set(MAX_PLY as i32, MoveId::from_bits(8));
    }
}
