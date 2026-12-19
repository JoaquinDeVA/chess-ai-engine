//! Killer moves: quiet moves that cut a sibling node at the same ply.

use arrayvec::ArrayVec;
use shakmaty::Move;

use crate::board::{move_id, MoveId};

/// Number of killer moves remembered per ply.
pub const MAX_KILLERS_PER_PLY: usize = 3;
/// Maximum ply tracked in the fixed killer table.
const MAX_PLY: usize = 128;

/// Killer moves by ply, oldest first, identified by their squares and promotion (as `chess.Move`
/// compares them), not by what they capture.
pub struct Killers {
    /// The killers of each ply, oldest first (last slot is most recent).
    by_ply: Box<[ArrayVec<MoveId, MAX_KILLERS_PER_PLY>; MAX_PLY]>,
}

impl Default for Killers {
    fn default() -> Killers {
        Killers {
            by_ply: Box::new(std::array::from_fn(|_| ArrayVec::new())),
        }
    }
}

impl Killers {
    pub fn clear(&mut self) {
        for ids in &mut *self.by_ply {
            ids.clear();
        }
    }

    pub fn get(&self, ply: i32) -> &[MoveId] {
        self.by_ply.get(ply as usize).map_or(&[], |ids| ids)
    }

    /// Remember `m` as the most recent killer of `ply` (at most `MAX_KILLERS_PER_PLY` per ply).
    pub fn record(&mut self, ply: i32, m: Move) {
        let Some(ids) = self.by_ply.get_mut(ply as usize) else {
            return;
        };
        let id = move_id(&m);
        if let Some(pos) = ids.iter().position(|&k| k == id) {
            ids.remove(pos);
            ids.push(id);
            return;
        }
        if ids.is_full() {
            ids.remove(0);
        }
        ids.push(id);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::ordering::test_support::quiet;
    use shakmaty::Square;

    #[test]
    fn killers_keep_three_per_ply_without_repeats_and_promote_on_reuse() {
        let mut killers = Killers::default();
        let moves: Vec<Move> = (0..5)
            .map(|i| quiet(Square::new(i), Square::new(i + 16)))
            .collect();
        for m in &moves {
            killers.record(4, *m);
        }
        killers.record(4, moves[4]);
        assert_eq!(
            killers.get(4),
            &moves[2..5].iter().map(move_id).collect::<Vec<_>>()[..]
        );
        // Re-recording the oldest killer promotes it to the newest slot.
        killers.record(4, moves[2]);
        assert_eq!(
            killers.get(4),
            &[move_id(&moves[3]), move_id(&moves[4]), move_id(&moves[2])]
        );
        assert!(killers.get(2).is_empty());
        assert!(killers.get(MAX_PLY as i32 + 5).is_empty());
    }
}
