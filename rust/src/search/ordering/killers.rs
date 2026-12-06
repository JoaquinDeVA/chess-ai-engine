//! Killer moves: quiet moves that cut a sibling node at the same ply.

use shakmaty::Move;

use crate::board::{move_id, MoveId};

/// Number of killer moves remembered per ply.
pub const MAX_KILLERS_PER_PLY: usize = 3;

/// Killer moves by ply, identified by their squares and promotion (as `chess.Move`
/// compares them), not by what they capture.
#[derive(Default)]
pub struct Killers {
    /// The killers of each ply, oldest first, and how many there are.
    by_ply: Vec<([MoveId; MAX_KILLERS_PER_PLY], u8)>,
}

impl Killers {
    pub fn clear(&mut self) {
        self.by_ply.clear();
    }

    pub fn get(&self, ply: i32) -> &[MoveId] {
        self.by_ply
            .get(ply as usize)
            .map_or(&[], |(ids, count)| &ids[..usize::from(*count)])
    }

    /// Remember `m` as a killer of `ply` (at most `MAX_KILLERS_PER_PLY` per ply).
    pub fn record(&mut self, ply: i32, m: Move) {
        let ply = ply as usize;
        if self.by_ply.len() <= ply {
            self.by_ply.resize(ply + 1, Default::default());
        }
        let (ids, count) = &mut self.by_ply[ply];
        let id = move_id(&m);
        let stored = usize::from(*count);
        if ids[..stored].contains(&id) {
            return;
        }
        if stored < MAX_KILLERS_PER_PLY {
            ids[stored] = id;
            *count += 1;
        } else {
            ids.copy_within(1.., 0);
            ids[MAX_KILLERS_PER_PLY - 1] = id;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::search::ordering::test_support::quiet;
    use shakmaty::Square;

    #[test]
    fn killers_keep_three_per_ply_without_repeats() {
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
        assert!(killers.get(2).is_empty());
    }
}
