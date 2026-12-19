//! The counters of the search beyond nodes and depth, recorded only with `search-diagnostics`.

use shakmaty::Move;

use super::ordering::MAX_KILLERS_PER_PLY;
use crate::board::{is_noisy, move_id, MoveId};

/// Counters collected over every search made with one [`Memory`](super::Memory). Without the
/// `search-diagnostics` feature they stay at zero and recording them costs nothing.
#[derive(Clone, Copy, Debug, Default)]
pub struct SearchDiagnostics {
    /// Nodes of the quiescence search (the horizon node itself is not one of them).
    pub quiescence_nodes: u64,
    /// Table lookups, those that found the position, and those that ended the node.
    pub table_probes: u64,
    pub table_hits: u64,
    pub table_cuts: u64,
    /// Static evaluations, and those of a position the table already holds.
    pub evaluations: u64,
    pub evaluations_in_table: u64,
    /// Beta cutoffs of the main search, and those of the first move tried.
    pub cuts: u64,
    pub first_move_cuts: u64,
    /// Cutoffs by a quiet killer that is not the table move, by its slot (0 is the oldest).
    pub killer_cuts: [u64; MAX_KILLERS_PER_PLY],
    /// Nodes that are a draw by repetition.
    pub repetition_draws: u64,
    /// Entries stored, and those with a draw by repetition somewhere in their subtree.
    pub stores: u64,
    pub stores_over_repetition: u64,
    /// Stores that evicted an entry of another position, and those where it was deeper.
    pub evictions: u64,
    pub deeper_evictions: u64,
}

/// What one recorded event adds to its counter.
const ONE: u64 = cfg!(feature = "search-diagnostics") as u64;

impl SearchDiagnostics {
    #[inline]
    pub(super) fn table_probe(&mut self) {
        self.table_probes += ONE;
    }

    #[inline]
    pub(super) fn table_hit(&mut self) {
        self.table_hits += ONE;
    }

    #[inline]
    pub(super) fn table_cut(&mut self) {
        self.table_cuts += ONE;
    }

    #[inline]
    pub(super) fn evaluation(&mut self, in_table: bool) {
        self.evaluations += ONE;
        self.evaluations_in_table += ONE * u64::from(in_table);
    }

    #[inline]
    pub(super) fn repetition_draw(&mut self) {
        self.repetition_draws += ONE;
    }

    #[inline]
    pub(super) fn quiescence_node(&mut self) {
        self.quiescence_nodes += ONE;
    }

    /// A move (its id) cut a node; `killers` are those of the node, oldest first.
    #[inline]
    pub(super) fn cutoff(
        &mut self,
        first_move: bool,
        m: &Move,
        table_move: Option<MoveId>,
        killers: &[MoveId],
    ) {
        if ONE == 0 {
            return;
        }
        self.cuts += 1;
        self.first_move_cuts += u64::from(first_move);
        let id = move_id(m);
        if !first_move && !is_noisy(m) && table_move != Some(id) {
            if let Some(slot) = killers.iter().position(|&killer| killer == id) {
                self.killer_cuts[slot] += 1;
            }
        }
    }

    #[inline]
    pub(super) fn store(&mut self, over_repetition: bool, evicted_depth: Option<i32>, depth: i32) {
        self.stores += ONE;
        self.stores_over_repetition += ONE * u64::from(over_repetition);
        if let Some(evicted_depth) = evicted_depth {
            self.evictions += ONE;
            self.deeper_evictions += ONE * u64::from(evicted_depth > depth);
        }
    }
}
