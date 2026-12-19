//! The iterative deepening of one thread: depth 1, 2, ... and when to stop.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use shakmaty::Move;

use super::clock_policy::{budget_spent, soft_scale};
use crate::board::GameState;
use crate::eval::Net;
use crate::search::alpha_beta::{rotated_alpha_beta_with_scratch, SearchScratch};
use crate::search::control::{Control, MIN_DEPTH};
use crate::search::memory::Memory;
use crate::search::options::*;
use crate::search::stats::*;

/// The deepening of one thread: the move and the statistics, which carry the value of the last
/// completed iteration. With helper threads, it keeps `main_depth` on the depth it is searching.
pub(super) fn deepen(
    state: &mut GameState,
    net: &Net,
    memory: &mut Memory,
    options: &Options,
    control: &Control,
    main_depth: Option<&AtomicUsize>,
) -> (Option<Move>, Stats) {
    let clock = control.clock;
    let mut best_move: Option<Move> = None;
    let mut total_nodes = 0u64;
    let mut completed_depth = 0usize;
    let mut iterations: Vec<IterationInfo> = Vec::new();
    let mut stop_reason = StopReason::MaxDepth;
    let mut stable_iterations = 0usize;
    let mut scale = 1.0;
    let mut last_value: Option<i32> = None;
    let mut scratch = SearchScratch::new(net, state.pos(), true);

    for depth in 1..=control.max_depth {
        if let Some(main_depth) = main_depth {
            main_depth.store(depth, Relaxed);
        }
        let iteration_start = clock();
        // The node limit is for the whole move: each iteration gets what is left of it. Depth 1
        // ignores it (only the stop flag and the clock cut it), so that a tiny limit (`nodes 0`)
        // does not abort at the root with no move: depth 1 is a few nodes and gives the move.
        let remaining = Control {
            node_limit: control
                .node_limit
                .filter(|_| depth > 1)
                .map(|limit| limit.saturating_sub(total_nodes)),
            ..*control
        };
        if depth > 1 && remaining.node_limit == Some(0) {
            stop_reason = StopReason::Budget;
            break;
        }
        let result = rotated_alpha_beta_with_scratch(
            state,
            &mut scratch,
            memory,
            options,
            depth as i32,
            &remaining,
            0,
            depth > 1,
        );
        let seconds = clock() - iteration_start;
        iterations.push(IterationInfo {
            depth,
            nodes: result.nodes,
        });
        total_nodes += result.nodes;

        // A cut iteration is discarded: its value comes from a search that stopped half way.
        if result.truncated {
            // Better a partial answer than none at all.
            best_move = best_move.or(result.best);
            stop_reason = StopReason::Truncated;
            break;
        }
        stable_iterations = if result.best.is_some() && result.best == best_move {
            stable_iterations + 1
        } else {
            0
        };
        last_value = Some(result.value);
        best_move = result.best;
        completed_depth = depth;
        if let Some(report) = control.report {
            report(&Progress {
                depth,
                seldepth: result.seldepth,
                value: result.value,
                nodes: total_nodes,
                seconds: clock(),
                hashfull: memory.table.hashfull(),
                pv: result.pv,
            });
        }
        scale = soft_scale(depth, stable_iterations, result.best_share);
        control.limits.set_scale(scale);
        if depth >= MIN_DEPTH && budget_spent(control, scale, seconds) {
            stop_reason = StopReason::Budget;
            break;
        }
    }

    let stats = Stats {
        nodes_visited: total_nodes,
        completed_depth,
        value: last_value,
        iterations,
        stop_reason,
        stable_iterations,
        soft_scale: scale,
        outvoted: false,
    };
    (best_move, stats)
}
