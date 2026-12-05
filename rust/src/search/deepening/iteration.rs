//! The iterative deepening of one thread: depth 1, 2, ... and when to stop.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use shakmaty::Move;

use super::clock_policy::budget_spent;
use crate::board::GameState;
use crate::eval::Net;
use crate::search::alpha_beta::alpha_beta;
use crate::search::control::Control;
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
    max_depth: usize,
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
    let mut last_value: Option<i32> = None;

    for depth in 1..=max_depth {
        if let Some(main_depth) = main_depth {
            main_depth.store(depth, Relaxed);
        }
        let iteration_start = clock();
        // The node limit is for the whole move: each iteration gets what is left of it.
        let remaining = options.node_limit.map(|limit| Options {
            node_limit: Some(limit.saturating_sub(total_nodes)),
            ..options.clone()
        });
        if depth > 1 && remaining.as_ref().is_some_and(|o| o.node_limit == Some(0)) {
            stop_reason = StopReason::Budget;
            break;
        }
        let options_now = remaining.as_ref().unwrap_or(options);
        let result = alpha_beta(state, net, memory, options_now, depth as i32, control);
        let seconds = clock() - iteration_start;
        iterations.push(IterationInfo {
            depth,
            nodes: result.nodes,
            truncated: result.truncated,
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
        if depth >= options.min_depth
            && budget_spent(
                control,
                depth,
                stable_iterations,
                result.best_share,
                seconds,
            )
        {
            stop_reason = StopReason::Budget;
            break;
        }
    }

    let stats = Stats {
        nodes_visited: total_nodes,
        truncated: stop_reason == StopReason::Truncated && best_move.is_none(),
        completed_depth,
        value: last_value,
        iterations,
        stop_reason,
    };
    (best_move, stats)
}
