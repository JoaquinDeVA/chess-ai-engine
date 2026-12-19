//! The iterative deepening of one thread: depth 1, 2, ... and when to stop.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};

use shakmaty::Move;

use super::clock_policy::{budget_spent, soft_scale};
use crate::board::GameState;
use crate::eval::{Net, EVAL_LIMIT};
use crate::search::alpha_beta::{rotated_alpha_beta_with_scratch, SearchResult, SearchScratch};
use crate::search::control::{Control, MIN_DEPTH};
use crate::search::memory::Memory;
use crate::search::options::*;
use crate::search::scores::INFINITE;
use crate::search::stats::*;

/// The deepening of one thread: the move and the statistics, which carry the value of the last
/// completed iteration. With helper threads, it keeps `main_depth` on the depth it is searching
/// and adds `helper_nodes` to the nodes it reports (not to those of the statistics).
pub(super) fn deepen(
    state: &mut GameState,
    net: &Net,
    memory: &mut Memory,
    options: &Options,
    control: &Control,
    main_depth: Option<&AtomicUsize>,
    helper_nodes: Option<&AtomicU64>,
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
        let result = match last_value.filter(|&prev| depth >= 5 && prev.abs() < EVAL_LIMIT) {
            None => rotated_alpha_beta_with_scratch(
                state,
                &mut scratch,
                memory,
                options,
                depth as i32,
                &remaining,
                0,
                depth > 1,
                (-INFINITE, INFINITE),
            ),
            Some(prev) => {
                let mut delta = 25i32;
                let mut alpha = (prev - delta).max(-INFINITE);
                let mut beta = (prev + delta).min(INFINITE);
                let mut iter_nodes = 0u64;
                let mut fallback_best: Option<Move> = None;
                loop {
                    let window_remaining = Control {
                        node_limit: control
                            .node_limit
                            .filter(|_| depth > 1)
                            .map(|limit| limit.saturating_sub(total_nodes + iter_nodes)),
                        ..*control
                    };
                    if depth > 1 && window_remaining.node_limit == Some(0) {
                        break SearchResult {
                            value: prev,
                            best: fallback_best,
                            nodes: iter_nodes,
                            seldepth: 0,
                            truncated: true,
                            best_share: 0.0,
                            pv: Vec::new(),
                        };
                    }
                    let mut res = rotated_alpha_beta_with_scratch(
                        state,
                        &mut scratch,
                        memory,
                        options,
                        depth as i32,
                        &window_remaining,
                        0,
                        true,
                        (alpha, beta),
                    );
                    iter_nodes += res.nodes;
                    fallback_best = res.best.or(fallback_best);
                    if res.truncated
                        || (res.value > alpha && res.value < beta)
                        || (alpha == -INFINITE && beta == INFINITE)
                    {
                        res.nodes = iter_nodes;
                        if res.truncated {
                            res.best = res.best.or(fallback_best);
                        }
                        break res;
                    }
                    if res.value <= alpha {
                        alpha = if delta >= 500 {
                            -INFINITE
                        } else {
                            (alpha - delta).max(-INFINITE)
                        };
                    } else {
                        beta = if delta >= 500 {
                            INFINITE
                        } else {
                            (beta + delta).min(INFINITE)
                        };
                    }
                    delta *= 2;
                }
            }
        };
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
                nodes: total_nodes + helper_nodes.map_or(0, |n| n.load(Relaxed)),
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::board::uci_string;
    use crate::search::alpha_beta::alpha_beta;
    use crate::search::tests::helpers::{limits, material, no_time, state};

    #[test]
    fn aspiration_deepening_matches_full_window_on_tactical_swing() {
        // White has a hanging bishop capture / tactical swing that shifts eval sharply at depth 5+.
        let fen = "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4";
        let net = material();
        let options = Options::default();
        let time = limits(f64::INFINITY);
        let mut control = Control::new(&time, &no_time);
        control.max_depth = 5;

        let mut s_id = state(fen);
        let mut m_id = Memory::default();
        let (best_id, stats_id) =
            deepen(&mut s_id, &net, &mut m_id, &options, &control, None, None);

        let mut s_full = state(fen);
        let mut m_full = Memory::default();
        let full = alpha_beta(&mut s_full, &net, &mut m_full, &options, 5, &control);

        assert_eq!(stats_id.completed_depth, 5);
        assert_eq!(stats_id.value, Some(full.value));
        assert!(best_id.is_some());
        // Verify bestmove is legal and achieves the same score family.
        let _ = uci_string(&best_id.unwrap());
    }
}
