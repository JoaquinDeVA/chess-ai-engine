//! The clock and the budget: limits, scaling and when an iteration is started.

use crate::search::*;

use super::helpers::*;

#[test]
fn a_budget_given_while_searching_is_visible() {
    let limits = TimeLimits::new(f64::INFINITY, f64::INFINITY);
    limits.start_budget(0.0, 1.0, 2.0);
    assert_eq!((limits.soft(), limits.hard()), (1.0, 2.0));
}

#[test]
fn the_scale_applies_to_the_budget_and_not_to_the_time_before_it() {
    // Budget 1.5 s from second 2.3.
    let limits = TimeLimits::new(f64::INFINITY, f64::INFINITY);
    limits.start_budget(2.3, 1.5, f64::INFINITY);
    assert!((limits.scaled_soft(1.0) - 3.8).abs() < 1e-9);
    assert!((limits.scaled_soft(2.0) - 5.3).abs() < 1e-9);
    assert!((limits.scaled_soft(0.5) - 3.05).abs() < 1e-9);
    // Without a start the whole limit is the budget.
    let plain = TimeLimits::new(3.8, f64::INFINITY);
    assert!((plain.scaled_soft(0.5) - 1.9).abs() < 1e-9);
}

#[test]
fn a_ponderhit_counts_a_long_ponder_as_part_of_the_move() {
    // Soft 1 s, hard 6 s: whether it stops, the scaled soft limit and the hard one.
    let hit = |pondered: f64, scale: f64| {
        let limits = TimeLimits::new(f64::INFINITY, f64::INFINITY);
        limits.set_scale(scale);
        let stop = limits.ponder_hit(pondered, 1.0, 6.0);
        (stop, limits.scaled_soft(scale), limits.hard())
    };
    // Shorter than the soft limit: the whole budget starts at the hit.
    assert_eq!(hit(0.5, 2.5), (false, 3.0, 6.5));
    // Longer, with an unsettled move: it goes on up to the scaled soft limit, counted from `go`.
    assert_eq!(hit(2.0, 2.5), (false, 2.5, 8.0));
    // Past that, or with a settled move: it stops at once.
    assert!(hit(3.0, 2.5).0);
    assert!(hit(1.5, 0.75).0);
}

#[test]
fn a_search_cut_by_the_clock_stores_nothing() {
    let mut memory = Memory::default();
    let result = alpha_beta(
        &mut state(START),
        &material(),
        &mut memory,
        &Options::default(),
        3,
        &Control::new(&limits(-1.0), &no_time),
    );
    assert!(result.truncated && result.best.is_none());
    assert!(memory.table.is_empty());
}

#[test]
fn the_deepening_reports_the_depth_limit() {
    let (best, stats) = run(START, 4, 1e6, 1e6, 0.0);
    assert!(best.is_some());
    assert_eq!(
        (stats.completed_depth, stats.stop_reason),
        (4, StopReason::MaxDepth)
    );
    assert_eq!(stats.iterations.len(), 4);
}

#[test]
fn an_exhausted_budget_still_completes_min_depth_and_then_stops() {
    let (_, stats) = run(START, 8, 0.0, 1e12, 1e-3);
    assert_eq!(
        (stats.completed_depth, stats.stop_reason),
        (1, StopReason::Budget)
    );
}

#[test]
fn an_iteration_the_hard_limit_would_cut_is_not_started() {
    // Every reading of the clock takes 0.1 fake seconds, and an iteration of under 2,048 nodes
    // reads it about four times: depths 1 to 5 end before 2.2 seconds. After the last one, 3.5
    // times its duration no longer fits under the limit, so depth 6 is not started and nothing
    // is thrown away.
    let (best, stats) = run(START, 6, 1e9, 2.2, 0.1);
    assert_eq!(stats.stop_reason, StopReason::Budget);
    assert!(stats.completed_depth >= 1, "{stats:?}");
    assert!(best.is_some());
}

#[test]
fn the_first_iteration_may_be_partial_when_nothing_else_exists() {
    let (best, stats) = run(START, 6, 1e9, -1.0, 0.0);
    assert!(best.is_none() && stats.completed_depth == 0);
    assert_eq!(stats.stop_reason, StopReason::Truncated);
}

#[test]
fn an_iteration_that_would_end_far_past_the_soft_limit_is_not_started() {
    // Same fake clock, a soft limit of 0.2 s and a far hard limit: after min_depth the soft limit
    // is passed, so the search stops there, and no iteration is cut.
    let (best, stats) = run(START, 8, 0.2, 1e9, 0.1);
    assert_eq!(stats.stop_reason, StopReason::Budget);
    assert!(best.is_some());
}

#[test]
fn the_node_limit_covers_all_the_iterations_of_a_move() {
    let (best, stats) = run_with(START, 1e9, 1e12, 0.0, |control| {
        control.max_depth = 12;
        control.node_limit = Some(3000);
    });
    assert!(best.is_some());
    assert!(stats.completed_depth >= 1);
    // The cut is seen when a node is entered: the nodes already open add a few.
    assert!(stats.nodes_visited < 3100, "{stats:?}");
}

#[test]
fn a_zero_node_limit_still_gives_a_move_from_depth_1() {
    // Depth 1 ignores the node limit: without it the first node would cut the search with no move.
    let (best, stats) = run_with(START, 1e9, 1e12, 0.0, |control| {
        control.max_depth = 6;
        control.node_limit = Some(0);
    });
    assert!(best.is_some(), "{stats:?}");
    assert_eq!(
        (stats.completed_depth, stats.stop_reason),
        (1, StopReason::Budget)
    );
}
