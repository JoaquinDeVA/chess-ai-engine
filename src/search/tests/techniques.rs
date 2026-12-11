//! The pruning and reduction techniques must not lose what a plain search finds.

use crate::board::uci_string;
use crate::search::*;

use super::helpers::*;

#[test]
fn the_search_techniques_keep_the_forced_mate_and_the_hanging_queen() {
    // LMR, RFP, IIR and futility all work in these searches: none may lose a mate in two or a
    // free queen.
    assert_eq!(quiescent(MATE_IN_TWO, 6).value, MATE - 3);
    for depth in [3, 5] {
        assert_eq!(
            quiescent(HANGING_QUEEN, depth)
                .best
                .as_ref()
                .map(uci_string)
                .as_deref(),
            Some("d2d5")
        );
    }
}

#[test]
fn a_mate_in_one_is_found_at_depth_one_without_quiescence() {
    let result = fixed(MATE_IN_ONE, 1);
    assert_eq!(
        result.best.as_ref().map(uci_string).as_deref(),
        Some("a1a8")
    );
    assert_eq!(result.value, MATE - 1);
}

#[test]
fn the_same_search_visits_the_same_nodes_every_time() {
    // Pruning, reductions and ordering depend only on the position and the tables of the search.
    let first = run(START, 5, 1e9, 1e12, 0.0).1;
    let second = run(START, 5, 1e9, 1e12, 0.0).1;
    assert_eq!(first.nodes_visited, second.nodes_visited);
    assert_eq!(first.value, second.value);
}

#[test]
fn a_cut_search_by_nodes_is_deterministic_and_still_has_a_legal_move() {
    let cut = |nodes| {
        run_with(START, 1e9, 1e12, 0.0, |control| {
            control.max_depth = 30;
            control.node_limit = Some(nodes);
        })
    };
    let (best, stats) = cut(2_000);
    let (again, stats_again) = cut(2_000);
    assert_eq!(best, again);
    assert_eq!(stats.nodes_visited, stats_again.nodes_visited);
    let best = best.expect("a cut search keeps the move of its last iteration");
    assert!(ids(START, &[best.as_str()]).len() == 1, "{best} is legal");
}

#[test]
fn the_deeper_search_keeps_the_hanging_queen_with_and_without_quiescence() {
    for quiescence in [0, 4] {
        let result = search(HANGING_QUEEN, 4, quiescence);
        assert_eq!(
            result.best.as_ref().map(uci_string).as_deref(),
            Some("d2d5")
        );
    }
}
