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
fn the_quiescence_stops_at_the_node_limit_and_flags_the_cut() {
    for limit in [1, 2] {
        let options = Options {
            quiescence_plies: 4,
            ..Options::default()
        };
        let time = limits(f64::INFINITY);
        let mut control = Control::new(&time, &no_time);
        control.node_limit = Some(limit);
        let mut game = state(HANGING_QUEEN);
        let before = game.key();
        let result = alpha_beta(
            &mut game,
            &material(),
            &mut Memory::default(),
            &options,
            0,
            &control,
        );
        assert!(result.truncated, "limit {limit}");
        assert_eq!(result.nodes, limit);
        assert_eq!(game.key(), before);
    }
}

#[test]
fn a_deep_search_of_a_perpetual_check_stays_within_the_ply_limit() {
    // The queen can check for ever and every check extends the search.
    let options = Options {
        quiescence_plies: 4,
        ..Options::default()
    };
    let time = limits(f64::INFINITY);
    let mut control = Control::new(&time, &no_time);
    control.node_limit = Some(50_000);
    let mut game = state("7k/7p/8/8/8/8/rr6/4Q2K w - - 0 1");
    let before = game.key();
    let result = alpha_beta(
        &mut game,
        &material(),
        &mut Memory::default(),
        &options,
        100,
        &control,
    );
    // 128 is `MAX_PLY`.
    assert!(result.seldepth <= 128, "{}", result.seldepth);
    assert_eq!(game.key(), before);
}
