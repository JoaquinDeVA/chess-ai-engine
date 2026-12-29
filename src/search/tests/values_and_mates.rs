//! Values, mates and quiescence: what a fixed-depth search returns.

use crate::board::{uci_string, GameState};
use crate::search::*;

use super::helpers::*;

#[test]
fn a_quicker_win_is_worth_more_than_a_slower_one() {
    let one = fixed(MATE_IN_ONE, 3);
    assert_eq!(one.best.map(uci_string).as_deref(), Some("a1a8"));
    assert_eq!(one.value, MATE - 1);
    // Depth 6, not 4: late move reductions search the quiet mating rook move a ply shallower.
    // The deepening reads the mates of the previous iteration from the table at other plies.
    let two = fixed(MATE_IN_TWO, 6);
    assert_eq!(two.value, MATE - 3);
}

#[test]
fn a_check_is_searched_a_ply_further() {
    // Depth 1 extended to 2: the replies to the evasion are searched too.
    let evasions = ids("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1", &["e1e2", "e1d1", "e1f1"]).len();
    let result = fixed("4k3/8/8/8/8/8/4r3/4K3 w - - 0 1", 1);
    assert!(result.best.is_some());
    assert!(result.nodes as usize > 1 + evasions, "{}", result.nodes);
}

#[test]
fn the_quiescence_sees_mate_and_rule_draw_and_main_search_sees_stalemate() {
    // Depth 1: checkmate at the horizon is detected inside quiescence.
    let mate = quiescent("r5k1/5ppp/8/8/8/8/5PPP/R5K1 w - - 0 1", 1);
    assert_eq!(mate.value, MATE - 1);

    // Depth 1: rule draw (50-move clock reaching 100) is detected inside quiescence.
    let draw_fen = "7k/8/6K1/8/8/8/8/R7 w - - 99 80";
    let draw_options = Options {
        quiescence_plies: 4,
        root_moves: Some(ids(draw_fen, &["a1a2"])),
        contempt: 0,
    };
    let rule_draw = alpha_beta(
        &mut state(draw_fen),
        material(),
        &mut Memory::new(1),
        &draw_options,
        1,
        &Control::new(&limits(f64::INFINITY), &no_time),
    );
    assert_eq!(rule_draw.value, 0);

    // Depth 2: Qxf7 takes the rook and leaves black stalemated; main search detects it via tried == 0.
    let fen = "7k/5r2/6K1/8/8/8/8/5Q2 w - - 0 1";
    let options = Options {
        quiescence_plies: 4,
        root_moves: Some(ids(fen, &["f1f7"])),
        contempt: 0,
    };
    let stalemate = alpha_beta(
        &mut state(fen),
        material(),
        &mut Memory::new(1),
        &options,
        2,
        &Control::new(&limits(f64::INFINITY), &no_time),
    );
    assert_eq!(stalemate.value, 0);
}

#[test]
fn an_entry_that_the_fifty_move_clock_could_change_is_not_stored() {
    let stored = |fen: &str| {
        let mut game = state(fen);
        let key = game.key();
        let mut memory = Memory::new(1);
        alpha_beta(
            &mut game,
            material(),
            &mut memory,
            &Options::default(),
            4,
            &Control::new(&limits(f64::INFINITY), &no_time),
        );
        memory.table.probe(&key).is_some()
    };
    assert!(stored("4k3/8/8/8/8/8/8/R3K3 w - - 0 1"));
    assert!(stored("4k3/8/8/8/8/8/8/R3K3 w - - 90 80"));
    assert!(!stored("4k3/8/8/8/8/8/8/R3K3 w - - 97 80"));
}

#[test]
fn the_state_is_restored_after_every_search() {
    let mut game = state(START);
    let before = game.key();
    let options = Options {
        quiescence_plies: 4,
        ..Options::default()
    };
    alpha_beta(
        &mut game,
        material(),
        &mut Memory::new(1),
        &options,
        3,
        &Control::new(&limits(f64::INFINITY), &no_time),
    );
    assert_eq!(game.key(), before);
}

#[test]
fn quiescence_sees_the_recapture_at_the_horizon() {
    // White can take a protected pawn with the queen: a depth-1 search without quiescence sees
    // only the gain, with quiescence it sees the loss of the queen.
    let fen = "4k3/8/3p4/4p3/8/8/4Q3/4K3 w - - 0 1";
    let plain = fixed(fen, 1);
    let with = quiescent(fen, 1);
    assert_ne!(plain.best.map(uci_string), with.best.map(uci_string));
    assert_ne!(with.best.map(uci_string).as_deref(), Some("e2e5"));
}

#[test]
fn a_table_filled_by_a_search_of_one_colour_serves_the_other() {
    // White is a queen up. Black searches first, then White searches the position after Black's
    // move with the same table and must reuse the cached entry (fewer nodes than a cold table).
    let fen = "4k3/8/8/8/8/8/8/Q3K3 b - - 0 1";
    let mut memory = Memory::new(1);
    let mut game = state(fen);
    let look = |game: &mut _, mem: &mut Memory, depth| {
        let options = Options::default();
        let limits = limits(f64::INFINITY);
        let control = Control::new(&limits, &no_time);
        alpha_beta(game, material(), mem, &options, depth, &control)
    };
    let black = look(&mut game, &mut memory, 7);
    assert!(black.value < 0, "{}", black.value);
    let reply = uci_string(black.best.unwrap());
    let mut next = GameState::from_moves(fen, &[reply]).unwrap();
    assert!(
        memory.table.probe(&next.key()).is_some(),
        "black's search should populate the child position in the shared table"
    );
    let white = look(&mut next, &mut memory, 3);
    let mut cold = Memory::new(1);
    let white_cold = look(&mut next, &mut cold, 3);
    assert!(white.value > 0, "{}", white.value);
    assert!(
        white.nodes < white_cold.nodes,
        "warm table ({}) should visit fewer nodes than cold ({})",
        white.nodes,
        white_cold.nodes
    );
}
