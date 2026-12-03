//! Search behavior when the next move can repeat a position for the third time.

use super::helpers::{limits, material, no_time};
use crate::board::GameState;
use crate::search::{alpha_beta, Control, Options};

#[test]
fn the_root_searches_when_a_move_can_repeat_a_third_time() {
    let shuffle = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"];
    let mut state = GameState::from_moves(
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        &shuffle.map(String::from),
    )
    .unwrap();
    let mut memory = crate::search::Memory::default();
    let result = alpha_beta(
        &mut state,
        &material(),
        &mut memory,
        &Options::default(),
        1,
        &Control::new(&limits(f64::INFINITY), &no_time),
    );

    assert!(result.nodes > 1);
    assert!(
        result.best.is_some(),
        "root search must select a legal move"
    );
}

/// The opponent may repeat with its next move, but it is winning and does not have to: that
/// option must not turn the position into a draw.
#[test]
fn a_repetition_the_opponent_would_not_choose_is_not_a_draw() {
    // White has the bare king; Kg1 lets black repeat for the third time with Kg8.
    let shuffle = ["g1h1", "g8h8", "h1g1", "h8g8", "g1h1", "g8h8"];
    let mut state = GameState::from_moves(
        "6k1/r7/1r6/8/8/8/8/6K1 w - - 0 1",
        &shuffle.map(String::from),
    )
    .unwrap();
    let mut memory = crate::search::Memory::default();
    let result = alpha_beta(
        &mut state,
        &material(),
        &mut memory,
        &Options::default(),
        3,
        &Control::new(&limits(f64::INFINITY), &no_time),
    );

    assert!(result.value < 0, "value {}", result.value);
}
