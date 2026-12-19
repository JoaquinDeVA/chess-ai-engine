//! Search behavior when the next move can repeat a position for the third time.

use super::helpers::{limits, material, no_time};
use crate::board::GameState;
use crate::board::START_FEN;
use crate::search::{alpha_beta, Control, Options};

#[test]
fn the_root_searches_when_a_move_can_repeat_a_third_time() {
    let shuffle = ["g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"];
    let mut state = GameState::from_moves(START_FEN, &shuffle.map(String::from)).unwrap();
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

/// With a repetition in the history the table still gives its move to the node, but not its value.
#[test]
fn under_a_repetition_the_table_orders_the_node_and_does_not_cut_it() {
    use crate::board::{legal_moves, move_id, uci_string};
    use crate::search::Memory;

    // Four knight moves bring the game back to the start position: it has repeated.
    let shuffle = ["g1f3", "g8f6", "f3g1", "f6g8"];
    let mut repeated = GameState::from_moves(START_FEN, &shuffle.map(String::from)).unwrap();
    let mut fresh = GameState::from_moves(START_FEN, &[]).unwrap();
    assert!(repeated.has_repeated() && !fresh.has_repeated());

    // A value no search of the start position gives, with a move that is not the first in order.
    let late = legal_moves(repeated.pos())
        .into_iter()
        .find(|m| uci_string(m) == "h2h4")
        .unwrap();
    let search = |state: &mut GameState| {
        let mut memory = Memory::default();
        memory.table.store(
            state.key(),
            500,
            Some(move_id(&late)),
            6,
            (-1000, 1000),
            None,
        );
        alpha_beta(
            state,
            &material(),
            &mut memory,
            &Options::default(),
            1,
            &Control::new(&limits(f64::INFINITY), &no_time),
        )
    };

    let cut = search(&mut fresh);
    assert_eq!(cut.value, 500, "without repetition the entry cuts the root");

    let ordered = search(&mut repeated);
    assert_ne!(ordered.value, 500, "under repetition it does not");
    assert_eq!(
        ordered.best.as_ref(),
        Some(&late),
        "but its move goes first"
    );
}
