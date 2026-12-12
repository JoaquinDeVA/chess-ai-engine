//! The endgame tables inside the tree: a capture that reaches a covered position is worth what
//! the tables say.

use std::path::Path;
use std::sync::Arc;

use super::helpers::{limits, material, no_time, state};
use crate::knowledge::tablebase::EndgameTablebase;
use crate::search::scores::{MATE, TB_WIN};
use crate::search::transposition_table::Bound;
use crate::search::{alpha_beta, Control, Memory, Options};

/// The three-piece tables of the repository, the only ones the tests need.
fn tables() -> Arc<EndgameTablebase> {
    let folder = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data/syzygy");
    Arc::new(EndgameTablebase::open(&folder).unwrap())
}

/// A search of 2 plies with the tables (or without), and the memory it used.
fn two_plies(fen: &str, with_tables: bool) -> (crate::search::SearchResult, Memory) {
    let mut memory = Memory::default();
    memory.set_tablebase(with_tables.then(tables));
    let result = alpha_beta(
        &mut state(fen),
        &material(),
        &mut memory,
        &Options::default(),
        2,
        &Control::new(&limits(f64::INFINITY), &no_time),
    );
    (result, memory)
}

/// White wins the bishop and is left with a queen or a rook against the bare king.
#[test]
fn a_capture_into_a_won_ending_is_worth_a_tablebase_win_at_any_depth() {
    for (fen, capture) in [
        ("4k3/8/8/8/3b4/8/8/3QK3 w - - 0 1", "d1d4"),
        ("4k3/8/8/8/3b4/8/8/3RK3 w - - 0 1", "d1d4"),
    ] {
        let (without, _) = two_plies(fen, false);
        assert!(
            without.value.abs() <= crate::eval::EVAL_LIMIT,
            "{fen}: {}",
            without.value
        );
        assert_eq!(without.tablebase_hits, 0, "{fen}");
        let (with, memory) = two_plies(fen, true);
        assert_eq!(with.value, TB_WIN - 1, "{fen}");
        assert_eq!(
            with.best.map(|m| crate::board::uci_string(&m)).as_deref(),
            Some(capture)
        );
        assert!(with.tablebase_hits > 0);

        // The answer is in the table as an exact value for the side that moves there (black).
        let mut after = state(fen);
        after.apply(with.best.unwrap());
        let entry = memory.table.probe(&after.key()).unwrap();
        assert_eq!((entry.value, entry.flag), (-TB_WIN, Bound::Exact), "{fen}");
    }
}

/// When the root is already filtered by the tables (`probe_tablebase = false`), inner nodes skip
/// tablebase cuts and stale TB entries in the transposition table so the search distinguishes
/// material instead of returning a flat `TB_WIN`.
#[test]
fn disabling_inner_tablebase_probe_ignores_tb_cuts_and_stale_tt_entries() {
    let fen = "4k3/8/8/8/3b4/8/8/3QK3 w - - 0 1";
    let (_, mut memory) = two_plies(fen, true);
    // The transposition table now holds `-TB_WIN` for the position after Qxd4.
    let result = alpha_beta(
        &mut state(fen),
        &material(),
        &mut memory,
        &Options::default().with_tablebase_probe(false),
        2,
        &Control::new(&limits(f64::INFINITY), &no_time),
    );
    assert_eq!(result.tablebase_hits, 0);
    assert!(
        result.value.abs() <= crate::eval::EVAL_LIMIT,
        "expected NNUE/material score, got {}",
        result.value
    );
}

/// Qxg7 mates and leaves a covered position: the mate is worth more than the tablebase win.
#[test]
fn a_mate_in_a_covered_ending_is_worth_a_mate() {
    let (result, _) = two_plies("7k/6b1/5K2/8/8/8/8/6Q1 w - - 0 1", true);
    assert_eq!(result.value, MATE - 1);
    assert_eq!(
        result.best.map(|m| crate::board::uci_string(&m)).as_deref(),
        Some("g1g7")
    );
}
