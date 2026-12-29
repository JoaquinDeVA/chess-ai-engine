//! Phase 1 verification tests: canonical 6-position `perft` suite and temporary differential
//! oracle against `shakmaty` (removed in Phase 3 alongside `shakmaty`).

use std::collections::HashMap;

use shakmaty::fen::Fen;
use shakmaty::zobrist::Zobrist64;
use shakmaty::{CastlingMode, EnPassantMode, Position as _};

use super::fen::{fen_of, parse_move, position_from_fen, uci_string, START_FEN};
use super::gen::{has_legal_move, legal_moves, noisy_moves, quiet_moves};
use super::mv::{move_id, MoveList};
use super::position::Position;

fn perft(pos: &mut Position, depth: u32, check_unmake: bool) -> u64 {
    if depth == 0 {
        return 1;
    }
    let moves = legal_moves(pos);
    if depth == 1 && !check_unmake {
        return moves.len() as u64;
    }
    let mut nodes = 0u64;
    for m in moves {
        let before = check_unmake.then(|| pos.clone());
        let undo = pos.make_move(m);
        nodes += perft(pos, depth - 1, check_unmake && depth <= 2);
        pos.unmake_move(m, undo);
        if let Some(expected) = before {
            assert_eq!(*pos, expected, "unmake mismatch after {}", uci_string(m));
        }
    }
    nodes
}

#[test]
fn perft_six_canonical_positions() {
    let cases = [
        (START_FEN, 5, 4_865_609u64),
        (
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            4,
            4_085_603,
        ),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674_624),
        (
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            4,
            422_333,
        ),
        (
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            4,
            2_103_487,
        ),
        (
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            4,
            3_894_594,
        ),
    ];
    for (fen, depth, expected) in cases {
        let mut pos = position_from_fen(fen).unwrap();
        let actual = perft(&mut pos, depth, depth <= 3);
        assert_eq!(actual, expected, "perft({fen}, {depth})");
    }
}

#[test]
fn unmake_restores_full_position_on_complex_positions() {
    let fens = [
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "8/8/8/KPp4r/8/8/8/6k1 w - c6 0 1",
    ];
    for fen in fens {
        let mut pos = position_from_fen(fen).unwrap();
        let _ = perft(&mut pos, 2, true);
    }
}

#[test]
fn differential_oracle_matches_shakmaty() {
    let fens = [
        START_FEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/8/8/KPp4r/8/8/8/6k1 w - c6 0 1",
        "n1n5/PPPk4/8/8/8/8/4Kppp/5N1N b - - 0 1",
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
        "7k/8/6K1/8/8/8/8/B7 w - - 0 1",
        "7k/2b5/6K1/8/8/8/8/B7 w - - 0 1",
        "7k/3b4/6K1/8/8/8/8/B7 w - - 0 1",
        "7k/8/6K1/8/8/8/8/NN6 w - - 0 1",
        "7k/2n5/6K1/8/8/8/8/N7 w - - 0 1",
        "7k/2b5/6K1/8/8/8/8/N7 w - - 0 1",
        "4k3/8/8/8/8/8/PPPPPPPP/QQQQKQQQ w - - 0 1",
        "kBQQQQQQ/BR5Q/Q6Q/Q6Q/Q6Q/Q6Q/Q6Q/KQQQQQQQ w - - 0 1",
    ];

    let mut our_to_shak: HashMap<u64, u64> = HashMap::new();
    let mut shak_to_our: HashMap<u64, u64> = HashMap::new();
    let mut checked = 0usize;
    let mut exact_order_matches = true;
    let mut order_diff_sample: Option<String> = None;

    for fen in fens {
        for stride in 1..6 {
            let mut ours = position_from_fen(fen).unwrap();
            let Ok(mut shak) = crate::board::position_from_fen(fen) else {
                // E.g. synthetic test FENs rejected by shakmaty (`OPPOSITE_CHECK`); verify ours parses.
                let _ = position_from_fen(fen).unwrap();
                continue;
            };

            for ply in 0..50 {
                // FEN parity (legal EP mode).
                let our_fen = fen_of(&ours);
                let shak_fen = Fen::from_position(&shak, EnPassantMode::Legal).to_string();
                assert_eq!(
                    our_fen, shak_fen,
                    "FEN mismatch at {fen} stride {stride} ply {ply}"
                );

                // Zobrist structural bijection & incremental consistency.
                assert_eq!(ours.key(), ours.compute_key(), "key mismatch at {our_fen}");
                let shak_key = shak.zobrist_hash::<Zobrist64>(EnPassantMode::Legal).0;
                if let Some(&prev_shak) = our_to_shak.get(&ours.key()) {
                    assert_eq!(
                        prev_shak, shak_key,
                        "our key collision on different shak pos at {our_fen}"
                    );
                } else {
                    our_to_shak.insert(ours.key(), shak_key);
                }
                if let Some(&prev_our) = shak_to_our.get(&shak_key) {
                    assert_eq!(
                        prev_our,
                        ours.key(),
                        "different our key for same shak key at {our_fen}"
                    );
                } else {
                    shak_to_our.insert(shak_key, ours.key());
                }

                // State flags parity.
                assert_eq!(
                    ours.is_check(),
                    shak.is_check(),
                    "is_check mismatch at {our_fen}"
                );
                assert_eq!(
                    ours.is_insufficient_material(),
                    shak.is_insufficient_material(),
                    "insufficient_material mismatch at {our_fen}"
                );
                assert_eq!(
                    ours.halfmoves(),
                    shak.halfmoves(),
                    "halfmoves mismatch at {our_fen}"
                );
                assert_eq!(
                    ours.fullmoves(),
                    shak.fullmoves().get(),
                    "fullmoves mismatch at {our_fen}"
                );

                // Legal moves set & order check.
                let our_moves = legal_moves(&ours);
                let shak_moves = shak.legal_moves();
                let our_ucis: Vec<String> = our_moves.iter().copied().map(uci_string).collect();
                let shak_ucis: Vec<String> = shak_moves
                    .iter()
                    .map(|m| m.to_uci(CastlingMode::Standard).to_string())
                    .collect();

                if our_ucis != shak_ucis {
                    let mut a = our_ucis.clone();
                    let mut b = shak_ucis.clone();
                    a.sort();
                    b.sort();
                    assert_eq!(a, b, "legal move SET mismatch at {our_fen}");
                    if exact_order_matches {
                        exact_order_matches = false;
                        order_diff_sample = Some(format!(
                            "fen={our_fen}\n  ours={our_ucis:?}\n  shak={shak_ucis:?}"
                        ));
                    }
                }

                // Out-of-check noisy/quiet/has_legal_move parity.
                if !ours.is_check() {
                    assert_eq!(
                        has_legal_move(&ours),
                        !our_moves.is_empty(),
                        "has_legal_move mismatch at {our_fen}"
                    );
                    let mut our_noisy = MoveList::new();
                    noisy_moves(&ours, &mut our_noisy);
                    let mut our_quiet = MoveList::new();
                    quiet_moves(&ours, &mut our_quiet);
                    let exp_noisy: Vec<String> = our_moves
                        .iter()
                        .copied()
                        .filter(|m| m.is_noisy())
                        .map(uci_string)
                        .collect();
                    let exp_quiet: Vec<String> = our_moves
                        .iter()
                        .copied()
                        .filter(|m| !m.is_noisy())
                        .map(uci_string)
                        .collect();
                    assert_eq!(
                        our_noisy
                            .iter()
                            .copied()
                            .map(uci_string)
                            .collect::<Vec<_>>(),
                        exp_noisy,
                        "noisy_moves mismatch at {our_fen}"
                    );
                    assert_eq!(
                        our_quiet
                            .iter()
                            .copied()
                            .map(uci_string)
                            .collect::<Vec<_>>(),
                        exp_quiet,
                        "quiet_moves mismatch at {our_fen}"
                    );
                }

                // Per-move checks: gives_check, MoveId, key_after_move, unmake.
                for &m in &our_moves {
                    let uci = uci_string(m);
                    let sm = shak_moves
                        .iter()
                        .find(|sm| sm.to_uci(CastlingMode::Standard).to_string() == uci)
                        .unwrap();
                    assert_eq!(
                        move_id(m).bits(),
                        super::move_id::move_id(sm).bits(),
                        "MoveId mismatch on {uci} at {our_fen}"
                    );
                    let mut s_child = shak.clone();
                    s_child.play_unchecked(*sm);
                    assert_eq!(
                        ours.gives_check(m),
                        s_child.is_check(),
                        "gives_check mismatch on {uci} at {our_fen}"
                    );
                    let predicted_key = ours.key_after_move(m);
                    let snapshot = ours.clone();
                    let undo = ours.make_move(m);
                    assert_eq!(
                        ours.key(),
                        predicted_key,
                        "key_after_move mismatch on {uci} at {our_fen}"
                    );
                    assert_eq!(
                        ours.key(),
                        ours.compute_key(),
                        "compute_key mismatch after {uci} at {our_fen}"
                    );
                    ours.unmake_move(m, undo);
                    assert_eq!(ours, snapshot, "unmake mismatch on {uci} at {our_fen}");
                    assert_eq!(
                        parse_move(&ours, &uci).unwrap(),
                        m,
                        "parse_move mismatch on {uci}"
                    );
                }

                checked += 1;
                if our_moves.is_empty() {
                    break;
                }

                // Exercise null move periodically when not in check.
                if ply % 11 == 10 && !ours.is_check() {
                    let snap = ours.clone();
                    let null_undo = ours.make_null();
                    assert_eq!(ours.key(), ours.compute_key());
                    let s_null = shak
                        .clone()
                        .swap_turn()
                        .or_else(shakmaty::PositionError::ignore_too_much_material)
                        .unwrap();
                    assert_eq!(
                        fen_of(&ours),
                        Fen::from_position(&s_null, EnPassantMode::Legal).to_string(),
                        "null move FEN mismatch"
                    );
                    ours.unmake_null(null_undo);
                    assert_eq!(ours, snap, "unmake_null mismatch");
                    shak = s_null;
                    let _ = ours.make_null();
                } else {
                    let pick = (ply * stride + stride) % our_moves.len();
                    let m = our_moves[pick];
                    let uci = uci_string(m);
                    let sm = *shak_moves
                        .iter()
                        .find(|sm| sm.to_uci(CastlingMode::Standard).to_string() == uci)
                        .unwrap();
                    ours.make_move(m);
                    shak.play_unchecked(sm);
                }
            }
        }
    }
    assert!(checked > 1000, "checked only {checked} positions");
    assert!(
        exact_order_matches,
        "move generation ORDER differed from shakmaty:\n{}",
        order_diff_sample.unwrap()
    );
}
