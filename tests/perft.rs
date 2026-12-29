//! Canonical 6-position `perft` suite verifying legal move generation and make/unmake.

use chess_core::board::{legal_moves, position_from_fen, uci_string, Position, START_FEN};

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
