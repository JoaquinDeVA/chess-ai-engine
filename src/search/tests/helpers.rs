//! What the tests share: a material-only network, a fake clock and ways to run a search.

use crate::board::START_FEN;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use crate::board::{position_from_fen, uci_string, GameState, MoveId};
use crate::eval::{Layer, Net, BUCKET_STRIDE, INPUTS, PIECE_INPUTS};
use crate::search::*;

/// A network that sees only material: the side to move's expected score is
/// `sigmoid((own - opponent) / 20)`, with pawn 1, knight and bishop 3, rook 5 and queen 9.
pub(in crate::search) fn material() -> &'static Net {
    static NET: OnceLock<Net> = OnceLock::new();
    NET.get_or_init(|| {
        let value = |role: usize| [1.0, 3.0, 3.0, 5.0, 9.0, 0.0][role];
        // First layer INPUTS -> 16 (the width is a multiple of 16): unit 0 adds the material of the side
        // to move, unit 1 the opponent's (the two halves of every king bucket, 64 squares per piece
        // type), around a bias of 0.5, where the square of the SCReLU has slope 1 (`2 * 0.5`): each
        // unit stays within `[0, 1]` for any material (at most 39 / 80 away from the bias) and the
        // output is nearly linear in the material difference; the other fourteen units stay at 0. The
        // threat inputs (from `PIECE_INPUTS` on) have no weight.
        let mut weights = vec![0.0; INPUTS * 16];
        for input in 0..PIECE_INPUTS {
            let within = input % BUCKET_STRIDE;
            let unit = within / (BUCKET_STRIDE / 2);
            let role = (within % (BUCKET_STRIDE / 2)) / 64;
            weights[input * 16 + unit] = value(role) / 80.0;
        }
        let mut bias = vec![0.0; 16];
        bias[..2].copy_from_slice(&[0.5, 0.5]);
        let first = Layer::new(INPUTS, 16, weights, bias);
        // only the mover's accumulator counts; the opponent's half has no weight. The squares are
        // `(0.5 + d)^2 = 0.25 + d + d^2`: the constant cancels between the two units and the weight 4
        // gives `4 * (own - opponent) / 80` plus a small quadratic term, which keeps the old scale.
        let mut output = vec![0.0; 32];
        output[..2].copy_from_slice(&[4.0, -4.0]);
        let last = Layer::new(32, 1, output, vec![0.0]);
        Net::new(first, last).unwrap()
    })
}

#[derive(Default)]
struct FakeClock {
    bits: AtomicU64,
}

impl FakeClock {
    fn now(&self) -> f64 {
        f64::from_bits(self.bits.load(Ordering::Relaxed))
    }
    fn advance(&self, seconds: f64) {
        self.bits
            .store((self.now() + seconds).to_bits(), Ordering::Relaxed);
    }
}

pub(in crate::search) fn no_time() -> f64 {
    0.0
}

/// A hard limit and no soft one.
pub(in crate::search) fn limits(hard: f64) -> TimeLimits {
    TimeLimits::new(f64::INFINITY, hard)
}

pub(in crate::search) fn state(fen: &str) -> GameState {
    GameState::new(position_from_fen(fen).unwrap())
}

/// Iterative deepening with the material network; every reading of the clock advances it by
/// `tick` seconds.
pub(super) fn run(
    fen: &str,
    max_depth: usize,
    soft_limit: f64,
    hard_limit: f64,
    tick: f64,
) -> (Option<String>, Stats) {
    run_with(fen, soft_limit, hard_limit, tick, |control| {
        control.max_depth = max_depth;
    })
}

/// `run` with the limits of the search set by `limits`.
pub(super) fn run_with(
    fen: &str,
    soft_limit: f64,
    hard_limit: f64,
    tick: f64,
    limits: impl FnOnce(&mut Control),
) -> (Option<String>, Stats) {
    let clock = FakeClock::default();
    let now = || {
        clock.advance(tick);
        clock.now()
    };
    let time = TimeLimits::new(soft_limit, hard_limit);
    let mut control = Control::new(&time, &now);
    limits(&mut control);
    let (best, stats) = iterative_deepening(
        &mut state(fen),
        material(),
        &mut Memory::new(1),
        &Options::default(),
        &control,
    );
    (best.as_ref().map(uci_string), stats)
}

/// One search of `depth` plies with the material network and `quiescence_plies`.
pub(super) fn search(fen: &str, depth: i32, quiescence_plies: u32) -> SearchResult {
    let options = Options {
        quiescence_plies,
        ..Options::default()
    };
    alpha_beta(
        &mut state(fen),
        material(),
        &mut Memory::new(1),
        &options,
        depth,
        &Control::new(&limits(f64::INFINITY), &no_time),
    )
}

/// A fixed-depth search without quiescence.
pub(super) fn fixed(fen: &str, depth: i32) -> SearchResult {
    search(fen, depth, 0)
}

/// Fixed-depth search with quiescence of 4 plies.
pub(super) fn quiescent(fen: &str, depth: i32) -> SearchResult {
    search(fen, depth, 4)
}

pub(super) const START: &str = START_FEN;
pub(super) const MATE_IN_ONE: &str = "6k1/5ppp/8/8/8/8/8/R3K3 w - - 0 1";
pub(super) const MATE_IN_TWO: &str = "7k/8/5K2/8/8/8/8/6R1 w - - 0 1";
pub(super) const HANGING_QUEEN: &str = "4k3/8/8/3q4/8/8/3R4/4K3 w - - 0 1";

/// Ids of the legal moves of `fen` whose UCI string is in `names`.
pub(super) fn ids(fen: &str, names: &[&str]) -> Vec<MoveId> {
    let state = state(fen);
    crate::board::legal_moves(state.pos())
        .iter()
        .filter(|m| names.contains(&uci_string(m).as_str()))
        .map(crate::board::move_id)
        .collect()
}
