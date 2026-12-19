//! The vote of the threads: which move a Lazy SMP search returns.

use shakmaty::Move;

use super::lazy_smp::Report;
use crate::search::scores::MATE_BOUND;

/// The move the threads vote for, with the depth and value of the thread that stands for it. The
/// voters are the main thread and each thread with a finished iteration at least as deep.
///
/// A winning mate decides: the shortest one (the highest value). Otherwise the threads that see
/// themselves mated are left out, and each of the rest gives its move a weight of its depth times
/// how far its value is above the lowest of them plus a small margin, so that deeper and
/// better-valued threads count more. If all of them are mated, the longest mate wins. The main
/// thread's move wins a tie.
pub(super) fn vote(
    main: (usize, i32, Option<Move>),
    reports: &[Report],
) -> Option<(Move, usize, i32)> {
    let (main_depth, main_value, main_move) = main;
    let main_move = main_move?;
    let mut voters = vec![(main_depth, main_value, main_move)];
    voters.extend(
        reports
            .iter()
            .copied()
            .filter(|(depth, _, _)| *depth >= main_depth),
    );
    let top = voters
        .iter()
        .map(|v| v.1)
        .max()
        .expect("the main thread votes");
    // Mate scores are not weighed: their distance to the others would swamp the vote.
    if top >= MATE_BOUND || top <= -MATE_BOUND {
        voters.retain(|v| v.1 == top);
        let chosen = voters
            .iter()
            .find(|v| v.2 == main_move)
            .or_else(|| voters.iter().max_by_key(|v| v.0))?;
        return Some((chosen.2, chosen.0, chosen.1));
    }
    voters.retain(|v| v.1 > -MATE_BOUND);
    let lowest = voters.iter().map(|v| v.1).min()?;
    let mut weights: Vec<(Move, i64)> = Vec::new();
    for &(depth, value, m) in &voters {
        let weight = depth as i64 * i64::from(value - lowest + VOTE_MARGIN);
        match weights.iter_mut().find(|(known, _)| *known == m) {
            Some((_, total)) => *total += weight,
            None => weights.push((m, weight)),
        }
    }
    let mut best = 0;
    for (index, (_, weight)) in weights.iter().enumerate() {
        if *weight > weights[best].1 {
            best = index;
        }
    }
    let winner = weights[best].0;
    voters
        .into_iter()
        .filter(|v| v.2 == winner)
        .max_by_key(|v| (v.0, v.1))
        .map(|(depth, value, m)| (m, depth, value))
}

/// Margin of the vote, in units of the score: keeps the thread with the lowest value from weighing
/// zero (about 0.01 of expected score near an even position).
const VOTE_MARGIN: i32 = 11;

#[cfg(test)]
mod tests {
    use crate::board::START_FEN;
    use shakmaty::Position;

    use super::*;
    use crate::board::position_from_fen;

    fn two_moves() -> (Move, Move) {
        let start = position_from_fen(START_FEN).unwrap();
        let moves = start.legal_moves();
        (moves[0], moves[1])
    }

    fn report(depth: usize, value: i32, best: Move) -> Report {
        (depth, value, best)
    }

    #[test]
    fn the_main_move_wins_when_nobody_else_is_deep_enough() {
        let (a, b) = two_moves();
        let reports = [report(5, 380, b), report(5, 380, b)];
        assert_eq!(vote((6, 0, Some(a)), &reports), Some((a, 6, 0)));
    }

    #[test]
    fn deeper_threads_that_agree_outvote_the_main_move() {
        let (a, b) = two_moves();
        let reports = [report(7, 70, b), report(7, 70, b)];
        assert_eq!(vote((6, 70, Some(a)), &reports), Some((b, 7, 70)));
    }

    #[test]
    fn without_voters_the_main_move_stays_and_without_it_there_is_none() {
        let (a, _) = two_moves();
        assert_eq!(vote((6, 70, Some(a)), &[]), Some((a, 6, 70)));
        assert_eq!(vote((0, 70, None), &[]), None);
    }

    #[test]
    fn a_winning_mate_beats_deeper_threads_that_agree_on_a_score() {
        let (a, b) = two_moves();
        let mate = MATE_BOUND + 5;
        let reports = [report(6, mate, b), report(20, 900, a), report(20, 900, a)];
        assert_eq!(vote((6, 900, Some(a)), &reports), Some((b, 6, mate)));
    }

    #[test]
    fn the_shorter_mate_beats_the_longer_one() {
        let (a, b) = two_moves();
        let (long, short) = (MATE_BOUND + 5, MATE_BOUND + 9);
        let reports = [report(6, short, b), report(12, long, a)];
        assert_eq!(vote((6, long, Some(a)), &reports), Some((b, 6, short)));
    }

    #[test]
    fn a_losing_mate_does_not_distort_the_weights() {
        let (a, b) = two_moves();
        // With the mated thread as the lowest value, depth alone would decide for `b`.
        let reports = [report(7, 0, b), report(6, -MATE_BOUND - 5, b)];
        assert_eq!(vote((6, 200, Some(a)), &reports), Some((a, 6, 200)));
    }
}
