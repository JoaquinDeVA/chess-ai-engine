use chess_core::search::{TimeLimits, MAX_DEPTH};

/// The keys of `go`: where the moves of `searchmoves` end.
const GO_KEYS: [&str; 12] = [
    "searchmoves",
    "ponder",
    "wtime",
    "btime",
    "winc",
    "binc",
    "movestogo",
    "depth",
    "nodes",
    "mate",
    "movetime",
    "infinite",
];

/// Limits requested by one UCI `go` command.
pub struct SearchLimits {
    pub max_depth: usize,
    /// Whether `depth` or `mate` was given: even a depth of `MAX_DEPTH` or more ends the search.
    depth_given: bool,
    pub node_limit: Option<u64>,
    /// The moves `searchmoves` names (UCI notation); empty when the search is not restricted.
    pub search_moves: Vec<String>,
    /// Whether `go infinite` was given: the search respects its other limits but keeps its
    /// `bestmove` until `stop`.
    pub infinite: bool,
    /// Whether the search ponders: it has no time limits until `ponderhit` gives it the budget.
    pub ponder: bool,
    /// The time of the move; a pondering search gets it on `ponderhit`.
    pub time: TimeLimits,
}

impl SearchLimits {
    /// Whether the search ends by itself with its `bestmove`: `go infinite` (it waits for `stop`)
    /// and a bare `go` do not.
    pub fn bounded(&self) -> bool {
        !self.infinite
            && (self.depth_given || self.node_limit.is_some() || self.time.hard().is_finite())
    }
}

/// Parses the UCI `go` arguments for the side to move with the default move overhead (50 ms).
#[cfg_attr(not(test), allow(dead_code))]
pub fn parse_go(
    args: &[&str],
    white_to_move: bool,
    move_number: u32,
) -> Result<SearchLimits, String> {
    parse_go_with_overhead(args, white_to_move, move_number, 0.05)
}

/// Parses the UCI `go` arguments for the side to move, keeping `move_overhead` seconds back on
/// clock moves (`Move Overhead` UCI option). A value that is not a number, or a key without its
/// value, is an error: the search would otherwise run with no limit at all.
pub fn parse_go_with_overhead(
    args: &[&str],
    white_to_move: bool,
    move_number: u32,
    move_overhead: f64,
) -> Result<SearchLimits, String> {
    let (mut depth, mut nodes, mut mate, mut ponder) = (None::<usize>, None, None, false);
    let mut infinite = false;
    let mut search_moves = Vec::new();
    let (mut move_time, mut moves_to_go) = (None, None);
    let (mut white_time, mut black_time, mut white_increment, mut black_increment) =
        (None, None, 0.0, 0.0);
    // A clock that has run out may come negative: it is no time.
    let seconds =
        |value: &str| -> Result<f64, String> { Ok(number::<i64>(value)?.max(0) as f64 / 1000.0) };
    let mut words = args.iter().copied().peekable();
    while let Some(key) = words.next() {
        if key == "infinite" {
            infinite = true;
            continue;
        }
        if key == "ponder" {
            ponder = true;
            continue;
        }
        if key == "searchmoves" {
            // The moves run up to the next key, not just one word.
            while let Some(name) = words.next_if(|word| !GO_KEYS.contains(word)) {
                search_moves.push(name.to_string());
            }
            continue;
        }
        let mut next_value = || {
            words
                .next()
                .ok_or_else(|| format!("go {key} needs a value"))
        };
        match key {
            "depth" => depth = Some(number(next_value()?)?),
            "mate" => mate = Some(number::<usize>(next_value()?)?),
            "nodes" => nodes = Some(number(next_value()?)?),
            "movetime" => move_time = Some(seconds(next_value()?)?),
            "wtime" => white_time = Some(seconds(next_value()?)?),
            "btime" => black_time = Some(seconds(next_value()?)?),
            "winc" => white_increment = seconds(next_value()?)?,
            "binc" => black_increment = seconds(next_value()?)?,
            "movestogo" => moves_to_go = Some(number(next_value()?)?),
            _ => {}
        }
    }

    let (time_left, increment) = if white_to_move {
        (white_time, white_increment)
    } else {
        (black_time, black_increment)
    };
    let time = match (move_time, time_left) {
        // UCI: search exactly this long. No soft limit, so the search uses all of it.
        (Some(seconds), _) => TimeLimits::new(f64::INFINITY, seconds),
        (None, Some(seconds)) => TimeLimits::for_clock_with_overhead(
            seconds,
            increment,
            moves_to_go,
            move_number,
            move_overhead,
        ),
        (None, None) => TimeLimits::new(f64::INFINITY, f64::INFINITY),
    };
    // `mate n` looks for a mate in n moves: at most 2n plies.
    let plies = mate.map(|moves| moves.saturating_mul(2));
    let max_depth = match (depth, plies) {
        (Some(a), Some(b)) => a.min(b),
        (a, b) => a.or(b).unwrap_or(MAX_DEPTH),
    };
    Ok(SearchLimits {
        max_depth: max_depth.clamp(1, MAX_DEPTH),
        depth_given: depth.is_some() || mate.is_some(),
        node_limit: nodes,
        search_moves,
        infinite,
        ponder,
        time,
    })
}

/// The number in a `go` value.
fn number<T: std::str::FromStr>(value: &str) -> Result<T, String> {
    value
        .parse()
        .map_err(|_| format!("go: {value:?} is not a number"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64) -> bool {
        (a - b).abs() < 1e-9
    }

    #[test]
    fn uses_side_to_move_and_movetime() {
        let black = parse_go(
            &["wtime", "1000", "btime", "60000", "binc", "1000"],
            false,
            60,
        )
        .unwrap();
        assert!(close(black.time.soft(), 1.5059) && close(black.time.hard(), 11.174));

        let fixed = parse_go(&["movetime", "500", "wtime", "60000"], true, 1).unwrap();
        assert!(fixed.time.soft().is_infinite() && close(fixed.time.hard(), 0.5));
    }

    #[test]
    fn ponder_keeps_the_budget_for_the_ponderhit() {
        let limits = parse_go(
            &[
                "ponder", "wtime", "1000", "btime", "60000", "movetime", "500",
            ],
            true,
            1,
        )
        .unwrap();
        assert!(limits.ponder);
        assert!(close(limits.time.hard(), 0.5));
    }

    #[test]
    fn a_value_that_is_not_a_number_is_an_error_not_an_unlimited_search() {
        assert!(parse_go(&["wtime", "abc", "btime", "1000"], true, 1).is_err());
        assert!(parse_go(&["depth", "inf"], true, 1).is_err());
        assert!(parse_go(&["wtime"], true, 1).is_err());
    }

    #[test]
    fn searchmoves_takes_every_move_up_to_the_next_key() {
        let limits = parse_go(&["searchmoves", "e2e4", "d2d4", "depth", "3"], true, 1).unwrap();
        assert_eq!(limits.search_moves, ["e2e4", "d2d4"]);
        assert_eq!(limits.max_depth, 3);
        assert!(parse_go(&["infinite"], true, 1)
            .unwrap()
            .search_moves
            .is_empty());
    }

    #[test]
    fn mate_in_n_is_a_search_of_2n_plies_and_a_depth_always_bounds() {
        assert_eq!(parse_go(&["mate", "2"], true, 1).unwrap().max_depth, 4);
        assert_eq!(
            parse_go(&["mate", "3", "depth", "4"], true, 1)
                .unwrap()
                .max_depth,
            4
        );
        assert!(parse_go(&["mate", "2"], true, 1).unwrap().bounded());
        assert!(parse_go(&["depth", "99"], true, 1).unwrap().bounded());
        assert!(!parse_go(&["infinite"], true, 1).unwrap().bounded());
    }

    #[test]
    fn infinite_with_a_limit_is_not_a_search_that_ends_by_itself() {
        let limits = parse_go(&["infinite", "depth", "5"], true, 1).unwrap();
        assert!(limits.infinite && limits.max_depth == 5 && !limits.bounded());
        assert!(!parse_go(&["depth", "5"], true, 1).unwrap().infinite);
    }

    #[test]
    fn a_clock_that_ran_out_is_no_time() {
        let limits = parse_go(&["wtime", "-50", "btime", "1000"], true, 1).unwrap();
        assert!(limits.time.hard().is_finite());
    }

    #[test]
    fn unknown_go_tokens_do_not_swallow_the_next_key() {
        let limits = parse_go(&["foo", "depth", "3"], true, 1).unwrap();
        assert_eq!(limits.max_depth, 3);
        assert!(limits.bounded());
    }
}
