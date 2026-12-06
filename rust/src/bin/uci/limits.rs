use _core::search::{TimeLimits, MAX_DEPTH};

/// Limits requested by one UCI `go` command.
pub struct SearchLimits {
    pub max_depth: usize,
    pub node_limit: Option<u64>,
    /// Whether the search ponders: it has no time limits until `ponderhit` gives it the budget.
    pub ponder: bool,
    /// The time of the move; a pondering search gets it on `ponderhit`.
    pub time: TimeLimits,
}

impl SearchLimits {
    /// Whether some limit ends the search: `go infinite` or a bare `go` have none.
    pub fn bounded(&self) -> bool {
        self.max_depth < MAX_DEPTH || self.node_limit.is_some() || self.time.hard().is_finite()
    }
}

/// Parses the UCI `go` arguments for the side to move. A value that is not a number, or a key
/// without its value, is an error: the search would otherwise run with no limit at all.
pub fn parse_go(
    args: &[&str],
    white_to_move: bool,
    move_number: u32,
) -> Result<SearchLimits, String> {
    let (mut depth, mut nodes, mut ponder) = (None, None, false);
    let (mut move_time, mut moves_to_go) = (None, None);
    let (mut white_time, mut black_time, mut white_increment, mut black_increment) =
        (None, None, 0.0, 0.0);
    // A clock that has run out may come negative: it is no time.
    let seconds =
        |value: &str| -> Result<f64, String> { Ok(number::<i64>(value)?.max(0) as f64 / 1000.0) };
    let mut words = args.iter().copied();
    while let Some(key) = words.next() {
        if key == "infinite" {
            continue;
        }
        if key == "ponder" {
            ponder = true;
            continue;
        }
        let value = words.next().ok_or(format!("go {key} needs a value"))?;
        match key {
            "depth" => depth = Some(number(value)?),
            "nodes" => nodes = Some(number(value)?),
            "movetime" => move_time = Some(seconds(value)?),
            "wtime" => white_time = Some(seconds(value)?),
            "btime" => black_time = Some(seconds(value)?),
            "winc" => white_increment = seconds(value)?,
            "binc" => black_increment = seconds(value)?,
            "movestogo" => moves_to_go = Some(number(value)?),
            _ => {}
        }
    }

    let (time_left, increment) = if white_to_move {
        (white_time, white_increment)
    } else {
        (black_time, black_increment)
    };
    let time = match (move_time, time_left) {
        (Some(seconds), _) => TimeLimits::new(seconds, seconds),
        (None, Some(seconds)) => {
            TimeLimits::for_clock(seconds, increment, moves_to_go, move_number)
        }
        (None, None) => TimeLimits::new(f64::INFINITY, f64::INFINITY),
    };
    Ok(SearchLimits {
        max_depth: depth.unwrap_or(MAX_DEPTH).max(1),
        node_limit: nodes,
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
        assert!(close(black.time.soft(), 1.48) && close(black.time.hard(), 11.1));

        let fixed = parse_go(&["movetime", "500", "wtime", "60000"], true, 1).unwrap();
        assert!(close(fixed.time.soft(), 0.5) && close(fixed.time.hard(), 0.5));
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
        assert!(close(limits.time.soft(), 0.5));
    }

    #[test]
    fn a_value_that_is_not_a_number_is_an_error_not_an_unlimited_search() {
        assert!(parse_go(&["wtime", "abc", "btime", "1000"], true, 1).is_err());
        assert!(parse_go(&["depth", "inf"], true, 1).is_err());
        assert!(parse_go(&["wtime"], true, 1).is_err());
    }

    #[test]
    fn a_clock_that_ran_out_is_no_time() {
        let limits = parse_go(&["wtime", "-50", "btime", "1000"], true, 1).unwrap();
        assert!(limits.time.hard().is_finite());
    }
}
