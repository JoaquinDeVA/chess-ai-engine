use chess_core::board::GameState;
use shakmaty::Position;

/// The position as the GUI sent it (the root FEN and the moves played from it) and the game it
/// builds, made once per `position`.
#[derive(Clone)]
pub struct UciPosition {
    pub fen: String,
    pub moves: Vec<String>,
    state: Result<GameState, String>,
}

impl UciPosition {
    /// A position the GUI sent that cannot be understood: a `go` on it answers with the error,
    /// not with a move of the position before.
    pub fn invalid(error: &str) -> Self {
        Self {
            fen: String::new(),
            moves: Vec::new(),
            state: Err(error.to_string()),
        }
    }

    /// Full move number of the position to search: the root FEN plus the moves played.
    pub fn move_number(&self) -> u32 {
        if let Ok(state) = &self.state {
            return state.pos().fullmoves().get();
        }
        let mut fields = self.fen.split_whitespace().skip(1);
        let black = fields.next() == Some("b");
        let first = fields
            .nth(3)
            .and_then(|number| number.parse::<u32>().ok())
            .unwrap_or(1);
        first + (self.moves.len() as u32 + u32::from(black)) / 2
    }

    pub fn state(&self) -> Result<&GameState, String> {
        self.state.as_ref().map_err(String::clone)
    }
}

/// Parses the position arguments after `position`. A game that continues `previous` (the usual
/// case: the same root and one or two more moves) only plays the new ones.
pub fn parse(fen: String, rest: &[&str], previous: Option<&UciPosition>) -> UciPosition {
    let moves: Vec<String> = rest
        .iter()
        .skip_while(|word| **word != "moves")
        .skip(1)
        .map(ToString::to_string)
        .collect();
    let extended = previous
        .filter(|p| p.fen == fen && moves.starts_with(&p.moves))
        .and_then(|p| Some((p.state.as_ref().ok()?, p.moves.len())));
    let state = match extended {
        Some((state, played)) => {
            let mut state = state.clone();
            state.play_moves(&moves[played..]).map(|()| state)
        }
        None => GameState::from_moves(&fen, &moves),
    };
    UciPosition { fen, moves, state }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chess_core::board::{legal_moves, Outcome, START_FEN};

    #[test]
    fn an_extended_position_keeps_the_history_of_the_game() {
        // The last move reaches the start a third time: a draw only if the history is kept.
        let words = "moves g1f3 g8f6 f3g1 f6g8 g1f3 g8f6 f3g1 f6g8";
        let words: Vec<&str> = words.split(' ').collect();
        let short = parse(START_FEN.into(), &words[..4], None);
        let long = parse(START_FEN.into(), &words, Some(&short));
        let state = long.state().unwrap();
        assert_eq!(
            state.outcome(&legal_moves(state.pos())),
            Some(Outcome::Drawn)
        );
    }
}
