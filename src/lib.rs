//! Core of the chess engine: rules on top of `shakmaty`, evaluations, alpha-beta search and the
//! knowledge (opening book).

pub mod board;
pub mod eval;
pub mod knowledge;
pub mod search;
