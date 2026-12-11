#![allow(clippy::result_large_err)] // the error types of shakmaty are large
//! Core of the chess engine: rules on top of `shakmaty`, evaluations, alpha-beta search and the
//! knowledge (opening book, endgame tables).

pub mod board;
pub mod eval;
pub mod knowledge;
pub mod search;
