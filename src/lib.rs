//! Core of the chess engine: self-contained chess rules, NNUE evaluation, alpha-beta search and
//! opening book.

pub mod board;
pub mod eval;
pub mod knowledge;
pub mod search;
