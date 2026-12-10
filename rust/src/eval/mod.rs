//! Evaluation: the sparse network. The search reads it as an integer score of the side it asks
//! for, `NetState::score`; the `eval` command reads it as an expected score in `[0.01, 0.99]`.

mod accumulator;
mod features;
mod net;

pub use accumulator::NetState;
pub(crate) use accumulator::EVAL_LIMIT;
#[cfg_attr(not(feature = "python"), allow(unused_imports))]
pub(crate) use features::{
    encode, encode_kpz, Family, FEATURES, INPUTS, KPZ_FEATURES, MAX_ENTRIES, PIECE_INPUTS,
};
pub use net::Net;
#[cfg_attr(not(feature = "python"), allow(unused_imports))]
pub(crate) use net::{Layer, MAX_BUCKETS, SCHEMA, WIDTH_MULTIPLE};
