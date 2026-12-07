//! Evaluation: the sparse network. The search reads it as an integer score of the side it asks
//! for, `NetState::score`; the `eval` command reads it as an expected score in `[0.01, 0.99]`.

mod accumulator;
mod features;
mod net;

pub use accumulator::{NetState, EVAL_LIMIT};
pub use features::{
    encode, encode_kpz, Family, FeatureSet, FEATURES, INPUTS, KPZ_FEATURES, MAX_ENTRIES,
    PIECE_INPUTS, THREAT_INPUTS,
};
pub use net::{Layer, Net, MAX_BUCKETS, SCHEMA, WIDTH_MULTIPLE};
