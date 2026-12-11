//! Evaluation: the sparse network. The search reads it as an integer score of the side it asks
//! for, `NetState::score`; the `eval` command reads it as an expected score in `[0.01, 0.99]`.

mod accumulator;
mod features;
mod net;

pub use accumulator::NetState;
pub(crate) use accumulator::EVAL_LIMIT;
pub use features::{
    encode, Encoded, BUCKET_STRIDE, FEATURES, INPUTS, KING_BUCKETS, MAX_ENTRIES, PIECE_INPUTS,
    THREAT_INPUTS,
};
#[cfg(test)]
pub(crate) use net::Layer;
pub use net::{
    resolve_model_path, Net, ACTIVATION, MAX_BUCKETS, PERSPECTIVE, SCHEMA, WIDTH_MULTIPLE,
};
