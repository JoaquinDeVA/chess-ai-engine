//! Python bindings for the Rust core, exposed as `chess_engine._core`.
//!
//! This module exposes the evaluators and the configuration metadata needed by the laboratory.
//! The search, opening book and endgame tablebases run only in the UCI binary
//! (`src/bin/uci/`); Python reads the corresponding defaults from this module.

use numpy::{PyArray1, PyArray2, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use shakmaty::Color;

use crate::board::position_from_fen;
use crate::eval::{encode, encode_kpz, Family, Layer, Net, NetState, FEATURES, KPZ_FEATURES};

fn value_error<E: std::fmt::Display>(error: E) -> PyErr {
    PyValueError::new_err(error.to_string())
}

/// A Python-owned evaluator backed by a Rust neural network.
///
#[pyclass(name = "Evaluator", frozen)]
struct PyEvaluator {
    /// The network.
    net: Net,
}

#[pymethods]
impl PyEvaluator {
    /// Build the network from its accumulator and its output layer (see `Net::new`).
    ///
    /// Each layer is a Python `(weights, bias)` pair. Weights are copied into Rust-owned storage.
    ///
    /// `features` names the inputs of the first layer, whose rows it must have (see
    /// `FEATURE_SETS`).
    #[staticmethod]
    #[pyo3(signature = (accumulator, output, features = "pst_threats"))]
    fn network(
        accumulator: (PyReadonlyArray2<f64>, PyReadonlyArray1<f64>),
        output: (PyReadonlyArray2<f64>, PyReadonlyArray1<f64>),
        features: &str,
    ) -> PyResult<PyEvaluator> {
        let layer = |(weights, bias): (PyReadonlyArray2<f64>, PyReadonlyArray1<f64>)| {
            let (fan_in, fan_out) = weights.as_array().dim();
            Layer::new(
                fan_in,
                fan_out,
                weights.as_array().iter().map(|&w| w as f32).collect(),
                bias.as_array().iter().map(|&b| b as f32).collect(),
            )
        };
        let family = family_named(features)?;
        let net =
            Net::with_family(family, layer(accumulator), layer(output)).map_err(value_error)?;
        Ok(PyEvaluator { net })
    }

    /// Read the JSON file of a network, as the UCI binary does (see `Net::from_json`).
    #[staticmethod]
    fn from_json(text: &str) -> PyResult<PyEvaluator> {
        Ok(PyEvaluator {
            net: Net::from_json(text).map_err(value_error)?,
        })
    }

    /// Evaluate a FEN position from White's or Black's perspective.
    ///
    /// `white=True` evaluates for White; `white=False` evaluates for Black. The returned score is
    /// in the evaluator's `[0.01, 0.99]` range.
    fn evaluate(&self, fen: &str, white: bool) -> PyResult<f64> {
        let pos = position_from_fen(fen).map_err(value_error)?;
        let player = if white { Color::White } else { Color::Black };
        Ok(NetState::new(&self.net, &pos).evaluate(&pos, player))
    }
}

/// The active inputs of many positions for the side to move, as the laboratory stores them in its
/// caches, for the inputs named `features` (`"pst_threats"`, the default, or `"pst_threats_kpz"`).
///
/// Returns `(index, dense, rival_bucket)`. `index` is `(positions, max_entries)` of the family
/// (`FEATURE_SETS[features]["max_entries"]`): the rows of the first layer that are active in the
/// view of the side to move, plus one, in the order of [`encode`] (the pieces, then the pawn
/// structure, then the dense inputs), padded with 0. `dense` is `(positions, dense_inputs)`: the
/// values of the dense entries; any other entry is worth 1. `rival_bucket` is `(positions,)` `u8`:
/// the king block of the view of the rival (0 for `pst_threats`).
///
/// The laboratory builds the rows of the rival's view from these: a piece row `r < 3072` (any
/// row below `piece_inputs`) becomes `rival_bucket * 768 + swap(r % 768)`, where `swap` takes the
/// other block of 384 (the mover's pieces for the rival's and the other way round); a pawn row
/// (from `piece_inputs` for `pawn_inputs` rows) becomes the other block of 64 inside its kind;
/// the dense rows are the mover's alone and have no rival's row.
#[pyfunction]
#[pyo3(signature = (fens, features = "pst_threats"))]
#[allow(clippy::type_complexity)]
fn encode_many<'py>(
    py: Python<'py>,
    fens: Vec<String>,
    features: &str,
) -> PyResult<(
    Bound<'py, PyArray2<u16>>,
    Bound<'py, PyArray2<f32>>,
    Bound<'py, PyArray1<u8>>,
)> {
    let family = family_named(features)?;
    let set = family.set();
    let (index, dense, rival_bucket) = py
        .detach(|| -> Result<_, String> {
            let mut index = vec![0u16; fens.len() * set.max_entries];
            let mut dense = Vec::with_capacity(fens.len() * set.dense_inputs);
            let mut rival_bucket = vec![0u8; fens.len()];
            let rows = index.chunks_mut(set.max_entries).zip(&mut rival_bucket);
            for (fen, (row, rival)) in fens.iter().zip(rows) {
                let pos = position_from_fen(fen)?;
                match family {
                    Family::PstThreats => fill(row, &mut dense, &encode(&pos)?, set.dense_inputs)?,
                    Family::PstThreatsKpz => {
                        let (entries, bucket) = encode_kpz(&pos)?;
                        *rival = bucket;
                        fill(row, &mut dense, &entries, set.dense_inputs)?;
                    }
                }
            }
            Ok((index, dense, rival_bucket))
        })
        .map_err(value_error)?;
    Ok((
        PyArray1::from_vec(py, index).reshape([fens.len(), set.max_entries])?,
        PyArray1::from_vec(py, dense).reshape([fens.len(), set.dense_inputs])?,
        PyArray1::from_vec(py, rival_bucket),
    ))
}

/// Writes the rows of `entries` plus one into `row` and appends the values of its last `n_dense`.
/// An error if `entries` does not fit in `row` or has fewer than `n_dense` entries.
fn fill(
    row: &mut [u16],
    dense: &mut Vec<f32>,
    entries: &[(usize, f32)],
    n_dense: usize,
) -> Result<(), String> {
    if entries.len() > row.len() {
        return Err(format!(
            "{} entries do not fit in a row of {}",
            entries.len(),
            row.len()
        ));
    }
    if entries.len() < n_dense {
        return Err(format!(
            "{} entries are fewer than the {n_dense} dense inputs",
            entries.len()
        ));
    }
    for (slot, &(col, _)) in row.iter_mut().zip(entries) {
        *slot = col as u16 + 1;
    }
    dense.extend(entries[entries.len() - n_dense..].iter().map(|&(_, v)| v));
    Ok(())
}

/// The family of inputs called `name`, or a `ValueError` naming the ones there are.
fn family_named(name: &str) -> PyResult<Family> {
    Family::from_name(name).ok_or_else(|| {
        value_error(format!(
            "unknown features {name:?}: {FEATURES} or {KPZ_FEATURES}"
        ))
    })
}

/// Register the Rust evaluator and search metadata in `chess_engine._core`.
#[pymodule]
mod _core {
    use pyo3::prelude::*;
    use pyo3::types::PyDict;

    use crate::eval::Family;

    #[pymodule_export]
    use super::PyEvaluator;

    #[pymodule_export]
    use super::encode_many;

    #[pymodule_init]
    fn init(module: &Bound<'_, PyModule>) -> PyResult<()> {
        // Keep these values sourced from Rust so Python tooling uses the same defaults as the
        // engine instead of maintaining a second copy.
        module.add("MAX_DEPTH", crate::search::MAX_DEPTH)?;
        module.add("MODEL_SCHEMA", crate::eval::SCHEMA)?;
        module.add("FEATURES", crate::eval::FEATURES)?;
        module.add("INPUTS", crate::eval::INPUTS)?;
        module.add("PIECE_INPUTS", crate::eval::PIECE_INPUTS)?;
        module.add("THREAT_INPUTS", crate::eval::THREAT_INPUTS)?;
        module.add("MAX_ENTRIES", crate::eval::MAX_ENTRIES)?;
        // The sizes of each family of inputs, by its `features` name.
        let sets = PyDict::new(module.py());
        for family in [Family::PstThreats, Family::PstThreatsKpz] {
            let set = family.set();
            let sizes = PyDict::new(module.py());
            sizes.set_item("inputs", set.inputs)?;
            sizes.set_item("piece_inputs", set.piece_inputs)?;
            sizes.set_item("pawn_inputs", set.pawn_inputs)?;
            sizes.set_item("dense_inputs", set.dense_inputs)?;
            sizes.set_item("max_entries", set.max_entries)?;
            sizes.set_item("buckets", set.buckets)?;
            sets.set_item(family.name(), sizes)?;
        }
        module.add("FEATURE_SETS", sets)?;
        module.add("MAX_OUTPUT_BUCKETS", crate::eval::MAX_BUCKETS)?;
        module.add("WIDTH_MULTIPLE", crate::eval::WIDTH_MULTIPLE)?;
        Ok(())
    }
}
