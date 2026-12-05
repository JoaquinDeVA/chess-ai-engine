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
use crate::eval::{encode, Layer, Net, NetState, MAX_ENTRIES, THREAT_INPUTS};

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
    /// Build the network from its accumulator, its output layer and at most a head (see `Net::new`).
    ///
    /// Each layer is a Python `(weights, bias)` pair. Weights are copied into Rust-owned storage.
    #[staticmethod]
    #[pyo3(signature = (accumulator, output, head=None))]
    fn network(
        accumulator: (PyReadonlyArray2<f64>, PyReadonlyArray1<f64>),
        output: (PyReadonlyArray2<f64>, PyReadonlyArray1<f64>),
        head: Option<(PyReadonlyArray2<f64>, PyReadonlyArray1<f64>)>,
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
        let net =
            Net::new(layer(accumulator), layer(output), head.map(layer)).map_err(value_error)?;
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

/// The active inputs of many positions, as the laboratory stores them in its caches.
///
/// Returns `(index, threats)`. `index` is `(positions, MAX_ENTRIES)`: the active inputs of each
/// position plus one, in the order of [`encode`] (pieces, then threats), padded with 0. `threats`
/// is `(positions, THREAT_INPUTS)`: the values of the threat entries; a piece entry is worth 1.
#[pyfunction]
#[allow(clippy::type_complexity)]
fn encode_many<'py>(
    py: Python<'py>,
    fens: Vec<String>,
) -> PyResult<(Bound<'py, PyArray2<u16>>, Bound<'py, PyArray2<f32>>)> {
    let (index, threats) = py
        .detach(|| -> Result<_, String> {
            let mut index = vec![0u16; fens.len() * MAX_ENTRIES];
            let mut threats = Vec::with_capacity(fens.len() * THREAT_INPUTS);
            let (mut cols, mut values) = (Vec::new(), Vec::new());
            for (fen, row) in fens.iter().zip(index.as_chunks_mut::<MAX_ENTRIES>().0) {
                cols.clear();
                values.clear();
                encode(&position_from_fen(fen)?, &mut cols, &mut values);
                for (slot, &col) in row.iter_mut().zip(&cols) {
                    *slot = col as u16 + 1;
                }
                threats.extend_from_slice(&values[values.len() - THREAT_INPUTS..]);
            }
            Ok((index, threats))
        })
        .map_err(value_error)?;
    Ok((
        PyArray1::from_vec(py, index).reshape([fens.len(), MAX_ENTRIES])?,
        PyArray1::from_vec(py, threats).reshape([fens.len(), THREAT_INPUTS])?,
    ))
}

/// Register the Rust evaluator and search metadata in `chess_engine._core`.
#[pymodule]
mod _core {
    use pyo3::prelude::*;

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
        module.add("MAX_OUTPUT_BUCKETS", crate::eval::MAX_BUCKETS)?;
        module.add("WIDTH_MULTIPLE", crate::eval::WIDTH_MULTIPLE)?;
        Ok(())
    }
}
