//! The sparse network: the accumulator, which [`NetState`](super::NetState) keeps move by move,
//! and the output over both sides' accumulators, one linear unit per material bucket; reading a
//! network from a file is `json.rs`. The rest of `eval/` reads the layers through the methods
//! below.

mod json;

pub(crate) use json::SCHEMA;

use super::features::Family;

/// Most units of the output layer: one per piece count.
pub(crate) const MAX_BUCKETS: usize = 32;

/// The accumulator width is a multiple of this: the output reads it this many values at a time.
pub(crate) const WIDTH_MULTIPLE: usize = 8;

/// One dense layer: `weights` is row-major `(fan_in, fan_out)`.
pub(crate) struct Layer {
    fan_in: usize,
    fan_out: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Layer {
    /// A layer of `fan_in` inputs and `fan_out` units; [`Net::with_family`] checks the lengths.
    #[cfg_attr(not(feature = "python"), allow(dead_code))]
    pub(crate) fn new(fan_in: usize, fan_out: usize, weights: Vec<f32>, bias: Vec<f32>) -> Layer {
        Layer {
            fan_in,
            fan_out,
            weights,
            bias,
        }
    }

    /// The row of input `index`: its `fan_out` weights.
    fn row(&self, index: usize) -> &[f32] {
        &self.weights[index * self.fan_out..(index + 1) * self.fan_out]
    }
}

/// A network over sparse inputs: the accumulator and an output over both sides' accumulators, with
/// one linear unit per material bucket.
pub struct Net {
    /// The inputs of the first layer.
    family: Family,
    accumulator: Layer,
    /// The weights of the output layer by unit: unit `u` is `columns[u * fan_in..(u + 1) *
    /// fan_in]`, the transpose of the row-major layer, so that one evaluation reads contiguous
    /// weights.
    columns: Vec<f32>,
    /// One bias per bucket.
    output_bias: Vec<f32>,
    /// Units of the output: one per material bucket.
    buckets: usize,
}

impl Net {
    /// A network over the inputs of `family`: the accumulator, which has a row per input and whose
    /// width is a multiple of [`WIDTH_MULTIPLE`], and the output layer, which reads both sides'
    /// accumulators, which share the accumulator's weights (its `fan_in` is twice the accumulator
    /// width). The opponent's view of a piece is the other block of the same square; the dense
    /// inputs (the threats) are the mover's alone and only reach the mover's half. The output has
    /// one unit per material bucket, from 1 to 32 (see [`Net::bucket`]). The shapes are checked.
    pub(crate) fn with_family(
        family: Family,
        accumulator: Layer,
        output: Layer,
    ) -> Result<Net, String> {
        let inputs = family.set().inputs;
        if accumulator.fan_in != inputs {
            return Err(format!(
                "the first layer has {} inputs, the features give {inputs}",
                accumulator.fan_in
            ));
        }
        if accumulator.fan_out == 0 {
            return Err("the accumulator width must not be 0".into());
        }
        if !accumulator.fan_out.is_multiple_of(WIDTH_MULTIPLE) {
            return Err(format!(
                "the accumulator width must be a multiple of {WIDTH_MULTIPLE}"
            ));
        }
        if accumulator.fan_out.checked_mul(2) != Some(output.fan_in) {
            return Err("consecutive layers do not fit".into());
        }
        for layer in [&accumulator, &output] {
            let Some(count) = layer.fan_in.checked_mul(layer.fan_out) else {
                return Err("a layer is too large: fan_in * fan_out overflows".into());
            };
            if layer.weights.len() != count || layer.bias.len() != layer.fan_out {
                return Err("a layer has the wrong number of weights".into());
            }
            if !layer
                .weights
                .iter()
                .chain(&layer.bias)
                .all(|w| w.is_finite())
            {
                return Err("a layer has a weight that is not finite".into());
            }
        }
        let buckets = output.fan_out;
        if !(1..=MAX_BUCKETS).contains(&buckets) {
            return Err(format!(
                "the output layer must have 1 to {MAX_BUCKETS} units"
            ));
        }
        Ok(Net {
            family,
            columns: transpose(&output),
            output_bias: output.bias,
            accumulator,
            buckets,
        })
    }

    /// The output unit for a position with `pieces` pieces on the board (kings included, 2 to
    /// 32): `(pieces - 1) * buckets / 32`, so that eight buckets take four piece counts each, the
    /// first from 2 to 4 pieces and the last from 29 to 32; one bucket is always unit 0.
    pub(in crate::eval) fn bucket(&self, pieces: usize) -> usize {
        (pieces.saturating_sub(1) * self.buckets / MAX_BUCKETS).min(self.buckets - 1)
    }

    /// The family of inputs of the first layer.
    pub(super) fn family(&self) -> Family {
        self.family
    }

    /// Width of the accumulator: the units of the first layer.
    pub(super) fn width(&self) -> usize {
        self.accumulator.fan_out
    }

    /// Row of the first layer for input `index`: what the input adds to an accumulator.
    pub(super) fn first_row(&self, index: usize) -> &[f32] {
        self.accumulator.row(index)
    }

    /// Bias of the first layer: where an accumulator starts.
    pub(super) fn first_bias(&self) -> &[f32] {
        &self.accumulator.bias
    }

    /// The logit from the accumulators of the mover (with its dense inputs already added) and of
    /// its rival, each clipped to `[0, 1]`, weighted by the two halves of the output unit of the
    /// material bucket of `pieces` (the pieces on the board, kings included).
    pub(in crate::eval) fn output(&self, mover: &[f32], rival: &[f32], pieces: usize) -> f32 {
        let bucket = self.bucket(pieces);
        let width = self.width();
        let weights = &self.columns[2 * width * bucket..2 * width * (bucket + 1)];
        let mut lanes = [0.0f32; WIDTH_MULTIPLE];
        add_clipped_lanes(&mut lanes, mover, &weights[..width]);
        add_clipped_lanes(&mut lanes, rival, &weights[width..]);
        self.output_bias[bucket] + lanes.iter().sum::<f32>()
    }
}

/// Adds to `lanes` the products of `acc`, each value clipped to `[0, 1]` as the accumulator is
/// read, with `weights`, [`WIDTH_MULTIPLE`] lanes at a time so that the compiler can use vector
/// instructions (a single running sum would have to add the terms one after another). The length
/// of both is a multiple of it (`Net::with_family` checks the width).
#[inline(always)]
fn add_clipped_lanes(lanes: &mut [f32; WIDTH_MULTIPLE], acc: &[f32], weights: &[f32]) {
    let weights = &weights.as_chunks::<WIDTH_MULTIPLE>().0[..acc.len() / WIDTH_MULTIPLE];
    for (x, w) in acc.as_chunks::<WIDTH_MULTIPLE>().0.iter().zip(weights) {
        let x = x.map(|v| v.clamp(0.0, 1.0));
        for lane in 0..WIDTH_MULTIPLE {
            lanes[lane] += x[lane] * w[lane];
        }
    }
}

/// The weights of `layer` by unit: unit `u` is `[u * fan_in..(u + 1) * fan_in]`.
fn transpose(layer: &Layer) -> Vec<f32> {
    (0..layer.fan_out)
        .flat_map(|u| (0..layer.fan_in).map(move |i| layer.weights[i * layer.fan_out + u]))
        .collect()
}

/// The network of the tests of `eval/`: random weights of a fixed seed, so that every input row
/// and both halves of the output layer count.
#[cfg(test)]
pub(in crate::eval) mod dummy {
    use super::{Family, Layer, Net};

    /// A layer of weights in `[-0.5, 0.5)` and biases in `[-0.25, 0.25)` drawn from `seed`.
    pub(in crate::eval) fn layer(fan_in: usize, fan_out: usize, seed: u64) -> Layer {
        let mut state = seed;
        let mut next = || {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((state >> 33) as f64 / (1u64 << 31) as f64) - 0.5) as f32
        };
        Layer {
            fan_in,
            fan_out,
            weights: (0..fan_in * fan_out).map(|_| next()).collect(),
            bias: (0..fan_out).map(|_| next() * 0.5).collect(),
        }
    }

    /// A network over the inputs of `family` with an accumulator of 16 units and eight material
    /// buckets.
    pub(in crate::eval) fn net(family: Family) -> Net {
        Net::with_family(family, layer(family.set().inputs, 16, 1), layer(32, 8, 2)).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::dummy::layer;
    use super::*;
    use crate::eval::INPUTS;

    fn net(width: usize, buckets: usize) -> Result<Net, String> {
        Net::with_family(
            Family::PstThreats,
            layer(INPUTS, width, 1),
            layer(2 * width, buckets, 2),
        )
    }

    #[test]
    fn the_accumulator_width_is_a_multiple_of_8() {
        assert!(net(8, 1).is_ok());
        assert!(net(12, 1).is_err());
    }

    #[test]
    fn the_accumulator_width_cannot_be_0() {
        assert!(net(0, 1).err().unwrap().contains("must not be 0"));
    }

    #[test]
    fn a_layer_whose_size_overflows_is_an_error() {
        let huge = 1usize << 62;
        let accumulator = Layer::new(INPUTS, huge, vec![], vec![]);
        let output = Layer::new(2 * huge, 1, vec![], vec![]);
        let error = Net::with_family(Family::PstThreats, accumulator, output)
            .err()
            .unwrap();
        assert!(error.contains("overflows"), "{error}");
    }

    #[test]
    fn weights_and_biases_must_be_finite() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut accumulator = layer(INPUTS, 8, 1);
            accumulator.weights[3] = bad;
            let error = Net::with_family(Family::PstThreats, accumulator, layer(16, 1, 2))
                .err()
                .unwrap();
            assert!(error.contains("not finite"), "{error}");
            let mut output = layer(16, 1, 2);
            output.bias[0] = bad;
            assert!(Net::with_family(Family::PstThreats, layer(INPUTS, 8, 1), output).is_err());
        }
    }

    #[test]
    fn the_output_has_one_to_32_buckets_of_four_piece_counts_each_with_8() {
        assert!(net(8, 33).is_err());
        let eight = net(8, 8).unwrap();
        let buckets: Vec<usize> = [2, 4, 5, 8, 9, 28, 29, 32]
            .map(|p| eight.bucket(p))
            .to_vec();
        assert_eq!(buckets, [0, 0, 1, 1, 2, 6, 7, 7]);
        assert_eq!(net(8, 1).unwrap().bucket(32), 0);
    }

    #[test]
    fn each_bucket_reads_its_column_of_the_row_major_output_layer() {
        let output = layer(16, 8, 2);
        let (weights, bias) = (output.weights.clone(), output.bias.clone());
        let net = Net::with_family(Family::PstThreats, layer(INPUTS, 8, 1), output).unwrap();
        let mover: Vec<f32> = (0..8).map(|i| i as f32 / 7.0).collect();
        let rival: Vec<f32> = (0..8).map(|i| 1.5 - i as f32 / 4.0).collect();
        for pieces in [3, 7, 12, 18, 21, 26, 30, 32] {
            let b = net.bucket(pieces);
            let clipped = mover.iter().chain(&rival).map(|x| x.clamp(0.0, 1.0));
            let expected: f32 = bias[b]
                + clipped
                    .enumerate()
                    .map(|(i, x)| x * weights[i * 8 + b])
                    .sum::<f32>();
            assert!((net.output(&mover, &rival, pieces) - expected).abs() < 1e-5);
        }
    }
}
