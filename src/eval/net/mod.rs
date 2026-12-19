//! The sparse network: the accumulator, which [`NetState`](super::NetState) keeps move by move,
//! and the output over both sides' accumulators, one linear unit per material bucket; reading a
//! network from a file is `json.rs`. The rest of `eval/` reads the layers through the methods
//! below.

mod json;

pub use json::{resolve_model_path, SCHEMA};

use super::features::INPUTS;

/// Most units of the output layer: one per piece count.
pub const MAX_BUCKETS: usize = 32;

/// The accumulator width is a multiple of this: the output reads it this many values at a time
/// (16 `i16` fill one AVX2 register).
pub const WIDTH_MULTIPLE: usize = 16;

/// Scale of the accumulator: a value of 1.0 is `QA`. The clipped value squared, `QA² = 32761`,
/// still fits in an `i16`.
pub(crate) const QA: i16 = 181;

/// Scale of the output weights.
pub(crate) const QB: i16 = 512;

/// Scale of the raw output: `QA² * QB` (the squared activation times the output weight).
pub(crate) const OUTPUT_SCALE: f32 = (QA as f32) * (QA as f32) * (QB as f32);

/// The activation of the accumulator: each value clipped to `[0, 1]` and squared as it is read.
pub const ACTIVATION: &str = "screlu";

/// The output reads the accumulators of both sides, the mover's and the rival's.
pub const PERSPECTIVE: &str = "both";

/// One dense layer: `weights` is row-major `(fan_in, fan_out)`.
pub(crate) struct Layer {
    fan_in: usize,
    fan_out: usize,
    weights: Vec<f32>,
    bias: Vec<f32>,
}

impl Layer {
    /// A layer of `fan_in` inputs and `fan_out` units; [`Net::new`] checks the lengths.
    #[cfg(test)]
    pub(crate) fn new(fan_in: usize, fan_out: usize, weights: Vec<f32>, bias: Vec<f32>) -> Layer {
        Layer {
            fan_in,
            fan_out,
            weights,
            bias,
        }
    }
}

/// `values` times `scale`, rounded to `i16`; an error if one does not fit.
fn quantize(values: &[f32], scale: i16, what: &str) -> Result<Vec<i16>, String> {
    values
        .iter()
        .map(|&v| {
            let q = (f64::from(v) * f64::from(scale)).round();
            if (f64::from(i16::MIN)..=f64::from(i16::MAX)).contains(&q) {
                Ok(q as i16)
            } else {
                Err(format!(
                    "{what} {v} does not fit in an i16 once multiplied by {scale}"
                ))
            }
        })
        .collect()
}

/// A network over sparse inputs: the accumulator and an output over both sides' accumulators, with
/// one linear unit per material bucket. The weights are integers: the accumulator's are scaled by
/// [`QA`], the output's by [`QB`].
pub struct Net {
    /// Row-major `(INPUTS, width)` weights of the first layer, scaled by `QA`.
    acc_weights: Vec<i16>,
    /// Bias of the first layer, scaled by `QA`.
    acc_bias: Vec<i16>,
    /// Width of the accumulator.
    width: usize,
    /// The weights of the output layer by unit: unit `u` is `columns[u * fan_in..(u + 1) *
    /// fan_in]`, the transpose of the row-major layer, so that one evaluation reads contiguous
    /// weights. Scaled by `QB`.
    columns: Vec<i16>,
    /// One bias per bucket, scaled by `OUTPUT_SCALE`.
    output_bias_q: Vec<i64>,
    /// Units of the output: one per material bucket.
    buckets: usize,
}

impl Net {
    /// A network over the inputs of `pst_threats_kb8`: the accumulator, which has a row per input and whose
    /// width is a multiple of [`WIDTH_MULTIPLE`], and the output layer, which reads both sides'
    /// accumulators, which share the accumulator's weights (its `fan_in` is twice the accumulator
    /// width). The opponent's view of a piece is the other block of the same square; the dense
    /// inputs (the threats) are the mover's alone and only reach the mover's half. The output has
    /// one unit per material bucket, from 1 to 32 (see [`Net::bucket`]). The shapes are checked.
    pub(crate) fn new(accumulator: Layer, output: Layer) -> Result<Net, String> {
        if accumulator.fan_in != INPUTS {
            return Err(format!(
                "the first layer has {} inputs, the features give {INPUTS}",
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
        let width = accumulator.fan_out;
        let output_weights = quantize(&output.weights, QB, "an output weight")?;
        // Each AVX2 i32 lane sums `width / 16` pairs of `v^2 * w` (max `2 * QA^2 * |w|` per chunk).
        let chunks = (width / WIDTH_MULTIPLE) as i64;
        let max_lane_weight = i64::from(i32::MAX) / (chunks * 2 * i64::from(QA) * i64::from(QA));
        if output_weights
            .iter()
            .any(|&w| i64::from(w).abs() > max_lane_weight)
        {
            return Err(format!(
                "an output weight exceeds the i32 lane bound for width {width}"
            ));
        }
        let max_bias = (i64::MAX / 4) as f64;
        let mut output_bias_q = Vec::with_capacity(output.bias.len());
        for &b in &output.bias {
            let scaled = (f64::from(b) * f64::from(OUTPUT_SCALE)).round();
            if scaled.abs() > max_bias {
                return Err("an output bias overflows i64 after scaling".into());
            }
            output_bias_q.push(scaled as i64);
        }
        Ok(Net {
            acc_weights: quantize(&accumulator.weights, QA, "a first layer weight")?,
            acc_bias: quantize(&accumulator.bias, QA, "a first layer bias")?,
            width,
            columns: transpose(&output_weights, output.fan_in, output.fan_out),
            output_bias_q,
            buckets,
        })
    }

    /// The output unit for a position with `pieces` pieces on the board (kings included, 2 to
    /// 32): `(pieces - 1) * buckets / 32`, so that eight buckets take four piece counts each, the
    /// first from 2 to 4 pieces and the last from 29 to 32; one bucket is always unit 0.
    pub(in crate::eval) fn bucket(&self, pieces: usize) -> usize {
        (pieces.saturating_sub(1) * self.buckets / MAX_BUCKETS).min(self.buckets - 1)
    }

    /// Width of the accumulator: the units of the first layer.
    pub fn width(&self) -> usize {
        self.width
    }

    /// Units of the output layer: one per material bucket.
    pub fn buckets(&self) -> usize {
        self.buckets
    }

    /// Row of the first layer for input `index`: what the input adds to an accumulator.
    pub(super) fn first_row(&self, index: usize) -> &[i16] {
        &self.acc_weights[index * self.width..(index + 1) * self.width]
    }

    /// Bias of the first layer: where an accumulator starts.
    pub(super) fn first_bias(&self) -> &[i16] {
        &self.acc_bias
    }

    /// The raw output, scaled by [`OUTPUT_SCALE`], from the accumulators of the mover (with its
    /// dense inputs already added) and of its rival, each clipped to `[0, QA]` and squared,
    /// weighted by the two halves of the output unit of the material bucket of `pieces` (the pieces
    /// on the board, kings included).
    pub(in crate::eval) fn output_raw(&self, mover: &[i16], rival: &[i16], pieces: usize) -> i64 {
        let bucket = self.bucket(pieces);
        let width = self.width;
        let weights = &self.columns[2 * width * bucket..2 * width * (bucket + 1)];
        self.output_bias_q[bucket]
            + add_screlu_i16(mover, &weights[..width])
            + add_screlu_i16(rival, &weights[width..])
    }
}

/// The sum of `acc`, each value clipped to `[0, QA]` and squared, times `weights`. The length of
/// both is a multiple of [`WIDTH_MULTIPLE`] (`Net::new` checks the width).
#[inline(always)]
fn add_screlu_i16(acc: &[i16], weights: &[i16]) -> i64 {
    #[cfg(all(target_arch = "x86_64", target_feature = "avx2"))]
    {
        // SAFETY: AVX2 is enabled at compile time.
        unsafe { add_screlu_avx2(acc, weights) }
    }
    #[cfg(all(target_arch = "x86_64", not(target_feature = "avx2")))]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime detection confirmed AVX2 support.
            return unsafe { add_screlu_avx2(acc, weights) };
        }
        add_screlu_scalar(acc, weights)
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        add_screlu_scalar(acc, weights)
    }
}

/// Portable version of [`add_screlu_i16`]; the reference of the AVX2 one.
#[cfg_attr(all(target_arch = "x86_64", target_feature = "avx2"), allow(dead_code))]
fn add_screlu_scalar(acc: &[i16], weights: &[i16]) -> i64 {
    let mut total = 0i64;
    for (&a, &w) in acc.iter().zip(weights) {
        let v = a.clamp(0, QA);
        let v2 = v * v;
        total += i64::from(i32::from(v2) * i32::from(w));
    }
    total
}

/// AVX2 version of [`add_screlu_i16`]: 16 values per register, the squares (at most `181² = 32761`)
/// exact in `i16`, `madd` pairs them with the weights into `i32` lanes.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_screlu_avx2(acc: &[i16], weights: &[i16]) -> i64 {
    use std::arch::x86_64::*;
    debug_assert!(acc.len().is_multiple_of(WIDTH_MULTIPLE) && weights.len() >= acc.len());
    let len = acc.len() & !(WIDTH_MULTIPLE - 1);
    // SAFETY: caller ensures AVX2 is available; every load reads 16 `i16` inside both slices
    // (`len` is a multiple of 16 and `Net::new` guarantees `weights.len() >= acc.len()`).
    unsafe {
        let zero = _mm256_setzero_si256();
        let qa = _mm256_set1_epi16(QA);
        let mut sum = zero;
        let mut i = 0;
        while i < len {
            let va = _mm256_loadu_si256(acc.as_ptr().add(i).cast());
            let vw = _mm256_loadu_si256(weights.as_ptr().add(i).cast());
            let clamped = _mm256_min_epi16(_mm256_max_epi16(va, zero), qa);
            let squared = _mm256_mullo_epi16(clamped, clamped);
            sum = _mm256_add_epi32(sum, _mm256_madd_epi16(squared, vw));
            i += WIDTH_MULTIPLE;
        }
        let mut lanes = [0i32; 8];
        _mm256_storeu_si256(lanes.as_mut_ptr().cast(), sum);
        lanes.iter().map(|&l| i64::from(l)).sum()
    }
}

/// The weights of a `(fan_in, fan_out)` row-major layer by unit: unit `u` is `[u * fan_in..(u + 1)
/// * fan_in]`.
fn transpose(weights: &[i16], fan_in: usize, fan_out: usize) -> Vec<i16> {
    let mut out = Vec::with_capacity(fan_in * fan_out);
    for u in 0..fan_out {
        for i in 0..fan_in {
            out.push(weights[i * fan_out + u]);
        }
    }
    out
}

/// The network of the tests of `eval/`: random weights of a fixed seed, so that every input row
/// and both halves of the output layer count.
#[cfg(test)]
pub(in crate::eval) mod dummy {
    use super::{Layer, Net};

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

    /// A network with an accumulator of 16 units and eight material buckets.
    pub(in crate::eval) fn net() -> Net {
        Net::new(layer(crate::eval::INPUTS, 16, 1), layer(32, 8, 2)).unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::dummy::layer;
    use super::*;
    use crate::eval::INPUTS;

    fn net(width: usize, buckets: usize) -> Result<Net, String> {
        Net::new(layer(INPUTS, width, 1), layer(2 * width, buckets, 2))
    }

    #[test]
    fn the_accumulator_width_is_a_multiple_of_16() {
        assert!(net(16, 1).is_ok());
        assert!(net(32, 1).is_ok());
        assert!(net(8, 1).is_err());
        assert!(net(24, 1).is_err());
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
        let error = Net::new(accumulator, output).err().unwrap();
        assert!(error.contains("overflows"), "{error}");
    }

    #[test]
    fn weights_and_biases_must_be_finite() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let mut accumulator = layer(INPUTS, 16, 1);
            accumulator.weights[3] = bad;
            let error = Net::new(accumulator, layer(32, 1, 2)).err().unwrap();
            assert!(error.contains("not finite"), "{error}");
            let mut output = layer(32, 1, 2);
            output.bias[0] = bad;
            assert!(Net::new(layer(INPUTS, 16, 1), output).is_err());
        }
    }

    #[test]
    fn a_quantized_weight_that_overflows_i16_is_an_error() {
        // 181 * 200 = 36200 and 512 * 100 = 51200 do not fit; 181 * 180 = 32580 does.
        let mut accumulator = layer(INPUTS, 16, 1);
        accumulator.weights[5] = 200.0;
        let error = Net::new(accumulator, layer(32, 1, 2)).err().unwrap();
        assert!(error.contains("i16"), "{error}");
        let mut accumulator = layer(INPUTS, 16, 1);
        accumulator.bias[0] = -200.0;
        assert!(Net::new(accumulator, layer(32, 1, 2)).is_err());
        let mut output = layer(32, 1, 2);
        output.weights[7] = 100.0;
        assert!(Net::new(layer(INPUTS, 16, 1), output).is_err());
        let mut fits = layer(INPUTS, 16, 1);
        fits.weights[5] = 180.0;
        assert!(Net::new(fits, layer(32, 1, 2)).is_ok());
    }

    #[test]
    fn the_output_has_one_to_32_buckets_of_four_piece_counts_each_with_8() {
        assert!(net(16, 33).is_err());
        let eight = net(16, 8).unwrap();
        let buckets: Vec<usize> = [2, 4, 5, 8, 9, 28, 29, 32]
            .map(|p| eight.bucket(p))
            .to_vec();
        assert_eq!(buckets, [0, 0, 1, 1, 2, 6, 7, 7]);
        assert_eq!(net(16, 1).unwrap().bucket(32), 0);
    }

    #[test]
    fn the_output_scale_is_qa_squared_times_qb() {
        assert_eq!(OUTPUT_SCALE, 16_773_632.0);
        assert!(i32::from(QA) * i32::from(QA) <= i32::from(i16::MAX));
    }

    /// Accumulator values below 0, inside `[0, QA]` and above `QA`.
    fn values(width: usize, shift: usize) -> Vec<i16> {
        (0..width)
            .map(|i| (((i + shift) * 97) % 400) as i16 - 100)
            .collect()
    }

    #[test]
    fn each_bucket_reads_its_column_of_the_row_major_output_layer() {
        let output = layer(32, 8, 2);
        let (weights, bias) = (output.weights.clone(), output.bias.clone());
        let net = Net::new(layer(INPUTS, 16, 1), output).unwrap();
        let (mover, rival) = (values(16, 0), values(16, 5));
        for pieces in [3, 7, 12, 18, 21, 26, 30, 32] {
            let b = net.bucket(pieces);
            let q = |w: f32| (f64::from(w) * f64::from(QB)).round() as i64;
            let mut expected = (f64::from(bias[b]) * f64::from(OUTPUT_SCALE)).round() as i64;
            for (i, &a) in mover.iter().chain(&rival).enumerate() {
                let c = i64::from(a.clamp(0, QA));
                expected += c * c * q(weights[i * 8 + b]);
            }
            assert_eq!(net.output_raw(&mover, &rival, pieces), expected);
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[test]
    fn avx2_matches_scalar_bit_for_bit() {
        if !std::arch::is_x86_feature_detected!("avx2") {
            return;
        }
        for width in [16, 32, 64, 128] {
            for shift in 0..40 {
                let acc = values(width, shift);
                let weights: Vec<i16> = (0..width)
                    .map(|i| ((i * 31 + shift * 7) % 129) as i16 - 64)
                    .collect();
                assert_eq!(
                    // SAFETY: runtime detection confirmed AVX2 above.
                    unsafe { add_screlu_avx2(&acc, &weights) },
                    add_screlu_scalar(&acc, &weights)
                );
            }
        }
        let mut extremes = vec![0i16; 16];
        extremes[..8].copy_from_slice(&[i16::MIN, i16::MAX, 0, QA, QA + 1, -1, 1, 90]);
        let weights = vec![i16::MAX; 16];
        assert_eq!(
            // SAFETY: runtime detection confirmed AVX2 above.
            unsafe { add_screlu_avx2(&extremes, &weights) },
            add_screlu_scalar(&extremes, &weights)
        );
    }
}
