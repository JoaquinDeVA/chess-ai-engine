//! The end of the network: from the sums of both accumulators to the logit. `NetState` keeps the
//! sums move by move and calls [`Net::output`].

use super::{Net, WIDTH_MULTIPLE};

impl Net {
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
/// of both is a multiple of it (`Net::new` checks the width).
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
