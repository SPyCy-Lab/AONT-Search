//! Sampled Walsh maximum with optional early rejection, for odd prime fields.
//! Uses the existing full-spectrum FFT implementation. A completed output-mask
//! spectrum gives a rigorous lower bound on the global maximum.
use crate::walsh::walsh_fft::sampled_walsh_fft_raw;
use crate::walsh::walsh_transform::decode_vector;

#[derive(Debug, Clone)]
pub struct SampledWalshResult {
    pub lower_bound: f64,
    pub input_mask: Vec<usize>,
    pub output_mask: Vec<usize>,
    pub masks_evaluated: usize,
    pub aborted: bool,
}

/// Evaluate selected output masks, stopping if the running maximum is strictly
/// greater than `cutoff`. `masks` must contain nonzero, valid encoded masks.
/// Equal scores are not rejected here; caller may choose its tie policy.
/// Each spectrum is computed in f64 and results are approximate numerically.
pub fn sampled_walsh_maximum(
    mapping: &[usize], p: usize, s: usize, masks: &[usize], cutoff: f64,
) -> SampledWalshResult {
    assert!(p >= 3 && p % 2 == 1 && s > 0);
    let n = p.checked_pow(s as u32).expect("p^s overflow");
    assert_eq!(mapping.len(), n);
    assert!(mapping.iter().all(|&v| v < n));
    assert!(!masks.is_empty(), "sample must not be empty");
    assert!(masks.iter().all(|&b| b > 0 && b < n));
    assert!(!cutoff.is_nan());
    let (best_sq, best_a, best_b, count, aborted) =
        sampled_walsh_fft_raw(mapping, p, s, masks, cutoff);
    SampledWalshResult {
        lower_bound: best_sq.sqrt(),
        input_mask: decode_vector(best_a, p, s),
        output_mask: decode_vector(best_b, p, s),
        masks_evaluated: count,
        aborted,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::walsh::walsh_fft::maximum_walsh_magnitude_fft;
    #[test]
    fn all_masks_agree_with_exact_fft() {
        let p = 5usize;
        let s = 2usize;
        let n = p.pow(s as u32);
        let mapping: Vec<usize> = (0..n).collect();
        let masks: Vec<usize> = (1..n).collect();
        let sampled = sampled_walsh_maximum(&mapping, p, s, &masks, f64::INFINITY);
        let exact = maximum_walsh_magnitude_fft(&mapping, p, s);
        assert!((sampled.lower_bound - exact.magnitude).abs() < 1e-8);
        assert!(!sampled.aborted);
    }
    #[test]
    fn early_abort_is_valid_lower_bound() {
        let p = 5usize;
        let s = 2usize;
        let n = p.pow(s as u32);
        let mapping: Vec<usize> = (0..n).collect();
        let masks: Vec<usize> = (1..n).collect();
        let result = sampled_walsh_maximum(&mapping, p, s, &masks, 1.0);
        assert!(result.aborted);
        assert_eq!(result.masks_evaluated, 1);
        assert!(result.lower_bound > 1.0);
    }
}
