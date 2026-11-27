//! Parallel multidimensional FFT verifier for maps F: GF(p)^s -> GF(p)^s.
//!
//! Supports odd prime p only. Mapping convention matches `walsh_transform`:
//! `mapping[x]` is the base-p encoded F(x), with the first coordinate most
//! significant. Uses the unnormalized forward FFT, so
//! W(a,b) = sum_x exp(2*pi*i*(b.F(x)-a.x)/p).
//!
//! Exhaustive in the output masks (up to conjugate symmetry), but floating
//! point rather than mathematically exact arithmetic. Complexity O(N^2*s*log p)
//! and O(N) working memory per Rayon worker, where N=p^s.

use crate::walsh::walsh_transform::{decode_vector, Complex64, WalshMaximum};
use rayon::prelude::*;
use rustfft::{num_complex::Complex, Fft, FftPlanner};
use std::{f64::consts::TAU, sync::Arc};

type C = Complex<f64>;

fn is_odd_prime(p: usize) -> bool {
    if p < 3 || p % 2 == 0 { return false; }
    let mut d = 3;
    while d <= p / d {
        if p % d == 0 { return false; }
        d += 2;
    }
    true
}

fn validate(mapping: &[usize], p: usize, s: usize) -> usize {
    assert!(is_odd_prime(p), "p must be an odd prime");
    assert!(s > 0, "s must be positive");
    let n = p.checked_pow(u32::try_from(s).expect("s exceeds u32"))
        .expect("p^s exceeds usize");
    assert_eq!(mapping.len(), n, "mapping must have p^s entries");
    assert!(mapping.iter().all(|&y| y < n), "mapping output out of range");
    n
}

// For odd p, b and -b are distinct and their spectra are conjugate
// after replacing a by -a. Thus only one of each pair is needed.
fn negate_encoded(mut index: usize, p: usize, s: usize) -> usize {
    let mut result = 0;
    let mut place = 1;
    for _ in 0..s {
        let digit = index % p;
        let neg = if digit == 0 { 0 } else { p - digit };
        result += neg * place;
        index /= p;
        if index != 0 { place *= p; }
    }
    result
}

/// Compute the full spectrum W_F(a,b) over every input mask a, for a fixed b.
///
/// The returned vector is indexed by the base-p encoding of a. The output
/// mask b is also supplied as a base-p encoded integer; b=0 is permitted.
/// The FFT is unnormalized and has the sign convention in the module header.
///
/// This convenience API allocates a workspace and plans an FFT each call;
/// use `maximum_walsh_magnitude_fft` for exhaustive parallel verification.
pub fn walsh_spectrum_fft(mapping: &[usize], p: usize, s: usize, b: usize) -> Vec<Complex64> {
    let n = validate(mapping, p, s);
    assert!(b < n, "output mask out of range");
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(p);
    let roots = roots_of_unity(p);
    let mut worker = Worker::new(n, p, s, fft);
    worker.spectrum(mapping, b, &roots);
    worker.data.iter().map(|z| Complex64 { re: z.re, im: z.im }).collect()
}

fn roots_of_unity(p: usize) -> Vec<C> {
    (0..p).map(|k| {
        let angle = TAU * (k as f64) / (p as f64);
        C::new(angle.cos(), angle.sin())
    }).collect()
}

struct Worker {
    p: usize,
    s: usize,
    data: Vec<C>,
    line: Vec<C>,
    fft_scratch: Vec<C>,
    fft: Arc<dyn Fft<f64>>,
    // Coordinates of every possible output, in most-significant-first order.
    // This is local to a worker to avoid repeated base-p decoding of F(x).
    // Instead of O(N*s) storage, the dot product is calculated from digits.
}

impl Worker {
    fn new(n: usize, p: usize, s: usize, fft: Arc<dyn Fft<f64>>) -> Self {
        let scratch_len = fft.get_inplace_scratch_len();
        Self {
            p, s, data: vec![C::new(0.0, 0.0); n],
            line: vec![C::new(0.0, 0.0); p],
            fft_scratch: vec![C::new(0.0, 0.0); scratch_len], fft,
        }
    }

    #[inline]
    fn dot_encoded_mod(&self, mut lhs: usize, mut rhs: usize) -> usize {
        let mut sum = 0usize;
        for _ in 0..self.s {
            let a = lhs % self.p;
            let b = rhs % self.p;
            // Use u128 to avoid overflow when multiplying large field symbols.
            let term = ((a as u128 * b as u128) % self.p as u128) as usize;
            sum = ((sum as u128 + term as u128) % self.p as u128) as usize;
            lhs /= self.p;
            rhs /= self.p;
        }
        sum
    }

    fn spectrum(&mut self, mapping: &[usize], b: usize, roots: &[C]) {
        // g_b(x) = omega^(b.F(x)).
        for (x, &y) in mapping.iter().enumerate() {
            let exponent = self.dot_encoded_mod(b, y);
            self.data[x] = roots[exponent];
        }

        // Tensor product of s length-p forward FFTs. The last coordinate
        // is contiguous; earlier coordinates have progressively larger stride.
        let n = self.data.len();
        let mut stride = 1usize;
        for _ in 0..self.s {
            let block = stride * self.p;
            for block_start in (0..n).step_by(block) {
                for offset in 0..stride {
                    for k in 0..self.p {
                        self.line[k] = self.data[block_start + offset + k * stride];
                    }
                    self.fft.process_with_scratch(&mut self.line, &mut self.fft_scratch);
                    for k in 0..self.p {
                        self.data[block_start + offset + k * stride] = self.line[k];
                    }
                }
            }
            stride = block;
        }
    }
}

#[derive(Clone, Copy)]
struct Best {
    squared: f64,
    a: usize,
    b: usize,
    coefficient: C,
}

impl Best {
    fn empty() -> Self {
        Self { squared: -1.0, a: 0, b: 1, coefficient: C::new(0.0, 0.0) }
    }

    fn merge(self, other: Self) -> Self {
        // Deterministic tie-breaking across threads.
        if other.squared > self.squared ||
            (other.squared == self.squared && (other.b, other.a) < (self.b, self.a)) {
            other
        } else { self }
    }
}

/// Exhaustively compute max_{a, b != 0} |W_F(a,b)| using parallel FFTs.
///
/// `coefficients_checked` reports the logical full count N*(N-1), although
/// conjugate symmetry means only N*(N-1)/2 coefficients are actually computed.
///
/// Uses floating-point FFTs; the result is numerically approximate.
/// The returned masks and coefficient refer to one maximizing pair.
pub fn maximum_walsh_magnitude_fft(mapping: &[usize], p: usize, s: usize) -> WalshMaximum {
    let n = validate(mapping, p, s);
    let roots = roots_of_unity(p);
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(p);

    let best = (1..n)
        .into_par_iter()
        .filter(|&b| b < negate_encoded(b, p, s))
        .map_init(
            || Worker::new(n, p, s, Arc::clone(&fft)),
            |worker, b| {
                worker.spectrum(mapping, b, &roots);
                let mut local = Best::empty();
                for (a, &z) in worker.data.iter().enumerate() {
                    let squared = z.norm_sqr();
                    if squared > local.squared {
                        local = Best { squared, a, b, coefficient: z };
                    }
                }
                local
            },
        )
        .reduce(Best::empty, Best::merge);

    assert!(best.squared >= 0.0, "no nonzero output masks processed");
    WalshMaximum {
        magnitude: best.squared.sqrt(),
        magnitude_squared: best.squared,
        input_mask: decode_vector(best.a, p, s),
        output_mask: decode_vector(best.b, p, s),
        coefficient: Complex64 { re: best.coefficient.re, im: best.coefficient.im },
        coefficients_checked: (n as u128 - 1) * n as u128,
    }
}


/// Evaluate a fixed list of nonzero output masks with reusable FFT workspace.
/// Stops when a completed spectrum exceeds the supplied cutoff.
/// Returns (largest observed squared magnitude, encoded input mask,
/// encoded output mask, number of spectra computed, aborted).
pub fn sampled_walsh_fft_raw(
    mapping: &[usize], p: usize, s: usize, masks: &[usize], cutoff: f64,
) -> (f64, usize, usize, usize, bool) {
    let n = validate(mapping, p, s);
    assert!(!masks.is_empty());
    assert!(masks.iter().all(|&b| b > 0 && b < n));
    assert!(!cutoff.is_nan() && cutoff >= 0.0);
    let roots = roots_of_unity(p);
    let mut planner = FftPlanner::<f64>::new();
    let fft = planner.plan_fft_forward(p);
    let mut worker = Worker::new(n, p, s, fft);
    let mut best_sq = -1.0;
    let mut best_a = 0;
    let mut best_b = masks[0];
    let cutoff_sq = cutoff * cutoff;
    for (i, &b) in masks.iter().enumerate() {
        worker.spectrum(mapping, b, roots.as_slice());
        for (a, z) in worker.data.iter().enumerate() {
            let sq = z.norm_sqr();
            if sq > best_sq {
                best_sq = sq;
                best_a = a;
                best_b = b;
            }
        }
        if best_sq > cutoff_sq {
            return (best_sq, best_a, best_b, i + 1, true);
        }
    }
    (best_sq, best_a, best_b, masks.len(), false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::walsh::walsh_transform::{maximum_walsh_magnitude, walsh_coefficient};

    fn approx(actual: f64, expected: f64, tol: f64) {
        assert!((actual - expected).abs() <= tol,
            "actual={actual}, expected={expected}, tolerance={tol}");
    }

    fn nonlinear_permutation(p: usize, s: usize) -> Vec<usize> {
        let n = p.pow(s as u32);
        (0..n).map(|x| {
            let mut v = decode_vector(x, p, s);
            if s >= 2 { v[1] = (v[1] + v[0] * v[0]) % p; }
            else { v[0] = (v[0] * v[0] * v[0]) % p; }
            crate::walsh::walsh_transform::encode_vector(&v, p)
        }).collect()
    }

    #[test]
    fn negation_is_involution_and_has_no_nonzero_fixed_points() {
        for (p, s) in [(3usize, 3usize), (5, 2), (11, 1)] {
            let n = p.pow(s as u32);
            for b in 0..n {
                let neg = negate_encoded(b, p, s);
                assert_eq!(negate_encoded(neg, p, s), b);
                if b != 0 { assert_ne!(neg, b); }
            }
        }
    }

    #[test]
    fn identity_maximum_matches_reference() {
        for (p, s) in [(3usize, 1usize), (3, 2), (3, 3), (5, 1), (5, 2), (11, 1)] {
            let n = p.pow(s as u32);
            let mapping: Vec<_> = (0..n).collect();
            let fast = maximum_walsh_magnitude_fft(&mapping, p, s);
            approx(fast.magnitude, n as f64, 1e-8);
            assert_eq!(fast.input_mask, fast.output_mask);
            assert_eq!(fast.coefficients_checked, (n as u128 - 1) * n as u128);
        }
    }

    #[test]
    fn every_coefficient_matches_reference() {
        for (p, s) in [(3, 2), (5, 2), (7, 1), (11, 1)] {
            let mapping = nonlinear_permutation(p, s);
            let n = mapping.len();
            for b in 0..n {
                let spectrum = walsh_spectrum_fft(&mapping, p, s, b);
                for (a, &z) in spectrum.iter().enumerate() {
                    let direct = walsh_coefficient(&mapping, p, s,
                        &decode_vector(a, p, s), &decode_vector(b, p, s));
                    approx(z.re, direct.re, 1e-8);
                    approx(z.im, direct.im, 1e-8);
                }
            }
        }
    }

    #[test]
    fn nonlinear_maximum_matches_reference() {
        for (p, s) in [(3, 2), (5, 2), (7, 2), (11, 1)] {
            let mapping = nonlinear_permutation(p, s);
            let fast = maximum_walsh_magnitude_fft(&mapping, p, s);
            let direct = maximum_walsh_magnitude(&mapping, p, s);
            approx(fast.magnitude, direct.magnitude, 1e-8);
        }
    }

    #[test]
    fn parseval_for_each_output_mask() {
        let p = 5;
        let s = 2;
        let mapping = nonlinear_permutation(p, s);
        let n = mapping.len();
        for b in 0..n {
            let spectrum = walsh_spectrum_fft(&mapping, p, s, b);
            let energy: f64 = spectrum.iter().map(|z| z.norm_sqr()).sum();
            approx(energy, (n * n) as f64, 1e-7);
        }
    }
}
