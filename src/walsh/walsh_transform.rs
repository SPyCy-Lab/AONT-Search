//! Exact reference Walsh transform for maps F: GF(p)^s -> GF(p)^s,
//! where p is an odd prime.
//!
//! Flat mapping convention: mapping[x] is the base-p encoded output F(x),
//! where x is also a base-p encoded vector of length s (most significant
//! coordinate first).
//!
//! This is a correctness-oriented O(N^3) reference verifier, N = p^s.
//! It does not use an FFT. For large N, use an optimized implementation.

use std::f64::consts::TAU;
use std::ops::{Add, AddAssign};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re.mul_add(self.re, self.im * self.im)
    }

    #[inline]
    pub fn norm(self) -> f64 {
        self.norm_sqr().sqrt()
    }

    #[inline]
    pub fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }
}

impl Add for Complex64 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self { re: self.re + rhs.re, im: self.im + rhs.im }
    }
}

impl AddAssign for Complex64 {
    fn add_assign(&mut self, rhs: Self) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

#[derive(Debug, Clone)]
pub struct WalshMaximum {
    pub magnitude: f64,
    pub magnitude_squared: f64,
    pub input_mask: Vec<usize>,
    pub output_mask: Vec<usize>,
    pub coefficient: Complex64,
    pub coefficients_checked: u128,
}

fn is_prime(p: usize) -> bool {
    if p < 2 { return false; }
    if p % 2 == 0 { return p == 2; }
    let mut d = 3usize;
    while d <= p / d {
        if p % d == 0 { return false; }
        d += 2;
    }
    true
}

fn space_size(p: usize, s: usize) -> usize {
    assert!(is_prime(p) && p != 2, "p must be an odd prime");
    assert!(s > 0, "s must be positive");
    p.checked_pow(s as u32).expect("p^s exceeds usize")
}

/// Decode a base-p index into s field coordinates (most significant first).
pub fn decode_vector(mut index: usize, p: usize, s: usize) -> Vec<usize> {
    let mut result = vec![0; s];
    for digit in result.iter_mut().rev() {
        *digit = index % p;
        index /= p;
    }
    assert_eq!(index, 0, "index does not fit in s base-p digits");
    result
}

/// Encode a field vector in base p (most significant coordinate first).
pub fn encode_vector(vector: &[usize], p: usize) -> usize {
    assert!(p > 1);
    vector.iter().fold(0usize, |index, &digit| {
        assert!(digit < p, "field symbol outside 0..p");
        index.checked_mul(p).and_then(|n| n.checked_add(digit))
            .expect("encoded vector exceeds usize")
    })
}

fn validate_mapping(mapping: &[usize], p: usize, s: usize) -> usize {
    let n = space_size(p, s);
    assert_eq!(mapping.len(), n, "mapping must contain p^s outputs");
    assert!(mapping.iter().all(|&y| y < n), "mapping output outside GF(p)^s");
    n
}

/// Precompute vectors and the p-th roots of unity.
struct WalshContext {
    p: usize,
    s: usize,
    n: usize,
    vectors: Vec<Vec<usize>>,
    roots: Vec<Complex64>,
}

impl WalshContext {
    fn new(p: usize, s: usize) -> Self {
        let n = space_size(p, s);
        let vectors = (0..n).map(|i| decode_vector(i, p, s)).collect();
        let roots = (0..p).map(|k| {
            let theta = TAU * (k as f64) / (p as f64);
            Complex64 { re: theta.cos(), im: theta.sin() }
        }).collect();
        Self { p, s, n, vectors, roots }
    }

    /// Dot product reduced modulo p. u128 avoids intermediate usize overflow.
    #[inline]
    fn dot_mod(&self, a: &[usize], x: &[usize]) -> usize {
        let modulus = self.p as u128;
        let mut sum = 0u128;
        for i in 0..self.s {
            sum = (sum + (a[i] as u128 * x[i] as u128) % modulus) % modulus;
        }
        sum as usize
    }

    fn coefficient(&self, mapping: &[usize], a: &[usize], b: &[usize]) -> Complex64 {
        let mut result = Complex64::default();
        for (x_index, x) in self.vectors.iter().enumerate() {
            let bx = self.dot_mod(b, &self.vectors[mapping[x_index]]);
            let ax = self.dot_mod(a, x);
            let exponent = (bx + self.p - ax) % self.p;
            result += self.roots[exponent];
        }
        result
    }
}

/// Calculate W_F(a,b) directly from the defining character sum.
///
/// The masks a and b each contain s integers in 0..p. The output mask b
/// may be zero here (the maximum routine excludes it).
pub fn walsh_coefficient(
    mapping: &[usize],
    p: usize,
    s: usize,
    a: &[usize],
    b: &[usize],
) -> Complex64 {
    let n = validate_mapping(mapping, p, s);
    assert_eq!(a.len(), s, "input mask has wrong length");
    assert_eq!(b.len(), s, "output mask has wrong length");
    assert!(a.iter().chain(b.iter()).all(|&v| v < p), "mask symbol outside GF(p)");
    let ctx = WalshContext::new(p, s);
    debug_assert_eq!(ctx.n, n);
    ctx.coefficient(mapping, a, b)
}

/// Exhaustively calculate max_{a, b != 0} |W_F(a,b)|.
///
/// Runtime O(N^3 * s), memory O(N * s + p), N=p^s.
/// The floating-point result is numerically approximate, even though
/// all masks are exhaustively enumerated.
pub fn maximum_walsh_magnitude(
    mapping: &[usize],
    p: usize,
    s: usize,
) -> WalshMaximum {
    let n = validate_mapping(mapping, p, s);
    let ctx = WalshContext::new(p, s);
    let mut best_squared = -1.0f64;
    let mut best_a = 0usize;
    let mut best_b = 1usize;
    let mut best_coefficient = Complex64::default();

    for b_index in 1..n { // encoded zero vector is index 0
        let b = &ctx.vectors[b_index];
        for a_index in 0..n {
            let a = &ctx.vectors[a_index];
            let coefficient = ctx.coefficient(mapping, a, b);
            let squared = coefficient.norm_sqr();
            if squared > best_squared {
                best_squared = squared;
                best_a = a_index;
                best_b = b_index;
                best_coefficient = coefficient;
            }
        }
    }

    WalshMaximum {
        magnitude: best_squared.sqrt(),
        magnitude_squared: best_squared,
        input_mask: ctx.vectors[best_a].clone(),
        output_mask: ctx.vectors[best_b].clone(),
        coefficient: best_coefficient,
        coefficients_checked: (n as u128 - 1) * n as u128,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f64, b: f64, tol: f64) {
        assert!((a - b).abs() <= tol, "{a} differs from {b} by more than {tol}");
    }

    fn identity(p: usize, s: usize) -> Vec<usize> {
        (0..space_size(p, s)).collect()
    }

    fn neg_mask(mask: &[usize], p: usize) -> Vec<usize> {
        mask.iter().map(|&x| (p - x) % p).collect()
    }

    #[test]
    fn base_p_roundtrip() {
        for p in [3, 5, 11] {
            for s in 1..=3 {
                for i in 0..space_size(p, s) {
                    assert_eq!(encode_vector(&decode_vector(i, p, s), p), i);
                }
            }
        }
    }

    #[test]
    fn identity_maximum_equals_domain_size() {
        for (p, s) in [(3, 1), (3, 2), (5, 1), (5, 2)] {
            let n = space_size(p, s);
            let result = maximum_walsh_magnitude(&identity(p, s), p, s);
            close(result.magnitude, n as f64, 1e-8);
            assert_eq!(result.input_mask, result.output_mask);
            assert_eq!(result.coefficients_checked, ((n - 1) * n) as u128);
        }
    }

    #[test]
    fn identity_spectrum_is_orthogonal() {
        let p = 3;
        let s = 2;
        let mapping = identity(p, s);
        let n = space_size(p, s);
        for b_index in 1..n {
            let b = decode_vector(b_index, p, s);
            for a_index in 0..n {
                let a = decode_vector(a_index, p, s);
                let w = walsh_coefficient(&mapping, p, s, &a, &b);
                close(w.norm(), if a == b { n as f64 } else { 0.0 }, 1e-8);
            }
        }
    }

    #[test]
    fn conjugate_symmetry() {
        let p = 5;
        let s = 2;
        let n = space_size(p, s);
        // A nonlinear permutation: F(x0,x1) = (x0, x1 + x0^2).
        let mapping: Vec<usize> = (0..n).map(|index| {
            let x = decode_vector(index, p, s);
            encode_vector(&[x[0], (x[1] + x[0] * x[0]) % p], p)
        }).collect();
        let a = [2, 4];
        let b = [1, 3];
        let w = walsh_coefficient(&mapping, p, s, &a, &b);
        let w_neg = walsh_coefficient(&mapping, p, s, &neg_mask(&a, p), &neg_mask(&b, p));
        close(w.re, w_neg.re, 1e-9);
        close(w.im, -w_neg.im, 1e-9);
    }

    #[test]
    fn parseval_for_nonlinear_permutation() {
        let p = 3;
        let s = 2;
        let n = space_size(p, s);
        let mapping: Vec<usize> = (0..n).map(|index| {
            let x = decode_vector(index, p, s);
            encode_vector(&[x[0], (x[1] + x[0] * x[0]) % p], p)
        }).collect();
        for b_index in 1..n {
            let b = decode_vector(b_index, p, s);
            let energy: f64 = (0..n).map(|a_index| {
                let a = decode_vector(a_index, p, s);
                walsh_coefficient(&mapping, p, s, &a, &b).norm_sqr()
            }).sum();
            close(energy, (n * n) as f64, 1e-8);
        }
    }

    #[test]
    fn zero_output_mask_has_only_dc_coefficient() {
        let p = 3;
        let s = 2;
        let mapping = identity(p, s);
        let zero = [0, 0];
        close(walsh_coefficient(&mapping, p, s, &zero, &zero).norm(), 9.0, 1e-9);
        close(walsh_coefficient(&mapping, p, s, &[1, 0], &zero).norm(), 0.0, 1e-9);
    }
}
