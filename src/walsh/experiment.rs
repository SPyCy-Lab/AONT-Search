//! Integer-labelled AONT construction for the Walsh tools.
//!
//! Symbols are the integers 0..p with arithmetic mod p, exactly as in the GPU
//! Walsh programs (kernels/) that produced results/best_permutations/low_walsh.txt.
//! NOTE: `crate::field::ArkPrimeField` labels symbols differently (symbol k is
//! g^(k-1) for a generator g), so the same permutation lists describe a
//! different function in the Delta tools than here.
use crate::walsh::walsh_transform::{decode_vector, encode_vector};
use rand::{rngs::StdRng, seq::SliceRandom};

pub fn prime(p: usize) -> bool {
    if p < 3 || p % 2 == 0 { return false; }
    let mut d = 3;
    while d <= p / d { if p % d == 0 { return false; } d += 2; }
    true
}
pub fn validate(p: usize, s: usize) -> usize {
    assert!(prime(p), "p must be an odd prime");
    assert!(s > 0 && s <= p / 2, "Cauchy construction needs 1 <= s <= p/2");
    p.checked_pow(s as u32).expect("p^s overflows usize")
}
fn inverse(a: usize, p: usize) -> usize {
    (1..p).find(|&v| a * v % p == 1).expect("no inverse")
}
pub fn cauchy(p: usize, s: usize) -> Vec<Vec<usize>> {
    (0..s).map(|i| (0..s).map(|j| inverse((i + p - s - j) % p, p)).collect()).collect()
}
pub fn permutations(p: usize, s: usize, rng: &mut StdRng) -> Vec<Vec<usize>> {
    (0..s).map(|_| { let mut v: Vec<_> = (0..p).collect(); v.shuffle(rng); v }).collect()
}
pub fn mapping(p: usize, s: usize, m: &[Vec<usize>], input: &[Vec<usize>], output: &[Vec<usize>]) -> Vec<usize> {
    let n = p.pow(s as u32);
    (0..n).map(|x| {
        let digits = decode_vector(x, p, s);
        let t: Vec<_> = (0..s).map(|i| input[i][digits[i]]).collect();
        let y: Vec<_> = (0..s).map(|j| {
            let sum = (0..s).fold(0usize, |acc, i| (acc + t[i] * m[i][j]) % p);
            output[j][sum]
        }).collect();
        encode_vector(&y, p)
    }).collect()
}
pub fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    let k = values.len() / 2;
    if values.len() % 2 == 0 { (values[k - 1] + values[k]) / 2.0 } else { values[k] }
}
pub fn mean_sd(values: &[f64]) -> (f64, f64) {
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    let sd = if values.len() > 1 {
        (values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (values.len() - 1) as f64).sqrt()
    } else { 0.0 };
    (mean, sd)
}
pub fn masks(p: usize, s: usize, sample_size: usize, rng: &mut StdRng) -> Vec<usize> {
    let n = p.pow(s as u32);
    // Keep only one representative of each pair b,-b.
    let mut reps: Vec<usize> = (1..n).filter(|&b| {
        let mut x = b;
        let mut neg = 0;
        let mut place = 1;
        for _ in 0..s {
            let d = x % p;
            neg += (if d == 0 { 0 } else { p - d }) * place;
            x /= p;
            place *= p;
        }
        b < neg
    }).collect();
    reps.shuffle(rng);
    reps.truncate(sample_size.min(reps.len()));
    reps
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::walsh::walsh_fft::maximum_walsh_magnitude_fft;

    /// Re-verifies the s=4, q=11 entry of results/best_permutations/low_walsh.txt.
    #[test]
    fn reported_walsh_s4_q11() {
        let (q, s) = (11, 4);
        let matrix = cauchy(q, s);
        let input_perms = vec![
            vec![9, 5, 1, 0, 7, 10, 8, 3, 4, 2, 6],
            vec![5, 8, 3, 0, 10, 9, 7, 2, 1, 4, 6],
            vec![0, 9, 7, 2, 10, 1, 8, 3, 5, 4, 6],
            vec![5, 8, 9, 4, 1, 7, 2, 0, 10, 3, 6],
        ];
        let output_perms = vec![
            vec![5, 3, 0, 1, 6, 2, 8, 10, 4, 9, 7],
            vec![4, 7, 8, 5, 0, 6, 2, 1, 9, 3, 10],
            vec![9, 2, 4, 3, 8, 5, 1, 7, 6, 10, 0],
            vec![1, 7, 8, 9, 10, 2, 0, 5, 3, 6, 4],
        ];
        let map = mapping(q, s, &matrix, &input_perms, &output_perms);
        let w = maximum_walsh_magnitude_fft(&map, q, s).magnitude;
        println!("max |W| = {w}");
        assert_eq!(w.floor(), 813.0, "reported value is 813, got {w}");
    }
}
