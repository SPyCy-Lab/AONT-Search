//! AONT worked examples: exhaustive differential uniformity and Walsh spectrum
//! for three bijections F(x) = pi_2( pi_1(x) M^-1 ) over GF(q)^s.
//!
//! Output levels:
//!   summary  - results, all differential witnesses, one fully worked mapping
//!   detailed - + field tables, expanded M*M^-1, per-pair AONT checks, per-a / per-b
//!              maxima, DDT row, histogram, Parseval check, per-x Walsh terms
//!   full     - + the complete table of F, a worked mapping for every witness,
//!              M^-1*M expanded, and the complete Walsh spectrum for the maximising b
use std::{
    env,
    f64::consts::PI,
    fs::File,
    io::{self, BufWriter, Write},
};

// ---------------------------------------------------------------- complex numbers
#[derive(Clone, Copy, Default)]
struct C {
    re: f64,
    im: f64,
}
impl C {
    fn add(self, z: C) -> C {
        C { re: self.re + z.re, im: self.im + z.im }
    }
    fn mul(self, z: C) -> C {
        C { re: self.re * z.re - self.im * z.im, im: self.re * z.im + self.im * z.re }
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn norm2(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
}
fn fmt_c(z: C) -> String {
    let clean = |v: f64| if v.abs() < 5e-11 { 0.0 } else { v };
    format!("{:+.10} {:+.10}i", clean(z.re), clean(z.im))
}

// ---------------------------------------------------------------- GF(8) labelling
// Index -> bit pattern (bit2 = x^2, bit1 = x, bit0 = 1). Indices are what the
// code stores; POLY gives the polynomial each index stands for.
const BITS: [usize; 8] = [0, 1, 2, 4, 3, 6, 7, 5];
const POLY: [&str; 8] = ["0", "1", "x", "x^2", "x+1", "x^2+x", "x^2+x+1", "x^2+1"];

#[derive(Clone, Copy, PartialEq, PartialOrd)]
enum Level {
    Summary,
    Detailed,
    Full,
}

// ---------------------------------------------------------------- finite field
struct Field {
    q: usize,
    p: usize,
    add: Vec<Vec<usize>>,
    mul: Vec<Vec<usize>>,
    neg: Vec<usize>,
    inv: Vec<usize>,
    trace: Vec<usize>,
}

impl Field {
    fn new(q: usize) -> Self {
        let p = if q == 8 { 2 } else { q };
        let idx_of_bits = |bits: usize| BITS.iter().position(|&t| t == bits).unwrap();
        let mut add = vec![vec![0; q]; q];
        let mut mul = add.clone();
        for a in 0..q {
            for b in 0..q {
                if q != 8 {
                    add[a][b] = (a + b) % q;
                    mul[a][b] = a * b % q;
                } else {
                    // carry-less product of bit patterns, reduced by x^3+x+1 (0b1011)
                    let (mut u, mut v, mut z) = (BITS[a], BITS[b], 0);
                    while v > 0 {
                        if v & 1 != 0 {
                            z ^= u
                        }
                        v >>= 1;
                        u <<= 1;
                        if u & 8 != 0 {
                            u ^= 0b1011;
                        }
                    }
                    add[a][b] = idx_of_bits(BITS[a] ^ BITS[b]);
                    mul[a][b] = idx_of_bits(z);
                }
            }
        }
        let neg = (0..q).map(|a| (0..q).find(|&b| add[a][b] == 0).unwrap()).collect::<Vec<_>>();
        let inv = (0..q)
            .map(|a| if a == 0 { 0 } else { (1..q).find(|&b| mul[a][b] == 1).unwrap() })
            .collect::<Vec<_>>();
        let trace = (0..q)
            .map(|a| {
                if q != 8 {
                    a
                } else {
                    let z2 = mul[a][a];
                    let z4 = mul[z2][z2];
                    add[add[a][z2]][z4]
                }
            })
            .collect();
        Self { q, p, add, mul, neg, inv, trace }
    }
    fn sub(&self, a: usize, b: usize) -> usize {
        self.add[a][self.neg[b]]
    }
    fn dot(&self, a: &[usize], b: &[usize]) -> usize {
        a.iter().zip(b).fold(0, |z, (&x, &y)| self.add[z][self.mul[x][y]])
    }
    /// row vector a times matrix m
    fn rowmul(&self, a: &[usize], m: &[Vec<usize>]) -> Vec<usize> {
        (0..a.len()).map(|j| self.dot(a, &(0..a.len()).map(|i| m[i][j]).collect::<Vec<_>>())).collect()
    }
    fn matrix_inv(&self, m: &[Vec<usize>]) -> Vec<Vec<usize>> {
        let n = m.len();
        let mut a = (0..n)
            .map(|i| {
                let mut r = m[i].clone();
                r.extend((0..n).map(|j| usize::from(i == j)));
                r
            })
            .collect::<Vec<_>>();
        for k in 0..n {
            let pivot = (k..n).find(|&i| a[i][k] != 0).expect("singular matrix");
            a.swap(k, pivot);
            let factor = self.inv[a[k][k]];
            for j in 0..2 * n {
                a[k][j] = self.mul[factor][a[k][j]];
            }
            for i in 0..n {
                if i != k {
                    let factor = a[i][k];
                    for j in 0..2 * n {
                        a[i][j] = self.sub(a[i][j], self.mul[factor][a[k][j]]);
                    }
                }
            }
        }
        a.into_iter().map(|r| r[n..].to_vec()).collect()
    }
    fn vecadd(&self, a: &[usize], b: &[usize]) -> Vec<usize> {
        a.iter().zip(b).map(|(&x, &y)| self.add[x][y]).collect()
    }
    fn vecsub(&self, a: &[usize], b: &[usize]) -> Vec<usize> {
        a.iter().zip(b).map(|(&x, &y)| self.sub(x, y)).collect()
    }

    // ---- pretty printing
    fn el(&self, a: usize) -> String {
        if self.q == 8 { POLY[a].to_string() } else { a.to_string() }
    }
    /// element wrapped in parentheses if it is a sum (for products like (x+1)*(x^2))
    fn elp(&self, a: usize) -> String {
        let s = self.el(a);
        if s.contains('+') { format!("({})", s) } else { s }
    }
    fn v(&self, v: &[usize]) -> String {
        format!("[{}]", v.iter().map(|&a| self.el(a)).collect::<Vec<_>>().join(", "))
    }
    fn width(&self) -> usize {
        if self.q == 8 { 9 } else { 3 }
    }
    /// "u0*v0 + u1*v1 + ..." for an inner product
    fn dot_terms(&self, u: &[usize], v: &[usize]) -> String {
        u.iter().zip(v).map(|(&a, &b)| format!("{}*{}", self.elp(a), self.elp(b))).collect::<Vec<_>>().join(" + ")
    }
    /// "t0 + t1 + ..." listing the value of each product term
    fn dot_values(&self, u: &[usize], v: &[usize]) -> String {
        u.iter().zip(v).map(|(&a, &b)| self.el(self.mul[a][b])).collect::<Vec<_>>().join(" + ")
    }
}

// ---------------------------------------------------------------- examples
struct Example {
    q: usize,
    m: Vec<Vec<usize>>,
    pin: Vec<usize>,
    pout: Vec<usize>,
    delta: usize,
    walsh: Option<f64>,
}

fn example(id: usize) -> Example {
    match id {
        1 => Example {
            q: 5,
            m: vec![vec![3, 1], vec![2, 3]],
            pin: vec![1, 0, 2, 4, 3],
            pout: vec![4, 2, 3, 0, 1],
            delta: 4,
            walsh: None,
        },
        2 => Example {
            q: 7,
            m: vec![vec![5, 4, 1], vec![2, 5, 4], vec![3, 2, 5]],
            pin: vec![2, 0, 3, 6, 1, 4, 5],
            pout: vec![3, 0, 5, 1, 2, 4, 6],
            delta: 10,
            walsh: None,
        },
        3 => Example {
            q: 8,
            m: vec![vec![7, 1, 3], vec![3, 6, 7], vec![4, 2, 5]],
            pin: vec![0, 4, 7, 2, 1, 3, 5, 6],
            pout: vec![5, 0, 2, 4, 7, 1, 3, 6],
            delta: 12,
            walsh: Some(128.0),
        },
        _ => panic!("example must be 1, 2, or 3"),
    }
}

/// vector -> integer, coordinate 0 is the most significant base-q digit
fn encode(v: &[usize], q: usize) -> usize {
    v.iter().fold(0, |a, &b| a * q + b)
}
fn decode(mut n: usize, q: usize, s: usize) -> Vec<usize> {
    let mut v = vec![0; s];
    for i in (0..s).rev() {
        v[i] = n % q;
        n /= q;
    }
    v
}

fn build(e: &Example, f: &Field, minv: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let s = minv.len();
    let n = e.q.pow(s as u32);
    (0..n)
        .map(|i| {
            let x = decode(i, e.q, s);
            let u = x.iter().map(|&a| e.pin[a]).collect::<Vec<_>>();
            f.rowmul(&u, minv).iter().map(|&a| e.pout[a]).collect()
        })
        .collect()
}

fn is_perm(v: &[usize], q: usize) -> bool {
    let mut t = v.to_vec();
    t.sort_unstable();
    t == (0..q).collect::<Vec<_>>()
}

fn matmul(f: &Field, a: &[Vec<usize>], b: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let n = a.len();
    (0..n).map(|i| (0..n).map(|j| (0..n).fold(0, |z, k| f.add[z][f.mul[a[i][k]][b[k][j]]])).collect()).collect()
}

/// Row j of the difference distribution table: counts[b] = #{x : F(x+a)-F(x) = b}
fn ddt_row(f: &Field, out: &[Vec<usize>], xs: &[Vec<usize>], ai: usize) -> Vec<usize> {
    let mut counts = vec![0usize; out.len()];
    for (xi, x) in xs.iter().enumerate() {
        let xp = f.vecadd(x, &xs[ai]);
        let d = f.vecsub(&out[encode(&xp, f.q)], &out[xi]);
        counts[encode(&d, f.q)] += 1;
    }
    counts
}

/// W(a,b) for every a (indexed by encode(a)), for one fixed b, via a q-ary fast transform.
fn walsh_spectrum(f: &Field, s: usize, out: &[Vec<usize>], b: &[usize], roots: &[C], chars: &[Vec<C>]) -> Vec<C> {
    let q = f.q;
    let n = out.len();
    let mut data = out.iter().map(|y| roots[f.trace[f.dot(b, y)]]).collect::<Vec<_>>();
    let mut stride = 1;
    for _ in 0..s {
        let block = stride * q;
        for start in (0..n).step_by(block) {
            for offset in 0..stride {
                let mut line = vec![C::default(); q];
                for k in 0..q {
                    let mut z = C::default();
                    for j in 0..q {
                        z = z.add(data[start + offset + j * stride].mul(chars[k][j]));
                    }
                    line[k] = z;
                }
                for k in 0..q {
                    data[start + offset + k * stride] = line[k];
                }
            }
        }
        stride *= q;
    }
    data
}

// ---------------------------------------------------------------- printing helpers
fn rule(wr: &mut dyn Write, title: &str) -> io::Result<()> {
    writeln!(wr, "\n{}\n{}\n{}", "-".repeat(78), title, "-".repeat(78))
}
fn status(ok: bool) -> &'static str {
    if ok { "PASS" } else { "FAIL" }
}

fn print_matrix(f: &Field, wr: &mut dyn Write, name: &str, m: &[Vec<usize>]) -> io::Result<()> {
    writeln!(wr, "  {} =", name)?;
    for row in m {
        let cells = row.iter().map(|&a| format!("{:>w$}", f.el(a), w = f.width())).collect::<Vec<_>>().join(" ");
        writeln!(wr, "      [ {} ]", cells)?;
    }
    if f.q == 8 {
        writeln!(wr, "      (as stored indices: {:?})", m)?;
    }
    Ok(())
}

fn print_op_table(f: &Field, wr: &mut dyn Write, sym: &str, t: &[Vec<usize>]) -> io::Result<()> {
    let w = f.width();
    let head = (0..f.q).map(|b| format!("{:>w$}", f.el(b), w = w)).collect::<Vec<_>>().join(" ");
    writeln!(wr, "    {:>w$} | {}", sym, head, w = w)?;
    writeln!(wr, "    {}-+-{}", "-".repeat(w), "-".repeat(head.len()))?;
    for a in 0..f.q {
        let row = (0..f.q).map(|b| format!("{:>w$}", f.el(t[a][b]), w = w)).collect::<Vec<_>>().join(" ");
        writeln!(wr, "    {:>w$} | {}", f.el(a), row, w = w)?;
    }
    Ok(())
}

/// Expand one entry of a matrix product A*B.
fn expand_product_entry(f: &Field, a: &[Vec<usize>], b: &[Vec<usize>], i: usize, j: usize) -> String {
    let n = a.len();
    let terms = (0..n).map(|k| format!("{}*{}", f.elp(a[i][k]), f.elp(b[k][j]))).collect::<Vec<_>>().join(" + ");
    let vals = (0..n).map(|k| f.el(f.mul[a[i][k]][b[k][j]])).collect::<Vec<_>>().join(" + ");
    let total = (0..n).fold(0, |z, k| f.add[z][f.mul[a[i][k]][b[k][j]]]);
    format!("[{}][{}] = {} = {} = {}", i, j, terms, vals, f.el(total))
}

/// Fully worked evaluation of F at one input.
fn worked_mapping(
    e: &Example,
    f: &Field,
    minv: &[Vec<usize>],
    out: &[Vec<usize>],
    x: &[usize],
    label: &str,
    wr: &mut dyn Write,
) -> io::Result<()> {
    let s = x.len();
    let u = x.iter().map(|&v| e.pin[v]).collect::<Vec<_>>();
    let z = f.rowmul(&u, minv);
    let y = z.iter().map(|&v| e.pout[v]).collect::<Vec<_>>();
    writeln!(wr, "    {} = {}   (table index {})", label, f.v(x), encode(x, e.q))?;
    let step1 = (0..s).map(|i| format!("pi_1({})={}", f.el(x[i]), f.el(u[i]))).collect::<Vec<_>>().join(", ");
    writeln!(wr, "      step 1  u = pi_1 coordinatewise: {}  ->  u = {}", step1, f.v(&u))?;
    writeln!(wr, "      step 2  z = u M^-1 (row vector times matrix):")?;
    for j in 0..s {
        let col = (0..s).map(|i| minv[i][j]).collect::<Vec<_>>();
        writeln!(
            wr,
            "              z_{} = {} = {} = {}",
            j,
            f.dot_terms(&u, &col),
            f.dot_values(&u, &col),
            f.el(z[j])
        )?;
    }
    writeln!(wr, "              z = {}", f.v(&z))?;
    let step3 = (0..s).map(|i| format!("pi_2({})={}", f.el(z[i]), f.el(y[i]))).collect::<Vec<_>>().join(", ");
    writeln!(wr, "      step 3  F = pi_2 coordinatewise: {}  ->  F({}) = {}", step3, label, f.v(&y))?;
    assert_eq!(y, out[encode(x, e.q)], "worked mapping disagrees with lookup table");
    Ok(())
}

// ---------------------------------------------------------------- main per-example report
fn run(e: &Example, id: usize, level: Level, wr: &mut dyn Write) -> io::Result<()> {
    let f = Field::new(e.q);
    let q = e.q;
    let s = e.m.len();
    let n = q.pow(s as u32);
    let minv = f.matrix_inv(&e.m);
    let xs = (0..n).map(|i| decode(i, q, s)).collect::<Vec<_>>();

    writeln!(wr, "\n{}", "=".repeat(78))?;
    writeln!(wr, "EXAMPLE {} : F on GF({})^{}   ({} inputs, characteristic p = {})", id, q, s, n, f.p)?;
    writeln!(wr, "{}", "=".repeat(78))?;

    // ------------------------------------------------------------ 1. field
    rule(wr, "1. FIELD ARITHMETIC")?;
    if q == 8 {
        writeln!(wr, "  GF(8) = GF(2)[x]/(x^3+x+1): add = XOR of coefficients, reduce with x^3 = x+1.")?;
        writeln!(wr, "  Trace Tr(z) = z + z^2 + z^4, always 0 or 1. Note -z = z (characteristic 2).")?;
        writeln!(wr, "  The program stores each element as an index 0..7; this is the dictionary:\n")?;
        writeln!(wr, "    index | polynomial | bits x^2 x 1 | z^-1      | z^2       | z^4       | Tr(z)")?;
        for a in 0..q {
            let z2 = f.mul[a][a];
            let z4 = f.mul[z2][z2];
            writeln!(
                wr,
                "    {:>5} | {:<10} | {:>8}     | {:<9} | {:<9} | {:<9} | {}",
                a,
                POLY[a],
                format!("{} {} {}", (BITS[a] >> 2) & 1, (BITS[a] >> 1) & 1, BITS[a] & 1),
                if a == 0 { "-".to_string() } else { f.el(f.inv[a]) },
                f.el(z2),
                f.el(z4),
                f.trace[a]
            )?;
        }
        writeln!(wr, "\n  From here on every GF(8) element is printed as its polynomial.")?;
    } else {
        writeln!(wr, "  GF({q}) = integers mod {q}. Since {q} is prime, Tr is the identity map.")?;
        let negs = (0..q).map(|a| format!("-{}={}", a, f.neg[a])).collect::<Vec<_>>().join("  ");
        let invs = (1..q).map(|a| format!("{}^-1={}", a, f.inv[a])).collect::<Vec<_>>().join("  ");
        writeln!(wr, "    negatives: {}\n    inverses:  {}", negs, invs)?;
    }
    if level >= Level::Detailed {
        writeln!(wr, "\n  Addition table (row + column):")?;
        print_op_table(&f, wr, "+", &f.add)?;
        writeln!(wr, "\n  Multiplication table (row * column):")?;
        print_op_table(&f, wr, "*", &f.mul)?;
    }

    // ------------------------------------------------------------ 2. matrix
    rule(wr, "2. MATRIX M AND ITS INVERSE")?;
    print_matrix(&f, wr, "M", &e.m)?;
    print_matrix(&f, wr, "M^-1", &minv)?;
    let ident = (0..s).map(|i| (0..s).map(|j| usize::from(i == j)).collect::<Vec<_>>()).collect::<Vec<_>>();
    let left = matmul(&f, &e.m, &minv) == ident;
    let right = matmul(&f, &minv, &e.m) == ident;
    if level >= Level::Detailed {
        writeln!(wr, "\n  Check M * M^-1 = I entry by entry:")?;
        for i in 0..s {
            for j in 0..s {
                writeln!(wr, "    {}", expand_product_entry(&f, &e.m, &minv, i, j))?;
            }
        }
    }
    if level >= Level::Full {
        writeln!(wr, "\n  Check M^-1 * M = I entry by entry:")?;
        for i in 0..s {
            for j in 0..s {
                writeln!(wr, "    {}", expand_product_entry(&f, &minv, &e.m, i, j))?;
            }
        }
    }
    writeln!(wr, "\n  M * M^-1 = I : {}    M^-1 * M = I : {}", status(left), status(right))?;
    let matrix_ok = left && right;

    // ------------------------------------------------------------ 3. permutations
    rule(wr, "3. COORDINATEWISE PERMUTATIONS")?;
    writeln!(wr, "  pi_1 is applied to every input coordinate, pi_2 to every output coordinate.\n")?;
    writeln!(wr, "    {:>w$} | {:>w$} | {:>w$}", "a", "pi_1(a)", "pi_2(a)", w = f.width().max(7))?;
    for a in 0..q {
        writeln!(wr, "    {:>w$} | {:>w$} | {:>w$}", f.el(a), f.el(e.pin[a]), f.el(e.pout[a]), w = f.width().max(7))?;
    }
    let permutations_ok = is_perm(&e.pin, q) && is_perm(&e.pout, q);
    writeln!(wr, "\n  Each column hits every field element exactly once: {}", status(permutations_ok))?;

    // ------------------------------------------------------------ 4. forward map
    rule(wr, "4. THE MAP F(x) = pi_2( pi_1(x) M^-1 )")?;
    writeln!(wr, "  Vectors are row vectors. Table index of x = x_0*{q}^{} + ... + x_{}  (base-{q} digits,", s - 1, s - 1)?;
    writeln!(wr, "  coordinate 0 most significant). Example worked in full:")?;
    let out = build(e, &f, &minv);
    let demo = decode(n / 2 + 1, q, s);
    worked_mapping(e, &f, &minv, &out, &demo, "x", wr)?;
    if level >= Level::Full {
        writeln!(wr, "\n  Complete table of F ({} rows):", n)?;
        writeln!(wr, "    {:>4} | {:<30} | {:<30} | {:<30} | {:<30} | idx", "idx", "x", "u = pi_1(x)", "z = u M^-1", "F(x) = pi_2(z)")?;
        for (i, x) in xs.iter().enumerate() {
            let u = x.iter().map(|&v| e.pin[v]).collect::<Vec<_>>();
            let z = f.rowmul(&u, &minv);
            writeln!(
                wr,
                "    {:>4} | {:<30} | {:<30} | {:<30} | {:<30} | {}",
                i,
                f.v(x),
                f.v(&u),
                f.v(&z),
                f.v(&out[i]),
                encode(&out[i], q)
            )?;
        }
    } else {
        writeln!(wr, "\n  (run with --format full to list F at all {} inputs)", n)?;
    }
    let mut hits = vec![0usize; n];
    for y in &out {
        hits[encode(y, q)] += 1;
    }
    let distinct = hits.iter().filter(|&&h| h > 0).count();
    let bijective = distinct == n;
    writeln!(wr, "\n  Bijectivity: {} distinct outputs among {} inputs -> {}", distinct, n, status(bijective))?;

    // ------------------------------------------------------------ 5. AONT
    rule(wr, "5. (1,s,q) ALL-OR-NOTHING CHECK")?;
    writeln!(wr, "  Requirement: for every input coordinate i and every set of s-1 = {} output", s - 1)?;
    writeln!(wr, "  coordinates (all outputs except j), the map x -> (x_i, outputs except j) is a")?;
    writeln!(wr, "  bijection onto GF({q})^{s}, i.e. all {n} keys are distinct. Then knowing any s-1")?;
    writeln!(wr, "  outputs reveals nothing about any single input coordinate.\n")?;
    let mut aont = true;
    for i in 0..s {
        for j in 0..s {
            let mut seen = vec![0usize; n];
            for (xi, x) in xs.iter().enumerate() {
                let mut key = vec![x[i]];
                key.extend((0..s).filter(|&k| k != j).map(|k| out[xi][k]));
                seen[encode(&key, q)] += 1;
            }
            let d = seen.iter().filter(|&&c| c == 1).count();
            let ok = d == n;
            aont &= ok;
            if level >= Level::Detailed {
                let kept = (0..s).filter(|&k| k != j).map(|k| format!("F_{}", k)).collect::<Vec<_>>().join(",");
                writeln!(wr, "    input x_{} with outputs ({}): {}/{} keys occur exactly once -> {}", i, kept, d, n, status(ok))?;
            }
        }
    }
    writeln!(wr, "  All {} (input, omitted output) pairs: {}", s * s, status(aont))?;

    // ------------------------------------------------------------ 6. differential
    rule(wr, "6. DIFFERENTIAL UNIFORMITY")?;
    writeln!(wr, "  Delta(F) = max over a != 0 and all b of  N(a,b) = #{{ x : F(x+a) - F(x) = b }}.")?;
    writeln!(wr, "  Computed exhaustively: {} nonzero a, {} values of b, {} values of x each.", n - 1, n, n)?;
    let mut best = (0usize, 0usize, 0usize);
    let mut hist = vec![0usize; n + 1];
    let mut per_a = Vec::with_capacity(n - 1);
    for ai in 1..n {
        let counts = ddt_row(&f, &out, &xs, ai);
        let mx = *counts.iter().max().unwrap();
        let first_b = counts.iter().position(|&c| c == mx).unwrap();
        let how_many = counts.iter().filter(|&&c| c == mx).count();
        per_a.push((ai, mx, first_b, how_many));
        for (bi, &v) in counts.iter().enumerate() {
            hist[v] += 1;
            if v > best.0 {
                best = (v, ai, bi);
            }
        }
    }
    let (dmax, da, db) = best;
    let a = decode(da, q, s);
    let b = decode(db, q, s);
    writeln!(wr, "\n  RESULT  Delta(F) = {}", dmax)?;
    writeln!(wr, "          first attained at a = {} (idx {}), b = {} (idx {})", f.v(&a), da, f.v(&b), db)?;
    let n_attain = hist[dmax];
    writeln!(wr, "          number of (a,b) pairs with N(a,b) = Delta: {}", n_attain)?;

    if level >= Level::Detailed {
        writeln!(wr, "\n  Distribution of N(a,b) over all {} pairs (a != 0):", (n - 1) * n)?;
        writeln!(wr, "    N(a,b) | number of pairs | pairs * N")?;
        let mut total_pairs = 0;
        let mut total_x = 0;
        for (c, &fr) in hist.iter().enumerate() {
            if fr > 0 {
                writeln!(wr, "    {:>6} | {:>15} | {:>9}", c, fr, c * fr)?;
                total_pairs += fr;
                total_x += c * fr;
            }
        }
        writeln!(
            wr,
            "    totals: {} pairs (expected (q^s-1)q^s = {}) [{}];  sum of N = {} (expected (q^s-1)q^s = {}) [{}]",
            total_pairs,
            (n - 1) * n,
            status(total_pairs == (n - 1) * n),
            total_x,
            (n - 1) * n,
            status(total_x == (n - 1) * n)
        )?;
        assert_eq!(total_pairs, (n - 1) * n);
        assert_eq!(total_x, (n - 1) * n);

        writeln!(wr, "\n  Maximum of each DDT row (one line per nonzero a):")?;
        writeln!(wr, "    {:>4} | {:<30} | max_b N(a,b) | first b attaining           | #b attaining", "idx", "a")?;
        for &(ai, mx, fb, hm) in &per_a {
            let mark = if mx == dmax { "  <-- = Delta" } else { "" };
            writeln!(
                wr,
                "    {:>4} | {:<30} | {:>12} | {:<27} | {:>4}{}",
                ai,
                f.v(&xs[ai]),
                mx,
                f.v(&xs[fb]),
                hm,
                mark
            )?;
        }

        writeln!(wr, "\n  Full DDT row for a = {} (only b with N(a,b) > 0):", f.v(&a))?;
        let row = ddt_row(&f, &out, &xs, da);
        let mut sum = 0;
        for (bi, &c) in row.iter().enumerate() {
            if c > 0 {
                writeln!(wr, "    b = {:<30} (idx {:>4}) : N = {}", f.v(&xs[bi]), bi, c)?;
                sum += c;
            }
        }
        writeln!(wr, "    row sum = {} (must equal q^s = {}) [{}]", sum, n, status(sum == n))?;
    }

    writeln!(wr, "\n  ALL {} solutions x of F(x+a) - F(x) = b  for a = {}, b = {}:", dmax, f.v(&a), f.v(&b))?;
    let mut witnesses = Vec::new();
    for (xi, x) in xs.iter().enumerate() {
        let xp = f.vecadd(x, &a);
        let y = &out[xi];
        let yp = &out[encode(&xp, q)];
        let d = f.vecsub(yp, y);
        if d == b {
            witnesses.push(xi);
            writeln!(wr, "    {:>3}. x = {}", witnesses.len(), f.v(x))?;
            writeln!(wr, "         x+a    = {} + {} = {}", f.v(x), f.v(&a), f.v(&xp))?;
            writeln!(wr, "         F(x)   = {}", f.v(y))?;
            writeln!(wr, "         F(x+a) = {}", f.v(yp))?;
            let coord = (0..s)
                .map(|j| format!("{}-{}={}", f.elp(yp[j]), f.elp(y[j]), f.el(d[j])))
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(wr, "         F(x+a) - F(x): {}  ->  {}", coord, f.v(&d))?;
        }
    }
    writeln!(wr, "  Witness count {} = Delta {} [{}]", witnesses.len(), dmax, status(witnesses.len() == dmax))?;
    assert_eq!(witnesses.len(), dmax);

    let worked: Vec<usize> = if level >= Level::Full { witnesses.clone() } else { vec![witnesses[0]] };
    writeln!(
        wr,
        "\n  Worked evaluation of F for {} (x and x+a computed from scratch):",
        if level >= Level::Full { "every witness" } else { "the first witness" }
    )?;
    for (k, &xi) in worked.iter().enumerate() {
        let x = &xs[xi];
        let xp = f.vecadd(x, &a);
        writeln!(wr, "\n  witness {}:", witnesses.iter().position(|&w| w == xi).unwrap() + 1)?;
        worked_mapping(e, &f, &minv, &out, x, "x", wr)?;
        worked_mapping(e, &f, &minv, &out, &xp, "x+a", wr)?;
        writeln!(wr, "    => F(x+a) - F(x) = {} = b", f.v(&f.vecsub(&out[encode(&xp, q)], &out[xi])))?;
        let _ = k;
    }
    let delta_ref_ok = e.delta == dmax;
    writeln!(wr, "\n  Independent reference value Delta = {} -> {}", e.delta, if delta_ref_ok { "MATCH" } else { "MISMATCH" })?;

    // ------------------------------------------------------------ 7. Walsh
    rule(wr, "7. WALSH SPECTRUM")?;
    writeln!(wr, "  W(a,b) = sum over x of zeta^Tr(<b,F(x)> - <a,x>),  zeta = exp(2*pi*i/{}),", f.p)?;
    writeln!(wr, "  <u,v> = u_0 v_0 + ... + u_{} v_{} in GF({}). Computed for all {} a and all {} nonzero b", s - 1, s - 1, q, n, n - 1)?;
    writeln!(wr, "  with a {}-ary fast transform; the maximum is then recomputed directly term by term.", q)?;
    let roots = (0..f.p)
        .map(|t| {
            let th = 2.0 * PI * t as f64 / f.p as f64;
            C { re: th.cos(), im: th.sin() }
        })
        .collect::<Vec<_>>();
    writeln!(wr, "\n  Powers of zeta:")?;
    for (j, r) in roots.iter().enumerate() {
        writeln!(wr, "    zeta^{} = {}", j, fmt_c(*r))?;
    }
    let chars = (0..q)
        .map(|k| (0..q).map(|j| roots[(f.p - f.trace[f.mul[k][j]]) % f.p]).collect::<Vec<_>>())
        .collect::<Vec<_>>();

    let target = (n * n) as f64; // Parseval: sum_a |W(a,b)|^2 = q^(2s)
    let mut wbest = (0.0f64, 0usize, 0usize);
    let mut per_b = Vec::with_capacity(n - 1);
    let mut parseval_ok = true;
    for bi in 1..n {
        let spec = walsh_spectrum(&f, s, &out, &xs[bi], &roots, &chars);
        let mut mb = (0.0f64, 0usize);
        let mut energy = 0.0;
        for (ai, &z) in spec.iter().enumerate() {
            energy += z.norm2();
            if z.abs() > mb.0 + 1e-8 {
                mb = (z.abs(), ai);
            }
            if z.abs() > wbest.0 + 1e-8 {
                wbest = (z.abs(), ai, bi);
            }
        }
        let ok = (energy - target).abs() < 1e-6 * target;
        parseval_ok &= ok;
        per_b.push((bi, mb.0, mb.1, energy, ok));
    }
    let (wmax, wa_i, wb_i) = wbest;
    let wa = decode(wa_i, q, s);
    let wb = decode(wb_i, q, s);
    writeln!(wr, "\n  RESULT  max |W(a,b)| = {:.10}", wmax)?;
    writeln!(wr, "          first attained at a = {} (idx {}), b = {} (idx {})", f.v(&wa), wa_i, f.v(&wb), wb_i)?;
    writeln!(wr, "          for comparison q^(s/2) = {:.10}", (n as f64).sqrt())?;
    writeln!(
        wr,
        "  Parseval check, for every b != 0: sum_a |W(a,b)|^2 = q^(2s) = {} -> {}",
        n * n,
        status(parseval_ok)
    )?;
    assert!(parseval_ok, "Parseval identity failed");

    if level >= Level::Detailed {
        writeln!(wr, "\n  Maximum over a for each nonzero b:")?;
        writeln!(wr, "    {:>4} | {:<30} | {:>16} | {:<30} | sum_a |W|^2", "idx", "b", "max_a |W(a,b)|", "first a attaining")?;
        for &(bi, mx, ai, en, _) in &per_b {
            let mark = if (mx - wmax).abs() < 1e-6 { "  <-- = max" } else { "" };
            writeln!(wr, "    {:>4} | {:<30} | {:>16.10} | {:<30} | {:.4}{}", bi, f.v(&xs[bi]), mx, f.v(&xs[ai]), en, mark)?;
        }
    }

    // direct recomputation at the maximising (a,b)
    writeln!(wr, "\n  Direct recomputation of W(a,b) at a = {}, b = {}:", f.v(&wa), f.v(&wb))?;
    let mut counts = vec![0usize; f.p];
    let mut rows = Vec::with_capacity(n);
    for (xi, y) in out.iter().enumerate() {
        let x = &xs[xi];
        let by = f.dot(&wb, y);
        let ax = f.dot(&wa, x);
        let z = f.sub(by, ax);
        let t = f.trace[z];
        counts[t] += 1;
        rows.push((xi, by, ax, z, t));
    }
    if level >= Level::Detailed {
        writeln!(wr, "  One line per x: <b,F(x)>, <a,x>, their difference z, and the exponent Tr(z).")?;
        for &(xi, by, ax, z, t) in &rows {
            let x = &xs[xi];
            let y = &out[xi];
            writeln!(wr, "    x = {}  F(x) = {}", f.v(x), f.v(y))?;
            writeln!(wr, "        <b,F(x)> = {} = {} = {}", f.dot_terms(&wb, y), f.dot_values(&wb, y), f.el(by))?;
            writeln!(wr, "        <a,x>    = {} = {} = {}", f.dot_terms(&wa, x), f.dot_values(&wa, x), f.el(ax))?;
            if q == 8 {
                let z2 = f.mul[z][z];
                let z4 = f.mul[z2][z2];
                writeln!(wr, "        z = {} - {} = {}", f.elp(by), f.elp(ax), f.el(z))?;
                writeln!(
                    wr,
                    "        Tr(z) = z + z^2 + z^4 = {} + {} + {} = {}  ->  (-1)^{} = {:+}",
                    f.elp(z),
                    f.elp(z2),
                    f.elp(z4),
                    t,
                    t,
                    if t == 0 { 1 } else { -1 }
                )?;
            } else {
                writeln!(wr, "        z = {} - {} = {} (mod {})  ->  zeta^{}", by, ax, z, q, t)?;
            }
        }
    }
    writeln!(wr, "\n  Number of x giving each exponent:")?;
    for (j, c) in counts.iter().enumerate() {
        writeln!(wr, "    exponent {} : {:>4} terms", j, c)?;
    }
    let count_sum: usize = counts.iter().sum();
    writeln!(wr, "    total = {} (must equal q^s = {}) [{}]", count_sum, n, status(count_sum == n))?;
    assert_eq!(count_sum, n);
    let mut check = C::default();
    for (j, &c) in counts.iter().enumerate() {
        check = check.add(C { re: c as f64 * roots[j].re, im: c as f64 * roots[j].im });
    }
    if f.p == 2 {
        writeln!(wr, "  W(a,b) = (#exponent 0) - (#exponent 1) = {} - {} = {}", counts[0], counts[1], counts[0] as isize - counts[1] as isize)?;
    } else {
        let expr = counts.iter().enumerate().map(|(j, c)| format!("{}*zeta^{}", c, j)).collect::<Vec<_>>().join(" + ");
        writeln!(wr, "  W(a,b) = {}", expr)?;
        let real_terms = counts.iter().enumerate().map(|(j, c)| format!("{}*({:+.6})", c, roots[j].re)).collect::<Vec<_>>().join(" + ");
        let imag_terms = counts.iter().enumerate().map(|(j, c)| format!("{}*({:+.6})", c, roots[j].im)).collect::<Vec<_>>().join(" + ");
        writeln!(wr, "    real part = {}", real_terms)?;
        writeln!(wr, "    imag part = {}", imag_terms)?;
    }
    writeln!(wr, "  W(a,b) = {}", fmt_c(check))?;
    let walsh_ok = (check.abs() - wmax).abs() < 1e-6;
    writeln!(wr, "  |W(a,b)| = {:.10} ; fast-transform maximum = {:.10} [{}]", check.abs(), wmax, status(walsh_ok))?;
    assert!(walsh_ok, "Walsh transform mismatch");

    if level >= Level::Full {
        writeln!(wr, "\n  Complete Walsh spectrum for b = {} (all {} values of a):", f.v(&wb), n)?;
        let spec = walsh_spectrum(&f, s, &out, &wb, &roots, &chars);
        for (ai, &z) in spec.iter().enumerate() {
            let mark = if (z.abs() - wmax).abs() < 1e-6 { "  <-- max" } else { "" };
            writeln!(wr, "    {:>4} a = {:<30} W = {:<34} |W| = {:.10}{}", ai, f.v(&xs[ai]), fmt_c(z), z.abs(), mark)?;
        }
    }
    let walsh_ref = match e.walsh {
        Some(r) => {
            let ok = (r - wmax).abs() < 1e-6;
            writeln!(wr, "\n  Independent reference value |W|max = {} -> {}", r, if ok { "MATCH" } else { "MISMATCH" })?;
            Some(ok)
        }
        None => {
            writeln!(wr, "\n  (no independent reference value for |W|max supplied for this example)")?;
            None
        }
    };

    // ------------------------------------------------------------ summary
    rule(wr, &format!("SUMMARY - EXAMPLE {}", id))?;
    writeln!(wr, "  Delta(F)              = {}   (reference {}: {})", dmax, e.delta, if delta_ref_ok { "MATCH" } else { "MISMATCH" })?;
    writeln!(
        wr,
        "  max |W|               = {:.10}   (reference: {})",
        wmax,
        match walsh_ref {
            Some(true) => "MATCH",
            Some(false) => "MISMATCH",
            None => "none supplied",
        }
    )?;
    writeln!(wr, "  M M^-1 = M^-1 M = I   : {}", status(matrix_ok))?;
    writeln!(wr, "  permutations valid    : {}", status(permutations_ok))?;
    writeln!(wr, "  F bijective           : {}", status(bijective))?;
    writeln!(wr, "  (1,s,q)-AONT          : {}", status(aont))?;
    writeln!(wr, "  Delta witnesses       : {}", status(witnesses.len() == dmax))?;
    writeln!(wr, "  Parseval (every b)    : {}", status(parseval_ok))?;
    writeln!(wr, "  Walsh direct = FFT    : {}", status(walsh_ok))?;

    assert!(matrix_ok && permutations_ok && bijective, "construction verification failed");
    assert!(aont, "AONT property failed");
    assert!(delta_ref_ok, "Delta does not match reference value");
    assert!(walsh_ref != Some(false), "Walsh maximum does not match reference value");
    Ok(())
}

fn preamble(wr: &mut dyn Write, level: &str) -> io::Result<()> {
    writeln!(wr, "AONT WORKED EXAMPLES - differential uniformity and Walsh spectrum (format: {})", level)?;
    writeln!(wr, "Conventions used throughout:")?;
    writeln!(wr, "  * F(x) = pi_2( pi_1(x) M^-1 ) with x a row vector; pi_1, pi_2 act on each coordinate.")?;
    writeln!(wr, "  * Vectors are listed in the order of their table index (base-q digits, coordinate 0 first).")?;
    writeln!(wr, "  * Delta(F) = max_(a!=0, b) #{{x : F(x+a)-F(x) = b}}.")?;
    writeln!(wr, "  * W(a,b) = sum_x zeta^Tr(<b,F(x)> - <a,x>), maximised over all a and b != 0.")?;
    writeln!(wr, "  * Every value is computed exhaustively, then the extremal case is recomputed by hand.")
}

fn main() -> io::Result<()> {
    let args = env::args().collect::<Vec<_>>();
    if args.len() < 2 || args.iter().any(|a| a == "--help" || a == "-h") {
        println!(
            "Usage: aont_worked_examples <1|2|3|all> [--format summary|detailed|full] [--output FILE]\n\
             summary : results, all Delta witnesses, one worked mapping (default)\n\
             detailed: + field tables, matrix checks, per-a/per-b maxima, histogram, per-x Walsh terms\n\
             full    : + complete table of F, every witness worked, complete Walsh spectrum"
        );
        return Ok(());
    }
    let ids = if args[1] == "all" { vec![1, 2, 3] } else { vec![args[1].parse::<usize>().expect("example number")] };
    let mut format = "summary".to_string();
    let mut output = None;
    let mut i = 2;
    while i < args.len() {
        assert!(i + 1 < args.len(), "missing argument value");
        match args[i].as_str() {
            "--format" => format = args[i + 1].clone(),
            "--output" => output = Some(args[i + 1].clone()),
            _ => panic!("unknown argument {}", args[i]),
        }
        i += 2;
    }
    let level = match format.as_str() {
        "summary" => Level::Summary,
        "detailed" => Level::Detailed,
        "full" => Level::Full,
        _ => panic!("--format must be summary, detailed or full"),
    };
    let mut writer: Box<dyn Write> = match output {
        Some(path) => Box::new(BufWriter::new(File::create(path)?)),
        None => Box::new(io::stdout()),
    };
    preamble(&mut writer, &format)?;
    for id in ids {
        run(&example(id), id, level, &mut writer)?;
    }
    writer.flush()
}
