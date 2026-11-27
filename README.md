# AONT Search

Rust research code for **All-Or-Nothing Transforms (AONTs)** over finite fields. It:

- enumerates small AONTs exhaustively (branch and bound),
- searches for AONTs with low **differential uniformity** (Δ) and low **maximum Walsh magnitude**,
- verifies those values exactly on CPU, Apple Metal or NVIDIA CUDA,
- runs statistical experiments over random candidates.

Candidates have the form `F(x) = π₂(π₁(x) · M)`, where `M` is an invertible matrix built from a Cauchy matrix, so `x ↦ xM` is a linear AONT (the worked examples use `M⁻¹`), and `π₁`, `π₂` apply an independent permutation of `GF(q)` to each coordinate.

## Contents

- [Where to look](#where-to-look)
- [Repository layout](#repository-layout)
- [Building](#building)
- [1. Branch-and-bound enumeration](#1-branch-and-bound-enumeration)
- [2. Randomized search and exact Δ / Walsh verification](#2-randomized-search-and-exact-δ--walsh-verification)
- [3. Δ statistics](#3-δ-statistics)
- [4. Walsh statistics and search](#4-walsh-statistics-and-search)
- [5. Worked examples](#5-worked-examples)
- [Results](#results)
- [Reproducing a reported value](#reproducing-a-reported-value)

## Where to look

| I want to… | Go to |
|---|---|
| See the best permutations found | [`results/best_permutations/`](results/best_permutations) |
| See the statistics behind the paper's tables | [`results/delta_statistics/`](results/delta_statistics), [`results/walsh_statistics/`](results/walsh_statistics) |
| Check Δ and Walsh values by hand on small examples | [`results/worked_examples.txt`](results/worked_examples.txt) |
| Re-verify a reported Δ or Walsh value | [Reproducing a reported value](#reproducing-a-reported-value) |
| Read the core algorithms | [`src/search/`](src/search), [`src/verify/`](src/verify), [`src/walsh/`](src/walsh) |

## Repository layout

```
src/
  main.rs            Entry point for enumeration, randomized search and exact Δ / Walsh verification (edit, then run)
  lib.rs             Library root
  config.rs          Branch-and-bound settings
  field.rs           Finite-field arithmetic, GF(4), Cauchy matrices
  types.rs           Shared type aliases
  search/            Branch and bound (bnb, search), time estimation, sampled randomized search
  analysis/          Differential uniformity, linearity, Hamming utilities, equivalence checks
  verify/            Exact Δ verifiers: serial CPU, Metal (macOS), CUDA (Linux); search-result checks
  walsh/             Reference Walsh transform, FFT version, sampled search, experiment helpers
  io/                Reading and writing mapping files
  bin/               Stand-alone experiment programs (see below)
kernels/
  metal/             Metal Δ shader (used by src/verify) and the stand-alone Walsh program
  cuda/              CUDA Δ kernel (linked by src/verify) and the stand-alone Walsh program
results/             Curated results (committed)
output/              Default location for new run output (git-ignored, created on demand)
```

### Programs

| Program | Platform | Purpose |
|---|---|---|
| `aont-search` (`src/main.rs`) | any; Metal option on macOS | Enumeration, randomized Δ search, exact Δ and Walsh verification |
| `delta_statistics` | macOS (Metal) | Exact Δ over 100 random candidates |
| `delta_statistics_cuda` | Linux (CUDA) | Same as above on an NVIDIA GPU |
| `aont_worked_examples` | any | Writes the fully worked small examples |
| `walsh_export_mapping` | any | Writes one random candidate as a binary mapping file |
| `kernels/metal/walsh_metal.swift` | macOS | Walsh statistics and search on the GPU |
| `kernels/cuda/walsh_cuda.cu` | Linux | Walsh statistics and search on the GPU |

## Building

Requires Rust with **edition 2024** support. Dependencies: `ark-ff`, `rand`, `rayon`, `rustfft`, and `metal` (macOS only).

```bash
cargo build --release --bin aont-search
```

```bash
cargo test --release --lib
```

Build programs one at a time with `--bin`. Running `cargo build` for all targets on macOS fails on `delta_statistics_cuda`, which only builds on Linux.

**CUDA:** `Cargo.toml` does not compile or link `kernels/cuda/cuda_flat_verifier.cu`. On Linux you must build that file with `nvcc` and link it yourself before `delta_statistics_cuda` will link.

## 1. Branch-and-bound enumeration

Edit the **BRANCH AND BOUND SEARCH TO ENUMERATE AONTS** section of [`src/main.rs`](src/main.rs):

```rust
// Field: GF(3). Change modulus, generator, type and q together.
#[derive(MontConfig)]
#[modulus = "3"]
#[generator = "2"]
pub struct F3Config;
pub type F3 = Fp64<MontBackend<F3Config, 1>>;
let field = ArkPrimeField::<F3>::new(F3::from(2u64));
let q = 3usize;

let t = 2usize;
let s = 3usize;

let run_bnb = true;
let run_bnb_du_analysis = false; // Δ of each nonlinear AONT found
let run_bnb_equivalence = false; // are nonlinear AONTs coordinate permutations of linear ones?
```

The end of `main.rs` shows `GF(4)` (`Gf4`) and `GF(5)` alternatives.

| `SearchConfig` field | Meaning |
|---|---|
| `fix_zero` | Only enumerate maps with `f(0)=0`, so counts are normalized representatives |
| `first_nonlinear_to_keep` | Nonlinear examples kept in memory; every mapping is still written to file |
| `progress_report_interval` | Branches between progress messages |
| `estimator_samples` | Random paths used to estimate the search-tree size |

```bash
cargo run --release --bin aont-search
```

Output goes to `output/linear.txt` and `output/nonlinear.txt`. If Δ analysis is enabled, it also writes `output/nonlinear_differential_uniformity.txt`.

## 2. Randomized search and exact Δ / Walsh verification

Edit the **RANDOMIZED SEARCH AND EXACT DELTA / WALSH VERIFICATION** section of [`src/main.rs`](src/main.rs). This section has its own field and `s`, separate from section 1. The example uses `GF(11)`, `s = 4`. The Cauchy construction needs **`q ≥ 2s`**.

| Switch | Effect |
|---|---|
| `run_random_search = true` | Screen random candidates using `sampled_rows` rows of the difference table. Writes the best candidates to `output/sampled_s{s}_q{q}.txt`. The sampled value is only a **lower bound** on Δ. |
| `run_exact_verification = true` | Compute the exact Δ of the candidate (`input_perms` / `output_perms`) in section 4 of `main.rs` |
| `use_metal = true` | Run Δ verification on the Metal GPU (macOS; `metal_batch_size`). Otherwise it runs on the CPU (`cpu_progress_interval`). |
| `run_walsh_verification = true` | Compute `max over a and b≠0 of \|W(a,b)\|` for the same candidate. Every mask pair is checked in Float64 on the CPU (FFT over `a`, parallel over `b`). `q` must be an odd prime. |

```bash
cargo run --release --bin aont-search
```

Exact verification gives the true value for that one candidate. It does not prove that no better AONT exists.

The Walsh check costs about `q^(2s)` operations. `(4, 11)` takes under a second, and cases up to roughly `q^s ≈ 10^5` are practical on a CPU. Larger cases, such as `(6, 13)` or `(4, 47)`, need the GPU programs in [section 4](#4-walsh-statistics-and-search).

> **Symbol labels differ between the two checks.** The Δ code (`ArkPrimeField`) gives field element `g^(k−1)` the label `k`, where `g` is the generator. The Walsh code gives the integer `k` the label `k`, as the GPU Walsh programs do. The same permutation lists therefore describe *different* functions in the two checks. Verify `low_delta.txt` entries with the Δ check and `low_walsh.txt` entries with the Walsh check.

## 3. Δ statistics

Each trial draws fresh random `π₁`, `π₂` and computes the **exact** Δ. Every run has `TRIALS = 100`, set at the top of each source file. Arguments are `<q> <s>`.

```bash
cargo run --release --bin delta_statistics -- 11 4        # macOS / Metal, q ∈ {7,11,13,17,23,31,43,257}
```

```bash
cargo run --release --bin delta_statistics_cuda -- 47 4   # Linux / CUDA, adds q = 47
```

Each file records Δ, a maximizing difference pair, the permutations and the time for every trial, followed by the mean, standard deviation, median, min and max. Output goes to `output/delta_statistics/s{s}_q{q}.txt` (with a `_cuda` suffix for CUDA runs) and replaces any file of the same name. Trials use `thread_rng()`, so a rerun produces a different set of trials.

## 4. Walsh statistics and search

The Walsh programs are stand-alone, not part of Cargo. Both accept `(q, s)` ∈ {(11,4), (11,5), (13,4), (13,5), (13,6), (17,4), (31,4), (43,4), (47,4), (257,2)}.

```bash
swiftc -O -framework Metal kernels/metal/walsh_metal.swift -o walsh_metal
```

```bash
./walsh_metal stats --q 11 --s 4 --trials 100 --seed 12345
```

```bash
nvcc -O3 -std=c++17 -arch=sm_120 kernels/cuda/walsh_cuda.cu -o walsh_cuda
```

```bash
./walsh_cuda stats --q 11 --s 4 --trials 100 --seed 12345
```

- `stats` records the maximum Walsh magnitude of each random candidate.
- `search` screens candidates on a sample of output masks (`--sample-masks`), then evaluates the best one on every mask.
- `linear-test` (Metal only) evaluates the unpermuted linear map.
- Options: `--batch`, `--seed`, `--output FILE`, `--best-mapping FILE.bin`, `--progress`, `--verify-winner` (re-checks the winner in Float64 on the CPU).

The GPU computes in Float32. Both programs write their report and best mapping to the current directory unless `--output` / `--best-mapping` are given.

The Rust library has the matching reference implementation (`src/walsh/walsh_transform.rs`), an FFT version (`walsh_fft.rs`, used by `main.rs`) and unit tests. One test re-verifies the reported `(4, 11)` value of 813. `walsh_export_mapping` writes a single random candidate in the same binary format:

```bash
cargo run --release --bin walsh_export_mapping -- 47 4 12345 mapping.bin   # args: p s seed file
```

## 5. Worked examples

`aont_worked_examples` computes Δ and the full Walsh spectrum exhaustively for three small bijections, `GF(5)²`, `GF(7)³` and `GF(8)³`. It then repeats the extremal cases by hand so a reader can check them.

```bash
cargo run --release --bin aont_worked_examples -- all --format full --output results/worked_examples.txt
```

`--format` is `summary` (default), `detailed` or `full`. The output goes to stdout if `--output` is omitted.

## Results

| Path | Contents |
|---|---|
| `results/best_permutations/low_delta.txt` | Lowest-Δ candidate for each `(s, q)`, as `input_perms` / `output_perms` Rust literals ready to paste into `main.rs` |
| `results/best_permutations/low_walsh.txt` | Lowest-maximum-Walsh candidate for each `(s, q)`, in the same format |
| `results/delta_statistics/s{s}_q{q}[_cuda].txt` | Per-trial records and summary for the Δ experiments |
| `results/walsh_statistics/s{s}_q{q}.txt` | Per-trial records and summary for the Walsh experiments |
| `results/worked_examples.txt` | Output of `aont_worked_examples all --format full` |

Best values recorded:

| (s, q) | (4,11) | (5,11) | (4,13) | (5,13) | (6,13) | (4,17) | (4,31) | (4,43) | (4,47) | (2,257) |
|---|---|---|---|---|---|---|---|---|---|---|
| min Δ | 23 | 84 | 27 | 111 | 541 | 33 | 50 | 47 | 53 | 11 |
| min max\|W\| | 813 | 6867 | 1384 | 11839 | 101380 | 2607 | 11352 | 21836 | 27063 | 1139 |

New runs write to `output/` and never overwrite `results/`. To keep a result, copy it into `results/` yourself.

## Reproducing a reported value

Both checks use the candidate in section 4 of the randomized-search part of [`src/main.rs`](src/main.rs). Set the field and `s` (step 1 below), paste the permutations, turn on one check, and run:

```bash
cargo run --release --bin aont-search
```

Set `run_bnb = false` first if you only want the check.

**Δ = 23 for (s = 4, q = 11)**

1. Keep `GF(11)` and `s = 4`.
2. Set `run_random_search = false`, `run_exact_verification = true`, `run_walsh_verification = false`.
3. Use the `(s=4, q=11)` permutations from `results/best_permutations/low_delta.txt`. The example already in `main.rs` is this candidate.
4. Choose `use_metal` (macOS GPU) or the CPU verifier. The reported Δ should be 23.

**max |W| = 813 for (s = 4, q = 11)**

1. Keep `GF(11)` and `s = 4`.
2. Set `run_exact_verification = false` and `run_walsh_verification = true`.
3. Replace `input_perms` / `output_perms` with the `(s=4, q=11)` entry of `results/best_permutations/low_walsh.txt`.
4. The output should be `max |W(a,b)| = 813.343537`, with `a = [0, 5, 6, 0]` and `b = [3, 0, 1, 1]`. The file records this value rounded down to 813.

The same check is automated as a test:

```bash
cargo test --release --lib reported_walsh
```

For other `(s, q)`, change the field and `s` in the same way. Each list needs `s` input and `s` output permutations of `{0, …, q−1}`.

## Citation

If you use this code in academic work, please cite the associated paper when available.
