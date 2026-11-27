//! Export one randomized AONT mapping for the standalone Metal verifier.
//! Usage: cargo run --release --bin walsh_export_mapping -- 47 4 12345 mapping.bin
use aont_search::walsh::experiment as common;
use rand::{rngs::StdRng, SeedableRng};
use std::{env, fs::File, io::{BufWriter, Write}};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args:Vec<_>=env::args().collect();
    if args.len()!=5 {eprintln!("Usage: walsh_export_mapping <p> <s> <seed> <file.bin>"); std::process::exit(2);}
    let p:usize=args[1].parse()?; let s:usize=args[2].parse()?; let seed:u64=args[3].parse()?;
    let n=common::validate(p,s);
    assert!(n<=u32::MAX as usize,"Mapping exceeds UInt32 encoding");
    let m=common::cauchy(p,s);
    let mut rng=StdRng::seed_from_u64(seed);
    let input=common::permutations(p,s,&mut rng);
    let output=common::permutations(p,s,&mut rng);
    let map=common::mapping(p,s,&m,&input,&output);
    let mut file=BufWriter::new(File::create(&args[4])?);
    for &v in &map {file.write_all(&(v as u32).to_le_bytes())?;}
    file.flush()?;
    println!("Exported GF({p})^{s} N={n} seed={seed} to {}",args[4]);
    Ok(())
}
