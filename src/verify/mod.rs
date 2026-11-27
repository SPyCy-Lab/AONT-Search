//! Exact differential-uniformity verifiers (CPU, Metal, CUDA).
pub mod cuda_flat_verifier;
#[cfg(target_os = "macos")]
pub mod metal_flat_verifier;
pub mod serial_flat_verifier;
pub mod verify_search_result;
