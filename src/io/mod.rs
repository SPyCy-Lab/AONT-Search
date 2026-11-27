//! Reading and writing AONT mappings and result files.
pub mod mapping_io;

use std::path::Path;

/// Directory that default (scratch) output files are written to.
pub const OUTPUT_DIR: &str = "output";

/// Create the parent directory of `path` if it does not exist yet.
pub fn ensure_parent_dir(path: impl AsRef<Path>) -> std::io::Result<()> {
    match path.as_ref().parent() {
        Some(dir) if !dir.as_os_str().is_empty() => std::fs::create_dir_all(dir),
        _ => Ok(()),
    }
}
