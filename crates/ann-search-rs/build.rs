//! Forwards whether the MLX backend was compiled in.
//!
//! `ann-search-mlx` reports `DEP_ANN_SEARCH_MLX_AVAILABLE=1` when it found
//! mlx-c. This crate turns that into `cfg(mlx_available)` for itself and
//! re-emits it under its own `links = "mlxc"` as `DEP_MLXC_AVAILABLE=1`, the
//! name dependants' build scripts have always read.

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_ANN_SEARCH_MLX_AVAILABLE");
    println!("cargo::rustc-check-cfg=cfg(mlx_available)");
    if std::env::var_os("DEP_ANN_SEARCH_MLX_AVAILABLE").is_some() {
        println!("cargo:rustc-cfg=mlx_available");
        println!("cargo:available=1");
    }
}
