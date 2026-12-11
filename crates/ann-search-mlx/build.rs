//! Links mlx-c.
//!
//! The MLX code compiles only when `libmlxc.dylib` is found: then this emits
//! `cfg(mlx_available)` and the `links` metadata
//! `DEP_ANN_SEARCH_MLX_AVAILABLE=1`, which `ann-search-rs` forwards to its
//! dependants as `DEP_MLXC_AVAILABLE`. Without the library it warns and the crate
//! builds empty.

use std::path::PathBuf;

/// Prefix searched when `MLX_C_PREFIX` is unset; where Homebrew puts the
/// `mlx-c` bottle on Apple Silicon.
const DEFAULT_MLX_C_PREFIX: &str = "/opt/homebrew";

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-env-changed=MLX_C_PREFIX");
    println!("cargo::rustc-check-cfg=cfg(mlx_available)");
    // MLX is Apple only: elsewhere the crate builds empty without a warning.
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }
    let prefix = PathBuf::from(
        std::env::var("MLX_C_PREFIX").unwrap_or_else(|_| DEFAULT_MLX_C_PREFIX.to_string()),
    );
    let lib_dir = prefix.join("lib");
    if !lib_dir.join("libmlxc.dylib").exists() {
        println!(
            "cargo:warning=ann-search-mlx is enabled but {} has no libmlxc.dylib, so the MLX \
             backend is NOT compiled and only the wgpu/cubecl path is available. Install it with \
             `brew install mlx-c`, or point MLX_C_PREFIX at an install prefix.",
            lib_dir.display()
        );
        return;
    }

    // Homebrew dylibs carry absolute install names, so no rpath is needed.
    println!("cargo:rustc-link-search=native={}", lib_dir.display());
    println!("cargo:rustc-link-lib=dylib=mlxc");
    println!("cargo:rustc-cfg=mlx_available");
    println!("cargo:available=1");
}
