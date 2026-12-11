//! Optimised vector searches in Rust originally designed for single cell
//! applications, but now as additionally GPU-accelerated, quantised (with
//! binary indices) vector searches leveraging Rust's performance under the
//! hood.
//!
//! This is the meta crate. It re-exports the workspace crates under one roof,
//! with their module paths kept (`cpu`, `quantised`, `binary`, `gpu`, `mlx`,
//! `utils`, `synthetic`) and every `build_*` / `query_*` wrapper at the root.
//! To pull in less, depend on a sub-crate directly:
//!
//! - `ann-search-simd`: the SIMD distance kernels, `wide` and `num-traits` only.
//! - `ann-search-core`: traits, errors, k-means, GEMM, heaps, query drivers.
//! - `ann-search-cpu`, `ann-search-quantised`, `ann-search-gpu`,
//!   `ann-search-mlx`: the index families.
//! - `ann-search-synthetic`: the dataset generators.
//!
//! ## Feature flags
#![doc = document_features::document_features!()]
#![warn(missing_docs)]

#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

/// Version of this crate.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

pub mod prelude;

pub use ann_search_core::{errors, utils};
pub use ann_search_core::{parse_annsearch_verbosity, Verbosity};
pub use ann_search_cpu as cpu;
pub use ann_search_cpu::api::*;

#[cfg(feature = "quantised")]
pub use ann_search_quantised as quantised;
#[cfg(feature = "quantised")]
pub use ann_search_quantised::api::*;
#[cfg(feature = "quantised")]
pub use ann_search_quantised::binary;
#[cfg(feature = "quantised")]
pub use ann_search_quantised::{parse_store_encoding, StoreEncoding};

#[cfg(feature = "gpu")]
pub use ann_search_gpu as gpu;
#[cfg(feature = "gpu")]
pub use ann_search_gpu::api::*;

#[cfg(feature = "mlx")]
pub use ann_search_mlx as mlx;
#[cfg(all(feature = "mlx", mlx_available))]
pub use ann_search_mlx::api::*;

/// Whether the MLX backend was compiled in: the `mlx` feature is on and mlx-c
/// was found at build time.
#[cfg(feature = "mlx")]
pub use ann_search_mlx::MLX_AVAILABLE;
/// Whether the MLX backend was compiled in: the `mlx` feature is on and mlx-c
/// was found at build time.
#[cfg(not(feature = "mlx"))]
pub const MLX_AVAILABLE: bool = false;

#[cfg(feature = "synthetic")]
pub use ann_search_synthetic as synthetic;

#[cfg(feature = "serialise")]
pub use ann_search_core::serialise;
#[cfg(feature = "serialise")]
pub use ann_search_core::serialise::{load_index, save_index};

#[cfg(all(test, feature = "serialise", feature = "quantised"))]
mod serialise_tests;
