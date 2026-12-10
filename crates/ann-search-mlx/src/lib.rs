//! Experimental MLX backend (Apple Silicon only).
//!
//! Not a cubecl runtime: cubecl has no MLX backend, so each algorithm here is
//! re-expressed in MLX ops through mlx-c. Exists to compare MLX's tuned ops
//! against the cubecl/wgpu kernels in `ann-search-gpu`. f32 only, since MLX has
//! no f64 on the GPU.
//!
//! Without `libmlxc.dylib` (see `build.rs`) the crate compiles empty and
//! [`MLX_AVAILABLE`] is `false`.
#![allow(clippy::needless_range_loop)]
#![warn(missing_docs)]

/// Whether the MLX backend was compiled in, i.e. mlx-c was found at build time.
pub const MLX_AVAILABLE: bool = cfg!(mlx_available);

#[cfg(mlx_available)]
pub mod cagra_mlx;
#[cfg(mlx_available)]
pub mod clustered_nndescent_mlx;
#[cfg(mlx_available)]
pub mod exhaustive_mlx;
#[cfg(mlx_available)]
mod ffi;

#[cfg(mlx_available)]
pub(crate) use ffi::clear_cache;
#[cfg(mlx_available)]
mod forest_mlx;
#[cfg(mlx_available)]
pub mod ivf_mlx;
#[cfg(mlx_available)]
pub mod k_means_mlx;
#[cfg(mlx_available)]
pub mod nndescent_index_mlx;
#[cfg(mlx_available)]
pub mod nndescent_mlx;
#[cfg(mlx_available)]
pub mod pipnn_mlx;

#[cfg(mlx_available)]
pub mod api;
#[cfg(mlx_available)]
pub mod prelude;

#[cfg(mlx_available)]
pub use api::*;
