//! Shared foundation of `ann-search-rs`: numeric traits, errors, input
//! conversion, verbosity, heaps, GEMM, k-means and e-means, the graph and
//! tree helpers the index families build on, and the parallel query drivers.
//! The SIMD distance kernels live in `ann-search-simd` and are re-exported as
//! [`utils::dist`].
#![doc = document_features::document_features!()]
#![allow(clippy::needless_range_loop)]
#![warn(missing_docs)]

pub mod errors;
pub mod prelude;
pub mod query;
pub mod utils;

#[cfg(feature = "serialise")]
pub mod serialise;

pub use crate::utils::verbosity::{parse_annsearch_verbosity, Verbosity};
