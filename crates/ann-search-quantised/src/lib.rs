//! This module contains all of the helpers, structures and methods related
//! to quantised indices: bf16, SQ8, ZoomSQ8, PQ and OPQ, and the binary family
//! (bitwise, RaBitQ, SAQ, TurboQuant, quantised graph) in [`binary`].
#![doc = document_features::document_features!()]
#![allow(clippy::needless_range_loop)]
#![warn(missing_docs)]

pub mod binary;
pub mod cell_scaled_quant;
pub mod exhaustive_bf16;
pub mod exhaustive_opq;
pub mod exhaustive_pq;
pub mod exhaustive_sq8;
pub mod hnsw_quantised;
pub mod int_kernels;
pub mod ivf_bf16;
pub mod ivf_opq;
pub mod ivf_pq;
pub mod ivf_sq8;
pub mod ivf_zoom_sq8;
pub mod k_means;
pub(crate) mod pq_search;
pub mod quantisers;
pub mod soar_opq;
pub mod soar_pq;
pub mod sq8u_codec;
#[cfg(test)]
mod test_utils;
pub mod uniform_quant;
mod utils;
pub mod zoom_sq_codec;

pub mod api;
pub mod prelude;

pub use api::*;
pub use binary::vec_store::{parse_store_encoding, StoreEncoding};
