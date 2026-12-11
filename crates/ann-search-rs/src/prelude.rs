//! Re-exports of commonly used types and traits for convenient glob importing.
//!
//! ```rust
//! use ann_search_rs::prelude::*;
//! ```

pub use ann_search_cpu::prelude::*;

#[cfg(feature = "quantised")]
pub use ann_search_quantised::prelude::*;

#[cfg(feature = "gpu")]
pub use ann_search_gpu::prelude::*;

#[cfg(all(feature = "mlx", mlx_available))]
pub use ann_search_mlx::prelude::*;
