//! Re-exports of commonly used types and traits for convenient glob importing.
//!
//! ```rust
//! use ann_search_core::prelude::*;
//! ```

pub use crate::errors::AnnSearchErrors;
#[cfg(feature = "serialise")]
pub use crate::serialise::IndexIo;
pub use crate::utils::dist::*;
pub use crate::utils::e_means::{EMeansBatchLaw, EMeansParams, KMeansAlgorithm};
pub use crate::utils::graph_utils::ThreadLocalSearchState;
pub use crate::utils::heap_structs::*;
pub use crate::utils::input::AnnMatrix;
pub use crate::utils::k_means_utils::{KMeansInit, KMeansTrainingParams, LloydPath, SoarRule};
pub use crate::utils::matrix_to_flat;
pub use crate::utils::nndescent_utils::{KnnGraph, KNN_GRAPH_EMPTY};
pub use crate::utils::parallelism::StripedLocks;
pub use crate::utils::staging::StagedFiles;
pub use crate::utils::traits::AnnSearchFloat;
pub use crate::utils::verbosity::{parse_annsearch_verbosity, Verbosity};
pub use crate::utils::{compute_norm_row, DimensionValidation, FlattenData};

///////////
// Types //
///////////

/// Results type for large approximate nearest neighbour searches. The distances
/// are options here.
pub type KnnOptionResult<T> = Result<(Vec<Vec<usize>>, Option<Vec<Vec<T>>>), AnnSearchErrors>;

/// Results type for large approximate nearest neighbour searches.
pub type KnnResult<T> = Result<(Vec<Vec<usize>>, Vec<Vec<T>>), AnnSearchErrors>;

/// Per-query results before they are packed into a [`KnnOptionResult`].
///
/// One `(indices, distances)` pair per query, in query order.
pub type KnnBatchResult<T> = Result<Vec<(Vec<usize>, Vec<T>)>, AnnSearchErrors>;
