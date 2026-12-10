//! Core prelude plus the wgpu parameter and result types.

pub use ann_search_core::prelude::*;

pub use crate::cagra_gpu_search::CagraGpuSearchParams;
// The GPU builders take their own parameter structs. Without these the prelude
// hands a caller `KMeansTrainingParams` and silently not the GPU one that
// `build_ivf_index_gpu` and the batched kNN build actually want.
pub use crate::clustered_nndescent_gpu::ClusteredBuildParams;
pub use crate::k_means_gpu::KMeansGpuParams;
// `KnnGraphGpu` appears in the signatures of `build_knn_graph_gpu`,
// `build_nsg_from_gpu_knn` and `extract_knn_graph_gpu`.
pub use crate::nndescent_gpu::{KnnGraphGpu, NNDescentGpu, NNDescentGpuKnnParams};
pub use cubecl_utils_rs::CubeclFloat;
