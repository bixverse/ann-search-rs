//! Public `build_*` / `query_*` wrappers for the MLX indices.

use ann_search_core::query::*;
use ann_search_core::utils::check_n_samples;
use ann_search_core::utils::verbosity::QueryProgress;

use crate::ivf_mlx::*;
use crate::nndescent_index_mlx::NNDescentIndexMlx;
use crate::nndescent_mlx::KnnGraphMlx;
use crate::pipnn_mlx::PipnnIndexMlx;
use crate::prelude::*;
use crate::{cagra_mlx::*, exhaustive_mlx::*};
use ann_search_cpu::pipnn::*;

////////////////////
// Exhaustive MLX //
////////////////////

/// Build an exhaustive index on MLX (experimental, Apple Silicon, f32 only)
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[f32], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhattan" is
///   not supported.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised `ExhaustiveIndexMlx`, database resident on the device
pub fn build_exhaustive_index_mlx(
    mat: impl AnnMatrix<f32>,
    dist_metric: &str,
    verbosity: Verbosity,
) -> Result<ExhaustiveIndexMlx, AnnSearchErrors> {
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    let index = ExhaustiveIndexMlx::new(mat.into_row_major(), metric, verbosity)?;
    crate::clear_cache()?;
    Ok(index)
}

/// Query the exhaustive MLX index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[f32], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The exhaustive MLX index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_index_mlx(
    query_mat: impl AnnMatrix<f32>,
    index: &ExhaustiveIndexMlx,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<f32> {
    let (indices, distances) = index.query_batch(query_mat.into_row_major(), k, verbosity)?;
    Ok((indices, return_dist.then_some(distances)))
}

/// Query the exhaustive MLX index against itself (full kNN graph)
///
/// ### Params
///
/// * `index` - The exhaustive MLX index
/// * `k` - Number of neighbours to return, self included
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_index_mlx_self(
    index: &ExhaustiveIndexMlx,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<f32> {
    index.generate_knn(k, return_dist, verbosity)
}

//////////////////////
// CAGRA search MLX //
//////////////////////

/// Query a CAGRA navigational graph on MLX (experimental, Apple Silicon, f32
/// only)
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[f32], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The MLX searcher holding vectors and graph
/// * `k` - Number of neighbours
/// * `query_params` - Optional beam search parameters; `None` scales the beam
///   to `k`
/// * `entry_points` - Optional `[n_queries * n_entry]` entry node ids; `None`
///   uses the medoid plus random nodes
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_cagra_index_mlx(
    query_mat: impl AnnMatrix<f32>,
    index: &CagraSearchMlx,
    k: usize,
    query_params: Option<CagraMlxSearchParams>,
    entry_points: Option<&[u32]>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<f32> {
    let (queries_flat, n_queries, _) = query_mat.into_row_major();
    let progress = QueryProgress::new("CAGRA-MLX index", n_queries, false, verbosity);
    let (indices, distances) =
        index.search(&queries_flat, n_queries, k, query_params, entry_points, 42)?;
    progress.finish();
    Ok((indices, return_dist.then_some(distances)))
}

/// Self-query a CAGRA navigational graph on MLX (full kNN graph)
///
/// ### Params
///
/// * `index` - The MLX searcher holding vectors and graph
/// * `k` - Number of neighbours, self included
/// * `query_params` - Optional beam search parameters
/// * `entry_points` - Optional `[n * n_entry]` entry node ids, see
///   [`crate::cagra_mlx::self_entry_points`]; `None` derives them from
///   the navigational graph
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_cagra_index_mlx_self(
    index: &CagraSearchMlx,
    k: usize,
    query_params: Option<CagraMlxSearchParams>,
    entry_points: Option<&[u32]>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<f32> {
    let progress = QueryProgress::new("CAGRA-MLX index", index.n, true, verbosity);
    let (indices, distances) = index.self_search(k, query_params, entry_points, 42)?;
    progress.finish();
    Ok((indices, return_dist.then_some(distances)))
}

/////////////
// IVF MLX //
/////////////

/// Build an IVF index on MLX (experimental, Apple Silicon, f32 only)
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[f32], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Number of clusters (defaults to √n)
/// * `k_means_params` - Optional k-means parameters. Takes the CPU
///   [KMeansTrainingParams], since the GPU struct needs the `gpu` feature:
///   `iters`, `init` and `balanced` are honoured, `path` is ignored, and
///   every iteration runs (no early stop).
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhattan" is
///   not supported.
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised `IvfIndexMlx`
pub fn build_ivf_index_mlx(
    mat: impl AnnMatrix<f32>,
    nlist: Option<usize>,
    k_means_params: Option<KMeansTrainingParams>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<IvfIndexMlx, AnnSearchErrors> {
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    let index = IvfIndexMlx::build(
        mat.into_row_major(),
        metric,
        nlist,
        k_means_params,
        seed,
        verbosity,
    )?;
    // The k-means transients sit in MLX's buffer cache once dropped.
    crate::clear_cache()?;
    Ok(index)
}

/// Query an IVF MLX index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[f32], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `nprobe` - Clusters to search (defaults to √nlist)
/// * `nquery` - Queries per device tile
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_ivf_index_mlx(
    query_mat: impl AnnMatrix<f32>,
    index: &IvfIndexMlx,
    k: usize,
    nprobe: Option<usize>,
    nquery: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<f32> {
    let (indices, distances) =
        index.query_batch(query_mat.into_row_major(), k, nprobe, nquery, verbosity)?;
    Ok((indices, return_dist.then_some(distances)))
}

/// Query an IVF MLX index against itself (full kNN graph)
///
/// ### Params
///
/// * `index` - Reference to built index
/// * `k` - Number of neighbours, self included
/// * `nprobe` - Clusters to search (defaults to √nlist)
/// * `nquery` - Queries per device tile
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_ivf_index_mlx_self(
    index: &IvfIndexMlx,
    k: usize,
    nprobe: Option<usize>,
    nquery: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<f32> {
    index.generate_knn(k, nprobe, nquery, return_dist, verbosity)
}

///////////////////
// NNDescent MLX //
///////////////////

/// Build a raw kNN graph with NN-Descent on MLX (experimental, Apple Silicon,
/// f32 only). Counterpart of `build_knn_graph_gpu`, minus the device.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[f32], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric string
/// * `k` - Neighbours per node (default 30)
/// * `build_k` - Internal NNDescent working degree (default 1.5*k)
/// * `max_iters` - Maximum NNDescent iterations (default 15)
/// * `n_trees` - Forest size for init (default auto)
/// * `delta` - Convergence threshold (default 0.001)
/// * `rho` - Local-join sampling rate (default 1.0, meaning no sampling)
/// * `refine_knn` - 2-hop refinement sweeps after main loop (default 0)
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Populated [`KnnGraphMlx`].
#[allow(clippy::too_many_arguments)]
pub fn build_knn_graph_mlx(
    mat: impl AnnMatrix<f32>,
    dist_metric: &str,
    k: Option<usize>,
    build_k: Option<usize>,
    max_iters: Option<usize>,
    n_trees: Option<usize>,
    delta: Option<f32>,
    rho: Option<f32>,
    refine_knn: Option<usize>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<KnnGraphMlx, AnnSearchErrors> {
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_NND)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    let graph = crate::nndescent_mlx::build_knn_graph_mlx(
        mat.into_row_major(),
        metric,
        k,
        build_k,
        max_iters,
        n_trees,
        delta,
        rho,
        refine_knn,
        seed,
        verbosity,
    )?;
    crate::clear_cache()?;
    Ok(graph)
}

/// Build a raw kNN graph with NN-Descent on MLX in batches (experimental,
/// Apple Silicon, f32 only). Counterpart of `build_clustered_knn_graph_gpu`.
///
/// Partitions with k-means on a subsample and splits any oversized cluster
/// with a sub-k-means on its members. Every point joins its nearest cluster
/// and, while that cluster has room, its second nearest. NN-Descent then runs
/// one cluster at a time and the subgraphs merge into a global graph. Falls
/// through to [`build_knn_graph_mlx`] when the cluster count resolves to 1,
/// which the planner returns when the dataset fits one buffer.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[f32], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric string
/// * `k` - Neighbours per node (default 30)
/// * `build_k` - Internal NNDescent working degree (default 1.5*k)
/// * `max_iters` - Maximum NNDescent iterations per cluster (default 15)
/// * `n_trees` - Forest size for init; sized per cluster when `None`
/// * `delta` - Convergence threshold (default 0.001)
/// * `rho` - Local-join sampling rate (default 1.0, meaning no sampling)
/// * `refine_knn` - 2-hop refinement sweeps per cluster (default 0)
/// * `cluster_params` - Optional
///   [`crate::clustered_nndescent_mlx::ClusteredBuildParamsMlx`]; `None`
///   plans the cluster count from the device's largest buffer. A
///   caller-supplied `n_clusters` is not checked against the device: the
///   caller guarantees its clusters fit
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Populated [`KnnGraphMlx`].
#[allow(clippy::too_many_arguments)]
pub fn build_clustered_knn_graph_mlx(
    mat: impl AnnMatrix<f32>,
    dist_metric: &str,
    k: Option<usize>,
    build_k: Option<usize>,
    max_iters: Option<usize>,
    n_trees: Option<usize>,
    delta: Option<f32>,
    rho: Option<f32>,
    refine_knn: Option<usize>,
    cluster_params: Option<crate::clustered_nndescent_mlx::ClusteredBuildParamsMlx>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<KnnGraphMlx, AnnSearchErrors> {
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_NND)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    let graph = crate::clustered_nndescent_mlx::build_clustered_knn_graph_mlx(
        mat.into_row_major(),
        metric,
        k,
        build_k,
        max_iters,
        n_trees,
        delta,
        rho,
        refine_knn,
        cluster_params,
        seed,
        verbosity,
    )?;
    crate::clear_cache()?;
    Ok(graph)
}

/// Build an NN-Descent index on MLX with CAGRA optimisation (experimental,
/// Apple Silicon, f32 only). Counterpart of `build_nndescent_index_gpu`,
/// minus the device and `retain_gpu`: the MLX index always stays resident.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[f32], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhattan" is
///   not supported.
/// * `k` - Final neighbours per node (default 30)
/// * `build_k` - Internal NNDescent degree before CAGRA pruning
///   (default `1.5*k`)
/// * `max_iters` - Maximum NNDescent iterations (default 15)
/// * `n_trees` - Forest size for init (default `5 + n^0.25`, capped at 20)
/// * `delta` - Convergence threshold (default 0.001)
/// * `rho` - Sampling rate (default 1.0, meaning no sampling)
/// * `refine_knn` - 2-hop refinement sweeps after the main loop (default 0)
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised [`NNDescentIndexMlx`]
#[allow(clippy::too_many_arguments)]
pub fn build_nndescent_index_mlx(
    mat: impl AnnMatrix<f32>,
    dist_metric: &str,
    k: Option<usize>,
    build_k: Option<usize>,
    max_iters: Option<usize>,
    n_trees: Option<usize>,
    delta: Option<f32>,
    rho: Option<f32>,
    refine_knn: Option<usize>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<NNDescentIndexMlx, AnnSearchErrors> {
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_NND)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    let index = NNDescentIndexMlx::build(
        mat.into_row_major(),
        metric,
        k,
        build_k,
        max_iters,
        n_trees,
        delta,
        rho,
        refine_knn,
        seed,
        verbosity,
    )?;
    crate::clear_cache()?;
    Ok(index)
}

/// Query an NNDescent MLX index.
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[f32], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `query_params` - Optional beam search parameters
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_nndescent_index_mlx(
    query_mat: impl AnnMatrix<f32>,
    index: &NNDescentIndexMlx,
    k: usize,
    query_params: Option<CagraMlxSearchParams>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<f32> {
    let (queries_flat, n_queries, _) = query_mat.into_row_major();
    let progress = QueryProgress::new("NNDescent-MLX index", n_queries, false, verbosity);
    let (indices, distances) = index.query_batch(&queries_flat, n_queries, query_params, k)?;
    progress.finish();
    Ok((indices, return_dist.then_some(distances)))
}

/// Self-query an NNDescent MLX index (full kNN graph via beam search).
///
/// ### Params
///
/// * `index` - Reference to built index
/// * `k` - Number of neighbours, self included
/// * `query_params` - Optional beam search parameters
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_nndescent_index_mlx_self(
    index: &NNDescentIndexMlx,
    k: usize,
    query_params: Option<CagraMlxSearchParams>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<f32> {
    let progress = QueryProgress::new("NNDescent-MLX index", index.n, true, verbosity);
    let (indices, distances) = index.self_query(k, query_params, 42)?;
    progress.finish();
    Ok((indices, return_dist.then_some(distances)))
}

///////////////
// PiPNN MLX //
///////////////

/// Build a PiPNN index on the CPU and search it on MLX (experimental, Apple
/// Silicon, f32 only)
///
/// ### Params
///
/// * `mat` - Input data as samples x features. See [`AnnMatrix`].
/// * `params` - PiPNN build parameters; `None` for the defaults
/// * `dist_metric` - "euclidean" or "cosine". "manhattan" is not supported.
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised [`PipnnIndexMlx`]
pub fn build_pipnn_index_mlx(
    mat: impl AnnMatrix<f32>,
    params: Option<PipnnParams>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<PipnnIndexMlx, AnnSearchErrors> {
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    let index = PipnnIndexMlx::build(
        mat.into_row_major(),
        metric,
        &params.unwrap_or_default(),
        seed,
        verbosity,
    )?;
    crate::clear_cache()?;
    Ok(index)
}

/// Query a PiPNN MLX index.
///
/// ### Params
///
/// * `query_mat` - Queries as samples x features. See [`AnnMatrix`].
/// * `index` - Reference to the built index
/// * `k` - Number of neighbours
/// * `query_params` - Optional beam search parameters
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_pipnn_index_mlx(
    query_mat: impl AnnMatrix<f32>,
    index: &PipnnIndexMlx,
    k: usize,
    query_params: Option<CagraMlxSearchParams>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<f32> {
    let (queries_flat, n_queries, _) = query_mat.into_row_major();
    let progress = QueryProgress::new("PiPNN-MLX index", n_queries, false, verbosity);
    let (indices, distances) = index.query_batch(&queries_flat, n_queries, k, query_params)?;
    progress.finish();
    Ok((indices, return_dist.then_some(distances)))
}

/// Self-query a PiPNN MLX index (full kNN graph via beam search).
///
/// ### Params
///
/// * `index` - Reference to the built index
/// * `k` - Number of neighbours, self included
/// * `query_params` - Optional beam search parameters
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_pipnn_index_mlx_self(
    index: &PipnnIndexMlx,
    k: usize,
    query_params: Option<CagraMlxSearchParams>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<f32> {
    let progress = QueryProgress::new("PiPNN-MLX index", index.n, true, verbosity);
    let (indices, distances) = index.self_query(k, query_params, 42)?;
    progress.finish();
    Ok((indices, return_dist.then_some(distances)))
}
