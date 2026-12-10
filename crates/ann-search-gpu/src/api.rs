//! Public `build_*` / `query_*` wrappers for the wgpu indices.

use cubecl::Device;

use ann_search_core::query::*;
use ann_search_core::utils::check_n_samples;
use ann_search_core::utils::nndescent_utils::ApplySortedUpdates;
use ann_search_core::utils::verbosity::QueryProgress;

use crate::prelude::*;
use crate::{exhaustive_gpu::*, ivf_gpu::*, pipnn_gpu::PipnnIndexGpu};
use ann_search_cpu::{nndescent::*, nsg::*, pipnn::*};

/////////
// GPU //
/////////

////////////////////
// Exhaustive GPU //
////////////////////

/// Build an exhaustive GPU index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `device` - The GPU device to use
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised `ExhaustiveIndexGpu`
pub fn build_exhaustive_index_gpu<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    device: Device,
    verbosity: Verbosity,
) -> Result<ExhaustiveIndexGpu<T>, AnnSearchErrors>
where
    T: CubeclFloat + AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    ExhaustiveIndexGpu::new(mat, metric, device, verbosity)
}

/// Query the exhaustive GPU index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The exhaustive GPU index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_index_gpu<T>(
    query_mat: impl AnnMatrix<T>,
    index: &ExhaustiveIndexGpu<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: CubeclFloat + AnnSearchFloat,
{
    let (indices, distances) = index.query_batch(query_mat, k, verbosity)?;

    if return_dist {
        Ok((indices, Some(distances)))
    } else {
        Ok((indices, None))
    }
}

/// Query the exhaustive GPU index itself
///
/// This function will generate a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The exhaustive GPU index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_index_gpu_self<T>(
    index: &ExhaustiveIndexGpu<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: CubeclFloat + AnnSearchFloat,
{
    let res = index.generate_knn(k, return_dist, verbosity)?;

    Ok(res)
}

//////////////
// IVF GPU //
//////////////

/// Build an IVF index with batched GPU acceleration
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Number of clusters (defaults to √n)
/// * `k_means_params` - Optional k-means training parameters, see
///   [`crate::k_means_gpu::KMeansGpuParams`]. If not provided, will
///   default to sensible defaults. Note this takes the GPU parameter struct,
///   not the CPU [KMeansTrainingParams]: both halves of the partitioning run on
///   device.
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
/// * `device` - GPU device
pub fn build_ivf_index_gpu<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    k_means_params: Option<crate::k_means_gpu::KMeansGpuParams>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
    device: Device,
) -> Result<IvfIndexGpu<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + CubeclFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    IvfIndexGpu::build(mat, metric, nlist, k_means_params, seed, verbosity, device)
}

/// Query an IVF GPU index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `nprobe` - Clusters to search (defaults to √nlist)
/// * `nquery` - Number of queries to load into the GPU.
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_ivf_index_gpu<T>(
    query_mat: impl AnnMatrix<T>,
    index: &IvfIndexGpu<T>,
    k: usize,
    nprobe: Option<usize>,
    nquery: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + CubeclFloat,
{
    let (indices, distances) = index.query_batch(query_mat, k, nprobe, nquery, verbosity)?;

    if return_dist {
        Ok((indices, Some(distances)))
    } else {
        Ok((indices, None))
    }
}

/// Query an IVF GPU index itself
///
/// This function will generate a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `nprobe` - Clusters to search (defaults to √nlist)
/// * `nquery` - Number of queries to load into the GPU.
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_ivf_index_gpu_self<T>(
    index: &IvfIndexGpu<T>,
    k: usize,
    nprobe: Option<usize>,
    nquery: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + CubeclFloat,
{
    index.generate_knn(k, nprobe, nquery, return_dist, verbosity)
}

///////////////////
// NNDescent GPU //
///////////////////

/// Build an NNDescent index with GPU-accelerated graph construction
/// and CAGRA optimisation.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `k` - Final neighbours per node (default 30)
/// * `build_k` - Internal NNDescent degree before CAGRA pruning
///   (default `1.5*k`)
/// * `max_iters` - Maximum NNDescent iterations (default 15)
/// * `n_trees` - Forest size for GPU init (default `5 + n^0.25`, capped at 20)
/// * `delta` - Convergence threshold (default 0.001)
/// * `rho` - Sampling rate (default 1.0, meaning no sampling)
/// * `refine_knn` - 2-hop refinement sweeps after the main loop (default 0)
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
/// * `retain_gpu` - Keep the vectors device-resident after the build, so a
///   later GPU beam search does not re-upload them
/// * `device` - GPU device
#[allow(clippy::too_many_arguments)]
pub fn build_nndescent_index_gpu<T>(
    mat: impl AnnMatrix<T>,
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
    retain_gpu: bool,
    device: Device,
) -> Result<NNDescentGpu<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + CubeclFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_NND)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    NNDescentGpu::build(
        mat, metric, k, build_k, max_iters, n_trees, delta, rho, refine_knn, seed, verbosity,
        retain_gpu, device,
    )
}

/// Query an NNDescent GPU index.
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `query_params` - Optional GPU beam search parameters. Pass
///   `CagraGpuSearchParams::new(Some(ef), None, None, None, None)` to widen the beam.
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_nndescent_index_gpu<T>(
    query_mat: impl AnnMatrix<T>,
    index: &mut NNDescentGpu<T>,
    k: usize,
    query_params: Option<CagraGpuSearchParams>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + CubeclFloat,
{
    let (queries_flat, n_queries, _) = query_mat.into_row_major();

    let progress = QueryProgress::new("NNDescent-GPU index", n_queries, false, verbosity);
    let (indices, distances) =
        index.query_batch_gpu(&queries_flat, n_queries, query_params, k, 42)?;
    progress.finish();

    if return_dist {
        Ok((indices, Some(distances)))
    } else {
        Ok((indices, None))
    }
}

/// Build a PiPNN index on the CPU and search it on the GPU
///
/// ### Params
///
/// * `mat` - Input data as samples x features. See [`AnnMatrix`].
/// * `params` - PiPNN build parameters; `None` for the defaults
/// * `dist_metric` - "euclidean" or "cosine". "manhattan" is not supported.
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
/// * `device` - The GPU device to use
///
/// ### Returns
///
/// The initialised [`PipnnIndexGpu`]
pub fn build_pipnn_index_gpu<T>(
    mat: impl AnnMatrix<T>,
    params: Option<PipnnParams>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
    device: Device,
) -> Result<PipnnIndexGpu<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + CubeclFloat + ThreadLocalSearchState,
{
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    PipnnIndexGpu::build(
        mat.into_row_major(),
        metric,
        &params.unwrap_or_default(),
        seed,
        device,
        verbosity,
    )
}

/// Query a PiPNN GPU index.
///
/// ### Params
///
/// * `query_mat` - Queries as samples x features. See [`AnnMatrix`].
/// * `index` - Reference to the built index
/// * `k` - Number of neighbours
/// * `query_params` - Optional GPU beam search parameters
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_pipnn_index_gpu<T>(
    query_mat: impl AnnMatrix<T>,
    index: &PipnnIndexGpu<T>,
    k: usize,
    query_params: Option<CagraGpuSearchParams>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + CubeclFloat + ThreadLocalSearchState,
{
    let (queries_flat, n_queries, _) = query_mat.into_row_major();
    let progress = QueryProgress::new("PiPNN-GPU index", n_queries, false, verbosity);
    let (indices, distances) = index.query_batch(&queries_flat, n_queries, k, query_params, 42)?;
    progress.finish();
    Ok((indices, return_dist.then_some(distances)))
}

/// Self-query a PiPNN GPU index (full kNN graph via beam search).
///
/// ### Params
///
/// * `index` - Reference to the built index
/// * `k` - Number of neighbours, self included
/// * `query_params` - Optional GPU beam search parameters
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_pipnn_index_gpu_self<T>(
    index: &PipnnIndexGpu<T>,
    k: usize,
    query_params: Option<CagraGpuSearchParams>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + CubeclFloat + ThreadLocalSearchState,
{
    let progress = QueryProgress::new("PiPNN-GPU index", index.n, true, verbosity);
    let (indices, distances) = index.self_query(k, query_params, 42)?;
    progress.finish();
    Ok((indices, return_dist.then_some(distances)))
}

/// Extract the internal kNN graph from an NNDescent GPU index.
///
/// No search is performed -- this simply reshapes the graph that
/// was already built during construction.
///
/// ### Params
///
/// * `index` - Reference to built index
/// * `k` - Truncate each row to this **total** length, self-edge included when
///   `include_self` is set. `None` keeps the build-time `k`.
/// * `include_self` - Prepend `(i, 0)` to row `i`. Every `query_*_self` in the
///   crate and any exhaustive ground truth count a point as its own nearest
///   neighbour, but a kNN graph stores no such edge. Set this to compare
///   like for like; leave it unset for true neighbours only.
/// * `return_dist` - Return distances
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn extract_nndescent_knn_gpu<T>(
    index: &NNDescentGpu<T>,
    k: Option<usize>,
    include_self: bool,
    return_dist: bool,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + CubeclFloat,
{
    Ok(index.extract_knn(k, include_self, return_dist))
}

/// Extract the kNN graph from a raw GPU kNN handoff.
///
/// [`build_knn_graph_gpu`] and [`build_clustered_knn_graph_gpu`] return a
/// [`KnnGraphGpu`] with no query functions, since their job is to feed a
/// downstream index like NSG. This is the way out for a caller who wanted
/// plain kNN output from that cheaper path.
///
/// ### Params
///
/// * `graph` - The kNN graph handoff
/// * `k` - Truncate each row to this **total** length, self-edge included when
///   `include_self` is set. `None` keeps the build-time `k`.
/// * `include_self` - Prepend `(i, 0)` to row `i`. Every `query_*_self` in the
///   crate and any exhaustive ground truth count a point as its own nearest
///   neighbour, but a kNN graph stores no such edge. Set this to compare
///   like for like; leave it unset for true neighbours only.
/// * `return_dist` - Return distances
///
/// ### Returns
///
/// Tuple of (indices, optional distances), sorted by distance ascending.
pub fn extract_knn_graph_gpu<T>(
    graph: &KnnGraphGpu<T>,
    k: Option<usize>,
    include_self: bool,
    return_dist: bool,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    Ok(graph.extract_knn(k, include_self, return_dist))
}

/// Self-query the NNDescent GPU index via GPU beam search.
///
/// Searches the CAGRA navigational graph for every vector in the index,
/// producing a full kNN graph. Results differ from `extract_nndescent_knn_gpu`
/// which returns the raw NNDescent graph without beam search refinement.
///
/// ### Params
///
/// * `index` - Mutable reference to built index
/// * `k` - Number of neighbours
/// * `query_params` - Optional GPU beam search parameters
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_nndescent_index_gpu_self<T>(
    index: &mut NNDescentGpu<T>,
    k: usize,
    query_params: Option<CagraGpuSearchParams>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + CubeclFloat,
{
    let progress = QueryProgress::new("NNDescent-GPU index", index.n, true, verbosity);
    let (indices, distances) = index.self_query_gpu(k, query_params, 42)?;
    progress.finish();

    if return_dist {
        Ok((indices, Some(distances)))
    } else {
        Ok((indices, None))
    }
}

/// Build a raw kNN graph on the GPU without CAGRA optimisation or query
/// support. Slim counterpart to [`build_nndescent_index_gpu`] aimed at
/// NSG feeders and raw-kNN consumers.
///
/// The whole dataset is uploaded as one tensor and held for the build, so it
/// is bounded by the device's per-binding limit. Use
/// [`build_clustered_knn_graph_gpu`] for datasets past that ceiling.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric string
/// * `k` - Neighbours per node (default 30)
/// * `build_k` - Internal NNDescent working degree (default 1.5*k)
/// * `max_iters` - Maximum NNDescent iterations (default 15)
/// * `n_trees` - Forest size for GPU init (default auto)
/// * `delta` - Convergence threshold (default 0.001)
/// * `rho` - Local-join sampling rate (default 1.0, meaning no sampling)
/// * `refine_knn` - 2-hop refinement sweeps after main loop (default 0)
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
/// * `device` - CubeCL runtime device
///
/// ### Returns
///
/// Populated [`KnnGraphGpu`].
#[allow(clippy::too_many_arguments)]
pub fn build_knn_graph_gpu<T>(
    mat: impl AnnMatrix<T>,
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
    device: Device,
) -> Result<KnnGraphGpu<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + CubeclFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_NND)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    crate::nndescent_gpu::build_knn_graph_gpu::<T>(
        mat, metric, k, build_k, max_iters, n_trees, delta, rho, refine_knn, seed, verbosity,
        device,
    )
}

/// Build a raw kNN graph on the GPU in batches.
///
/// Batched counterpart to [`build_knn_graph_gpu`], for datasets whose working
/// set does not fit a single GPU binding. Partitions with k-means on a
/// subsample and splits any oversized cluster with a sub-k-means on its
/// members. Every point joins its nearest cluster and, while
/// that cluster has room, its second nearest. NN-Descent then runs one cluster
/// at a time and the subgraphs merge into a global graph. Only one cluster is
/// device-resident at a time.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric string
/// * `k` - Neighbours per node (default 30)
/// * `build_k` - Internal NNDescent working degree (default 1.5*k)
/// * `max_iters` - Maximum NNDescent iterations per cluster (default 15)
/// * `n_trees` - Forest size for GPU init; sized per cluster when `None`
/// * `delta` - Convergence threshold (default 0.001)
/// * `rho` - Local-join sampling rate (default 1.0, meaning no sampling)
/// * `refine_knn` - 2-hop refinement sweeps per cluster (default 0)
/// * `cluster_params` - Optional [`crate::clustered_nndescent_gpu::ClusteredBuildParams`];
///   `None` plans the cluster count from the device limits. A caller-supplied
///   `n_clusters` is not checked against the device: the caller guarantees its
///   clusters fit
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
/// * `device` - CubeCL runtime device
///
/// ### Returns
///
/// Populated [`KnnGraphGpu`], identical in shape to
/// the unbatched path.
///
/// ### Note
///
/// This trades speed for reach. NN-Descent is roughly `O(n^1.14)`, so `C`
/// clusters with 2x overlap do more total distance work than one graph would,
/// around 2x at `C = 2`. When the cluster count resolves to 1, which the
/// planner returns whenever the dataset already fits, this falls through to
/// [`build_knn_graph_gpu`] rather than paying that for nothing.
#[allow(clippy::too_many_arguments)]
pub fn build_clustered_knn_graph_gpu<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    k: Option<usize>,
    build_k: Option<usize>,
    max_iters: Option<usize>,
    n_trees: Option<usize>,
    delta: Option<f32>,
    rho: Option<f32>,
    refine_knn: Option<usize>,
    cluster_params: Option<crate::clustered_nndescent_gpu::ClusteredBuildParams>,
    seed: usize,
    verbosity: Verbosity,
    device: Device,
) -> Result<KnnGraphGpu<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + CubeclFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_NND)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    crate::clustered_nndescent_gpu::build_clustered_knn_graph_gpu::<T>(
        mat,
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
        device,
    )
}

/// Build a kNN graph with NN-Descent on the GPU and return only the graph.
///
/// Matrix in, graph out. Goes through [`build_clustered_knn_graph_gpu`], so a
/// dataset past the device's per-binding limit is built in batches and one
/// that fits takes the unbatched path. Nothing but the graph is
/// returned.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric string
/// * `params` - Optional [`crate::nndescent_gpu::NNDescentGpuKnnParams`];
///   `None` uses the defaults
/// * `cluster_params` - Optional
///   [`crate::clustered_nndescent_gpu::ClusteredBuildParams`]; `None`
///   plans the cluster count from the device limits
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
/// * `device` - CubeCL runtime device
///
/// ### Returns
///
/// The flat [`KnnGraph`], rows sorted by distance ascending.
///
/// ### Note
///
/// The GPU graph is not reproducible run to run, even with a fixed seed.
pub fn build_knn_graph_nndescent_gpu<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    params: Option<crate::nndescent_gpu::NNDescentGpuKnnParams>,
    cluster_params: Option<crate::clustered_nndescent_gpu::ClusteredBuildParams>,
    seed: usize,
    verbosity: Verbosity,
    device: Device,
) -> Result<KnnGraph<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + CubeclFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_NND)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    let p = params.unwrap_or_default();

    let KnnGraphGpu {
        n, k, knn_graph, ..
    } = crate::clustered_nndescent_gpu::build_clustered_knn_graph_gpu::<T>(
        mat.into_row_major(),
        metric,
        Some(p.k),
        p.build_k,
        p.max_iters,
        p.n_trees,
        p.delta,
        p.rho,
        p.refine_knn,
        cluster_params,
        seed,
        verbosity,
        device,
    )?;

    Ok(KnnGraph::from_rows(
        &knn_graph,
        n,
        k,
        p.include_self,
        p.return_dist,
    ))
}

/// Build an NSG index from a slim GPU-built kNN graph.
///
/// For callers that used [`build_knn_graph_gpu`] or
/// [`build_clustered_knn_graph_gpu`] instead of the full CAGRA-optimised
/// [`build_nndescent_index_gpu`]. Cheaper end-to-end: no CAGRA kernels and
/// no second graph copy in memory.
///
/// ### Params
///
/// * `knn_gpu` - Reference to a pre-built [`KnnGraphGpu`]
/// * `r` - Maximum out-degree of the NSG graph
/// * `l_build` - Beam width for the per-node candidate search
/// * `c` - Cap on the candidate-set size before MRNG pruning
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
pub fn build_nsg_from_gpu_knn<T>(
    knn_gpu: &KnnGraphGpu<T>,
    r: usize,
    l_build: usize,
    c: usize,
    seed: usize,
    verbosity: Verbosity,
) -> Result<NsgIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
    NsgIndex<T>: NsgState<T>,
    NNDescent<T>: ApplySortedUpdates<T> + NNDescentQuery<T>,
{
    let params = NsgBuildParams::new(r, l_build, c, knn_gpu.k);
    knn_gpu.build_nsg(params, seed, verbosity)
}

/// Build an NSG index from a matrix, with the kNN graph built on the GPU.
///
/// Matrix in, NSG out. The kNN graph goes through
/// [`build_clustered_knn_graph_gpu`], so a dataset past the device's
/// per-binding limit is built in batches. The vectors move from the
/// kNN handoff into the NSG rather than being copied, and the kNN graph is
/// dropped once the NSG is built. To sweep NSG parameters over one kNN graph,
/// build it once and use [`build_nsg_from_gpu_knn`] instead.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `r` - Maximum out-degree of the NSG graph
/// * `l_build` - Beam width for the per-node candidate search on the input
///   kNN graph
/// * `c` - Cap on the candidate-set size before MRNG pruning
/// * `dist_metric` - Distance metric string
/// * `knn_params` - Optional [`crate::nndescent_gpu::NNDescentGpuKnnParams`]
///   for the kNN graph; `k` is the input degree. `include_self` and
///   `return_dist` are ignored. `None` uses the defaults.
/// * `cluster_params` - Optional
///   [`crate::clustered_nndescent_gpu::ClusteredBuildParams`]; `None`
///   plans the cluster count from the device limits
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
/// * `device` - CubeCL runtime device
///
/// ### Returns
///
/// The built [`NsgIndex`] on success.
///
/// ### Note
///
/// The GPU kNN graph is not reproducible run to run, so neither is the NSG.
#[allow(clippy::too_many_arguments)]
pub fn build_nsg_index_gpu<T>(
    mat: impl AnnMatrix<T>,
    r: usize,
    l_build: usize,
    c: usize,
    dist_metric: &str,
    knn_params: Option<crate::nndescent_gpu::NNDescentGpuKnnParams>,
    cluster_params: Option<crate::clustered_nndescent_gpu::ClusteredBuildParams>,
    seed: usize,
    verbosity: Verbosity,
    device: Device,
) -> Result<NsgIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + CubeclFloat,
    NsgIndex<T>: NsgState<T>,
    NNDescent<T>: ApplySortedUpdates<T> + NNDescentQuery<T>,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_NND)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    let p = knn_params.unwrap_or_default();

    let KnnGraphGpu {
        vectors_flat,
        dim,
        n,
        k,
        norms,
        metric,
        knn_graph,
        ..
    } = crate::clustered_nndescent_gpu::build_clustered_knn_graph_gpu::<T>(
        mat,
        metric,
        Some(p.k),
        p.build_k,
        p.max_iters,
        p.n_trees,
        p.delta,
        p.rho,
        p.refine_knn,
        cluster_params,
        seed,
        verbosity,
        device,
    )?;

    let params = NsgBuildParams::new(r, l_build, c, k);
    NsgIndex::build_from_knn(
        vectors_flat,
        n,
        dim,
        norms,
        metric,
        &knn_graph,
        k,
        params,
        seed,
        verbosity,
    )
}
