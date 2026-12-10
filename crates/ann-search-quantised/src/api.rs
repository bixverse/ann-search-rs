//! Public `build_*` / `query_*` wrappers for the quantised and binary indices.

use bytemuck::Pod;
use faer_traits::ComplexField;
use std::ops::AddAssign;
use std::path::Path;

use ann_search_core::query::*;
use ann_search_core::utils::check_n_samples;
use ann_search_cpu::vamana::{VamanaIndex, VamanaState};

use crate::binary::rabitq::codec::HnswRaBitQIndex;
use crate::binary::saq::codec::HnswSaqIndex;
use crate::binary::{
    exhaustive_binary::*, exhaustive_rabitq::*, exhaustive_saq::*, exhaustive_tq::*, ivf_binary::*,
    ivf_rabitq::*, ivf_saq::*, ivf_tq::*, qg::*, rabitq::rotator::RotatorKind,
};
use crate::prelude::*;
use crate::{
    exhaustive_bf16::*, exhaustive_opq::*, exhaustive_pq::*, exhaustive_sq8::*,
    hnsw_quantised::index::*, ivf_bf16::*, ivf_opq::*, ivf_pq::*, ivf_sq8::*, ivf_zoom_sq8::*,
    soar_opq::*, soar_pq::*, uniform_quant::UniformQuantParams, zoom_sq_codec::*,
};

///////////////
// Quantised //
///////////////

/////////////////////
// Exhaustive-BF16 //
/////////////////////

/// Build an Exhaustive-BF16 index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `ExhaustiveIndexBf16`.
pub fn build_exhaustive_bf16_index<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    verbosity: Verbosity,
) -> Result<ExhaustiveIndexBf16<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + Bf16Compatible,
{
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    let (vectors_flat, n, dim) = mat.into_row_major();
    check_n_samples(n, MAX_SAMPLES_U32)?;

    ExhaustiveIndexBf16::new((vectors_flat, n, dim), metric, verbosity)
}

/// Helper function to query a given Exhaustive-BF16 index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built Exhaustive-BF16 index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_bf16_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &ExhaustiveIndexBf16<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Bf16Compatible,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("Exhaustive-BF16 index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k)
    })
}

/// Helper function to self query a given Exhaustive-BF16 index
///
/// This function will generate a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `index` - Reference to the built Exhaustive-BF16 index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_bf16_self<T>(
    index: &ExhaustiveIndexBf16<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Bf16Compatible,
{
    Ok(index.generate_knn(k, return_dist, verbosity))
}

////////////////////
// Exhaustive-SQ8 //
////////////////////

/// Build an Exhaustive-SQ8 index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `quant_params` - Optional calibration settings, see
///   [`UniformQuantParams`]. Defaults trim 0.1% from each tail.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `ExhaustiveSq8Index`.
pub fn build_exhaustive_sq8_index<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    quant_params: Option<UniformQuantParams>,
    verbosity: Verbosity,
) -> Result<ExhaustiveSq8Index<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    let (vectors_flat, n, dim) = mat.into_row_major();
    check_n_samples(n, MAX_SAMPLES_U32)?;

    ExhaustiveSq8Index::new((vectors_flat, n, dim), metric, quant_params, verbosity)
}

/// Helper function to query a given Exhaustive-SQ8 index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built Exhaustive-SQ8 index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_sq8_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &ExhaustiveSq8Index<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("Exhaustive-SQ8 index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k)
    })
}

/// Helper function to self query a given Exhaustive-SQ8 index
///
/// This function will generate a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `index` - Reference to the built Exhaustive-SQ8 index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_sq8_self<T>(
    index: &ExhaustiveSq8Index<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    Ok(index.generate_knn(k, return_dist, verbosity))
}

////////////////////
// Exhaustive-PQ //
////////////////////

/// Build an Exhaustive-PQ index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `m` - Number of subspaces for product quantisation (dim must be divisible
///   by m)
/// * `max_iters` - Maximum k-means iterations (defaults to 30 if None)
/// * `n_pq_centroids` - Number of centroids per subspace (defaults to 256 if None)
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `ExhaustivePqIndex`.
#[allow(clippy::too_many_arguments)]
pub fn build_exhaustive_pq_index<T>(
    mat: impl AnnMatrix<T>,
    m: usize,
    max_iters: Option<usize>,
    n_pq_centroids: Option<usize>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<ExhaustivePqIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    ExhaustivePqIndex::build(mat, m, metric, max_iters, n_pq_centroids, seed, verbosity)
}

/// Helper function to query a given Exhaustive-PQ index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built Exhaustive-PQ index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_pq_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &ExhaustivePqIndex<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, _, dim) = query_mat.into_row_major();
    index.query_batch(&queries, dim, k, return_dist, verbosity)
}

/// Helper function to self query an Exhaustive-PQ index
///
/// This function will generate a full kNN graph based on the internal data. To
/// note, during quantisation information is lost, hence, the quality of the
/// graph is reduced compared to other indices.
///
/// ### Params
///
/// * `index` - Reference to the built Exhaustive-PQ index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_pq_index_self<T>(
    index: &ExhaustivePqIndex<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    index.generate_knn(k, return_dist, verbosity)
}

////////////////////
// Exhaustive-OPQ //
////////////////////

/// Build an Exhaustive-OPQ index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `m` - Number of subspaces for product quantisation (dim must be divisible
///   by m)
/// * `max_iters` - Maximum k-means iterations (defaults to 30 if None)
/// * `n_pq_centroids` - Number of centroids per subspace (defaults to 256 if None)
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `ExhaustivePqIndex`.
#[allow(clippy::too_many_arguments)]
pub fn build_exhaustive_opq_index<T>(
    mat: impl AnnMatrix<T>,
    m: usize,
    max_iters: Option<usize>,
    n_pq_centroids: Option<usize>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<ExhaustiveOpqIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + AddAssign,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    ExhaustiveOpqIndex::build(mat, m, metric, max_iters, n_pq_centroids, seed, verbosity)
}

/// Helper function to query a given Exhaustive-OPQ index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built Exhaustive-PQ index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_opq_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &ExhaustiveOpqIndex<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + AddAssign,
{
    let (queries, _, dim) = query_mat.into_row_major();
    index.query_batch(&queries, dim, k, return_dist, verbosity)
}

/// Helper function to self query an Exhaustive-OPQ index
///
/// This function will generate a full kNN graph based on the internal data. To
/// note, during quantisation information is lost, hence, the quality of the
/// graph is reduced compared to other indices.
///
/// ### Params
///
/// * `index` - Reference to the built Exhaustive-PQ index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_opq_index_self<T>(
    index: &ExhaustiveOpqIndex<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + AddAssign,
{
    index.generate_knn(k, return_dist, verbosity)
}

//////////////
// IVF-BF16 //
//////////////

/// Build an IVF-BF16 index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Optional number of cells to create. If not provided, defaults
///   to `sqrt(n)`.
/// * `k_means_params` - Optional k-means trainings parameters, see
///   [KMeansTrainingParams]. If not provided, will default to sensible
///   defaults.
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `IvfIndexBf16`.
pub fn build_ivf_bf16_index<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    k_means_params: Option<KMeansTrainingParams>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<IvfIndexBf16<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + Bf16Compatible,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    IvfIndexBf16::build(mat, metric, nlist, k_means_params, seed, verbosity)
}

/// Helper function to query a given IVF-BF16 index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built IVF-BF16 index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search (defaults to √nlist, capped
///   at nlist)
///   Higher values improve recall at the cost of speed
/// * `return_dist` - Shall the inner product scores be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional inner_product_scores)`
pub fn query_ivf_bf16_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &IvfIndexBf16<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Bf16Compatible,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("IVF-BF16 index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, nprobe)
    })
}

/// Helper function to self query a given IVF-SQ8 index
///
/// This function will generate a full kNN graph based on the internal data. To
/// accelerate the process, it will leverage the internally quantised vectors
/// and the information on the Voronoi cells under the hood and query nearby
/// cells per given internal vector.
///
/// ### Params
///
/// * `index` - Reference to the built IVF-SQ8 index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search (defaults to √nlist, capped
///   at nlist)
///   Higher values improve recall at the cost of speed
/// * `return_dist` - Shall the inner product scores be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional inner_product_scores)`
pub fn query_ivf_bf16_self<T>(
    index: &IvfIndexBf16<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Bf16Compatible,
{
    Ok(index.generate_knn(k, nprobe, return_dist, verbosity))
}

/////////////
// IVF-SQ8 //
/////////////

/// Build an IVF-SQ8 index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Optional number of cells to create. If not provided, defaults
///   to `sqrt(n)`.
/// * `k_means_params` - Optional k-means trainings parameters, see
///   [KMeansTrainingParams]. If not provided, will default to sensible
///   defaults.
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `seed` - Random seed for reproducibility
/// * `quant_params` - Optional calibration settings, see
///   [`UniformQuantParams`]. Defaults trim 0.1% from each tail.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `IvfSq8Index`.
#[allow(clippy::too_many_arguments)]
pub fn build_ivf_sq8_index<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    k_means_params: Option<KMeansTrainingParams>,
    dist_metric: &str,
    seed: usize,
    quant_params: Option<UniformQuantParams>,
    verbosity: Verbosity,
) -> Result<IvfSq8Index<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    IvfSq8Index::build(
        mat,
        nlist,
        metric,
        k_means_params,
        seed,
        quant_params,
        verbosity,
    )
}

/// Helper function to query a given IVF-SQ8 index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built IVF-SQ8 index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search (defaults to √nlist, capped
///   at nlist)
///   Higher values improve recall at the cost of speed
/// * `return_dist` - Shall the inner product scores be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_ivf_sq8_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &IvfSq8Index<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("IVF-SQ8 index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, nprobe)
    })
}

/// Helper function to self query a given IVF-SQ8 index
///
/// This function will generate a full kNN graph based on the internal data. To
/// accelerate the process, it will leverage the internally quantised vectors
/// and the information on the Voronoi cells under the hood and query nearby
/// cells per given internal vector.
///
/// ### Params
///
/// * `index` - Reference to the built IVF-SQ8 index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search (defaults to √nlist, capped
///   at nlist)
///   Higher values improve recall at the cost of speed
/// * `return_dist` - Shall the inner product scores be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_ivf_sq8_self<T>(
    index: &IvfSq8Index<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    Ok(index.generate_knn(k, nprobe, return_dist, verbosity))
}

/////////////////
// IVF-ZoomSQ8 //
/////////////////

/// Build an IVF index with cell-residual 8-bit codes (ZoomSQ8)
///
/// Every vector is stored as a signed 8-bit code of its residual to the cell
/// centroid, on a grid with one step size per cell. Vectors that do not fit
/// their cell's grid are kept exactly rather than clipped.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Optional number of cells. Defaults to `sqrt(n)`.
/// * `k_means_params` - Optional k-means training parameters, see
///   [KMeansTrainingParams].
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhattan" is
///   not supported.
/// * `seed` - Random seed for reproducibility
/// * `step_trim` - Fraction of each cell's pooled `|residual|` values allowed
///   past the code range, `None` for the default 1e-4. Larger values give a
///   finer grid and more exactly stored escapes.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The `IvfZoomSq8Index`, or an error on an unsupported metric, invalid
/// `step_trim` or a k-means failure.
#[allow(clippy::too_many_arguments)]
pub fn build_ivf_zoom_sq8_index<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    k_means_params: Option<KMeansTrainingParams>,
    dist_metric: &str,
    seed: usize,
    step_trim: Option<f64>,
    verbosity: Verbosity,
) -> Result<IvfZoomSq8Index<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    IvfZoomSq8Index::build(
        mat,
        nlist,
        metric,
        k_means_params,
        seed,
        step_trim,
        verbosity,
    )
}

/// Query a given IVF-ZoomSQ8 index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. See [`AnnMatrix`].
/// * `index` - Reference to the built IVF-ZoomSQ8 index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of cells to search (defaults to sqrt(nlist), capped at
///   nlist)
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_ivf_zoom_sq8_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &IvfZoomSq8Index<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, _, dim) = query_mat.into_row_major();
    index.query_batch(&queries, dim, k, nprobe, return_dist, verbosity)
}

/// Self query a given IVF-ZoomSQ8 index
///
/// Generates the full kNN graph over the stored vectors.
///
/// ### Params
///
/// * `index` - Reference to the built IVF-ZoomSQ8 index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of cells to search (defaults to sqrt(nlist), capped at
///   nlist)
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_ivf_zoom_sq8_self<T>(
    index: &IvfZoomSq8Index<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    Ok(index.generate_knn(k, nprobe, return_dist, verbosity))
}

////////////////
// HNSW-SQ8U //
////////////////

/// Build an HNSW index over uniformly quantised 8-bit vectors
///
/// The graph is built and searched entirely on quantised distances, so
/// construction sees the same distances the queries will.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `m` - Base connectivity parameter. Layer 0 gets `2 * m` slots
/// * `ef_construction` - Beam width during construction
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhattan" is
///   not supported.
/// * `seed` - Random seed for reproducibility
/// * `quant_params` - Optional calibration settings, see
///   [`UniformQuantParams`]. Defaults trim 0.1% from each tail.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The `HnswSq8uIndex`, or an error on an unsupported metric or invalid
/// calibration settings.
///
/// ### Note
///
/// The float vectors are not retained. Returned distances are estimates from
/// the codes, so a caller that needs exact distances must re-rank against the
/// originals itself.
#[allow(clippy::too_many_arguments)]
pub fn build_hnsw_sq8u_index<T>(
    mat: impl AnnMatrix<T>,
    m: usize,
    ef_construction: usize,
    dist_metric: &str,
    seed: usize,
    quant_params: Option<UniformQuantParams>,
    verbosity: Verbosity,
) -> Result<HnswSq8uIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    HnswSq8uIndex::build(
        mat,
        m,
        ef_construction,
        &metric,
        seed,
        quant_params,
        verbosity,
    )
}

/// Helper function to query a given HNSW-SQ8U index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built HNSW-SQ8U index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Size of candidate list during search (higher = better
///   recall, slower)
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_hnsw_sq8u_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &HnswSq8uIndex<T>,
    k: usize,
    ef_search: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("HNSW-SQ8U index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, ef_search)
    })
}

/// Helper function to self query the HNSW-SQ8U index
///
/// This function will generate a full kNN graph based on the internal data.
/// Stored vectors query through their own codes, so no re-encoding happens.
///
/// ### Params
///
/// * `index` - Reference to the built HNSW-SQ8U index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Size of candidate list during search (higher = better
///   recall, slower)
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_hnsw_sq8u_self<T>(
    index: &HnswSq8uIndex<T>,
    k: usize,
    ef_search: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    index.generate_knn(k, ef_search, return_dist, verbosity)
}

//////////////////
// HNSW-ZoomSQ8 //
//////////////////

/// Build an HNSW index over cell-residual 8-bit codes (ZoomSQ8)
///
/// The graph is linked on exact distances, then the float vectors are
/// dropped. Every vertex is stored as a signed 8-bit code of its residual to
/// its k-means cell centroid, on one step size per cell; vertices that do not
/// fit their cell's grid are kept exactly.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. See [`AnnMatrix`].
/// * `m` - Base connectivity parameter. Layer 0 gets `2 * m` slots
/// * `ef_construction` - Beam width during construction
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhattan" is
///   not supported.
/// * `nlist` - Number of cells for the codes, `None` for `sqrt(n)`
/// * `step_trim` - Fraction of each cell's pooled `|residual|` values allowed
///   past the code range, `None` for the default 1e-4
/// * `int_query` - Score on the query rounded to `i16` instead of the float
///   query
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The `HnswZoomSqIndex`, or an error on an unsupported metric, invalid
/// `step_trim` or a k-means failure.
#[allow(clippy::too_many_arguments)]
pub fn build_hnsw_zoom_sq_index<T>(
    mat: impl AnnMatrix<T>,
    m: usize,
    ef_construction: usize,
    dist_metric: &str,
    nlist: Option<usize>,
    step_trim: Option<f64>,
    int_query: bool,
    seed: usize,
    verbosity: Verbosity,
) -> Result<HnswZoomSqIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    HnswZoomSqIndex::build_zoom_sq(
        mat,
        m,
        ef_construction,
        metric,
        nlist,
        step_trim,
        int_query,
        None,
        seed,
        verbosity,
    )
}

/// Query a given HNSW-ZoomSQ8 index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. See [`AnnMatrix`].
/// * `index` - Reference to the built HNSW-ZoomSQ8 index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Size of candidate list during search
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_hnsw_zoom_sq_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &HnswZoomSqIndex<T>,
    k: usize,
    ef_search: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("HNSW-ZoomSQ8 index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, ef_search)
    })
}

/// Self query the HNSW-ZoomSQ8 index
///
/// Generates the full kNN graph. Each stored vertex is reconstructed and
/// walked as a query.
///
/// ### Params
///
/// * `index` - Reference to the built HNSW-ZoomSQ8 index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Size of candidate list during search
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_hnsw_zoom_sq_self<T>(
    index: &HnswZoomSqIndex<T>,
    k: usize,
    ef_search: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    index.generate_knn(k, ef_search, return_dist, verbosity)
}

////////////
// IVF-PQ //
////////////

/// Build an IVF-PQ index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Number of IVF clusters to create
/// * `m` - Number of subspaces for product quantisation (dim must be divisible
///   by m)
/// * `k_means_params` - Optional k-means trainings parameters, see
///   [KMeansTrainingParams]. If not provided, will default to sensible
///   defaults.
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `IvfPqIndex`.
#[allow(clippy::too_many_arguments)]
pub fn build_ivf_pq_index<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    m: usize,
    k_means_params: Option<KMeansTrainingParams>,
    n_pq_centroids: Option<usize>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<IvfPqIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    IvfPqIndex::build(
        mat,
        nlist,
        m,
        metric,
        k_means_params,
        n_pq_centroids,
        seed,
        verbosity,
    )
}

/// Build a SOAR-PQ index
///
/// An IVF-PQ index in which every point is encoded twice, once as a residual
/// against each of the two Voronoi cells it belongs to. Product quantisation
/// pays a fixed ADC table cost per probed cell (`m * n_pq_centroids` adds with
/// the precomputed cell terms), so drawing twice the candidates out of one cell
/// can beat the same candidates out of two. Exact full-vector search has no
/// such fixed cost, which is why spilling loses there.
///
/// Costs `2 * n * m` code bytes rather than `n * m`, so the fair comparison is
/// against [`build_ivf_pq_index`] with twice the subspaces.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Number of clusters to create. Defaults to `sqrt(n)`.
/// * `m` - Number of PQ subspaces; must divide the embedding dimension
/// * `rule` - Optional secondary-assignment rule, see [`SoarRule`]. Defaults to
///   the metric-appropriate choice.
/// * `k_means_params` - Optional k-means trainings parameters, see
///   [KMeansTrainingParams]
/// * `n_pq_centroids` - Optional codebook size, defaults to 256
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `SoarPqIndex`.
///
/// ### References
///
/// Sun, Simcha, Simcha, Chern & Guo, arXiv:2404.00774, 2024 (SOAR)
#[allow(clippy::too_many_arguments)]
pub fn build_soar_pq_index<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    m: usize,
    rule: Option<SoarRule>,
    k_means_params: Option<KMeansTrainingParams>,
    n_pq_centroids: Option<usize>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<SoarPqIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    SoarPqIndex::build(
        mat,
        nlist,
        m,
        metric,
        rule,
        k_means_params,
        n_pq_centroids,
        seed,
        verbosity,
    )
}

/// Build a SOAR-OPQ index
///
/// The OPQ counterpart of [`build_soar_pq_index`]: every point is encoded twice
/// as a rotated residual, once against each of the two Voronoi cells it belongs
/// to. See [`build_soar_pq_index`] for why the per-cell ADC table cost is what
/// can make spilling pay under quantisation.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Number of clusters to create. Defaults to `sqrt(n)`.
/// * `m` - Number of PQ subspaces; must divide the embedding dimension
/// * `rule` - Optional secondary-assignment rule, see [`SoarRule`]
/// * `k_means_params` - Optional k-means trainings parameters, see
///   [KMeansTrainingParams]
/// * `n_opq_centroids` - Optional codebook size, defaults to 256
/// * `opq_iter` - Optional number of rotation-refinement iterations
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `SoarOpqIndex`.
#[allow(clippy::too_many_arguments)]
pub fn build_soar_opq_index<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    m: usize,
    rule: Option<SoarRule>,
    k_means_params: Option<KMeansTrainingParams>,
    n_opq_centroids: Option<usize>,
    opq_iter: Option<usize>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<SoarOpqIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + AddAssign,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    SoarOpqIndex::build(
        mat,
        nlist,
        m,
        metric,
        rule,
        k_means_params,
        n_opq_centroids,
        opq_iter,
        seed,
        verbosity,
    )
}

/// Helper function to query a given SOAR-OPQ index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built SOAR-OPQ index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_soar_opq_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &SoarOpqIndex<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + AddAssign,
{
    let (queries, _, dim) = query_mat.into_row_major();
    index.query_batch(&queries, dim, k, nprobe, return_dist, verbosity)
}

/// Helper function to self query a SOAR-OPQ index
///
/// Generates a full kNN graph from the stored codes. Each point is
/// reconstructed from its primary copy, which carries the smaller residual.
///
/// ### Params
///
/// * `index` - Reference to the built SOAR-OPQ index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_soar_opq_index_self<T>(
    index: &SoarOpqIndex<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + AddAssign,
{
    index.generate_knn(k, nprobe, return_dist, verbosity)
}

/// Helper function to query a given SOAR-PQ index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built SOAR-PQ index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_soar_pq_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &SoarPqIndex<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, _, dim) = query_mat.into_row_major();
    index.query_batch(&queries, dim, k, nprobe, return_dist, verbosity)
}

/// Helper function to self query a SOAR-PQ index
///
/// Generates a full kNN graph from the stored codes. Each point is
/// reconstructed from its primary copy, which carries the smaller residual and
/// so the lower quantisation error.
///
/// ### Params
///
/// * `index` - Reference to the built SOAR-PQ index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_soar_pq_index_self<T>(
    index: &SoarPqIndex<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    index.generate_knn(k, nprobe, return_dist, verbosity)
}

/// Helper function to query a given IVF-PQ index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built IVF-PQ index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search (defaults to √nlist, capped
///   at nlist)
///   Higher values improve recall at the cost of speed
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_ivf_pq_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &IvfPqIndex<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, _, dim) = query_mat.into_row_major();
    index.query_batch(&queries, dim, k, nprobe, return_dist, verbosity)
}

/// Helper function to self query a IVF-PQ index
///
/// This function will generate a full kNN graph based on the internal data. To
/// note, during quantisation information is lost, hence, the quality of the
/// graph is reduced compared to other indices.
///
/// ### Params
///
/// * `index` - Reference to the built IVF-PQ index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search (defaults to √nlist, capped
///   at nlist)
///   Higher values improve recall at the cost of speed
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_ivf_pq_index_self<T>(
    index: &IvfPqIndex<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    index.generate_knn(k, nprobe, return_dist, verbosity)
}

/////////////
// IVF-OPQ //
/////////////

/// Build an IVF-OPQ index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Number of IVF clusters to create
/// * `m` - Number of subspaces for product quantisation (dim must be divisible
///   by m)
/// * `k_means_params` - Optional k-means trainings parameters, see
///   [KMeansTrainingParams]. If not provided, will default to sensible
///   defaults.
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `IvfOpqIndex`.
#[allow(clippy::too_many_arguments)]
pub fn build_ivf_opq_index<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    m: usize,
    k_means_params: Option<KMeansTrainingParams>,
    n_opq_centroids: Option<usize>,
    n_opq_iter: Option<usize>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<IvfOpqIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + AddAssign,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    IvfOpqIndex::build(
        mat,
        nlist,
        m,
        metric,
        k_means_params,
        n_opq_iter,
        n_opq_centroids,
        seed,
        verbosity,
    )
}

/// Helper function to query a given IVF-OPQ index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built IVF-OPQ index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search (defaults to √nlist, capped
///   at nlist)
///   Higher values improve recall at the cost of speed
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_ivf_opq_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &IvfOpqIndex<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + AddAssign,
{
    let (queries, _, dim) = query_mat.into_row_major();
    index.query_batch(&queries, dim, k, nprobe, return_dist, verbosity)
}

/// Helper function to self query a IVF-OPQ index
///
/// This function will generate a full kNN graph based on the internal data. To
/// note, during quantisation information is lost, hence, the quality of the
/// graph is reduced compared to other indices.
///
/// ### Params
///
/// * `index` - Reference to the built IVF-OPQ index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search (defaults to √nlist, capped
///   at nlist)
///   Higher values improve recall at the cost of speed
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_ivf_opq_index_self<T>(
    index: &IvfOpqIndex<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + AddAssign,
{
    index.generate_knn(k, nprobe, return_dist, verbosity)
}

////////////
// Binary //
////////////

///////////////////////
// Exhaustive Binary //
///////////////////////

/// Build an exhaustive binary index
///
/// The Hamming stage is always angular: there is no good hash function that
/// translates Euclidean distance to Hamming distance. `dist_metric` only
/// governs the exact re-ranking stage, which needs `save_store`.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `n_bits` - Number of bits per binary code (must be multiple of 8).
///   Ignored by "sign", which always emits `dim` bits.
/// * `seed` - Random seed for binariser
/// * `binary_init` - Initialisation method: "random", "pca" or "sign"
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `save_store` - Whether to save vector store for reranking
/// * `save_path` - Path to save vector store files (required if save_store is
///   true)
/// * `store_encoding` - Precision the store keeps the rows at. Ignored
///   without `save_store`.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised `ExhaustiveIndexBinary`
#[allow(clippy::too_many_arguments)]
pub fn build_exhaustive_index_binary<T>(
    mat: impl AnnMatrix<T>,
    n_bits: usize,
    seed: usize,
    binary_init: &str,
    dist_metric: &str,
    save_store: bool,
    save_path: Option<impl AsRef<Path>>,
    store_encoding: StoreEncoding,
    verbosity: Verbosity,
) -> Result<ExhaustiveIndexBinary<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + Pod,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    if save_store {
        let path = save_path.expect("save_path required when save_store is true");
        ExhaustiveIndexBinary::new_with_vector_store(
            mat,
            binary_init,
            n_bits,
            metric,
            seed,
            verbosity,
            path,
            store_encoding,
        )
    } else {
        ExhaustiveIndexBinary::new(mat, binary_init, n_bits, metric, seed, verbosity)
    }
}

/// Helper function to query a given exhaustive binary index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The exhaustive binary index
/// * `k` - Number of neighbours to return
/// * `rerank` - Whether to use exact distance reranking (requires vector store)
/// * `rerank_factor` - Multiplier for candidate set size (only used if rerank
///   is true)
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)` where distances are Hamming (u32 converted to T) or exact distances (T)
pub fn query_exhaustive_index_binary<T>(
    query_mat: impl AnnMatrix<T>,
    index: &ExhaustiveIndexBinary<T>,
    k: usize,
    rerank: bool,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    if rerank {
        query_parallel("Exhaustive-Binary index", nq, return_dist, verbosity, |i| {
            index.query_reranking(&queries[i * dim..(i + 1) * dim], k, rerank_factor)
        })
    } else {
        let (indices, dist) = if index.use_asymmetric() {
            // path where asymmetric queries are sensible
            query_parallel("Exhaustive-Binary index", nq, return_dist, verbosity, |i| {
                index.query_asymmetric(&queries[i * dim..(i + 1) * dim], k, rerank_factor)
            })?
        } else {
            // path where asymmetric queries are not sensible/possible
            let (indices, distances_u32) =
                query_parallel("Exhaustive-Binary index", nq, return_dist, verbosity, |i| {
                    index.query(&queries[i * dim..(i + 1) * dim], k)
                })?;
            let distances_t = distances_u32.map(|dists| {
                dists
                    .into_iter()
                    .map(|v| v.into_iter().map(|d| T::from_u32(d).unwrap()).collect())
                    .collect()
            });

            (indices, distances_t)
        };

        Ok((indices, dist))
    }
}

/// Query an exhaustive binary index against itself
///
/// Generates a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `rerank_factor` - Multiplier for candidate set (only used if vector store
///   available)
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_exhaustive_index_binary_self<T>(
    index: &ExhaustiveIndexBinary<T>,
    k: usize,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    let res = index.generate_knn(k, rerank_factor, return_dist, verbosity)?;

    Ok(res)
}

////////////////
// IVF Binary //
////////////////

/// Build an IVF index with binary quantisation
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `binarisation_init` - "random", "pca" or "sign". "sign" unlocks the
///   asymmetric query path; see [`IvfIndexBinary::query_asymmetric`].
/// * `n_bits` - Number of bits per code (multiple of 8). Ignored by "sign",
///   which always emits `dim` bits.
/// * `nlist` - Number of clusters (defaults to √n)
/// * `k_means_params` - Optional k-means trainings parameters, see
///   [KMeansTrainingParams]. If not provided, will default to sensible
///   defaults.
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `seed` - Random seed
/// * `save_store` - Whether to save vector store for reranking
/// * `save_path` - Path to save vector store files (required if save_store
///   is true)
/// * `store_encoding` - Precision the store keeps the rows at. Ignored
///   without `save_store`.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Built IVF binary index
#[allow(clippy::too_many_arguments)]
pub fn build_ivf_index_binary<T>(
    mat: impl AnnMatrix<T>,
    binarisation_init: &str,
    n_bits: usize,
    nlist: Option<usize>,
    k_means_params: Option<KMeansTrainingParams>,
    dist_metric: &str,
    seed: usize,
    save_store: bool,
    save_path: Option<impl AsRef<Path>>,
    store_encoding: StoreEncoding,
    verbosity: Verbosity,
) -> Result<IvfIndexBinary<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + Pod,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    if save_store {
        let path = save_path.expect("save_path required when save_store is true");
        IvfIndexBinary::build_with_vector_store(
            mat,
            binarisation_init,
            n_bits,
            metric,
            nlist,
            k_means_params,
            seed,
            verbosity,
            path,
            store_encoding,
        )
    } else {
        IvfIndexBinary::build(
            mat,
            binarisation_init,
            n_bits,
            metric,
            nlist,
            k_means_params,
            seed,
            verbosity,
        )
    }
}

/// Query an IVF binary index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `nprobe` - Clusters to search (defaults to √nlist)
/// * `rerank` - Whether to use exact distance reranking (requires vector store)
/// * `rerank_factor` - Multiplier for candidate set size (only used if rerank
///   is true)
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
#[allow(clippy::too_many_arguments)]
pub fn query_ivf_index_binary<T>(
    query_mat: impl AnnMatrix<T>,
    index: &IvfIndexBinary<T>,
    k: usize,
    nprobe: Option<usize>,
    rerank: bool,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    if rerank {
        query_parallel("IVF-Binary index", nq, return_dist, verbosity, |i| {
            index.query_reranking(&queries[i * dim..(i + 1) * dim], k, nprobe, rerank_factor)
        })
    } else {
        let (indices, dist) = if index.use_asymmetric() {
            query_parallel("IVF-Binary index", nq, return_dist, verbosity, |i| {
                index.query_asymmetric(&queries[i * dim..(i + 1) * dim], k, nprobe, rerank_factor)
            })?
        } else {
            let (indices, distances_u32) =
                query_parallel("IVF-Binary index", nq, return_dist, verbosity, |i| {
                    index.query(&queries[i * dim..(i + 1) * dim], k, nprobe)
                })?;
            let distances_t = distances_u32.map(|dists| {
                dists
                    .into_iter()
                    .map(|v| v.into_iter().map(|d| T::from_u32(d).unwrap()).collect())
                    .collect()
            });
            (indices, distances_t)
        };
        Ok((indices, dist))
    }
}

/// Query an IVF binary index against itself
///
/// Generates a full kNN graph based on the internal data.
///
/// With a vector store the graph is reranked against the float vectors;
/// without one it falls back to Hamming distances alone.
///
/// ### Params
///
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `nprobe` - Clusters to search (defaults to √nlist)
/// * `rerank_factor` - Multiplier for candidate set (only used if vector store available)
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_ivf_index_binary_self<T>(
    index: &IvfIndexBinary<T>,
    k: usize,
    nprobe: Option<usize>,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    index.generate_knn(k, nprobe, rerank_factor, return_dist, verbosity)
}

///////////////////////
// Exhaustive RaBitQ //
///////////////////////

/// Build an exhaustive RaBitQ index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `n_clust_rabitq` - Number of clusters (None for automatic)
/// * `ex_bits` - Magnitude bits per coordinate on top of the sign, `0..=8`.
///   Above zero, candidates the one-bit bound cannot rule out are re-scored on
///   the wider code, which lifts recall without a vector store. Zero is the
///   plain one-bit index.
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `seed` - Random seed
/// * `save_store` - Whether to save vector store for reranking
/// * `save_path` - Path to save vector store files (required if save_store is
///   true)
/// * `store_encoding` - Precision the store keeps the rows at. Ignored
///   without `save_store`.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised `ExhaustiveIndexRaBitQ`
#[allow(clippy::too_many_arguments)]
pub fn build_exhaustive_index_rabitq<T>(
    mat: impl AnnMatrix<T>,
    n_clust_rabitq: Option<usize>,
    ex_bits: usize,
    dist_metric: &str,
    seed: usize,
    save_store: bool,
    save_path: Option<impl AsRef<Path>>,
    store_encoding: StoreEncoding,
    verbosity: Verbosity,
) -> Result<ExhaustiveIndexRaBitQ<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + Pod,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    if save_store {
        let path = save_path.expect("save_path required when save_store is true");
        ExhaustiveIndexRaBitQ::new_with_vector_store(
            mat,
            &metric,
            n_clust_rabitq,
            ex_bits,
            seed,
            verbosity,
            path,
            store_encoding,
        )
    } else {
        ExhaustiveIndexRaBitQ::new(mat, &metric, n_clust_rabitq, ex_bits, seed, verbosity)
    }
}

/// Helper function to query a given exhaustive RaBitQ index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The exhaustive RaBitQ index
/// * `k` - Number of neighbours to return
/// * `n_probe` - Number of clusters to search (None for default 20%)
/// * `rerank` - Whether to use exact distance reranking (requires vector store)
/// * `rerank_factor` - `Some(f)` ranks the `f * k` best estimates exactly.
///   `None` lets the estimate's error bound pick which candidates need an
///   exact distance
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
#[allow(clippy::too_many_arguments)]
pub fn query_exhaustive_index_rabitq<T>(
    query_mat: impl AnnMatrix<T>,
    index: &ExhaustiveIndexRaBitQ<T>,
    k: usize,
    n_probe: Option<usize>,
    rerank: bool,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    if rerank {
        query_parallel("Exhaustive-RaBitQ index", nq, return_dist, verbosity, |i| {
            index.query_reranking(&queries[i * dim..(i + 1) * dim], k, n_probe, rerank_factor)
        })
    } else {
        query_parallel("Exhaustive-RaBitQ index", nq, return_dist, verbosity, |i| {
            index.query(&queries[i * dim..(i + 1) * dim], k, n_probe)
        })
    }
}

/// Query an exhaustive RaBitQ index against itself
///
/// Generates a full kNN graph based on the internal data.
/// Requires vector store to be available (use save_store=true when building).
///
/// ### Params
///
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `n_probe` - Number of clusters to search (None for default 20%)
/// * `rerank_factor` - `Some(f)` ranks the `f * k` best estimates exactly.
///   `None` lets the estimate's error bound pick which candidates need an
///   exact distance
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_exhaustive_index_rabitq_self<T>(
    index: &ExhaustiveIndexRaBitQ<T>,
    k: usize,
    n_probe: Option<usize>,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    index.generate_knn(k, n_probe, rerank_factor, return_dist, verbosity)
}

////////////////
// IVF-RaBitQ //
////////////////

/// Build an IVF-RaBitQ index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Number of IVF cells (None for sqrt(n))
/// * `k_means_params` - Optional k-means trainings parameters, see
///   [KMeansTrainingParams]. If not provided, will default to sensible
///   defaults.
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `ex_bits` - Magnitude bits per coordinate on top of the sign, `0..=8`.
///   Above zero, candidates the one-bit bound cannot rule out are re-scored on
///   the wider code, which lifts recall without a vector store. Zero is the
///   plain one-bit index.
/// * `seed` - Random seed
/// * `save_store` - Whether to save vector store for reranking
/// * `save_path` - Path to save vector store files (required if save_store is
///   true)
/// * `store_encoding` - Precision the store keeps the rows at. Ignored
///   without `save_store`.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised `IvfIndexRaBitQ`
#[allow(clippy::too_many_arguments)]
pub fn build_ivf_index_rabitq<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    k_means_params: Option<KMeansTrainingParams>,
    ex_bits: usize,
    dist_metric: &str,
    seed: usize,
    save_store: bool,
    save_path: Option<impl AsRef<Path>>,
    store_encoding: StoreEncoding,
    verbosity: Verbosity,
) -> Result<IvfIndexRaBitQ<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + Pod,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    if save_store {
        let path = save_path.expect("save_path required when save_store is true");
        IvfIndexRaBitQ::build_with_vector_store(
            mat,
            metric,
            nlist,
            k_means_params,
            ex_bits,
            seed,
            verbosity,
            path,
            store_encoding,
        )
    } else {
        IvfIndexRaBitQ::build(mat, metric, nlist, k_means_params, ex_bits, seed, verbosity)
    }
}

/// Helper function to query a given IVF-RaBitQ index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The IVF-RaBitQ index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of IVF cells to probe (None for sqrt(nlist))
/// * `rerank` - Whether to use exact distance reranking (requires vector store)
/// * `rerank_factor` - `Some(f)` ranks the `f * k` best estimates exactly.
///   `None` lets the estimate's error bound pick which candidates need an
///   exact distance
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
#[allow(clippy::too_many_arguments)]
pub fn query_ivf_index_rabitq<T>(
    query_mat: impl AnnMatrix<T>,
    index: &IvfIndexRaBitQ<T>,
    k: usize,
    nprobe: Option<usize>,
    rerank: bool,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    if rerank {
        query_parallel("IVF-RaBitQ index", nq, return_dist, verbosity, |i| {
            index.query_reranking(&queries[i * dim..(i + 1) * dim], k, nprobe, rerank_factor)
        })
    } else {
        query_parallel("IVF-RaBitQ index", nq, return_dist, verbosity, |i| {
            index.query(&queries[i * dim..(i + 1) * dim], k, nprobe)
        })
    }
}

/// Query an IVF-RaBitQ index against itself
///
/// Generates a full kNN graph based on the internal data.
/// Requires vector store to be available (use save_store=true when building).
///
/// ### Params
///
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `nprobe` - Number of IVF cells to probe (None for sqrt(nlist))
/// * `rerank_factor` - `Some(f)` ranks the `f * k` best estimates exactly.
///   `None` lets the estimate's error bound pick which candidates need an
///   exact distance
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_ivf_index_rabitq_self<T>(
    index: &IvfIndexRaBitQ<T>,
    k: usize,
    nprobe: Option<usize>,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    index.generate_knn(k, nprobe, rerank_factor, return_dist, verbosity)
}

/////////////
// IVF-SAQ //
/////////////

/// Build an IVF-SAQ index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Number of IVF cells (None for sqrt(n))
/// * `k_means_params` - Optional k-means training parameters, see
///   [KMeansTrainingParams]
/// * `saq_params` - Quantiser parameters, see [`SaqParams`]. `None` uses the
///   defaults.
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhattan" is
///   not supported.
/// * `seed` - Random seed
/// * `save_store` - Whether to save a vector store for reranking
/// * `save_path` - Path to save vector store files (required if save_store is
///   true)
/// * `store_encoding` - Precision the store keeps the rows at. Ignored
///   without `save_store`.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised `IvfIndexSaq`
#[allow(clippy::too_many_arguments)]
pub fn build_ivf_index_saq<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    k_means_params: Option<KMeansTrainingParams>,
    saq_params: Option<SaqParams>,
    dist_metric: &str,
    seed: usize,
    save_store: bool,
    save_path: Option<impl AsRef<Path>>,
    store_encoding: StoreEncoding,
    verbosity: Verbosity,
) -> Result<IvfIndexSaq<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + Pod,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    let params = saq_params.unwrap_or_default();

    if save_store {
        let path = save_path.expect("save_path required when save_store is true");
        IvfIndexSaq::build_with_vector_store(
            mat,
            metric,
            nlist,
            k_means_params,
            params,
            seed,
            verbosity,
            path,
            store_encoding,
        )
    } else {
        IvfIndexSaq::build(mat, metric, nlist, k_means_params, params, seed, verbosity)
    }
}

/// Helper function to query a given IVF-SAQ index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The IVF-SAQ index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of IVF cells to probe (None for sqrt(nlist))
/// * `rerank_factor` - `Some(f)` reranks the `f * k` best estimates on exact
///   distances (requires a vector store; 10 is a sensible start). `None`
///   returns the SAQ estimates.
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
#[allow(clippy::too_many_arguments)]
pub fn query_ivf_index_saq<T>(
    query_mat: impl AnnMatrix<T>,
    index: &IvfIndexSaq<T>,
    k: usize,
    nprobe: Option<usize>,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    let (queries, _, dim) = query_mat.into_row_major();
    index.query_batch(
        &queries,
        dim,
        k,
        nprobe,
        rerank_factor,
        return_dist,
        verbosity,
    )
}

/// Query an IVF-SAQ index against itself
///
/// Generates a full kNN graph based on the internal data. Requires the vector
/// store (use save_store=true when building).
///
/// ### Params
///
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `nprobe` - Number of IVF cells to probe (None for sqrt(nlist))
/// * `rerank_factor` - `Some(f)` reranks the `f * k` best estimates on exact
///   distances, `None` returns the SAQ estimates
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_ivf_index_saq_self<T>(
    index: &IvfIndexSaq<T>,
    k: usize,
    nprobe: Option<usize>,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    index.generate_knn(k, nprobe, rerank_factor, return_dist, verbosity)
}

////////////////////
// Exhaustive SAQ //
////////////////////

/// Build an exhaustive SAQ index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `saq_params` - Quantiser parameters, see [`SaqParams`]. `None` uses the
///   defaults.
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhattan" is
///   not supported.
/// * `seed` - Random seed
/// * `save_store` - Whether to save a vector store for reranking
/// * `save_path` - Path to save vector store files (required if save_store is
///   true)
/// * `store_encoding` - Precision the store keeps the rows at. Ignored
///   without `save_store`.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised `ExhaustiveIndexSaq`
#[allow(clippy::too_many_arguments)]
pub fn build_exhaustive_index_saq<T>(
    mat: impl AnnMatrix<T>,
    saq_params: Option<SaqParams>,
    dist_metric: &str,
    seed: usize,
    save_store: bool,
    save_path: Option<impl AsRef<Path>>,
    store_encoding: StoreEncoding,
    verbosity: Verbosity,
) -> Result<ExhaustiveIndexSaq<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + Pod,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    let params = saq_params.unwrap_or_default();

    if save_store {
        let path = save_path.expect("save_path required when save_store is true");
        ExhaustiveIndexSaq::build_with_vector_store(
            mat,
            metric,
            params,
            seed,
            verbosity,
            path,
            store_encoding,
        )
    } else {
        ExhaustiveIndexSaq::build(mat, metric, params, seed, verbosity)
    }
}

/// Helper function to query a given exhaustive SAQ index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The exhaustive SAQ index
/// * `k` - Number of neighbours to return
/// * `rerank_factor` - `Some(f)` reranks the `f * k` best estimates on exact
///   distances (requires a vector store; 10 is a sensible start). `None`
///   returns the SAQ estimates.
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_index_saq<T>(
    query_mat: impl AnnMatrix<T>,
    index: &ExhaustiveIndexSaq<T>,
    k: usize,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    let (queries, _, dim) = query_mat.into_row_major();
    index.query_batch(&queries, dim, k, rerank_factor, return_dist, verbosity)
}

/// Query an exhaustive SAQ index against itself
///
/// Generates a full kNN graph based on the internal data. Requires the vector
/// store (use save_store=true when building).
///
/// ### Params
///
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `rerank_factor` - `Some(f)` reranks the `f * k` best estimates on exact
///   distances, `None` returns the SAQ estimates
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_exhaustive_index_saq_self<T>(
    index: &ExhaustiveIndexSaq<T>,
    k: usize,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    index.generate_knn(k, rerank_factor, return_dist, verbosity)
}

///////////////////////////
// Exhaustive TurboQuant //
///////////////////////////

/// Build an exhaustive TurboQuant index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhattan" is
///   not supported.
/// * `bits` - Bits per coordinate (2, 3, or 4)
/// * `seed` - Random seed
/// * `save_store` - Whether to save vector store for reranking
/// * `save_path` - Path to save vector store files (required if save_store is
///   true)
/// * `store_encoding` - Precision the store keeps the rows at. Ignored
///   without `save_store`.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised `TurboQuantExhaustive`
#[allow(clippy::too_many_arguments)]
pub fn build_exhaustive_index_turboquant<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    bits: usize,
    seed: usize,
    save_store: bool,
    save_path: Option<impl AsRef<Path>>,
    store_encoding: StoreEncoding,
    verbosity: Verbosity,
) -> Result<TurboQuantExhaustive<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + Pod,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    if save_store {
        let path = save_path.expect("save_path required when save_store is true");
        TurboQuantExhaustive::new_with_vector_store(
            mat,
            &metric,
            bits,
            seed,
            verbosity,
            path,
            store_encoding,
        )
    } else {
        TurboQuantExhaustive::new(mat, &metric, bits, seed, verbosity)
    }
}

/// Helper function to query a given exhaustive TurboQuant index.
///
/// Uses the 4-query fused SIMD path (for 2/4-bit) rather than scoring each
/// query independently.
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The exhaustive TurboQuant index
/// * `k` - Number of neighbours to return
/// * `rerank` - Whether to use exact distance reranking (requires vector store)
/// * `rerank_factor` - Multiplier for candidate set size (only used if rerank is true)
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
#[allow(clippy::too_many_arguments)]
pub fn query_exhaustive_index_turboquant<T>(
    query_mat: impl AnnMatrix<T>,
    index: &TurboQuantExhaustive<T>,
    k: usize,
    rerank: bool,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    index.query_batch(query_mat, k, rerank, rerank_factor, return_dist, verbosity)
}

/// Query an exhaustive TurboQuant index against itself
///
/// Generates a full kNN graph based on the internal data.
/// Requires vector store to be available (use save_store=true when building).
///
/// ### Params
///
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `rerank_factor` - Multiplier for candidate set size
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_exhaustive_index_turboquant_self<T>(
    index: &TurboQuantExhaustive<T>,
    k: usize,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    index.generate_knn(k, rerank_factor, return_dist, verbosity)
}

////////////////////
// IVF TurboQuant //
////////////////////

/// Build an IVF-TurboQuant index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Number of IVF cells (None for sqrt(n))
/// * `k_means_params` - Optional k-means training parameters, see
///   [KMeansTrainingParams]. If not provided, will default to sensible
///   defaults.
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhattan" is
///   not supported.
/// * `bits` - Bits per coordinate (2, 3, or 4)
/// * `seed` - Random seed
/// * `save_store` - Whether to save vector store for reranking
/// * `save_path` - Path to save vector store files (required if save_store is
///   true)
/// * `store_encoding` - Precision the store keeps the rows at. Ignored
///   without `save_store`.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised `IvfTurboQuant`
#[allow(clippy::too_many_arguments)]
pub fn build_ivf_index_turboquant<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    k_means_params: Option<KMeansTrainingParams>,
    dist_metric: &str,
    bits: usize,
    seed: usize,
    save_store: bool,
    save_path: Option<impl AsRef<Path>>,
    store_encoding: StoreEncoding,
    verbosity: Verbosity,
) -> Result<IvfTurboQuant<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + Pod,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    if save_store {
        let path = save_path.expect("save_path required when save_store is true");
        IvfTurboQuant::build_with_vector_store(
            mat,
            metric,
            nlist,
            k_means_params,
            bits,
            seed,
            verbosity,
            path,
            store_encoding,
        )
    } else {
        IvfTurboQuant::build(mat, metric, nlist, k_means_params, bits, seed, verbosity)
    }
}

/// Helper function to query a given IVF-TurboQuant index.
///
/// Uses the 4-query fused SIMD path (for 2/4-bit) rather than scoring each
/// query independently. Because batched queries union the probed cells of each
/// group of four, results may differ slightly from the single-query path.
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The IVF-TurboQuant index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of IVF cells to probe (None for sqrt(nlist))
/// * `rerank` - Whether to use exact distance reranking (requires vector store)
/// * `rerank_factor` - Multiplier for candidate set size (only used if rerank
///   is true)
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
#[allow(clippy::too_many_arguments)]
pub fn query_ivf_index_turboquant<T>(
    query_mat: impl AnnMatrix<T>,
    index: &IvfTurboQuant<T>,
    k: usize,
    nprobe: Option<usize>,
    rerank: bool,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    index.query_batch(
        query_mat,
        k,
        nprobe,
        rerank,
        rerank_factor,
        return_dist,
        verbosity,
    )
}

/// Query an IVF-TurboQuant index against itself
///
/// Generates a full kNN graph based on the internal data. Requires vector store
/// to be available (use save_store = true when building).
///
/// ### Params
///
/// * `index` - Reference to built index
/// * `k` - Number of neighbours
/// * `nprobe` - Number of IVF cells to probe (None for sqrt(nlist))
/// * `rerank_factor` - Multiplier for candidate set size
/// * `return_dist` - Return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// Tuple of (indices, optional distances)
pub fn query_ivf_index_turboquant_self<T>(
    index: &IvfTurboQuant<T>,
    k: usize,
    nprobe: Option<usize>,
    rerank_factor: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + Pod,
{
    index.generate_knn(k, nprobe, rerank_factor, return_dist, verbosity)
}

/////////////////////
// Quantised graph //
/////////////////////

/// Helper function to build a quantised graph (QG) index
///
/// A Vamana graph where every vertex also carries its own neighbours' one-bit
/// RaBitQ codes, laid out so one hop estimates all of them with a single SIMD
/// sweep. The exact distance is computed only for vertices the walk actually
/// pops, which is also the anchor the estimates need, so there is no separate
/// re-ranking stage.
///
/// Expect roughly two to three times the memory of the raw vectors: each
/// vector's code is stored once per in-edge, on top of the vectors the exact
/// distances still need. See [`build_ivf_index_rabitq`] for the low-memory
/// RaBitQ index.
///
/// ### Params
///
/// * `mat` - Data as samples x features. Accepts a faer matrix, an ndarray
///   2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `degree` - Neighbour slots per vertex. Must be a non-zero multiple of
///   [`QG_BATCH`]; [`DEFAULT_QG_DEGREE`] is one sweep per hop.
/// * `l_build` - Beam width during graph construction
/// * `l_build_pass1` - Beam width for Vamana's first pass, capped at `l_build`.
///   `None` picks the default, which is a small constant: a wide first pass is
///   both slower and worse. Pass `Some(l_build)` for symmetric passes.
/// * `alpha_pass1` - Vamana prune slack, first pass
/// * `alpha_pass2` - Vamana prune slack, second pass
/// * `dist_metric` - One of `"euclidean"`/`"l2"` or `"cosine"`. Manhattan is
///   not supported.
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The [`QgIndex`], or an error on an unsupported metric or an invalid degree
#[allow(clippy::too_many_arguments)]
pub fn build_qg_index<T>(
    mat: impl AnnMatrix<T>,
    degree: usize,
    l_build: usize,
    l_build_pass1: Option<usize>,
    alpha_pass1: f32,
    alpha_pass2: f32,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<QgIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + ComplexField + ThreadLocalSearchState,
    VamanaIndex<T>: VamanaState<T>,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    QgIndex::build(
        mat,
        metric,
        degree,
        l_build,
        l_build_pass1,
        alpha_pass1,
        alpha_pass2,
        None,
        seed,
        verbosity,
    )
}

/// Helper function to build a quantised graph index with a chosen rotation
///
/// As [`build_qg_index`], but the rotation is named rather than resolved from
/// the dimensionality. See [`RotatorKind`].
///
/// ### Params
///
/// * `mat` - Data as samples x features. See [`AnnMatrix`].
/// * `degree` - Neighbour slots per vertex, a non-zero multiple of [`QG_BATCH`]
/// * `l_build` - Beam width during graph construction
/// * `l_build_pass1` - Beam width for Vamana's first pass, capped at `l_build`.
///   `None` picks the default, which is a small constant: a wide first pass is
///   both slower and worse. Pass `Some(l_build)` for symmetric passes.
/// * `alpha_pass1` - Vamana prune slack, first pass
/// * `alpha_pass2` - Vamana prune slack, second pass
/// * `dist_metric` - One of `"euclidean"`/`"l2"` or `"cosine"`
/// * `rotator_kind` - Which rotation to encode with
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The [`QgIndex`], or an error on an unsupported metric, an invalid degree, or
/// a rotation the dimensionality cannot serve
#[allow(clippy::too_many_arguments)]
pub fn build_qg_index_with_rotator<T>(
    mat: impl AnnMatrix<T>,
    degree: usize,
    l_build: usize,
    l_build_pass1: Option<usize>,
    alpha_pass1: f32,
    alpha_pass2: f32,
    dist_metric: &str,
    rotator_kind: RotatorKind,
    seed: usize,
    verbosity: Verbosity,
) -> Result<QgIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + ComplexField + ThreadLocalSearchState,
    VamanaIndex<T>: VamanaState<T>,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    QgIndex::build(
        mat,
        metric,
        degree,
        l_build,
        l_build_pass1,
        alpha_pass1,
        alpha_pass2,
        Some(rotator_kind),
        seed,
        verbosity,
    )
}

/// Helper function to query a given quantised graph index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. See [`AnnMatrix`].
/// * `index` - Reference to the built QG index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Beam width; higher means better recall and slower queries
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_qg_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &QgIndex<T>,
    k: usize,
    ef_search: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + ComplexField + ThreadLocalSearchState,
    VamanaIndex<T>: VamanaState<T>,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("QG index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, ef_search)
    })
}

/// Helper function to generate the full kNN graph from a quantised graph index
///
/// ### Params
///
/// * `index` - Reference to the built QG index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Beam width; higher means better recall and slower queries
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_qg_self<T>(
    index: &QgIndex<T>,
    k: usize,
    ef_search: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + ComplexField + ThreadLocalSearchState,
    VamanaIndex<T>: VamanaState<T>,
{
    index.generate_knn(k, ef_search, return_dist, verbosity)
}

///////////////////
// HNSW-RaBitQ+ //
///////////////////

/// Build an HNSW index over RaBitQ+ codes
///
/// The graph is linked on exact distances and the float vectors are dropped
/// afterwards, so the index is its codes plus its topology. Queries answer
/// from the codes alone, which is what makes this the low-memory graph index:
/// see [`build_qg_index`] for the variant that keeps the vectors and trades
/// memory for exactness.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `m` - Base connectivity parameter. Layer 0 gets `2 * m` slots
/// * `ef_construction` - Beam width during construction
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhattan" is
///   not supported.
/// * `ex_bits` - Magnitude bits per coordinate, `0..=MAX_EX_BITS`. The total
///   code width is `ex_bits + 1`; 0 is plain one-bit RaBitQ
/// * `nlist` - Centroid count for the codes. `None` picks `sqrt(n)`
/// * `k_means_params` - Optional k-means settings, see
///   [`KMeansTrainingParams`]
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The [`HnswRaBitQIndex`], or an error on an unsupported metric or an
/// invalid code width.
///
/// ### Note
///
/// The float vectors are not retained. Returned distances are estimates from
/// the codes, so a caller that needs exact distances must re-rank against the
/// originals itself.
#[allow(clippy::too_many_arguments)]
pub fn build_hnsw_rabitq_index<T>(
    mat: impl AnnMatrix<T>,
    m: usize,
    ef_construction: usize,
    dist_metric: &str,
    ex_bits: usize,
    nlist: Option<usize>,
    k_means_params: Option<KMeansTrainingParams>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<HnswRaBitQIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    HnswRaBitQIndex::build_rabitq(
        mat,
        m,
        ef_construction,
        metric,
        ex_bits,
        nlist,
        k_means_params,
        seed,
        verbosity,
    )
}

/// Helper function to query a given HNSW-RaBitQ+ index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built HNSW-RaBitQ+ index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Size of candidate list during search (higher = better
///   recall, slower)
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_hnsw_rabitq_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &HnswRaBitQIndex<T>,
    k: usize,
    ef_search: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("HNSW-RaBitQ index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, ef_search)
    })
}

/// Helper function to self query the HNSW-RaBitQ+ index
///
/// This function will generate a full kNN graph based on the internal data.
/// Stored vectors query through their own codes, so no re-encoding happens.
///
/// ### Params
///
/// * `index` - Reference to the built HNSW-RaBitQ+ index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Size of candidate list during search (higher = better
///   recall, slower)
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_hnsw_rabitq_self<T>(
    index: &HnswRaBitQIndex<T>,
    k: usize,
    ef_search: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    index.generate_knn(k, ef_search, return_dist, verbosity)
}

//////////////
// HNSW-SAQ //
//////////////

/// Build an HNSW index over SAQ codes
///
/// The graph is linked on exact distances and the float vectors are dropped
/// afterwards, so the index is its codes plus its topology. Queries answer
/// from the codes alone.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `m` - Base connectivity parameter. Layer 0 gets `2 * m` slots
/// * `ef_construction` - Beam width during construction
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhattan" is
///   not supported.
/// * `saq_params` - Quantiser parameters, see [`SaqParams`]. `None` uses the
///   defaults. `var_bound_m` is unused here.
/// * `nlist` - Centroid count the codes are taken against. `None` picks
///   `sqrt(n)`
/// * `k_means_params` - Optional k-means settings, see
///   [`KMeansTrainingParams`]
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The [`HnswSaqIndex`], or an error on an unsupported metric or invalid
/// parameters.
///
/// ### Note
///
/// The float vectors are not retained. Returned distances are estimates from
/// the codes.
#[allow(clippy::too_many_arguments)]
pub fn build_hnsw_saq_index<T>(
    mat: impl AnnMatrix<T>,
    m: usize,
    ef_construction: usize,
    dist_metric: &str,
    saq_params: Option<SaqParams>,
    nlist: Option<usize>,
    k_means_params: Option<KMeansTrainingParams>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<HnswSaqIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    HnswSaqIndex::build_saq(
        mat,
        m,
        ef_construction,
        metric,
        saq_params.unwrap_or_default(),
        nlist,
        k_means_params,
        seed,
        verbosity,
    )
}

/// Helper function to query a given HNSW-SAQ index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built HNSW-SAQ index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Size of candidate list during search (higher = better
///   recall, slower)
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_hnsw_saq_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &HnswSaqIndex<T>,
    k: usize,
    ef_search: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("HNSW-SAQ index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, ef_search)
    })
}

/// Helper function to self query the HNSW-SAQ index
///
/// Generates a full kNN graph based on the internal data. Stored vectors
/// query through their own codes, so no re-encoding happens.
///
/// ### Params
///
/// * `index` - Reference to the built HNSW-SAQ index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Size of candidate list during search
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_hnsw_saq_self<T>(
    index: &HnswSaqIndex<T>,
    k: usize,
    ef_search: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    index.generate_knn(k, ef_search, return_dist, verbosity)
}
