//! Public `build_*` / `query_*` wrappers for the CPU indices.

use ann_search_core::query::*;
use ann_search_core::utils::nndescent_utils::ApplySortedUpdates;
use ann_search_core::utils::{check_n_samples, pack_knn_results};

use crate::prelude::*;
use crate::{
    annoy::*, ball_tree::*, exhaustive::*, hnsw::*, ivf::*, kd_forest::*, kmknn::*, lsh::*,
    nndescent::*, nsg::*, pipnn::*, rnn_descent::*, soar::*, vamana::*,
};

////////////////
// Exhaustive //
////////////////

/// Build an exhaustive index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean", "cosine" or "manhattan"
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised `ExhausiveIndex`
pub fn build_exhaustive_index<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    verbosity: Verbosity,
) -> ExhaustiveIndex<T>
where
    T: AnnSearchFloat,
{
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    ExhaustiveIndex::new(mat, metric, verbosity)
}

/// Helper function to query a given exhaustive index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The exhaustive index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &ExhaustiveIndex<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, nq, _) = query_mat.into_row_major();
    let results = index.query_batch(&queries, nq, k, None, verbosity)?;

    Ok(pack_knn_results(results, return_dist))
}

/// Helper function to self query an exhaustive index
///
/// This function will generate a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `index` - The exhaustive index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_exhaustive_self<T>(
    index: &ExhaustiveIndex<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    index.generate_knn(k, return_dist, verbosity)
}

///////////
// kMkNN //
///////////

/// Build a kMkNN index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `nlist` - Optional number of clusters. Defaults to sqrt(n).
/// * `k_means_params` - Optional k-means trainings parameters, see
///   [KMeansTrainingParams]. If not provided, will default to sensible
///   defaults.
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The initialised `KmknnIndex`
pub fn build_kmknn_index<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    nlist: Option<usize>,
    k_means_params: Option<KMeansTrainingParams>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<KmknnIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    KmknnIndex::build(mat, metric, nlist, k_means_params, seed, verbosity)
}

/// Helper function to query a given kMkNN index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The kMkNN index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_kmknn_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &KmknnIndex<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, _, dim) = query_mat.into_row_major();
    index.query_batch_owned(queries, dim, k, return_dist, verbosity)
}

/// Helper function to self query a kMkNN index
///
/// Generates a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `index` - The kMkNN index
/// * `k` - Number of neighbours to return
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_kmknn_self<T>(
    index: &KmknnIndex<T>,
    k: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    index.generate_knn(k, return_dist, verbosity)
}

///////////
// Annoy //
///////////

/// Build an Annoy index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `n_trees` - Number of trees to use to build the index
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `AnnoyIndex`.
pub fn build_annoy_index<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    n_trees: usize,
    seed: usize,
    verbosity: Verbosity,
) -> Result<AnnoyIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    AnnoyIndex::new(mat, n_trees, metric, seed, verbosity)
}

/// Helper function to query a given Annoy index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `k` - Number of neighbours to return
/// * `index` - The AnnoyIndex to query.
/// * `search_budget` - Search budget per tree
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_annoy_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &AnnoyIndex<T>,
    k: usize,
    search_budget: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel_init(
        "Annoy index",
        nq,
        return_dist,
        verbosity,
        AnnoyScratch::new,
        |scratch, i| {
            index.query_into(&queries[i * dim..(i + 1) * dim], k, search_budget, scratch)?;
            Ok(scratch.results().iter().map(|&(d, i)| (i, d)).unzip())
        },
    )
}

/// Helper function to self query the Annoy index
///
/// This function will generate a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `k` - Number of neighbours to return
/// * `index` - The AnnoyIndex to query.
/// * `search_budget` - Search budget per tree
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_annoy_self<T>(
    index: &AnnoyIndex<T>,
    k: usize,
    search_budget: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    index.generate_knn(k, search_budget, return_dist, verbosity)
}

//////////////
// BallTree //
//////////////

/// Build a BallTree index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `BallTreeIndex`.
pub fn build_balltree_index<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<BallTreeIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    BallTreeIndex::new(mat, metric, seed, verbosity)
}

/// Helper function to query a given BallTree index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `k` - Number of neighbours to return
/// * `index` - The BallTreeIndex to query
/// * `search_budget` - Search budget (number of items to examine)
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_balltree_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &BallTreeIndex<T>,
    k: usize,
    search_budget: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("BallTree index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, search_budget)
    })
}

/// Helper function to self query the BallTree index
///
/// This function will generate a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `k` - Number of neighbours to return
/// * `index` - The BallTreeIndex to query
/// * `search_budget` - Search budget (number of items to examine)
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_balltree_self<T>(
    index: &BallTreeIndex<T>,
    k: usize,
    search_budget: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    index.generate_knn(k, search_budget, return_dist, verbosity)
}

//////////
// HNSW //
//////////

/// Build an HNSW index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `m` - Number of bidirectional connections per layer.
/// * `ef_construction` - Size of candidate list during construction.
/// * `dist_metric` - Distance metric: "euclidean", "cosine" or "manhatten".
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `HnswIndex`, or an error if the sample count exceeds the `u32` id limit.
pub fn build_hnsw_index<T>(
    mat: impl AnnMatrix<T>,
    m: usize,
    ef_construction: usize,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<HnswIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
    HnswIndex<T>: HnswState<T>,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    Ok(HnswIndex::build(
        mat,
        m,
        ef_construction,
        &metric,
        seed,
        verbosity,
    ))
}

/// Helper function to query a given HNSW index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built HNSW index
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
///
/// ### Note
///
/// The distance metric is determined at index build time and cannot be changed
/// during querying.
pub fn query_hnsw_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &HnswIndex<T>,
    k: usize,
    ef_search: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
    HnswIndex<T>: HnswState<T>,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("HNSW index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, ef_search)
    })
}

/// Helper function to self query the HNSW index
///
/// This function will generate a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `k` - Number of neighbours to return
/// * `index` - Reference to the built HNSW index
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
pub fn query_hnsw_self<T>(
    index: &HnswIndex<T>,
    k: usize,
    ef_search: usize,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
    HnswIndex<T>: HnswState<T>,
{
    index.generate_knn(k, ef_search, return_dist, verbosity)
}

/////////
// IVF //
/////////

/// Build an IVF index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Number of clusters to create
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
/// The `IvfIndex`.
pub fn build_ivf_index<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    k_means_params: Option<KMeansTrainingParams>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<IvfIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    IvfIndex::build(mat, metric, nlist, k_means_params, seed, verbosity)
}

/// Helper function to query a given IVF index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built IVF index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search (defaults to √nlist, capped
///   at nlist)
///   Higher values improve recall at the cost of speed
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
///
/// ### Note
///
/// The distance metric is determined at index build time and cannot be changed
/// during querying.
pub fn query_ivf_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &IvfIndex<T>,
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

/// Helper function to self query an IVF index
///
/// This function will generate a full kNN graph based on the internal data. To
/// accelerate the process, it will leverage the information on the Voronoi
/// cells under the hood and query nearby cells per given internal vector.
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built IVF index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search (defaults to √nlist, capped
///   at nlist)
///   Higher values improve recall at the cost of speed
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
///
/// ### Note
///
/// The distance metric is determined at index build time and cannot be changed
/// during querying.
pub fn query_ivf_self<T>(
    index: &IvfIndex<T>,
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

//////////
// SOAR //
//////////

/// Build a SOAR index
///
/// An IVF index in which every point is stored in two Voronoi cells rather than
/// one, with the second cell picked so it fails on different queries than the
/// first. See [`SoarRule`] for the available rules and what each is derived
/// for.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `nlist` - Number of clusters to create. Defaults to `sqrt(n)`. Spilling
///   pays off in the fine-cell regime, so larger values are worth trying here
///   in a way they are not for [`build_ivf_index`].
/// * `rule` - Optional secondary-assignment rule. Defaults to the
///   metric-appropriate choice: the published quadratic loss under cosine, the
///   shifted-point rule under squared Euclidean.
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
/// The `SoarIndex`.
///
/// ### References
///
/// Sun, Simcha, Simcha, Chern & Guo, arXiv:2404.00774, 2024 (SOAR)
pub fn build_soar_index<T>(
    mat: impl AnnMatrix<T>,
    nlist: Option<usize>,
    rule: Option<SoarRule>,
    k_means_params: Option<KMeansTrainingParams>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<SoarIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    SoarIndex::build(mat, metric, nlist, rule, k_means_params, seed, verbosity)
}

/// Helper function to query a given SOAR index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built SOAR index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search. Higher values improve recall at
///   the cost of speed
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
///
/// ### Note
///
/// The distance metric is determined at index build time and cannot be changed
/// during querying.
pub fn query_soar_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &SoarIndex<T>,
    k: usize,
    nprobe: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("SOAR index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, nprobe)
    })
}

/// Helper function to self query a SOAR index
///
/// This function will generate a full kNN graph based on the internal data,
/// using the same Voronoi-cell fast path as the plain IVF version.
///
/// ### Params
///
/// * `index` - Reference to the built SOAR index
/// * `k` - Number of neighbours to return
/// * `nprobe` - Number of clusters to search. Higher values improve recall at
///   the cost of speed
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
///
/// ### Note
///
/// The distance metric is determined at index build time and cannot be changed
/// during querying.
pub fn query_soar_self<T>(
    index: &SoarIndex<T>,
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

////////////
// KdTree //
////////////

/// Build a Kd-Tree forest index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean", "cosine" or "manhattan".
/// * `n_trees` - Number of trees to use to build the index
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `KdTreeIndex`, or an error if the sample count exceeds the `u32` id limit.
pub fn build_kd_tree_index<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    n_trees: usize,
    seed: usize,
    verbosity: Verbosity,
) -> Result<KdTreeIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    Ok(KdTreeIndex::new(mat, n_trees, metric, seed, verbosity))
}

/// Helper function to query a given Kd-Tree index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The KdTreeIndex to query
/// * `k` - Number of neighbours to return
/// * `search_budget` - Search budget (total items to examine)
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_kd_tree_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &KdTreeIndex<T>,
    k: usize,
    search_budget: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("KdForest index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, search_budget)
    })
}

/// Helper function to self query the Kd-Tree index
///
/// This function will generate a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `index` - The KdTreeIndex to query
/// * `k` - Number of neighbours to return
/// * `search_budget` - Search budget (total items to examine)
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_kd_tree_self<T>(
    index: &KdTreeIndex<T>,
    k: usize,
    search_budget: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    index.generate_knn(k, search_budget, return_dist, verbosity)
}

/////////
// LSH //
/////////

/// Build the LSH index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean" or "cosine". "manhatten" is
///   not supported.
/// * `num_tables` - Number of hash tables to use (with multi-probe, 4 to 8 is
///   usually enough)
/// * `bits_per_hash` - How many bits per hash, at most
///   [`crate::lsh::MAX_BITS_PER_HASH`]. Lower values (8)
///   usually yield better Recall with higher query time; higher values (16) have
///   worse Recall but faster query time
/// * `slot_bits` - How many bits each quantised projection contributes.
///   `None` picks 1 for cosine (sign of the projection, i.e. SimHash against
///   the median) and 2 for squared Euclidean, which needs more than a sign to
///   see vector magnitude.
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The ready LSH index for querying
pub fn build_lsh_index<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    num_tables: usize,
    bits_per_hash: usize,
    slot_bits: Option<usize>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<LSHIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    LSHIndex::new(
        mat,
        metric,
        num_tables,
        bits_per_hash,
        slot_bits,
        seed,
        verbosity,
    )
}

/// Helper function to query a given LSH index
///
/// This function will generate a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - The LSH index
/// * `k` - Number of neighbours to return
/// * `max_candidates` - Optional cap on the number of unique candidates scored
///   per query, across all tables and probes. Makes the querying faster at cost
///   of Recall.
/// * `nprobe` - Number of additional buckets to probe per table, ordered by how
///   close the query sits to each slot boundary.
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_lsh_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &LSHIndex<T>,
    k: usize,
    n_probe: usize,
    max_candidates: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel_with_flags("LSH index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, max_candidates, n_probe)
    })
}

/// Helper function to self query an LSH index
///
/// ### Params
///
/// * `index` - The LSH index
/// * `k` - Number of neighbours to return
/// * `max_candidates` - Optional cap on the number of unique candidates scored
///   per query, across all tables and probes. Makes the querying faster at cost
///   of Recall.
/// * `n_probe` - Optional number of additional buckets to probe per table.
///   Probes are ordered by how close the vector sits to each slot boundary.
///   Defaults to the number of projections per table, which is half of the
///   `2 * n_proj` single-slot shifts available.
/// * `return_dist` - Shall the distances be returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_lsh_self<T>(
    index: &LSHIndex<T>,
    k: usize,
    n_probe: Option<usize>,
    max_candidates: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
{
    let n_probe = n_probe.unwrap_or(index.num_projections());

    Ok(index.generate_knn(k, max_candidates, n_probe, return_dist, verbosity))
}

///////////////
// NNDescent //
///////////////

/// Build an NNDescent index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean", "cosine" or "manhatten".
/// * `delta` - Early stop criterium for the algorithm.
/// * `diversify_prob` - Bernoulli probability of pruning a redundant edge
///   per candidate/kept pair, applied post-descent to the forward+reverse
///   candidate pool per node. `0.0` disables pruning; `1.0` always prunes
///   when the RNG rule fires. Rows shorter than `k` after pruning are
///   topped up from the pruned tail so out-degree is preserved. Shapes only
///   the graph the query walks; `extract_knn` and NSG read the full kNN
///   graph either way.
/// * `k` - Number of neighbours for the k-NN graph (default 30).
/// * `max_iter` - Maximum iterations for the algorithm (default
///   `log2(n).round().max(5)`).
/// * `max_candidates` - Cap on sampled candidates per node per iteration
///   (default `k.min(60)`).
/// * `n_tree` - Random-projection trees seeding the graph (default
///   `5 + sqrt(n) / 20`, capped at 64).
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Return
///
/// The `NNDescent` index.
#[allow(clippy::too_many_arguments)]
pub fn build_nndescent_index<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    delta: T,
    diversify_prob: T,
    k: Option<usize>,
    max_iter: Option<usize>,
    max_candidates: Option<usize>,
    n_tree: Option<usize>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<NNDescent<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
    NNDescent<T>: ApplySortedUpdates<T>,
    NNDescent<T>: NNDescentQuery<T>,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_NND)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    NNDescent::new(
        mat,
        metric,
        k,
        max_candidates,
        max_iter,
        n_tree,
        delta,
        diversify_prob,
        seed,
        verbosity,
    )
}

/// Helper function to query a given NNDescent index
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built NNDescent index
/// * `k` - Number of neighbours to return
/// * `epsilon` - Search bound relaxation: the walk stops once no candidate
///   is within the current kth distance relaxed by `epsilon`. Higher
///   values improve recall at the cost of latency. `None` for the
///   default (`0.2`).
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
///
/// ### Note
///
/// The distance metric is determined at index build time and cannot be changed
/// during querying.
pub fn query_nndescent_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &NNDescent<T>,
    k: usize,
    epsilon: Option<T>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
    NNDescent<T>: ApplySortedUpdates<T>,
    NNDescent<T>: NNDescentQuery<T>,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("NNDescent index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, epsilon)
    })
}

/// Helper function to self query the NNDescent index
///
/// This function will generate a full kNN graph based on the internal data.
///
/// ### Params
///
/// * `index` - Reference to the built NNDescent index
/// * `k` - Number of neighbours to return
/// * `epsilon` - Search bound relaxation: the walk stops once no candidate
///   is within the current kth distance relaxed by `epsilon`. Higher
///   values improve recall at the cost of latency. `None` for the
///   default (`0.2`).
/// * `return_dist` - Shall the distances between the different points be
///   returned
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
///
/// ### Note
///
/// The distance metric is determined at index build time and cannot be changed
/// during querying.
pub fn query_nndescent_self<T>(
    index: &NNDescent<T>,
    k: usize,
    epsilon: Option<T>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
    NNDescent<T>: ApplySortedUpdates<T>,
    NNDescent<T>: NNDescentQuery<T>,
{
    index.generate_knn(k, epsilon, return_dist, verbosity)
}

/// Extract the kNN graph NN-Descent already built.
///
/// No search is performed: this reshapes the graph produced during
/// construction. [`query_nndescent_self`] runs a graph search per point instead,
/// which lifts recall at orders of magnitude more cost.
///
/// ### Params
///
/// * `index` - Reference to the built index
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
/// A tuple of `(knn_indices, optional distances)`, sorted by distance
/// ascending.
///
/// ### Note
///
/// Rows can be shorter than `k` where the descent never filled them, which the
/// query-based functions never produce.
pub fn extract_nndescent_knn<T>(
    index: &NNDescent<T>,
    k: Option<usize>,
    include_self: bool,
    return_dist: bool,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
    NNDescent<T>: ApplySortedUpdates<T>,
    NNDescent<T>: NNDescentQuery<T>,
{
    Ok(index.extract_knn(k, include_self, return_dist))
}

/// Build a kNN graph with NN-Descent and return only the graph.
///
/// Matrix in, graph out: the seeding trees are built in batches and dropped
/// once joined, and no forest, query graph or index is kept, so peak memory
/// stays near the vectors plus the graph. Use [`build_nndescent_index`] when
/// the graph also has to answer queries.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `dist_metric` - Distance metric: "euclidean", "cosine" or "manhattan".
/// * `params` - Optional [`NNDescentKnnParams`]; `None` uses the defaults
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The flat [`KnnGraph`], rows sorted by distance ascending.
pub fn build_knn_graph_nndescent<T>(
    mat: impl AnnMatrix<T>,
    dist_metric: &str,
    params: Option<NNDescentKnnParams>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<KnnGraph<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
    NNDescent<T>: ApplySortedUpdates<T>,
    NNDescent<T>: NNDescentQuery<T>,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_NND)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    Ok(NNDescent::knn_graph(
        mat.into_row_major(),
        metric,
        params.unwrap_or_default(),
        seed,
        verbosity,
    ))
}

////////////
// Vamana //
////////////

/// Build a Vamana index
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `r` - Maximum out-degree (edges per node).
/// * `l_build` - Beam width during construction.
/// * `l_build_pass1` - Beam width for the first pass, capped at `l_build`.
///   `None` picks the default, which is a small constant: a wide first pass is
///   both slower and worse. Pass `Some(l_build)` for symmetric passes.
/// * `alpha_pass1` - Pruning alpha for pass 1 (typically 1.0).
/// * `alpha_pass2` - Pruning alpha for pass 2 (typically 1.2–1.5).
/// * `dist_metric` - Distance metric: "euclidean", "cosine" or "manhatten".
/// * `seed` - Random seed for reproducibility.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The built `VamanaIndex`, or an error if the sample count exceeds the `u32` id
/// limit.
#[allow(clippy::too_many_arguments)]
pub fn build_vamana_index<T>(
    mat: impl AnnMatrix<T>,
    r: usize,
    l_build: usize,
    l_build_pass1: Option<usize>,
    alpha_pass1: f32,
    alpha_pass2: f32,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<VamanaIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
    VamanaIndex<T>: VamanaState<T>,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_U32)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    Ok(VamanaIndex::build(
        mat,
        metric,
        r,
        l_build,
        l_build_pass1,
        alpha_pass1,
        alpha_pass2,
        seed,
        verbosity,
    ))
}

/// Query a Vamana index with an external query matrix
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built index.
/// * `k` - Number of neighbours to return.
/// * `ef_search` - Optional beam width override. Defaults to 100 inside the
///   index if `None`.
/// * `return_dist` - Whether to return distances.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`.
pub fn query_vamana_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &VamanaIndex<T>,
    k: usize,
    ef_search: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
    VamanaIndex<T>: VamanaState<T>,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("Vamana index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, ef_search)
    })
}

/// Self-query a Vamana index to generate a full kNN graph
///
/// ### Params
///
/// * `index` - Reference to the built index.
/// * `k` - Number of neighbours to return.
/// * `ef_search` - Optional beam width override.
/// * `return_dist` - Whether to return distances.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`.
pub fn query_vamana_self<T>(
    index: &VamanaIndex<T>,
    k: usize,
    ef_search: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
    VamanaIndex<T>: VamanaState<T>,
{
    index.generate_knn(k, ef_search, return_dist, verbosity)
}

///////////
// PiPNN //
///////////

/// Build a PiPNN index
///
/// Partitions the data into overlapping leaves by randomised ball carving,
/// links every point to its nearest in-leaf neighbours via one GEMM per leaf,
/// prunes the candidates per node with HashPrune and finishes with a
/// RobustPrune. No beam searches during the build, and the result is
/// deterministic for a seed.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `params` - Build parameters; `None` for the defaults
/// * `dist_metric` - "euclidean" or "cosine"
/// * `seed` - Random seed
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The built index, or an error for Manhattan, a bad parameter or too many
/// samples (none, or 2^31 or more).
pub fn build_pipnn_index<T>(
    mat: impl AnnMatrix<T>,
    params: Option<PipnnParams>,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<PipnnIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    let mat = mat.into_row_major();
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });
    PipnnIndex::build(mat, metric, &params.unwrap_or_default(), seed, verbosity)
}

/// Query a PiPNN index
///
/// ### Params
///
/// * `query_mat` - Queries as samples x features. See [`AnnMatrix`].
/// * `index` - Reference to the built index.
/// * `k` - Number of neighbours to return.
/// * `ef_search` - Beam width; `None` for the default.
/// * `return_dist` - Whether to return distances.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`.
pub fn query_pipnn_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &PipnnIndex<T>,
    k: usize,
    ef_search: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("PiPNN index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, ef_search)
    })
}

/// Self-query a PiPNN index to generate a full kNN graph
///
/// Each search starts at the point itself rather than at the medoid.
///
/// ### Params
///
/// * `index` - Reference to the built index.
/// * `k` - Number of neighbours to return, the point itself included.
/// * `ef_search` - Beam width; `None` for the default.
/// * `return_dist` - Whether to return distances.
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`.
pub fn query_pipnn_self<T>(
    index: &PipnnIndex<T>,
    k: usize,
    ef_search: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat + ThreadLocalSearchState,
{
    index.generate_knn(k, ef_search, return_dist, verbosity)
}

/////////
// NSG //
/////////

/// Build an NSG index.
///
/// NSG (Navigating Spreading-out Graph) is a directed navigable graph
/// obtained by MRNG-pruning an approximate kNN graph and patching
/// connectivity via a DFS from a single navigating node. This entry point
/// builds the input kNN graph internally via NN-Descent.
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
/// * `knn_k` - Degree of the internal kNN graph (fed to NN-Descent)
/// * `dist_metric` - Distance metric: `"euclidean"`, `"cosine"`, or
///   `"manhattan"`
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The built [`NsgIndex`] on success.
#[allow(clippy::too_many_arguments)]
pub fn build_nsg_index<T>(
    mat: impl AnnMatrix<T>,
    r: usize,
    l_build: usize,
    c: usize,
    knn_k: usize,
    dist_metric: &str,
    seed: usize,
    verbosity: Verbosity,
) -> Result<NsgIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
    NsgIndex<T>: NsgState<T>,
    NNDescent<T>: ApplySortedUpdates<T> + NNDescentQuery<T>,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_NND)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    let params = NsgBuildParams::new(r, l_build, c, knn_k);
    NsgIndex::build(mat, metric, params, seed, verbosity)
}

/// Build an NSG index reusing an already-built NN-Descent index.
///
/// Avoids the cost of a second NN-Descent build when the caller already has
/// one. The `mat` argument must be the same matrix that was fed to
/// [`NNDescent::new`]; NSG re-flattens it into its own storage.
///
/// ### Params
///
/// * `nndescent_idx` - Reference to a pre-built NN-Descent index
/// * `r` - Maximum out-degree of the NSG graph
/// * `l_build` - Beam width for the per-node candidate search
/// * `c` - Cap on the candidate-set size before MRNG pruning
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The built [`NsgIndex`] on success.
#[allow(clippy::too_many_arguments)]
pub fn build_nsg_from_knn_index<T>(
    nndescent_idx: &NNDescent<T>,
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
    let params = NsgBuildParams::new(r, l_build, c, nndescent_idx.k);
    NsgIndex::build_from_nndescent(nndescent_idx, params, seed, verbosity)
}

/// Query an NSG index with an external query matrix.
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Optional beam width override. Defaults to `100` if `None`
/// * `return_dist` - Whether to return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`.
pub fn query_nsg_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &NsgIndex<T>,
    k: usize,
    ef_search: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
    NsgIndex<T>: NsgState<T>,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("NSG index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, ef_search)
    })
}

/// Self-query an NSG index to generate a full kNN graph.
///
/// ### Params
///
/// * `index` - Reference to the built index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Optional beam width override
/// * `return_dist` - Whether to return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`.
pub fn query_nsg_self<T>(
    index: &NsgIndex<T>,
    k: usize,
    ef_search: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
    NsgIndex<T>: NsgState<T>,
{
    index.generate_knn(k, ef_search, return_dist, verbosity)
}

/////////////////////////
// Relative NN-Descent //
/////////////////////////

/// Build a Relative NN-Descent (RNN-Descent) index.
///
/// Folds RNG-style pruning into the NN-Descent update loop so one pass
/// produces a search-ready graph. Paper defaults: `s=20`, `r=96`, `t1=4`,
/// `t2=15`.
///
/// ### Params
///
/// * `mat` - Input data as samples x features. Accepts a faer matrix, an
///   ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_samples, n_features)` tuple. See [`AnnMatrix`].
/// * `s` - Initial out-degree of the random seed graph
/// * `r` - Maximum per-node adjacency
/// * `t1` - Outer rounds
/// * `t2` - UpdateNeighbors passes per outer round
/// * `dist_metric` - Distance metric: `"euclidean"`, `"cosine"`, or
///   `"manhattan"`
/// * `n_trees` - Kd-forest size for query entry points. `None` picks a
///   dataset-scaled default `min(5 + n^0.25 / 2, 16)`.
/// * `seed` - Random seed for reproducibility
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// The built [`RnnDescentIndex`] on success.
#[allow(clippy::too_many_arguments)]
pub fn build_rnn_descent_index<T>(
    mat: impl AnnMatrix<T>,
    s: usize,
    r: usize,
    t1: usize,
    t2: usize,
    dist_metric: &str,
    n_trees: Option<usize>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<RnnDescentIndex<T>, AnnSearchErrors>
where
    T: AnnSearchFloat,
    RnnDescentIndex<T>: RnnDescentState<T> + ApplySortedUpdates<T>,
{
    let mat = mat.into_row_major();
    check_n_samples(mat.1, MAX_SAMPLES_NND)?;
    let metric = parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    });

    let params = RnnDescentBuildParams::new(s, r, t1, t2);
    RnnDescentIndex::build(mat, metric, params, n_trees, seed, verbosity)
}

/// Query an RNN-Descent index with an external query matrix.
///
/// ### Params
///
/// * `query_mat` - Query data as samples x features. Accepts a faer matrix,
///   an ndarray 2-D array (with the `ndarray` feature) or a row-major
///   `(&[T], n_queries, n_features)` tuple. See [`AnnMatrix`].
/// * `index` - Reference to the built index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Optional beam width override (defaults to `100`)
/// * `k_search` - Optional per-hop out-degree cap (default `min(32, R)`),
///   the paper's search-time `K` (Ono & Matsui 2023, Section 4.4)
/// * `return_dist` - Whether to return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`.
pub fn query_rnn_descent_index<T>(
    query_mat: impl AnnMatrix<T>,
    index: &RnnDescentIndex<T>,
    k: usize,
    ef_search: Option<usize>,
    k_search: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
    RnnDescentIndex<T>: RnnDescentState<T>,
{
    let (queries, nq, dim) = query_mat.into_row_major();

    query_parallel("RNNDescent index", nq, return_dist, verbosity, |i| {
        index.query(&queries[i * dim..(i + 1) * dim], k, ef_search, k_search)
    })
}

/// Self-query an RNN-Descent index for a full kNN graph.
///
/// ### Params
///
/// * `index` - Reference to the built index
/// * `k` - Number of neighbours to return
/// * `ef_search` - Optional beam width override
/// * `k_search` - Optional per-hop out-degree cap (default `min(32, R)`)
/// * `return_dist` - Whether to return distances
/// * `verbosity` - See [`Verbosity`]
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`.
pub fn query_rnn_descent_self<T>(
    index: &RnnDescentIndex<T>,
    k: usize,
    ef_search: Option<usize>,
    k_search: Option<usize>,
    return_dist: bool,
    verbosity: Verbosity,
) -> KnnOptionResult<T>
where
    T: AnnSearchFloat,
    RnnDescentIndex<T>: RnnDescentState<T>,
{
    index.generate_knn(k, ef_search, k_search, return_dist, verbosity)
}
