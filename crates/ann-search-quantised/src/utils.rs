//! Helpers shared by the quantised index families.

use ann_search_core::utils::k_means_utils::{assign_all_parallel, sample_vectors, train_centroids};
use faer::RowRef;
use faer_traits::ComplexField;
use num_traits::Float;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BinaryHeap;
use std::time::Instant;
use thousands::*;

use crate::prelude::*;

/// Training rows per centroid for k-means. The usual FAISS rule: enough to
/// place a centroid, more only costs build time.
pub(crate) const TRAIN_PER_CENTROID: usize = 256;

/// Upper limit on the k-means training sample.
pub(crate) const MAX_TRAIN: usize = 250_000;

/// View a matrix row as a slice, copying only when it is not contiguous.
///
/// ### Params
///
/// * `row` - Row reference
///
/// ### Returns
///
/// The row's elements
#[inline]
pub(crate) fn row_to_cow<T: Clone>(row: RowRef<'_, T>) -> Cow<'_, [T]> {
    match row.try_as_row_major() {
        Some(contiguous) => Cow::Borrowed(contiguous.as_slice()),
        None => Cow::Owned(row.iter().cloned().collect()),
    }
}

/// Resolve the number of cells to probe.
///
/// ### Params
///
/// * `nprobe` - Requested cells, `sqrt(nlist)` when `None`
/// * `nlist` - Number of cells in the index
///
/// ### Returns
///
/// Cells to probe, at most `nlist`
#[inline]
pub(crate) fn resolve_nprobe(nprobe: Option<usize>, nlist: usize) -> usize {
    nprobe
        .unwrap_or_else(|| ((nlist as f64).sqrt() as usize).max(1))
        .min(nlist)
}

/// Sample training rows and run k-means on them.
///
/// ### Params
///
/// * `rows` - Row-major rows, `n * dim`
/// * `dim` - Row length
/// * `n` - Number of rows
/// * `nlist` - Number of centroids
/// * `metric` - Metric to cluster under
/// * `k_means_params` - K-means parameters, defaults when `None`
/// * `seed` - Random seed
/// * `verbosity` - Prints one timed stage line at `Detailed`
///
/// ### Returns
///
/// `(centroids, training rows)`, both row-major
#[allow(clippy::too_many_arguments)]
pub(crate) fn train_ivf_centroids<T>(
    rows: &[T],
    dim: usize,
    n: usize,
    nlist: usize,
    metric: &Dist,
    k_means_params: Option<KMeansTrainingParams>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<(Vec<T>, Vec<T>), AnnSearchErrors>
where
    T: AnnSearchFloat + ComplexField,
{
    let n_train = (TRAIN_PER_CENTROID * nlist).min(MAX_TRAIN).min(n).max(1);
    let (training, _) = sample_vectors(rows, dim, n, n_train, seed);
    let centroids = train_centroids_logged(
        &training,
        dim,
        nlist,
        metric,
        k_means_params,
        seed,
        verbosity,
    )?;
    Ok((centroids, training))
}

/// Run k-means and print the timed stage line of the parent build.
///
/// ### Params
///
/// * `training` - Row-major training rows
/// * `dim` - Row length
/// * `nlist` - Number of centroids
/// * `metric` - Metric to cluster under
/// * `k_means_params` - K-means parameters, defaults when `None`
/// * `seed` - Random seed
/// * `verbosity` - Prints the stage line at `Detailed`
///
/// ### Returns
///
/// Row-major centroids, `nlist * dim`
pub(crate) fn train_centroids_logged<T>(
    training: &[T],
    dim: usize,
    nlist: usize,
    metric: &Dist,
    k_means_params: Option<KMeansTrainingParams>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<Vec<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + ComplexField,
{
    let n_train = training.len() / dim;
    let start = Instant::now();
    let centroids = train_centroids(
        training,
        dim,
        n_train,
        nlist,
        metric,
        k_means_params,
        seed,
        Verbosity::Quiet,
    )?;
    if verbosity.detailed_verbosity() {
        println!(
            " Trained k-means ({} centroids, {} samples) in {:.2?}",
            nlist.separate_with_underscores(),
            n_train.separate_with_underscores(),
            start.elapsed()
        );
    }
    Ok(centroids)
}

/// Score a run of ids and keep the `k` smallest.
///
/// ### Params
///
/// * `ids` - Ids to score
/// * `k` - Number of ids to keep
/// * `score` - Distance of an id
///
/// ### Returns
///
/// Unsorted max-heap of `(distance, id)`. Callers sort it themselves, as they
/// break ties differently.
#[inline]
pub(crate) fn top_k_heap<T: AnnSearchFloat>(
    ids: impl Iterator<Item = usize>,
    k: usize,
    score: impl Fn(usize) -> T,
) -> BinaryHeap<(OrderedFloat<T>, usize)> {
    let mut heap = BinaryHeap::with_capacity(k + 1);
    for id in ids {
        let dist = score(id);
        if heap.len() < k {
            heap.push((OrderedFloat(dist), id));
        } else if dist < heap.peek().unwrap().0 .0 {
            heap.pop();
            heap.push((OrderedFloat(dist), id));
        }
    }
    heap
}

/// Turn training rows into residuals against their nearest centroid.
///
/// Squared Euclidean on these residuals also orders cosine, since
/// `|q - v|^2 = 2 (1 - <q, v>)` on unit rows.
///
/// ### Params
///
/// * `rows` - Row-major rows, overwritten in place; unit length for cosine
/// * `dim` - Row length
/// * `centroids` - Row-major centroids, unit length for cosine
/// * `nlist` - Number of centroids
/// * `metric` - Metric to assign under
///
/// ### Returns
///
/// The residuals
pub(crate) fn into_residuals<T>(
    mut rows: Vec<T>,
    dim: usize,
    centroids: &[T],
    nlist: usize,
    metric: &Dist,
) -> Vec<T>
where
    T: AnnSearchFloat + ComplexField,
{
    let n = rows.len() / dim;
    let assignments = assign_all_parallel(
        &rows,
        &vec![T::one(); n],
        dim,
        n,
        centroids,
        &vec![T::one(); nlist],
        nlist,
        metric,
    );
    rows.par_chunks_mut(dim)
        .zip(assignments.par_iter())
        .for_each(|(row, &c)| {
            let centroid = &centroids[c as usize * dim..(c as usize + 1) * dim];
            row.iter_mut().zip(centroid).for_each(|(x, &c)| *x -= c);
        });
    rows
}

/// Normalise rows to unit length in place; near-zero rows are left alone.
///
/// ### Params
///
/// * `rows` - Row-major rows
/// * `dim` - Row length
pub(crate) fn normalise_rows<T: AnnSearchFloat>(rows: &mut [T], dim: usize) {
    rows.par_chunks_mut(dim).for_each(|row| {
        let norm = compute_l2_norm(row);
        if norm > T::epsilon() {
            row.iter_mut().for_each(|x| *x /= norm);
        }
    });
}

/// Copy a query, normalised to unit length under cosine.
///
/// ### Params
///
/// * `query` - Query vector
/// * `metric` - Metric of the index
///
/// ### Returns
///
/// The copy; a near-zero query is left as it is
pub(crate) fn normalised_query<T>(query: &[T], metric: Dist) -> Vec<T>
where
    T: Float + SimdDistance,
{
    let mut query = query.to_vec();
    if metric == Dist::Cosine {
        let norm = compute_l2_norm(&query);
        if norm > T::epsilon() {
            query.iter_mut().for_each(|x| *x = *x / norm);
        }
    }
    query
}
