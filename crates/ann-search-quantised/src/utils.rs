//! Helpers shared by the quantised index families.

use ann_search_core::utils::k_means_utils::assign_all_parallel;
use faer_traits::ComplexField;
use num_traits::Float;
use rayon::prelude::*;
use std::collections::BinaryHeap;

use crate::prelude::*;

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
