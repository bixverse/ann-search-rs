//! All types of utilities of this crate. From SIMD-accelerated distance
//! calculations, to highly optimised k-means clustering to structure to be
//! kept on the heap, shared traits, etd.

pub mod ball_carving;
pub mod e_means;
pub mod gemm;
pub mod graph_utils;
pub mod hash_prune;
pub mod heap_structs;
pub mod hnsw_graph;
pub mod input;
pub mod k_means_utils;
pub mod nndescent_utils;
pub mod parallelism;
pub mod rp_forest;
pub mod staging;
pub mod traits;
pub mod tree_utils;
pub mod verbosity;

pub use ann_search_simd as dist;
pub use ann_search_simd::prefetch_read;

use faer::MatRef;
use faer::RowRef;
use num_traits::{Float, FromPrimitive, ToPrimitive};
use rand::rngs::StdRng;
use rand::Rng;
use rand::SeedableRng;
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use std::borrow::Cow;
use std::collections::BinaryHeap;
use std::iter::Sum;

use crate::prelude::*;

////////////
// Consts //
////////////

/// `2^64 / phi`, the SplitMix64 increment and Fibonacci-hashing multiplier.
/// Odd, so multiplying by it is a bijection on `u64` that spreads nearby
/// integers (seeds, ids, slot indices) across the whole range.
pub const SEED_MIX: u64 = 0x9E37_79B9_7F4A_7C15;

/// `2^32 / phi`, the 32-bit counterpart of [`SEED_MIX`].
pub const SEED_MIX_32: u32 = 0x9E37_79B9;

/////////////
// Helpers //
/////////////

/// Clamp negative distances to zero, in place.
///
/// Every metric in this crate has a non-negative range, so a value below zero
/// is always roundoff rather than a real distance and no metric check is needed
/// to decide that. Cosine is the one that produces them: `1 - dot / (|x| |y|)`
/// for a point against itself rounds the ratio just above 1 and lands one `f32`
/// ulp under zero. The GPU reductions drift a little further than the CPU ones.
///
/// The scan is over the `k` values a query returns, against the `n` distances
/// the search computed to find them, so it costs nothing worth measuring.
/// Doing it here rather than inside the distance kernels keeps it out of the
/// hot loop.
///
/// Worth keeping: one negative entry makes scikit-learn reject an entire
/// precomputed distance matrix, so a kNN graph handed to `DBSCAN` or a
/// `KNeighborsTransformer` is invalid without this.
///
/// Query paths that build their results as `Vec<(Vec<usize>, Vec<T>)>` should
/// call [`crate::utils::pack_knn_results`] instead, which applies this on the
/// way through. This one is for the paths that already hold an `Option<Vec<Vec<T>>>`.
///
/// ### Params
///
/// * `distances` - Per-query distance rows, or `None` when the caller asked
///   for indices only
pub fn fix_neg_dist<T>(distances: &mut Option<Vec<Vec<T>>>)
where
    T: num_traits::Zero + PartialOrd,
{
    let Some(rows) = distances else {
        return;
    };
    for row in rows.iter_mut() {
        for d in row.iter_mut() {
            if *d < T::zero() {
                *d = T::zero();
            }
        }
    }
}

/// Compute the L2 norm of a row reference
///
/// ### Params
///
/// * `row` - Row for which to calculate L2 norm
///
/// ### Returns
///
/// L2 norm
#[inline(always)]
pub fn compute_norm_row<T>(row: RowRef<T>) -> T
where
    T: Float + SimdDistance,
{
    // optimised unsafe path
    if row.col_stride() == 1 {
        let slice = unsafe { std::slice::from_raw_parts(row.as_ptr(), row.ncols()) };
        return T::calculate_l2_norm(slice);
    }
    // clone and use SIMD
    let vec: Vec<T> = row.iter().cloned().collect();
    T::calculate_l2_norm(&vec)
}

/// Parse a metric name, falling back to squared Euclidean with a warning.
///
/// ### Params
///
/// * `dist_metric` - Metric name, see [`parse_ann_dist`]
///
/// ### Returns
///
/// The metric
pub fn metric_or_default(dist_metric: &str) -> Dist {
    parse_ann_dist(dist_metric).unwrap_or_else(|| {
        println!("[WARNING] Weird string used for distance metric. Using default squared Euclidean distance");
        Dist::default()
    })
}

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
pub fn row_to_cow<T: Clone>(row: RowRef<'_, T>) -> Cow<'_, [T]> {
    match row.try_as_row_major() {
        Some(contiguous) => Cow::Borrowed(contiguous.as_slice()),
        None => Cow::Owned(row.iter().cloned().collect()),
    }
}

/// Row-wise L2 norms, needed by cosine only.
///
/// ### Params
///
/// * `rows` - Row-major rows
/// * `dim` - Row length
/// * `metric` - Metric of the index
///
/// ### Returns
///
/// One norm per row for cosine, empty otherwise
pub fn cosine_row_norms<T: SimdDistance>(rows: &[T], dim: usize, metric: Dist) -> Vec<T> {
    if metric != Dist::Cosine {
        return Vec::new();
    }
    rows.chunks_exact(dim).map(T::calculate_l2_norm).collect()
}

/// Pack per-query results into the crate's `KnnOptionResult` shape
///
/// Applies [`fix_neg_dist`] on the way through, so every query path funnelling
/// through here returns non-negative distances.
///
/// ### Params
///
/// * `results` - Per-query `(indices, distances)` pairs
/// * `return_dist` - Whether the distances are kept
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn pack_knn_results<T>(
    results: Vec<(Vec<usize>, Vec<T>)>,
    return_dist: bool,
) -> (Vec<Vec<usize>>, Option<Vec<Vec<T>>>)
where
    T: num_traits::Zero + PartialOrd,
{
    if return_dist {
        let (indices, distances): (Vec<Vec<usize>>, Vec<Vec<T>>) = results.into_iter().unzip();
        let mut distances = Some(distances);
        fix_neg_dist(&mut distances);
        (indices, distances)
    } else {
        (results.into_iter().map(|(idx, _)| idx).collect(), None)
    }
}

/// Type alias for flattened structure
pub type FlattenData<T> = (Vec<T>, usize, usize);

/// Flatten a matrix to a vector
///
/// ### Params
///
/// * `mat` - Matrix reference to flatten
///
/// ### Returns
///
/// The flatten vector
pub fn matrix_to_flat<T>(mat: MatRef<T>) -> FlattenData<T>
where
    T: Float,
{
    let n = mat.nrows();
    let dim = mat.ncols();
    let len = n * dim;

    let mut out = Vec::<T>::with_capacity(len);
    let ptr = out.as_mut_ptr();

    for j in 0..dim {
        let col = mat.col(j);
        for i in 0..n {
            unsafe {
                ptr.add(i * dim + j).write(col[i]);
            }
        }
    }
    unsafe {
        out.set_len(len);
    }

    (out, n, dim)
}

/// Gather rows in place: afterwards row `i` holds what was row `order[i]`.
///
/// Follows the permutation's cycles with one row of scratch, so peak memory
/// stays at the buffer itself rather than doubling it as a gather into a new
/// buffer would. Sequential, since each step of a cycle depends on the last.
///
/// ### Params
///
/// * `data` - Flattened row-major rows, `order.len() * dim` elements
/// * `dim` - Elements per row
/// * `order` - Source row for each output row; must be a permutation
pub fn permute_rows_in_place<T: Copy>(data: &mut [T], dim: usize, order: &[u32]) {
    let n = order.len();
    debug_assert_eq!(data.len(), n * dim);
    if dim == 0 {
        return;
    }
    let mut done = vec![false; n];
    let mut scratch: Vec<T> = Vec::with_capacity(dim);
    for start in 0..n {
        if done[start] || order[start] as usize == start {
            continue;
        }
        scratch.clear();
        scratch.extend_from_slice(&data[start * dim..(start + 1) * dim]);
        let mut dst = start;
        loop {
            done[dst] = true;
            let src = order[dst] as usize;
            if src == start {
                data[dst * dim..(dst + 1) * dim].copy_from_slice(&scratch);
                break;
            }
            data.copy_within(src * dim..(src + 1) * dim, dst * dim);
            dst = src;
        }
    }
}

/// Split a flat device result into rows, dropping unfilled slots.
///
/// ### Params
///
/// * `idx` - Flat `n_queries * k` neighbour ids; anything from `n` up marks an
///   unfilled slot
/// * `dist` - The matching distances. Rounding can put a self-distance just
///   under zero, so they are clamped.
/// * `k` - Slots per query
/// * `n` - Indexed rows
///
/// ### Returns
///
/// `(indices, distances)` per query
pub fn unpack_knn_rows<T>(
    idx: &[u32],
    dist: &[T],
    k: usize,
    n: usize,
) -> (Vec<Vec<usize>>, Vec<Vec<T>>)
where
    T: Copy + Send + Sync + num_traits::Zero + PartialOrd,
{
    let (mut indices, mut distances) = (Vec::new(), Vec::new());
    idx.par_chunks_exact(k)
        .zip(dist.par_chunks_exact(k))
        .map(|(ir, dr)| {
            let (mut i, mut d) = (Vec::with_capacity(k), Vec::with_capacity(k));
            for (&id, &v) in ir.iter().zip(dr) {
                if (id as usize) < n {
                    i.push(id as usize);
                    d.push(if v < T::zero() { T::zero() } else { v });
                }
            }
            (i, d)
        })
        .unzip_into_vecs(&mut indices, &mut distances);
    (indices, distances)
}

/// Map stored ids to input ids in every result row.
///
/// ### Params
///
/// * `rows` - Neighbour ids per query, stored ids on entry, input ids after
/// * `new_to_old` - Input id of each stored row
pub fn ids_to_input(rows: &mut [Vec<usize>], new_to_old: &[u32]) {
    rows.par_iter_mut().for_each(|row| {
        row.iter_mut().for_each(|id| *id = new_to_old[*id] as usize);
    });
}

/// Store rows in the order the first partition of an index lists them, so
/// scanning one of its leaves reads neighbouring memory.
///
/// ### Params
///
/// * `vectors` - Row-major rows, permuted in place
/// * `norms` - Row norms, permuted alongside; may be empty
/// * `dim` - Row length
/// * `n` - Number of rows
/// * `members` - Row ids of every partition back to back, rewritten to the new
///   ids. The first `n` must hold each row exactly once
///
/// ### Returns
///
/// Input id of each stored row
pub fn reorder_to_partition<T: Copy>(
    vectors: &mut [T],
    norms: &mut [T],
    dim: usize,
    n: usize,
    members: &mut [u32],
) -> Vec<u32> {
    let new_to_old = members[..n].to_vec();
    let old_to_new = invert_permutation(&new_to_old);
    permute_rows_in_place(vectors, dim, &new_to_old);
    if !norms.is_empty() {
        permute_rows_in_place(norms, 1, &new_to_old);
    }
    members
        .par_iter_mut()
        .for_each(|id| *id = old_to_new[*id as usize]);
    new_to_old
}

/// Invert a row permutation.
///
/// ### Params
///
/// * `new_to_old` - Input id of each stored row; must be a permutation
///
/// ### Returns
///
/// Stored id of each input row
pub fn invert_permutation(new_to_old: &[u32]) -> Vec<u32> {
    let mut old_to_new = vec![0u32; new_to_old.len()];
    for (new, &old) in new_to_old.iter().enumerate() {
        old_to_new[old as usize] = new as u32;
    }
    old_to_new
}

/// Move per-row results from stored order to input order.
///
/// ### Params
///
/// * `rows` - One result per stored row
/// * `new_to_old` - Input id of each stored row; must be a permutation
///
/// ### Returns
///
/// The results, one per input row
pub fn rows_to_input_order<R: Default>(rows: Vec<R>, new_to_old: &[u32]) -> Vec<R> {
    let mut out: Vec<R> = std::iter::repeat_with(R::default)
        .take(rows.len())
        .collect();
    for (row, &old) in rows.into_iter().zip(new_to_old) {
        out[old as usize] = row;
    }
    out
}

/// Copy the given rows into one contiguous row-major block.
///
/// ### Params
///
/// * `data` - Flattened row-major rows
/// * `dim` - Elements per row
/// * `ids` - Rows to copy, in order
/// * `out` - Cleared, then filled with `ids.len() * dim` elements
pub fn gather_rows_into<T: Copy>(data: &[T], dim: usize, ids: &[u32], out: &mut Vec<T>) {
    out.clear();
    out.reserve(ids.len() * dim);
    for &i in ids {
        out.extend_from_slice(&data[i as usize * dim..(i as usize + 1) * dim]);
    }
}

/// Guard against datasets the `u32` ids cannot address
///
/// ### Params
///
/// * `n` - Number of samples
/// * `max` - Largest supported number of samples
///
/// ### Returns
///
/// `Ok(())` if `n <= max`, otherwise [`AnnSearchErrors::TooManySamples`].
pub fn check_n_samples(n: usize, max: usize) -> Result<(), AnnSearchErrors> {
    if n > max {
        return Err(AnnSearchErrors::TooManySamples { n, max });
    }
    Ok(())
}

////////////////
// Validation //
////////////////

/// Trait for validation of the approximate nearest neighbour searches. This
/// will do an exhaustive search on a small subset and compare the `Recall@k`
/// against the internal query function of the index.
pub trait KnnValidation<T>: VectorDistance<T>
where
    T: Float + FromPrimitive + ToPrimitive + Send + Sync + Sum + SimdDistance,
{
    /// Query for validation purposes
    ///
    /// * `query_vec` - The query Vec for which to do the exhaustive search
    ///   for.
    /// * `k` - Number of neighbours to return
    fn query_for_validation(
        &self,
        query_vec: &[T],
        k: usize,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors>;

    /// Returns number of samples
    ///
    /// ### Returns
    ///
    /// The number of samples stored in the index
    fn n(&self) -> usize;

    /// Returns the dimensionality of index
    ///
    /// ### Returns
    ///
    /// The dimensionality of the index
    fn dim(&self) -> usize;

    /// Returns the Distance metric
    ///
    /// ### Returns
    ///
    /// The Dist metric.
    fn metric(&self) -> Dist;

    /// Return the original indices
    ///
    /// Needed for situations where the index remaps the data
    ///
    /// ### Returns
    ///
    /// The original indices of the index
    fn original_ids(&self) -> &[u32];

    /// Exhaustive search for ground truth
    ///
    /// ### Params
    ///
    /// * `query_vec` - The query Vec for which to do the exhaustive search
    ///   for.
    /// * `k` - Number of neighbours to return
    ///
    /// ### Returns
    ///
    /// Tuple of `(indices, dist)`
    fn exhaustive_query(
        &self,
        query_vec: &[T],
        k: usize,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        let n_vectors = self.n();
        let k = k.min(n_vectors);
        let mut heap: BinaryHeap<(OrderedFloat<T>, usize)> = BinaryHeap::with_capacity(k + 1);

        match self.metric() {
            Dist::SquaredEuclidean => {
                for idx in 0..n_vectors {
                    let dist = self.euclidean_distance_to_query(idx, query_vec);

                    if heap.len() < k {
                        heap.push((OrderedFloat(dist), idx));
                    } else if dist < heap.peek().unwrap().0 .0 {
                        heap.pop();
                        heap.push((OrderedFloat(dist), idx));
                    }
                }
            }
            Dist::Cosine => {
                let query_norm = query_vec
                    .iter()
                    .map(|v| *v * *v)
                    .fold(T::zero(), |a, b| a + b)
                    .sqrt();

                for idx in 0..n_vectors {
                    let dist = self.cosine_distance_to_query(idx, query_vec, query_norm);

                    if heap.len() < k {
                        heap.push((OrderedFloat(dist), idx));
                    } else if dist < heap.peek().unwrap().0 .0 {
                        heap.pop();
                        heap.push((OrderedFloat(dist), idx));
                    }
                }
            }
            Dist::Manhattan => {
                for idx in 0..n_vectors {
                    let dist = self.manhattan_distance_to_query(idx, query_vec);

                    if heap.len() < k {
                        heap.push((OrderedFloat(dist), idx));
                    } else if dist < heap.peek().unwrap().0 .0 {
                        heap.pop();
                        heap.push((OrderedFloat(dist), idx));
                    }
                }
            }
        }

        let mut results: Vec<_> = heap.into_iter().collect();
        results.sort_unstable_by_key(|&(dist, _)| dist);

        let (distances, indices): (Vec<_>, Vec<_>) = results
            .into_iter()
            .map(|(OrderedFloat(dist), idx)| (dist, self.original_ids()[idx] as usize))
            .unzip();

        Ok((indices, distances))
    }

    /// Validation function for the index
    ///
    /// ### Params
    ///
    /// * `k` - Number of neighbours to return
    /// * `seed` - Seed for reproducibility
    /// * `no_samples` - Optional number of samples to. Otherwise defaults to
    ///   `1000` or n, whichever is smaller.
    ///
    /// ### Returns
    ///
    /// Recall@k for a subset of queried samples.
    fn validate_index(
        &self,
        k: usize,
        seed: usize,
        no_samples: Option<usize>,
    ) -> Result<f64, AnnSearchErrors> {
        let no_samples = no_samples.unwrap_or(1000).min(self.n());
        let mut rng = StdRng::seed_from_u64(seed as u64);

        let query_indices: Vec<usize> = (0..no_samples)
            .map(|_| rng.random_range(0..self.n()))
            .collect();

        let mut total_recall = 0.0;

        for &query_idx in &query_indices {
            let start = query_idx * KnnValidation::dim(self);
            let query_vec = &self.vectors_flat()[start..start + KnnValidation::dim(self)];

            let (approx_indices, _) = self.query_for_validation(query_vec, k)?;
            let (true_indices, _) = self.exhaustive_query(query_vec, k)?;

            let approx_set: FxHashSet<_> = approx_indices.into_iter().collect();
            let matches = true_indices
                .iter()
                .filter(|idx| approx_set.contains(idx))
                .count();

            total_recall += matches as f64 / k as f64;
        }

        Ok(total_recall / no_samples as f64)
    }
}

//////////////////////////
// Dimension validation //
//////////////////////////

/// Helper function to validate the dimensions
///
/// ### Params
///
/// * `query_dim` - Dimensionality of the queries
/// * `index_dim` - Dimensionality of the index
///
/// ### Returns
///
/// `Result<(), AnnSearchErrors::DimensionMismatch>`
pub fn validate_dim(query_dim: usize, index_dim: usize) -> Result<(), AnnSearchErrors> {
    if query_dim != index_dim {
        Err(AnnSearchErrors::DimensionMismatch {
            index_dim,
            query_dim,
        })
    } else {
        Ok(())
    }
}

/// Trait to check dimension mismatches
pub trait DimensionValidation {
    /// Returns the dimensionality of the index
    ///
    /// ### Returns
    ///
    /// Dimensionality of the index
    fn dim(&self) -> usize;

    /// Returns an error upon dimension mismatch
    ///
    /// ### Params
    ///
    /// * `query_dim` - The dimensionality of the error
    ///
    /// ### Returns
    ///
    /// An error upon dimension mismatch
    fn check_dim(&self, query_dim: usize) -> Result<(), AnnSearchErrors> {
        if query_dim != self.dim() {
            return Err(AnnSearchErrors::DimensionMismatch {
                index_dim: self.dim(),
                query_dim,
            });
        }

        Ok(())
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use rand::seq::SliceRandom;

    #[test]
    fn test_permute_rows_in_place_matches_gather() {
        let (n, dim) = (1_000, 3);
        let data: Vec<f32> = (0..n * dim).map(|v| v as f32).collect();
        let mut order: Vec<u32> = (0..n as u32).collect();
        order.shuffle(&mut StdRng::seed_from_u64(42));

        let expected: Vec<f32> = order
            .iter()
            .flat_map(|&src| data[src as usize * dim..(src as usize + 1) * dim].to_vec())
            .collect();
        let mut got = data.clone();
        permute_rows_in_place(&mut got, dim, &order);
        assert_eq!(got, expected);
    }
}
