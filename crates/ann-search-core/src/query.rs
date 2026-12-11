//! Shared parallel query drivers and sample-count limits used by every
//! index family's `query_*` wrappers.

use rayon::prelude::*;

use crate::prelude::*;
use crate::utils::verbosity::QueryProgress;
use crate::utils::{fix_neg_dist, pack_knn_results};

////////////
// Helper //
////////////

/// Largest sample count the `u32`-id indices can address. `u32::MAX` is the
/// empty-slot sentinel, so it cannot be a valid id.
pub const MAX_SAMPLES_U32: usize = u32::MAX as usize - 1;

/// Largest sample count NN-Descent can address. It packs an is-new flag into
/// the top bit of the id and reserves `SENTINEL_PID` (see
/// `utils/nndescent_utils.rs`) for empty slots.
pub const MAX_SAMPLES_NND: usize = (u32::MAX >> 1) as usize - 1;

/// Helper function to execute parallel queries across samples
///
/// ### Params
///
/// * `name` - What is queried, as printed (`"HNSW index"`)
/// * `n_samples` - Number of samples to query
/// * `return_dist` - Whether to return distances alongside indices
/// * `verbosity` - Prints start, progress and end lines at `Normal`
/// * `query_fn` - Closure that takes a sample index and returns (indices,
///   distances)
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_parallel<T, F>(
    name: &'static str,
    n_samples: usize,
    return_dist: bool,
    verbosity: Verbosity,
    query_fn: F,
) -> KnnOptionResult<T>
where
    T: Send + num_traits::Zero + PartialOrd,
    F: Fn(usize) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> + Sync,
{
    query_parallel_init(
        name,
        n_samples,
        return_dist,
        verbosity,
        || (),
        |_, i| query_fn(i),
    )
}

/// Helper function to execute parallel queries across samples with per-thread
/// scratch
///
/// ### Params
///
/// * `name` - What is queried, as printed (`"HNSW index"`)
/// * `n_samples` - Number of samples to query
/// * `return_dist` - Whether to return distances alongside indices
/// * `verbosity` - Prints start, progress and end lines at `Normal`
/// * `init` - Creates one scratch value per rayon work split
/// * `query_fn` - Closure that takes the scratch and a sample index and
///   returns (indices, distances)
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
pub fn query_parallel_init<T, S, I, F>(
    name: &'static str,
    n_samples: usize,
    return_dist: bool,
    verbosity: Verbosity,
    init: I,
    query_fn: F,
) -> KnnOptionResult<T>
where
    T: Send + num_traits::Zero + PartialOrd,
    I: Fn() -> S + Sync + Send,
    F: Fn(&mut S, usize) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> + Sync,
{
    let progress = QueryProgress::new(name, n_samples, false, verbosity);

    let results: Vec<(Vec<usize>, Vec<T>)> = (0..n_samples)
        .into_par_iter()
        .map_init(init, |scratch, i| {
            let result = query_fn(scratch, i)?;
            progress.tick();
            Ok(result)
        })
        .collect::<Result<Vec<_>, AnnSearchErrors>>()?;
    progress.finish();

    Ok(pack_knn_results(results, return_dist))
}

/// Helper function to execute parallel queries with boolean flags
///
/// ### Params
///
/// * `name` - What is queried, as printed (`"HNSW index"`)
/// * `n_samples` - Number of samples to query
/// * `return_dist` - Whether to return distances alongside indices
/// * `verbosity` - Prints start, progress and end lines at `Normal`
/// * `query_fn` - Closure that takes a sample index and returns (indices,
///   distances, flag)
///
/// ### Returns
///
/// A tuple of `(knn_indices, optional distances)`
///
/// ### Note
///
/// This variant tracks boolean flags returned by the query function. If more
/// than 1% of queries return true flags, a warning is printed. Used primarily
/// for LSH queries where the flag indicates samples not represented in hash
/// buckets.
pub fn query_parallel_with_flags<T, F>(
    name: &'static str,
    n_samples: usize,
    return_dist: bool,
    verbosity: Verbosity,
    query_fn: F,
) -> KnnOptionResult<T>
where
    T: Send + num_traits::Zero + PartialOrd,
    F: Fn(usize) -> Result<(Vec<usize>, Vec<T>, bool), AnnSearchErrors> + Sync,
{
    let progress = QueryProgress::new(name, n_samples, false, verbosity);

    let results: Vec<(Vec<usize>, Vec<T>, bool)> = (0..n_samples)
        .into_par_iter()
        .map(|i| {
            let result = query_fn(i)?;
            progress.tick();
            Ok(result)
        })
        .collect::<Result<Vec<_>, AnnSearchErrors>>()?;
    progress.finish();

    let mut random: usize = 0;
    let mut indices: Vec<Vec<usize>> = Vec::with_capacity(results.len());
    let mut distances: Vec<Vec<T>> = Vec::with_capacity(results.len());

    for (idx, dist, rnd) in results {
        if rnd {
            random += 1;
        }
        indices.push(idx);
        distances.push(dist);
    }

    if (random as f32) / (n_samples as f32) >= 0.01 {
        println!("[WARNING] More than 1% of samples were not represented in the buckets. Please verify the underlying data.");
    }

    if return_dist {
        let mut distances = Some(distances);
        fix_neg_dist(&mut distances);
        Ok((indices, distances))
    } else {
        Ok((indices, None))
    }
}
