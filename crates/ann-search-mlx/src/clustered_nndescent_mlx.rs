//! Batched NN-Descent on MLX, the counterpart of
//! `ann_search_gpu::clustered_nndescent_gpu`.
//!
//! k-means on a subsample gives the cluster centres, oversized clusters are
//! split, every point joins its nearest cluster and, while that cluster has
//! room, its second nearest. NN-Descent
//! runs on one cluster at a time and the subgraphs merge on the host. The
//! partition and the merge are shared with the wgpu path in
//! [`ann_search_cpu::knn_partition`].

use rayon::prelude::*;
use std::time::Instant;
use thousands::*;

use crate::ffi::{clear_cache, max_buffer_length, memory_budget, Stream};
use crate::k_means_mlx::train_centroids_mlx;
use crate::nndescent_mlx::{
    build_knn_graph_mlx, nndescent_core_mlx, KnnGraphMlx, NnDescentCfgMlx, NndOutputMlx,
    DEFAULT_DELTA, DEFAULT_MAX_ITERS, DEFAULT_RHO, MLX_MAX_PROPOSALS,
};
use crate::prelude::*;
use ann_search_core::utils::k_means_utils::sample_vectors;
use ann_search_cpu::knn_partition::*;
use ann_search_core::utils::rp_forest::default_forest_trees;
use ann_search_core::utils::verbosity::BuildLog;
use ann_search_core::utils::SEED_MIX_32;

////////////
// Params //
////////////

/// Knobs specific to the batched MLX build.
///
/// The NN-Descent knobs themselves are passed separately, unchanged from the
/// unbatched path.
#[derive(Clone, Copy, Debug)]
pub struct ClusteredBuildParamsMlx {
    /// Clusters to start the partition from. `None` derives it from the
    /// device's largest buffer and recommended working set via
    /// [`plan_cluster_count_mlx`] and splits any cluster that outgrows it. `Some(c)` is taken as given: the membership
    /// cap and the split target are sized from `c`, not from the device, so
    /// the caller guarantees that `n_assign * n / c` points (plus headroom)
    /// fit one buffer. `Some(1)` runs the unbatched build.
    pub n_clusters: Option<usize>,
    /// Fraction of the dataset (and of a split cluster) used to train the
    /// centroids.
    pub sample_frac: f32,
    /// Clusters each point joins at most; a further membership is dropped
    /// when that cluster is full. 1 disables the overlap.
    pub n_assign: usize,
    /// k-means parameters. `None` takes [`KMeansTrainingParams::default`]
    /// (e-means).
    pub kmeans: Option<KMeansTrainingParams>,
}

impl ClusteredBuildParamsMlx {
    /// Generate a new instance of self
    ///
    /// ### Params
    ///
    /// * `n_clusters` - Clusters to start from; `None` plans from the device,
    ///   `Some` is the caller's guarantee that the clusters fit
    /// * `sample_frac` - Fraction of the dataset used to train the centroids
    /// * `n_assign` - Clusters each point joins at most
    /// * `kmeans` - Optional [`KMeansTrainingParams`]
    ///
    /// ### Returns
    ///
    /// [`ClusteredBuildParamsMlx`]
    pub fn new(
        n_clusters: Option<usize>,
        sample_frac: f32,
        n_assign: usize,
        kmeans: Option<KMeansTrainingParams>,
    ) -> Self {
        Self {
            n_clusters,
            sample_frac,
            n_assign,
            kmeans,
        }
    }
}

/// Default implementation for [ClusteredBuildParamsMlx]
impl Default for ClusteredBuildParamsMlx {
    fn default() -> Self {
        Self::new(None, DEFAULT_SAMPLE_FRAC, DEFAULT_N_ASSIGN, None)
    }
}

//////////////
// Planning //
//////////////

/// Share of the working set the estimated memory of an unbatched build may
/// use. The estimate leaves out the smaller buffers, and other programs need
/// memory too.
const BUILD_MEMORY_FRACTION: f64 = 0.85;

/// Share of the working set one cluster may use at its largest.
///
/// The vectors and the merged graph of the whole dataset stay in the same
/// memory while the clusters build. Not tuned.
const CLUSTER_MEMORY_FRACTION: f64 = 0.5;

/// Bytes of the largest single MLX buffer NN-Descent allocates for `m` points.
///
/// The candidates are the padded vectors, one graph plane and one proposal
/// plane. MLX does not split the proposals into passes, so the proposal plane
/// is `MLX_MAX_PROPOSALS` entries per point and usually the largest.
///
/// ### Params
///
/// * `m` - Points in the cluster
/// * `dim` - Embedding dimensionality, before padding
/// * `build_k` - NN-Descent working degree
///
/// ### Returns
///
/// Bytes of the largest single buffer.
pub fn cluster_buffer_bytes_mlx(m: usize, dim: usize, build_k: usize) -> usize {
    let vectors = m * dim.next_multiple_of(4) * 4;
    let graph = m * build_k * 4;
    let proposals = m * MLX_MAX_PROPOSALS * 4;
    vectors.max(graph).max(proposals)
}

/// Estimated peak memory of one NN-Descent build over `m` points, host and
/// device together, since they share it.
///
/// A worst case, taken from the forest init: the buffers of one batch may still
/// be waiting for release when the next one allocates, so it counts two sets of
/// proposals and two graphs. Many builds stay well below it. The vectors are held by the
/// caller, by the graph being built, by the padded copy and by the device.
///
/// ### Params
///
/// * `m` - Points in the build
/// * `dim` - Embedding dimensionality, before padding
/// * `build_k` - NN-Descent working degree
///
/// ### Returns
///
/// Estimated bytes.
pub fn build_memory_bytes_mlx(m: usize, dim: usize, build_k: usize) -> usize {
    let vectors = 4 * dim.next_multiple_of(4) * 4;
    // Ids and distances, 4 bytes each.
    let graphs = 2 * build_k * 8;
    let proposals = 2 * MLX_MAX_PROPOSALS * 8;
    m * (vectors + graphs + proposals)
}

/// Smallest cluster count that fits the device's buffer limit with headroom
/// and its working set.
///
/// The dataset stays whole while its largest buffer and its estimated build
/// memory ([`build_memory_bytes_mlx`]) fit. A pure function of the two limits, so it is host-testable
/// without a device.
///
/// ### Params
///
/// * `n` - Number of vectors
/// * `dim` - Embedding dimensionality
/// * `build_k` - NN-Descent working degree
/// * `overlap` - Clusters each point joins
/// * `max_buffer` - Largest buffer the device accepts, in bytes
/// * `working_set` - Memory the device recommends staying within, in bytes
///
/// ### Returns
///
/// Cluster count in `1..=MAX_CLUSTERS`; 1 means the dataset fits unbatched.
pub fn plan_cluster_count_mlx(
    n: usize,
    dim: usize,
    build_k: usize,
    overlap: usize,
    max_buffer: usize,
    working_set: usize,
) -> usize {
    let budget = (max_buffer as f64 * CLUSTER_BUDGET_FRACTION) as usize;
    let by_buffer = smallest_cluster_count(n, overlap, budget, |m| {
        cluster_buffer_bytes_mlx(m, dim, build_k)
    });
    let whole = (working_set as f64 * BUILD_MEMORY_FRACTION) as usize;
    if build_memory_bytes_mlx(n, dim, build_k) <= whole {
        return by_buffer;
    }
    let budget = (working_set as f64 * CLUSTER_MEMORY_FRACTION * CLUSTER_BUDGET_FRACTION) as usize;
    let by_memory = smallest_cluster_count(n, overlap, budget, |m| {
        build_memory_bytes_mlx(m, dim, build_k)
    });
    by_buffer.max(by_memory)
}

//////////
// Main //
//////////

/// Build a kNN graph with NN-Descent on MLX in batches.
///
/// Partitions the dataset with k-means, splits oversized clusters, runs
/// NN-Descent on one cluster at a time and merges the subgraphs. Falls through
/// to [`build_knn_graph_mlx`] when `C` resolves to 1 (the planner's answer when
/// the dataset fits), since the overlap is then pure cost. A caller-supplied
/// `C` is not checked against the device; see
/// [`ClusteredBuildParamsMlx::n_clusters`].
///
/// ### Params
///
/// * `data` - Row-major sample matrix
/// * `metric` - Distance metric (Manhattan is rejected)
/// * `k` - Neighbours per node in the returned graph. Defaults to 30
/// * `build_k` - Working degree during NN-Descent. Defaults to `1.5 * k`
/// * `max_iters` - Maximum NN-Descent iterations per cluster
/// * `n_trees` - Trees for the forest init; recomputed per cluster when `None`
/// * `delta` - Convergence threshold
/// * `rho` - Local-join sampling rate
/// * `refine_knn` - Two-hop refinement sweeps per cluster
/// * `cluster_params` - Optional [`ClusteredBuildParamsMlx`]
/// * `seed` - RNG seed
/// * `verbosity` - `Normal` prints start and end, `Detailed` adds the k-means,
///   the partition and one line per cluster
///
/// ### Returns
///
/// Populated [`KnnGraphMlx`], the same shape as the unbatched path.
///
/// ### References
///
/// Park, Becker & Nolet, NVIDIA Technical Blog, 2024
#[allow(clippy::too_many_arguments)]
pub fn build_clustered_knn_graph_mlx(
    data: impl AnnMatrix<f32>,
    metric: Dist,
    k: Option<usize>,
    build_k: Option<usize>,
    max_iters: Option<usize>,
    n_trees: Option<usize>,
    delta: Option<f32>,
    rho: Option<f32>,
    refine_knn: Option<usize>,
    cluster_params: Option<ClusteredBuildParamsMlx>,
    seed: usize,
    verbosity: Verbosity,
) -> Result<KnnGraphMlx, AnnSearchErrors> {
    if metric == Dist::Manhattan {
        return Err(AnnSearchErrors::DistanceNotSupported(metric));
    }

    let params = cluster_params.unwrap_or_default();
    let k = k.unwrap_or(30);
    let build_k = build_k.unwrap_or((1.5 * k as f32) as usize).max(k);
    let n_assign = params.n_assign.max(1);

    let (vectors_flat, n, dim) = data.into_row_major();
    // No reported limit: plan as if everything fits, which is what the
    // unbatched path assumes anyway.
    let max_buffer = max_buffer_length().unwrap_or(usize::MAX);
    let working_set = memory_budget().map_or(usize::MAX, |(_, budget)| budget);

    let n_clusters = params
        .n_clusters
        .unwrap_or_else(|| {
            plan_cluster_count_mlx(n, dim, build_k, n_assign, max_buffer, working_set)
        })
        .clamp(1, n.max(1));
    let n_assign = n_assign.min(n_clusters);

    if n_clusters == 1 {
        return build_knn_graph_mlx(
            (vectors_flat, n, dim),
            metric,
            Some(k),
            Some(build_k),
            max_iters,
            n_trees,
            delta,
            rho,
            refine_knn,
            seed,
            verbosity,
        );
    }

    let log = BuildLog::new("clustered NNDescent-MLX kNN graph", verbosity);
    let detailed = verbosity.detailed_verbosity();
    let use_cosine = metric == Dist::Cosine;
    let stream = Stream::default_gpu();

    let norms: Vec<f32> = if use_cosine {
        vectors_flat
            .par_chunks_exact(dim)
            .map(f32::calculate_l2_norm)
            .collect()
    } else {
        Vec::new()
    };

    if detailed {
        println!(
            " {} vectors, dim {}, k = {}, build_k = {}, {} clusters, {} assignments per point",
            n.separate_with_underscores(),
            dim,
            k,
            build_k,
            n_clusters,
            n_assign,
        );
    }

    // ---- Centroids from a subsample ----

    // One training upload is one `[n_train, dim]` buffer.
    let train_cap = (max_buffer / (dim.next_multiple_of(4) * 4).max(1)).max(n_clusters);
    let n_train = ((n as f32 * params.sample_frac) as usize)
        .max(n_clusters * MIN_TRAIN_PER_CLUSTER)
        .min(n)
        .max(n_clusters)
        .min(train_cap);
    let (training_data, _) = sample_vectors(&vectors_flat, dim, n, n_train, seed);
    let kmeans_params = params.kmeans.unwrap_or_default();

    let start = Instant::now();
    let centroids = train_centroids_mlx(
        &training_data,
        dim,
        n_train,
        n_clusters,
        &metric,
        Some(kmeans_params),
        seed,
        &stream,
        Verbosity::Quiet,
    )?;
    drop(training_data);
    if detailed {
        println!(
            " Trained k-means ({} centroids, {} samples) in {:.2?}",
            n_clusters.separate_with_underscores(),
            n_train.separate_with_underscores(),
            start.elapsed()
        );
    }

    // The mean membership the planner sized for, plus the headroom it allows.
    // Primaries get `1 / n_assign` of it, so every cluster keeps room for the
    // overlap.
    let cluster_cap =
        ((n * n_assign).div_ceil(n_clusters) as f64 / CLUSTER_BUDGET_FRACTION) as usize;

    let start = Instant::now();
    let planned = n_clusters;
    let (centroids, n_split) = split_oversized_clusters(
        &vectors_flat,
        &norms,
        dim,
        n,
        centroids,
        cluster_cap / n_assign,
        &metric,
        params.sample_frac,
        train_cap,
        seed,
        |rows, n_rows, pieces, split_seed| {
            train_centroids_mlx(
                rows,
                dim,
                n_rows,
                pieces,
                &metric,
                Some(kmeans_params),
                split_seed,
                &stream,
                Verbosity::Quiet,
            )
        },
    )?;
    let n_clusters = centroids.len() / dim;
    clear_cache()?;
    if detailed && n_split > 0 {
        println!(
            " Split {} oversized clusters, {} -> {} clusters, in {:.2?}",
            n_split,
            planned,
            n_clusters,
            start.elapsed()
        );
    }

    // ---- Partition ----

    let start = Instant::now();
    let (members, offsets, dropped) = partition_memberships(
        &vectors_flat,
        &norms,
        dim,
        n,
        &centroids,
        n_assign,
        cluster_cap,
        metric,
        seed,
    );
    if detailed {
        let sizes: Vec<usize> = (0..n_clusters)
            .map(|c| (offsets[c + 1] - offsets[c]) as usize)
            .collect();
        println!(
            " Partitioned in {:.2?}: cluster sizes {} .. {} (mean {}), {} overlap memberships over the cap",
            start.elapsed(),
            sizes.iter().min().copied().unwrap_or(0).separate_with_underscores(),
            sizes.iter().max().copied().unwrap_or(0).separate_with_underscores(),
            (offsets[n_clusters] as usize / n_clusters).separate_with_underscores(),
            dropped.separate_with_underscores(),
        );
    }

    // ---- Per-cluster NN-Descent ----

    let mut global = vec![(SENTINEL, f32::MAX); n * k];
    let mut converged = true;

    for c in 0..n_clusters {
        let member_ids = &members[offsets[c] as usize..offsets[c + 1] as usize];
        let m = member_ids.len();
        // Too small to hold a graph; at `n_assign >= 2` its points are covered
        // by the other cluster they joined.
        if m <= 1 {
            continue;
        }

        let mut cluster_vectors = vec![0.0f32; m * dim];
        cluster_vectors
            .par_chunks_exact_mut(dim)
            .zip(member_ids.par_iter())
            .for_each(|(row, &g)| {
                let g = g as usize;
                row.copy_from_slice(&vectors_flat[g * dim..(g + 1) * dim]);
            });
        let cluster_norms: Vec<f32> = if use_cosine {
            member_ids.iter().map(|&g| norms[g as usize]).collect()
        } else {
            Vec::new()
        };

        let cfg = NnDescentCfgMlx {
            build_k: build_k.min(m - 1),
            max_iters: max_iters.unwrap_or(DEFAULT_MAX_ITERS),
            n_trees: n_trees.unwrap_or_else(|| default_forest_trees(m)),
            delta: delta.unwrap_or(DEFAULT_DELTA),
            rho_thresh: (rho.unwrap_or(DEFAULT_RHO) * 65535.0) as u32,
            refine_knn: refine_knn.unwrap_or(0),
            // Vary per cluster, otherwise every cluster draws the same random
            // graph and the same forest hyperplanes.
            seed: seed.wrapping_add(c.wrapping_mul(SEED_MIX_32 as usize)),
            use_cosine,
        };

        let cluster_start = Instant::now();
        let NndOutputMlx {
            graph_idx,
            graph_dist,
            converged: cluster_converged,
            ..
        } = nndescent_core_mlx(
            &cluster_vectors,
            &cluster_norms,
            m,
            dim,
            &cfg,
            Verbosity::Quiet,
        )?;
        drop(cluster_vectors);
        clear_cache()?;
        converged &= cluster_converged;

        merge_cluster_into_global(
            &mut global,
            k,
            member_ids,
            &graph_idx,
            &graph_dist,
            cfg.build_k,
        );

        if detailed {
            println!(
                "  Cluster {} / {}: {} points in {:.2?}{}",
                c + 1,
                n_clusters,
                m.separate_with_underscores(),
                cluster_start.elapsed(),
                if cluster_converged {
                    ""
                } else {
                    " (no converge)"
                },
            );
        }
    }

    if detailed {
        let filled = global.iter().filter(|e| e.0 != SENTINEL).count();
        println!(
            " Merged graph: {} of {} slots filled",
            filled.separate_with_underscores(),
            (n * k).separate_with_underscores(),
        );
    }
    log.finish();

    Ok(KnnGraphMlx {
        vectors_flat,
        dim,
        n,
        k,
        norms,
        metric,
        knn_graph: global,
        converged,
    })
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_plan_cluster_count_mlx_returns_one_when_the_dataset_fits() {
        assert_eq!(
            plan_cluster_count_mlx(1_000_000, 32, 45, 2, 1 << 34, usize::MAX),
            1
        );
    }

    #[test]
    fn test_plan_cluster_count_mlx_fits_at_c_and_not_at_c_minus_one() {
        let (n, dim, build_k, overlap) = (10_000_000usize, 32usize, 45usize, 2usize);
        let max_buffer = 1usize << 31;
        let c = plan_cluster_count_mlx(n, dim, build_k, overlap, max_buffer, usize::MAX);
        let budget = (max_buffer as f64 * CLUSTER_BUDGET_FRACTION) as usize;
        assert!(c > 1);
        let at = |c: usize| cluster_buffer_bytes_mlx((overlap * n).div_ceil(c), dim, build_k);
        assert!(at(c) <= budget);
        assert!(at(c - 1) > budget);
    }

    #[test]
    fn test_plan_cluster_count_mlx_clusters_past_the_working_set() {
        let (dim, build_k, overlap) = (50usize, 21usize, 2usize);
        let (gib, max_buffer) = (1usize << 30, usize::MAX);
        for working_set in [11 * gib, 24 * gib, 52 * gib, 100 * gib] {
            let whole = (working_set as f64 * BUILD_MEMORY_FRACTION) as usize;
            let largest = whole / build_memory_bytes_mlx(1, dim, build_k);
            let plan = |n: usize| {
                plan_cluster_count_mlx(n, dim, build_k, overlap, max_buffer, working_set)
            };
            assert_eq!(plan(largest), 1);

            let n = largest + 1;
            let mean = (overlap * n).div_ceil(plan(n));
            let cap = (mean as f64 / CLUSTER_BUDGET_FRACTION) as usize;
            assert!(plan(n) > 1);
            assert!(mean <= MAX_MEAN_CLUSTER_SIZE);
            assert!(build_memory_bytes_mlx(cap, dim, build_k) <= working_set / 2);
        }
    }

    #[test]
    fn test_clustered_mlx_matches_exhaustive_on_blobs() {
        // Eight well-separated blobs of 250 points, forced into 4 clusters and
        // into 12; at 12 cluster boundaries cut through blobs, so the overlap
        // and the merge have to recover the neighbours across them.
        let (n, dim, k) = (2_000usize, 8usize, 10usize);
        let data: Vec<f32> = (0..n * dim)
            .map(|idx| {
                let (i, j) = (idx / dim, idx % dim);
                let blob = i / 250;
                let centre = if j == blob { 40.0 } else { 0.0 };
                centre + ((i * 7919 + j * 104_729) % 1013) as f32 * 0.003
            })
            .collect();

        let mut truth = Vec::with_capacity(n * k);
        for i in 0..n {
            let x = &data[i * dim..(i + 1) * dim];
            let mut d: Vec<(f32, u32)> = (0..n)
                .filter(|&j| j != i)
                .map(|j| {
                    let y = &data[j * dim..(j + 1) * dim];
                    (
                        x.iter().zip(y).map(|(a, b)| (a - b) * (a - b)).sum(),
                        j as u32,
                    )
                })
                .collect();
            d.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            truth.extend(d[..k].iter().map(|p| p.1));
        }

        for c in [4usize, 12] {
            let graph = build_clustered_knn_graph_mlx(
                (&data[..], n, dim),
                Dist::SquaredEuclidean,
                Some(k),
                None,
                None,
                None,
                None,
                None,
                None,
                Some(ClusteredBuildParamsMlx::new(Some(c), 0.5, 2, None)),
                7,
                Verbosity::Quiet,
            )
            .unwrap();

            let hits: usize = (0..n)
                .map(|i| {
                    let t = &truth[i * k..(i + 1) * k];
                    graph.knn_graph[i * k..(i + 1) * k]
                        .iter()
                        .filter(|e| t.contains(&e.0))
                        .count()
                })
                .sum();
            let recall = hits as f64 / (n * k) as f64;
            assert!(recall > 0.95, "C={c}: recall {recall}");
        }
    }
}
