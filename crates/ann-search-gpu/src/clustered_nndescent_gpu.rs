//! Batched GPU NN-Descent for datasets that do not fit one device binding.
//!
//! [`build_knn_graph_gpu`](crate::nndescent_gpu::build_knn_graph_gpu)
//! uploads the whole dataset as a single `[n, dim_padded]` tensor and holds it
//! for the entire build, so it dies at the per-binding ceiling. The proposal
//! buffers are split into up to `MAX_PROPOSAL_PASSES` passes before that, so
//! the ceiling is usually the data or the graph, not the proposals.
//!
//! This module partitions instead. k-means on a subsample gives the cluster
//! centres, and any cluster with too many points is split by a sub-k-means on
//! its own members until all fit. Every point joins its nearest cluster and,
//! while that cluster has room, its second nearest. NN-Descent runs on one
//! cluster at a time, and each subgraph is merged into a global graph on the
//! host. Only one cluster is device-resident at a time, so the binding
//! ceiling applies to the cluster rather than the dataset.

use cubecl::Device;
use cubecl_utils_rs::prelude::*;
use rayon::prelude::*;
use std::time::Instant;
use thousands::*;

use crate::k_means_gpu::{train_centroids_gpu, KMeansGpuParams};
use crate::nndescent_gpu::{
    default_forest_trees, nndescent_core, KnnGraphGpu, NnDescentCfg, NnDescentOutput,
    DEFAULT_DELTA, DEFAULT_MAX_ITERS, DEFAULT_RHO, MAX_PROPOSALS, MAX_PROPOSAL_PASSES,
};
use crate::normalise_rows;
use crate::prelude::*;
use ann_search_core::utils::k_means_utils::sample_vectors;
use ann_search_cpu::knn_partition::*;
use ann_search_core::utils::verbosity::BuildLog;
use ann_search_core::utils::SEED_MIX_32;

////////////
// Params //
////////////

/// Knobs specific to the batched build.
///
/// The NN-Descent knobs themselves are passed separately, unchanged from the
/// unbatched path.
#[derive(Clone, Copy, Debug)]
pub struct ClusteredBuildParams {
    /// Clusters to start the partition from. `None` derives it from the device
    /// limits via [`plan_cluster_count`] and splits any cluster that outgrows
    /// them. `Some(c)` is taken as given: the membership cap and the split
    /// target are sized from `c`, not from the device, so the caller
    /// guarantees that `n_assign * n / c` points (plus headroom) fit one
    /// binding. `Some(1)` runs the unbatched build.
    pub n_clusters: Option<usize>,
    /// Fraction of the dataset used to train the centroids.
    pub sample_frac: f32,
    /// Clusters each point joins at most; a further membership is dropped
    /// when that cluster is full. 1 disables the overlap.
    pub n_assign: usize,
    /// GPU k-means parameters. `None` takes [`KMeansGpuParams::default`]
    /// (e-means).
    pub kmeans: Option<KMeansGpuParams>,
}

impl ClusteredBuildParams {
    /// Generate a new instance of self
    ///
    /// ### Params
    ///
    /// * `n_clusters` - Clusters to start from; `None` plans from the device
    ///   limits, `Some` is the caller's guarantee that the clusters fit
    /// * `sample_frac` - Fraction of the dataset used to train the centroids
    /// * `n_assign` - Clusters each point joins at most
    /// * `kmeans` - Optional [`KMeansGpuParams`]
    ///
    /// ### Returns
    ///
    /// [`ClusteredBuildParams`]
    pub fn new(
        n_clusters: Option<usize>,
        sample_frac: f32,
        n_assign: usize,
        kmeans: Option<KMeansGpuParams>,
    ) -> Self {
        Self {
            n_clusters,
            sample_frac,
            n_assign,
            kmeans,
        }
    }
}

/// Default implementation for [ClusteredBuildParams]
impl Default for ClusteredBuildParams {
    fn default() -> Self {
        Self::new(None, DEFAULT_SAMPLE_FRAC, DEFAULT_N_ASSIGN, None)
    }
}

//////////////
// Planning //
//////////////

/// Bytes one binding of the NN-Descent working set needs for `m` points.
///
/// Returns the largest single binding, not the sum: the per-binding limit is
/// what rejects an allocation, and on unified memory the total is bounded by
/// host RAM rather than by anything queryable. The three candidates are the
/// vectors, one graph plane and one proposal plane.
///
/// The proposal plane is `MAX_PROPOSALS * elem_bytes` per point regardless of
/// `dim` and of `build_k`, 512 bytes at `f32`, but `nndescent_core` splits it
/// into passes. It is counted here at `MAX_PROPOSAL_PASSES` passes, the most
/// this module accepts before splitting into more clusters instead.
///
/// ### Params
///
/// * `m` - Points in the cluster
/// * `dim_padded` - Padded embedding dimensionality
/// * `build_k` - NN-Descent working degree
/// * `elem_bytes` - Size of the float element type in bytes
///
/// ### Returns
///
/// Bytes of the largest single binding the build would allocate.
pub fn cluster_binding_bytes(
    m: usize,
    dim_padded: usize,
    build_k: usize,
    elem_bytes: usize,
) -> usize {
    let vectors = m * dim_padded * elem_bytes;
    let graph = m * build_k * elem_bytes.max(4);
    let proposals = m.div_ceil(MAX_PROPOSAL_PASSES) * MAX_PROPOSALS * elem_bytes.max(4);

    vectors.max(graph).max(proposals)
}

/// Smallest cluster count whose per-cluster working set fits one binding.
///
/// A pure function of [`GpuLimits`], so it is host-testable at synthetic
/// budgets with no device present, which is what the rest of this crate's
/// staging plans do.
///
/// Returns 1 when the dataset already fits, which callers take as the signal
/// to dispatch to the unbatched path rather than paying the overlap tax for
/// nothing.
///
/// ### Params
///
/// * `n` - Number of vectors in the dataset
/// * `dim_padded` - Padded embedding dimensionality
/// * `build_k` - NN-Descent working degree
/// * `elem_bytes` - Size of the float element type in bytes
/// * `overlap` - Clusters each point joins, so the partition holds
///   `overlap * n` memberships in total
/// * `limits` - Device limits from `GpuLimits::from_client`
///
/// ### Returns
///
/// Cluster count in `1..=MAX_CLUSTERS`. Saturates at the cap rather than
/// erroring: an over-budget cluster fails loudly at allocation, which is a
/// better failure than a silent success on a partition nobody asked for.
pub fn plan_cluster_count(
    n: usize,
    dim_padded: usize,
    build_k: usize,
    elem_bytes: usize,
    overlap: usize,
    limits: &GpuLimits,
) -> usize {
    let budget = (limits.max_binding_bytes as f64 * CLUSTER_BUDGET_FRACTION) as usize;
    smallest_cluster_count(n, overlap, budget, |m| {
        cluster_binding_bytes(m, dim_padded, build_k, elem_bytes)
    })
}

//////////
// Main //
//////////

/// Build a kNN graph on the GPU in batches.
///
/// Partitions the dataset with k-means, splits oversized clusters, runs
/// NN-Descent on one cluster at a time and merges the subgraphs. Only one
/// cluster is device-resident at a time, so the per-binding limit applies to
/// `overlap * n / C` points rather than to `n`. Falls through to
/// [`build_knn_graph_gpu`](crate::nndescent_gpu::build_knn_graph_gpu)
/// when `C` resolves to 1 (the planner's answer when the dataset already
/// fits), since the batching is a pure cost in that case. A caller-supplied
/// `C` is not checked against the device; see
/// [`ClusteredBuildParams::n_clusters`].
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
/// * `cluster_params` - Optional [`ClusteredBuildParams`]
/// * `seed` - RNG seed for reproducibility
/// * `verbosity` - `Normal` prints start and end, `Detailed` adds the k-means,
///   the partition and one line per cluster
/// * `device` - CubeCL runtime device
///
/// ### Returns
///
/// Populated [`KnnGraphGpu`], identical in shape to the unbatched path, so it
/// feeds `KnnGraphGpu::build_nsg` unchanged.
///
/// ### Note
///
/// CAGRA is deliberately not offered on this path. Both its rank-prune and its
/// beam search need the full vector set resident, so a dataset that needs
/// batching cannot use them anyway.
///
/// ### References
///
/// Park, Becker & Nolet, NVIDIA Technical Blog, 2024
#[allow(clippy::too_many_arguments)]
pub fn build_clustered_knn_graph_gpu<T>(
    data: impl AnnMatrix<T>,
    metric: Dist,
    k: Option<usize>,
    build_k: Option<usize>,
    max_iters: Option<usize>,
    n_trees: Option<usize>,
    delta: Option<f32>,
    rho: Option<f32>,
    refine_knn: Option<usize>,
    cluster_params: Option<ClusteredBuildParams>,
    seed: usize,
    verbosity: Verbosity,
    device: Device,
) -> Result<KnnGraphGpu<T>, AnnSearchErrors>
where
    T: AnnSearchFloat + CubeclFloat,
{
    if metric == Dist::Manhattan {
        return Err(AnnSearchErrors::DistanceNotSupported(metric));
    }

    let params = cluster_params.unwrap_or_default();
    let k = k.unwrap_or(30);
    let build_k = build_k.unwrap_or((1.5 * k as f32) as usize).max(k);
    let n_assign = params.n_assign.max(1);

    let (vectors_flat, n, dim) = data.into_row_major();
    let dim_padded = dim.next_multiple_of(LINE_SIZE);

    let client = device.client();
    let limits = GpuLimits::from_client(&client);

    let n_clusters = params
        .n_clusters
        .unwrap_or_else(|| {
            plan_cluster_count(n, dim_padded, build_k, size_of::<T>(), n_assign, &limits)
        })
        .clamp(1, n.max(1));

    // A point cannot join more clusters than exist, and
    // `assign_all_parallel_top_m` silently clamps to that itself. Clamping here
    // too keeps the width this function passes to `capped_memberships` in
    // step with the width the assignment actually produced; without it, asking
    // for more assignments than clusters indexes past the end of the buffer.
    let n_assign = n_assign.min(n_clusters);

    // One cluster means the whole dataset fits, and the batching is then pure
    // overhead: the overlap alone doubles the work.
    if n_clusters == 1 {
        // Hand over the buffer we already flattened. `FlattenData` converts by
        // identity, so this costs nothing.
        return crate::nndescent_gpu::build_knn_graph_gpu::<T>(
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
            device,
        );
    }

    let log = BuildLog::new("clustered NNDescent-GPU kNN graph", verbosity);
    let detailed = verbosity.detailed_verbosity();
    let use_cosine = metric == Dist::Cosine;

    let norms: Vec<T> = if use_cosine {
        (0..n)
            .into_par_iter()
            .map(|i| T::calculate_l2_norm(&vectors_flat[i * dim..(i + 1) * dim]))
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

    // The training subsample goes up as one unchunked `[n_train, dim_padded]`
    // binding, so it needs the same ceiling the per-cluster working set gets.
    // Without this the batched path buys `1 / sample_frac` reach rather than
    // lifting the dataset ceiling, and the failure surfaces as an allocation
    // error inside the k-means that says nothing about `sample_frac`. Centroid
    // quality is barely affected: this is a subsample either way, and it only
    // decides the partition, not the graph.
    let train_cap =
        (limits.max_binding_bytes as usize / (dim_padded * size_of::<T>()).max(1)).max(n_clusters);

    let n_train = ((n as f32 * params.sample_frac) as usize)
        .max(n_clusters * MIN_TRAIN_PER_CLUSTER)
        .min(n)
        .max(n_clusters)
        .min(train_cap);
    let (training_data, _) = sample_vectors(&vectors_flat, dim, n, n_train, seed);

    let kmeans_params = params.kmeans.unwrap_or_default();

    let start = Instant::now();
    let centroids = train_centroids_gpu::<T>(
        &training_data,
        dim,
        n_train,
        n_clusters,
        &metric,
        Some(kmeans_params),
        seed,
        &client,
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
            train_centroids_gpu::<T>(
                rows,
                dim,
                n_rows,
                pieces,
                &metric,
                Some(kmeans_params),
                split_seed,
                &client,
                Verbosity::Quiet,
            )
        },
    )?;
    let n_clusters = centroids.len() / dim;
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
            sizes
                .iter()
                .min()
                .copied()
                .unwrap_or(0)
                .separate_with_underscores(),
            sizes
                .iter()
                .max()
                .copied()
                .unwrap_or(0)
                .separate_with_underscores(),
            (offsets[n_clusters] as usize / n_clusters).separate_with_underscores(),
            dropped.separate_with_underscores(),
        );
    }

    // ---- Per-cluster NN-Descent ----

    let mut global = vec![(SENTINEL, <T as num_traits::Float>::max_value()); n * k];
    let mut converged = true;

    for c in 0..n_clusters {
        let member_ids = &members[offsets[c] as usize..offsets[c + 1] as usize];
        let m = member_ids.len();

        // A cluster too small to hold a graph contributes nothing. At the
        // default `n_assign = 2` its points are covered by the other cluster
        // they joined, so this is free. At `n_assign = 1` there is no other
        // cluster, and a singleton leaves that node's row entirely sentinel --
        // an isolated node in the returned graph rather than a crash, since the
        // layout is sentinel-padded by construction.
        if m <= 1 {
            continue;
        }

        let mut cluster_vectors = vec![T::zero(); m * dim_padded];
        cluster_vectors
            .par_chunks_mut(dim_padded)
            .enumerate()
            .for_each(|(local, row)| {
                let g = member_ids[local] as usize;
                row[..dim].copy_from_slice(&vectors_flat[g * dim..(g + 1) * dim]);
            });

        if use_cosine {
            normalise_rows(&mut cluster_vectors, dim_padded);
        }

        let cfg = NnDescentCfg {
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
        let NnDescentOutput {
            graph_idx,
            graph_dist,
            converged: cluster_converged,
            ..
        } = nndescent_core::<T>(
            &cluster_vectors,
            m,
            dim,
            dim_padded,
            &cfg,
            &client,
            &limits,
            Verbosity::Quiet,
        )?;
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

    Ok(KnnGraphGpu {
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
    use ann_search_core::utils::k_means_utils::{assign_all_parallel_top_m, invert_assignments_csr};

    /// Apple Silicon: 32 KiB shared, 4 GiB binding.
    fn limits_with_binding(bytes: u64) -> GpuLimits {
        GpuLimits {
            max_shared_bytes: 32_768,
            max_cube_count: (65_535, 65_535, 65_535),
            max_units_per_cube: 1024,
            max_cube_dim: (1024, 1024, 1024),
            max_binding_bytes: bytes,
            plane_size_min: 32,
            plane_size_max: 32,
        }
    }

    #[test]
    fn test_proposal_plane_is_counted_at_max_passes() {
        let m = 1_000usize;
        let per_pass = m.div_ceil(MAX_PROPOSAL_PASSES) * MAX_PROPOSALS * 4;
        // At dim 16 and build_k 22 the split proposal plane is still the largest.
        assert_eq!(cluster_binding_bytes(m, 16, 22, 4), per_pass);
        // Once the vectors outweigh it they set the ceiling.
        assert_eq!(cluster_binding_bytes(m, 64, 22, 4), m * 64 * 4);
    }

    #[test]
    fn test_plan_cluster_count_returns_one_when_the_dataset_fits() {
        let limits = limits_with_binding(4 * 1024 * 1024 * 1024);
        assert_eq!(plan_cluster_count(100_000, 128, 45, 4, 2, &limits), 1);
    }

    #[test]
    fn test_plan_cluster_count_fits_at_c_and_not_at_c_minus_one() {
        // The boundary is the thing worth testing: a planner that merely
        // returns something large always "fits".
        let budgets = [128u64 << 20, 1 << 30, 4u64 << 30];
        let elems = [4usize, 8];

        for &bytes in &budgets {
            for &elem in &elems {
                for &(n, dim_padded, build_k) in
                    &[(5_000_000usize, 128usize, 45usize), (2_000_000, 768, 64)]
                {
                    let limits = limits_with_binding(bytes);
                    let c = plan_cluster_count(n, dim_padded, build_k, elem, 2, &limits);
                    assert!((1..=MAX_CLUSTERS).contains(&c));

                    let budget = (bytes as f64 * CLUSTER_BUDGET_FRACTION) as usize;
                    if c > 1 {
                        let m = (2 * n).div_ceil(c);
                        assert!(
                            cluster_binding_bytes(m, dim_padded, build_k, elem) <= budget,
                            "chosen C={c} does not fit at bytes={bytes}, elem={elem}"
                        );
                        if c > 2 {
                            let m_prev = (2 * n).div_ceil(c - 1);
                            assert!(
                                cluster_binding_bytes(m_prev, dim_padded, build_k, elem) > budget,
                                "C={c} is not minimal at bytes={bytes}, elem={elem}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_plan_cluster_count_grows_as_the_binding_shrinks() {
        let big = plan_cluster_count(5_000_000, 128, 45, 4, 2, &limits_with_binding(4u64 << 30));
        let small = plan_cluster_count(5_000_000, 128, 45, 4, 2, &limits_with_binding(128 << 20));
        assert!(
            small > big,
            "a tighter binding must need more clusters: {small} vs {big}"
        );
    }

    #[test]
    fn test_assign_top_m_first_column_matches_single_assignment() {
        // Column 0 has to agree with the single-assignment path, otherwise the
        // partition is not the one the rest of the crate would produce.
        let (n, dim, k) = (64usize, 4usize, 4usize);
        let data: Vec<f32> = (0..n * dim)
            .map(|idx| (idx / dim % k) as f32 * 10.0 + (idx % dim) as f32 * 0.01)
            .collect();
        let centroids: Vec<f32> = (0..k * dim)
            .map(|idx| (idx / dim) as f32 * 10.0 + (idx % dim) as f32 * 0.01)
            .collect();
        let norms = vec![1.0f32; n.max(k)];

        let top2 = assign_all_parallel_top_m(
            &data,
            &norms,
            dim,
            n,
            &centroids,
            &norms,
            k,
            2,
            &Dist::SquaredEuclidean,
        );
        let single = ann_search_core::utils::k_means_utils::assign_all_parallel(
            &data,
            &norms,
            dim,
            n,
            &centroids,
            &norms,
            k,
            &Dist::SquaredEuclidean,
        );

        for i in 0..n {
            assert_eq!(top2[i * 2], single[i], "point {i}");
            assert_ne!(top2[i * 2 + 1], top2[i * 2], "runner-up must differ");
        }
    }

    #[test]
    fn test_invert_assignments_covers_every_membership() {
        let (n, m, k) = (5usize, 2usize, 3usize);
        let assignments = vec![0u32, 1, 1, 2, 0, 2, 2, 0, 1, 1];
        let (members, offsets) = invert_assignments_csr(&assignments, n, m, k);

        assert_eq!(offsets[k] as usize, n * m);
        for c in 0..k {
            for &g in &members[offsets[c] as usize..offsets[c + 1] as usize] {
                assert!(
                    assignments[g as usize * m..(g as usize + 1) * m].contains(&(c as u32)),
                    "point {g} landed in cluster {c} it never joined"
                );
            }
        }
    }
}

#[cfg(test)]
#[cfg(feature = "gpu-tests")]
mod device_tests {
    use super::*;
    use crate::nndescent_gpu::{build_knn_graph_gpu, plan_proposal_passes};
    use cubecl::wgpu::WgpuDevice;
    use faer::Mat;

    fn try_device() -> Option<WgpuDevice> {
        let device = WgpuDevice::default();
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            cubecl::Device::from(device.clone()).client();
        }))
        .ok()
        .map(|_| device)
    }

    /// Well-separated blobs, each an ordered filament, so every point has an
    /// unambiguous nearest neighbourhood and recall means something.
    ///
    /// Two earlier versions of this generator both produced references that
    /// could not measure what the test claims to measure, and both looked like
    /// clustered-build failures:
    ///
    /// - `(i * 31 + j * 17) % 13` jitter cycles every 13 rows for a fixed `j`,
    ///   so each point had several *exact* duplicates. Ground truth was then an
    ///   arbitrary tie-break between identical points.
    /// - Independent per-entry jitter across all `dim` axes makes each blob a
    ///   near-uniform cloud in 8-D, where the 5-NN structure barely exists.
    ///   The exhaustive baseline itself only reached 0.73 recall there.
    ///
    /// Marching the points along one direction fixes both: neighbours in index
    /// are neighbours in space, by a margin far larger than the tie-breaking
    /// jitter.
    fn blob_data(n_blobs: usize, per_blob: usize, dim: usize) -> (Mat<f32>, usize) {
        let n = n_blobs * per_blob;
        let mat = Mat::from_fn(n, dim, |i, j| {
            let blob = i / per_blob;
            let step = (i % per_blob) as f32;
            let centre = if j % n_blobs == blob { 40.0 } else { 0.0 };
            let along = step * 0.5 * ((j + 1) as f32 / dim as f32);
            let jitter = ((i * 7919 + j * 104_729) % 101) as f32 * 0.0005;
            centre + along + jitter
        });
        (mat, n)
    }

    /// Exhaustive ground truth, used to score the batched graph.
    fn brute_force_knn(mat: &Mat<f32>, k: usize) -> Vec<Vec<usize>> {
        let (n, dim) = (mat.nrows(), mat.ncols());
        (0..n)
            .map(|i| {
                let mut scored: Vec<(f32, usize)> = (0..n)
                    .filter(|&j| j != i)
                    .map(|j| {
                        let d: f32 = (0..dim)
                            .map(|c| {
                                let diff = mat[(i, c)] - mat[(j, c)];
                                diff * diff
                            })
                            .sum();
                        (d, j)
                    })
                    .collect();
                scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                scored.into_iter().take(k).map(|(_, j)| j).collect()
            })
            .collect()
    }

    /// Fraction of the true k neighbours a flat `n * k` graph recovered.
    fn recall_at_k(got: &[(u32, f32)], truth: &[Vec<usize>], n: usize, k: usize) -> f64 {
        let mut hits = 0usize;
        for i in 0..n {
            let row: Vec<usize> = got[i * k..(i + 1) * k]
                .iter()
                .map(|e| e.0 as usize)
                .collect();
            hits += truth[i].iter().filter(|t| row.contains(t)).count();
        }
        hits as f64 / (n * k) as f64
    }

    #[test]
    fn test_clustered_matches_unbatched_when_one_cluster() {
        // Forcing a single cluster must take the direct path, so the two agree
        // on quality. Deliberately not asserting the graphs are bit-identical:
        // `emit_pair` claims proposal slots with an atomic, so which proposals
        // survive an overflowing buffer depends on thread arrival order and two
        // runs of the *same* build already differ.
        let Some(device) = try_device() else { return };
        let k = 5;
        let (mat, n) = blob_data(4, 40, 8);
        let truth = brute_force_knn(&mat, k);
        let params = ClusteredBuildParams::new(Some(1), 0.5, 2, None);

        let clustered = build_clustered_knn_graph_gpu::<f32>(
            mat.as_ref(),
            Dist::SquaredEuclidean,
            Some(5),
            Some(10),
            Some(10),
            None,
            None,
            None,
            None,
            Some(params),
            7,
            Verbosity::Quiet,
            device.clone().into(),
        )
        .unwrap();

        let direct = build_knn_graph_gpu::<f32>(
            mat.as_ref(),
            Dist::SquaredEuclidean,
            Some(5),
            Some(10),
            Some(10),
            None,
            None,
            None,
            None,
            7,
            Verbosity::Quiet,
            device.clone().into(),
        )
        .unwrap();

        // Structural equivalence first, and this part is deterministic.
        assert_eq!(clustered.n, direct.n);
        assert_eq!(clustered.k, direct.k);
        assert_eq!(clustered.dim, direct.dim);
        assert_eq!(clustered.metric, direct.metric);

        let clustered_recall = recall_at_k(&clustered.knn_graph, &truth, n, k);
        let direct_recall = recall_at_k(&direct.knn_graph, &truth, n, k);

        // Tolerance is deliberately wide. The GPU NN-Descent is not
        // deterministic -- proposal slots are claimed with an atomic -- and two
        // runs of the *same* build move by up to ~0.05 recall on this data, so
        // a tight bound here is a flaky test rather than a strict one. It stays
        // useful because the regression it guards against, the batched path
        // silently ranking on desynced device distances, was worth 0.19.
        //
        // No absolute floor either: `n_clusters = 1` dispatches to the direct
        // path verbatim, so this can only ever measure that path's own quality.
        assert!(
            (clustered_recall - direct_recall).abs() < 0.12,
            "single-cluster path diverged from direct: {clustered_recall:.3} vs {direct_recall:.3}"
        );
    }

    /// The matrix-in, graph-out wrapper keeps the direct build's quality and
    /// lays the rows out flat with the self-edge first.
    #[test]
    fn test_knn_graph_fast_path_layout_and_quality() {
        let Some(device) = try_device() else { return };
        let k = 5;
        let (mat, n) = blob_data(4, 40, 8);
        let truth = brute_force_knn(&mat, k);

        let params = crate::nndescent_gpu::NNDescentGpuKnnParams::new(
            k,
            Some(10),
            Some(10),
            None,
            None,
            None,
            None,
            true,
            true,
        );
        let g = crate::build_knn_graph_nndescent_gpu::<f32>(
            mat.as_ref(),
            "euclidean",
            Some(params),
            None,
            7,
            Verbosity::Quiet,
            device.clone().into(),
        )
        .unwrap();
        let dists = g.distances.as_ref().unwrap();
        assert_eq!((g.n, g.k), (n, k + 1));
        for i in 0..n {
            assert_eq!(g.row(i)[0], i as u32);
            assert_eq!(dists[i * g.k], 0.0);
            assert!(
                !g.row(i)[1..].contains(&(i as u32)),
                "row {i} repeats itself"
            );
            let row_d = &dists[i * g.k..(i + 1) * g.k];
            assert!(row_d.windows(2).all(|w| w[0] <= w[1]), "row {i} unsorted");
        }

        let direct = build_knn_graph_gpu::<f32>(
            mat.as_ref(),
            Dist::SquaredEuclidean,
            Some(k),
            Some(10),
            Some(10),
            None,
            None,
            None,
            None,
            7,
            Verbosity::Quiet,
            device.clone().into(),
        )
        .unwrap();
        let mut flat: Vec<(u32, f32)> = Vec::with_capacity(n * k);
        for i in 0..n {
            for j in 1..=k {
                flat.push((g.indices[i * g.k + j], dists[i * g.k + j]));
            }
        }
        let fast_recall = recall_at_k(&flat, &truth, n, k);
        let direct_recall = recall_at_k(&direct.knn_graph, &truth, n, k);
        // Same tolerance and reason as the single-cluster test above.
        assert!(
            (fast_recall - direct_recall).abs() < 0.12,
            "fast path diverged from direct: {fast_recall:.3} vs {direct_recall:.3}"
        );
    }

    /// The batched machinery, driven by hand for a "cluster" that is the whole
    /// dataset at the same seed, must land on the same quality as the direct
    /// build. Isolates `nndescent_core` plus the merge from the partitioning
    /// around them.
    #[test]
    fn test_one_full_cluster_reproduces_the_direct_build() {
        let Some(device) = try_device() else { return };
        let (k, build_k, iters) = (5usize, 20usize, 30usize);
        let (mat, n) = blob_data(8, 60, 8);
        let dim = mat.ncols();
        let truth = brute_force_knn(&mat, k);

        let direct = build_knn_graph_gpu::<f32>(
            mat.as_ref(),
            Dist::SquaredEuclidean,
            Some(k),
            Some(build_k),
            Some(iters),
            None,
            None,
            None,
            None,
            7,
            Verbosity::Quiet,
            device.clone().into(),
        )
        .unwrap();
        let direct_recall = recall_at_k(&direct.knn_graph, &truth, n, k);

        let mut flat: Vec<f32> = Vec::with_capacity(n * dim);
        for i in 0..n {
            for j in 0..dim {
                flat.push(mat[(i, j)]);
            }
        }
        let client = cubecl::Device::from(device.clone()).client();
        let limits = GpuLimits::from_client(&client);

        // The driver trains centroids on this same client before any
        // NN-Descent runs. Doing it here too keeps the isolation honest: it is
        // the one thing the hand-driven path would otherwise skip.
        let _ = train_centroids_gpu::<f32>(
            &flat,
            dim,
            n,
            2,
            &Dist::SquaredEuclidean,
            None,
            7,
            &client,
            Verbosity::Quiet,
        )
        .unwrap();

        let cfg = NnDescentCfg {
            build_k,
            max_iters: iters,
            n_trees: default_forest_trees(n),
            delta: 0.001,
            rho_thresh: (0.5 * 65535.0) as u32,
            refine_knn: 0,
            seed: 7,
            use_cosine: false,
        };

        let NnDescentOutput {
            graph_idx,
            graph_dist,
            ..
        } = nndescent_core::<f32>(&flat, n, dim, dim, &cfg, &client, &limits, Verbosity::Quiet)
            .unwrap();

        let members: Vec<u32> = (0..n as u32).collect();
        let mut global = vec![(SENTINEL, f32::MAX); n * k];
        merge_cluster_into_global(&mut global, k, &members, &graph_idx, &graph_dist, build_k);
        let merged_recall = recall_at_k(&global, &truth, n, k);

        println!("  direct {direct_recall:.3} vs hand-merged {merged_recall:.3}");
        assert!(
            merged_recall >= direct_recall - 0.02,
            "hand-driven batched path {merged_recall:.3} fell below direct {direct_recall:.3}"
        );
    }

    /// A binding limit small enough to force three proposal passes must give
    /// the quality of one pass: every node receives the same proposals either
    /// way. Uniform data, one tree and three iterations keep recall short of
    /// 1, so a pass that skips nodes shows. Two-hop refinement is on so its
    /// pass path runs too. The raw device graph is also checked for repeated
    /// ids and for distances that do not belong to their id, which is what a
    /// later pass writing stale slots would leave behind and recall alone
    /// barely sees.
    #[test]
    fn test_proposal_passes_match_one_pass() {
        let Some(device) = try_device() else { return };
        let (k, build_k, n, dim) = (10usize, 20usize, 3000usize, 16usize);
        let mat = Mat::from_fn(n, dim, |i, j| {
            let h = (i as u64 * 0x9E37_79B9_7F4A_7C15) ^ (j as u64 * 0xC2B2_AE3D_27D4_EB4F);
            ((h.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40) as f32) / (1u64 << 24) as f32
        });
        let truth = brute_force_knn(&mat, k);

        let mut flat: Vec<f32> = Vec::with_capacity(n * dim);
        for i in 0..n {
            for j in 0..dim {
                flat.push(mat[(i, j)]);
            }
        }
        let client = cubecl::Device::from(device.clone()).client();
        let real = GpuLimits::from_client(&client);
        let forced = GpuLimits {
            max_binding_bytes: (n.div_ceil(3) * MAX_PROPOSALS * 4) as u64,
            ..real
        };
        assert_eq!(plan_proposal_passes(n, 4, &real), 1);
        assert_eq!(plan_proposal_passes(n, 4, &forced), 3);

        let cfg = NnDescentCfg {
            build_k,
            max_iters: 3,
            n_trees: 1,
            delta: 0.001,
            rho_thresh: 65535,
            refine_knn: 1,
            seed: 11,
            use_cosine: false,
        };

        let recall = |limits: &GpuLimits| {
            let NnDescentOutput {
                graph_idx,
                graph_dist,
                ..
            } = nndescent_core::<f32>(&flat, n, dim, dim, &cfg, &client, limits, Verbosity::Quiet)
                .unwrap();
            for i in 0..n {
                let mut ids = Vec::with_capacity(build_k);
                for j in 0..build_k {
                    let id = graph_idx[i * build_k + j] & 0x7FFF_FFFF;
                    if id == 0x7FFF_FFFF {
                        continue;
                    }
                    ids.push(id);
                    let true_d: f32 = (0..dim)
                        .map(|c| {
                            let diff = flat[i * dim + c] - flat[id as usize * dim + c];
                            diff * diff
                        })
                        .sum();
                    let d = graph_dist[i * build_k + j];
                    assert!(
                        (true_d - d).abs() <= 1e-3 * true_d.max(1.0),
                        "row {i} slot {j}: id {id} carries {d}, true {true_d}"
                    );
                }
                let before = ids.len();
                ids.sort_unstable();
                ids.dedup();
                assert_eq!(ids.len(), before, "row {i} repeats a neighbour");
            }
            let members: Vec<u32> = (0..n as u32).collect();
            let mut global = vec![(SENTINEL, f32::MAX); n * k];
            merge_cluster_into_global(&mut global, k, &members, &graph_idx, &graph_dist, build_k);
            assert!(
                global.iter().all(|e| e.0 != SENTINEL),
                "graph has empty slots"
            );
            recall_at_k(&global, &truth, n, k)
        };

        let one = recall(&real);
        let three = recall(&forced);
        println!("  one pass {one:.4} vs three passes {three:.4}");
        assert!(one > 0.95, "one pass recall {one:.4} too low");
        assert!(
            (one - three).abs() < 0.02,
            "three passes {three:.4} diverged from one {one:.4}"
        );
    }

    #[test]
    fn test_clustered_recall_holds_across_cluster_counts() {
        let Some(device) = try_device() else { return };
        let (n_blobs, per_blob, dim, k) = (8usize, 60usize, 8usize, 5usize);
        let (mat, n) = blob_data(n_blobs, per_blob, dim);
        let truth = brute_force_knn(&mat, k);

        let baseline = build_knn_graph_gpu::<f32>(
            mat.as_ref(),
            Dist::SquaredEuclidean,
            Some(k),
            Some(4 * k),
            Some(30),
            None,
            None,
            None,
            None,
            7,
            Verbosity::Quiet,
            device.clone().into(),
        )
        .unwrap();
        let base_recall = recall_at_k(&baseline.knn_graph, &truth, n, k);
        println!("  direct baseline recall {base_recall:.3}");

        // 12 is more clusters than blobs, so boundaries cut through blobs and
        // the overlap and the merge have to recover the neighbours across them.
        for &c in &[2usize, 4, 8, 12] {
            let params = ClusteredBuildParams::new(Some(c), 0.5, 2, None);
            let graph = build_clustered_knn_graph_gpu::<f32>(
                mat.as_ref(),
                Dist::SquaredEuclidean,
                Some(k),
                Some(2 * k),
                Some(20),
                None,
                None,
                None,
                None,
                Some(params),
                7,
                Verbosity::Quiet,
                device.clone().into(),
            )
            .unwrap();

            // Guard the silent-zero failure mode before trusting recall: every
            // launch here is `launch_unchecked`, so a cluster that busts a
            // limit returns zeros and reports nothing.
            let filled = graph.knn_graph.iter().filter(|e| e.0 != SENTINEL).count();
            assert_eq!(
                filled,
                n * k,
                "graph has empty slots at C={c}; a cluster kernel probably did no work"
            );

            let dup_rows = (0..n)
                .filter(|&i| {
                    let mut ids: Vec<usize> = graph.knn_graph[i * k..(i + 1) * k]
                        .iter()
                        .map(|e| e.0 as usize)
                        .collect();
                    ids.sort_unstable();
                    let before = ids.len();
                    ids.dedup();
                    ids.len() != before
                })
                .count();
            assert_eq!(dup_rows, 0, "C={c} produced rows with repeated neighbours");

            // Every returned distance must belong to the pair it is filed
            // under. The merge ranks across two independently built subgraphs
            // and trusts the device's distances to do it, so a torn
            // (index, distance) pair promotes a wrong neighbour here rather
            // than merely mislabelling a right one.
            let bad_dist = (0..n)
                .map(|i| {
                    graph.knn_graph[i * k..(i + 1) * k]
                        .iter()
                        .filter(|(j, d)| {
                            let true_d: f32 = (0..dim)
                                .map(|c| {
                                    let diff = mat[(i, c)] - mat[(*j as usize, c)];
                                    diff * diff
                                })
                                .sum();
                            (true_d - d).abs() > 1e-3 * true_d.max(1.0)
                        })
                        .count()
                })
                .sum::<usize>();
            assert_eq!(
                bad_dist, 0,
                "C={c} returned distances that do not match their pair"
            );

            let recall = recall_at_k(&graph.knn_graph, &truth, n, k);
            println!("  C={c} recall {recall:.3}");
            assert!(
                recall > 0.9,
                "recall {recall:.3} too low at C={c} on well-separated blobs"
            );
            assert!(
                recall >= base_recall,
                "C={c} recall {recall:.3} fell below the unbatched baseline {base_recall:.3}"
            );
        }
    }

    #[test]
    fn test_clustered_cosine_builds_a_full_graph() {
        let Some(device) = try_device() else { return };
        let (mat, n) = blob_data(6, 40, 12);
        let k = 5;
        let params = ClusteredBuildParams::new(Some(3), 0.5, 2, None);

        let graph = build_clustered_knn_graph_gpu::<f32>(
            mat.as_ref(),
            Dist::Cosine,
            Some(k),
            Some(4 * k),
            Some(30),
            None,
            None,
            None,
            None,
            Some(params),
            7,
            Verbosity::Quiet,
            device.clone().into(),
        )
        .unwrap();

        let filled = graph.knn_graph.iter().filter(|e| e.0 != SENTINEL).count();
        assert_eq!(filled, n * k);
        // Rows stay sorted ascending, which the merge is responsible for.
        for i in 0..n {
            let row = &graph.knn_graph[i * k..(i + 1) * k];
            assert!(row.windows(2).all(|w| w[0].1 <= w[1].1), "row {i} unsorted");
            assert!(
                row.iter().all(|e| e.0 as usize != i),
                "row {i} contains itself"
            );
        }
    }
}
