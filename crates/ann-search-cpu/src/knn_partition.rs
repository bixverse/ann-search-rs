//! Host-side partitioning shared by the batched NN-Descent builds on wgpu and
//! MLX.
//!
//! k-means picks the cluster centres, [`split_oversized_clusters`] breaks up
//! any cluster too large for one device working set, [`partition_memberships`]
//! gives every point its nearest cluster plus capped overlap, and
//! [`merge_cluster_into_global`] folds each cluster's subgraph into the global
//! kNN graph. The backends only supply the k-means and the per-cluster
//! NN-Descent.

use rand::rngs::StdRng;
use rand::SeedableRng;
use rayon::prelude::*;
use thousands::*;

use crate::nndescent::leaf_order;
use crate::prelude::*;
use ann_search_core::utils::k_means_utils::{assign_all_parallel, assign_all_parallel_top_m};
use ann_search_core::utils::nndescent_utils::SENTINEL_PID;
use ann_search_core::utils::SEED_MIX_32;

/// [`SENTINEL_PID`] as stored in the `u32` global graph.
pub const SENTINEL: u32 = SENTINEL_PID as u32;

////////////
// Consts //
////////////

/// Headroom left on the per-cluster device footprint.
///
/// The planner sizes `C` so a cluster of the mean size uses this fraction of
/// the budget, and the membership cap is the mean size divided by it. `0.6`
/// tolerates a largest cluster two thirds above the mean before anything
/// busts.
pub const CLUSTER_BUDGET_FRACTION: f64 = 0.6;

/// Largest mean cluster size the planner proposes, overlap included.
///
/// The budget covers one binding, while a build holds many, so without this a
/// large dataset gets clusters that each fit the device limit and together
/// exhaust the memory of the machine. A fixed size rather than a share of the
/// memory, which the backends do not all report. Not tuned.
pub const MAX_MEAN_CLUSTER_SIZE: usize = 5_000_000;

/// Largest `C` the planner will propose, and the most a split grows to.
pub const MAX_CLUSTERS: usize = 4096;

/// Default fraction of the dataset used to train the cluster centroids.
///
/// The cuML batching scheme uses 10% and notes that is normally enough to
/// recover a usable set of centres.
pub const DEFAULT_SAMPLE_FRAC: f32 = 0.1;

/// Clusters each point joins by default.
pub const DEFAULT_N_ASSIGN: usize = 2;

/// Most assign-and-split rounds before giving up on an oversized cluster.
///
/// Each round at least halves every cluster it splits, so a cluster many
/// times the target is through in a few rounds; the bound only stops a
/// partition that no k-means can shrink from looping.
pub const MAX_SPLIT_ROUNDS: usize = 8;

/// Fewest training rows per centroid, for the top-level k-means and for every
/// sub-k-means of a split.
pub const MIN_TRAIN_PER_CLUSTER: usize = 256;

///////////////
// Partition //
///////////////

/// Split every cluster with more than `target` primaries, until all fit.
///
/// k-means does not bound cluster sizes, and real embeddings often have a
/// dense core that any `C` leaves in one or two oversized clusters. Each round
/// assigns every point to its nearest centroid; a cluster over `target` gets a
/// sub-k-means on a subsample of its own members into
/// `ceil(primaries / target)` pieces, which replace it in the centroid set.
/// The next round reassigns against the grown set, so the size check always
/// sees the true nearest-centroid partition rather than the split's local one.
///
/// Shaving points off an oversized cluster's boundary instead moves them away
/// from their own neighbourhood and costs recall; a split keeps each piece
/// geometrically compact.
///
/// ### Params
///
/// * `data` - All vectors, flattened row-major `n * dim`
/// * `data_norms` - L2 norms per point; only read for cosine
/// * `dim` - Embedding dimensions
/// * `n` - Number of vectors
/// * `centroids` - Initial centroids, flattened row-major `C * dim`
/// * `target` - Most primaries a cluster may keep
/// * `metric` - Distance metric
/// * `sample_frac` - Fraction of a cluster's members its sub-k-means trains on
/// * `train_cap` - Most rows one training upload may hold
/// * `seed` - Random seed
/// * `train` - The backend's k-means: `(rows, n_rows, n_centroids, seed)` to
///   `n_centroids * dim` centroids
///
/// ### Returns
///
/// `(centroids, n_split)`: the grown centroid set and how many clusters were
/// split. Stops with a warning when a round fails to shrink the largest
/// cluster (duplicated points no k-means can separate), when the set reaches
/// `MAX_CLUSTERS` or after `MAX_SPLIT_ROUNDS` rounds; the oversized cluster
/// then fails at allocation.
#[allow(clippy::too_many_arguments)]
pub fn split_oversized_clusters<T, F>(
    data: &[T],
    data_norms: &[T],
    dim: usize,
    n: usize,
    mut centroids: Vec<T>,
    target: usize,
    metric: &Dist,
    sample_frac: f32,
    train_cap: usize,
    seed: usize,
    mut train: F,
) -> Result<(Vec<T>, usize), AnnSearchErrors>
where
    T: AnnSearchFloat,
    F: FnMut(&[T], usize, usize, usize) -> Result<Vec<T>, AnnSearchErrors>,
{
    let target = target.max(1);
    let mut n_split = 0;
    let mut prev_max = usize::MAX;

    // One round more than the split budget: the last only checks the sizes the
    // final split left, so running out of rounds warns like any other stop.
    for round in 0..=MAX_SPLIT_ROUNDS {
        let c_now = centroids.len() / dim;
        let centroid_norms: Vec<T> = if *metric == Dist::Cosine {
            centroids
                .chunks_exact(dim)
                .map(T::calculate_l2_norm)
                .collect()
        } else {
            vec![T::one(); c_now]
        };
        let nearest = assign_all_parallel(
            data,
            data_norms,
            dim,
            n,
            &centroids,
            &centroid_norms,
            c_now,
            metric,
        );

        let mut counts = vec![0usize; c_now];
        for &a in &nearest {
            counts[a as usize] += 1;
        }
        let max_count = counts.iter().copied().max().unwrap_or(0);
        if max_count <= target {
            break;
        }
        if max_count >= prev_max || c_now >= MAX_CLUSTERS || round == MAX_SPLIT_ROUNDS {
            println!(
                "[WARNING] Clustered NNDescent: largest cluster still holds {} points against a target of {}; stopping the split at {} clusters",
                max_count.separate_with_underscores(),
                target.separate_with_underscores(),
                c_now,
            );
            break;
        }
        prev_max = max_count;

        // Slot per oversized cluster, then one pass to collect their members.
        let mut slot = vec![usize::MAX; c_now];
        let mut over = Vec::new();
        for c in 0..c_now {
            if counts[c] > target {
                slot[c] = over.len();
                over.push(c);
            }
        }
        let mut members: Vec<Vec<u32>> = over
            .iter()
            .map(|&c| Vec::with_capacity(counts[c]))
            .collect();
        for (i, &a) in nearest.iter().enumerate() {
            let s = slot[a as usize];
            if s != usize::MAX {
                members[s].push(i as u32);
            }
        }

        for (s, &c) in over.iter().enumerate() {
            let size = members[s].len();
            let pieces = size
                .div_ceil(target)
                .min(MAX_CLUSTERS + 1 - centroids.len() / dim);
            if pieces < 2 {
                continue;
            }
            let split_seed = seed
                .wrapping_add((round * MAX_CLUSTERS + c + 1).wrapping_mul(SEED_MIX_32 as usize));

            let n_sub = ((size as f32 * sample_frac) as usize)
                .max(pieces * MIN_TRAIN_PER_CLUSTER)
                .min(size)
                .min(train_cap);
            let mut rng = StdRng::seed_from_u64(split_seed as u64);
            let mut sub = vec![T::zero(); n_sub * dim];
            for (row, j) in sub
                .chunks_exact_mut(dim)
                .zip(rand::seq::index::sample(&mut rng, size, n_sub))
            {
                let g = members[s][j] as usize;
                row.copy_from_slice(&data[g * dim..(g + 1) * dim]);
            }

            let children = train(&sub, n_sub, pieces, split_seed)?;
            centroids[c * dim..(c + 1) * dim].copy_from_slice(&children[..dim]);
            centroids.extend_from_slice(&children[dim..]);
            n_split += 1;
        }
    }

    Ok((centroids, n_split))
}

/// Cluster member lists with every point's nearest cluster and as many of its
/// further ones as fit under `cap`.
///
/// Plain top-`m` overlap does not bound cluster sizes: on real embeddings one
/// centroid near the middle of the data is nearly everyone's second choice, and
/// its cluster ends up holding almost the whole dataset. Primary memberships
/// always stay. Within each cluster the further memberships are then kept in
/// order of margin, `d(x, c) - d(x, c_primary)`, smallest first, so the points
/// closest to the boundary are the ones that overlap.
///
/// ### Params
///
/// * `data` - All vectors, flattened row-major `n * dim`
/// * `data_norms` - L2 norms per point; only read for cosine
/// * `dim` - Embedding dimensions
/// * `centroids` - Centroids, flattened row-major `k * dim`
/// * `centroid_norms` - L2 norms per centroid; only read for cosine
/// * `assignments` - `n * m` cluster ids from `assign_all_parallel_top_m`,
///   nearest first
/// * `m` - Clusters each point joined
/// * `k` - Number of clusters
/// * `cap` - Most members a cluster takes; primaries are never dropped
/// * `metric` - Distance metric
///
/// ### Returns
///
/// `(members, offsets, dropped)`: cluster `c` owns
/// `members[offsets[c]..offsets[c + 1]]`, and `dropped` counts the further
/// memberships the cap removed.
#[allow(clippy::too_many_arguments)]
pub fn capped_memberships<T>(
    data: &[T],
    data_norms: &[T],
    dim: usize,
    centroids: &[T],
    centroid_norms: &[T],
    assignments: &[u32],
    m: usize,
    k: usize,
    cap: usize,
    metric: &Dist,
) -> (Vec<u32>, Vec<u32>, usize)
where
    T: AnnSearchFloat,
{
    let n = assignments.len() / m;
    let dist = |i: usize, c: usize| -> T {
        let v = &data[i * dim..(i + 1) * dim];
        let cent = &centroids[c * dim..(c + 1) * dim];
        match metric {
            Dist::Cosine => {
                let denom = data_norms[i] * centroid_norms[c];
                if denom > T::zero() {
                    T::one() - T::dot_simd(v, cent) / denom
                } else {
                    T::one()
                }
            }
            _ => T::euclidean_simd(v, cent),
        }
    };

    let mut primaries = vec![0usize; k];
    for i in 0..n {
        primaries[assignments[i * m] as usize] += 1;
    }

    // (cluster, margin, point) for every further membership, ranked per cluster.
    let mut further: Vec<(u32, T, u32)> = (0..n)
        .into_par_iter()
        .flat_map_iter(|i| {
            let d0 = dist(i, assignments[i * m] as usize);
            (1..m).map(move |j| {
                let c = assignments[i * m + j];
                (c, dist(i, c as usize) - d0, i as u32)
            })
        })
        .collect();
    further.par_sort_unstable_by(|a, b| {
        a.0.cmp(&b.0)
            .then(a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
            .then(a.2.cmp(&b.2))
    });

    let mut keep = vec![false; further.len()];
    let mut taken = primaries.clone();
    for (f, &(c, _, _)) in further.iter().enumerate() {
        let c = c as usize;
        if taken[c] < cap {
            keep[f] = true;
            taken[c] += 1;
        }
    }

    let mut offsets = vec![0u32; k + 1];
    for c in 0..k {
        offsets[c + 1] = offsets[c] + taken[c] as u32;
    }
    let mut cursor = offsets.clone();
    let mut members = vec![0u32; offsets[k] as usize];
    for i in 0..n {
        let c = assignments[i * m] as usize;
        members[cursor[c] as usize] = i as u32;
        cursor[c] += 1;
    }
    for (f, &(c, _, i)) in further.iter().enumerate() {
        if keep[f] {
            members[cursor[c as usize] as usize] = i;
            cursor[c as usize] += 1;
        }
    }

    let dropped = further.len() - keep.iter().filter(|&&x| x).count();
    (members, offsets, dropped)
}

/// Memberships for every cluster: the nearest, plus up to `n_assign - 1`
/// further ones while the cluster has room, each cluster's members in the leaf
/// order of one tree over the whole dataset.
///
/// The leaf order puts nearby rows next to each other, so the per-cluster local
/// join gathers from nearby memory.
///
/// ### Params
///
/// * `data` - All vectors, flattened row-major `n * dim`
/// * `data_norms` - L2 norms per point; only read for cosine
/// * `dim` - Embedding dimensions
/// * `n` - Number of vectors
/// * `centroids` - Final centroids, flattened row-major `C * dim`
/// * `n_assign` - Clusters each point joins at most
/// * `cap` - Most members a cluster takes; primaries are never dropped
/// * `metric` - Distance metric
/// * `seed` - Seeds the leaf-order tree
///
/// ### Returns
///
/// `(members, offsets, dropped)` as from [`capped_memberships`].
#[allow(clippy::too_many_arguments)]
pub fn partition_memberships<T>(
    data: &[T],
    data_norms: &[T],
    dim: usize,
    n: usize,
    centroids: &[T],
    n_assign: usize,
    cap: usize,
    metric: Dist,
    seed: usize,
) -> (Vec<u32>, Vec<u32>, usize)
where
    T: AnnSearchFloat,
{
    let n_clusters = centroids.len() / dim;
    let n_assign = n_assign.clamp(1, n_clusters);
    let centroid_norms: Vec<T> = if metric == Dist::Cosine {
        centroids
            .chunks_exact(dim)
            .map(T::calculate_l2_norm)
            .collect()
    } else {
        vec![T::one(); n_clusters]
    };

    let assignments = assign_all_parallel_top_m(
        data,
        data_norms,
        dim,
        n,
        centroids,
        &centroid_norms,
        n_clusters,
        n_assign,
        &metric,
    );
    let (mut members, offsets, dropped) = capped_memberships(
        data,
        data_norms,
        dim,
        centroids,
        &centroid_norms,
        &assignments,
        n_assign,
        n_clusters,
        cap,
        &metric,
    );

    let new_to_old = leaf_order(data, dim, metric, seed);
    let mut rank = vec![0u32; n];
    for (r, &old) in new_to_old.iter().enumerate() {
        rank[old as usize] = r as u32;
    }
    for c in 0..n_clusters {
        members[offsets[c] as usize..offsets[c + 1] as usize]
            .sort_unstable_by_key(|&g| rank[g as usize]);
    }

    (members, offsets, dropped)
}

/// Smallest cluster count whose per-cluster working set fits `budget`, with
/// clusters of at most [`MAX_MEAN_CLUSTER_SIZE`] points on average.
///
/// ### Params
///
/// * `n` - Number of vectors
/// * `overlap` - Clusters each point joins, so the partition holds
///   `overlap * n` memberships in total
/// * `budget` - Bytes one cluster may use, headroom already taken off
/// * `bytes_for` - Bytes the backend needs for a cluster of `m` points
///
/// ### Returns
///
/// 1 when `n` fits `budget` without overlap, whatever its size, else the
/// smallest `C` in `2..=MAX_CLUSTERS` that meets both, saturating at
/// `MAX_CLUSTERS`.
pub fn smallest_cluster_count(
    n: usize,
    overlap: usize,
    budget: usize,
    bytes_for: impl Fn(usize) -> usize,
) -> usize {
    if n == 0 || bytes_for(n) <= budget {
        return 1;
    }
    let overlap = overlap.max(1);
    (2..MAX_CLUSTERS)
        .find(|&c| {
            let mean = (overlap * n).div_ceil(c);
            mean <= MAX_MEAN_CLUSTER_SIZE && bytes_for(mean) <= budget
        })
        .unwrap_or(MAX_CLUSTERS)
}

///////////
// Merge //
///////////

/// Raw pointer wrapper for lock-free writes into the global graph.
///
/// Sound because of how the caller drives it: clusters are merged one at a
/// time, and within one cluster every member is a distinct global node, so no
/// two rayon tasks ever touch the same `g * k` block. Same argument and same
/// shape as [`ann_search_core::utils::nndescent_utils::UnsafeGraphPtr`], which cannot be
/// reused directly here because the global graph is a `(u32, T)` pair buffer
/// rather than a `Neighbour<T>` one.
///
/// ### Fields
#[derive(Copy, Clone)]
struct UnsafeRowPtr<T>(
    /// Raw mutable pointer to the flat `(id, distance)` buffer
    *mut (u32, T),
);

unsafe impl<T> Send for UnsafeRowPtr<T> {}
unsafe impl<T> Sync for UnsafeRowPtr<T> {}

/// Merge one cluster's subgraph into the global kNN graph.
///
/// Local node ids are mapped back through `members`, then each affected global
/// row is rebuilt as the best `k` of its existing entries plus the cluster's
/// `build_k` candidates.
///
/// Deduplication is by sort rather than by membership scan: sorting by
/// `(id, distance)` puts every repeat of the same neighbour adjacent with the
/// smallest distance first, so one linear pass keeps the best copy, and a
/// second sort ranks by distance. Sorting by distance first would not do:
/// copies from two subgraphs can carry slightly different `f32` distances. A
/// point that joined two clusters really does produce repeats.
///
/// ### Params
///
/// * `global` - Global graph `n * k`, updated in place
/// * `k` - Neighbours kept per node
/// * `members` - Global ids of this cluster's points, `m` entries
/// * `graph_idx` - Raw packed local ids from the device, `m * build_k`
/// * `graph_dist` - Matching distances, `m * build_k`
/// * `build_k` - Working degree the cluster ran at
pub fn merge_cluster_into_global<T>(
    global: &mut [(u32, T)],
    k: usize,
    members: &[u32],
    graph_idx: &[u32],
    graph_dist: &[T],
    build_k: usize,
) where
    T: AnnSearchFloat,
{
    let pid_mask = 0x7FFFFFFFu32;
    let m = members.len();
    let base = UnsafeRowPtr(global.as_mut_ptr());

    (0..m).into_par_iter().for_each(|local| {
        let rows = base;
        let g = members[local] as usize;

        // Soundness guard, not an optimisation.
        if local > 0 && members[local - 1] == members[local] {
            return;
        }

        let mut merged: Vec<(u32, T)> = Vec::with_capacity(k + build_k);

        // Existing global row.
        for slot in 0..k {
            // SAFETY: `g` is unique within this cluster, so this row is not
            // touched by any other task in this loop.
            let entry = unsafe { *rows.0.add(g * k + slot) };
            if entry.0 != SENTINEL {
                merged.push(entry);
            }
        }

        // This cluster's candidates, mapped to global ids.
        for j in 0..build_k {
            let local_pid = (graph_idx[local * build_k + j] & pid_mask) as usize;
            if local_pid >= m || local_pid == local {
                continue;
            }
            let cand = members[local_pid];
            if cand as usize != g {
                merged.push((cand, graph_dist[local * build_k + j]));
            }
        }

        // Deduplicate by id, then order by distance.
        merged.sort_unstable_by(|a, b| {
            a.0.cmp(&b.0)
                .then(a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
        });
        merged.dedup_by_key(|entry| entry.0);
        merged.sort_unstable_by(|a, b| {
            a.1.partial_cmp(&b.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.0.cmp(&b.0))
        });
        merged.truncate(k);

        for slot in 0..k {
            let value = merged
                .get(slot)
                .copied()
                .unwrap_or((SENTINEL, <T as num_traits::Float>::max_value()));
            // SAFETY: as above, `g * k + slot` is owned by this task alone.
            unsafe { *rows.0.add(g * k + slot) = value };
        }
    });
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use ann_search_core::utils::k_means_utils::{invert_assignments_csr, train_centroids};
    use ann_search_core::utils::rp_forest::compact_knn_rows;

    /// Points at 0, 1, 2, ... on a line, so every squared distance is
    /// `(i - j)^2` and the expected merge output can be written down.
    fn line_points(n: usize) -> Vec<f32> {
        (0..n).map(|i| i as f32).collect()
    }

    /// Four points on a line, two centroids at 0 and 10. Point 4 sits next to
    /// centroid 0, the others next to centroid 1.
    fn line_partition() -> (Vec<f32>, Vec<f32>, Vec<u32>) {
        let data = vec![1.0f32, 6.0, 8.0, 9.0, 0.5];
        let centroids = vec![0.0f32, 10.0];
        let assign = vec![0u32, 1, 1, 0, 1, 0, 1, 0, 0, 1];
        (data, centroids, assign)
    }

    #[test]
    fn test_capped_memberships_matches_top_m_when_the_cap_is_loose() {
        let (data, centroids, assign) = line_partition();
        let (members, offsets, dropped) = capped_memberships(
            &data,
            &[],
            1,
            &centroids,
            &[],
            &assign,
            2,
            2,
            usize::MAX,
            &Dist::SquaredEuclidean,
        );
        let (ref_members, ref_offsets) = invert_assignments_csr(&assign, 5, 2, 2);
        assert_eq!(dropped, 0);
        assert_eq!(offsets, ref_offsets);
        for c in 0..2 {
            let mut a = members[offsets[c] as usize..offsets[c + 1] as usize].to_vec();
            let mut b = ref_members[ref_offsets[c] as usize..ref_offsets[c + 1] as usize].to_vec();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b);
        }
    }

    #[test]
    fn test_capped_memberships_keeps_primaries_and_the_smallest_margins() {
        let (data, centroids, assign) = line_partition();
        // Cluster 0 has primaries {0, 4}, cluster 1 has {1, 2, 3}. A cap of 3
        // leaves one overlap slot in cluster 0 and none in cluster 1.
        let (members, offsets, dropped) = capped_memberships(
            &data,
            &[],
            1,
            &centroids,
            &[],
            &assign,
            2,
            2,
            3,
            &Dist::SquaredEuclidean,
        );
        assert_eq!(dropped, 4);
        let mut c0 = members[offsets[0] as usize..offsets[1] as usize].to_vec();
        c0.sort_unstable();
        // Point 1 (x = 6) is the closest of {1, 2, 3} to the boundary.
        assert_eq!(c0, vec![0, 1, 4]);
        let mut c1 = members[offsets[1] as usize..offsets[2] as usize].to_vec();
        c1.sort_unstable();
        assert_eq!(c1, vec![1, 2, 3]);
    }

    #[test]
    fn test_merge_into_empty_global_takes_the_cluster_rows() {
        let (k, build_k, n) = (2usize, 2usize, 4usize);
        let mut global = vec![(SENTINEL, f32::MAX); n * k];
        // Cluster holds global nodes 1 and 3, two apart on the line.
        let members = vec![1u32, 3];
        let graph_idx = vec![1u32, 0x7FFFFFFF, 0u32, 0x7FFFFFFF];
        let graph_dist = vec![4.0f32, f32::MAX, 4.0, f32::MAX];

        merge_cluster_into_global(&mut global, k, &members, &graph_idx, &graph_dist, build_k);

        assert_eq!(global[k], (3, 4.0));
        assert_eq!(global[k + 1].0, SENTINEL);
        assert_eq!(global[3 * k], (1, 4.0));
        // Untouched rows stay sentinel.
        assert_eq!(global[0].0, SENTINEL);
        assert_eq!(global[2 * k].0, SENTINEL);
    }

    #[test]
    fn test_merge_keeps_best_k_and_dedups_across_clusters() {
        let (k, build_k, n) = (2usize, 2usize, 3usize);
        let mut global = vec![(SENTINEL, f32::MAX); n * k];
        // Node 0 already knows node 2, four away.
        global[0] = (2, 4.0);

        // This cluster proposes node 2 again, a genuine repeat, plus the
        // closer node 1.
        let members = vec![0u32, 1, 2];
        let graph_idx = vec![2u32, 1, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF];
        let graph_dist = vec![4.0f32, 1.0, f32::MAX, f32::MAX, f32::MAX, f32::MAX];

        merge_cluster_into_global(&mut global, k, &members, &graph_idx, &graph_dist, build_k);

        assert_eq!(global[0], (1, 1.0), "the closer neighbour must lead");
        assert_eq!(global[1], (2, 4.0), "the repeat must appear exactly once");
    }

    #[test]
    fn test_merge_orders_by_distance_not_slot_order() {
        // The merge ranks across two subgraphs, so it must sort rather than
        // take rows in the order the device happened to lay them out.
        let (k, build_k, n) = (2usize, 2usize, 4usize);
        let mut global = vec![(SENTINEL, f32::MAX); n * k];
        let members: Vec<u32> = (0..n as u32).collect();
        // Row 0 offers node 3 (nine away) first and node 1 (one away) second.
        let graph_idx = vec![
            3u32, 1, //
            0x7FFFFFFF, 0x7FFFFFFF, //
            0x7FFFFFFF, 0x7FFFFFFF, //
            0x7FFFFFFF, 0x7FFFFFFF,
        ];
        let graph_dist = vec![
            9.0f32,
            1.0, //
            f32::MAX,
            f32::MAX, //
            f32::MAX,
            f32::MAX, //
            f32::MAX,
            f32::MAX,
        ];

        merge_cluster_into_global(&mut global, k, &members, &graph_idx, &graph_dist, build_k);

        assert_eq!(global[0], (1, 1.0));
        assert_eq!(global[1], (3, 9.0));
    }

    #[test]
    fn test_merge_with_identity_members_matches_compact_knn_rows() {
        // When a "cluster" is the whole dataset, merging its graph into an
        // empty global must be at least as good as what the unbatched path's
        // compaction produces from the same graph, and free of the repeats the
        // compaction leaves in (it takes the first `k` valid slots without
        // deduplicating, so a row offering the same neighbour twice wastes a
        // slot).

        let (n, k, build_k) = (16usize, 4usize, 8usize);
        let members: Vec<u32> = (0..n as u32).collect();
        let pts = line_points(n);

        // Deterministic pseudo-graph with some sentinels and self-edges. The
        // distances here are the *true* ones and each row is sorted by them,
        // which is the regime both paths assume: neither recomputes, so a
        // fabricated distance would make the comparison meaningless.
        let mut graph_idx = vec![0u32; n * build_k];
        let mut graph_dist = vec![0.0f32; n * build_k];
        for i in 0..n {
            let mut cands: Vec<u32> = (0..build_k)
                .map(|j| {
                    let raw = (i * 7 + j * 3) % (n + 2);
                    if raw >= n {
                        0x7FFFFFFF
                    } else {
                        raw as u32
                    }
                })
                .collect();
            cands.sort_by(|a, b| {
                let da = if *a == 0x7FFFFFFF {
                    f32::MAX
                } else {
                    (pts[i] - pts[*a as usize]).powi(2)
                };
                let db = if *b == 0x7FFFFFFF {
                    f32::MAX
                } else {
                    (pts[i] - pts[*b as usize]).powi(2)
                };
                da.partial_cmp(&db).unwrap()
            });
            for (j, &c) in cands.iter().enumerate() {
                graph_idx[i * build_k + j] = c;
                graph_dist[i * build_k + j] = if c == 0x7FFFFFFF {
                    f32::MAX
                } else {
                    (pts[i] - pts[c as usize]).powi(2)
                };
            }
        }

        let compacted = compact_knn_rows(&graph_idx, &graph_dist, n, k, build_k);

        let mut global = vec![(SENTINEL, f32::MAX); n * k];
        merge_cluster_into_global(&mut global, k, &members, &graph_idx, &graph_dist, build_k);

        for i in 0..n {
            // The k nearest *distinct* candidates the row offers, worked out
            // independently of either implementation.
            let mut cands: Vec<(usize, f32)> = graph_idx[i * build_k..(i + 1) * build_k]
                .iter()
                .map(|raw| (raw & 0x7FFFFFFF) as usize)
                .filter(|&j| j < n && j != i)
                .map(|j| (j, (pts[i] - pts[j]).powi(2)))
                .collect();
            cands.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap().then(a.0.cmp(&b.0)));
            cands.dedup_by_key(|e| e.0);
            cands.truncate(k);

            let got: Vec<(usize, f32)> = global[i * k..(i + 1) * k]
                .iter()
                .filter(|e| e.0 != SENTINEL)
                .map(|&(j, d)| (j as usize, d))
                .collect();
            assert_eq!(got, cands, "row {i}");

            // And it is never worse than the compaction, which spends slots on
            // repeats because it does not deduplicate.
            let compact_ids: Vec<u32> = compacted[i * k..(i + 1) * k]
                .iter()
                .map(|e| e.0)
                .filter(|&j| j != SENTINEL)
                .collect();
            let mut distinct = compact_ids.clone();
            distinct.sort_unstable();
            distinct.dedup();
            assert!(
                got.len() >= distinct.len(),
                "row {i}: merge kept {} distinct neighbours, compaction managed {}",
                got.len(),
                distinct.len()
            );
        }
    }

    #[test]
    fn test_split_oversized_clusters_brings_every_cluster_under_target() {
        // Four tight blobs of 100 points on a line, one centroid for all of them.
        let (n, dim) = (400usize, 2usize);
        let data: Vec<f32> = (0..n)
            .flat_map(|i| {
                let blob = (i / 100) as f32 * 50.0;
                let jitter = (i % 100) as f32 * 0.01;
                [blob + jitter, jitter]
            })
            .collect();
        let target = 120;

        let (centroids, n_split) = split_oversized_clusters(
            &data,
            &[],
            dim,
            n,
            data[..dim].to_vec(),
            target,
            &Dist::SquaredEuclidean,
            1.0,
            usize::MAX,
            7,
            |rows, n_rows, c, seed| {
                train_centroids(
                    rows,
                    dim,
                    n_rows,
                    c,
                    &Dist::SquaredEuclidean,
                    None,
                    seed,
                    Verbosity::Quiet,
                )
            },
        )
        .unwrap();

        let c = centroids.len() / dim;
        assert!(n_split >= 1);
        let nearest = assign_all_parallel(
            &data,
            &[],
            dim,
            n,
            &centroids,
            &vec![1.0; c],
            c,
            &Dist::SquaredEuclidean,
        );
        let mut counts = vec![0usize; c];
        for &a in &nearest {
            counts[a as usize] += 1;
        }
        assert!(
            counts.iter().all(|&x| x <= target),
            "cluster sizes {counts:?} over target {target}"
        );
    }

    #[test]
    fn test_smallest_cluster_count_edges() {
        let bytes = |m: usize| m;
        assert_eq!(smallest_cluster_count(0, 2, 0, bytes), 1);
        assert_eq!(smallest_cluster_count(100, 2, 100, bytes), 1);
        // 202 memberships: 101 per cluster at C = 2 is one over the budget.
        assert_eq!(smallest_cluster_count(101, 2, 100, bytes), 3);
        // Overlap 0 counts as 1.
        assert_eq!(smallest_cluster_count(101, 0, 100, bytes), 2);
        assert_eq!(smallest_cluster_count(101, 2, 0, bytes), MAX_CLUSTERS);
    }

    #[test]
    fn test_smallest_cluster_count_caps_the_mean_size() {
        let n = 24_000_000;
        // Fits as one build: the cap does not force a split.
        assert_eq!(smallest_cluster_count(n, 2, n, |m| m), 1);
        // Just over budget: two clusters would fit it, the cap asks for more.
        assert_eq!(smallest_cluster_count(n, 1, n - 1, |m| m), 5);
        assert_eq!(smallest_cluster_count(n, 2, n - 1, |m| m), 10);
        // A budget tighter than the cap still decides.
        assert_eq!(smallest_cluster_count(n, 2, 1_000_000, |m| m), 48);
    }

    #[test]
    fn test_partition_memberships_matches_capped_memberships() {
        // Leaf ordering permutes within a cluster only: member sets and
        // offsets must equal the unordered partition.
        let (n, dim, c, m) = (300usize, 2usize, 3usize, 2usize);
        let data: Vec<f32> = (0..n * dim)
            .map(|idx| ((idx * 7919 + 13) % 997) as f32 * 0.1)
            .collect();
        let centroids = data[..c * dim].to_vec();
        let ones = vec![1.0f32; c];
        let assign = assign_all_parallel_top_m(
            &data,
            &[],
            dim,
            n,
            &centroids,
            &ones,
            c,
            m,
            &Dist::SquaredEuclidean,
        );
        let cap = 180;
        let (ref_members, ref_offsets, ref_dropped) = capped_memberships(
            &data,
            &[],
            dim,
            &centroids,
            &ones,
            &assign,
            m,
            c,
            cap,
            &Dist::SquaredEuclidean,
        );
        let (members, offsets, dropped) = partition_memberships(
            &data,
            &[],
            dim,
            n,
            &centroids,
            m,
            cap,
            Dist::SquaredEuclidean,
            3,
        );
        assert_eq!(offsets, ref_offsets);
        assert_eq!(dropped, ref_dropped);
        for cl in 0..c {
            let range = offsets[cl] as usize..offsets[cl + 1] as usize;
            let mut a = members[range.clone()].to_vec();
            let mut b = ref_members[range].to_vec();
            a.sort_unstable();
            b.sort_unstable();
            assert_eq!(a, b, "cluster {cl}");
        }
    }

    #[test]
    fn test_split_stops_on_identical_points() {
        let (n, dim) = (50usize, 2usize);
        let data = vec![1.0f32; n * dim];
        let (centroids, n_split) = split_oversized_clusters(
            &data,
            &[],
            dim,
            n,
            data[..dim].to_vec(),
            10,
            &Dist::SquaredEuclidean,
            1.0,
            usize::MAX,
            7,
            |rows, _, pieces, _| Ok(rows[..dim].repeat(pieces)),
        )
        .unwrap();
        // One split that could not shrink anything, then the stop.
        assert_eq!(n_split, 1);
        assert_eq!(centroids.len() / dim, n.div_ceil(10));
    }

    #[test]
    fn test_split_stops_at_max_clusters() {
        let (n, dim) = (5_000usize, 1usize);
        let data = line_points(n);
        let (centroids, n_split) = split_oversized_clusters(
            &data,
            &[],
            dim,
            n,
            vec![0.0],
            1,
            &Dist::SquaredEuclidean,
            1.0,
            usize::MAX,
            7,
            |rows, _, pieces, _| Ok(rows[..pieces * dim].to_vec()),
        )
        .unwrap();
        assert_eq!(n_split, 1);
        assert_eq!(centroids.len() / dim, MAX_CLUSTERS);
    }

    #[test]
    fn test_split_stops_after_max_split_rounds() {
        // Each split peels off only the largest point, so the big cluster
        // shrinks by one per round and never reaches the target.
        let (n, dim) = (100usize, 1usize);
        let data = line_points(n);
        let (centroids, n_split) = split_oversized_clusters(
            &data,
            &[],
            dim,
            n,
            vec![0.0],
            90,
            &Dist::SquaredEuclidean,
            1.0,
            usize::MAX,
            7,
            |rows, _, _, _| {
                let mut sorted = rows.to_vec();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let top = sorted.len();
                Ok(vec![sorted[top - 2], sorted[top - 1]])
            },
        )
        .unwrap();
        assert_eq!(n_split, MAX_SPLIT_ROUNDS);
        assert_eq!(centroids.len() / dim, 1 + MAX_SPLIT_ROUNDS);
    }
}
