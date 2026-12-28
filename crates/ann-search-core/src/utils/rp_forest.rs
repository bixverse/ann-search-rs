//! Host-side pieces of the random-projection forest and the NN-Descent
//! graph handoff, shared by the wgpu (`ann-search-gpu`) and MLX
//! (`ann-search-mlx`) builds. The device computes the projections; everything
//! here runs on the host.

use rand::rngs::SmallRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

use crate::prelude::*;
use crate::utils::heap_structs::OrderedFloat;
use crate::utils::nndescent_utils::SENTINEL_PID;
use crate::utils::SEED_MIX;

/// CSR leaves of one tree: `(leaf_points, leaf_offsets, n_leaves)`.
pub type LeafStructure = (Vec<u32>, Vec<u32>, usize);

/// Trees whose routing data the [`ForestRouter`] keeps.
pub const N_ROUTER_TREES: usize = 5;

/////////////
// Helpers //
/////////////

/// Default forest size for the NNDescent graph initialisation.
///
/// An `n^0.25` rule, capped at 20. Sits in its own function because the
/// clustered driver recomputes it per cluster rather than once for the whole
/// dataset: a cluster of `2n/C` points wants the forest its own size implies,
/// not the one the full dataset would.
///
/// ### Params
///
/// * `n` - Number of vectors the forest will index
///
/// ### Returns
///
/// Number of random-projection trees to build.
pub fn default_forest_trees(n: usize) -> usize {
    (5 + ((n as f64).powf(0.25)).round() as usize).min(20)
}

/// Compact the wide NNDescent working graph down to `k` neighbours per node.
///
/// The device keeps `build_k` slots per node so the descent has room to
/// manoeuvre; callers want `k`. Drops self-edges, sentinels and out-of-range
/// ids, keeps the first `k` survivors, and sorts each row ascending by
/// distance.
///
/// ### Params
///
/// * `graph_idx` - Raw packed ids from the device, `n * build_k`; the top bit
///   is the is-new flag and is masked off here
/// * `graph_dist` - Matching distances, `n * build_k`
/// * `n` - Number of nodes
/// * `k` - Neighbours to keep per node
/// * `build_k` - Working degree the device ran at
///
/// ### Returns
///
/// Flat `n * k` graph, row `i` at `[i * k, (i + 1) * k)`, unfilled slots left
/// as `(SENTINEL_PID as u32, T::max_value())`.
pub fn compact_knn_rows<T>(
    graph_idx: &[u32],
    graph_dist: &[T],
    n: usize,
    k: usize,
    build_k: usize,
) -> Vec<(u32, T)>
where
    T: AnnSearchFloat,
{
    let pid_mask = SENTINEL_PID as u32;
    let sentinel = SENTINEL_PID;

    let mut knn_graph = vec![(SENTINEL_PID as u32, <T as num_traits::Float>::max_value()); n * k];

    knn_graph
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(i, slot)| {
            let mut written = 0;
            for j in 0..build_k {
                if written >= k {
                    break;
                }
                let pid = (graph_idx[i * build_k + j] & pid_mask) as usize;
                if pid < n && pid != i && pid != sentinel {
                    slot[written] = (pid as u32, graph_dist[i * build_k + j]);
                    written += 1;
                }
            }
            slot.sort_unstable_by(|a, b| {
                a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal)
            });
        });

    knn_graph
}

/// Map a compacted graph built on permuted rows back to the original ids.
///
/// ### Params
///
/// * `graph` - Flat `n * k` graph over the permuted rows, as returned by
///   [`compact_knn_rows`]
/// * `k` - Row length
/// * `new_to_old` - Original id of each permuted row
///
/// ### Returns
///
/// The same graph with rows and ids in the original order; sentinel slots
/// stay sentinel.
pub fn unpermute_knn_rows<T>(graph: &[(u32, T)], k: usize, new_to_old: &[u32]) -> Vec<(u32, T)>
where
    T: AnnSearchFloat,
{
    let sentinel = SENTINEL_PID as u32;
    let mut old_to_new = vec![0u32; new_to_old.len()];
    for (new, &old) in new_to_old.iter().enumerate() {
        old_to_new[old as usize] = new as u32;
    }
    let mut out = vec![(sentinel, <T as num_traits::Float>::max_value()); graph.len()];
    out.par_chunks_mut(k)
        .zip(old_to_new.par_iter())
        .for_each(|(row, &new)| {
            let src = &graph[new as usize * k..(new as usize + 1) * k];
            for (slot, &(id, d)) in row.iter_mut().zip(src) {
                if id != sentinel {
                    *slot = (new_to_old[id as usize], d);
                }
            }
        });
    out
}

/// Build leaf-point arrays from final partition IDs.
///
/// Groups points by partition, sorts them, and builds a CSR-style offset
/// array for subsequent per-leaf device kernels.
///
/// ### Params
///
/// * `partition_ids` - Partition ID per point, length `n`
/// * `n` - Number of points
///
/// ### Returns
///
/// `(leaf_points, leaf_offsets, n_leaves)` where `leaf_points` is the
/// global point IDs sorted by partition, `leaf_offsets` is the CSR offset
/// array of length `n_leaves + 1`, and `n_leaves` is the number of distinct
/// partitions.
pub fn build_leaf_structure(partition_ids: &[u32], n: usize) -> LeafStructure {
    let mut sorted: Vec<(u32, u32)> = partition_ids
        .iter()
        .enumerate()
        .map(|(i, &pid)| (pid, i as u32))
        .collect();
    sorted.par_sort_unstable_by_key(|&(pid, _)| pid);

    let leaf_points: Vec<u32> = sorted.iter().map(|&(_, idx)| idx).collect();

    let mut leaf_offsets = vec![0u32];
    for i in 1..n {
        if sorted[i].0 != sorted[i - 1].0 {
            leaf_offsets.push(i as u32);
        }
    }
    leaf_offsets.push(n as u32);

    let n_leaves = leaf_offsets.len() - 1;
    (leaf_points, leaf_offsets, n_leaves)
}

/// Compute per-partition median dot values on CPU.
///
/// Used after each random projection step to determine the split threshold
/// for bisecting each partition.
///
/// ### Params
///
/// * `partition_ids` - Current partition ID per point, length `n`
/// * `dot_values` - Dot product of each point with the projection vector,
///   length `n`
/// * `n_partitions` - Number of active partitions at the current tree level
///
/// ### Returns
///
/// Vector of length `n_partitions` containing the median dot value for each
/// partition. Empty partitions retain `T::zero()`.
pub fn compute_partition_medians<T: AnnSearchFloat>(
    partition_ids: &[u32],
    dot_values: &[T],
    n_partitions: usize,
) -> Vec<T> {
    // add 50% slack to the expected capacity to accommodate uneven splits
    // and drastically reduce reallocation thrashing.
    let expected_cap = dot_values.len() / n_partitions + (dot_values.len() / n_partitions / 2);
    let mut buckets: Vec<Vec<T>> = vec![Vec::with_capacity(expected_cap); n_partitions];

    for (&pid, &dot) in partition_ids.iter().zip(dot_values.iter()) {
        let p = pid as usize;
        if p < n_partitions {
            buckets[p].push(dot);
        }
    }

    buckets
        .into_par_iter()
        .map(|mut bucket| {
            if bucket.is_empty() {
                T::zero()
            } else {
                let mid = bucket.len() / 2;
                bucket.select_nth_unstable_by(mid, |a, b| {
                    a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)
                });
                bucket[mid]
            }
        })
        .collect()
}

/////////////////
// Forest host //
/////////////////

/// Every tree's random projections, generated up front.
///
/// Each level's projection is a function of the tree seed and the level index
/// alone, so a whole level block of any batch of trees is known before the
/// first partition step.
///
/// ### Params
///
/// * `n_trees` - Number of trees
/// * `max_depth` - Levels per tree
/// * `dim` - Unpadded dimensionality
/// * `dim_padded` - Row stride of the flat output
/// * `seed` - Base seed
///
/// ### Returns
///
/// `(projections_flat, level_vecs)`: `[n_trees * max_depth, dim_padded]`
/// zero-padded and tree-major, plus the same unit vectors per tree and level
pub fn forest_projections<T: AnnSearchFloat>(
    n_trees: usize,
    max_depth: usize,
    dim: usize,
    dim_padded: usize,
    seed: usize,
) -> (Vec<T>, Vec<Vec<Vec<T>>>) {
    let mut projections_flat = vec![T::zero(); n_trees * max_depth * dim_padded];
    let mut tree_level_vecs: Vec<Vec<Vec<T>>> = Vec::with_capacity(n_trees);
    for tree_idx in 0..n_trees {
        let tree_seed = (seed as u64).wrapping_add((tree_idx as u64).wrapping_mul(SEED_MIX));
        let mut level_vecs: Vec<Vec<T>> = Vec::with_capacity(max_depth);
        for level in 0..max_depth {
            let level_seed =
                tree_seed.wrapping_add((level as u64).wrapping_mul(0x517CC1B727220A95u64));
            let mut rng = SmallRng::seed_from_u64(level_seed);
            let mut random_vec = vec![T::zero(); dim];
            for v in random_vec.iter_mut() {
                *v = T::from_f64(rng.random_range(-1.0..1.0)).unwrap();
            }
            let norm_sq: T = random_vec.iter().map(|x| *x * *x).sum();
            let norm = num_traits::Float::sqrt(norm_sq);
            if norm > T::zero() {
                for x in random_vec.iter_mut() {
                    *x /= norm;
                }
            }
            let off = (tree_idx * max_depth + level) * dim_padded;
            projections_flat[off..off + dim].copy_from_slice(&random_vec);
            level_vecs.push(random_vec);
        }
        tree_level_vecs.push(level_vecs);
    }
    (projections_flat, tree_level_vecs)
}

/// Trees per forest batch: projected, partitioned and merged together.
pub const FOREST_TREES_PER_BATCH: usize = 5;

/// Byte budget for one batch's projections, `trees * max_depth * n` floats.
/// All trees at once is `n_trees * max_depth * n`, which at millions of
/// points is several GB on the device and again on the host.
pub const FOREST_DOTS_BUDGET_BYTES: usize = 1 << 30;

/// Trees per forest batch whose projections fit the budget.
///
/// ### Params
///
/// * `n` - Number of points
/// * `max_depth` - Levels per tree
/// * `elem_bytes` - Size of the float element type in bytes
/// * `budget_bytes` - Byte budget for one batch's projections
///
/// ### Returns
///
/// Trees per batch, between 1 and [`FOREST_TREES_PER_BATCH`]. One tree is the
/// floor even when it alone exceeds the budget.
pub fn plan_forest_batch(
    n: usize,
    max_depth: usize,
    elem_bytes: usize,
    budget_bytes: usize,
) -> usize {
    let per_tree = n * max_depth * elem_bytes;
    if per_tree == 0 {
        return FOREST_TREES_PER_BATCH;
    }
    (budget_bytes / per_tree).clamp(1, FOREST_TREES_PER_BATCH)
}

/// Node size above which the median and the split of a node run in parallel.
/// Below it, sibling nodes and other trees keep the cores busy. Not tuned.
const PAR_NODE_MIN: usize = 1 << 16;

/// Points per task inside a parallel node.
const PAR_NODE_CHUNK: usize = 1 << 14;

/// Keys sampled to bracket the median of a parallel node.
const MEDIAN_SAMPLE: usize = 1 << 12;

/// Element `len / 2` of `keys` in ascending order.
///
/// Large inputs are bracketed first: a strided sample gives two keys either
/// side of the median, one parallel sweep counts what lies below and collects
/// what lies between, and only that part is selected on.
///
/// ### Params
///
/// * `keys` - The keys, reordered; not empty
///
/// ### Returns
///
/// The upper median
fn upper_median<T: AnnSearchFloat>(keys: &mut [T]) -> T {
    let cmp = |a: &T, b: &T| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal);
    let mid = keys.len() / 2;
    if keys.len() >= PAR_NODE_MIN {
        let mut sample: Vec<T> = keys
            .iter()
            .step_by(keys.len() / MEDIAN_SAMPLE)
            .copied()
            .collect();
        sample.sort_unstable_by(cmp);
        let lo = sample[sample.len() * 9 / 20];
        let hi = sample[sample.len() * 11 / 20];
        let (below, mut between) = keys
            .par_chunks(PAR_NODE_CHUNK)
            .map(|chunk| {
                let below = chunk.iter().filter(|&&x| x < lo).count();
                let between: Vec<T> = chunk
                    .iter()
                    .copied()
                    .filter(|&x| x >= lo && x <= hi)
                    .collect();
                (below, between)
            })
            .reduce(
                || (0, Vec::new()),
                |mut a, b| {
                    a.0 += b.0;
                    a.1.extend(b.1);
                    a
                },
            );
        if below <= mid && mid < below + between.len() {
            return *between.select_nth_unstable_by(mid - below, cmp).1;
        }
    }
    *keys.select_nth_unstable_by(mid, cmp).1
}

/// Split one node and everything below it.
///
/// Both halves keep their ids ascending, so the reads of `dots` only ever move
/// forward. The two id buffers swap roles at every level.
///
/// ### Params
///
/// * `ids` - Points of the node, ascending
/// * `other` - Buffer of the same length
/// * `in_place` - Whether the leaves have to end up in `ids` rather than
///   `other`
/// * `dots` - The tree's projections from this level down, `[levels, n]`
/// * `n` - Number of points
/// * `medians` - Medians of the subtree in pre-order, `2^levels - 1`
/// * `leaf_sizes` - Leaf sizes of the subtree, `2^levels`
/// * `keys` - Scratch, reused across the nodes of one task
#[allow(clippy::too_many_arguments)]
fn split_node<T: AnnSearchFloat>(
    ids: &mut [u32],
    other: &mut [u32],
    in_place: bool,
    dots: &[T],
    n: usize,
    medians: &mut [T],
    leaf_sizes: &mut [u32],
    keys: &mut Vec<T>,
) {
    if medians.is_empty() || ids.is_empty() {
        leaf_sizes[0] = ids.len() as u32;
        if !in_place {
            other.copy_from_slice(ids);
        }
        return;
    }
    let (level_dots, deeper) = dots.split_at(n);
    let parallel = ids.len() >= PAR_NODE_MIN;

    keys.clear();
    if parallel {
        keys.par_extend(ids.par_iter().map(|&i| level_dots[i as usize]));
    } else {
        keys.extend(ids.iter().map(|&i| level_dots[i as usize]));
    }
    let median = upper_median(keys);
    let goes_left = |i: u32| level_dots[i as usize] <= median;

    let n_left = if parallel {
        let counts: Vec<usize> = ids
            .par_chunks(PAR_NODE_CHUNK)
            .map(|chunk| chunk.iter().filter(|&&i| goes_left(i)).count())
            .collect();
        let n_left = counts.iter().sum();
        let (mut left, mut right) = other.split_at_mut(n_left);
        let mut jobs = Vec::with_capacity(counts.len());
        for (chunk, &c) in ids.chunks(PAR_NODE_CHUNK).zip(&counts) {
            let (l, rest) = left.split_at_mut(c);
            left = rest;
            let (r, rest) = right.split_at_mut(chunk.len() - c);
            right = rest;
            jobs.push((chunk, l, r));
        }
        jobs.into_par_iter()
            .for_each(|(chunk, l, r)| scatter(chunk, l, r, goes_left));
        n_left
    } else {
        let n_left = ids.iter().filter(|&&i| goes_left(i)).count();
        let (left, right) = other.split_at_mut(n_left);
        scatter(ids, left, right, goes_left);
        n_left
    };

    medians[0] = median;
    let half = medians.len() / 2;
    let (med_l, med_r) = medians[1..].split_at_mut(half);
    let (leaf_l, leaf_r) = leaf_sizes.split_at_mut(half + 1);
    let (ids_l, ids_r) = ids.split_at_mut(n_left);
    let (new_l, new_r) = other.split_at_mut(n_left);
    let mut run = |keys: &mut Vec<T>| {
        split_node(new_l, ids_l, !in_place, deeper, n, med_l, leaf_l, keys);
    };
    if parallel {
        rayon::join(
            || run(&mut Vec::new()),
            || split_node(new_r, ids_r, !in_place, deeper, n, med_r, leaf_r, keys),
        );
    } else {
        run(keys);
        split_node(new_r, ids_r, !in_place, deeper, n, med_r, leaf_r, keys);
    }
}

/// Stable two-way partition of a run of ids.
///
/// ### Params
///
/// * `ids` - The run
/// * `left` - Receives the ids `goes_left` holds for
/// * `right` - Receives the others
/// * `goes_left` - The predicate
fn scatter(ids: &[u32], left: &mut [u32], right: &mut [u32], goes_left: impl Fn(u32) -> bool) {
    let (mut l, mut r) = (0, 0);
    for &i in ids {
        if goes_left(i) {
            left[l] = i;
            l += 1;
        } else {
            right[r] = i;
            r += 1;
        }
    }
}

/// Split a batch of trees against per-node medians and add the router trees
/// among them to `router`.
///
/// ### Params
///
/// * `dots` - `[batch * max_depth, n]` projections, level-major within each
///   tree
/// * `level_vecs` - Projection vectors per tree and level of the batch, from
///   [`forest_projections`]
/// * `first_tree` - Forest index of the batch's first tree
/// * `n` - Number of points
/// * `max_depth` - Levels per tree
/// * `router` - Router to extend with any of the first [`N_ROUTER_TREES`]
///   trees in the batch
///
/// ### Returns
///
/// Leaves per tree of the batch, ids ascending within a leaf
pub fn partition_trees<T: AnnSearchFloat>(
    dots: &[T],
    level_vecs: Vec<Vec<Vec<T>>>,
    first_tree: usize,
    n: usize,
    max_depth: usize,
    router: &mut ForestRouter<T>,
) -> Vec<LeafStructure> {
    let trees: Vec<(Vec<u32>, Vec<u32>, Vec<T>)> = (0..level_vecs.len())
        .into_par_iter()
        .map(|t| {
            let mut ids: Vec<u32> = (0..n as u32).collect();
            let mut other = vec![0u32; n];
            let mut medians = vec![T::zero(); (1 << max_depth) - 1];
            let mut leaf_sizes = vec![0u32; 1 << max_depth];
            split_node(
                &mut ids,
                &mut other,
                true,
                &dots[t * max_depth * n..(t + 1) * max_depth * n],
                n,
                &mut medians,
                &mut leaf_sizes,
                &mut Vec::new(),
            );
            (ids, leaf_sizes, medians)
        })
        .collect();

    let mut structures = Vec::with_capacity(trees.len());
    for (t, ((points, leaf_sizes, medians), vecs)) in trees.into_iter().zip(level_vecs).enumerate()
    {
        if first_tree + t < N_ROUTER_TREES {
            let mut rest = points.as_slice();
            let mut leaves: Vec<Vec<u32>> = leaf_sizes
                .iter()
                .map(|&size| {
                    let (leaf, tail) = rest.split_at(size as usize);
                    rest = tail;
                    leaf.to_vec()
                })
                .collect();
            let used = leaves
                .iter()
                .rposition(|l| !l.is_empty())
                .map_or(1, |i| i + 1);
            leaves.truncate(used);
            router.random_vecs.push(vecs);
            router.medians.push(medians_by_level(&medians, max_depth));
            router.leaves.push(leaves);
            router.n_trees += 1;
        }
        let mut offsets = vec![0u32];
        let mut end = 0u32;
        for size in leaf_sizes.into_iter().filter(|&s| s > 0) {
            end += size;
            offsets.push(end);
        }
        let n_leaves = offsets.len() - 1;
        structures.push((points, offsets, n_leaves));
    }
    structures
}

/// Pre-order subtree medians rearranged into one vector per level.
///
/// ### Params
///
/// * `medians` - Pre-order medians, `2^depth - 1`
/// * `depth` - Levels
///
/// ### Returns
///
/// Per level `l`, `2^l` medians by partition id
fn medians_by_level<T: AnnSearchFloat>(medians: &[T], depth: usize) -> Vec<Vec<T>> {
    (0..depth)
        .map(|level| {
            (0..1usize << level)
                .map(|p| {
                    // Walk from the root: left is the next slot, right skips
                    // the left subtree.
                    let mut at = 0;
                    for l in 0..level {
                        let right = p >> (level - 1 - l) & 1;
                        at += 1 + right * ((1 << (depth - 1 - l)) - 1);
                    }
                    medians[at]
                })
                .collect()
        })
        .collect()
}

//////////////////
// ForestRouter //
//////////////////

/// Lightweight query-time router reusing the forest's tree structure.
/// Replaces the Annoy index for beam search entry point selection.
pub struct ForestRouter<T: AnnSearchFloat> {
    /// Per tree, per level: random projection vector [n_trees][max_depth][dim]
    random_vecs: Vec<Vec<Vec<T>>>,
    /// Per tree, per level: median per partition [n_trees][max_depth][variable]
    medians: Vec<Vec<Vec<T>>>,
    /// Per tree: leaves[partition_id] -> point indices [n_trees][2^max_depth][]
    leaves: Vec<Vec<Vec<u32>>>,
    /// Tree depth
    max_depth: usize,
    /// Original (unpadded) dimensionality
    dim: usize,
    /// Number of trees stored for routing
    n_trees: usize,
}

impl<T: AnnSearchFloat> ForestRouter<T> {
    /// A router with no trees, filled by [`partition_trees`].
    ///
    /// ### Params
    ///
    /// * `max_depth` - Levels per tree
    /// * `dim` - Unpadded dimensionality
    ///
    /// ### Returns
    ///
    /// The empty router
    pub fn empty(max_depth: usize, dim: usize) -> Self {
        Self {
            random_vecs: Vec::new(),
            medians: Vec::new(),
            leaves: Vec::new(),
            max_depth,
            dim,
            n_trees: 0,
        }
    }

    /// Route a query through every stored tree using priority-queue
    /// traversal (same strategy as Annoy) to find entry point candidates.
    ///
    /// Explores multiple leaves per tree by backtracking to the most
    /// promising unexplored branches, ranked by distance to the split
    /// hyperplane.
    ///
    /// ### Params
    ///
    /// * `query` - The query for which to identify the entry points
    /// * `max_candidates` - Candidate budget, split evenly across the trees
    ///
    /// ### Returns
    ///
    /// Leaf-co-members
    pub fn find_entry_points(&self, query: &[T], max_candidates: usize) -> Vec<usize> {
        let mut candidates = Vec::new();
        let q = &query[..self.dim];
        let per_tree = (max_candidates / self.n_trees).max(1);

        for t in 0..self.n_trees {
            // Priority queue: (margin to hyperplane, pid, level)
            // Smallest margin = most promising unexplored branch
            let mut pq: BinaryHeap<Reverse<(OrderedFloat<T>, u32, usize)>> = BinaryHeap::new();
            pq.push(Reverse((OrderedFloat(T::zero()), 0u32, 0usize)));

            let mut found = 0usize;

            while let Some(Reverse((_, pid, level))) = pq.pop() {
                if found >= per_tree {
                    break;
                }

                if level >= self.max_depth {
                    // Reached a leaf
                    if let Some(leaf) = self.leaves[t].get(pid as usize) {
                        candidates.extend(leaf.iter().map(|&p| p as usize));
                        found += leaf.len();
                    }
                    continue;
                }

                let dot = T::dot_simd(q, &self.random_vecs[t][level]);
                let median = self.medians[t][level]
                    .get(pid as usize)
                    .copied()
                    .unwrap_or_else(T::zero);
                let margin = if dot <= median {
                    median - dot
                } else {
                    dot - median
                };

                // Go to the preferred side first (margin = 0),
                // push the other side with its actual margin
                let (preferred, other) = if dot <= median {
                    (pid * 2, pid * 2 + 1)
                } else {
                    (pid * 2 + 1, pid * 2)
                };

                pq.push(Reverse((OrderedFloat(T::zero()), preferred, level + 1)));
                pq.push(Reverse((OrderedFloat(margin), other, level + 1)));
            }
        }

        candidates.sort_unstable();
        candidates.dedup();
        candidates
    }

    /// The routing data, for a device-side copy.
    ///
    /// ### Returns
    ///
    /// `(projections [tree][level][dim], medians [tree][level][2^level],
    /// leaves [tree][partition][], max_depth)`. A tree's leaf list stops at its
    /// highest occupied partition.
    #[allow(clippy::type_complexity)]
    pub fn parts(&self) -> (&[Vec<Vec<T>>], &[Vec<Vec<T>>], &[Vec<Vec<u32>>], usize) {
        (
            &self.random_vecs,
            &self.medians,
            &self.leaves,
            self.max_depth,
        )
    }
}

/// Query router of [`N_ROUTER_TREES`] random-projection trees built on the
/// host in one GEMM, for indices whose build grows no forest of its own.
///
/// ### Params
///
/// * `data` - Row-major vectors, `n * dim`, as the search will see them
/// * `n` - Number of vectors
/// * `dim` - Dimensionality
/// * `target_leaf` - Leaf size the depth aims for
/// * `seed` - Seed for the projections
///
/// ### Returns
///
/// The router
pub fn host_forest_router<T: AnnSearchFloat>(
    data: &[T],
    n: usize,
    dim: usize,
    target_leaf: usize,
    seed: usize,
) -> ForestRouter<T> {
    let depth = if n <= target_leaf {
        0
    } else {
        (n as f64 / target_leaf as f64).log2().ceil() as usize
    };
    let (proj, vecs) = forest_projections::<T>(N_ROUTER_TREES, depth, dim, dim, seed);
    let levels = N_ROUTER_TREES * depth;
    let mut dots = vec![T::zero(); levels * n];
    if levels > 0 {
        // `[n, levels]` column-major is `[levels, n]` row-major: each level's
        // projections land contiguous, the layout `partition_trees` reads.
        let dst = faer::MatMut::from_column_major_slice_mut(&mut dots, n, levels);
        crate::utils::gemm::gemm(
            dst,
            faer::Accum::Replace,
            faer::MatRef::from_row_major_slice(data, n, dim),
            faer::MatRef::from_row_major_slice(&proj, levels, dim).transpose(),
            T::one(),
            faer::Par::rayon(0),
        );
    }
    let mut router = ForestRouter::empty(depth, dim);
    partition_trees(&dots, vecs, 0, n, depth, &mut router);
    router
}

/// A [`ForestRouter`] flattened for a device descent.
pub struct FlatRouter<T> {
    /// `[n_trees * depth, dim_padded]` projection rows, zero padded
    pub proj: Vec<T>,
    /// Medians per tree, `[n_trees * (2^depth - 1)]`, level `l` partition `p`
    /// at `2^l - 1 + p`
    pub med: Vec<T>,
    /// Leaf offsets per tree, `[n_trees * (2^depth + 1)]`, into `ids`
    pub offsets: Vec<u32>,
    /// Leaf members, never empty (one `0x7FFFFFFF` when there are none)
    pub ids: Vec<u32>,
    /// Trees
    pub n_trees: usize,
    /// Levels per tree
    pub depth: usize,
}

/// Flatten a router for a device descent.
///
/// ### Params
///
/// * `router` - The router
/// * `dim_padded` - Row stride of the projections on the device
///
/// ### Returns
///
/// The flat router
pub fn flatten_router<T: AnnSearchFloat>(
    router: &ForestRouter<T>,
    dim_padded: usize,
) -> FlatRouter<T> {
    let (vecs, medians, leaves, depth) = router.parts();
    let n_trees = vecs.len();
    let n_part = 1usize << depth;
    let dim = router.dim;
    let mut proj = vec![T::zero(); n_trees * depth * dim_padded];
    let mut med = vec![T::zero(); n_trees * (n_part - 1)];
    let mut offsets = Vec::with_capacity(n_trees * (n_part + 1));
    let mut ids = Vec::new();
    for t in 0..n_trees {
        for l in 0..depth {
            let row = (t * depth + l) * dim_padded;
            proj[row..row + dim].copy_from_slice(&vecs[t][l]);
            let m = t * (n_part - 1) + (1 << l) - 1;
            med[m..m + medians[t][l].len()].copy_from_slice(&medians[t][l]);
        }
        for p in 0..n_part {
            offsets.push(ids.len() as u32);
            if let Some(leaf) = leaves[t].get(p) {
                ids.extend_from_slice(leaf);
            }
        }
        offsets.push(ids.len() as u32);
    }
    if ids.is_empty() {
        ids.push(0x7FFF_FFFF);
    }
    FlatRouter {
        proj,
        med,
        offsets,
        ids,
        n_trees,
        depth,
    }
}

/// Beam-search entry points for a batch of queries: the medoid, then the
/// `n_entry - 1` closest of the router's candidates.
///
/// ### Params
///
/// * `router` - Forest router, built on unit rows under Cosine
/// * `vectors_flat` - Row-major vectors the router indexes
/// * `norms` - Row norms under Cosine; `None` when the rows are unit length
///   or the metric is Euclidean
/// * `dim` - Dimensionality
/// * `metric` - Euclidean or Cosine
/// * `medoid` - Always the first entry
/// * `queries_flat` - Row-major queries
/// * `n_queries` - Number of queries
/// * `n_entry` - Entry points per query
///
/// ### Returns
///
/// Flat `[n_queries * n_entry]` node ids
#[allow(clippy::too_many_arguments)]
pub fn router_entry_points<T: AnnSearchFloat>(
    router: &ForestRouter<T>,
    vectors_flat: &[T],
    norms: Option<&[T]>,
    dim: usize,
    metric: Dist,
    medoid: u32,
    queries_flat: &[T],
    n_queries: usize,
    n_entry: usize,
) -> Vec<u32> {
    let use_cosine = metric == Dist::Cosine;
    (0..n_queries)
        .into_par_iter()
        .flat_map_iter(|i| {
            let query = &queries_flat[i * dim..(i + 1) * dim];
            let q_norm = if use_cosine {
                T::calculate_l2_norm(query)
            } else {
                T::one()
            };
            // The forest was built on the unit-normalised rows, so a cosine
            // query is routed on the sphere too.
            let routed = if use_cosine {
                let mut unit = query.to_vec();
                crate::utils::dist::normalise_vector(&mut unit);
                std::borrow::Cow::Owned(unit)
            } else {
                std::borrow::Cow::Borrowed(query)
            };

            // Score each candidate once, then select. The router returns
            // whole leaves, hundreds of rows, and a sort comparator that
            // recomputes both distances pays ~2 log n full-length distances
            // per candidate, which dominates the query at high dim.
            let mut scored: Vec<(T, usize)> = router
                .find_entry_points(&routed, n_entry * 4)
                .into_iter()
                .filter(|&c| c != medoid as usize)
                .map(|c| {
                    let row = &vectors_flat[c * dim..(c + 1) * dim];
                    let d = match metric {
                        Dist::SquaredEuclidean => T::euclidean_simd(query, row),
                        Dist::Cosine => {
                            let c_norm = norms.map_or(T::one(), |nm| nm[c]);
                            crate::utils::dist::cosine_from_dot(
                                T::dot_simd(query, row),
                                q_norm * c_norm,
                            )
                        }
                        Dist::Manhattan => unreachable!(),
                    };
                    (d, c)
                })
                .collect();
            let by_dist = |a: &(T, usize), b: &(T, usize)| {
                a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal)
            };
            let take = (n_entry - 1).min(scored.len());
            if take < scored.len() {
                scored.select_nth_unstable_by(take, by_dist);
                scored.truncate(take);
            }
            scored.sort_unstable_by(by_dist);

            let mut final_entries = Vec::with_capacity(n_entry);
            final_entries.push(medoid);
            final_entries.extend(scored.into_iter().map(|(_, idx)| idx as u32));
            final_entries.resize(n_entry, 0);
            final_entries.into_iter()
        })
        .collect()
}

/// Self-query entry points: the node itself, then `n_entry - 1` strided picks
/// from its row of `rows`, topped up with LCG-random nodes.
///
/// ### Params
///
/// * `rows` - Flat `n * row_len` neighbours
/// * `id` - Node id of a neighbour, `0x7FFFFFFF` in empty slots
/// * `row_len` - Neighbours per row
/// * `n` - Number of nodes
/// * `n_entry` - Entry points per node, at least 1
/// * `seed` - Seed for the top-up
///
/// ### Returns
///
/// Flat `[n * n_entry]` node ids
pub fn self_entry_points<R: Sync>(
    rows: &[R],
    id: impl Fn(&R) -> u32 + Sync,
    row_len: usize,
    n: usize,
    n_entry: usize,
    seed: usize,
) -> Vec<u32> {
    let mut out = vec![0u32; n * n_entry];
    out.par_chunks_exact_mut(n_entry)
        .enumerate()
        .for_each(|(i, entries)| {
            let row = &rows[i * row_len..(i + 1) * row_len];
            let valid = || row.iter().map(&id).filter(|&p| p != 0x7FFF_FFFF);
            let remaining = n_entry - 1;
            let stride = (valid().count() / remaining.max(1)).max(1);
            entries[0] = i as u32;
            let mut filled = 1;
            for (slot, p) in entries[1..].iter_mut().zip(valid().step_by(stride)) {
                *slot = p;
                filled += 1;
            }
            let mut rng_val = (i as u32) ^ (seed as u32);
            for slot in &mut entries[filled..] {
                rng_val = rng_val.wrapping_mul(1664525).wrapping_add(1013904223);
                *slot = rng_val % n as u32;
            }
        });
    out
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference partitioner: level by level, medians per bucket.
    ///
    /// ### Params
    ///
    /// * `dots` - One tree's `[depth, n]` projections
    /// * `n` - Number of points
    /// * `depth` - Levels
    ///
    /// ### Returns
    ///
    /// Partition per point and the medians per level
    fn reference_partition(dots: &[f32], n: usize, depth: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
        let mut pids = vec![0u32; n];
        let mut medians = Vec::new();
        for level in 0..depth {
            let row = &dots[level * n..(level + 1) * n];
            let med = compute_partition_medians(&pids, row, 1 << level);
            for (pid, &d) in pids.iter_mut().zip(row) {
                *pid = *pid * 2 + (d > med[*pid as usize]) as u32;
            }
            medians.push(med);
        }
        (pids, medians)
    }

    /// Same leaves and medians as the reference, on both sides of the parallel
    /// node size, with ties, all-equal keys and more leaves than points.
    #[test]
    fn test_partition_trees_matches_reference() {
        let n_trees = 2;
        for (n, depth, levels_of) in [
            (0usize, 0usize, 0u32),
            (1, 3, 0),
            (50, 7, 0),
            (1_000, 5, 7),
            (1_000, 4, 1),
            (3 * PAR_NODE_MIN + 17, 9, 0),
            (2 * PAR_NODE_MIN, 6, 5),
        ] {
            let mut rng = SmallRng::seed_from_u64(n as u64);
            let dots: Vec<f32> = (0..n_trees * depth * n)
                .map(|_| match levels_of {
                    0 => rng.random_range(-1.0..1.0),
                    m => rng.random_range(0..m) as f32,
                })
                .collect();
            let vecs = vec![vec![vec![0.0f32; 2]; depth]; n_trees];
            let mut router = ForestRouter::empty(depth, 2);
            let got = partition_trees(&dots, vecs, 0, n, depth, &mut router);
            for (t, (points, offsets, n_leaves)) in got.iter().enumerate() {
                let tree = &dots[t * depth * n..(t + 1) * depth * n];
                let (pids, medians) = reference_partition(tree, n, depth);
                assert_eq!(router.medians[t], medians, "n {n} depth {depth}");
                let mut want: Vec<Vec<u32>> = vec![Vec::new(); 1 << depth];
                for (i, &p) in pids.iter().enumerate() {
                    want[p as usize].push(i as u32);
                }
                for (p, leaf) in router.leaves[t].iter().enumerate() {
                    assert_eq!(leaf, &want[p], "n {n} depth {depth} leaf {p}");
                }
                want.retain(|l| !l.is_empty());
                assert_eq!(*n_leaves, want.len());
                for (l, leaf) in want.iter().enumerate() {
                    assert_eq!(&points[offsets[l] as usize..offsets[l + 1] as usize], leaf);
                }
            }
        }
    }

    #[test]
    fn test_plan_forest_batch_fits_budget() {
        // Small inputs keep the full batch.
        assert_eq!(plan_forest_batch(10_000, 8, 4, FOREST_DOTS_BUDGET_BYTES), 5);
        // 2.86M points at depth 16, f32: 183 MB per tree, five fit in 1 GiB.
        assert_eq!(
            plan_forest_batch(2_857_393, 16, 4, FOREST_DOTS_BUDGET_BYTES),
            5
        );
        // f64 at the same shape: 366 MB per tree, two fit.
        assert_eq!(
            plan_forest_batch(2_857_393, 16, 8, FOREST_DOTS_BUDGET_BYTES),
            2
        );
        for (n, depth, elem) in [(1_000_000, 14, 4), (5_000_000, 17, 4), (20_000_000, 19, 8)] {
            let b = plan_forest_batch(n, depth, elem, FOREST_DOTS_BUDGET_BYTES);
            assert!((1..=FOREST_TREES_PER_BATCH).contains(&b));
            assert!(b == 1 || b * n * depth * elem <= FOREST_DOTS_BUDGET_BYTES);
        }
        // One tree over budget still gets a batch of one.
        assert_eq!(
            plan_forest_batch(100_000_000, 21, 8, FOREST_DOTS_BUDGET_BYTES),
            1
        );
        // Depth 0 projects nothing.
        assert_eq!(plan_forest_batch(50, 0, 4, 1), FOREST_TREES_PER_BATCH);
    }

    #[test]
    fn test_partition_trees_batches_match_one_pass() {
        let (n, dim, depth, n_trees) = (500usize, 8usize, 3usize, 7usize);
        let data: Vec<f32> = (0..n * dim)
            .map(|i| ((i * 37) % 101) as f32 / 101.0)
            .collect();
        let (_, vecs) = forest_projections::<f32>(n_trees, depth, dim, dim, 3);
        let dots_for = |trees: &[Vec<Vec<f32>>]| -> Vec<f32> {
            let mut d = Vec::new();
            for tree in trees {
                for v in tree {
                    d.extend(data.chunks_exact(dim).map(|x| f32::dot_simd(x, v)));
                }
            }
            d
        };

        let mut one = ForestRouter::empty(depth, dim);
        let all = partition_trees(&dots_for(&vecs), vecs.clone(), 0, n, depth, &mut one);

        let mut batched = ForestRouter::empty(depth, dim);
        let mut leaves = Vec::new();
        for (b, chunk) in vecs.chunks(2).enumerate() {
            leaves.extend(partition_trees(
                &dots_for(chunk),
                chunk.to_vec(),
                b * 2,
                n,
                depth,
                &mut batched,
            ));
        }
        assert_eq!(all, leaves);
        assert_eq!(one.n_trees, N_ROUTER_TREES);
        assert_eq!(batched.n_trees, N_ROUTER_TREES);
        assert_eq!(one.leaves, batched.leaves);
        assert_eq!(one.medians, batched.medians);
    }
}
