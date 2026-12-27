//! Inverted file (IVF) index on MLX.
//!
//! Build: k-means on a subsample and the full assignment both run on MLX
//! (see [`crate::k_means_mlx`]), then the vectors are laid out cluster by
//! cluster on the device with a CSR offset array.
//!
//! Query, per tile of queries, with no host sync until the results:
//!
//! 1. MLX GEMM scores every query against every centroid.
//! 2. The exhaustive index's row top-k kernel picks each query's probe pool.
//! 3. The queries are ordered by their nearest cluster (MLX `argsort`), so
//!    neighbouring SIMD groups scan the same clusters and share cache.
//! 4. The scan, one of two (see [`IvfScanMlx`]):
//!    - Query-major (`IVF_SCAN_BODY`): one SIMD group per query walks its
//!      probed clusters and keeps a SIMD-cooperative top k. No task list and no
//!      candidate buffer, but members are re-read for every query probing
//!      them.
//!    - Cluster-major (`IVF_CLUSTER_FILTER_SOURCE`): the query-major scan
//!      covers the nearest cluster and its K-th distance becomes the query's
//!      threshold. The remaining probe lists are inverted on the device (sort
//!      keys, MLX `argsort`, `scatter_add` counts, a one-thread prefix sum)
//!      and each cluster is scanned by 32 queries per SIMD group, which
//!      append only the members below their threshold. A last kernel merges
//!      those into the seed.
//!
//! The threshold bounds the final K-th distance, so the filter is exact. A
//! query with more survivors than its candidate row holds runs again
//! with a wider one. Both scans compute distances directly, so there is no
//! cancellation.

use rayon::prelude::*;
use std::collections::VecDeque;
use std::time::Instant;
use thousands::*;

use crate::exhaustive_mlx::{
    RowTopK, TopKKernel, SEEDED_TOPK_BOUND, SEEDED_TOPK_PREV, TOPK_ROWS_PER_GROUP,
};
use crate::ffi::*;
use crate::k_means_mlx::*;
use crate::prelude::*;
use ann_search_core::utils::k_means_utils::sample_vectors;
use ann_search_core::utils::permute_rows_in_place;
use ann_search_core::utils::verbosity::{BuildLog, QueryProgress};
use ann_search_core::utils::DimensionValidation;

////////////
// Consts //
////////////

/// Default cap on queries per tile, as on the wgpu index. The centroid score
/// matrix caps it further, see [`score_tile_rows`].
const IVF_MLX_QUERY_BATCH_SIZE: usize = 100_000;

/// Query rows (SIMD groups) per threadgroup in the query-major scan kernel.
const SCAN_ROWS_PER_GROUP: i32 = 8;

/// Query tasks per cluster-major threadgroup, one per lane of a single SIMD
/// group. All lanes read the same member, so its loads are shared.
const CLUSTER_SCAN_TASKS: usize = 32;

/// Members scored together per step of the cluster-major scan.
const CLUSTER_SCAN_UNROLL: usize = 8;

/// Smallest candidate row of the cluster-major scan. Few queries outlive it,
/// and those run again.
const FILTER_MIN_CAPACITY: usize = 512;

/// Lanes per vector register. Device rows are zero-padded to a multiple, so
/// the scans only ever load whole `float4`s.
const ROW_ALIGN: usize = 4;

/// Query tiles queued ahead of the one being read back. One keeps the device
/// busy; more only holds more candidate buffers alive.
const TILES_IN_FLIGHT: usize = 2;

/// Threads per threadgroup in the probe-key kernel (one per query).
const PROBE_KEYS_THREADS: usize = 64;

/// Upper bound in bytes on the cluster-major candidate buffers (indices plus
/// distances) of one query tile.
const CANDIDATE_TILE_BYTES: usize = 256 * 1024 * 1024;

/// Query-major cluster scan, a [`TopKKernel`] body. One
/// SIMD group per query: the probed clusters are walked in ascending centroid
/// distance, each lane takes every 32nd member, computes the distance in full
/// and inserts it. Probing stops after
/// `params[0]` (nprobe) clusters once K points are reachable, else carries on
/// down the pool of P, as the wgpu index does. Slots never filled stay at
/// `INFINITY`.
///
/// Template args: `K`, pool width `P`, `DIM` (padded, see [`ROW_ALIGN`]) and
/// `COSINE` (`1 - q.x` on unit vectors, else squared Euclidean).
const IVF_SCAN_BODY: &str = r#"
    uint lane = thread_position_in_grid.x;
    uint qi = order[thread_position_in_grid.y];
    ulong orow = qi;
    const device float* qv = q + (ulong)qi * DIM;
    const device uint* prow = probe + (ulong)qi * P;
    uint nprobe = params[0];
    uint reach = 0;
    for (uint p = 0; p < (uint)P; p++) {
        if (p >= nprobe && reach >= (uint)K) break;
        uint c = prow[p];
        uint s = offsets[c];
        uint e = offsets[c + 1];
        reach += e - s;
        for (uint base = s; base < e; base += 32) {
            uint j = base + lane;
            bool ok = j < e;
            const device float* x = db + (ulong)(ok ? j : s) * DIM;
            const device float4* x4 = (const device float4*)x;
            const device float4* q4 = (const device float4*)qv;
            float4 a4 = float4(0.0f);
            for (int d = 0; d < DIM / 4; d++) {
                if (COSINE) {
                    a4 = fma(q4[d], x4[d], a4);
                } else {
                    float4 t = q4[d] - x4[d];
                    a4 = fma(t, t, a4);
                }
            }
            float acc = (a4.x + a4.y) + (a4.z + a4.w);
            float dist = COSINE ? 1.0f - acc : acc;
            SG_OFFER(ok, dist, j);
        }
    }
"#;

/// Cluster-major step 1, one thread per query: apply the probe rule (nprobe
/// clusters, more until K points are reachable) to the pool and emit one sort
/// key per (query, pool slot): the cluster id, or the sentinel `NLIST` for a
/// slot not probed or already covered by the seed scan. The seed takes one
/// cluster, more until K points are reachable.
///
/// Template args: `K`, `P`, `NLIST`.
const IVF_PROBE_KEYS_SOURCE: &str = r#"
    uint qi = thread_position_in_grid.x;
    const device uint* prow = probe + (ulong)qi * P;
    uint nprobe = params[0];
    uint reach = 0;
    uint b = P;
    uint e = P;
    for (uint p = 0; p < (uint)P; p++) {
        if (p >= 1 && b == (uint)P && reach >= (uint)K) { b = p; }
        if (p >= nprobe && reach >= (uint)K) { e = p; break; }
        uint c = prow[p];
        reach += offsets[c + 1] - offsets[c];
    }
    for (uint p = 0; p < (uint)P; p++) {
        keys[(ulong)qi * P + p] = (p >= b && p < e) ? prow[p] : (uint)NLIST;
    }
"#;

/// Cluster-major step 3, a single thread: exclusive prefix sums of the
/// per-cluster task counts, into task offsets and offsets of the `QT`-task
/// tiles each cluster is cut into. `NLIST` is a few thousand at most, so the
/// serial loop is cheap.
///
/// Template args: `NLIST`, `QT`.
const IVF_TASK_CSR_SOURCE: &str = r#"
    if (thread_position_in_grid.x != 0) return;
    uint t = 0;
    uint g = 0;
    for (uint c = 0; c < (uint)NLIST; c++) {
        task_off[c] = t;
        tile_off[c] = g;
        uint n = counts[c];
        t += n;
        g += (n + QT - 1) / QT;
    }
    task_off[NLIST] = t;
    tile_off[NLIST] = g;
"#;

/// Cluster-major step 4, one thread per task and one SIMD group per tile of
/// `QT` tasks sharing a cluster. The threadgroup finds its cluster by binary
/// search over `tile_off` (surplus threadgroups of the upper-bound grid exit at
/// once). Each lane holds its query in registers, streams the whole cluster
/// and appends the members below the query's K-th seed distance to its
/// candidate row. `counts` keeps counting past `CAP`, which marks the query
/// for a rerun.
///
/// The unrolling is spelled out because the compiler's own choice collapses
/// for some combinations of `DIM` and `UN`.
///
/// Template args: `K`, `P`, `DIM` (padded, see [`ROW_ALIGN`]), `QT` (32),
/// `NLIST`, `CAP`, `UN` (members per step) and `COSINE`.
const IVF_CLUSTER_FILTER_SOURCE: &str = r#"
    uint lane = thread_position_in_threadgroup.x;
    uint g = threadgroup_position_in_grid.y;
    if (g >= tile_off[NLIST]) return;
    uint lo = 0;
    uint hi = NLIST;
    while (hi - lo > 1) {
        uint mid = (lo + hi) / 2;
        if (tile_off[mid] <= g) { lo = mid; } else { hi = mid; }
    }
    uint task = task_off[lo] + (g - tile_off[lo]) * QT + lane;
    if (task >= task_off[lo + 1]) return;
    uint ms = offsets[lo];
    uint me = offsets[lo + 1];
    uint qi = order[task] / P;
    float thr = seed_dist[(ulong)qi * K + K - 1];
    const device float4* q4 = (const device float4*)(q + (ulong)qi * DIM);
    const device float4* x4 = (const device float4*)db;
    float4 qv[DIM / 4];
    for (int i = 0; i < DIM / 4; i++) { qv[i] = q4[i]; }
    for (uint j = ms; j < me; j += UN) {
        float acc[UN];
        for (int u = 0; u < UN; u++) { acc[u] = 0.0f; }
        _Pragma("clang loop unroll(disable)")
        for (int i = 0; i < DIM / 4; i++) {
            _Pragma("clang loop unroll(full)")
            for (int u = 0; u < UN; u++) {
                float4 xv = x4[(ulong)min(j + u, me - 1) * (DIM / 4) + i];
                if (COSINE) {
                    acc[u] += dot(qv[i], xv);
                } else {
                    float4 t = qv[i] - xv;
                    acc[u] += dot(t, t);
                }
            }
        }
        for (int u = 0; u < UN; u++) {
            float v = COSINE ? 1.0f - acc[u] : acc[u];
            if (v < thr && j + u < me) {
                uint pos = atomic_fetch_add_explicit(&counts[qi], 1u, memory_order_relaxed);
                if (pos < (uint)CAP) {
                    ulong at = (ulong)qi * CAP + pos;
                    atomic_store_explicit(&cand_idx[at], j + u, memory_order_relaxed);
                    atomic_store_explicit(&cand_bits[at], as_type<uint>(v), memory_order_relaxed);
                }
            }
        }
    }
"#;

/// Cluster-major step 5, a [`TopKKernel`] body after [`SEEDED_TOPK_PREV`]: one
/// SIMD group per query merges its candidate row into the seed's top-k.
///
/// Template args: `K`, `CAP`.
const IVF_CANDIDATE_MERGE_BODY: &str = r#"
    ulong cbase = orow * CAP;
    uint cn = min(counts[orow], (uint)CAP);
    for (uint i0 = 0; i0 < cn; i0 += 32) {
        uint i = i0 + lane;
        bool ok = i < cn;
        SG_OFFER(ok, ok ? as_type<float>(cand_bits[cbase + i]) : INFINITY,
                 ok ? cand_idx[cbase + i] : 0u);
    }
"#;

/// Opening of the merge: lane and output row.
const IVF_CANDIDATE_MERGE_HEAD: &str = r#"
    uint lane = thread_position_in_grid.x;
    ulong orow = thread_position_in_grid.y;
"#;

/// Which scan the IVF MLX query runs. Both give the same neighbours up to
/// rounding; they differ in memory access pattern.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum IvfScanMlx {
    /// One SIMD group per query walks its probed clusters; members are read
    /// from device memory once per query that probes them.
    QueryMajor,
    /// The nearest cluster query-major, then the probe lists inverted on the
    /// device into per-cluster task lists, each member scored against up to 32
    /// queries at once and kept only below the query's K-th distance so far.
    /// See `IVF_CLUSTER_FILTER_SOURCE`.
    #[default]
    ClusterMajor,
}

/// Candidate slots per query of the cluster-major scan.
///
/// ### Params
///
/// * `k` - Neighbours per query
///
/// ### Returns
///
/// Slots per query
fn filter_capacity(k: usize) -> usize {
    FILTER_MIN_CAPACITY.max(16 * k)
}

/// Queries per tile whose candidate rows fit [`CANDIDATE_TILE_BYTES`].
///
/// ### Params
///
/// * `cap` - Candidate slots per query
///
/// ### Returns
///
/// Queries per tile, at least 1
fn tile_rows(cap: usize) -> usize {
    (CANDIDATE_TILE_BYTES / (cap * (size_of::<u32>() + size_of::<f32>()))).max(1)
}

/// One queued query tile.
struct QueuedTile {
    /// Positions in cluster order, `[n_q, k]` u32
    idx: Array,
    /// Distances, `[n_q, k]`, ascending
    dist: Array,
    /// Candidates counted per query, `[n_q]` u32; cluster-major only
    counts: Option<Array>,
}

/////////////
// Helpers //
/////////////

/// Zero-pad every row to a multiple of [`ROW_ALIGN`].
///
/// ### Params
///
/// * `data` - Row-major vectors
/// * `dim` - Row length
///
/// ### Returns
///
/// The padded rows, borrowed where nothing is missing
fn pad_rows(data: &[f32], dim: usize) -> std::borrow::Cow<'_, [f32]> {
    let row = dim.next_multiple_of(ROW_ALIGN);
    if row == dim {
        return data.into();
    }
    let mut out = vec![0.0; data.len() / dim * row];
    out.par_chunks_exact_mut(row)
        .zip(data.par_chunks_exact(dim))
        .for_each(|(o, d)| o[..dim].copy_from_slice(d));
    out.into()
}

/// Wait for a tile and copy its rows out, dropping unfilled slots.
///
/// ### Params
///
/// * `queued` - The tile
/// * `k` - Row length
///
/// ### Returns
///
/// `(cluster-order positions, distances)` per query, ascending
fn read_tile(queued: &QueuedTile, k: usize) -> KnnResult<f32> {
    eval_all(&[&queued.idx, &queued.dist], false)?;
    Ok(queued
        .idx
        .as_u32()?
        .par_chunks_exact(k)
        .zip(queued.dist.as_f32()?.par_chunks_exact(k))
        .map(|(ir, dr)| -> (Vec<usize>, Vec<f32>) {
            ir.iter()
                .zip(dr)
                .filter(|(_, d)| d.is_finite())
                // Cosine can round a self-distance to just under zero.
                .map(|(&j, &d)| (j as usize, d.max(0.0)))
                .unzip()
        })
        .unzip())
}

/// Scale every row to unit L2 norm in place. Zero rows stay zero.
///
/// ### Params
///
/// * `data` - Row-major vectors
/// * `dim` - Row length
fn normalise_rows(data: &mut [f32], dim: usize) {
    data.par_chunks_exact_mut(dim).for_each(|row| {
        let norm = f32::calculate_l2_norm(row);
        if norm > 0.0 {
            row.iter_mut().for_each(|v| *v /= norm);
        }
    });
}

/// Lay the vectors out cluster by cluster.
///
/// ### Params
///
/// * `vectors_flat` - Row-major vectors, reordered in place
/// * `dim` - Row length
/// * `assignments` - Cluster per vector
/// * `nlist` - Number of clusters
///
/// ### Returns
///
/// `(original index per position, CSR offsets)`
fn reorganise_by_cluster(
    vectors_flat: &mut [f32],
    dim: usize,
    assignments: &[u32],
    nlist: usize,
) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = vec![0u32; nlist + 1];
    for &c in assignments {
        offsets[c as usize + 1] += 1;
    }
    for i in 0..nlist {
        offsets[i + 1] += offsets[i];
    }
    let mut cursor = offsets.clone();
    let mut original = vec![0u32; assignments.len()];
    for (i, &c) in assignments.iter().enumerate() {
        original[cursor[c as usize] as usize] = i as u32;
        cursor[c as usize] += 1;
    }
    permute_rows_in_place(vectors_flat, dim, &original);
    (original, offsets)
}

/////////////////
// IvfIndexMlx //
/////////////////

/// IVF index on MLX. f32 only.
///
/// Holds an MLX stream, which is thread affine: build and query on the same
/// thread. The raw handles keep this type `!Send` and `!Sync`.
pub struct IvfIndexMlx {
    /// Vectors in cluster order on the host, unit-normalised for Cosine. The
    /// self query reads its queries from here.
    vectors_flat: Vec<f32>,
    /// Maps cluster-order position -> original index
    original_indices: Vec<u32>,
    /// CSR offsets per cluster into the cluster-ordered vectors; `nlist + 1`
    cluster_offsets: Vec<u32>,
    /// Prefix sums of the cluster sizes in ascending order; `nlist + 1`. The
    /// smallest `m` with `sorted_size_prefix[m] >= k` is a probe count that
    /// reaches `k` points whichever clusters are probed.
    sorted_size_prefix: Vec<usize>,
    /// Embedding dimensionality
    dim: usize,
    /// Number of samples
    n: usize,
    /// Number of clusters
    nlist: usize,
    /// Distance metric
    metric: Dist,
    /// Cluster-ordered vectors on the device, rows padded to [`ROW_ALIGN`]
    db: Array,
    /// CSR offsets on the device, `[nlist + 1]` u32
    offsets: Array,
    /// Centroid GEMM operands for the probe selection
    centroid_ops: CentroidOperands,
    /// Row top-k kernel (probe selection), shared with the exhaustive index
    probe_topk: RowTopK,
    /// Query-major scan kernel, see [`IVF_SCAN_BODY`]
    scan_kernel: TopKKernel,
    /// Which scan the queries run
    scan: IvfScanMlx,
    /// Cluster-major probe-key kernel, see [`IVF_PROBE_KEYS_SOURCE`]
    keys_kernel: MetalKernel,
    /// Cluster-major task CSR kernel, see [`IVF_TASK_CSR_SOURCE`]
    csr_kernel: MetalKernel,
    /// Cluster-major filtered scan, see [`IVF_CLUSTER_FILTER_SOURCE`]
    filter_kernel: MetalKernel,
    /// Candidate merge kernel, see [`IVF_CANDIDATE_MERGE_BODY`]
    merge_kernel: TopKKernel,
    /// Stream every op runs on. Declared last so it drops after the arrays.
    stream: Stream,
}

/////////////////////////
// DimensionValidation //
/////////////////////////

impl DimensionValidation for IvfIndexMlx {
    fn dim(&self) -> usize {
        self.dim
    }
}

/////////////////////////
// Main implementation //
/////////////////////////

impl IvfIndexMlx {
    /// Build an IVF index on MLX.
    ///
    /// ### Params
    ///
    /// * `data` - Database vectors, samples x features
    /// * `metric` - Distance metric. Manhattan is not supported.
    /// * `nlist` - Number of clusters (defaults to `sqrt(n)`)
    /// * `k_means_params` - Optional [`KMeansTrainingParams`]; `algorithm`,
    ///   `iters`, `init` and `balanced` are honoured, `path` is ignored.
    ///   Every Lloyd iteration runs (no early stop).
    /// * `seed` - Random seed
    /// * `verbosity` - `Normal` prints start and end, `Detailed` adds the
    ///   k-means and the assignment
    ///
    /// ### Returns
    ///
    /// Initialised `IvfIndexMlx`, vectors and centroids resident on the device
    pub fn build(
        data: impl AnnMatrix<f32>,
        metric: Dist,
        nlist: Option<usize>,
        k_means_params: Option<KMeansTrainingParams>,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        if metric == Dist::Manhattan {
            return Err(AnnSearchErrors::DistanceNotSupported(metric));
        }
        install_error_handler();
        let log = BuildLog::new("IVF-MLX index", verbosity);

        let (mut vectors_flat, n, dim) = data.into_row_major();
        let nlist = nlist
            .unwrap_or((n as f32).sqrt() as usize)
            .clamp(1, n.max(1));
        let n_train = (256 * nlist).min(250_000).min(n).max(1);
        let (training, _) = sample_vectors(&vectors_flat, dim, n, n_train, seed);

        let stream = Stream::default_gpu();
        let start = Instant::now();
        let centroids = train_centroids_mlx(
            &training,
            dim,
            n_train,
            nlist,
            &metric,
            k_means_params,
            seed,
            &stream,
            Verbosity::Quiet,
        )?;
        drop(training);
        if verbosity.detailed_verbosity() {
            println!(
                " Trained k-means ({} centroids, {} samples) in {:.2?}",
                nlist.separate_with_underscores(),
                n_train.separate_with_underscores(),
                start.elapsed()
            );
        }
        let start = Instant::now();
        let assignments = assign_all_mlx(&vectors_flat, dim, &centroids, nlist, &metric, &stream)?;
        if verbosity.detailed_verbosity() {
            println!(
                " Assigned {} vectors in {:.2?}",
                n.separate_with_underscores(),
                start.elapsed()
            );
        }

        let (original_indices, cluster_offsets) =
            reorganise_by_cluster(&mut vectors_flat, dim, &assignments, nlist);
        if metric == Dist::Cosine {
            normalise_rows(&mut vectors_flat, dim);
        }

        let mut sizes: Vec<usize> = cluster_offsets
            .windows(2)
            .map(|w| (w[1] - w[0]) as usize)
            .collect();
        sizes.sort_unstable();
        let mut sorted_size_prefix = Vec::with_capacity(nlist + 1);
        sorted_size_prefix.push(0);
        for s in sizes {
            sorted_size_prefix.push(sorted_size_prefix[sorted_size_prefix.len() - 1] + s);
        }

        let row = dim.next_multiple_of(ROW_ALIGN) as i32;
        let db = Array::from_f32(&pad_rows(&vectors_flat, dim), &[n as i32, row]);
        let offsets = Array::from_u32(&cluster_offsets, &[nlist as i32 + 1]);
        let c = Array::from_f32(&pad_rows(&centroids, dim), &[nlist as i32, row]);
        let centroid_ops = CentroidOperands::new(&c, nlist, &metric, &stream)?;
        eval_all(&[&db, &offsets, &centroid_ops.ct, &centroid_ops.add], false)?;

        log.finish();

        Ok(Self {
            vectors_flat,
            original_indices,
            cluster_offsets,
            sorted_size_prefix,
            dim,
            n,
            nlist,
            metric,
            db,
            offsets,
            centroid_ops,
            probe_topk: RowTopK::new("ivf_probe_topk"),
            scan_kernel: TopKKernel::new(
                "ivf_scan",
                &["q", "db", "offsets", "probe", "order", "params"],
                &["out_idx", "out_dist"],
                "",
                "",
                "INFINITY",
                IVF_SCAN_BODY,
            ),
            scan: IvfScanMlx::default(),
            keys_kernel: MetalKernel::new(
                "ivf_probe_keys",
                &["probe", "offsets", "params"],
                &["keys"],
                IVF_PROBE_KEYS_SOURCE,
            ),
            csr_kernel: MetalKernel::new(
                "ivf_task_csr",
                &["counts"],
                &["task_off", "tile_off"],
                IVF_TASK_CSR_SOURCE,
            ),
            filter_kernel: MetalKernel::with_header(
                "ivf_cluster_filter",
                &[
                    "q",
                    "db",
                    "offsets",
                    "order",
                    "task_off",
                    "tile_off",
                    "seed_dist",
                ],
                &["counts", "cand_idx", "cand_bits"],
                "",
                IVF_CLUSTER_FILTER_SOURCE,
                true,
            ),
            merge_kernel: TopKKernel::new(
                "ivf_candidate_merge",
                &["counts", "cand_idx", "cand_bits", "prev_idx", "prev_dist"],
                &["out_idx", "out_dist"],
                "",
                IVF_CANDIDATE_MERGE_HEAD,
                SEEDED_TOPK_BOUND,
                &format!("{SEEDED_TOPK_PREV}{IVF_CANDIDATE_MERGE_BODY}"),
            ),
            stream,
        })
    }

    /// Pick the scan the queries run.
    ///
    /// ### Params
    ///
    /// * `scan` - Query-major or cluster-major (the default)
    ///
    /// ### Returns
    ///
    /// `self` with the scan set
    pub fn with_scan(mut self, scan: IvfScanMlx) -> Self {
        self.scan = scan;
        self
    }

    /// Query the index with a batch of vectors.
    ///
    /// ### Params
    ///
    /// * `query_mat` - Query vectors, samples x features
    /// * `k` - Number of neighbours per query
    /// * `nprobe` - Number of clusters to search (defaults to `sqrt(nlist)`)
    /// * `nquery` - Queries per device tile (defaults to 100k, capped so the
    ///   query x centroid score matrix stays bounded)
    /// * `verbosity` - `Normal` prints start, progress and end, `Detailed`
    ///   adds the queue versus wait time split
    ///
    /// ### Returns
    ///
    /// Tuple of `(Vec<indices>, Vec<dist>)`, ascending by distance
    pub fn query_batch(
        &self,
        query_mat: impl AnnMatrix<f32>,
        k: usize,
        nprobe: Option<usize>,
        nquery: Option<usize>,
        verbosity: Verbosity,
    ) -> KnnResult<f32> {
        let (mut queries, n_query, dim_query) = query_mat.into_row_major();
        self.check_dim(dim_query)?;
        if self.metric == Dist::Cosine {
            normalise_rows(&mut queries, dim_query);
        }
        let progress = QueryProgress::new("IVF-MLX index", n_query, false, verbosity);
        let (indices, dists) =
            self.query_prepared(&queries, n_query, k, nprobe, nquery, &progress, verbosity)?;
        progress.finish();
        let indices = indices
            .into_iter()
            .map(|row| {
                row.into_iter()
                    .map(|p| self.original_indices[p] as usize)
                    .collect()
            })
            .collect();
        Ok((indices, dists))
    }

    /// Generate the kNN graph of the indexed vectors against themselves.
    ///
    /// The queries are the cluster-ordered vectors, so consecutive queries
    /// probe mostly the same clusters.
    ///
    /// ### Params
    ///
    /// * `k` - Number of neighbours per vector, self included
    /// * `nprobe` - Number of clusters to search
    /// * `nquery` - Queries per device tile
    /// * `return_dist` - Whether to return distances
    /// * `verbosity` - `Normal` prints start, progress and end, `Detailed`
    ///   adds the queue versus wait time split
    ///
    /// ### Returns
    ///
    /// Tuple of `(knn_indices, optional distances)`, one row per vector in the
    /// original order
    pub fn generate_knn(
        &self,
        k: usize,
        nprobe: Option<usize>,
        nquery: Option<usize>,
        return_dist: bool,
        verbosity: Verbosity,
    ) -> KnnOptionResult<f32> {
        let progress = QueryProgress::new("IVF-MLX index", self.n, true, verbosity);
        let (idx_reorg, dist_reorg) = self.query_prepared(
            &self.vectors_flat,
            self.n,
            k,
            nprobe,
            nquery,
            &progress,
            verbosity,
        )?;
        progress.finish();
        let mut indices = vec![Vec::new(); self.n];
        let mut dists = if return_dist {
            vec![Vec::new(); self.n]
        } else {
            Vec::new()
        };
        for (pos, (row, drow)) in idx_reorg.into_iter().zip(dist_reorg).enumerate() {
            let orig = self.original_indices[pos] as usize;
            indices[orig] = row
                .into_iter()
                .map(|p| self.original_indices[p] as usize)
                .collect();
            if return_dist {
                dists[orig] = drow;
            }
        }
        Ok((indices, return_dist.then_some(dists)))
    }

    /// Clusters that are always enough to reach `k` points, whichever they
    /// are.
    ///
    /// ### Params
    ///
    /// * `k` - Neighbours the query must be able to reach
    ///
    /// ### Returns
    ///
    /// Cluster count, at most `nlist`
    fn min_clusters_for_k(&self, k: usize) -> usize {
        self.sorted_size_prefix
            .partition_point(|&reachable| reachable < k)
            .min(self.nlist)
    }

    /// Queue probe selection and cluster scan for one query tile.
    ///
    /// ### Params
    ///
    /// * `q` - Row-major query tile, unit-normalised for Cosine
    /// * `n_q` - Rows in the tile
    /// * `k` - Number of neighbours, at most `n`
    /// * `nprobe` - Clusters to probe before the reachability top-up
    /// * `pool` - Probe pool width, `>= nprobe` and `<= nlist`
    /// * `scan` - Resolved scan, never `Auto`
    /// * `cap` - Candidate slots per query, cluster-major only
    ///
    /// ### Returns
    ///
    /// Lazy `(positions as u32, distances)`, both `[n_q, k]`, ascending
    fn queue_tile(
        &self,
        q: &[f32],
        n_q: usize,
        k: usize,
        nprobe: usize,
        pool: usize,
        scan: IvfScanMlx,
        cap: usize,
    ) -> Result<QueuedTile, AnnSearchErrors> {
        let s = &self.stream;
        let row = self.dim.next_multiple_of(ROW_ALIGN);
        let q = Array::from_f32(&pad_rows(q, self.dim), &[n_q as i32, row as i32]);
        let ops = &self.centroid_ops;
        let scores = Array::addmm(&ops.add, &q, &ops.ct, ops.alpha, 1.0, s)?;

        let (probe, _) = self.probe_topk.apply(&scores, n_q, self.nlist, pool, s)?;

        if scan == IvfScanMlx::ClusterMajor {
            let seed = self.queue_query_major(&q, &probe, n_q, k, 1, pool)?;
            return self.queue_cluster_major(&q, &probe, &seed, n_q, k, nprobe, pool, cap);
        }
        let (idx, dist) = self.queue_query_major(&q, &probe, n_q, k, nprobe, pool)?;
        Ok(QueuedTile {
            idx,
            dist,
            counts: None,
        })
    }

    /// Queue the query-major scan for one query tile, given its probe pool.
    ///
    /// ### Params
    ///
    /// * `q` - Query tile on the device, `[n_q, dim]`
    /// * `probe` - Probe pool per query, `[n_q, pool]` u32, ascending
    /// * `n_q` - Rows in the tile
    /// * `k` - Number of neighbours, at most `n`
    /// * `nprobe` - Clusters to probe before the reachability top-up
    /// * `pool` - Probe pool width
    ///
    /// ### Returns
    ///
    /// Lazy `(positions as u32, distances)`, both `[n_q, k]`, ascending
    fn queue_query_major(
        &self,
        q: &Array,
        probe: &Array,
        n_q: usize,
        k: usize,
        nprobe: usize,
        pool: usize,
    ) -> Result<(Array, Array), AnnSearchErrors> {
        let s = &self.stream;
        let order = probe
            .slice(&[0, 0], &[n_q as i32, 1], s)?
            .reshape(&[n_q as i32], s)?
            .argsort_axis(0, s)?;
        let params = Array::from_u32(&[nprobe as u32], &[1]);

        let shape = [n_q as i32, k as i32];
        let mut out = self.scan_kernel.pick(k).apply(
            &[q, &self.db, &self.offsets, probe, &order, &params],
            &[
                OutputSpec {
                    shape: &shape,
                    dtype: MLX_UINT32,
                },
                OutputSpec {
                    shape: &shape,
                    dtype: MLX_FLOAT32,
                },
            ],
            [32, n_q as i32, 1],
            [32, SCAN_ROWS_PER_GROUP, 1],
            &[
                ("K", k as i32),
                ("P", pool as i32),
                ("DIM", self.dim.next_multiple_of(ROW_ALIGN) as i32),
                ("COSINE", (self.metric == Dist::Cosine) as i32),
            ],
            s,
        )?;
        let dist = out.pop().expect("kernel has two outputs");
        let idx = out.pop().expect("kernel has two outputs");
        Ok((idx, dist))
    }

    /// Queue the cluster-major scan for one query tile, given its probe pool.
    ///
    /// ### Params
    ///
    /// * `q` - Query tile on the device, `[n_q, dim]` padded
    /// * `probe` - Probe pool per query, `[n_q, pool]` u32, ascending
    /// * `seed` - Query-major `(positions, distances)` over the nearest
    ///   cluster, i.e. at `nprobe` 1
    /// * `n_q` - Rows in the tile
    /// * `k` - Number of neighbours, at most `n`
    /// * `nprobe` - Clusters to probe before the reachability top-up
    /// * `pool` - Probe pool width
    /// * `cap` - Candidate slots per query
    ///
    /// ### Returns
    ///
    /// The lazy tile. Queries that counted more than `cap` lost candidates.
    #[allow(clippy::too_many_arguments)]
    fn queue_cluster_major(
        &self,
        q: &Array,
        probe: &Array,
        seed: &(Array, Array),
        n_q: usize,
        k: usize,
        nprobe: usize,
        pool: usize,
        cap: usize,
    ) -> Result<QueuedTile, AnnSearchErrors> {
        let s = &self.stream;
        let n_tasks = n_q * pool;
        let nlist = self.nlist as i32;
        let cap = cap as i32;
        let qt = CLUSTER_SCAN_TASKS as i32;
        let uint = |shape| OutputSpec {
            shape,
            dtype: MLX_UINT32,
        };

        let params = Array::from_u32(&[nprobe as u32], &[1]);
        let flat = [n_tasks as i32];
        let keys = self
            .keys_kernel
            .apply(
                &[probe, &self.offsets, &params],
                &[uint(&flat)],
                [n_q as i32, 1, 1],
                [n_q.min(PROBE_KEYS_THREADS) as i32, 1, 1],
                &[("K", k as i32), ("P", pool as i32), ("NLIST", nlist)],
                s,
            )?
            .pop()
            .expect("kernel has one output");

        let order = keys.argsort_axis(0, s)?;
        let ones = Array::ones(&[n_tasks as i32, 1], MLX_UINT32, s)?;
        let counts =
            Array::zeros(&[nlist + 1], MLX_UINT32, s)?.scatter_add_rows(&keys, &ones, s)?;
        let csr_shape = [nlist + 1];
        let csr = self.csr_kernel.apply(
            &[&counts],
            &[uint(&csr_shape), uint(&csr_shape)],
            [1, 1, 1],
            [1, 1, 1],
            &[("NLIST", nlist), ("QT", qt)],
            s,
        )?;

        // Upper bound on the tiles: every cluster's last tile may be partial.
        let max_tiles = n_tasks.div_ceil(CLUSTER_SCAN_TASKS) + self.nlist;
        let rows = [n_q as i32];
        let cand_shape = [n_q as i32, cap];
        let mut cand = self.filter_kernel.apply_zeroed(
            &[
                q,
                &self.db,
                &self.offsets,
                &order,
                &csr[0],
                &csr[1],
                &seed.1,
            ],
            &[uint(&rows), uint(&cand_shape), uint(&cand_shape)],
            [qt, max_tiles as i32, 1],
            [qt, 1, 1],
            &[
                ("K", k as i32),
                ("P", pool as i32),
                ("DIM", self.dim.next_multiple_of(ROW_ALIGN) as i32),
                ("QT", qt),
                ("NLIST", nlist),
                ("CAP", cap),
                ("UN", CLUSTER_SCAN_UNROLL as i32),
                ("COSINE", (self.metric == Dist::Cosine) as i32),
            ],
            s,
        )?;

        let shape = [n_q as i32, k as i32];
        let mut out = self.merge_kernel.pick(k).apply(
            &[&cand[0], &cand[1], &cand[2], &seed.0, &seed.1],
            &[
                uint(&shape),
                OutputSpec {
                    shape: &shape,
                    dtype: MLX_FLOAT32,
                },
            ],
            [32, n_q as i32, 1],
            [32, TOPK_ROWS_PER_GROUP, 1],
            &[("K", k as i32), ("CAP", cap)],
            s,
        )?;
        let dist = out.pop().expect("kernel has two outputs");
        let idx = out.pop().expect("kernel has two outputs");
        Ok(QueuedTile {
            idx,
            dist,
            counts: Some(cand.swap_remove(0)),
        })
    }

    /// Run the tiled probe + scan over already prepared queries.
    ///
    /// ### Params
    ///
    /// * `queries` - Row-major queries, unit-normalised for Cosine
    /// * `n_query` - Number of queries
    /// * `k` - Number of neighbours, clamped to the index size
    /// * `nprobe` - Clusters to search (defaults to `sqrt(nlist)`)
    /// * `nquery` - Queries per device tile
    /// * `progress` - Progress the queries are counted against
    /// * `verbosity` - Prints the tiling at `Detailed`
    ///
    /// ### Returns
    ///
    /// `(cluster-order positions, distances)` per query, ascending
    #[allow(clippy::too_many_arguments)]
    fn query_prepared(
        &self,
        queries: &[f32],
        n_query: usize,
        k: usize,
        nprobe: Option<usize>,
        nquery: Option<usize>,
        progress: &QueryProgress,
        verbosity: Verbosity,
    ) -> KnnResult<f32> {
        let k = k.min(self.n);
        if k == 0 || n_query == 0 {
            return Ok((vec![Vec::new(); n_query], vec![Vec::new(); n_query]));
        }
        let nprobe = nprobe
            .unwrap_or_else(|| ((self.nlist as f64).sqrt() as usize).max(1))
            .clamp(1, self.nlist);
        let pool = nprobe.max(self.min_clusters_for_k(k)).min(self.nlist);
        let mut tile = nquery
            .unwrap_or(IVF_MLX_QUERY_BATCH_SIZE)
            .min(score_tile_rows(self.nlist));
        let scan = self.scan;
        let cap = filter_capacity(k);
        if scan == IvfScanMlx::ClusterMajor {
            tile = tile.min(tile_rows(cap));
        }
        let tile = tile.max(1);
        let dim = self.dim;

        let mut all_indices = Vec::with_capacity(n_query);
        let mut all_distances = Vec::with_capacity(n_query);
        let mut n_rerun = 0usize;
        let mut collect = |start: usize, queued: QueuedTile| -> Result<(), AnnSearchErrors> {
            let (mut ids, mut dists) = read_tile(&queued, k)?;
            if let Some(counts) = &queued.counts {
                eval_all(&[counts], false)?;
                let counts = counts.as_u32()?;
                let mut over: Vec<usize> = (0..ids.len())
                    .filter(|&i| counts[i] as usize > cap)
                    .collect();
                n_rerun += over.len();
                // Largest first, so a few extreme queries do not size the
                // buffers of the rest. Capacities are rounded up because each
                // distinct one compiles a kernel.
                over.sort_unstable_by_key(|&i| std::cmp::Reverse(counts[i]));
                let mut rest = over.as_slice();
                while let Some(&widest) = rest.first() {
                    let cap = (counts[widest] as usize).next_power_of_two();
                    let (part, tail) = rest.split_at(tile_rows(cap).min(rest.len()));
                    rest = tail;
                    let flat: Vec<f32> = part
                        .iter()
                        .flat_map(|&i| &queries[(start + i) * dim..(start + i + 1) * dim])
                        .copied()
                        .collect();
                    let redo = self.queue_tile(&flat, part.len(), k, nprobe, pool, scan, cap)?;
                    let (redo_ids, redo_dists) = read_tile(&redo, k)?;
                    for ((&i, r), d) in part.iter().zip(redo_ids).zip(redo_dists) {
                        ids[i] = r;
                        dists[i] = d;
                    }
                }
            }
            progress.tick_n(ids.len());
            all_indices.extend(ids);
            all_distances.extend(dists);
            Ok(())
        };

        let mut pending = VecDeque::with_capacity(TILES_IN_FLIGHT);
        for start in (0..n_query).step_by(tile) {
            if pending.len() == TILES_IN_FLIGHT {
                let (from, queued) = pending.pop_front().expect("queue is full");
                collect(from, queued)?;
            }
            let end = (start + tile).min(n_query);
            let queued = self.queue_tile(
                &queries[start * dim..end * dim],
                end - start,
                k,
                nprobe,
                pool,
                scan,
                cap,
            )?;
            let mut arrays = vec![&queued.idx, &queued.dist];
            arrays.extend(&queued.counts);
            eval_all(&arrays, true)?;
            pending.push_back((start, queued));
        }
        for (from, queued) in pending {
            collect(from, queued)?;
        }

        if verbosity.detailed_verbosity() {
            println!(
                " {} queries in tiles of {}, nprobe {} (pool {}), {} rerun",
                n_query.separate_with_underscores(),
                tile.separate_with_underscores(),
                nprobe,
                pool,
                n_rerun.separate_with_underscores()
            );
        }

        Ok((all_indices, all_distances))
    }

    /// Returns the approximate memory footprint of the index.
    ///
    /// ### Returns
    ///
    /// `(host bytes, device bytes)`; the device side is unified memory but a
    /// separate allocation
    pub fn memory_usage_bytes(&self) -> (usize, usize) {
        let host = std::mem::size_of_val(self)
            + self.vectors_flat.capacity() * size_of::<f32>()
            + (self.original_indices.capacity() + self.cluster_offsets.capacity())
                * size_of::<u32>()
            + self.sorted_size_prefix.capacity() * size_of::<usize>();
        let row = self.dim.next_multiple_of(ROW_ALIGN);
        let device = (self.n * row + self.nlist * row + self.nlist) * size_of::<f32>()
            + (self.nlist + 1) * size_of::<u32>();
        (host, device)
    }
}

///////////
// Tests //
///////////

#[cfg(test)]
mod tests {
    use super::*;
    use ann_search_cpu::exhaustive::ExhaustiveIndex;
    use ann_search_cpu::ivf::IvfIndex;
    use faer::Mat;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    /// Gaussian blobs as a matrix.
    ///
    /// ### Params
    ///
    /// * `n` - Rows
    /// * `dim` - Columns
    /// * `seed` - RNG seed
    ///
    /// ### Returns
    ///
    /// The matrix
    fn blobs(n: usize, dim: usize, seed: u64) -> Mat<f32> {
        let mut rng = StdRng::seed_from_u64(seed);
        let centres: Vec<f32> = (0..30 * dim).map(|_| rng.random_range(-3.0..3.0)).collect();
        Mat::from_fn(n, dim, |i, j| {
            centres[(i % 30) * dim + j] + rng.random_range(-1.0..1.0)
        })
    }

    /// Mean fraction of the true neighbours recovered.
    ///
    /// ### Params
    ///
    /// * `truth` - Ground-truth neighbours
    /// * `approx` - Neighbours under test
    ///
    /// ### Returns
    ///
    /// Recall in `[0, 1]`
    fn recall(truth: &[Vec<usize>], approx: &[Vec<usize>]) -> f64 {
        let hits: usize = truth
            .iter()
            .zip(approx)
            .map(|(t, a)| a.iter().filter(|j| t.contains(j)).count())
            .sum();
        hits as f64 / truth.iter().map(Vec::len).sum::<usize>() as f64
    }

    /// MLX IVF and CPU IVF at the same nlist / nprobe, against exhaustive.
    ///
    /// ### Params
    ///
    /// * `metric` - Metric under test
    fn check_against_cpu(metric: Dist) {
        let (n, dim, k, nlist, nprobe) = (4_000, 24, 10, 40, 4);
        let data = blobs(n, dim, 42);
        let queries = blobs(200, dim, 7);
        let params = KMeansTrainingParams::new(10, None, None);

        let mlx = IvfIndexMlx::build(
            data.as_ref(),
            metric,
            Some(nlist),
            Some(params),
            1,
            Verbosity::Quiet,
        )
        .unwrap();
        let cpu = IvfIndex::build(
            data.as_ref(),
            metric,
            Some(nlist),
            Some(params),
            1,
            Verbosity::Quiet,
        )
        .unwrap();
        let exh = ExhaustiveIndex::new(data.as_ref(), metric, Verbosity::Quiet);

        let (q_flat, nq, _) = queries.as_ref().into_row_major();
        let truth: Vec<Vec<usize>> = exh
            .query_batch(&q_flat, nq, k, None, Verbosity::Quiet)
            .unwrap()
            .into_iter()
            .map(|(i, _)| i)
            .collect();
        let cpu_nn: Vec<Vec<usize>> = (0..nq)
            .map(|i| {
                cpu.query(&q_flat[i * dim..(i + 1) * dim], k, Some(nprobe))
                    .unwrap()
                    .0
            })
            .collect();
        let (mlx_nn, mlx_dist) = mlx
            .query_batch(queries.as_ref(), k, Some(nprobe), None, Verbosity::Quiet)
            .unwrap();

        let (r_mlx, r_cpu) = (recall(&truth, &mlx_nn), recall(&truth, &cpu_nn));
        assert!((r_mlx - r_cpu).abs() < 0.05, "mlx {r_mlx} vs cpu {r_cpu}");
        assert!(mlx_dist
            .iter()
            .all(|row| row.len() == k && row.windows(2).all(|w| w[0] <= w[1])));

        // Probing every cluster is exact.
        let (all_nn, _) = mlx
            .query_batch(queries.as_ref(), k, Some(nlist), Some(64), Verbosity::Quiet)
            .unwrap();
        assert!(recall(&truth, &all_nn) > 0.999);
    }

    #[test]
    fn test_mlx_ivf_euclidean_matches_cpu() {
        check_against_cpu(Dist::SquaredEuclidean);
    }

    #[test]
    fn test_mlx_ivf_cosine_matches_cpu() {
        check_against_cpu(Dist::Cosine);
    }

    /// Structureless data in many small cells: the nearest cell says little
    /// about the K-th distance, so rows overflow and run again. Probing every
    /// cell, the answer must still be exact.
    #[test]
    fn test_mlx_ivf_cluster_major_overflow_reruns() {
        let (n, dim, nlist, k) = (20_000, 48, 200, 15);
        let mut rng = StdRng::seed_from_u64(3);
        let data = Mat::from_fn(n, dim, |_, _| rng.random::<f32>());
        let queries = Mat::from_fn(50, dim, |i, j| data[(i * 7, j)]);
        let index = IvfIndexMlx::build(
            data.as_ref(),
            Dist::SquaredEuclidean,
            Some(nlist),
            None,
            1,
            Verbosity::Quiet,
        )
        .unwrap();
        let (flat, nq, _) = queries.as_ref().into_row_major();

        let queued = index
            .queue_tile(
                &flat,
                nq,
                k,
                nlist,
                nlist,
                IvfScanMlx::ClusterMajor,
                filter_capacity(k),
            )
            .unwrap();
        let counts = queued.counts.unwrap();
        eval_all(&[&counts], false).unwrap();
        let over = counts
            .as_u32()
            .unwrap()
            .iter()
            .filter(|&&c| c as usize > filter_capacity(k))
            .count();
        assert!(over > 0, "no query overflowed, the rerun is untested");

        let truth: Vec<Vec<usize>> =
            ExhaustiveIndex::new(data.as_ref(), Dist::SquaredEuclidean, Verbosity::Quiet)
                .query_batch(&flat, nq, k, None, Verbosity::Quiet)
                .unwrap()
                .into_iter()
                .map(|(i, _)| i)
                .collect();
        let (nn, _) = index
            .query_batch(queries.as_ref(), k, Some(nlist), None, Verbosity::Quiet)
            .unwrap();
        assert!(recall(&truth, &nn) > 0.999);
    }

    /// The cluster-major scan against the query-major one over the same index
    /// and queries.
    ///
    /// ### Params
    ///
    /// * `metric` - Metric under test
    /// * `dim` - Dimensionality
    fn check_cluster_major(metric: Dist, dim: usize) {
        let (n, k, nlist, nprobe) = (4_000, 10, 40, 4);
        let data = blobs(n, dim, 42);
        let queries = blobs(300, dim, 7);
        let mut index = IvfIndexMlx::build(
            data.as_ref(),
            metric,
            Some(nlist),
            None,
            1,
            Verbosity::Quiet,
        )
        .unwrap()
        .with_scan(IvfScanMlx::QueryMajor);
        let (qm_nn, qm_dist) = index
            .query_batch(queries.as_ref(), k, Some(nprobe), None, Verbosity::Quiet)
            .unwrap();
        let scan = IvfScanMlx::ClusterMajor;
        index = index.with_scan(scan);
        // A small tile so several tiles run.
        let (cm_nn, cm_dist) = index
            .query_batch(
                queries.as_ref(),
                k,
                Some(nprobe),
                Some(70),
                Verbosity::Quiet,
            )
            .unwrap();
        let r = recall(&qm_nn, &cm_nn);
        assert!(r > 0.995, "{scan:?} {metric:?} dim {dim}: overlap {r}");
        for (a, b) in qm_dist.iter().zip(&cm_dist) {
            assert_eq!(a.len(), b.len());
            for (x, y) in a.iter().zip(b) {
                assert!(
                    (x - y).abs() <= 1e-3 * x.abs().max(1.0),
                    "{scan:?} {metric:?} dim {dim}: {x} vs {y}"
                );
            }
        }
        let (self_nn, _) = index
            .generate_knn(k, Some(nlist), None, false, Verbosity::Quiet)
            .unwrap();
        assert!(self_nn.iter().enumerate().all(|(i, row)| row[0] == i));
    }

    #[test]
    fn test_mlx_ivf_cluster_major_matches_query_major() {
        check_cluster_major(Dist::SquaredEuclidean, 24);
        check_cluster_major(Dist::Cosine, 30);
        check_cluster_major(Dist::SquaredEuclidean, 37);
        check_cluster_major(Dist::SquaredEuclidean, 300);
        check_cluster_major(Dist::Cosine, 300);
    }

    /// Every scan probing every cluster, against CPU exhaustive, over k
    /// values on both sides of the 32-slot boundaries.
    ///
    /// ### Params
    ///
    /// * `metric` - Metric under test
    fn check_k_sweep(metric: Dist) {
        let (n, dim, nlist) = (3_000, 20, 30);
        let data = blobs(n, dim, 5);
        let queries = blobs(100, dim, 6);
        let exh = ExhaustiveIndex::new(data.as_ref(), metric, Verbosity::Quiet);
        let (q_flat, nq, _) = queries.as_ref().into_row_major();
        let mut index = IvfIndexMlx::build(
            data.as_ref(),
            metric,
            Some(nlist),
            None,
            1,
            Verbosity::Quiet,
        )
        .unwrap();
        for k in [1, 10, 15, 16, 31, 32, 33, 50, 64, 100] {
            let truth = exh
                .query_batch(&q_flat, nq, k, None, Verbosity::Quiet)
                .unwrap();
            let truth_nn: Vec<Vec<usize>> = truth.iter().map(|(i, _)| i.clone()).collect();
            for scan in [IvfScanMlx::QueryMajor, IvfScanMlx::ClusterMajor] {
                index = index.with_scan(scan);
                let (nn, dist) = index
                    .query_batch(queries.as_ref(), k, Some(nlist), None, Verbosity::Quiet)
                    .unwrap();
                let r = recall(&truth_nn, &nn);
                assert!(r > 0.999, "{scan:?} {metric:?} k {k}: recall {r}");
                for (row, (_, td)) in dist.iter().zip(&truth) {
                    assert_eq!(row.len(), k);
                    for (x, y) in row.iter().zip(td) {
                        assert!(
                            (x - y).abs() <= 1e-3 * y.abs().max(1.0),
                            "{scan:?} {metric:?} k {k}: {x} vs {y}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_mlx_ivf_k_sweep_euclidean() {
        check_k_sweep(Dist::SquaredEuclidean);
    }

    #[test]
    fn test_mlx_ivf_k_sweep_cosine() {
        check_k_sweep(Dist::Cosine);
    }

    #[test]
    fn test_mlx_ivf_cluster_major_reachability_top_up() {
        let data = blobs(200, 8, 9);
        let index = IvfIndexMlx::build(
            data.as_ref(),
            Dist::SquaredEuclidean,
            Some(50),
            None,
            2,
            Verbosity::Quiet,
        )
        .unwrap()
        .with_scan(IvfScanMlx::ClusterMajor);
        let (idx, _) = index
            .query_batch(data.as_ref(), 30, Some(1), None, Verbosity::Quiet)
            .unwrap();
        assert!(idx.iter().all(|row| row.len() == 30));
    }

    #[test]
    fn test_mlx_ivf_self_query() {
        let data = blobs(3_000, 20, 3);
        let index = IvfIndexMlx::build(
            data.as_ref(),
            Dist::SquaredEuclidean,
            Some(30),
            None,
            5,
            Verbosity::Quiet,
        )
        .unwrap();
        let (idx, dist) = index
            .generate_knn(5, Some(30), None, true, Verbosity::Quiet)
            .unwrap();
        let dist = dist.unwrap();
        for (i, row) in idx.iter().enumerate() {
            assert_eq!(row[0], i);
            assert!(dist[i][0] < 1e-4);
        }
    }

    #[test]
    fn test_mlx_ivf_reachability_top_up() {
        // nprobe 1 over tiny clusters: the probe pool must widen to reach k.
        let data = blobs(200, 8, 9);
        let index = IvfIndexMlx::build(
            data.as_ref(),
            Dist::SquaredEuclidean,
            Some(50),
            None,
            2,
            Verbosity::Quiet,
        )
        .unwrap();
        let (idx, _) = index
            .query_batch(data.as_ref(), 30, Some(1), None, Verbosity::Quiet)
            .unwrap();
        assert!(idx.iter().all(|row| row.len() == 30));
    }

    #[test]
    fn test_mlx_ivf_rejects_manhattan_and_bad_dim() {
        let data = blobs(100, 4, 1);
        assert!(IvfIndexMlx::build(
            data.as_ref(),
            Dist::Manhattan,
            None,
            None,
            1,
            Verbosity::Quiet
        )
        .is_err());
        let index =
            IvfIndexMlx::build(data.as_ref(), Dist::Cosine, None, None, 1, Verbosity::Quiet)
                .unwrap();
        assert!(index
            .query_batch(blobs(2, 5, 2).as_ref(), 3, None, None, Verbosity::Quiet)
            .is_err());
    }
}
