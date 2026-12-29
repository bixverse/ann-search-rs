//! Inverted-file TurboQuant index.
//!
//! Two-stage search: float-centroid IVF routing to pick the `nprobe` nearest
//! cells, then TurboQuant distance estimation within the probed cells.
//!
//! Encoding is global and data-oblivious: one shared random rotation and one
//! shared Lloyd-Max codebook for every vector, with no per-cluster residuals.
//! IVF here is routing only. All vectors are encoded once into bit-plane codes,
//! then bucketed into a CSR-by-cluster layout. Each cluster owns an independent
//! `repack` of its codes (its own `BLOCK` padding), so a cluster's blocked
//! codes are self-contained and the fused SIMD kernel can scan them directly
//! via `score_into_heaps` with the cluster's CSR offset as `base_index`.
//!
//! 2-bit and 4-bit cells use the fused kernel; 3-bit cells have no SIMD kernel
//! and fall back to the scalar `turboquant_dist` scan over the global storage.
//!
//! Batch queries union the probed cells of each group of four queries and scan
//! every cell in the union against all four (keeping the kernel's per-block
//! load shared). A query is scored against cells outside its own probe set as a
//! harmless side effect: extra candidates only ever improve its recall, and
//! ranking is by key, so they compete fairly. Consequently a batched query may
//! scan a few more cells than the single-query path, and `query_batch` results
//! are not guaranteed identical to per-row `query` results.

use bytemuck::Pod;
use faer::RowRef;
use rayon::prelude::*;
use std::borrow::Cow;
use std::collections::BTreeSet;
use std::path::Path;

use crate::binary::turboquant::dists::{prepare_scalar_scoring, VectorDistanceTurboQuant};
use crate::binary::turboquant::pack::{repack, BlockedLayout};
use crate::binary::turboquant::quantiser::{
    TurboQuantEncoder, TurboQuantQuantiser, TurboQuantStorage,
};
use crate::binary::turboquant::search::{encode_four, pad_luts, score_into_heaps, TopK};
use crate::binary::vec_store::*;
use crate::prelude::*;
use crate::utils::{normalise_rows, normalised_query, resolve_nprobe, top_k_heap};
use ann_search_core::utils::k_means_utils::train_ivf_centroids;
use ann_search_core::utils::k_means_utils::*;
use ann_search_core::utils::row_to_cow;
use ann_search_core::utils::verbosity::{BuildLog, QueryProgress};
use ann_search_core::utils::{pack_knn_results, validate_dim};

/// One cluster's blocked SIMD layout (2-bit / 4-bit only).
#[cfg_attr(feature = "serialise", derive(serde::Serialize, serde::Deserialize))]
struct ClusterBlocked {
    /// Packed nibble bytes in block-major order for this cluster's vectors.
    data: Vec<u8>,
    /// Number of `BLOCK`-sized blocks in `data`.
    n_blocks: usize,
}

/// IVF index with TurboQuant quantisation.
///
/// Build once, then query, re-rank, or generate a full kNN graph. Immutable
/// after construction.
// `bound` is pinned because the skipped `vector_store` field makes serde
// infer a spurious `T: Default`
#[cfg_attr(
    feature = "serialise",
    derive(serde::Serialize, serde::Deserialize),
    serde(bound = "T: AnnSearchFloat")
)]
pub struct IvfTurboQuant<T> {
    /// Encoder plus global bit-plane storage. The encoder is shared across all
    /// cells; the global storage is the scoring source for 3-bit cells and the
    /// source the per-cluster blocked layouts are built from.
    quantiser: TurboQuantQuantiser<T>,
    /// Flat row-major centroids, `nlist * dim`. Normalised for Cosine.
    centroids: Vec<T>,
    /// Per-centroid L2 norms, length `nlist`.
    centroids_norm: Vec<T>,
    /// Number of IVF cells.
    nlist: usize,
    /// Dimensionality.
    dim: usize,
    /// Bits per coordinate.
    bits: usize,
    /// Distance metric.
    metric: Dist,
    /// CSR cell boundaries, length `nlist + 1`.
    cluster_offsets: Vec<u32>,
    /// CSR slot to original vector index, length `n`.
    vector_indices: Vec<u32>,
    /// Per-cluster blocked codes for 2/4-bit, one entry per cell. `None` for
    /// 3-bit, which scores through the scalar path instead.
    blocked: Option<Vec<ClusterBlocked>>,
    /// Per-vector raw L2 norms in CSR order, pre-cast to f32 for the SIMD kernels.
    norms_f32_csr: Vec<f32>,
    /// Per-vector dot-correction scalars `1 / <u, x_hat>` in CSR order, pre-cast to f32 for the SIMD kernels.
    corrections_f32_csr: Vec<f32>,
    /// Number of stored vectors.
    n: usize,
    /// Optional on-disk original vectors for exact re-ranking.
    #[cfg_attr(feature = "serialise", serde(skip))]
    vector_store: Option<VectorStore<T>>,
    /// Fingerprint of `vector_store`, checked when it is re-opened after a
    /// load. Only
    /// read by the `serialise` feature; the field is kept unconditionally so
    /// the constructors stay free of `cfg`.
    #[cfg_attr(not(feature = "serialise"), allow(dead_code))]
    store_fingerprint: Option<u64>,
}

//////////////////////////////
// VectorDistanceTurboQuant //
//////////////////////////////

impl<T> VectorDistanceTurboQuant<T> for IvfTurboQuant<T>
where
    T: AnnSearchFloat,
{
    fn storage(&self) -> &TurboQuantStorage<T> {
        &self.quantiser.storage
    }

    fn encoder(&self) -> &TurboQuantEncoder<T> {
        &self.quantiser.encoder
    }
}

//////////////////////
// CentroidDistance //
//////////////////////

impl<T> CentroidDistance<T> for IvfTurboQuant<T>
where
    T: AnnSearchFloat,
{
    fn centroids(&self) -> &[T] {
        &self.centroids
    }

    fn dim(&self) -> usize {
        self.dim
    }

    fn nlist(&self) -> usize {
        self.nlist
    }

    fn metric(&self) -> Dist {
        self.metric
    }

    fn centroids_norm(&self) -> &[T] {
        &self.centroids_norm
    }
}

impl<T> IvfTurboQuant<T>
where
    T: AnnSearchFloat + Pod,
{
    /// Build an IVF-TurboQuant index.
    ///
    /// ### Params
    ///
    /// * `data` - Data matrix (n × dim); `dim` must be a multiple of 8
    /// * `metric` - Distance metric (`Cosine` or `SquaredEuclidean`)
    /// * `nlist` - Number of IVF cells (defaults to `sqrt(n)`)
    /// * `k_means_params` - Optional k-means training parameters
    /// * `bits` - Bits per coordinate (2, 3, or 4)
    /// * `seed` - Random seed for clustering and the rotation
    /// * `verbosity` - Prints start, progress and end at `Normal`
    ///
    /// ### Returns
    ///
    /// Initialised index, or `DistanceNotSupported` for `Manhattan`.
    #[allow(clippy::too_many_arguments)]
    pub fn build(
        data: impl AnnMatrix<T>,
        metric: Dist,
        nlist: Option<usize>,
        k_means_params: Option<KMeansTrainingParams>,
        bits: usize,
        seed: usize,
        verbosity: Verbosity,
    ) -> Result<Self, AnnSearchErrors> {
        let log = BuildLog::new("IVF-TurboQuant index", verbosity);
        if metric == Dist::Manhattan {
            return Err(AnnSearchErrors::DistanceNotSupported(metric));
        }

        let (vectors_flat, n, dim) = data.into_row_major();

        let nlist = nlist.unwrap_or((n as f32).sqrt() as usize).max(1);

        let (mut centroids, _) = train_ivf_centroids(
            &vectors_flat,
            dim,
            n,
            nlist,
            &metric,
            k_means_params,
            seed,
            verbosity,
        )?;

        if metric == Dist::Cosine {
            normalise_rows(&mut centroids, dim);
        }
        let centroids_norm: Vec<T> = centroids.chunks_exact(dim).map(compute_l2_norm).collect();
        let assignments = {
            // Cosine routes on unit rows. That copy lives only for this block,
            // the encoder below takes the raw rows.
            let mut routing_rows = Cow::Borrowed(&vectors_flat);
            if metric == Dist::Cosine {
                normalise_rows(routing_rows.to_mut(), dim);
            }
            // Only read under cosine
            let unit_norms = vec![T::one(); n];
            assign_all_parallel(
                &routing_rows,
                &unit_norms,
                dim,
                n,
                &centroids,
                &centroids_norm,
                nlist,
                &metric,
            )
        };

        let (vector_indices, cluster_offsets) = build_csr_layout(assignments, n, nlist);

        // global, data-oblivious TurboQuant encoding of every vector.
        let quantiser =
            TurboQuantQuantiser::new((vectors_flat, n, dim), &metric, bits, seed as u64)?;
        let bits = quantiser.storage.bits;

        // The kernels read these in CSR slot order
        let to_csr = |values: &[T]| -> Vec<f32> {
            vector_indices
                .iter()
                .map(|&id| values[id as usize].to_f32().unwrap())
                .collect()
        };
        let norms_f32_csr = to_csr(&quantiser.storage.norms);
        let corrections_f32_csr = to_csr(&quantiser.storage.corrections);

        // Per-cluster blocked layouts for 2/4-bit. 3-bit scores via the scalar
        // path over the global storage and needs no blocked layout.
        let blocked = if bits == 3 {
            None
        } else {
            let bytes_per_vec = quantiser.storage.bytes_per_vec;
            let mut per_cluster = Vec::with_capacity(nlist);
            for c in 0..nlist {
                let off = cluster_offsets[c] as usize;
                let end = cluster_offsets[c + 1] as usize;
                let csize = end - off;

                // Gather this cell's bit-plane codes in CSR slot order.
                let mut packed = vec![0u8; csize * bytes_per_vec];
                for (local, s) in (off..end).enumerate() {
                    let src = quantiser.storage.vector_packed(vector_indices[s] as usize);
                    packed[local * bytes_per_vec..(local + 1) * bytes_per_vec].copy_from_slice(src);
                }

                // Throwaway storage purely to drive `repack`; only packed_codes,
                // n, bits, and dim are read, so norms and corrections are left empty.
                let cell = TurboQuantStorage {
                    packed_codes: packed,
                    norms: Vec::<T>::new(),
                    corrections: Vec::new(),
                    dim,
                    bits,
                    bytes_per_vec,
                    n: csize,
                };
                match repack(&cell)? {
                    BlockedLayout::Standard(b) => per_cluster.push(ClusterBlocked {
                        data: b.data,
                        n_blocks: b.n_blocks,
                    }),
                    BlockedLayout::ThreeBit(_) => {
                        unreachable!("repack returned ThreeBit layout for non-3-bit codes")
                    }
                }
            }
            Some(per_cluster)
        };

        log.finish();

        Ok(Self {
            quantiser,
            centroids,
            centroids_norm,
            nlist,
            dim,
            bits,
            metric,
            cluster_offsets,
            vector_indices,
            blocked,
            norms_f32_csr,
            corrections_f32_csr,
            n,
            vector_store: None,
            store_fingerprint: None,
        })
    }

    /// Build an IVF-TurboQuant index with an on-disk vector store for exact
    /// re-ranking.
    ///
    /// ### Params
    ///
    /// * `data` - Data matrix (n × dim); `dim` must be a multiple of 8
    /// * `metric` - Distance metric (`Cosine` or `SquaredEuclidean`)
    /// * `nlist` - Number of IVF cells (defaults to `sqrt(n)`)
    /// * `k_means_params` - Optional k-means training parameters
    /// * `bits` - Bits per coordinate (2, 3, or 4)
    /// * `seed` - Random seed for clustering and the rotation
    /// * `verbosity` - Prints start, progress and end at `Normal`
    /// * `save_path` - Directory for the persisted vectors
    /// * `store_encoding` - Precision the store keeps the rows at
    ///
    /// ### Returns
    ///
    /// Initialised index with re-ranking enabled.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_vector_store(
        data: impl AnnMatrix<T>,
        metric: Dist,
        nlist: Option<usize>,
        k_means_params: Option<KMeansTrainingParams>,
        bits: usize,
        seed: usize,
        verbosity: Verbosity,
        save_path: impl AsRef<Path>,
        store_encoding: StoreEncoding,
    ) -> Result<Self, AnnSearchErrors> {
        // One walk of the caller's matrix, shared by the index and the store.
        // The store is written first so the rows can then move into the build.
        let (vectors_flat, n, dim) = data.into_row_major();
        let norms: Vec<T> = vectors_flat
            .chunks_exact(dim)
            .map(compute_l2_norm)
            .collect();
        let vector_store =
            VectorStore::create(&save_path, &vectors_flat, &norms, n, dim, store_encoding)?;
        drop(norms);

        let mut index = Self::build(
            (vectors_flat, n, dim),
            metric,
            nlist,
            k_means_params,
            bits,
            seed,
            verbosity,
        )?;
        index.store_fingerprint = Some(vector_store.fingerprint());
        index.vector_store = Some(vector_store);

        Ok(index)
    }

    /// Return the cell ids to probe, ascending-distance ordered.
    ///
    /// Routing uses the float centroids: the query is unit-normalised for
    /// Cosine (raw for Euclidean) to match the stored centroids, then scored
    /// via [`CentroidDistance::get_centroids_prenorm`]. `nprobe` is the floor
    /// and the walk keeps going until `>= k` reachable vectors are covered,
    /// so the query never short-returns due to small cells.
    fn probed_clusters(&self, query_vec: &[T], nprobe: usize, k: usize) -> Vec<usize> {
        let query = normalised_query(query_vec, self.metric);
        let mut cluster_dists = self.get_centroids_prenorm(&query, nprobe);
        select_probed_clusters(&mut cluster_dists, &self.cluster_offsets, nprobe, k)
    }

    /// Approximate k nearest neighbours for a query.
    ///
    /// ### Params
    ///
    /// * `query_vec` - Query vector
    /// * `k` - Number of neighbours
    /// * `nprobe` - Number of cells to probe (defaults to `sqrt(nlist)`)
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` sorted nearest-first, distances being the
    /// TurboQuant-reconstructed estimates.
    pub fn query(
        &self,
        query_vec: &[T],
        k: usize,
        nprobe: Option<usize>,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        validate_dim(query_vec.len(), self.dim)?;
        let nprobe = resolve_nprobe(nprobe, self.nlist);
        let k = k.min(self.n);
        if k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }

        let probed = self.probed_clusters(query_vec, nprobe, k);
        if self.bits != 3 {
            let mut res = self.query_four(&[query_vec], probed, k, None)?;
            return Ok(res.remove(0));
        }

        // Scalar bit-plane scan over the probed cells' vectors
        let eq = self.quantiser.encode_query(query_vec)?;
        let (q_rot_f32, levels_f32) = prepare_scalar_scoring(&eq, &self.quantiser.encoder);
        let ids = probed.iter().flat_map(|&c| {
            self.vector_indices
                [self.cluster_offsets[c] as usize..self.cluster_offsets[c + 1] as usize]
                .iter()
                .map(|&id| id as usize)
        });
        let heap = top_k_heap(ids, k, |id| {
            self.turboquant_dist(&eq, &q_rot_f32, &levels_f32, id)
        });
        let mut results = heap.into_vec();
        results.sort_unstable();
        Ok(results.into_iter().map(|(d, i)| (i, d.0)).unzip())
    }

    /// Approximate k nearest neighbours for a query row.
    ///
    /// ### Params
    ///
    /// * `query_row` - Query row reference
    /// * `k` - Number of neighbours
    /// * `nprobe` - Number of cells to probe (defaults to `sqrt(nlist)`)
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` sorted nearest-first.
    pub fn query_row(
        &self,
        query_row: RowRef<T>,
        k: usize,
        nprobe: Option<usize>,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        self.query(&row_to_cow(query_row), k, nprobe)
    }

    /// Score up to four queries against the given cells in one fused scan
    /// (2/4-bit only)
    ///
    /// ### Params
    ///
    /// * `queries` - One to four queries
    /// * `probed` - Cells to scan for all of them, in scan order
    /// * `k_search` - Candidates to collect per query
    /// * `rerank` - Vector store and neighbours to keep for exact re-ranking,
    ///   `None` returns the estimates
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` per query, nearest-first
    fn query_four(
        &self,
        queries: &[&[T]],
        probed: impl IntoIterator<Item = usize>,
        k_search: usize,
        rerank: Option<(&VectorStore<T>, usize)>,
    ) -> KnnBatchResult<T> {
        let blocked = self.blocked.as_ref().expect("blocked present for 2/4-bit");
        let (luts, qnorms) = encode_four(&self.quantiser, queries)?;
        let lut_refs = pad_luts(&luts);

        // Persistent heaps, accumulating across the cells via `base_index`
        let mut heaps: Vec<TopK> = queries.iter().map(|_| TopK::new(k_search.max(1))).collect();
        for c in probed {
            let off = self.cluster_offsets[c] as usize;
            let end = self.cluster_offsets[c + 1] as usize;
            if off == end {
                continue;
            }
            let cell = &blocked[c];
            score_into_heaps(
                &lut_refs,
                &cell.data,
                end - off,
                cell.n_blocks,
                &self.norms_f32_csr[off..end],
                &self.corrections_f32_csr[off..end],
                qnorms,
                self.metric,
                queries.len(),
                off as u32,
                &mut heaps,
            );
        }

        Ok(heaps
            .into_iter()
            .zip(queries)
            .zip(qnorms)
            .map(|((heap, query), qnorm)| {
                let (slots, dists) = heap.into_sorted(qnorm, self.metric);
                let ids = slots
                    .into_iter()
                    .map(|s| self.vector_indices[s as usize] as usize);
                match rerank {
                    Some((store, k)) => store.rerank(self.metric, query, ids, k),
                    None => (
                        ids.collect(),
                        dists.iter().map(|&d| T::from_f32(d).unwrap()).collect(),
                    ),
                }
            })
            .collect())
    }

    /// k nearest neighbours with exact-distance re-ranking.
    ///
    /// Pulls `k * rerank_factor` approximate candidates, re-scores them with
    /// exact distances from the vector store, and keeps the top `k`.
    ///
    /// ### Params
    ///
    /// * `query_vec` - Query vector
    /// * `k` - Number of neighbours
    /// * `nprobe` - Number of cells to probe (defaults to `sqrt(nlist)`)
    /// * `rerank_factor` - Candidate multiplier (defaults to 20)
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` sorted nearest-first by exact distance.
    pub fn query_reranking(
        &self,
        query_vec: &[T],
        k: usize,
        nprobe: Option<usize>,
        rerank_factor: Option<usize>,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        let rerank_factor = rerank_factor.unwrap_or(20);
        let vector_store = self
            .vector_store
            .as_ref()
            .ok_or(AnnSearchErrors::VectorStoreNotAvailable)?;

        let (candidates, _) = self.query(query_vec, k * rerank_factor, nprobe)?;
        Ok(vector_store.rerank(self.metric, query_vec, candidates, k))
    }

    /// k nearest neighbours with re-ranking, from a query row.
    ///
    /// ### Params
    ///
    /// * `query_row` - Query row reference
    /// * `k` - Number of neighbours
    /// * `nprobe` - Number of cells to probe (defaults to `sqrt(nlist)`)
    /// * `rerank_factor` - Candidate multiplier (defaults to 20)
    ///
    /// ### Returns
    ///
    /// `(indices, distances)` sorted nearest-first by exact distance.
    pub fn query_row_reranking(
        &self,
        query_row: RowRef<T>,
        k: usize,
        nprobe: Option<usize>,
        rerank_factor: Option<usize>,
    ) -> Result<(Vec<usize>, Vec<T>), AnnSearchErrors> {
        self.query_reranking(&row_to_cow(query_row), k, nprobe, rerank_factor)
    }

    /// k nearest neighbours for a batch of queries, with 4-query fusion.
    ///
    /// For 2/4-bit, queries are grouped into fours. Each group takes the union
    /// of its members' probed cells and scans every cell in the union against
    /// all four queries at once, so the kernel's per-block code load is shared.
    /// A query may therefore be scored against cells outside its own probe set;
    /// this only adds candidates and never removes correct ones, so results may
    /// differ slightly from the single-query path. 3-bit has no fused kernel and
    /// runs per query.
    ///
    /// ### Params
    ///
    /// * `queries` - Query matrix (n_queries × dim)
    /// * `k` - Number of neighbours per query
    /// * `nprobe` - Number of cells to probe (defaults to `sqrt(nlist)`)
    /// * `rerank` - Whether to re-rank with exact distances
    /// * `rerank_factor` - Candidate multiplier when re-ranking (defaults to 20)
    /// * `return_dist` - Whether to return distances
    /// * `verbosity` - Prints start, progress and end at `Normal`
    ///
    /// ### Returns
    ///
    /// `(indices, optional distances)`, one row per query, nearest-first.
    #[allow(clippy::too_many_arguments)]
    pub fn query_batch(
        &self,
        queries: impl AnnMatrix<T>,
        k: usize,
        nprobe: Option<usize>,
        rerank: bool,
        rerank_factor: Option<usize>,
        return_dist: bool,
        verbosity: Verbosity,
    ) -> KnnOptionResult<T> {
        let (queries_flat, nq, query_dim) = queries.into_row_major();
        validate_dim(query_dim, self.dim)?;

        let vector_store = if rerank {
            Some(
                self.vector_store
                    .as_ref()
                    .ok_or(AnnSearchErrors::VectorStoreNotAvailable)?,
            )
        } else {
            None
        };

        let nprobe = resolve_nprobe(nprobe, self.nlist);
        let k_eff = k.min(self.n);
        let k_search = if rerank {
            (k_eff * rerank_factor.unwrap_or(20)).max(1)
        } else {
            k_eff
        };

        let progress = QueryProgress::new("IVF-TurboQuant index", nq, false, verbosity);

        let results: Vec<(Vec<usize>, Vec<T>)> = if self.bits == 3 {
            (0..nq)
                .into_par_iter()
                .map(|i| {
                    let qvec = &queries_flat[i * self.dim..(i + 1) * self.dim];
                    let out = if rerank {
                        self.query_reranking(qvec, k, Some(nprobe), rerank_factor)?
                    } else {
                        self.query(qvec, k, Some(nprobe))?
                    };
                    progress.tick_n(1);
                    Ok(out)
                })
                .collect::<Result<Vec<_>, AnnSearchErrors>>()?
        } else {
            let nested: Vec<Vec<_>> = queries_flat
                .par_chunks(4 * self.dim)
                .map(|batch| {
                    let rows: Vec<&[T]> = batch.chunks_exact(self.dim).collect();
                    let probed: BTreeSet<usize> = rows
                        .iter()
                        .flat_map(|q| self.probed_clusters(q, nprobe, k_search))
                        .collect();
                    let rerank = vector_store.map(|vs| (vs, k));
                    let out = self.query_four(&rows, probed, k_search, rerank)?;
                    progress.tick_n(rows.len());
                    Ok(out)
                })
                .collect::<Result<_, AnnSearchErrors>>()?;
            nested.into_iter().flatten().collect()
        };

        progress.finish();
        Ok(pack_knn_results(results, return_dist))
    }

    /// Build the full kNN graph over all stored vectors via re-ranked queries.
    ///
    /// Requires a vector store. Self-queries run in parallel through
    /// [`query_reranking`](Self::query_reranking).
    ///
    /// ### Params
    ///
    /// * `k` - Neighbours per vector
    /// * `nprobe` - Number of cells to probe (defaults to `sqrt(nlist)`)
    /// * `rerank_factor` - Candidate multiplier (defaults to 20)
    /// * `return_dist` - Whether to return distances
    /// * `verbosity` - Prints start, progress and end at `Normal`
    ///
    /// ### Returns
    ///
    /// `(knn_indices, optional knn_distances)`.
    pub fn generate_knn(
        &self,
        k: usize,
        nprobe: Option<usize>,
        rerank_factor: Option<usize>,
        return_dist: bool,
        verbosity: Verbosity,
    ) -> KnnOptionResult<T> {
        let vector_store = self
            .vector_store
            .as_ref()
            .ok_or(AnnSearchErrors::VectorStoreNotAvailable)?;

        let progress = QueryProgress::new("IVF-TurboQuant index", self.n, true, verbosity);

        let results: Vec<(Vec<usize>, Vec<T>)> = (0..self.n)
            .into_par_iter()
            .map(|i| {
                let vec = vector_store.row(i);

                progress.tick();

                self.query_reranking(&vec, k, nprobe, rerank_factor)
            })
            .collect::<Result<Vec<_>, _>>()?;
        progress.finish();

        Ok(pack_knn_results(results, return_dist))
    }

    /// Number of stored vectors.
    ///
    /// ### Returns
    ///
    /// The number of stored vectors
    pub fn n_vectors(&self) -> usize {
        self.n
    }

    /// Memory usage in bytes (excludes the on-disk vector store).
    pub fn memory_usage_bytes(&self) -> usize {
        let blocked = self
            .blocked
            .as_ref()
            .map_or(0, |cells| cells.iter().map(|c| c.data.capacity()).sum());

        std::mem::size_of_val(self)
            + self.quantiser.memory_usage_bytes()
            + self.centroids.capacity() * std::mem::size_of::<T>()
            + self.centroids_norm.capacity() * std::mem::size_of::<T>()
            + self.cluster_offsets.capacity() * std::mem::size_of::<u32>()
            + self.vector_indices.capacity() * std::mem::size_of::<u32>()
            + self.norms_f32_csr.capacity() * std::mem::size_of::<f32>()
            + self.corrections_f32_csr.capacity() * std::mem::size_of::<f32>()
            + blocked
    }
}

/////////////
// IndexIo //
/////////////

#[cfg(feature = "serialise")]
use ann_search_core::utils::staging::StagedFiles;

#[cfg(feature = "serialise")]
impl<T> IndexIo for IvfTurboQuant<T>
where
    T: AnnSearchFloat + Pod,
{
    type Elem = T;

    const KIND: &'static str = "ivf_tq";

    fn stage_aux(&self, dir: &Path, staged: &mut StagedFiles) -> Result<(), AnnSearchErrors> {
        match &self.vector_store {
            Some(store) => store.stage_copy_into(dir, staged),
            None => Ok(()),
        }
    }

    fn load_aux(&mut self, dir: &Path) -> Result<(), AnnSearchErrors> {
        self.vector_store = VectorStore::open_for(dir, self.store_fingerprint, self.n, self.dim)?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{brute_force, row, test_data};

    use std::collections::HashSet;
    use tempfile::TempDir;

    fn params() -> Option<KMeansTrainingParams> {
        Some(KMeansTrainingParams::new(10, None, None))
    }

    #[test]
    fn test_construction() {
        let data = test_data(200, 64);
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::Cosine,
            Some(16),
            params(),
            4,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        assert_eq!(index.n_vectors(), 200);
        assert_eq!(index.nlist, 16);
        assert_eq!(index.cluster_offsets.len(), 17);
        assert_eq!(*index.cluster_offsets.last().unwrap(), 200);
        assert_eq!(index.vector_indices.len(), 200);
    }

    #[test]
    fn test_manhattan_rejected() {
        let data = test_data(40, 64);
        let res = IvfTurboQuant::build(
            data.as_ref(),
            Dist::Manhattan,
            Some(4),
            params(),
            4,
            42,
            Verbosity::Quiet,
        );
        assert!(matches!(
            res,
            Err(AnnSearchErrors::DistanceNotSupported(Dist::Manhattan))
        ));
    }

    #[test]
    fn test_default_nlist() {
        let data = test_data(100, 64);
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::SquaredEuclidean,
            None,
            params(),
            4,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        assert_eq!(index.nlist, 10);
    }

    #[test]
    fn test_query_returns_k_sorted() {
        let data = test_data(200, 64);
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::Cosine,
            Some(16),
            params(),
            4,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let (indices, distances) = index.query(&row(&data, 3), 10, Some(16)).unwrap();
        assert_eq!(indices.len(), 10);
        assert_eq!(distances.len(), 10);
        for w in distances.windows(2) {
            assert!(w[0] <= w[1], "distances not ascending");
        }
    }

    #[test]
    fn test_query_k_exceeds_n() {
        let data = test_data(50, 64);
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::SquaredEuclidean,
            Some(8),
            params(),
            4,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let (indices, _) = index.query(&row(&data, 0), 100, Some(8)).unwrap();
        assert_eq!(indices.len(), 50);
    }

    #[test]
    fn test_query_row_matches_query() {
        let data = test_data(150, 64);
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::Cosine,
            Some(12),
            params(),
            4,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let (i_row, _) = index.query_row(data.as_ref().row(5), 10, Some(12)).unwrap();
        let (i_vec, _) = index.query(&row(&data, 5), 10, Some(12)).unwrap();
        assert_eq!(i_row, i_vec);
    }

    #[test]
    fn test_recall_4bit_full_probe() {
        // Probing every cell with re-ranking should recover exact neighbours
        // on decorrelated data at 4-bit.
        let n = 200;
        let dim = 128;
        let k = 10;
        let nlist = 16;
        let data = test_data(n, dim);
        let dir = TempDir::new().unwrap();
        let index = IvfTurboQuant::build_with_vector_store(
            data.as_ref(),
            Dist::Cosine,
            Some(nlist),
            params(),
            4,
            42,
            Verbosity::Quiet,
            dir.path(),
            StoreEncoding::Full,
        )
        .unwrap();

        let mut hits = 0usize;
        for t in 0..n {
            let exact: HashSet<usize> = brute_force(&data, &row(&data, t), k, Dist::Cosine)
                .into_iter()
                .collect();
            let (got, _) = index
                .query_reranking(&row(&data, t), k, Some(nlist), Some(20))
                .unwrap();
            hits += got.iter().filter(|i| exact.contains(i)).count();
        }
        let recall = hits as f32 / (n * k) as f32;
        assert!(recall > 0.9, "recall@{k} = {recall} below 0.9");
    }

    #[test]
    fn test_3bit_query_returns_k_sorted() {
        let data = test_data(120, 128);
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::Cosine,
            Some(8),
            params(),
            3,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let (indices, distances) = index.query(&row(&data, 1), 8, Some(8)).unwrap();
        assert_eq!(indices.len(), 8);
        for w in distances.windows(2) {
            assert!(w[0] <= w[1]);
        }
    }

    #[test]
    fn test_2bit_query_shape() {
        let data = test_data(160, 256);
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::Cosine,
            Some(12),
            params(),
            2,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let (indices, _) = index.query(&row(&data, 0), 10, Some(12)).unwrap();
        assert_eq!(indices.len(), 10);
    }

    #[test]
    fn test_query_reranking_without_store_errors() {
        let data = test_data(60, 64);
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::Cosine,
            Some(8),
            params(),
            4,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let res = index.query_reranking(&row(&data, 0), 5, Some(8), Some(5));
        assert!(matches!(res, Err(AnnSearchErrors::VectorStoreNotAvailable)));
    }

    #[test]
    fn test_generate_knn_without_store_errors() {
        let data = test_data(60, 64);
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::SquaredEuclidean,
            Some(8),
            params(),
            4,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let res = index.generate_knn(5, Some(8), Some(5), false, Verbosity::Quiet);
        assert!(matches!(res, Err(AnnSearchErrors::VectorStoreNotAvailable)));
    }

    #[test]
    fn test_query_expands_nprobe_when_probed_cells_underfill_k() {
        // 120 vectors across 30 cells -> avg 4 per cell. nprobe=1 cannot cover
        // k=20; expansion must walk more cells so the query fills k.
        let data = test_data(120, 128);
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::Cosine,
            Some(30),
            params(),
            4,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let (indices, distances) = index.query(&row(&data, 0), 20, Some(1)).unwrap();
        assert_eq!(indices.len(), 20);
        assert_eq!(distances.len(), 20);
    }

    #[test]
    fn test_generate_knn_shape() {
        let n = 120;
        let dim = 128;
        let k = 5;
        let data = test_data(n, dim);
        let dir = TempDir::new().unwrap();
        let index = IvfTurboQuant::build_with_vector_store(
            data.as_ref(),
            Dist::Cosine,
            Some(12),
            params(),
            4,
            42,
            Verbosity::Quiet,
            dir.path(),
            StoreEncoding::Full,
        )
        .unwrap();

        let (knn, dists) = index
            .generate_knn(k, Some(12), Some(20), true, Verbosity::Quiet)
            .unwrap();
        assert_eq!(knn.len(), n);
        assert!(dists.is_some());
        for neigh in knn.iter() {
            assert_eq!(neigh.len(), k);
        }
    }

    #[test]
    fn test_query_batch_shape_and_recall() {
        // Batched recall should match the single-query path closely; it need not
        // be identical because the union scans extra cells.
        let n = 200;
        let dim = 128;
        let k = 10;
        let nlist = 16;
        let data = test_data(n, dim);
        let queries = test_data(7, dim); // a full batch of 4 plus 3
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::Cosine,
            Some(nlist),
            params(),
            4,
            42,
            Verbosity::Quiet,
        )
        .unwrap();

        let (batch_idx, batch_dist) = index
            .query_batch(
                queries.as_ref(),
                k,
                Some(nlist),
                false,
                None,
                true,
                Verbosity::Quiet,
            )
            .unwrap();
        let batch_dist = batch_dist.unwrap();

        assert_eq!(batch_idx.len(), 7);
        for i in 0..7 {
            assert_eq!(batch_idx[i].len(), k);
            for w in batch_dist[i].windows(2) {
                assert!(w[0] <= w[1]);
            }
            let exact: HashSet<usize> = brute_force(&data, &row(&queries, i), k, Dist::Cosine)
                .into_iter()
                .collect();
            let hits = batch_idx[i].iter().filter(|x| exact.contains(x)).count();
            assert!(hits as f32 / k as f32 > 0.8, "batch query {i} recall low");
        }
    }

    #[test]
    fn test_query_batch_rerank_without_store_errors() {
        let data = test_data(60, 64);
        let queries = test_data(4, 64);
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::Cosine,
            Some(8),
            params(),
            4,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let res = index.query_batch(
            queries.as_ref(),
            5,
            Some(8),
            true,
            Some(5),
            false,
            Verbosity::Quiet,
        );
        assert!(matches!(res, Err(AnnSearchErrors::VectorStoreNotAvailable)));
    }

    #[test]
    fn test_query_batch_dimension_mismatch() {
        let data = test_data(60, 64);
        let queries = test_data(4, 32);
        let index = IvfTurboQuant::build(
            data.as_ref(),
            Dist::Cosine,
            Some(8),
            params(),
            4,
            42,
            Verbosity::Quiet,
        )
        .unwrap();
        let res = index.query_batch(
            queries.as_ref(),
            5,
            Some(8),
            false,
            None,
            false,
            Verbosity::Quiet,
        );
        assert!(matches!(
            res,
            Err(AnnSearchErrors::DimensionMismatch {
                index_dim: 64,
                query_dim: 32
            })
        ));
    }

    #[test]
    fn test_ivf_tq_rejects_too_long_query() {
        for bits in [3, 4] {
            let index = IvfTurboQuant::build(
                test_data(200, 32).as_ref(),
                Dist::SquaredEuclidean,
                Some(8),
                params(),
                bits,
                42,
                Verbosity::Quiet,
            )
            .unwrap();
            assert!(matches!(
                index.query(&[0.5; 256], 5, None),
                Err(AnnSearchErrors::DimensionMismatch {
                    index_dim: 32,
                    query_dim: 256
                })
            ));
        }
    }
}
