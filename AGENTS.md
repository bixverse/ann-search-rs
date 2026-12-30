# Agent instructions

Read by Claude Code (via `CLAUDE.md`), Codex and other agents that honour
`AGENTS.md`. Humans are welcome too. One maintainer, Gregor, works on this
repo, and he often runs several agent sessions on it in parallel, so assume
another session may be changing things.

## Crates

`ann-search-rs`: approximate nearest-neighbour / vector-search algorithms in Rust, focused on high in-memory performance for single-cell and computational-biology workloads. A cargo workspace of library crates under `crates/`, one version for all (`[workspace.package]`), published together. Public API is a set of `build_*_index` / `query_*_index` / `query_*_self` free functions, one `api.rs` per family crate, that thinly wrap the per-algorithm structs. The meta crate `ann-search-rs` re-exports them all at its root and keeps the old module paths (`cpu`, `quantised`, `binary`, `gpu`, `mlx`, `utils`, `synthetic`).

Dependency order: `ann-search-simd` <- `ann-search-core` <- `ann-search-cpu` <- `ann-search-quantised`, `ann-search-gpu`, `ann-search-mlx` <- `ann-search-rs`. `ann-search-synthetic` stands alone. `ann-search-bench` (unpublished, not a default member) holds every example and bench driver.

## Commands

Feature-gated modules matter. Most work requires enabling the right flag.

Two rules that agents keep breaking:

- **Always pass `--lib --tests` to `cargo test`.** The examples live in
  `ann-search-bench`, which is not a default member, but `--lib --tests` also
  skips the doc tests of every crate. Build a named `--example` only when you
  need that binary. Cap parallel builds with `CARGO_BUILD_JOBS` when other
  sessions share the machine.
- **Never run a bare `cargo fmt`.** The repo is not fmt-clean, so it reformats
  files you never touched. Format only your own files:
  `rustfmt --edition 2021 <files>`.

```bash
# Default build & tests (every library crate; gpu and mlx members included)
cargo build --release
cargo test  --release --lib --tests

# Full test suite (root --features applies to every member that has the feature)
cargo test --release --lib --tests --features quantised,ndarray,serialise

# One crate on its own, at its own features (what CI runs, see test.yml)
cargo test --release --lib --tests -p ann-search-quantised --features serialise

# GPU integration tests (needs a working GPU + wgpu backend)
cargo test --release --lib --tests -p ann-search-gpu --features gpu-tests

# Single test
cargo test --release --lib -p ann-search-quantised -- ivf_pq::tests::name_of_test --exact --nocapture

# Gridsearch examples (one per algorithm; feature-gated ones need the flag)
# CPU:       annoy, balltree, hnsw, ivf, kd_forest, kmknn, lsh, nndescent, nsg,
#            pipnn, rnn_descent, soar, vamana
# quantised: bf16, sq8, pq, opq, soar_pq, soar_opq, hnsw_quantised, zoom_sq,
#            binary, rabitq, tq, rabitq_graphs, saq
#            (`binary` is a bench-crate alias for `quantised`)
# gpu:       gpu, cagra, nsg_gpu, clustered_nndescent (plus the
#            knn_comparison_gpu example)
# mlx:       mlx, cagra_mlx, clustered_nndescent_mlx
cargo run -p ann-search-bench --example gridsearch_hnsw   --release
cargo run -p ann-search-bench --example gridsearch_ivf    --release -- --n-samples 500000 --dim 128 --distance cosine
cargo run -p ann-search-bench --example gridsearch_pq     --release --features quantised
cargo run -p ann-search-bench --example gridsearch_gpu    --release --features gpu

# Bench and profiling drivers: crates/ann-search-bench/benches/{bench,profile}_*.rs.
# They are [[example]] targets, so run them with --example, not cargo bench.
cargo run -p ann-search-bench --example profile_hnsw       --release
cargo run -p ann-search-bench --example bench_pq_codebooks --release --features quantised

# CPU distance-kernel microbench. One forced SIMD level per run: the level is
# process-wide and resolved on first use, so it cannot be switched mid-run.
ANN_SEARCH_SIMD=scalar cargo run -p ann-search-bench --example bench_dist_kernels --release
ANN_SEARCH_SIMD=sse    cargo run -p ann-search-bench --example bench_dist_kernels --release
ANN_SEARCH_SIMD=avx2   cargo run -p ann-search-bench --example bench_dist_kernels --release

# GPU kernel microbenches (CubeCL Benchmark harness, not criterion)
cargo bench -p ann-search-bench --bench gpu_ivf_kernels        --features gpu
cargo bench -p ann-search-bench --bench gpu_exhaustive_kernels --features gpu
cargo bench -p ann-search-bench --bench gpu_nndescent_kernels  --features gpu

# Per-kernel GPU profile (no code changes needed; filter the WGSL dumps out)
CUBECL_DEBUG_OPTION=profile-medium CUBECL_DEBUG_LOG=stdout \
  cargo bench -p ann-search-bench --bench gpu_exhaustive_kernels --features gpu 2>&1 | grep -v wgsl

# Docs for the meta crate
cargo doc -p ann-search-rs --features quantised,mimalloc,ndarray,serialise --no-deps --open
```

The profiler emits one `| 15.675584ms | KernelName | WgpuRuntime |` line per launch;
aggregate by kernel name for an attribution breakdown. Other levels: `profile`,
`profile-full`, `debug`, `debug-full`. Note it inserts syncs, so it measures *isolated*
kernel cost, whereas deleting a kernel and re-timing measures a *pipelined* queue. The two
disagree, sometimes sharply. Use the profiler to attribute cost and ablation only to answer
"what is the ceiling if this disappears entirely". Profile before optimising: reasoning
about memory traffic on paper has a poor track record here.

Release profile in the root `Cargo.toml` sets `lto = true` and `codegen-units = 1`. Release builds are slow, but this is intentional. Do not weaken it for iteration without asking.

## Features

Features of the meta crate `ann-search-rs`. Each switches on a sub-crate or the matching feature underneath.

- `quantised`: the whole `ann-search-quantised` crate, BF16 / SQ8 / ZoomSQ8 / PQ / OPQ / SOAR plus the binary family (bitwise / RaBitQ / SAQ / TurboQuant / QG) and the optional on-disk vector store for re-ranking. There is no separate `binary` feature any more.
- `gpu`: `ann-search-gpu`, CubeCL + wgpu backend (Metal / Vulkan / DX12).
- `gpu-tests`: enables tests that require a real GPU. CI-only.
- `serialise`: save indices to disk and load them back (`IndexIo`, `save_index` / `load_index`). Each crate with serialisable types has its own `serialise` feature; core's brings `serde` and `bincode`. Covers the CPU, quantised and binary indices; GPU indices are not covered.
- `ndarray`: accept `ndarray` 2-D arrays as input alongside faer matrices (core feature). This makes `ndarray` a *public* dependency, which is why it is off by default: a downstream on a different major gets two incompatible `ArrayView2` types. The `(&[T], n, dim)` input works on any version without the feature.
- `mimalloc`: swaps in `mimalloc` as the global allocator (meta crate only).
- `accelerate` (default): routes dense GEMM through Apple Accelerate on macOS, no effect elsewhere (core feature).
- `mlx`: `ann-search-mlx`, experimental, Apple Silicon only. MLX backend via mlx-c, f32 only. The MLX crate's `build.rs` looks for `libmlxc.dylib`; without it the crate compiles empty and `MLX_AVAILABLE` is `false`. It reports `DEP_ANN_SEARCH_MLX_AVAILABLE`; the meta crate keeps `links = "mlxc"` and forwards it as `DEP_MLXC_AVAILABLE`, which downstream build scripts read.
- `synthetic`: `ann-search-synthetic`, dataset generators behind the gridsearch examples and benchmark tables.

`ann-search-simd` has `bf16` (pulls in `half`) and `serde`. Inside a family crate everything is always compiled; the only cfgs left are `serialise`, `ndarray`, `accelerate`, `gpu-tests`, core's `gpu` (the cubecl error variants) and `mlx_available`. Every crate must still compile with `--no-default-features` on its own, which CI checks per member.

## Architecture

### Layout

```
crates/
  ann-search-simd/        # SIMD distance kernels: SimdLevel dispatch, SimdDistance,
                          # VectorDistance, Dist, bf16 kernels, prefetch_read. wide + num-traits only
  ann-search-core/src/
    errors.rs             # single AnnSearchErrors enum, thiserror-backed
    prelude.rs            # shared re-exports (Dist, KMeansTrainingParams, KnnResult, ...)
    query.rs              # query_parallel* drivers, MAX_SAMPLES_* limits
    serialise.rs          # IndexIo trait, save_index / load_index, bundle header
    utils/                # dist (re-export of ann-search-simd), heaps, k-means and
                          # e-means, gemm, tree/graph/nndescent helpers, hnsw_graph,
                          # rp_forest, traits, input conversion (input.rs), striped
                          # locks (parallelism.rs), file staging
  ann-search-cpu/src/     # annoy, ball_tree, exhaustive, hnsw, ivf, kd_forest, kmknn,
                          # lsh, nndescent, nsg, pipnn, rnn_descent, soar, vamana,
                          # knn_partition (clustered NN-Descent host side); api.rs, prelude.rs
  ann-search-quantised/src/
                          # bf16/sq8/pq/opq x (exhaustive, ivf) + soar_pq, soar_opq,
                          # k_means, quantisers, pq_search (LUT kernels, VectorDistanceAdc);
                          # ZoomSQ8 (cell_scaled_quant, ivf_zoom_sq8, zoom_sq_codec);
                          # hnsw_quantised/ (HNSW over a GraphCodec: SQ8U, ZoomSQ8, RaBitQ, SAQ)
    binary/               # binary/rabitq/tq/saq x (exhaustive, ivf) + binariser, vec_store,
                          # turboquant/, saq/, rabitq/, qg (quantised graph)
  ann-search-gpu/src/     # exhaustive_gpu, ivf_gpu, nndescent_gpu, cagra_gpu_search,
                          # clustered_nndescent_gpu, forest_gpu, k_means_gpu, pipnn_gpu,
                          # dist_gpu, topk_gpu; staging plans in lib.rs
  ann-search-mlx/src/     # MLX backend: exhaustive, ivf, cagra, forest, nndescent,
                          # clustered_nndescent, k_means, pipnn; build.rs links mlx-c
  ann-search-synthetic/   # dataset generators
  ann-search-rs/          # meta crate: re-exports, combined prelude, serialise tests
  ann-search-bench/
    benches/              # gpu_*_kernels.rs: GPU kernel microbenches (CubeCL Benchmark trait);
                          # bench_*.rs / profile_*.rs: bench and profiling examples
    examples/             # gridsearch_*.rs, one per algorithm, share examples/commons/mod.rs;
                          # fill_benchmarks.sh (run from the repo root) writes docs/results/
                          # and renders docs/
docs/                     # benchmark result tables (markdown), templates/ they are rendered
                          # from, results/<kind>/<tag>.txt cached table per run
```

Saving is a *directory*, not a file: `index.bin` plus any aux files (currently only the binary indices' mmap store). Everything is written under a temporary name and renamed at the end with `index.bin` last, so `index.bin` is the commit point. `utils/staging.rs` owns that dance, and it exists partly because truncating a mapped file is a `SIGBUS` waiting to happen. Do not replace it with a plain `File::create`.

### Public API shape

Every index follows the same pattern in its crate's `api.rs`:

- `build_<name>_index(mat: impl AnnMatrix<T>, ..., dist_metric: &str, ..., verbosity) -> <Result<>>Index<T>`
- `query_<name>_index(query_mat, &index, k, ..., return_dist, verbosity) -> KnnOptionResult<T>` for cross-set queries.
- `query_<name>_self(&index, k, ..., return_dist, verbosity) -> KnnOptionResult<T>` for the full self-kNN graph. These use index-specific fast paths (IVF exploits Voronoi cells, HNSW walks the graph without re-entering).

NSG is the exception: it builds from an existing kNN graph, so alongside `build_nsg_index` (CPU kNN) and `build_nsg_index_gpu` (GPU kNN) there are `build_nsg_from_knn_index` and `build_nsg_from_gpu_knn` (the latter calls `KnnGraphGpu::build_nsg` in the GPU crate, so the CPU crate never sees a GPU type). The two matrix-in builders run the descent graph-only and move the vectors into the NSG.

`build_knn_graph_gpu` and `build_clustered_knn_graph_gpu` are also exceptions: they return a bare `KnnGraphGpu` handoff with no query functions, for feeding NSG or unpacking raw kNN. `build_knn_graph_mlx` and `build_clustered_knn_graph_mlx` do the same on MLX with `KnnGraphMlx`.

`build_knn_graph_nndescent` and `build_knn_graph_nndescent_gpu` are the matrix-in, graph-out paths: they return a flat `KnnGraph<T>` (`n * k` `u32` ids, optional distances, `KNN_GRAPH_EMPTY` padding) and keep nothing else.

`KnnOptionResult<T> = Result<(Vec<Vec<usize>>, Option<Vec<Vec<T>>>), AnnSearchErrors>`. Distances are optional so callers can skip storing them when they only need indices.

`dist_metric` is parsed from a string (`"euclidean"|"l2"`, `"cosine"`, `"manhattan"|"l1"`) via `parse_ann_dist`. Unknown strings print a warning and fall back to squared Euclidean rather than erroring. Preserve that behaviour unless changing it deliberately.

### Data & numeric traits

- Inputs go through the `AnnMatrix<T>` trait (`utils/input.rs`): rows = samples, cols = features, always. It is implemented for `MatRef`/`Mat`/`&Mat`, `FlattenData<T>` (identity), `(&[T], n, dim)`, and behind the `ndarray` feature `ArrayView2`/`Array2`/`&Array2`. Indices flatten to a row-major `Vec<T>` on construction and work on slices from there.
- `AnnSearchFloat` (in `utils/traits.rs`) is the shared trait bound: `Float + FromPrimitive + ToPrimitive + Send + Sync + Sum + SimdDistance + ComplexField`, **plus `Serialize + DeserializeOwned` when `serialise` is on**. There are two `#[cfg]`-gated definitions of the trait; edit both. `f32` and `f64` are unaffected either way, and both are supported end-to-end.
- BF16-specific ops go through the `Bf16Compatible` bound (`ann-search-simd`'s `bf16` feature).
- GPU indices also require `CubeclFloat` (re-exported from `cubecl-utils-rs`).

### Parallelism & SIMD

- Queries fan out over samples using the shared helpers in core's `query.rs`: `query_parallel`, `query_parallel_init` (per-thread scratch) and `query_parallel_with_flags` (tracks LSH miss rate). All drive `rayon::into_par_iter` and take the printed index name for the shared `QueryProgress`. New algorithms should reuse these rather than rolling their own par-iters.
- Distance calculations in `ann-search-simd` (re-exported as `utils::dist`) dispatch on a `OnceLock`-cached `SimdLevel`, probed once per process. The 128-bit arm and the whole aarch64 path use the `wide` crate (`f32x4`/`f64x2`); the 256- and 512-bit arms are hand-written `std::arch` intrinsics behind `#[target_feature(enable = "avx2,fma")]` / `"avx512f"`. **This split is not a style choice.** `wide` picks its vector width from `#[cfg(target_feature = "avx")]`, a compile-time cfg, so on a crate built for the x86-64 baseline its `f32x8` is a pair of `f32x4` and every operation is two SSE ops. A `wide`-based kernel therefore cannot be runtime-dispatched: it silently emits SSE2 no matter which arm selects it, and no test can see the difference because the answers are identical. New wide-vector kernels go in `std::arch`.
- `#[inline(always)]` and `#[target_feature]` cannot coexist (E0658), so the dispatched kernels are real calls. A helper carrying an identical `enable = "..."` string still inlines into them; one with fewer features does too. One with more does not, and rustc warns.
- Set `ANN_SEARCH_SIMD` to `scalar`, `sse`, `avx2` or `avx512` to force a level. It only ever downgrades, since naming a level the CPU lacks would run an illegal instruction. `cargo run --example bench_dist_kernels --release` prices the kernels at whichever level is forced; `.github/workflows/simd-check.yml` runs it at three levels on demand, and gates every SIMD PR on the x86_64 build actually emitting `ymm`, `zmm` and `vfmadd`.
- Prefetching helper `utils::prefetch_read` inlines `_mm_prefetch` on x86_64 and `prfm pldl1keep` inline-asm on aarch64. Anywhere you're chasing an indirection in a hot loop, keep the prefetch pattern.

### k-means and batched queries

- Every IVF-family index trains with `KMeansTrainingParams` (CPU, MLX) or `KMeansGpuParams` (wgpu), whose `algorithm` is `KMeansAlgorithm::EMeans(EMeansParams)` by default; `Lloyd` is opt-in, and `iters` and balancing only apply to it. Both seed through `init`: k-means|| up to 200 centroids, random rows above. e-means revival only resets starved clusters, so it cannot repair a bad seed (one centroid across two blobs, two centroids in one).
- `query_batch` on CPU IVF, IVF-ZoomSQ8, kMkNN and all six PQ/OPQ indices (exhaustive, IVF, SOAR) takes a cell-grouped or tiled batched path from a minimum query count up and falls back to per-query search below it. IVF-ZoomSQ8 widens each i8 code tile to `T` and scores residual queries with the same f32 GEMM; its self-kNN always takes the batched path.
- The GEMM output rows of the IVF, IVF-ZoomSQ8 and kMkNN batched paths go through `push_l2_from_dots` / `push_cosine_from_dots` in `utils/heap_structs.rs`. They test eight scores at a time against the heap threshold so the miss path vectorises, and are `#[inline(never)]` on purpose: inlined into the batched-search closure the loop compiled scalar. New batched paths should use them rather than a per-element `if dist < heap.threshold()` loop.
- IVF and SOAR PQ/OPQ precompute a per-cell lookup-table term, `nlist * m * 256 * sizeof(T)` bytes, skipped above 256 MiB. It is rebuilt on load and not serialised.

### Validation harness

`utils::KnnValidation` is a trait for computing `Recall@k` against ground truth by running a small exhaustive search internally. Indices implement it, and the gridsearch examples rely on it. When adding a new index, wire it up too.

### GPU / CubeCL specifics (`ann-search-gpu`)

- Everything runs on CubeCL with the wgpu backend, so kernels are cross-platform (Metal/Vulkan/DX12). There is no CPU runtime: cubecl-cpu caps cubes at `available_parallelism` units, and every kernel here launches 32- or 128-wide cubes, so they fail silently there.
- **Tensors, device limits and dispatch geometry live in `cubecl-utils-rs`** (pinned to `0.2.0`), not here. Its prelude is the whole surface: `GpuTensor`, `GpuLimits`, `grid_2d`, `grid_2d_limited`, `checked_cube_count`, `fits_shared_memory`, `fits_binding`, `resolve_workgroup_size`, `resident_workgroups`, `plane_uniform`, `plane_partitions`, `pad_vectors`, `padded_dim`, `LINE_SIZE`, `CubeclFloat`, `CubeclUtilsErrors`. `bixverse-rs` and `manifolds-rs` consume the same crate. Changes to those primitives belong upstream there, not in a local copy here.
- What stays in `lib.rs` are the staging plans, which model *this crate's* kernel footprints: `pick_wg_y`, `tile_fits`, `mega_smem_bytes`, `plan_local_join_staging`, `plan_beam_search_staging`, `plan_exhaustive_staging`, `plan_flash_topk`, `plan_db_chunk`, plus `QUERY_CHUNK_SIZE`, `DB_CHUNK_SIZE`, `WORKGROUP_SIZE_X`, `WORKGROUP_128`, `TILE_D`, `TILE_Q`. `WORKGROUP_128` is the wide cube the k-means kernels want (one thread per point over the whole dataset); everything else runs one cube per query or per node at `WORKGROUP_SIZE_X`.
- `topk_gpu.rs` carries its own footprint function, `radix_select_smem_bytes`, next to the kernels it sizes. The exhaustive and IVF paths dispatch to radix select via `radix_select_usable`, and the exhaustive path additionally gates on `RADIX_SELECT_MIN_K`; both fall back to the insertion-sort reducers in `dist_gpu.rs` (`extract_topk`, `reduce_ivf_topk`) otherwise.
- The exhaustive path runs `flash_topk`, which fuses distance and top-k and writes no distance matrix, for short rows and small `k` (`FLASH_MAX_LINES`, `FLASH_MAX_K`). Outside that range it is slower than the two-kernel path, so retune the gates over a grid of dims and `k`, not on one dataset.
- The IVF query (wgpu and MLX) runs a filtered scan where enough queries share a cell, and a plain scan otherwise. In the filtered scan each query is seeded with exact distances to its nearest cell (its first `SEED_ROWS` rows on wgpu), the scan of the other probed cells only writes candidates below that threshold, and one top-k runs over the survivors. Queries whose survivors overflow their row rerun with a larger one, so results stay exact over the probed cells. The gate is query tasks per cell, `n_queries * nprobe / nlist`, not `nprobe`: on wgpu `plan_filtered` wants `FILTER_MIN_TASKS_PER_CELL`, or `FILTER_MIN_ROWS` rows scanned per query, and also checks the device limits. On MLX `IvfScanMlx::Auto`, the default, wants tasks per cell times `k` to reach `FILTER_MIN_TASK_SLOTS` for `ClusterFiltered` and runs `ClusterMajor` below it. Retune either gate over a grid that varies the query batch size and `k`, not only `nprobe`.
- **Every device-limit decision is a pure function of `GpuLimits`.** Read the limits once per entry point with `GpuLimits::from_client(&client)` and pass them down; do not reach for `client.properties()` deeper in. That is what makes the smaller-device behaviour testable here, and every staging plan has host-only tests at synthetic budgets (16 KiB, 32 KiB, 48 KiB, 64 KiB against 4- and 8-byte elements).
- `pick_wg_y(dim_padded, elem_bytes, &limits)` starts from a table tuned for 32 KiB and `f32` and **shrinks** until the staging fits the device. It never grows: the Apple result is a regression-tested invariant (`test_pick_wg_y_apple_table_is_unchanged`). If you retune the table, that test is the thing that has to change deliberately.
- When touching kernels, be aware of the Metal/wgpu quirk fixed in `fb03735` and the IVF reducer variant in `3c657ee`. Divergence between Metal and other backends is real and needs cross-backend testing. The four distilled codegen rules (no `if` expressions for value selection, bit arithmetic over comparisons, `usize` counters plus `u32` sentinels in reducers, `Shared::new_slice` at kernel scope) are documented in the module header of `crates/ann-search-gpu/src/nndescent_gpu.rs`.
- Every launch in the crate is `launch_unchecked`. A dispatch that busts a device limit does no work, returns zeros and reports **no error** (the panic happens on a cubecl background thread). Benches must checksum their output before reporting a timing; an implausible speedup is the signature of a kernel that did nothing.
- Any new `Shared::new_slice` whose size depends on `k`, a graph degree or `dim` needs a plan function with a host-only test, not a constant. Any new grid dimension proportional to `n`, `nnz` or a cluster size goes through `grid_2d`, or through `checked_cube_count` when there is no free axis to flatten into.
- `k_means_gpu.rs` holds the device-resident k-means: e-means (the default, `KMeansAlgorithm::EMeans`, shared with CPU and MLX) and Lloyd's loop (30 fixed iterations by default; FlashAssign, privatised counting-sort CSR, segmented centroid reduction, optional RAFT-style size balancing, Lloyd only). It is what `ivf_gpu.rs` trains *and* assigns with, and what the clustered NN-Descent partitions with. Its `KMeansGpuParams` is a separate struct from the CPU `KMeansTrainingParams`; the CSR rebuild is all `Atomic::fetch_add`, so on a runtime without u32 atomics the whole thing falls back to the CPU k-means rather than silently returning empty clusters.
- `nndescent_core` sizes the `[n, slots]` proposal buffers with `plan_proposals`, a pure function of `GpuLimits`, so that one plane fits one binding. Slots go first, from `MAX_PROPOSALS` down to `MIN_PROPOSALS`, then the iteration splits into passes: pass `p` keeps only proposals whose receiver is `p` mod `passes`, in a `[ceil(n / passes), slots]` buffer, and merges before the next. Every node gets the same proposals as in one pass; the cost is one extra local join per pass. Later passes read a per-iteration snapshot of `graph_idx` and only pass 0 clears the is-new flags, otherwise each pass would join a different graph. Going below `MIN_PROPOSALS` or merging between sender blocks instead both cost recall (measured).
- The forest init (`forest_gpu.rs`, `forest_mlx.rs`) partitions the next batch of trees on the host while the device joins the leaves of the current one. On wgpu the readback has to be requested before the leaf join launches: `read_async` queues the copy when it is called, not when it is awaited, so requesting it later loses the overlap.
- `clustered_nndescent_gpu.rs` is the batched NN-Descent path for datasets too large for one build, and `clustered_nndescent_mlx.rs` in the MLX crate its twin. Both share the host side in `ann-search-cpu/src/knn_partition.rs`: k-means (e-means by default) on a subsample, `split_oversized_clusters` breaks any cluster over the cap up with a sub-k-means on its members, every point joins its nearest cluster and, while that cluster has room, its second (`capped_memberships`, smallest margin first; plain top-2 overlap puts nearly every point into the most central cluster), then NN-Descent runs per cluster and `merge_cluster_into_global` folds the subgraphs together on the host. `plan_cluster_count` (wgpu) and `plan_cluster_count_mlx` are pure functions of the device limits with host-only tests, like the other staging plans. wgpu clusters once the vectors, one graph plane or the proposals at `MAX_PROPOSAL_PASSES` no longer fit one binding with headroom (`CLUSTER_BUDGET_FRACTION`). MLX has the same check on its largest buffer, but that buffer is so large that memory runs out first, so it also clusters once `build_memory_bytes_mlx` exceeds a share of the recommended working set. That estimate is a worst case on purpose: MLX's footprint varies between identical runs, depending on when freed buffers are released. Once clustering, the mean cluster stays under `MAX_MEAN_CLUSTER_SIZE` on both. The cap and the split target derive from the cluster count, so a caller-supplied `n_clusters` is the caller's guarantee that the clusters fit; only the planner's count is sized from the device. `C = 1` dispatches straight to `build_knn_graph_gpu` / `build_knn_graph_mlx`, since the overlap is pure cost when the dataset already fits.
- `WORKGROUP_SIZE_X` is 32, which matches Apple Silicon's plane size by coincidence rather than by design: only the CAGRA beam search (`cagra_beam_search_plane`) uses plane primitives, every other cross-thread reduction goes through `sync_cube()` plus shared memory. Gate any new one on `plane_uniform(wg_size, &limits)` from `cubecl-utils-rs`, as `plane_search_available` does, and keep a kernel without them as the fallback arm, because a workgroup straddling two planes gives silently wrong answers.

### Errors

Single `AnnSearchErrors` enum in `ann-search-core/src/errors.rs`, `thiserror`-derived and `#[non_exhaustive]`, so downstream matches need a `_` arm. Variants are not gated by family; only `cubecl_utils_rs::CubeclUtilsErrors` and `cubecl::server::ServerError` arrive through `#[from]` under core's `gpu` feature, which `ann-search-gpu` switches on. When adding a new failure mode, add a variant there rather than reaching for `anyhow` or `panic!`. The `0.4.2` bump was about replacing panics with typed errors, so keep that direction.

## Conventions & gotchas

- British English throughout (`quantised`, `binarised`, `neighbours`, `optimised`). Match it in new code, docs, and comments.
- `#![warn(missing_docs)]` is on at the crate root. Every `pub` item needs a doc comment. The existing style uses `### Params` / `### Returns` / `### Note` markdown sections.
- Printing goes through `utils/verbosity.rs`: `BuildLog` for the `Building <name> ...` / `... built <name> in` pair, `QueryProgress` for `Querying <name> ...`, the 100k progress lines and the end line. Stage lines are `Detailed`, one leading space and timed (`" Trained k-means (...) in {:.2?}"`); per-iteration lines get two spaces. A sub-component a parent calls (k-means in IVF, NN-Descent in NSG, Vamana in QG) gets `Verbosity::Quiet` and the parent prints one timed stage line, so indentation never depends on nesting. Stage helpers without start/end lines of their own (`nndescent_core`, the HNSW graph builder, PQ training, forest init) take the parent's verbosity. Counts use `separate_with_underscores()`, durations `{:.2?}`. Warnings (`[WARNING] ...`) print at every level.
- The `#![allow(clippy::needless_range_loop)]` at the crate root is deliberate. Indexed loops are what you want in numeric kernels here, so don't rewrite them to iterators to appease clippy.
- Matrix inputs are always `data: impl AnnMatrix<T>`, never a named `<T, M>` parameter. Partial turbofish does not exist for functions, so a named `M` breaks every turbofished call site (`build_clustered_knn_graph_gpu::<f32>`, the four `k_means_clusters_gpu::<f32>` in `k_means_gpu.rs`) with E0107. Argument-position `impl Trait` does not count towards the explicit generic argument list, so it keeps them all compiling.
- The `api.rs` shims must **flatten**, not forward: `Index::build(mat.into_row_major(), ...)`. `FlattenData<T>` implements `AnnMatrix` by identity, so this collapses the index constructors to one instantiation. Forwarding the input type instead re-monomorphises every constructor body per input type, and rustc does not run LLVM's `MergeFunctions` to dedupe them.
- The trait method is `into_row_major`, not `into_flat`. `ndarray` has an inherent `into_flat` on `ArrayBase` and inherent methods beat trait methods, so `arr.into_flat()` would silently resolve to ndarray's and hand back a 1-D array.
- CubeCL version is pinned to `0.11.0`. There is a commented-out git-dep block in `Cargo.toml` for when the main branch is needed. `0.11` dropped the runtime generic: `GpuTensor<T>`, `cubecl::client::Client` and a type-erased `cubecl::Device` (callers pass `WgpuDevice::default().into()`). Its compiler rejects a typed `let mut x: u32` in `#[cube]` code (write `0u32`) and comptime `as` casts inside a `&&`/`||` loop condition (hoist to a local).
- `autobenches = false`: every target in `benches/` is declared in `Cargo.toml`. GPU kernel microbenches are `[[bench]]` with `harness = false` (CubeCL `Benchmark` trait, not criterion). Bench and profiling binaries that parse CLI args are `[[example]]` with `path = "benches/..."`, because `cargo bench` appends `--bench`, which clap rejects.
- Documentation-of-record for results lives in `docs/benchmarks_*.md`. `CHANGELOG.md` at the repo root tracks release-note-style changes.
- The benchmark docs are generated, never hand-edited. `examples/fill_benchmarks.sh --kind <kind>` writes each table to `docs/results/<kind>/<tag>.txt` (tag `:` becomes `.`), stamped with version, commit and date, then rebuilds `docs/benchmarks_<kind>.md` from the template plus every cached table. `--only <glob>` reruns just the matching tags (`kmknn`, `'kmknn:*:cell:*'`), `--render-only` rebuilds after a template edit without running anything, `--dry-run` lists what would run. A failed run keeps the old cached table. Tables in one doc can therefore come from different commits; the per-table stamp says which.

## What's tracked outside this file

- Full user-facing docs & feature matrix: `README.md`.
- Change history: `CHANGELOG.md`.
- Benchmark tables per feature: `docs/benchmarks_standard.md`, `benchmarks_gpu.md`, `benchmarks_quantised.md`, `benchmarks_binary.md`.

## Python package

`python/` is its own cargo workspace root, so a root `cargo` command never compiles pyo3.

- `python/src/`: the PyO3 crate `ann-search-py`, lib `_ann_search`, roughly one file per index.
- `python/ann_search/`: the Python package (`ann-search` on PyPI). Index classes on top of `BaseAnnIndex` in `_base.py`, split into `indices.py`, `quantised.py`, `gpu.py` and `mlx.py`; `knn_graph.py`, `datasets.py`, input validation in `_validate.py`, `_ann_search.pyi` stubs.
- `python/tests/`: pytest suite. `python/docs/` is the mkdocs site.
- Versioned independently of the core crate. Changelog in `python/CHANGELOG.md`.
- The core is built with `accelerate`, `quantised`, `serialise` and `synthetic`. The default feature is `gpu`; `mlx` is optional and needs mlx-c at build time. CI also runs a `--no-default-features` lane.
- Python 3.10 or newer. Runtime dependencies are numpy and beartype; `scipy` is the optional `sparse` extra, for sparse kNN graph output only.

```sh
cd python
uv sync                                    # environment, dev group included
uv run maturin develop --release           # build the extension into the venv
uv run maturin develop --release --features mlx   # Apple Silicon, MLX
uv run pytest
uv run ruff check . && uv run ruff format --check .
uv run ty check
```

## Style guides

Read the matching guide before writing or reviewing code:

- Rust: [.claude/skills/rust-style/SKILL.md](.claude/skills/rust-style/SKILL.md)
- Python: [.claude/skills/python-style/SKILL.md](.claude/skills/python-style/SKILL.md)

Heavy work goes to Rust. Python validates inputs, calls into Rust and hands back numpy arrays. No numerics in Python.

## How to write code here

### Decision ladder

Before writing anything, walk down this list and stop at the first yes:

1. Does this need to exist? No: skip it (YAGNI).
2. Does the stdlib do it? Use it.
3. Does a native platform feature do it? Use it.
4. Does an installed dependency (or the upstream crates `cubecl-utils-rs`) do it? Use it.
5. Is it one line? Write one line.
6. Only then: the minimum that works.

### Rules

- KISS. No needless abstraction, no helpers that wrap one call, no being clever for its own sake.
- No Java. No trait or class hierarchies for their own sake, no `*Manager`, `*Factory`, `*Service`, no builder for a struct with three fields. Plain functions and flat data first; a trait earns its place when there are two real implementations.
- Write only the code the task asks for. No speculative options, scaffolding or tests nobody asked for. Doc comments are not optional, see the style guides.
- Validate inputs once, at the boundary. Do not check the same thing in both Python and Rust.
- Comments are rare: gotchas, invariants, non-obvious decisions. Never narrate the code, never leave tombstones for removed code. Delete dead code outright.
- If a docstring and the function body disagree, the body wins: fix the docstring.
- Do not guess APIs or signatures. Read the source, including the upstream crates `cubecl-utils-rs` in `~/.cargo/registry`, or ask. If a file is truncated or the task is unclear, ask.
- `pub` Rust items and public Python names may be used by other packages (`manifolds-rs`, `bonsai-rs`, `cnv-sc-rs`, the Python package). Ask before removing them.
- Do not touch `README.md`, `CHANGELOG.md` or `NEWS.md` unless asked. If a change alters behaviour, API or performance, say which docs are now out of date.
- Measure before claiming. Nothing is faster, fixed or working until a number or a passing test says so. Do not name a bottleneck before the stages are timed. Reference values from R or Python come from running them, never from memory.
- British English everywhere: `normalise`, `behaviour`, `serialise`.
- No emojis. No em dashes as punctuation.

## Working together

- One branch (or worktree) per task. Never push to `main`, never merge, never publish or bump versions unless asked. Gregor reviews and merges.
- Commit once the change builds and its tests pass. One-line messages, no body: `feat: ...`, `fix: ...`, `refactor: ...`, `docs: ...`, `test: ...`, `bench: ...`.
- Before planning, before each commit and before handing back, check `main` for drift (`git log --oneline HEAD..main`) and rebase if it moved. On conflicts, stop and ask.
- Benchmarks only count on a quiet machine. Announce a timing run to the other sessions on the machine, run nothing heavy during someone else's run, and mark numbers from an overlapping run as suspect.
