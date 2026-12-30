## Self-kNN on single-cell PCA

What this crate was written for: you have a PCA embedding of a few million
cells and need its kNN graph for clustering, UMAP and friends, as fast as
possible. So the clock covers the whole job, build plus every cell queried
against all cells, and the question is how long it takes to reach a given
recall.

Run via the Python bindings (from `benchmarks/`):

```bash
uv run selfknn.py run --threads 10
uv run selfknn.py summarise
```

### Data

The first 32 principal components of one plate of Tahoe-100M: 2,857,393
cells, Euclidean. Real data, so the cluster structure and density variation are
what a pipeline actually sees, not a synthetic stand-in.

The file `tahoe-pca-32-euclidean.hdf5` (349 MB) carries the PCs as `train`,
plus exact ground truth for 10,000 randomly drawn cells (`test_ids`): their
100 nearest neighbours by squared Euclidean distance against all cells, self
included, computed in float64. `selfknn.py` downloads it on first use.

### Setup

- **k = 15**, the usual single-cell default. Recall@15 is the overlap of
  neighbour ids on the 10,000 ground-truth rows of the self-kNN graph, self
  included.
- **NN-Descent** rows are the graph the build converged on, read back without
  a search pass (`extract_knn`), at graph degree 15 and 30. That is the
  single-cell path. pynndescent runs exactly as `sc.pp.neighbors` drives it by
  default (UMAP's settings: degree 16 counting self, `n_trees = min(64, 5 +
  round(sqrt(n) / 20))`, `n_iters = round(log2(n))`), reading its build graph
  the same way, plus the same at degree 30. ann-search's CPU NN-Descent runs
  its defaults, which use the same tree count (64 at this n) and seed the graph
  by joining every leaf, as pynndescent does.
- **HNSW** at M = 16 and ef_construction = 100 (ann-search, hnswlib), self-query
  swept over `ef_search` 16 to 128.
- **PiPNN** at its defaults (R = 32, `leaf_k` = 3), self-query swept over
  `ef_search` 16 to 128. The wgpu and MLX rows build the same graph on the CPU
  and run the CAGRA beam search on the device, swept over `beam_width` 16 to
  128 with `max_beam_iters` at 3x the width.
- **IVF** at `nlist = sqrt(n)` (ann-search CPU, wgpu and MLX, faiss
  `IndexIVFFlat`), self-query swept over `nprobe` 4 to 32.
- **ZoomSQ8** (experimental, one byte per dimension): IVF-ZoomSQ8 at the IVF
  settings, and HNSW-ZoomSQ8 at the HNSW settings with its codes on
  `nlist = sqrt(n)` cells, once on the float query and once on the query
  rounded to `i16` (`zoom_sq8_i16`). Its distances are the codec's estimate,
  but recall is still scored against the exact ground truth.
- **Exact** is the MLX exhaustive index, as the floor every approximate method
  has to beat on time.
- **Timing:** one untimed warm-up on 5,000 random points per method (imports,
  numba JIT, kernel compilation), then a single timed build and a single timed
  self-query per sweep point. Each method runs in its own process. *Peak* is
  the process's peak memory above the baseline taken after the data loaded.

### Results

The fastest build plus self-kNN, in seconds, at which each method reaches the
recall target. `n/a` means no point on its sweep got there.

![](figures/single_cell_self_knn.png)

One panel per index family. Colour and marker are the backend (CPU, wgpu, MLX,
grey for the other libraries), line style the variant within a panel. The MLX
exhaustive floor is off this scale; it is in the table.

| Method | Library | Peak (MiB) | Total (s) @ 0.90 | Total (s) @ 0.95 | Total (s) @ 0.99 |
|---|---|---:|---:|---:|---:|
| ivf | **ann_search_mlx** | 3,635 | 3.3 | 4.3 | 4.3 |
| ivf | **ann_search_gpu** | 3,389 | 3.6 | 4.8 | 4.8 |
| nndescent_graph | **ann_search_gpu** | 14,925 | 6.0 | 6.0 | 14.8 |
| ivf_zoom_sq8 | **ann_search** | 1,330 | 6.0 | 7.3 | n/a |
| nndescent_graph | **ann_search_mlx** | 10,920 | 6.0 | 6.0 | 11.6 |
| nndescent | **ann_search_gpu** | 15,031 | 6.3 | 6.3 | 16.1 |
| nndescent | **ann_search_mlx** | 11,049 | 6.3 | 6.3 | 12.8 |
| ivf | **ann_search** | 2,226 | 9.2 | 11.1 | 11.1 |
| pipnn | **ann_search_mlx** | 5,508 | 10.6 | 11.0 | 11.9 |
| pipnn | **ann_search_gpu** | 7,842 | 10.7 | 10.8 | 11.8 |
| pipnn | **ann_search** | 2,769 | 12.9 | 14.8 | 18.9 |
| nndescent_graph | **ann_search** | 4,627 | 15.2 | 15.2 | 15.2 |
| nndescent | **ann_search** | 8,508 | 17.2 | 17.2 | 17.2 |
| nndescent | pynndescent | 7,235 | 22.2 | 22.2 | 30.2 |
| hnsw_zoom_sq8_i16 | **ann_search** | 1,746 | 38.8 | 47.8 | n/a |
| hnsw | **ann_search** | 1,883 | 39.1 | 44.0 | 70.3 |
| ivf | faiss | 3,153 | 39.8 | 58.5 | 100.4 |
| hnsw_zoom_sq8 | **ann_search** | 1,737 | 40.2 | 51.4 | n/a |
| hnsw | hnswlib | 2,276 | 54.0 | 60.7 | 95.4 |
| exhaustive | **ann_search_mlx** | 6,575 | 265.5 | 265.5 | 265.5 |
| ivf_sq8 | **ann_search** | 1,344 | n/a | n/a | n/a |
| hnsw_sq8u | **ann_search** | 1,616 | n/a | n/a | n/a |

### Caveats

- `ann_search_gpu` and `ann_search_mlx` run on the M1 Max's integrated GPU.
  Memory is unified, so their peak includes the device buffers.
- One timed run per point. Read small gaps as ties.

---

### Runtime info

*ann-search-rs 0.16.0 (commit v0.15.1-43-g505a88c), run on 2026-12-30 on Apple M1 Max. Compared against annoy 1.17.3, faiss-cpu 1.16.1, hnswlib 0.8.0, pynndescent 0.8.2, usearch 2.26.6.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
