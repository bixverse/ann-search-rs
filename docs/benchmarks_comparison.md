## Comparison against other libraries

How does ann-search stack up against what people reach for in Python? We run
the [ann-benchmarks](https://ann-benchmarks.com) protocol on three of its
datasets and compare every library at **equal recall**, not at equal settings.
Two libraries with the same `ef_search` land at different recall, so "faster at
the same parameters" says little. Each library builds once, its search knob is
swept, and the tables give the best queries per second (QPS) it reaches at
recall@10 of 0.90, 0.95 and 0.99. GloVe is hard enough that most indices
never reach 0.95 there, so its targets are 0.70, 0.80 and 0.90.

Run via the Python bindings (from `benchmarks/`):

```bash
uv run bench.py run --dataset fashion-mnist-784-euclidean --threads 10
uv run bench.py run --dataset fashion-mnist-784-euclidean --threads 1
uv run bench.py run --dataset sift-128-euclidean --threads 10
uv run bench.py run --dataset glove-100-angular --threads 10
uv run bench.py summarise
```

### Setup

- **Datasets:** Fashion-MNIST (60,000 x 784, Euclidean), SIFT (1,000,000 x
  128, Euclidean) and GloVe (1,183,514 x 100, cosine). 10,000 held-out queries
  each, k = 10, ground truth from the HDF5 files. Recall is the overlap of
  neighbour ids.
- **Matched builds:** HNSW at M = 16 and ef_construction = 200 (ann-search,
  hnswlib, faiss `IndexHNSWFlat`, usearch at `f32`); the same graph on uniform
  8-bit codes (ann-search `HnswSq8uIndex`, faiss `IndexHNSWSQ` with
  `QT_8bit_uniform`, glass HNSW at `R = 32`, `L = 200` with `SQ8U` and no
  refine step), all building on the codes. glass has no macOS wheel, so it is
  built from source (commit `d2296ec`) with `benchmarks/glass_macos.py` and runs its NEON
  kernels, not the AVX-512 ones it is tuned for; Annoy at 50 trees (ann-search, annoy);
  NN-Descent graphs of degree 30 (ann-search, pynndescent); IVF at
  `nlist = sqrt(n)` (ann-search, faiss `IndexIVFFlat`), each with its own
  default training: e-means here, 10 k-means iterations in faiss; exact search as the baseline (ann-search, faiss `IndexFlat`); PiPNN at
  its defaults (R = 32, `leaf_k` = 3), ann-search only, built on the CPU for
  all three backends.
- **Swept at query time:** `ef_search` 10 to 640 (NN-Descent to 2,560);
  Annoy `search_k` 500 to 250,000; `nprobe` 2 to 128; pynndescent `epsilon`
  0 to 0.5; CAGRA and the device PiPNN `beam_width` 16 to 256, with
  `max_beam_iters` at 3x the width.
- **Timing:** one build, then per sweep point an untimed 100-query warm-up and
  the median of three timed calls over all 10,000 queries. pynndescent's
  `prepare()` counts towards its build, and its numba JIT is warmed beforehand.
  Its batch queries run in parallel (`parallel_batch_queries`, off by default)
  whenever more than one thread is allowed.
- **Memory:** every library and method runs in its own process, measured as
  the kernel's `phys_footprint` (what Activity Monitor shows; RSS on Linux).
  *Build peak* is the peak above the baseline before the training data was
  loaded, so it includes the input data. *Index* is what stays once the
  caller's copy of the data is freed and one 100-query batch has run, so
  buffers an index allocates on first use count too: an index that copies the
  vectors and one that keeps a reference both count them once. Freed memory the allocator
  holds on to still counts, as it does for any process that built the index.
- **Threads:** pinned through each library's own argument plus
  `OMP_NUM_THREADS`, `NUMBA_NUM_THREADS` and friends. annoy's Python API
  queries one vector at a time, so its multi-threaded rows split the queries
  over a thread pool.

### Caveats

- The bindings build with the `accelerate` feature, so on macOS exact search
  runs through Apple Accelerate. The other docs here run on faer.
- `ann_search_gpu` rows are the wgpu indices (exhaustive, IVF, CAGRA, PiPNN) on the
  M1 Max's integrated GPU. Not apples to apples: they sit next to CPU
  libraries because wgpu runs on Metal, Vulkan and DX12, so no NVIDIA card is
  needed. In the 1-thread run the limit only applies to their CPU work. Memory is unified here, so their footprint includes the device
  buffers.
- `ann_search_mlx` rows are the same four indices on the experimental MLX
  backend, which drives Metal directly. Apple Silicon only, and the binding has
  to be built with the `mlx` feature and mlx-c installed (`brew install
  mlx-c`); without it those entries fail to build. Same thread and memory
  caveats as the wgpu rows.
- Builds are a single run each. Read small gaps as ties.
- "Best QPS at or above a target" depends on where the sweep grid steps fall.
  A library whose grid point lands at 0.909 counts at 0.90; one that lands at
  0.896 has to take the next, much slower, point. The figures show the whole
  curve; check them before quoting a ratio from the tables.
- Fashion-MNIST and SIFT hold integers from 0 to 255, so uniform 8-bit codes
  are close to lossless on them and the SQ8 rows look better than they will on
  real embeddings. GloVe is the honest test.

## Table of Contents

- [Fashion-MNIST, 10 threads](#fashion-mnist-10-threads)
- [Fashion-MNIST, 1 thread](#fashion-mnist-1-thread)
- [SIFT, 10 threads](#sift-10-threads)
- [GloVe, 10 threads](#glove-10-threads)

### Fashion-MNIST, 10 threads

![](figures/comparison_fashion-mnist-784-euclidean_t10.png)

| Method | Library | Build (s) | Build peak (MiB) | Index (MiB) | QPS @ 0.90 | QPS @ 0.95 | QPS @ 0.99 |
|---|---|---:|---:|---:|---:|---:|---:|
| annoy | **ann_search** | 1.6 | 941 | 941 | 23,175 | 23,175 | 11,009 |
| annoy | annoy | 4.5 | 432 | 432 | 10,464 | 6,459 | 3,659 |
| cagra | **ann_search_gpu** | 6.6 | 1,587 | 1,483 | 193,187 | 193,187 | 151,559 |
| cagra | **ann_search_mlx** | 5.1 | 747 | 723 | 187,093 | 187,093 | 187,093 |
| exhaustive | **ann_search_mlx** | 0.0 | 584 | 601 | 69,778 | 69,778 | 69,778 |
| exhaustive | **ann_search** | 0.0 | 404 | 404 | 17,552 | 17,552 | 17,552 |
| exhaustive | **ann_search_gpu** | 0.0 | 404 | 1,128 | 14,403 | 14,403 | 14,403 |
| exhaustive | faiss | 0.0 | 359 | 377 | 10,101 | 10,101 | 10,101 |
| hnsw | glass_sq8 | 3.0 | 246 | 246 | 513,660 | 355,306 | 134,636 |
| hnsw | **ann_search_sq8** | 0.9 | 421 | 421 | 484,732 | 379,140 | 240,394 |
| hnsw | faiss_sq8 | 2.9 | 233 | 233 | 199,287 | 135,068 | n/a |
| hnsw | faiss | 4.0 | 368 | 368 | 120,219 | 79,255 | 49,579 |
| hnsw | **ann_search** | 3.6 | 413 | 413 | 109,456 | 71,606 | 46,786 |
| hnsw | usearch | 6.6 | 374 | 374 | 56,933 | 39,875 | 26,483 |
| hnsw | hnswlib | 8.2 | 373 | 372 | 46,943 | 34,117 | 22,824 |
| ivf | **ann_search_mlx** | 0.2 | 1,294 | 939 | 414,685 | 414,685 | 262,711 |
| ivf | **ann_search_gpu** | 0.4 | 1,680 | 1,502 | 274,506 | 274,506 | 195,376 |
| ivf | **ann_search** | 0.2 | 617 | 617 | 162,390 | 162,390 | 131,022 |
| ivf | faiss | 0.4 | 428 | 428 | 36,871 | 19,127 | 19,127 |
| nndescent | pynndescent | 1.4 | 799 | 799 | 157,861 | 110,116 | 89,514 |
| nndescent | **ann_search** | 2.1 | 857 | 442 | 98,778 | 98,778 | 64,198 |
| pipnn | **ann_search_mlx** | 0.5 | 803 | 884 | 166,486 | 166,486 | 135,882 |
| pipnn | **ann_search_gpu** | 0.5 | 1,146 | 1,696 | 141,180 | 141,180 | 122,602 |
| pipnn | **ann_search** | 0.5 | 608 | 608 | 91,030 | 66,179 | 44,677 |

### Fashion-MNIST, 1 thread

The ann-benchmarks convention.

![](figures/comparison_fashion-mnist-784-euclidean_t1.png)

| Method | Library | Build (s) | Build peak (MiB) | Index (MiB) | QPS @ 0.90 | QPS @ 0.95 | QPS @ 0.99 |
|---|---|---:|---:|---:|---:|---:|---:|
| annoy | **ann_search** | 5.7 | 929 | 929 | 4,559 | 4,559 | 2,238 |
| annoy | annoy | 17.6 | 409 | 409 | 1,451 | 795 | 436 |
| cagra | **ann_search_mlx** | 4.9 | 792 | 720 | 253,351 | 253,351 | 253,351 |
| cagra | **ann_search_gpu** | 6.6 | 1,588 | 1,489 | 200,655 | 200,655 | 152,044 |
| exhaustive | **ann_search_mlx** | 0.0 | 584 | 601 | 51,647 | 51,647 | 51,647 |
| exhaustive | **ann_search_gpu** | 0.0 | 404 | 1,128 | 14,473 | 14,473 | 14,473 |
| exhaustive | faiss | 0.0 | 359 | 359 | 9,068 | 9,068 | 9,068 |
| exhaustive | **ann_search** | 0.0 | 404 | 406 | 5,187 | 5,187 | 5,187 |
| hnsw | **ann_search_sq8** | 6.3 | 420 | 420 | 76,795 | 53,386 | 34,698 |
| hnsw | glass_sq8 | 19.9 | 245 | 245 | 73,897 | 49,082 | 18,365 |
| hnsw | faiss | 16.4 | 367 | 367 | 27,400 | 17,946 | 10,942 |
| hnsw | faiss_sq8 | 18.3 | 232 | 232 | 26,682 | 18,270 | n/a |
| hnsw | **ann_search** | 17.3 | 412 | 412 | 23,510 | 16,036 | 10,077 |
| hnsw | usearch | 56.5 | 374 | 374 | 6,634 | 4,747 | 3,180 |
| hnsw | hnswlib | 65.7 | 371 | 371 | 5,781 | 4,134 | 2,781 |
| ivf | **ann_search_mlx** | 0.2 | 1,293 | 938 | 353,678 | 353,678 | 256,167 |
| ivf | **ann_search_gpu** | 0.5 | 1,677 | 1,498 | 269,339 | 269,339 | 197,499 |
| ivf | **ann_search** | 0.4 | 599 | 599 | 37,158 | 37,158 | 32,300 |
| ivf | faiss | 0.6 | 430 | 430 | 12,803 | 6,651 | 6,651 |
| nndescent | pynndescent | 7.5 | 724 | 724 | 36,148 | 25,647 | 19,944 |
| nndescent | **ann_search** | 10.0 | 939 | 461 | 24,392 | 24,392 | 14,994 |
| pipnn | **ann_search_mlx** | 2.3 | 781 | 862 | 179,632 | 179,632 | 144,613 |
| pipnn | **ann_search_gpu** | 2.4 | 1,126 | 1,666 | 156,950 | 156,950 | 130,805 |
| pipnn | **ann_search** | 2.3 | 581 | 581 | 21,236 | 15,160 | 10,133 |

### SIFT, 10 threads

![](figures/comparison_sift-128-euclidean_t10.png)

| Method | Library | Build (s) | Build peak (MiB) | Index (MiB) | QPS @ 0.90 | QPS @ 0.95 | QPS @ 0.99 |
|---|---|---:|---:|---:|---:|---:|---:|
| annoy | **ann_search** | 7.5 | 2,796 | 2,797 | 11,812 | 6,788 | 3,225 |
| annoy | annoy | 18.9 | 1,992 | 1,996 | 8,101 | 4,826 | 1,411 |
| cagra | **ann_search_mlx** | 12.2 | 4,942 | 2,370 | 355,231 | 229,913 | 64,342 |
| cagra | **ann_search_gpu** | 17.1 | 6,889 | 6,889 | 258,942 | 175,710 | 53,867 |
| exhaustive | **ann_search_mlx** | 0.1 | 1,596 | 1,979 | 18,187 | 18,187 | 18,187 |
| exhaustive | **ann_search_gpu** | 0.1 | 1,099 | 3,069 | 5,328 | 5,328 | 5,328 |
| exhaustive | **ann_search** | 0.1 | 1,099 | 1,100 | 3,666 | 3,666 | 3,666 |
| exhaustive | faiss | 0.0 | 977 | 986 | 3,320 | 3,320 | 3,320 |
| hnsw | **ann_search_sq8** | 16.1 | 1,437 | 1,437 | 300,200 | 161,893 | n/a |
| hnsw | glass_sq8 | 17.9 | 962 | 962 | 255,486 | 75,484 | n/a |
| hnsw | faiss_sq8 | 38.4 | 783 | 783 | 111,530 | 60,406 | n/a |
| hnsw | **ann_search** | 45.2 | 1,245 | 1,246 | 85,015 | 48,204 | 26,422 |
| hnsw | faiss | 45.2 | 1,151 | 1,151 | 84,450 | 46,252 | 24,470 |
| hnsw | hnswlib | 75.6 | 1,263 | 1,263 | 42,682 | 24,932 | 14,333 |
| hnsw | usearch | 99.9 | 1,237 | 1,237 | 32,949 | 18,572 | 10,527 |
| ivf | **ann_search_mlx** | 0.6 | 4,499 | 1,726 | 244,948 | 130,771 | 70,624 |
| ivf | **ann_search_gpu** | 1.0 | 4,428 | 3,939 | 193,830 | 118,029 | 66,127 |
| ivf | **ann_search** | 0.7 | 1,164 | 1,164 | 80,351 | 66,159 | 50,992 |
| ivf | faiss | 4.4 | 1,351 | 1,351 | 13,716 | 6,790 | 3,383 |
| nndescent | **ann_search** | 20.0 | 3,483 | 2,752 | 184,266 | 131,549 | 40,609 |
| nndescent | pynndescent | 14.1 | 2,704 | 2,704 | 173,061 | 129,431 | 56,247 |
| pipnn | **ann_search_mlx** | 4.4 | 2,894 | 2,097 | 349,105 | 224,407 | 125,752 |
| pipnn | **ann_search_gpu** | 4.7 | 3,786 | 5,509 | 248,310 | 139,208 | 100,341 |
| pipnn | **ann_search** | 4.5 | 2,042 | 2,042 | 83,592 | 47,966 | 27,557 |

### GloVe, 10 threads

![](figures/comparison_glove-100-angular_t10.png)

| Method | Library | Build (s) | Build peak (MiB) | Index (MiB) | QPS @ 0.70 | QPS @ 0.80 | QPS @ 0.90 |
|---|---|---:|---:|---:|---:|---:|---:|
| annoy | **ann_search** | 10.7 | 2,424 | 2,424 | 7,087 | 3,129 | 1,673 |
| annoy | annoy | 26.0 | 2,511 | 2,490 | 3,807 | 1,727 | 949 |
| cagra | **ann_search_mlx** | 16.7 | 4,870 | 2,371 | 166,271 | 95,638 | n/a |
| cagra | **ann_search_gpu** | 20.9 | 7,510 | 5,891 | 148,413 | 87,344 | n/a |
| exhaustive | **ann_search_mlx** | 0.1 | 1,468 | 1,921 | 15,744 | 15,744 | 15,744 |
| exhaustive | **ann_search_gpu** | 0.1 | 1,016 | 3,291 | 6,089 | 6,089 | 6,089 |
| exhaustive | faiss | 0.1 | 1,365 | 1,368 | 3,124 | 3,124 | 3,124 |
| exhaustive | **ann_search** | 0.1 | 1,021 | 1,021 | 3,048 | 3,048 | 3,048 |
| hnsw | **ann_search_sq8** | 36.8 | 1,232 | 942 | 178,556 | 53,564 | 17,343 |
| hnsw | glass_sq8 | 24.9 | 1,465 | 1,465 | 134,867 | 73,680 | 18,534 |
| hnsw | **ann_search** | 72.9 | 1,194 | 1,194 | 69,845 | 40,688 | 12,367 |
| hnsw | faiss | 67.7 | 1,575 | 1,575 | 67,670 | 20,327 | 5,145 |
| hnsw | hnswlib | 111.4 | 1,237 | 1,237 | 39,933 | 13,492 | 3,982 |
| hnsw | usearch | 144.5 | 1,243 | 1,243 | 28,208 | 9,229 | 2,623 |
| hnsw | faiss_sq8 | 116.7 | 1,236 | 1,236 | 24,285 | 13,247 | 3,674 |
| ivf | **ann_search_mlx** | 0.7 | 4,131 | 1,589 | 463,218 | 251,343 | 82,088 |
| ivf | **ann_search_gpu** | 1.1 | 4,078 | 3,621 | 302,967 | 203,597 | 75,257 |
| ivf | **ann_search** | 0.8 | 1,077 | 1,077 | 113,687 | 89,055 | 53,961 |
| ivf | faiss | 2.2 | 1,707 | 1,707 | 26,772 | 14,222 | 3,832 |
| nndescent | pynndescent | 17.2 | 3,568 | 3,569 | 97,909 | 67,727 | 32,081 |
| nndescent | **ann_search** | 32.5 | 3,638 | 3,028 | 97,794 | 49,034 | 21,328 |
| pipnn | **ann_search_mlx** | 6.0 | 3,085 | 2,077 | 149,405 | 84,395 | n/a |
| pipnn | **ann_search_gpu** | 6.4 | 4,132 | 5,048 | 122,506 | 72,335 | n/a |
| pipnn | **ann_search** | 5.7 | 2,015 | 2,015 | 45,779 | 25,986 | 7,079 |

---

### Runtime info

*ann-search-rs 0.16.0 (commit v0.15.1-41-ga779698), run on 2026-12-30 on Apple M1 Max. Runs span commits v0.15.1-41-ga779698, v0.15.1-43-g505a88c. Compared against annoy 1.17.3, faiss-cpu 1.16.1, hnswlib 0.8.0, pynndescent 0.8.2, usearch 2.26.6.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
