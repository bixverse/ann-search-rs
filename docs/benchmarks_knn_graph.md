## Self-kNN graph benchmarks

Every index in this crate can produce a full self-kNN graph by querying itself,
but a handful build one as a by-product of construction and can hand it back
without a search pass at all. That is the cheap path, and it is what downstream
single-cell work (BBKNN, MNN, UMAP, Leiden) actually wants. This page collects
those paths and the searched ones they compete against.

```bash
# CPU NN-Descent: build, self-beam and raw extract in one table
cargo run -p ann-search-bench --example gridsearch_nndescent --release

# GPU NN-Descent: the raw kNN graph across build_k and refinement
cargo run -p ann-search-bench --example knn_comparison_gpu --features gpu --release

# Clustered GPU NN-Descent: cluster-count sweep for datasets past the binding limit
cargo run -p ann-search-bench --example gridsearch_clustered_nndescent --features gpu --release
```

## Table of Contents

- [The three paths](#the-three-paths)
- [CPU NN-Descent](#cpu-nn-descent)
- [GPU NN-Descent](#gpu-nn-descent)
- [Scaling to millions of points](#scaling-to-millions-of-points)
- [Clustered GPU NN-Descent](#clustered-gpu-nn-descent)

### The three paths

| Path | API | Mechanism |
|---|---|---|
| **Extract** | `extract_nndescent_knn`, `extract_nndescent_knn_gpu`, `extract_knn_graph_gpu` | Reshapes the graph the descent already built. No search runs. |
| **Self-beam** | `query_nndescent_self`, `query_nndescent_index_gpu_self` | Beam search over the graph for every point in the index. |
| **Any other index** | `query_*_self` | The index's own self-query fast path. Costs a full search. |

Extract rows can come back shorter than `k` where the descent never filled a
row, which the search-based paths never produce. The extract path is also
capped by the build-time degree, so asking for more neighbours than the graph
holds gets you what it has.

All three extract functions take `include_self`. A kNN graph stores no `i -> i`
edge, but every `query_*_self` and any exhaustive ground truth counts a point as
its own nearest neighbour at distance zero. Set the flag to compare like for
like; leave it unset for a graph of true neighbours only. `k` is the total row
length either way, so the self-edge takes a slot rather than being added on top.

`build_knn_graph_gpu` and `build_clustered_knn_graph_gpu` are the slim
counterparts: they return a bare `KnnGraphGpu` with no query functions at all,
for NSG feeders and raw-kNN consumers. `extract_knn_graph_gpu` is the way out of
one.

### CPU NN-Descent

A random-projection forest seeds the graph by joining every leaf exhaustively,
then local joins over neighbours-of-neighbours refine it until the improving
fraction drops below `delta`. Three rows per configuration: `(query)` against held-out data,
`(self)` for the full self-kNN via beam search, and `(extract)` for the descent
graph as-is. The gap between `(self)` and `(extract)` is exactly what the beam
search buys on top of the graph.

The `(extract)` row is taken with `include_self`, so the trivial self-edge is
back before scoring. Without it the row would lose a flat `1/k` against every
other row and every other gridsearch.

**Tunable parameters:** see
[the standard benchmarks](benchmarks_standard.md#nndescent). The one that
matters most here is the graph degree `k`, which is the ceiling on what
`(extract)` can return.

<details>
<summary><b>CPU NN-Descent - Euclidean (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.46       646.11       657.57       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.46     6_256.73     6_268.19       1.0000          1.0000            1.0000        18.31
NNDescent-k:auto-nt4-e:auto-dp0 (query)                1_786.68        39.69     1_826.38       0.9830          1.0056            1.0000        74.66
NNDescent-k:auto-nt4-dp0 (self)                        1_786.68       319.41     2_106.09       0.9998          1.0000            1.0000        74.66
NNDescent-k:auto-nt4-dp0 (extract)                     1_786.68         3.23     1_789.92       0.9997          1.0000            1.0000        74.66
NNDescent-k:auto-nt8-e:auto-dp0 (query)                1_533.62        37.85     1_571.47       0.9830          1.0056            1.0000        79.50
NNDescent-k:auto-nt8-dp0 (self)                        1_533.62       314.61     1_848.23       0.9998          1.0000            1.0000        79.50
NNDescent-k:auto-nt8-dp0 (extract)                     1_533.62         3.31     1_536.93       0.9997          1.0000            1.0000        79.50
NNDescent-k:auto-nt:auto-e0.1-dp0 (query)              1_519.55        22.08     1_541.63       0.9761          1.0072            1.0000        98.93
NNDescent-k:auto-nt:auto-e0.3-dp0 (query)              1_519.55        60.08     1_579.63       0.9893          1.0041            1.0000        98.93
NNDescent-k:auto-nt:auto-e:auto-dp0 (query)            1_519.55        39.42     1_558.98       0.9830          1.0056            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0 (self)                    1_519.55       324.69     1_844.25       0.9999          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0 (extract)                 1_519.55         7.22     1_526.78       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-e:auto-dp0.25 (query)         1_630.77        56.43     1_687.20       0.9994          1.0005            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0.25 (self)                 1_630.77       472.82     2_103.59       0.9997          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0.25 (extract)              1_630.77         2.90     1_633.67       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-e:auto-dp0.5 (query)          1_609.84        61.27     1_671.12       0.9996          1.0005            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0.5 (self)                  1_609.84       495.43     2_105.28       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-dp0.5 (extract)               1_609.84         3.74     1_613.58       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-e:auto-dp1 (query)            1_607.67        62.27     1_669.94       0.9997          1.0005            1.0000        98.93
NNDescent-k:auto-nt:auto-dp1 (self)                    1_607.67       530.58     2_138.25       0.9998          1.0000            1.0000        98.93
NNDescent-k:auto-nt:auto-dp1 (extract)                 1_607.67         2.81     1_610.48       0.9998          1.0000            1.0000        98.93
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>CPU NN-Descent - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.31       632.24       643.55       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.31     6_206.04     6_217.35       1.0000          1.0000            1.0000        18.31
NNDescent-k:auto-nt4-e:auto-dp0 (query)                  931.25        31.70       962.94       0.9979          1.0005            1.0000        74.63
NNDescent-k:auto-nt4-dp0 (self)                          931.25       217.98     1_149.23       1.0000          1.0000            1.0000        74.63
NNDescent-k:auto-nt4-dp0 (extract)                       931.25         3.20       934.45       1.0000          1.0000            1.0000        74.63
NNDescent-k:auto-nt8-e:auto-dp0 (query)                  829.81        29.67       859.48       0.9979          1.0005            1.0000        79.46
NNDescent-k:auto-nt8-dp0 (self)                          829.81       214.57     1_044.38       1.0000          1.0000            1.0000        79.46
NNDescent-k:auto-nt8-dp0 (extract)                       829.81         2.72       832.53       1.0000          1.0000            1.0000        79.46
NNDescent-k:auto-nt:auto-e0.1-dp0 (query)                743.54        22.80       766.34       0.9962          1.0008            1.0000        98.73
NNDescent-k:auto-nt:auto-e0.3-dp0 (query)                743.54        40.80       784.34       0.9988          1.0004            1.0000        98.73
NNDescent-k:auto-nt:auto-e:auto-dp0 (query)              743.54        30.02       773.56       0.9979          1.0005            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0 (self)                      743.54       213.30       956.83       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0 (extract)                   743.54         2.83       746.37       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-e:auto-dp0.25 (query)           885.60        31.78       917.38       0.9998          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0.25 (self)                   885.60       230.28     1_115.88       0.9999          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0.25 (extract)                885.60         2.73       888.33       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-e:auto-dp0.5 (query)            886.07        32.37       918.43       0.9998          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0.5 (self)                    886.07       232.32     1_118.38       0.9999          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp0.5 (extract)                 886.07         3.42       889.48       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-e:auto-dp1 (query)              858.56        31.23       889.80       0.9999          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp1 (self)                      858.56       226.59     1_085.15       1.0000          1.0000            1.0000        98.73
NNDescent-k:auto-nt:auto-dp1 (extract)                   858.56         2.99       861.56       1.0000          1.0000            1.0000        98.73
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>CPU NN-Descent - Euclidean (NN embeddings; 128 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        49.81     1_268.44     1_318.24       1.0000          1.0000            1.0000        73.24
Exhaustive (self)                                         49.81    11_935.67    11_985.48       1.0000          1.0000            1.0000        73.24
NNDescent-k:auto-nt4-e:auto-dp0 (query)                1_464.49        35.75     1_500.24       0.9999          1.0000            1.0000       135.30
NNDescent-k:auto-nt4-dp0 (self)                        1_464.49       187.15     1_651.63       1.0000          1.0000            1.0000       135.30
NNDescent-k:auto-nt4-dp0 (extract)                     1_464.49         4.39     1_468.88       0.9999          1.0000            1.0000       135.30
NNDescent-k:auto-nt8-e:auto-dp0 (query)                1_296.28        35.64     1_331.92       0.9999          1.0000            1.0000       145.90
NNDescent-k:auto-nt8-dp0 (self)                        1_296.28       184.51     1_480.79       1.0000          1.0000            1.0000       145.90
NNDescent-k:auto-nt8-dp0 (extract)                     1_296.28         3.13     1_299.41       1.0000          1.0000            1.0000       145.90
NNDescent-k:auto-nt:auto-e0.1-dp0 (query)              1_333.39        31.82     1_365.21       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e0.3-dp0 (query)              1_333.39        38.79     1_372.18       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e:auto-dp0 (query)            1_333.39        34.10     1_367.49       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0 (self)                    1_333.39       182.69     1_516.08       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0 (extract)                 1_333.39         3.00     1_336.39       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e:auto-dp0.25 (query)         1_542.83        36.55     1_579.38       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0.25 (self)                 1_542.83       196.14     1_738.98       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0.25 (extract)              1_542.83         3.31     1_546.14       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e:auto-dp0.5 (query)          1_509.65        35.12     1_544.77       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0.5 (self)                  1_509.65       194.05     1_703.70       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp0.5 (extract)               1_509.65         5.42     1_515.07       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-e:auto-dp1 (query)            1_490.78        36.36     1_527.13       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp1 (self)                    1_490.78       185.56     1_676.33       1.0000          1.0000            1.0000       188.18
NNDescent-k:auto-nt:auto-dp1 (extract)                 1_490.78         3.16     1_493.94       1.0000          1.0000            1.0000       188.18
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### GPU NN-Descent

The same algorithm with the local join on the GPU. `build_knn_graph_gpu` runs
the descent and stops there: no CAGRA rank-prune, no reverse-merge, no second
graph copy in memory. `extract_knn_graph_gpu` reshapes what comes out. The sweep
varies `build_k` (the internal working degree, as a multiple of `k`) and
`refine_knn` (2-hop refinement sweeps after convergence), with a CPU NN-Descent
row and a GPU exhaustive ground truth for reference.

Dimensions are kept deliberately low here to mimic single-cell embeddings.

As in the CPU section, the extract rows put the trivial self-edge back before
scoring. The GPU graph stores non-self neighbours only, so without the fix-up
every row here would lose a flat `1/k` against the ground truth and the numbers
would say nothing about the graph.

Where the GPU descent does genuinely differ from the CPU one: the forest
initialisation also joins leaves but runs fewer trees and keeps a capped number
of leaf proposals per point, reverse edges are capped at `build_k` per node, and proposals past
`MAX_PROPOSALS = 128` per node per iteration are dropped in arrival order.
`refine_knn` is the knob that buys those back.

**Tunable parameters:**

- *`build_k`*: Internal NN-Descent working degree, defaults to `1.5 * k`. A
  wider degree gives the descent more room to improve, at linear build cost.
- *`refine_knn`*: 2-hop refinement sweeps after convergence. Each sweep
  evaluates all neighbours-of-neighbours and merges improvements.
- *`n_trees`*: Random-partition trees for the forest initialisation. Defaults to
  `5 + n^0.25`, capped at 20.
- *`delta`*: Convergence threshold on the improving fraction.

<details>
<summary><b>kNN generation (250k samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
=====================================================================================================================================================
Benchmark: 250k samples, 32D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                             23.33     2_999.69     3_023.01       1.0000          1.0000            1.0000        61.04
CPU-NNDescent (k=15)                                     650.02         0.00       650.02       0.9968          1.0002            1.0000        30.52
GPU-kNN bk=1x refine=0                                   544.42         0.00       544.42       0.9825          1.0015            1.0000        30.52
GPU-kNN bk=1x refine=1                                   388.52         0.00       388.52       0.9869          1.0011            1.0000        30.52
GPU-kNN bk=1x refine=2                                   379.08         0.00       379.08       0.9872          1.0010            1.0000        30.52
GPU-kNN bk=2x refine=0                                   765.40         0.00       765.40       0.9991          1.0001            1.0000        30.52
GPU-kNN bk=2x refine=1                                   717.95         0.00       717.95       0.9995          1.0000            1.0000        30.52
GPU-kNN bk=2x refine=2                                   788.56         0.00       788.56       0.9996          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=0                                 1_124.77         0.00     1_124.77       0.9995          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=1                                 1_184.88         0.00     1_184.88       0.9999          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=2                                 1_338.72         0.00     1_338.72       0.9999          1.0000            1.0000        30.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (250k samples; 64 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
=====================================================================================================================================================
Benchmark: 250k samples, 64D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                             57.83     6_077.45     6_135.28       1.0000          1.0000            1.0000       122.07
CPU-NNDescent (k=15)                                     913.83         0.00       913.83       0.9967          1.0002            1.0000        30.52
GPU-kNN bk=1x refine=0                                   795.89         0.00       795.89       0.9822          1.0015            1.0000        30.52
GPU-kNN bk=1x refine=1                                   678.52         0.00       678.52       0.9866          1.0011            1.0000        30.52
GPU-kNN bk=1x refine=2                                   685.81         0.00       685.81       0.9869          1.0011            1.0000        30.52
GPU-kNN bk=2x refine=0                                 1_125.62         0.00     1_125.62       0.9991          1.0001            1.0000        30.52
GPU-kNN bk=2x refine=1                                 1_177.87         0.00     1_177.87       0.9995          1.0000            1.0000        30.52
GPU-kNN bk=2x refine=2                                 1_325.68         0.00     1_325.68       0.9995          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=0                                 1_791.91         0.00     1_791.91       0.9994          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=1                                 2_078.46         0.00     2_078.46       0.9999          1.0000            1.0000        30.52
GPU-kNN bk=3x refine=2                                 2_547.67         0.00     2_547.67       0.9999          1.0000            1.0000        30.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (500k samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
=====================================================================================================================================================
Benchmark: 500k samples, 32D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                             54.52    11_216.07    11_270.60       1.0000          1.0000            1.0000       122.07
CPU-NNDescent (k=15)                                   1_566.29         0.00     1_566.29       0.9962          1.0002            1.0000        61.04
GPU-kNN bk=1x refine=0                                   818.59         0.00       818.59       0.9738          1.0023            1.0000        61.04
GPU-kNN bk=1x refine=1                                   794.04         0.00       794.04       0.9794          1.0017            1.0000        61.04
GPU-kNN bk=1x refine=2                                   855.65         0.00       855.65       0.9798          1.0017            1.0000        61.04
GPU-kNN bk=2x refine=0                                 1_282.69         0.00     1_282.69       0.9986          1.0001            1.0000        61.04
GPU-kNN bk=2x refine=1                                 1_434.91         0.00     1_434.91       0.9992          1.0001            1.0000        61.04
GPU-kNN bk=2x refine=2                                 1_602.63         0.00     1_602.63       0.9992          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=0                                 2_210.71         0.00     2_210.71       0.9993          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=1                                 2_583.69         0.00     2_583.69       0.9999          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=2                                 2_929.86         0.00     2_929.86       0.9999          1.0000            1.0000        61.04
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (500k samples; 64 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
=====================================================================================================================================================
Benchmark: 500k samples, 64D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                            145.67    23_190.58    23_336.25       1.0000          1.0000            1.0000       244.14
CPU-NNDescent (k=15)                                   2_187.60         0.00     2_187.60       0.9962          1.0002            1.0000        61.04
GPU-kNN bk=1x refine=0                                 1_420.11         0.00     1_420.11       0.9732          1.0023            1.0000        61.04
GPU-kNN bk=1x refine=1                                 1_439.97         0.00     1_439.97       0.9788          1.0018            1.0000        61.04
GPU-kNN bk=1x refine=2                                 1_503.92         0.00     1_503.92       0.9792          1.0017            1.0000        61.04
GPU-kNN bk=2x refine=0                                 2_127.07         0.00     2_127.07       0.9986          1.0001            1.0000        61.04
GPU-kNN bk=2x refine=1                                 2_447.03         0.00     2_447.03       0.9992          1.0000            1.0000        61.04
GPU-kNN bk=2x refine=2                                 2_783.84         0.00     2_783.84       0.9992          1.0001            1.0000        61.04
GPU-kNN bk=3x refine=0                                 3_839.32         0.00     3_839.32       0.9993          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=1                                 4_555.58         0.00     4_555.58       0.9999          1.0000            1.0000        61.04
GPU-kNN bk=3x refine=2                                 5_326.66         0.00     5_326.66       0.9999          1.0000            1.0000        61.04
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### Scaling to millions of points

Same benchmark, more data. Note the synthetic data here is contrived: the Annoy
initialisation on the CPU side is already close to right, so the CPU descent has
little left to refine. On real data it has to work considerably harder, and the
gap widens accordingly.

<details>
<summary><b>kNN generation (1m samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
=====================================================================================================================================================
Benchmark: 1000k samples, 32D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                            114.34    43_063.52    43_177.86       1.0000          1.0000            1.0000       244.14
CPU-NNDescent (k=15)                                   3_905.22         0.00     3_905.22       0.9963          1.0002            1.0000       122.07
GPU-kNN bk=1x refine=0                                 1_718.67         0.00     1_718.67       0.9624          1.0034            1.0000       122.07
GPU-kNN bk=1x refine=1                                 1_699.37         0.00     1_699.37       0.9694          1.0027            1.0000       122.07
GPU-kNN bk=1x refine=2                                 1_752.19         0.00     1_752.19       0.9702          1.0026            1.0000       122.07
GPU-kNN bk=2x refine=0                                 2_611.29         0.00     2_611.29       0.9979          1.0001            1.0000       122.07
GPU-kNN bk=2x refine=1                                 2_932.95         0.00     2_932.95       0.9986          1.0001            1.0000       122.07
GPU-kNN bk=2x refine=2                                 3_303.90         0.00     3_303.90       0.9987          1.0001            1.0000       122.07
GPU-kNN bk=3x refine=0                                 4_607.85         0.00     4_607.85       0.9992          1.0001            1.0000       122.07
GPU-kNN bk=3x refine=1                                 5_330.69         0.00     5_330.69       0.9998          1.0000            1.0000       122.07
GPU-kNN bk=3x refine=2                                 6_092.94         0.00     6_092.94       0.9998          1.0000            1.0000       122.07
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (1m samples; 64 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
=====================================================================================================================================================
Benchmark: 1000k samples, 64D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                            295.11    90_860.81    91_155.93       1.0000          1.0000            1.0000       488.28
CPU-NNDescent (k=15)                                   5_392.72         0.00     5_392.72       0.9962          1.0002            1.0000       122.07
GPU-kNN bk=1x refine=0                                 2_906.29         0.00     2_906.29       0.9620          1.0034            1.0000       122.07
GPU-kNN bk=1x refine=1                                 3_066.71         0.00     3_066.71       0.9691          1.0027            1.0000       122.07
GPU-kNN bk=1x refine=2                                 3_126.17         0.00     3_126.17       0.9699          1.0026            1.0000       122.07
GPU-kNN bk=2x refine=0                                 4_343.57         0.00     4_343.57       0.9979          1.0001            1.0000       122.07
GPU-kNN bk=2x refine=1                                 4_958.77         0.00     4_958.77       0.9987          1.0001            1.0000       122.07
GPU-kNN bk=2x refine=2                                 5_651.23         0.00     5_651.23       0.9987          1.0001            1.0000       122.07
GPU-kNN bk=3x refine=0                                 7_861.07         0.00     7_861.07       0.9992          1.0001            1.0000       122.07
GPU-kNN bk=3x refine=1                                 9_339.58         0.00     9_339.58       0.9998          1.0000            1.0000       122.07
GPU-kNN bk=3x refine=2                                10_865.29         0.00    10_865.29       0.9998          1.0000            1.0000       122.07
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>kNN generation (2.5m samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
=====================================================================================================================================================
Benchmark: 2500k samples, 32D kNN graph generation (build_k x refinement)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
GPU-Exhaustive (ground truth)                            269.18   263_714.93   263_984.11       1.0000          1.0000            1.0000       610.35
CPU-NNDescent (k=15)                                  11_268.32         0.00    11_268.32       0.9943          1.0004            1.0000       305.18
GPU-kNN bk=1x refine=0                                 4_404.19         0.00     4_404.19       0.9416          1.0056            1.0000       305.18
GPU-kNN bk=1x refine=1                                 4_488.69         0.00     4_488.69       0.9511          1.0046            1.0000       305.18
GPU-kNN bk=1x refine=2                                 4_687.05         0.00     4_687.05       0.9524          1.0044            1.0000       305.18
GPU-kNN bk=2x refine=0                                 7_029.44         0.00     7_029.44       0.9965          1.0002            1.0000       305.18
GPU-kNN bk=2x refine=1                                 7_733.49         0.00     7_733.49       0.9976          1.0002            1.0000       305.18
GPU-kNN bk=2x refine=2                                 8_675.22         0.00     8_675.22       0.9977          1.0002            1.0000       305.18
GPU-kNN bk=3x refine=0                                11_914.72         0.00    11_914.72       0.9989          1.0001            1.0000       305.18
GPU-kNN bk=3x refine=1                                13_787.00         0.00    13_787.00       0.9996          1.0000            1.0000       305.18
GPU-kNN bk=3x refine=2                                15_759.08         0.00    15_759.08       0.9997          1.0000            1.0000       305.18
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### Clustered GPU NN-Descent

The whole dataset goes onto the device as one tensor for the plain GPU path, so
it is bounded by the per-binding limit. Past that, `build_clustered_knn_graph_gpu`
runs k-means (e-means by default) on a subsample, splits any cluster too large
for its share of the budget, has every point join its nearest cluster and,
while that cluster has room, its second nearest, runs NN-Descent per cluster
against a shared client, and merges the subgraphs on the host. The overlap is
what stitches the batch boundaries back together. `C = 1` dispatches straight to `build_knn_graph_gpu`, since the
overlap is pure cost when the data already fits.

**Tunable parameters:**

- *Cluster count (C)*: How many batches to split into. `plan_cluster_count`
  picks one from the device limits if you do not; a count you give is not
  checked against the device, so it is on you that the clusters fit. The sweep runs 1, 2, 4, 8 and
  16, with `C = 1` as the unbatched baseline.
- *Sample fraction*: Fraction of the data used to train the batching centroids.
  10% here.
- *Assignments per point*: Clusters each point joins at most. Two here; one is
  the pessimistic case rather than the sane one.

Ground truth here is a CPU exhaustive self-query rather than the GPU one the
unbatched comparison uses, which is why the sizes stop lower on this table.

**Read the fill column first.** Every launch in this crate is
`launch_unchecked`, so a dispatch that busts a device limit does no work,
returns zeros and reports no error: the panic lands on a cubecl background
thread. A batched build that silently did nothing looks like a spectacular
speed-up. The timings only mean something once the fill count is at 100%.

<details>
<summary><b>Clustered GPU NN-Descent (250k samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
===================================================================================================================
Benchmark: 250k samples, 32D, k=15 (clustered vs unbatched GPU NN-Descent)
===================================================================================================================
Method                             Clusters     Build (ms)     Recall@k                       Filled   Fill (%)
-------------------------------------------------------------------------------------------------------------------
NNDescent-GPU (unbatched)                 -         505.89       0.9957        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=1)            1         423.91       0.9957        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=2)            2         939.06       0.9995        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=4)            4         924.18       0.9993        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=8)            8         960.01       0.9994        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=16)          16        1076.48       0.9993        3_750_000 / 3_750_000     100.00
-------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Clustered GPU NN-Descent (250k samples; 64 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
===================================================================================================================
Benchmark: 250k samples, 64D, k=15 (clustered vs unbatched GPU NN-Descent)
===================================================================================================================
Method                             Clusters     Build (ms)     Recall@k                       Filled   Fill (%)
-------------------------------------------------------------------------------------------------------------------
NNDescent-GPU (unbatched)                 -         808.38       0.9956        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=1)            1         716.58       0.9955        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=2)            2        1467.03       0.9995        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=4)            4        1439.44       0.9992        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=8)            8        1459.48       0.9993        3_750_000 / 3_750_000     100.00
NNDescent-GPU (clustered, c=16)          16        1553.67       0.9993        3_750_000 / 3_750_000     100.00
-------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Clustered GPU NN-Descent (500k samples; 32 dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-36-gfc1c9c0), run on 2026-12-29
===================================================================================================================
Benchmark: 500k samples, 32D, k=15 (clustered vs unbatched GPU NN-Descent)
===================================================================================================================
Method                             Clusters     Build (ms)     Recall@k                       Filled   Fill (%)
-------------------------------------------------------------------------------------------------------------------
NNDescent-GPU (unbatched)                 -         976.45       0.9932        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=1)            1         932.68       0.9932        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=2)            2        1792.12       0.9991        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=4)            4        1735.64       0.9988        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=8)            8        1793.32       0.9989        7_500_000 / 7_500_000     100.00
NNDescent-GPU (clustered, c=16)          16        1945.15       0.9988        7_500_000 / 7_500_000     100.00
-------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### Runtime info

*Each table starts with the ann-search-rs version and commit it was run on.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
*The GPU backend was the `wgpu` backend.*
