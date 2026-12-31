## Quantised indices benchmarks and parameter gridsearch

Quantised indices compress the vectors the index stores, trading recall for a
smaller memory footprint. In several cases the query gets faster too, because
integer kernels beat float ones. Below is how to run each example.

**BF16:**

```bash
cargo run -p ann-search-bench --example gridsearch_bf16 --release --features quantised
```

**SQ8:**

```bash
cargo run -p ann-search-bench --example gridsearch_sq8 --release --features quantised
```

**Product quantisation (PQ):**

```bash
cargo run -p ann-search-bench --example gridsearch_pq --release --features quantised -- --dim 512 --data embedding --n-samples 50000
```

**Optimised product quantisation (OPQ):**

```bash
cargo run -p ann-search-bench --example gridsearch_opq --release --features quantised -- --dim 512 --data embedding --n-samples 50000
```

**HNSW on SQ8 codes:**

```bash
cargo run -p ann-search-bench --example gridsearch_hnsw_quantised --release --features quantised -- --dim 128 --data cell
```

**SOAR-PQ and SOAR-OPQ:**

```bash
cargo run -p ann-search-bench --example gridsearch_soar_pq  --release --features quantised -- --dim 512 --data embedding --n-samples 50000
cargo run -p ann-search-bench --example gridsearch_soar_opq --release --features quantised -- --dim 512 --data embedding --n-samples 50000
```

As with the other benchmarks: index build, query against a 10% subsample with
noise added, and full self-kNN generation, plus the in-memory index size. The
PQ-family runs use `"correlated"`, `"lowrank"` and `"embedding"` at higher
dimensionality with fewer samples, since that is the regime these methods are
for.

**On the distance-ratio column.** A quantised index reports the codec's
*estimate* of a distance, not the distance. Feeding that straight into the ratio
conflates two errors and can push it below 1.0, which reads as "better than
optimal" and is nothing of the sort. Every ratio here is recomputed in `f32`
from the original vectors against the neighbours the index returned, so it
measures retrieval quality alone and is directly comparable to an unquantised
index's.

## Table of Contents

- [BF16 quantisation](#bf16-ivf-and-exhaustive)
- [SQ8 quantisation](#sq8-ivf-and-exhaustive)
- [HNSW on SQ8 codes](#hnsw-on-sq8-codes)
- [ZoomSQ8 for big-N, low-D data](#zoomsq8-ivf-and-hnsw)
- [Product quantisation](#product-quantisation-exhaustive-and-ivf)
- [Optimised product quantisation](#optimised-product-quantisation-exhaustive-and-ivf)
- [SOAR-PQ and SOAR-OPQ](#soar-pq-and-soar-opq)

### BF16 (IVF and exhaustive)

Storage drops to `bf16`, which keeps the exponent range of `f32` and throws
away mantissa bits from roughly the third digit on. Distances are still computed
in `f32`, so the only loss is the stored value. Memory nearly halves for `f32`
input. Cosine loses more precision than Euclidean.

**Tunable parameters:**

- *Number of lists (nl)*: Number of k-means clusters. `sqrt(n)` is the usual
  heuristic when the structure is unknown.
- *Number of probes (np)*: Clusters probed at query time, typically
  `sqrt(nlist)` or up to 5% of `nlist`.

<details>
<summary><b>BF16 quantisations - Euclidean (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.18       639.13       650.31       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.18     6_224.32     6_235.49       1.0000          1.0000            1.0000        18.31
Exhaustive-BF16 (query)                                   12.35     1_163.03     1_175.38       0.9828          1.0001            1.0000         9.16
Exhaustive-BF16 (self)                                    12.35    11_710.88    11_723.23       0.9798          1.0001            1.0000         9.16
IVF-BF16-nl273-np13 (query)                               83.90        84.39       168.29       0.9793          1.0003            1.0000         9.19
IVF-BF16-nl273-np16 (query)                               83.90        96.45       180.35       0.9827          1.0001            1.0000         9.19
IVF-BF16-nl273-np23 (query)                               83.90       129.55       213.45       0.9828          1.0001            1.0000         9.19
IVF-BF16-nl273 (self)                                     83.90     1_305.57     1_389.47       0.9798          1.0001            1.0000         9.19
IVF-BF16-nl387-np19 (query)                               95.43        88.28       183.70       0.9807          1.0002            1.0000         9.20
IVF-BF16-nl387-np27 (query)                               95.43       113.64       209.07       0.9828          1.0001            1.0000         9.20
IVF-BF16-nl387 (self)                                     95.43     1_156.78     1_252.21       0.9798          1.0001            1.0000         9.20
IVF-BF16-nl547-np23 (query)                              147.94        78.97       226.91       0.9768          1.0005            1.0000         9.22
IVF-BF16-nl547-np27 (query)                              147.94        89.28       237.22       0.9812          1.0002            1.0000         9.22
IVF-BF16-nl547-np33 (query)                              147.94       103.95       251.89       0.9827          1.0001            1.0000         9.22
IVF-BF16-nl547 (self)                                    147.94     1_048.84     1_196.78       0.9798          1.0001            1.0000         9.22
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>BF16 quantisations - Cosine (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.87       694.96       706.83       1.0000          1.0000            1.0000        18.88
Exhaustive (self)                                         11.87     6_774.92     6_786.79       1.0000          1.0000            1.0000        18.88
Exhaustive-BF16 (query)                                   12.46     1_190.25     1_202.71       0.8870          1.0071            1.0019         9.44
Exhaustive-BF16 (self)                                    12.46    12_340.70    12_353.16       0.8852          1.0073            1.0020         9.44
IVF-BF16-nl273-np13 (query)                               94.21        94.76       188.97       0.8841          1.0075            1.0021         9.48
IVF-BF16-nl273-np16 (query)                               94.21       106.84       201.05       0.8867          1.0072            1.0019         9.48
IVF-BF16-nl273-np23 (query)                               94.21       144.59       238.80       0.8870          1.0071            1.0019         9.48
IVF-BF16-nl273 (self)                                     94.21     1_465.29     1_559.50       0.8852          1.0073            1.0020         9.48
IVF-BF16-nl387-np19 (query)                              102.28        93.00       195.28       0.8861          1.0073            1.0020         9.49
IVF-BF16-nl387-np27 (query)                              102.28       123.33       225.61       0.8870          1.0071            1.0019         9.49
IVF-BF16-nl387 (self)                                    102.28     1_249.77     1_352.05       0.8852          1.0073            1.0020         9.49
IVF-BF16-nl547-np23 (query)                              153.91        84.23       238.14       0.8841          1.0075            1.0021         9.51
IVF-BF16-nl547-np27 (query)                              153.91        98.11       252.02       0.8862          1.0072            1.0020         9.51
IVF-BF16-nl547-np33 (query)                              153.91       113.71       267.62       0.8871          1.0071            1.0019         9.51
IVF-BF16-nl547 (self)                                    153.91     1_144.28     1_298.19       0.8852          1.0073            1.0020         9.51
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>BF16 quantisations - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.12       660.74       671.86       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.12     6_290.06     6_301.18       1.0000          1.0000            1.0000        18.31
Exhaustive-BF16 (query)                                   13.15     1_201.85     1_215.00       0.9344          1.0018            1.0011         9.16
Exhaustive-BF16 (self)                                    13.15    12_096.12    12_109.27       0.9184          1.0030            1.0021         9.16
IVF-BF16-nl273-np13 (query)                               97.85        82.12       179.97       0.9344          1.0018            1.0011         9.19
IVF-BF16-nl273-np16 (query)                               97.85        91.52       189.37       0.9344          1.0018            1.0011         9.19
IVF-BF16-nl273-np23 (query)                               97.85       116.37       214.22       0.9344          1.0018            1.0011         9.19
IVF-BF16-nl273 (self)                                     97.85     1_182.97     1_280.83       0.9184          1.0030            1.0021         9.19
IVF-BF16-nl387-np19 (query)                              103.35        83.91       187.26       0.9344          1.0018            1.0011         9.20
IVF-BF16-nl387-np27 (query)                              103.35       101.04       204.39       0.9344          1.0018            1.0011         9.20
IVF-BF16-nl387 (self)                                    103.35     1_041.35     1_144.70       0.9184          1.0030            1.0021         9.20
IVF-BF16-nl547-np23 (query)                              192.61        77.27       269.88       0.9344          1.0018            1.0011         9.22
IVF-BF16-nl547-np27 (query)                              192.61        85.65       278.25       0.9344          1.0018            1.0011         9.22
IVF-BF16-nl547-np33 (query)                              192.61        95.41       288.02       0.9344          1.0018            1.0011         9.22
IVF-BF16-nl547 (self)                                    192.61       962.55     1_155.15       0.9184          1.0030            1.0021         9.22
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>BF16 quantisations - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.16       643.57       654.73       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.16     6_260.36     6_271.52       1.0000          1.0000            1.0000        18.31
Exhaustive-BF16 (query)                                   11.80     1_174.76     1_186.56       0.9541          1.0010            1.0003         9.16
Exhaustive-BF16 (self)                                    11.80    11_720.02    11_731.82       0.9429          1.0017            1.0009         9.16
IVF-BF16-nl273-np13 (query)                              100.46        87.05       187.52       0.9541          1.0010            1.0003         9.19
IVF-BF16-nl273-np16 (query)                              100.46        86.93       187.39       0.9541          1.0010            1.0003         9.19
IVF-BF16-nl273-np23 (query)                              100.46       121.41       221.87       0.9541          1.0010            1.0003         9.19
IVF-BF16-nl273 (self)                                    100.46     1_161.91     1_262.38       0.9429          1.0017            1.0009         9.19
IVF-BF16-nl387-np19 (query)                              111.35        79.95       191.30       0.9541          1.0010            1.0003         9.20
IVF-BF16-nl387-np27 (query)                              111.35       100.91       212.25       0.9541          1.0010            1.0003         9.20
IVF-BF16-nl387 (self)                                    111.35     1_039.40     1_150.74       0.9429          1.0017            1.0009         9.20
IVF-BF16-nl547-np23 (query)                              194.14        76.32       270.45       0.9541          1.0010            1.0003         9.22
IVF-BF16-nl547-np27 (query)                              194.14        83.49       277.62       0.9541          1.0010            1.0003         9.22
IVF-BF16-nl547-np33 (query)                              194.14        94.50       288.63       0.9541          1.0010            1.0003         9.22
IVF-BF16-nl547 (self)                                    194.14       947.67     1_141.80       0.9429          1.0017            1.0009         9.22
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>BF16 quantisations - Euclidean (LowRank; more dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        48.75     1_222.51     1_271.26       1.0000          1.0000            1.0000        73.24
Exhaustive (self)                                         48.75    11_892.04    11_940.79       1.0000          1.0000            1.0000        73.24
Exhaustive-BF16 (query)                                   53.10     5_024.54     5_077.63       0.9723          1.0002            1.0000        36.62
Exhaustive-BF16 (self)                                    53.10    52_247.57    52_300.67       0.9679          1.0005            1.0000        36.62
IVF-BF16-nl273-np13 (query)                              212.54       256.01       468.55       0.9723          1.0002            1.0000        36.76
IVF-BF16-nl273-np16 (query)                              212.54       299.80       512.34       0.9723          1.0002            1.0000        36.76
IVF-BF16-nl273-np23 (query)                              212.54       402.96       615.50       0.9723          1.0002            1.0000        36.76
IVF-BF16-nl273 (self)                                    212.54     3_917.66     4_130.20       0.9679          1.0005            1.0000        36.76
IVF-BF16-nl387-np19 (query)                              269.29       269.14       538.43       0.9723          1.0002            1.0000        36.81
IVF-BF16-nl387-np27 (query)                              269.29       350.65       619.94       0.9723          1.0002            1.0000        36.81
IVF-BF16-nl387 (self)                                    269.29     3_388.69     3_657.98       0.9679          1.0005            1.0000        36.81
IVF-BF16-nl547-np23 (query)                              382.79       263.08       645.87       0.9723          1.0002            1.0000        36.89
IVF-BF16-nl547-np27 (query)                              382.79       296.29       679.07       0.9723          1.0002            1.0000        36.89
IVF-BF16-nl547-np33 (query)                              382.79       338.36       721.15       0.9723          1.0002            1.0000        36.89
IVF-BF16-nl547 (self)                                    382.79     3_133.01     3_515.80       0.9679          1.0005            1.0000        36.89
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### SQ8 (IVF and exhaustive)

Uniform scalar quantisation to 8-bit codes: a per-dimension offset plus a
**single scale shared across every dimension**. That shared scale is the
load-bearing part. With `x_j = s * c_j + b_j`, a difference is
`x_j - y_j = s * (c_j - d_j)`, so the offsets cancel and the scale factors out.
The integer distance between two codes therefore preserves the exact ordering of
the float distance, which is what lets one kernel serve both index construction
and query. Per-dimension *scales* would break that; the offsets are free.

At 96 dimensions a vector goes from *96 x 32 bits = 384 bytes* to
*96 x 8 bits = 96 bytes*, a **4x reduction** plus the codebook. The codebook is
fixed overhead, so the realised saving is 3.5x at 32 dimensions and 3.9x at 128.

Whether the integer kernels also make the scan faster depends on the index
under them, and the tables below split. The **exhaustive** SQ8 scan is *slower*
than the `f32` one at 32 dimensions, by 1.3x to 1.6x, and only edges ahead at
128: one byte per dimension does not buy enough per-element work to pay for the
widening when `dim` is small. Under **IVF** it is slower as well at 32
dimensions, on nearly every matched `nlist`/`nprobe` pairing in
[the standard benchmarks](benchmarks_standard.md) and by close to 2x on the
self-query: plain IVF scores whole query batches per cell with a matrix product,
the `u8` scan does not. Take IVF-SQ8 for the memory.

Ranking is exact whilst the code-space squared distance stays inside the float's
integer range: for `f32` that means `255^2 * dim <= 2^24`, so up to 258
dimensions. Past that, distances differing by one least-significant unit out of
millions can tie. `f64` covers any realistic dimensionality, and PCA or latent
spaces sit well inside the `f32` bound anyway.

**Tunable parameters:**

- *Drop ratio*: Fraction trimmed from **each** tail of every dimension before
  the range is fixed; values outside clamp to the end codes. With one shared
  scale the widest dimension sets the resolution for all of them, so a single
  heavy-tailed dimension would otherwise starve the rest. Exposed via
  `UniformQuantParams`.
- *Calibration sample rows*: Rows sampled to estimate the tails. Auto-picks,
  capped at the dataset size.
- *Number of lists (nl)*: IVF only. Number of k-means clusters, `sqrt(n)` as a
  default.
- *Number of probes (np)*: IVF only. Typically `sqrt(nlist)` or up to 5% of
  `nlist`.

#### With 32 dimensions

<details>
<summary><b>SQ8 quantisations - Euclidean (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.74       642.94       654.67       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.74     6_305.15     6_316.89       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    17.26       988.56     1_005.81       0.9256          1.0018            1.0009         5.15
Exhaustive-SQ8 (self)                                     17.26    10_418.96    10_436.22       0.9251          1.0018            1.0009         5.15
IVF-SQ8-nl273-np13 (query)                                92.07        63.03       155.11       0.9227          1.0021            1.0010         5.76
IVF-SQ8-nl273-np16 (query)                                92.07        71.25       163.32       0.9252          1.0018            1.0009         5.76
IVF-SQ8-nl273-np23 (query)                                92.07        92.16       184.23       0.9252          1.0018            1.0009         5.76
IVF-SQ8-nl273 (self)                                      92.07       901.35       993.42       0.9249          1.0018            1.0009         5.76
IVF-SQ8-nl387-np19 (query)                                98.54        64.30       162.84       0.9243          1.0020            1.0009         5.77
IVF-SQ8-nl387-np27 (query)                                98.54        82.84       181.38       0.9257          1.0018            1.0009         5.77
IVF-SQ8-nl387 (self)                                      98.54       804.68       903.22       0.9251          1.0018            1.0009         5.77
IVF-SQ8-nl547-np23 (query)                               151.73        58.41       210.14       0.9210          1.0023            1.0011         5.79
IVF-SQ8-nl547-np27 (query)                               151.73        65.78       217.51       0.9239          1.0020            1.0010         5.79
IVF-SQ8-nl547-np33 (query)                               151.73        75.64       227.36       0.9249          1.0018            1.0009         5.79
IVF-SQ8-nl547 (self)                                     151.73       744.38       896.11       0.9250          1.0018            1.0009         5.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SQ8 quantisations - Cosine (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.90       718.96       730.86       1.0000          1.0000            1.0000        18.88
Exhaustive (self)                                         11.90     6_796.46     6_808.36       1.0000          1.0000            1.0000        18.88
Exhaustive-SQ8 (query)                                    18.87       907.66       926.53       0.7397          1.0354            1.0161         5.15
Exhaustive-SQ8 (self)                                     18.87     9_780.99     9_799.86       0.7390          1.0356            1.0159         5.15
IVF-SQ8-nl273-np13 (query)                                95.78        64.98       160.76       0.7379          1.0360            1.0158         5.76
IVF-SQ8-nl273-np16 (query)                                95.78        74.34       170.12       0.7387          1.0359            1.0157         5.76
IVF-SQ8-nl273-np23 (query)                                95.78        99.17       194.96       0.7385          1.0360            1.0157         5.76
IVF-SQ8-nl273 (self)                                      95.78       921.59     1_017.37       0.7376          1.0361            1.0155         5.76
IVF-SQ8-nl387-np19 (query)                               104.55        65.85       170.41       0.7370          1.0360            1.0159         5.77
IVF-SQ8-nl387-np27 (query)                               104.55        85.60       190.15       0.7373          1.0359            1.0158         5.77
IVF-SQ8-nl387 (self)                                     104.55       791.65       896.20       0.7360          1.0363            1.0158         5.77
IVF-SQ8-nl547-np23 (query)                               160.53        59.53       220.07       0.7386          1.0358            1.0161         5.79
IVF-SQ8-nl547-np27 (query)                               160.53        67.73       228.26       0.7395          1.0356            1.0156         5.79
IVF-SQ8-nl547-np33 (query)                               160.53        79.51       240.04       0.7397          1.0356            1.0155         5.79
IVF-SQ8-nl547 (self)                                     160.53       730.47       891.01       0.7379          1.0361            1.0154         5.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SQ8 quantisations - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.35       633.09       644.44       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.35     6_145.11     6_156.46       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    16.23       974.91       991.14       0.8146          1.0165            1.0148         5.15
Exhaustive-SQ8 (self)                                     16.23     9_698.19     9_714.42       0.8119          1.0175            1.0155         5.15
IVF-SQ8-nl273-np13 (query)                                91.61        61.21       152.82       0.8145          1.0166            1.0145         5.76
IVF-SQ8-nl273-np16 (query)                                91.61        68.11       159.72       0.8145          1.0166            1.0145         5.76
IVF-SQ8-nl273-np23 (query)                                91.61        82.95       174.57       0.8145          1.0166            1.0145         5.76
IVF-SQ8-nl273 (self)                                      91.61       810.77       902.38       0.8118          1.0175            1.0155         5.76
IVF-SQ8-nl387-np19 (query)                               104.29        61.01       165.30       0.8150          1.0165            1.0146         5.77
IVF-SQ8-nl387-np27 (query)                               104.29        73.18       177.47       0.8150          1.0165            1.0146         5.77
IVF-SQ8-nl387 (self)                                     104.29       756.77       861.06       0.8119          1.0175            1.0155         5.77
IVF-SQ8-nl547-np23 (query)                               150.15        57.20       207.35       0.8146          1.0165            1.0146         5.79
IVF-SQ8-nl547-np27 (query)                               150.15        62.08       212.23       0.8146          1.0165            1.0146         5.79
IVF-SQ8-nl547-np33 (query)                               150.15        71.50       221.65       0.8146          1.0165            1.0146         5.79
IVF-SQ8-nl547 (self)                                     150.15       678.20       828.35       0.8120          1.0175            1.0155         5.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SQ8 quantisations - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.22       655.27       666.49       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.22     6_156.66     6_167.88       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    15.01       967.71       982.72       0.7893          1.0266            1.0244         5.15
Exhaustive-SQ8 (self)                                     15.01     9_664.41     9_679.43       0.7897          1.0281            1.0258         5.15
IVF-SQ8-nl273-np13 (query)                                91.08        57.88       148.95       0.7904          1.0265            1.0243         5.76
IVF-SQ8-nl273-np16 (query)                                91.08        63.68       154.76       0.7904          1.0265            1.0243         5.76
IVF-SQ8-nl273-np23 (query)                                91.08        82.04       173.11       0.7904          1.0265            1.0243         5.76
IVF-SQ8-nl273 (self)                                      91.08       804.62       895.69       0.7901          1.0280            1.0256         5.76
IVF-SQ8-nl387-np19 (query)                               100.31        58.46       158.77       0.7899          1.0264            1.0241         5.77
IVF-SQ8-nl387-np27 (query)                               100.31        73.10       173.41       0.7899          1.0264            1.0241         5.77
IVF-SQ8-nl387 (self)                                     100.31       709.29       809.60       0.7901          1.0281            1.0256         5.77
IVF-SQ8-nl547-np23 (query)                               152.58        57.16       209.74       0.7904          1.0264            1.0242         5.79
IVF-SQ8-nl547-np27 (query)                               152.58        59.58       212.16       0.7904          1.0264            1.0242         5.79
IVF-SQ8-nl547-np33 (query)                               152.58        69.35       221.93       0.7904          1.0264            1.0242         5.79
IVF-SQ8-nl547 (self)                                     152.58       668.72       821.30       0.7903          1.0280            1.0256         5.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### More dimensions

<details>
<summary><b>SQ8 quantisations - Euclidean (LowRank - more dimensions)</b>:</summary>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        49.11     1_196.09     1_245.20       1.0000          1.0000            1.0000        73.24
Exhaustive (self)                                         49.11    11_882.04    11_931.15       1.0000          1.0000            1.0000        73.24
Exhaustive-SQ8 (query)                                    74.89     1_167.27     1_242.16       0.8798          1.0062            1.0051        18.88
Exhaustive-SQ8 (self)                                     74.89    11_695.79    11_770.68       0.8868          1.0073            1.0059        18.88
IVF-SQ8-nl273-np13 (query)                               213.09        82.65       295.74       0.8797          1.0062            1.0051        19.59
IVF-SQ8-nl273-np16 (query)                               213.09        90.39       303.48       0.8797          1.0062            1.0051        19.59
IVF-SQ8-nl273-np23 (query)                               213.09       116.95       330.04       0.8797          1.0062            1.0051        19.59
IVF-SQ8-nl273 (self)                                     213.09       944.71     1_157.80       0.8866          1.0073            1.0059        19.59
IVF-SQ8-nl387-np19 (query)                               251.91        88.02       339.93       0.8803          1.0061            1.0051        19.65
IVF-SQ8-nl387-np27 (query)                               251.91       107.05       358.96       0.8803          1.0061            1.0051        19.65
IVF-SQ8-nl387 (self)                                     251.91       851.42     1_103.32       0.8866          1.0073            1.0059        19.65
IVF-SQ8-nl547-np23 (query)                               362.99        88.34       451.33       0.8796          1.0061            1.0051        19.73
IVF-SQ8-nl547-np27 (query)                               362.99        95.33       458.31       0.8796          1.0061            1.0051        19.73
IVF-SQ8-nl547-np33 (query)                               362.99       108.97       471.96       0.8796          1.0061            1.0051        19.73
IVF-SQ8-nl547 (self)                                     362.99       833.84     1_196.83       0.8867          1.0073            1.0059        19.73
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### HNSW on SQ8 codes

An HNSW built **and** searched entirely on the uniform 8-bit codes described
above, inspired by [pyglass](https://github.com/zilliztech/pyglass). Because the
shared scale makes the integer code distance order-preserving, one kernel serves
graph construction and query alike: the graph never sees a float. The build and
the query both get faster, since everything is integer arithmetic.

The *vector store* drops 4x, but the graph edges do not compress, so the index
as a whole lands at 0.44 to 0.80 of a plain HNSW depending on `M` and
dimensionality. The ratio is worst at 32 dimensions, where the edges dominate.

The grid runs the full-precision HNSW at matched `(M, ef_construction,
ef_search)` alongside it, plus an exhaustive scan over the same codec. The
exhaustive-SQ8 row is the ceiling the graph rows work against: whatever they
lose up to it is the codec, whatever they lose beyond it is the graph.

Read the recall columns before the memory ones. At matched `(M=16, ef=200,
s=200)` the codec costs 0.07 to 0.21 recall on Euclidean, depending on the data,
and **0.26 to 0.33 on cosine**, and the graph rows sit essentially on the exhaustive-SQ8 ceiling, so
that loss is all codec. Cosine is the case to check on your own data.

**Tunable parameters:**

- *M (m)*: Connections per node per layer.
- *EF construction (ef)*: Candidate budget while wiring the graph.
- *EF search (s)*: Candidate budget at query time.
- *Drop ratio*: Tail trim on the quantiser calibration, swept separately at a
  fixed `(M=16, ef=200)`. `0.0` is the pyglass default; the non-zero settings
  are what a shared scale wants when a handful of points sit far out in one
  dimension. Sweep runs `0.0`, `1e-3` and `1e-2`.

Self is queried with `s=100`.

<details>
<summary><b>HNSW-SQ8U - Euclidean (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.22       630.82       642.05       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.22     6_145.74     6_156.96       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    15.15       971.21       986.36       0.9256          1.0018            1.0009         5.15
HNSW-M16-ef100-s50 (query)                               762.73        47.52       810.25       0.9298          1.0227            1.0000        38.52
HNSW-M16-ef100-s100 (query)                              762.73        82.59       845.32       0.9636          1.0139            1.0000        38.52
HNSW-M16-ef100-s200 (query)                              762.73       153.59       916.33       0.9828          1.0058            1.0000        38.52
HNSW-M16-ef100 (self)                                    762.73       810.83     1_573.56       0.9640          1.0144            1.0000        38.52
HNSW-M16-ef200-s50 (query)                             1_483.34        49.03     1_532.37       0.9594          1.0122            1.0000        38.52
HNSW-M16-ef200-s100 (query)                            1_483.34        88.64     1_571.98       0.9829          1.0036            1.0000        38.52
HNSW-M16-ef200-s200 (query)                            1_483.34       161.87     1_645.20       0.9921          1.0023            1.0000        38.52
HNSW-M16-ef200 (self)                                  1_483.34       833.85     2_317.19       0.9834          1.0034            1.0000        38.52
HNSW-M24-ef200-s50 (query)                             1_598.64        53.20     1_651.84       0.9701          1.0077            1.0000        47.66
HNSW-M24-ef200-s100 (query)                            1_598.64        97.14     1_695.77       0.9885          1.0031            1.0000        47.66
HNSW-M24-ef200-s200 (query)                            1_598.64       177.58     1_776.21       0.9956          1.0005            1.0000        47.66
HNSW-M24-ef200 (self)                                  1_598.64       939.48     2_538.12       0.9888          1.0031            1.0000        47.66
HNSW-M32-ef200-s50 (query)                             1_677.47        58.30     1_735.78       0.9698          1.0975            1.0000        56.80
HNSW-M32-ef200-s100 (query)                            1_677.47       103.43     1_780.91       0.9886          1.0215            1.0000        56.80
HNSW-M32-ef200-s200 (query)                            1_677.47       185.37     1_862.84       0.9957          1.0046            1.0000        56.80
HNSW-M32-ef200 (self)                                  1_677.47     1_012.76     2_690.23       0.9891          1.0192            1.0000        56.80
HNSW-SQ8U-M16-ef100-s50 (query)                          669.66        43.38       713.04       0.8787          1.0203            1.0032        26.32
HNSW-SQ8U-M16-ef100-s100 (query)                         669.66        61.67       731.33       0.9033          1.0095            1.0020        26.32
HNSW-SQ8U-M16-ef100-s200 (query)                         669.66       109.18       778.84       0.9158          1.0056            1.0014        26.32
HNSW-SQ8U-M16-ef100 (self)                               669.66       575.59     1_245.25       0.9025          1.0105            1.0020        26.32
HNSW-SQ8U-M16-ef200-s50 (query)                        1_249.08        34.12     1_283.20       0.8989          1.0121            1.0021        26.32
HNSW-SQ8U-M16-ef200-s100 (query)                       1_249.08        62.28     1_311.36       0.9151          1.0069            1.0014        26.32
HNSW-SQ8U-M16-ef200-s200 (query)                       1_249.08       115.03     1_364.11       0.9209          1.0037            1.0011        26.32
HNSW-SQ8U-M16-ef200 (self)                             1_249.08       607.20     1_856.28       0.9145          1.0069            1.0014        26.32
HNSW-SQ8U-M24-ef200-s50 (query)                        1_333.20        37.89     1_371.09       0.9065          1.0109            1.0017        35.23
HNSW-SQ8U-M24-ef200-s100 (query)                       1_333.20        68.79     1_401.99       0.9181          1.0067            1.0012        35.23
HNSW-SQ8U-M24-ef200-s200 (query)                       1_333.20       126.62     1_459.82       0.9227          1.0027            1.0010        35.23
HNSW-SQ8U-M24-ef200 (self)                             1_333.20       696.10     2_029.30       0.9178          1.0061            1.0012        35.23
HNSW-SQ8U-M32-ef200-s50 (query)                        1_376.65        40.14     1_416.79       0.9089          1.0048            1.0016        44.63
HNSW-SQ8U-M32-ef200-s100 (query)                       1_376.65        70.90     1_447.55       0.9195          1.0034            1.0012        44.63
HNSW-SQ8U-M32-ef200-s200 (query)                       1_376.65       129.31     1_505.96       0.9232          1.0025            1.0010        44.63
HNSW-SQ8U-M32-ef200 (self)                             1_376.65       695.78     2_072.43       0.9192          1.0040            1.0012        44.63
HNSW-SQ8U-drop0 (query)                                1_255.00        62.87     1_317.87       0.8939          1.0173            1.0024        26.32
HNSW-SQ8U-drop0.001 (query)                            1_356.79        63.80     1_420.59       0.9154          1.0043            1.0014        26.32
HNSW-SQ8U-drop0.01 (query)                             1_266.43        63.12     1_329.55       0.8982          1.0121            1.0018        26.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Cosine (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.78       696.37       708.15       1.0000          1.0000            1.0000        18.88
Exhaustive (self)                                         11.78     6_724.62     6_736.40       1.0000          1.0000            1.0000        18.88
Exhaustive-SQ8 (query)                                    17.21       898.90       916.11       0.7397          1.0354            1.0161         5.15
HNSW-M16-ef100-s50 (query)                               817.19        48.71       865.89       0.9354          1.0143            1.0000        39.09
HNSW-M16-ef100-s100 (query)                              817.19        85.73       902.92       0.9692          1.0080            1.0000        39.09
HNSW-M16-ef100-s200 (query)                              817.19       157.72       974.91       0.9874          1.0042            1.0000        39.09
HNSW-M16-ef100 (self)                                    817.19       852.60     1_669.79       0.9693          1.0069            1.0000        39.09
HNSW-M16-ef200-s50 (query)                             1_579.09        51.65     1_630.74       0.9644          1.0146            1.0000        39.09
HNSW-M16-ef200-s100 (query)                            1_579.09        90.91     1_670.01       0.9875          1.0062            1.0000        39.09
HNSW-M16-ef200-s200 (query)                            1_579.09       168.91     1_748.00       0.9956          1.0006            1.0000        39.09
HNSW-M16-ef200 (self)                                  1_579.09       938.71     2_517.80       0.9872          1.0081            1.0000        39.09
HNSW-M24-ef200-s50 (query)                             1_680.26        61.22     1_741.48       0.9735          1.0222            1.0000        48.23
HNSW-M24-ef200-s100 (query)                            1_680.26       101.79     1_782.05       0.9910          1.0028            1.0000        48.23
HNSW-M24-ef200-s200 (query)                            1_680.26       181.77     1_862.03       0.9971          1.0002            1.0000        48.23
HNSW-M24-ef200 (self)                                  1_680.26     1_013.59     2_693.85       0.9910          1.0025            1.0000        48.23
HNSW-M32-ef200-s50 (query)                             1_747.02        59.06     1_806.08       0.9760          1.0119            1.0000        57.37
HNSW-M32-ef200-s100 (query)                            1_747.02       105.07     1_852.09       0.9917          1.0051            1.0000        57.37
HNSW-M32-ef200-s200 (query)                            1_747.02       193.97     1_940.99       0.9974          1.0018            1.0000        57.37
HNSW-M32-ef200 (self)                                  1_747.02     1_065.46     2_812.48       0.9917          1.0040            1.0000        57.37
HNSW-SQ8U-M16-ef100-s50 (query)                          677.56        34.52       712.08       0.6832          1.0602            1.0296        26.32
HNSW-SQ8U-M16-ef100-s100 (query)                         677.56        60.99       738.54       0.7078          1.0498            1.0242        26.32
HNSW-SQ8U-M16-ef100-s200 (query)                         677.56       112.07       789.63       0.7220          1.0440            1.0208        26.32
HNSW-SQ8U-M16-ef100 (self)                               677.56       630.56     1_308.12       0.7078          1.0503            1.0241        26.32
HNSW-SQ8U-M16-ef200-s50 (query)                        1_284.71        35.08     1_319.79       0.7068          1.0462            1.0232        26.32
HNSW-SQ8U-M16-ef200-s100 (query)                       1_284.71        64.30     1_349.01       0.7236          1.0406            1.0198        26.32
HNSW-SQ8U-M16-ef200-s200 (query)                       1_284.71       117.25     1_401.96       0.7310          1.0389            1.0185        26.32
HNSW-SQ8U-M16-ef200 (self)                             1_284.71       619.85     1_904.56       0.7231          1.0416            1.0199        26.32
HNSW-SQ8U-M24-ef200-s50 (query)                        1_370.51        39.29     1_409.80       0.7176          1.0463            1.0208        35.23
HNSW-SQ8U-M24-ef200-s100 (query)                       1_370.51        71.66     1_442.17       0.7303          1.0396            1.0183        35.23
HNSW-SQ8U-M24-ef200-s200 (query)                       1_370.51       128.20     1_498.71       0.7353          1.0372            1.0174        35.23
HNSW-SQ8U-M24-ef200 (self)                             1_370.51       681.95     2_052.45       0.7297          1.0392            1.0180        35.23
HNSW-SQ8U-M32-ef200-s50 (query)                        1_419.21        41.63     1_460.85       0.7215          1.0640            1.0196        44.63
HNSW-SQ8U-M32-ef200-s100 (query)                       1_419.21        72.68     1_491.90       0.7324          1.0455            1.0176        44.63
HNSW-SQ8U-M32-ef200-s200 (query)                       1_419.21       130.60     1_549.81       0.7368          1.0376            1.0167        44.63
HNSW-SQ8U-M32-ef200 (self)                             1_419.21       731.46     2_150.67       0.7319          1.0404            1.0174        44.63
HNSW-SQ8U-drop0 (query)                                1_272.41        64.34     1_336.75       0.6648          1.0634            1.0301        26.32
HNSW-SQ8U-drop0.001 (query)                            1_295.24        63.08     1_358.32       0.7241          1.0404            1.0201        26.32
HNSW-SQ8U-drop0.01 (query)                             1_268.91        63.10     1_332.01       0.6896          1.0511            1.0259        26.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.98       624.77       636.75       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.98     6_289.10     6_301.08       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    15.53       969.49       985.02       0.8146          1.0165            1.0148         5.15
HNSW-M16-ef100-s50 (query)                               764.27        44.85       809.12       0.9650          1.4101            1.0000        38.52
HNSW-M16-ef100-s100 (query)                              764.27        81.84       846.11       0.9669          1.0782            1.0000        38.52
HNSW-M16-ef100-s200 (query)                              764.27       140.59       904.85       0.9673          1.0121            1.0000        38.52
HNSW-M16-ef100 (self)                                    764.27       749.03     1_513.29       0.9672          1.0603            1.0000        38.52
HNSW-M16-ef200-s50 (query)                             1_396.65        47.95     1_444.60       0.9983          1.0070            1.0000        38.52
HNSW-M16-ef200-s100 (query)                            1_396.65        80.60     1_477.24       0.9996          1.0069            1.0000        38.52
HNSW-M16-ef200-s200 (query)                            1_396.65       145.27     1_541.92       0.9999          1.0000            1.0000        38.52
HNSW-M16-ef200 (self)                                  1_396.65       787.14     2_183.78       0.9997          1.0031            1.0000        38.52
HNSW-M24-ef200-s50 (query)                             1_403.86        53.41     1_457.28       0.9990          1.0267            1.0000        47.66
HNSW-M24-ef200-s100 (query)                            1_403.86        86.97     1_490.84       0.9999          1.0000            1.0000        47.66
HNSW-M24-ef200-s200 (query)                            1_403.86       157.93     1_561.79       1.0000          1.0000            1.0000        47.66
HNSW-M24-ef200 (self)                                  1_403.86       850.45     2_254.31       0.9999          1.0000            1.0000        47.66
HNSW-M32-ef200-s50 (query)                             1_465.36        53.34     1_518.70       0.9993          1.0000            1.0000        56.80
HNSW-M32-ef200-s100 (query)                            1_465.36        92.59     1_557.95       0.9999          1.0000            1.0000        56.80
HNSW-M32-ef200-s200 (query)                            1_465.36       158.20     1_623.56       1.0000          1.0000            1.0000        56.80
HNSW-M32-ef200 (self)                                  1_465.36       842.05     2_307.41       0.9999          1.0000            1.0000        56.80
HNSW-SQ8U-M16-ef100-s50 (query)                          627.44        31.21       658.65       0.8138          1.0268            1.0149        26.32
HNSW-SQ8U-M16-ef100-s100 (query)                         627.44        55.48       682.92       0.8143          1.0217            1.0148        26.32
HNSW-SQ8U-M16-ef100-s200 (query)                         627.44        97.42       724.86       0.8145          1.0184            1.0148        26.32
HNSW-SQ8U-M16-ef100 (self)                               627.44       534.12     1_161.56       0.8116          1.0232            1.0156        26.32
HNSW-SQ8U-M16-ef200-s50 (query)                        1_113.44        32.99     1_146.43       0.8143          1.0166            1.0148        26.32
HNSW-SQ8U-M16-ef200-s100 (query)                       1_113.44        55.40     1_168.84       0.8145          1.0165            1.0148        26.32
HNSW-SQ8U-M16-ef200-s200 (query)                       1_113.44        97.94     1_211.38       0.8146          1.0165            1.0148        26.32
HNSW-SQ8U-M16-ef200 (self)                             1_113.44       527.37     1_640.81       0.8119          1.0175            1.0155        26.32
HNSW-SQ8U-M24-ef200-s50 (query)                        1_168.68        34.76     1_203.45       0.8143          1.0165            1.0148        35.23
HNSW-SQ8U-M24-ef200-s100 (query)                       1_168.68        60.29     1_228.97       0.8146          1.0165            1.0148        35.23
HNSW-SQ8U-M24-ef200-s200 (query)                       1_168.68       107.48     1_276.16       0.8146          1.0165            1.0148        35.23
HNSW-SQ8U-M24-ef200 (self)                             1_168.68       587.95     1_756.63       0.8119          1.0175            1.0155        35.23
HNSW-SQ8U-M32-ef200-s50 (query)                        1_185.49        43.71     1_229.20       0.8145          1.0165            1.0148        44.63
HNSW-SQ8U-M32-ef200-s100 (query)                       1_185.49        61.45     1_246.94       0.8146          1.0165            1.0148        44.63
HNSW-SQ8U-M32-ef200-s200 (query)                       1_185.49       107.55     1_293.04       0.8146          1.0165            1.0148        44.63
HNSW-SQ8U-M32-ef200 (self)                             1_185.49       591.17     1_776.66       0.8119          1.0175            1.0155        44.63
HNSW-SQ8U-drop0 (query)                                1_129.30        59.62     1_188.92       0.8081          1.0176            1.0157        26.32
HNSW-SQ8U-drop0.001 (query)                            1_120.33        54.65     1_174.98       0.8145          1.0165            1.0148        26.32
HNSW-SQ8U-drop0.01 (query)                             1_138.74        56.63     1_195.37       0.8049          1.0195            1.0163        26.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        11.11       623.08       634.19       1.0000          1.0000            1.0000        18.31
Exhaustive (self)                                         11.11     6_102.25     6_113.36       1.0000          1.0000            1.0000        18.31
Exhaustive-SQ8 (query)                                    14.95       968.81       983.76       0.7893          1.0266            1.0244         5.15
HNSW-M16-ef100-s50 (query)                               842.28        51.21       893.50       0.9981          1.0001            1.0000        38.52
HNSW-M16-ef100-s100 (query)                              842.28        93.06       935.34       0.9998          1.0000            1.0000        38.52
HNSW-M16-ef100-s200 (query)                              842.28       163.76     1_006.05       1.0000          1.0000            1.0000        38.52
HNSW-M16-ef100 (self)                                    842.28       885.90     1_728.19       0.9998          1.0000            1.0000        38.52
HNSW-M16-ef200-s50 (query)                             1_493.79        56.37     1_550.16       0.9987          1.0001            1.0000        38.52
HNSW-M16-ef200-s100 (query)                            1_493.79        92.75     1_586.54       0.9999          1.0000            1.0000        38.52
HNSW-M16-ef200-s200 (query)                            1_493.79       165.68     1_659.48       1.0000          1.0000            1.0000        38.52
HNSW-M16-ef200 (self)                                  1_493.79       918.03     2_411.82       0.9999          1.0000            1.0000        38.52
HNSW-M24-ef200-s50 (query)                             1_574.32        57.90     1_632.22       0.9994          1.0000            1.0000        47.66
HNSW-M24-ef200-s100 (query)                            1_574.32       100.88     1_675.20       1.0000          1.0000            1.0000        47.66
HNSW-M24-ef200-s200 (query)                            1_574.32       176.27     1_750.59       1.0000          1.0000            1.0000        47.66
HNSW-M24-ef200 (self)                                  1_574.32       984.48     2_558.80       1.0000          1.0000            1.0000        47.66
HNSW-M32-ef200-s50 (query)                             1_644.62        61.80     1_706.43       0.9995          1.0000            1.0000        56.80
HNSW-M32-ef200-s100 (query)                            1_644.62       104.24     1_748.86       1.0000          1.0000            1.0000        56.80
HNSW-M32-ef200-s200 (query)                            1_644.62       182.05     1_826.68       1.0000          1.0000            1.0000        56.80
HNSW-M32-ef200 (self)                                  1_644.62     1_021.69     2_666.31       1.0000          1.0000            1.0000        56.80
HNSW-SQ8U-M16-ef100-s50 (query)                          704.25        34.57       738.82       0.7888          1.0267            1.0245        26.32
HNSW-SQ8U-M16-ef100-s100 (query)                         704.25        60.42       764.67       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-ef100-s200 (query)                         704.25       113.32       817.57       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-ef100 (self)                               704.25       607.03     1_311.28       0.7896          1.0282            1.0258        26.32
HNSW-SQ8U-M16-ef200-s50 (query)                        1_243.17        33.74     1_276.91       0.7891          1.0267            1.0245        26.32
HNSW-SQ8U-M16-ef200-s100 (query)                       1_243.17        62.82     1_306.00       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-ef200-s200 (query)                       1_243.17       114.95     1_358.12       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-ef200 (self)                             1_243.17       604.87     1_848.05       0.7897          1.0282            1.0258        26.32
HNSW-SQ8U-M24-ef200-s50 (query)                        1_306.12        38.66     1_344.78       0.7891          1.0267            1.0244        35.23
HNSW-SQ8U-M24-ef200-s100 (query)                       1_306.12        71.96     1_378.08       0.7893          1.0266            1.0244        35.23
HNSW-SQ8U-M24-ef200-s200 (query)                       1_306.12       129.48     1_435.60       0.7893          1.0266            1.0244        35.23
HNSW-SQ8U-M24-ef200 (self)                             1_306.12       687.94     1_994.06       0.7897          1.0281            1.0258        35.23
HNSW-SQ8U-M32-ef200-s50 (query)                        1_319.88        39.78     1_359.66       0.7892          1.0266            1.0244        44.63
HNSW-SQ8U-M32-ef200-s100 (query)                       1_319.88        71.48     1_391.37       0.7893          1.0266            1.0244        44.63
HNSW-SQ8U-M32-ef200-s200 (query)                       1_319.88       127.89     1_447.77       0.7893          1.0266            1.0244        44.63
HNSW-SQ8U-M32-ef200 (self)                             1_319.88       697.52     2_017.40       0.7897          1.0281            1.0258        44.63
HNSW-SQ8U-drop0 (query)                                1_238.30        62.70     1_301.01       0.7860          1.0279            1.0254        26.32
HNSW-SQ8U-drop0.001 (query)                            1_245.95        64.99     1_310.93       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-drop0.01 (query)                             1_238.51        61.56     1_300.06       0.7830          1.0294            1.0262        26.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Euclidean (NN embeddings; more dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        48.66     1_280.26     1_328.92       1.0000          1.0000            1.0000        73.24
Exhaustive (self)                                         48.66    12_484.12    12_532.78       1.0000          1.0000            1.0000        73.24
Exhaustive-SQ8 (query)                                    74.19     1_215.62     1_289.81       0.9341          1.0074            1.0036        18.88
HNSW-M16-ef100-s50 (query)                             1_294.39        76.87     1_371.26       0.9934          1.0297            1.0000        93.45
HNSW-M16-ef100-s100 (query)                            1_294.39       129.72     1_424.11       0.9955          1.0175            1.0000        93.45
HNSW-M16-ef100-s200 (query)                            1_294.39       234.35     1_528.74       0.9973          1.0073            1.0000        93.45
HNSW-M16-ef100 (self)                                  1_294.39     1_262.21     2_556.60       0.9955          1.0179            1.0000        93.45
HNSW-M16-ef200-s50 (query)                             2_349.23        80.46     2_429.69       0.9954          1.0292            1.0000        93.45
HNSW-M16-ef200-s100 (query)                            2_349.23       137.41     2_486.63       0.9978          1.0129            1.0000        93.45
HNSW-M16-ef200-s200 (query)                            2_349.23       239.78     2_589.01       0.9989          1.0049            1.0000        93.45
HNSW-M16-ef200 (self)                                  2_349.23     1_326.27     3_675.49       0.9978          1.0135            1.0000        93.45
HNSW-M24-ef200-s50 (query)                             2_505.56        83.72     2_589.29       0.9975          1.0171            1.0000       102.59
HNSW-M24-ef200-s100 (query)                            2_505.56       142.39     2_647.95       0.9987          1.0081            1.0000       102.59
HNSW-M24-ef200-s200 (query)                            2_505.56       251.94     2_757.50       0.9994          1.0030            1.0000       102.59
HNSW-M24-ef200 (self)                                  2_505.56     1_407.09     3_912.65       0.9986          1.0088            1.0000       102.59
HNSW-M32-ef200-s50 (query)                             2_562.78        84.67     2_647.45       0.9988          1.0077            1.0000       111.73
HNSW-M32-ef200-s100 (query)                            2_562.78       145.21     2_708.00       0.9996          1.0018            1.0000       111.73
HNSW-M32-ef200-s200 (query)                            2_562.78       253.87     2_816.65       0.9998          1.0005            1.0000       111.73
HNSW-M32-ef200 (self)                                  2_562.78     1_406.88     3_969.67       0.9993          1.0037            1.0000       111.73
HNSW-SQ8U-M16-ef100-s50 (query)                          680.39        29.52       709.91       0.9281          1.0391            1.0038        40.05
HNSW-SQ8U-M16-ef100-s100 (query)                         680.39        51.59       731.98       0.9301          1.0240            1.0038        40.05
HNSW-SQ8U-M16-ef100-s200 (query)                         680.39        96.12       776.51       0.9317          1.0158            1.0038        40.05
HNSW-SQ8U-M16-ef100 (self)                               680.39       491.63     1_172.02       0.9299          1.0256            1.0038        40.05
HNSW-SQ8U-M16-ef200-s50 (query)                        1_222.89        30.11     1_252.99       0.9307          1.0287            1.0037        40.05
HNSW-SQ8U-M16-ef200-s100 (query)                       1_222.89        53.45     1_276.33       0.9326          1.0147            1.0036        40.05
HNSW-SQ8U-M16-ef200-s200 (query)                       1_222.89        98.34     1_321.22       0.9333          1.0107            1.0036        40.05
HNSW-SQ8U-M16-ef200 (self)                             1_222.89       503.95     1_726.84       0.9324          1.0156            1.0037        40.05
HNSW-SQ8U-M24-ef200-s50 (query)                        1_284.12        33.18     1_317.30       0.9321          1.0195            1.0036        48.96
HNSW-SQ8U-M24-ef200-s100 (query)                       1_284.12        57.41     1_341.54       0.9328          1.0149            1.0036        48.96
HNSW-SQ8U-M24-ef200-s200 (query)                       1_284.12       105.06     1_389.19       0.9337          1.0089            1.0036        48.96
HNSW-SQ8U-M24-ef200 (self)                             1_284.12       545.11     1_829.23       0.9328          1.0134            1.0036        48.96
HNSW-SQ8U-M32-ef200-s50 (query)                        1_315.37        33.02     1_348.40       0.9332          1.0123            1.0036        58.36
HNSW-SQ8U-M32-ef200-s100 (query)                       1_315.37        60.12     1_375.49       0.9336          1.0100            1.0036        58.36
HNSW-SQ8U-M32-ef200-s200 (query)                       1_315.37       102.50     1_417.87       0.9339          1.0078            1.0036        58.36
HNSW-SQ8U-M32-ef200 (self)                             1_315.37       540.67     1_856.05       0.9334          1.0104            1.0036        58.36
HNSW-SQ8U-drop0 (query)                                1_244.33        59.90     1_304.23       0.8642          1.0410            1.0221        40.05
HNSW-SQ8U-drop0.001 (query)                            1_220.85        53.53     1_274.38       0.9323          1.0208            1.0036        40.05
HNSW-SQ8U-drop0.01 (query)                             1_214.47        54.05     1_268.52       0.9322          1.0390            1.0020        40.05
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>HNSW-SQ8U - Cosine (NN embeddings; more dimensions)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 128D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        49.78     1_290.81     1_340.59       1.0000          1.0000            1.0000        73.81
Exhaustive (self)                                         49.78    13_032.38    13_082.16       1.0000          1.0000            1.0000        73.81
Exhaustive-SQ8 (query)                                    80.96     1_233.06     1_314.01       0.6675          1.3471            1.1612        18.88
HNSW-M16-ef100-s50 (query)                             1_174.39        66.08     1_240.47       0.9952          1.0683            1.0000        94.02
HNSW-M16-ef100-s100 (query)                            1_174.39       112.08     1_286.47       0.9973          1.0249            1.0000        94.02
HNSW-M16-ef100-s200 (query)                            1_174.39       202.11     1_376.50       0.9981          1.0113            1.0000        94.02
HNSW-M16-ef100 (self)                                  1_174.39     1_069.51     2_243.91       0.9971          1.0310            1.0000        94.02
HNSW-M16-ef200-s50 (query)                             2_195.70        68.22     2_263.92       0.9925          1.1512            1.0000        94.02
HNSW-M16-ef200-s100 (query)                            2_195.70       116.84     2_312.54       0.9958          1.0784            1.0000        94.02
HNSW-M16-ef200-s200 (query)                            2_195.70       209.23     2_404.93       0.9980          1.0294            1.0000        94.02
HNSW-M16-ef200 (self)                                  2_195.70     1_132.15     3_327.85       0.9957          1.0805            1.0000        94.02
HNSW-M24-ef200-s50 (query)                             2_300.02        78.96     2_378.98       0.9982          1.0243            1.0000       103.16
HNSW-M24-ef200-s100 (query)                            2_300.02       120.87     2_420.89       0.9989          1.0169            1.0000       103.16
HNSW-M24-ef200-s200 (query)                            2_300.02       222.91     2_522.93       0.9995          1.0077            1.0000       103.16
HNSW-M24-ef200 (self)                                  2_300.02     1_179.81     3_479.82       0.9991          1.0112            1.0000       103.16
HNSW-M32-ef200-s50 (query)                             2_371.68        73.12     2_444.80       0.9988          1.0259            1.0000       112.31
HNSW-M32-ef200-s100 (query)                            2_371.68       121.99     2_493.68       0.9994          1.0118            1.0000       112.31
HNSW-M32-ef200-s200 (query)                            2_371.68       217.98     2_589.66       0.9997          1.0053            1.0000       112.31
HNSW-M32-ef200 (self)                                  2_371.68     1_193.26     3_564.94       0.9993          1.0151            1.0000       112.31
HNSW-SQ8U-M16-ef100-s50 (query)                          656.52        29.57       686.09       0.6641          1.4007            1.1636        40.05
HNSW-SQ8U-M16-ef100-s100 (query)                         656.52        49.54       706.06       0.6656          1.3759            1.1624        40.05
HNSW-SQ8U-M16-ef100-s200 (query)                         656.52        89.27       745.79       0.6664          1.3599            1.1621        40.05
HNSW-SQ8U-M16-ef100 (self)                               656.52       463.93     1_120.45       0.6651          1.3812            1.1633        40.05
HNSW-SQ8U-M16-ef200-s50 (query)                        1_172.66        29.49     1_202.15       0.6648          1.3962            1.1632        40.05
HNSW-SQ8U-M16-ef200-s100 (query)                       1_172.66        50.97     1_223.63       0.6659          1.3755            1.1624        40.05
HNSW-SQ8U-M16-ef200-s200 (query)                       1_172.66        92.17     1_264.83       0.6665          1.3638            1.1620        40.05
HNSW-SQ8U-M16-ef200 (self)                             1_172.66       474.52     1_647.18       0.6658          1.3756            1.1625        40.05
HNSW-SQ8U-M24-ef200-s50 (query)                        1_245.00        32.41     1_277.41       0.6666          1.3628            1.1617        48.96
HNSW-SQ8U-M24-ef200-s100 (query)                       1_245.00        55.11     1_300.12       0.6671          1.3533            1.1614        48.96
HNSW-SQ8U-M24-ef200-s200 (query)                       1_245.00        97.81     1_342.81       0.6673          1.3518            1.1614        48.96
HNSW-SQ8U-M24-ef200 (self)                             1_245.00       509.55     1_754.55       0.6666          1.3614            1.1619        48.96
HNSW-SQ8U-M32-ef200-s50 (query)                        1_281.78        34.11     1_315.89       0.6663          1.3705            1.1620        58.36
HNSW-SQ8U-M32-ef200-s100 (query)                       1_281.78        55.77     1_337.55       0.6667          1.3575            1.1617        58.36
HNSW-SQ8U-M32-ef200-s200 (query)                       1_281.78        99.07     1_380.85       0.6672          1.3508            1.1614        58.36
HNSW-SQ8U-M32-ef200 (self)                             1_281.78       528.37     1_810.14       0.6668          1.3581            1.1617        58.36
HNSW-SQ8U-drop0 (query)                                1_198.28        50.70     1_248.98       0.6188          1.5411            1.2374        40.05
HNSW-SQ8U-drop0.001 (query)                            1_182.10        52.80     1_234.90       0.6654          1.3853            1.1624        40.05
HNSW-SQ8U-drop0.01 (query)                             1_171.63        49.58     1_221.21       0.6788          1.3455            1.1504        40.05
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### ZoomSQ8 (IVF and HNSW)

Built for one job: **big-N, low-D**. Think a PCA or latent embedding of a few
million cells in 32 to 64 dimensions, where you need the kNN graph and memory
is what binds. Most of the quantisation literature targets 96 dimensions and
up, where 4 bits per dimension is already 48 bytes and a rerank from disk is
assumed. Down at 32 dimensions there's little to compress away, so every bit
has to count.

The SQ8 grid above spans the whole dataset, from one population to the next.
Neighbours in a single-cell embedding differ by a tiny fraction of that span,
so most of the byte goes on range nobody's local ranking ever uses. ZoomSQ8
zooms the grid in on each k-means cell instead: codes are the residual to the
cell's centroid, `u = round((x - mu_c) / s_c)`, with **one step size per
cell**, set from the cell's own residual spread. The cell id comes free with
the IVF layout. Vectors that don't fit their cell's grid are stored exactly as
escapes rather than clipped (about 0.3% of them on Tahoe). Residuals inside a
cell are close to white, so one step for every dimension is the right
allocation, and spending more bits on the top PCs buys nothing measurable.

Two indices wrap the codec. **IVF-ZoomSQ8** probes cells and scores the codes
directly; batched queries and the self-kNN widen each cell's codes to `f32` and
run them through one GEMM. **HNSW-ZoomSQ8** builds the graph on exact
distances and walks it on the codes, optionally with the query rounded to `i16`
(the `i16` rows). The grid runs each one next to its global-grid counterpart,
IVF-SQ8 and HNSW-SQ8U, over the same cells, probes and `ef_search`, so the
recall gap is the codec and nothing else.

The case for it gets stronger with N. A global grid's range is fixed by the
data, but cells shrink as `nlist` grows, so the zoomed step tracks the local
density. On Tahoe, at a fixed ~490 points per cell, ZoomSQ8's recall stayed
flat from 300k to 2.86M cells while global SQ8's fell; the gain grew from 1.9
to 2.7 effective bits per dimension. On the full 2.86M self-kNN, IVF-ZoomSQ8
reaches 0.969 recall against IVF-SQ8's 0.890 at nprobe 32, at 36 bytes per
vector against 48. The [single-cell benchmark](benchmarks_single_cell.md) puts
the ZoomSQ8 arms next to float IVF, HNSW and the GPU paths on the same data.

What it won't do:

- **Recall plateaus around 0.97** on Tahoe: nprobe 16 to 32 moves it by
  0.001. The likely culprit is a true neighbour in the next cell being scored
  on a different grid, which more probes don't fix. Need 0.99? Use float IVF.
- **Past 64 dimensions** it was neither designed nor tested. At 128 and up,
  RaBitQ and PQ are the compressors built for the job.
- **The HNSW variant pays a full HNSW build** plus k-means. On a single-cell
  self-kNN it's the IVF variant you want.

**Tunable parameters:**

- *Number of lists (nl)*: k-means cells, `sqrt(n)` as a default. More cells
  means a tighter zoom, at the usual IVF probe cost.
- *Number of probes (np)*: IVF only. As for IVF-SQ8.
- *ef_search*: HNSW only. As for HNSW-SQ8U.
- *i16 query*: HNSW only, set at build. Rounds the query into the cell's code
  units so the walk stays in integers. Same recall on Tahoe, faster walk.

#### With 32 dimensions

<details>
<summary><b>ZoomSQ8 - Euclidean (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                 98.45        31.11       129.56       0.7586          1.0240            1.0122         5.77
IVF-ZoomSQ8-nl387-np5 (query)                             98.59        28.64       127.24       0.7835          1.0224            1.0104         5.23
IVF-SQ8-nl387-np10 (query)                                98.45        43.35       141.80       0.8858          1.0066            1.0022         5.77
IVF-ZoomSQ8-nl387-np10 (query)                            98.59        35.07       133.66       0.9270          1.0049            1.0001         5.23
IVF-SQ8-nl387-np20 (query)                                98.45        67.00       165.45       0.9248          1.0019            1.0009         5.77
IVF-ZoomSQ8-nl387-np20 (query)                            98.59        37.02       135.61       0.9773          1.0002            1.0000         5.23
IVF-SQ8-nl387-np38 (query)                                98.45       109.63       208.08       0.9257          1.0018            1.0009         5.77
IVF-ZoomSQ8-nl387-np38 (query)                            98.59        50.51       149.10       0.9787          1.0001            1.0000         5.23
IVF-SQ8-nl387 (self)                                      98.45       639.45       737.90       0.9237          1.0020            1.0009         5.77
IVF-ZoomSQ8-nl387 (self)                                  98.59       316.34       414.93       0.9729          1.0003            1.0000         5.23
HNSW-SQ8U-M16-s50 (query)                              1_251.64        34.39     1_286.03       0.8990          1.0122            1.0021        26.32
HNSW-SQ8U-M16-s100 (query)                             1_251.64        63.39     1_315.03       0.9147          1.0062            1.0014        26.32
HNSW-SQ8U-M16-s200 (query)                             1_251.64       116.00     1_367.64       0.9205          1.0036            1.0012        26.32
HNSW-SQ8U-M16 (self)                                   1_251.64       604.94     1_856.58       0.9144          1.0065            1.0014        26.32
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_621.12        54.97     1_676.09       0.9431          1.0314            1.0001        27.55
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_621.12        94.59     1_715.71       0.9643          1.0126            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_621.12       166.42     1_787.54       0.9725          1.0017            1.0000        27.55
HNSW-ZoomSQ8-f32-M16 (self)                            1_621.12       938.77     2_559.89       0.9611          1.0167            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_597.67        39.89     1_637.56       0.9446          1.0146            1.0001        27.55
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_597.67        71.11     1_668.78       0.9648          1.0050            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_597.67       128.90     1_726.57       0.9723          1.0032            1.0000        27.55
HNSW-ZoomSQ8-i16-M16 (self)                            1_597.67       695.79     2_293.46       0.9620          1.0040            1.0000        27.55
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>ZoomSQ8 - Cosine (Gaussian)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                110.23        31.90       142.13       0.6379          1.0553            1.0393         5.77
IVF-ZoomSQ8-nl387-np5 (query)                            105.82        28.62       134.44       0.7940          1.0217            1.0105         5.23
IVF-SQ8-nl387-np10 (query)                               110.23        44.46       154.69       0.7163          1.0397            1.0212         5.77
IVF-ZoomSQ8-nl387-np10 (query)                           105.82        31.54       137.37       0.9301          1.0048            1.0001         5.23
IVF-SQ8-nl387-np20 (query)                               110.23        67.68       177.91       0.7371          1.0360            1.0158         5.77
IVF-ZoomSQ8-nl387-np20 (query)                           105.82        44.63       150.45       0.9785          1.0002            1.0000         5.23
IVF-SQ8-nl387-np38 (query)                               110.23       113.60       223.83       0.7373          1.0359            1.0158         5.77
IVF-ZoomSQ8-nl387-np38 (query)                           105.82        63.11       168.93       0.9798          1.0001            1.0000         5.23
IVF-SQ8-nl387 (self)                                     110.23       623.10       733.33       0.7357          1.0364            1.0159         5.77
IVF-ZoomSQ8-nl387 (self)                                 105.82       327.81       433.63       0.9745          1.0003            1.0000         5.23
HNSW-SQ8U-M16-s50 (query)                              1_322.68        35.28     1_357.97       0.7074          1.0464            1.0231        26.32
HNSW-SQ8U-M16-s100 (query)                             1_322.68        63.97     1_386.65       0.7241          1.0409            1.0200        26.32
HNSW-SQ8U-M16-s200 (query)                             1_322.68       127.17     1_449.85       0.7313          1.0385            1.0185        26.32
HNSW-SQ8U-M16 (self)                                   1_322.68       615.26     1_937.95       0.7234          1.0424            1.0199        26.32
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_654.68        54.57     1_709.24       0.9504          1.0087            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_654.68        95.63     1_750.31       0.9698          1.0041            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_654.68       166.97     1_821.65       0.9761          1.0027            1.0000        27.55
HNSW-ZoomSQ8-f32-M16 (self)                            1_654.68       951.62     2_606.29       0.9667          1.0042            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_643.40        41.47     1_684.87       0.9504          1.0111            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_643.40        73.07     1_716.47       0.9698          1.0057            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_643.40       130.67     1_774.07       0.9759          1.0049            1.0000        27.55
HNSW-ZoomSQ8-i16-M16 (self)                            1_643.40       708.57     2_351.97       0.9667          1.0046            1.0000        27.55
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>ZoomSQ8 - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                101.24        32.40       133.64       0.8131          1.0170            1.0150         5.77
IVF-ZoomSQ8-nl387-np5 (query)                             97.22        24.35       121.57       0.9788          1.0007            1.0000         5.23
IVF-SQ8-nl387-np10 (query)                               101.24        44.89       146.13       0.8149          1.0166            1.0147         5.77
IVF-ZoomSQ8-nl387-np10 (query)                            97.22        30.74       127.97       0.9837          1.0001            1.0000         5.23
IVF-SQ8-nl387-np20 (query)                               101.24        61.39       162.63       0.8150          1.0165            1.0146         5.77
IVF-ZoomSQ8-nl387-np20 (query)                            97.22        34.28       131.50       0.9839          1.0001            1.0000         5.23
IVF-SQ8-nl387-np38 (query)                               101.24        94.80       196.04       0.8150          1.0165            1.0146         5.77
IVF-ZoomSQ8-nl387-np38 (query)                            97.22        51.14       148.36       0.9839          1.0001            1.0000         5.23
IVF-SQ8-nl387 (self)                                     101.24       595.52       696.76       0.8119          1.0175            1.0155         5.77
IVF-ZoomSQ8-nl387 (self)                                  97.22       272.40       369.62       0.9797          1.0001            1.0000         5.23
HNSW-SQ8U-M16-s50 (query)                              1_112.73        31.86     1_144.59       0.8123          5.2502            1.0149        26.32
HNSW-SQ8U-M16-s100 (query)                             1_112.73        55.61     1_168.34       0.8146          1.0165            1.0148        26.32
HNSW-SQ8U-M16-s200 (query)                             1_112.73       100.41     1_213.14       0.8146          1.0165            1.0148        26.32
HNSW-SQ8U-M16 (self)                                   1_112.73       549.26     1_661.99       0.8119          1.0175            1.0155        26.32
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_406.01        46.78     1_452.79       0.9827          1.0002            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_406.01        78.21     1_484.22       0.9838          1.0001            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_406.01       133.33     1_539.34       0.9839          1.0001            1.0000        27.55
HNSW-ZoomSQ8-f32-M16 (self)                            1_406.01       771.68     2_177.69       0.9795          1.0048            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_399.66        37.08     1_436.75       0.9827          1.0002            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_399.66        63.58     1_463.24       0.9837          1.0001            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_399.66       108.43     1_508.10       0.9838          1.0001            1.0000        27.55
HNSW-ZoomSQ8-i16-M16 (self)                            1_399.66       607.86     2_007.52       0.9795          1.0027            1.0000        27.55
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>ZoomSQ8 - Euclidean (LowRank)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                100.34        31.86       132.20       0.7686          1.0338            1.0302         5.77
IVF-ZoomSQ8-nl387-np5 (query)                            118.70        25.73       144.43       0.9310          1.0083            1.0003         5.23
IVF-SQ8-nl387-np10 (query)                               100.34        44.44       144.77       0.7894          1.0266            1.0242         5.77
IVF-ZoomSQ8-nl387-np10 (query)                           118.70        28.93       147.63       0.9858          1.0003            1.0000         5.23
IVF-SQ8-nl387-np20 (query)                               100.34        59.57       159.91       0.7899          1.0264            1.0241         5.77
IVF-ZoomSQ8-nl387-np20 (query)                           118.70        39.72       158.42       0.9876          1.0001            1.0000         5.23
IVF-SQ8-nl387-np38 (query)                               100.34        97.78       198.12       0.7899          1.0264            1.0241         5.77
IVF-ZoomSQ8-nl387-np38 (query)                           118.70        49.97       168.67       0.9876          1.0001            1.0000         5.23
IVF-SQ8-nl387 (self)                                     100.34       570.15       670.49       0.7901          1.0281            1.0256         5.77
IVF-ZoomSQ8-nl387 (self)                                 118.70       287.14       405.84       0.9845          1.0001            1.0000         5.23
HNSW-SQ8U-M16-s50 (query)                              1_241.71        34.31     1_276.02       0.7889          1.0267            1.0245        26.32
HNSW-SQ8U-M16-s100 (query)                             1_241.71        62.49     1_304.20       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16-s200 (query)                             1_241.71       115.93     1_357.64       0.7893          1.0266            1.0244        26.32
HNSW-SQ8U-M16 (self)                                   1_241.71       615.76     1_857.47       0.7897          1.0281            1.0258        26.32
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_594.58        51.09     1_645.67       0.9865          1.0001            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_594.58        90.05     1_684.64       0.9876          1.0001            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_594.58       158.93     1_753.51       0.9876          1.0001            1.0000        27.55
HNSW-ZoomSQ8-f32-M16 (self)                            1_594.58       883.41     2_477.99       0.9844          1.0001            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_608.92        38.82     1_647.74       0.9864          1.0001            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_608.92        69.92     1_678.84       0.9875          1.0001            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_608.92       129.81     1_738.73       0.9876          1.0001            1.0000        27.55
HNSW-ZoomSQ8-i16-M16 (self)                            1_608.92       676.00     2_284.92       0.9844          1.0001            1.0000        27.55
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>ZoomSQ8 - Euclidean (NN embeddings)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 32D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                100.55        31.66       132.21       0.9034          1.0161            1.0081         5.77
IVF-ZoomSQ8-nl387-np5 (query)                            100.61        27.59       128.20       0.9614          1.0073            1.0000         5.23
IVF-SQ8-nl387-np10 (query)                               100.55        46.09       146.63       0.9179          1.0098            1.0055         5.77
IVF-ZoomSQ8-nl387-np10 (query)                           100.61        31.27       131.88       0.9828          1.0008            1.0000         5.23
IVF-SQ8-nl387-np20 (query)                               100.55        77.72       178.26       0.9195          1.0092            1.0052         5.77
IVF-ZoomSQ8-nl387-np20 (query)                           100.61        40.75       141.36       0.9852          1.0002            1.0000         5.23
IVF-SQ8-nl387-np38 (query)                               100.55       136.71       237.26       0.9196          1.0092            1.0051         5.77
IVF-ZoomSQ8-nl387-np38 (query)                           100.61        61.95       162.56       0.9854          1.0002            1.0000         5.23
IVF-SQ8-nl387 (self)                                     100.55       741.95       842.50       0.9195          1.0095            1.0053         5.77
IVF-ZoomSQ8-nl387 (self)                                 100.61       333.00       433.61       0.9804          1.0004            1.0000         5.23
HNSW-SQ8U-M16-s50 (query)                              1_131.39        25.86     1_157.24       0.9197          1.0092            1.0053        26.32
HNSW-SQ8U-M16-s100 (query)                             1_131.39        47.58     1_178.97       0.9197          1.0092            1.0053        26.32
HNSW-SQ8U-M16-s200 (query)                             1_131.39        88.62     1_220.01       0.9197          1.0092            1.0053        26.32
HNSW-SQ8U-M16 (self)                                   1_131.39       460.24     1_591.63       0.9198          1.0094            1.0052        26.32
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_429.84        39.20     1_469.03       0.9854          1.0002            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_429.84        67.44     1_497.28       0.9854          1.0002            1.0000        27.55
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_429.84       124.60     1_554.43       0.9854          1.0002            1.0000        27.55
HNSW-ZoomSQ8-f32-M16 (self)                            1_429.84       665.61     2_095.45       0.9806          1.0003            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_421.43        32.24     1_453.67       0.9854          1.0002            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_421.43        54.76     1_476.19       0.9854          1.0002            1.0000        27.55
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_421.43        99.13     1_520.57       0.9854          1.0002            1.0000        27.55
HNSW-ZoomSQ8-i16-M16 (self)                            1_421.43       526.48     1_947.91       0.9806          1.0003            1.0000        27.55
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### With 64 dimensions

<details>
<summary><b>ZoomSQ8 - Euclidean (Correlated)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 64D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                153.13        32.21       185.34       0.7899          1.0143            1.0131        10.40
IVF-ZoomSQ8-nl387-np5 (query)                            150.90        31.17       182.07       0.9760          1.0008            1.0000         9.94
IVF-SQ8-nl387-np10 (query)                               153.13        42.85       195.98       0.7931          1.0137            1.0128        10.40
IVF-ZoomSQ8-nl387-np10 (query)                           150.90        42.36       193.26       0.9839          1.0001            1.0000         9.94
IVF-SQ8-nl387-np20 (query)                               153.13        57.54       210.67       0.7933          1.0137            1.0127        10.40
IVF-ZoomSQ8-nl387-np20 (query)                           150.90        52.23       203.12       0.9842          1.0001            1.0000         9.94
IVF-SQ8-nl387-np38 (query)                               153.13        80.17       233.30       0.7933          1.0137            1.0127        10.40
IVF-ZoomSQ8-nl387-np38 (query)                           150.90        64.31       215.21       0.9842          1.0001            1.0000         9.94
IVF-SQ8-nl387 (self)                                     153.13       524.67       677.80       0.7909          1.0142            1.0133        10.40
IVF-ZoomSQ8-nl387 (self)                                 150.90       414.70       565.60       0.9804          1.0001            1.0000         9.94
HNSW-SQ8U-M16-s50 (query)                              1_184.88        33.59     1_218.46       0.7915          1.0229            1.0129        30.90
HNSW-SQ8U-M16-s100 (query)                             1_184.88        57.77     1_242.64       0.7927          1.0138            1.0128        30.90
HNSW-SQ8U-M16-s200 (query)                             1_184.88       106.27     1_291.15       0.7928          1.0138            1.0127        30.90
HNSW-SQ8U-M16 (self)                                   1_184.88       549.78     1_734.65       0.7907          1.0148            1.0133        30.90
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_815.38        73.95     1_889.33       0.9799          1.0008            1.0000        32.29
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_815.38       120.00     1_935.39       0.9833          1.0003            1.0000        32.29
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_815.38       197.91     2_013.29       0.9840          1.0001            1.0000        32.29
HNSW-ZoomSQ8-f32-M16 (self)                            1_815.38     1_177.62     2_993.00       0.9798          1.0003            1.0000        32.29
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_820.17        40.49     1_860.66       0.9804          1.0004            1.0000        32.29
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_820.17        68.82     1_888.99       0.9835          1.0001            1.0000        32.29
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_820.17       119.46     1_939.64       0.9840          1.0001            1.0000        32.29
HNSW-ZoomSQ8-i16-M16 (self)                            1_820.17       668.97     2_489.14       0.9798          1.0002            1.0000        32.29
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>ZoomSQ8 - Euclidean (NN embeddings)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 150k samples, 64D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
IVF-SQ8-nl387-np5 (query)                                158.20        31.62       189.82       0.9180          1.0126            1.0062        10.40
IVF-ZoomSQ8-nl387-np5 (query)                            165.29        32.83       198.12       0.9691          1.0053            1.0000         9.96
IVF-SQ8-nl387-np10 (query)                               158.20        44.62       202.82       0.9289          1.0079            1.0042        10.40
IVF-ZoomSQ8-nl387-np10 (query)                           165.29        43.00       208.29       0.9848          1.0005            1.0000         9.96
IVF-SQ8-nl387-np20 (query)                               158.20        73.34       231.54       0.9298          1.0076            1.0040        10.40
IVF-ZoomSQ8-nl387-np20 (query)                           165.29        55.15       220.44       0.9860          1.0002            1.0000         9.96
IVF-SQ8-nl387-np38 (query)                               158.20       124.36       282.56       0.9299          1.0076            1.0040        10.40
IVF-ZoomSQ8-nl387-np38 (query)                           165.29        95.38       260.67       0.9862          1.0002            1.0000         9.96
IVF-SQ8-nl387 (self)                                     158.20       686.19       844.39       0.9303          1.0077            1.0040        10.40
IVF-ZoomSQ8-nl387 (self)                                 165.29       488.48       653.77       0.9822          1.0004            1.0000         9.96
HNSW-SQ8U-M16-s50 (query)                              1_139.08        26.86     1_165.94       0.9283          1.0105            1.0041        30.90
HNSW-SQ8U-M16-s100 (query)                             1_139.08        50.07     1_189.15       0.9286          1.0085            1.0041        30.90
HNSW-SQ8U-M16-s200 (query)                             1_139.08        90.06     1_229.14       0.9288          1.0078            1.0041        30.90
HNSW-SQ8U-M16 (self)                                   1_139.08       460.89     1_599.97       0.9285          1.0092            1.0042        30.90
HNSW-ZoomSQ8-f32-M16-s50 (query)                       1_752.38        59.83     1_812.21       0.9852          1.0036            1.0000        32.32
HNSW-ZoomSQ8-f32-M16-s100 (query)                      1_752.38        94.65     1_847.03       0.9859          1.0009            1.0000        32.32
HNSW-ZoomSQ8-f32-M16-s200 (query)                      1_752.38       165.95     1_918.33       0.9861          1.0002            1.0000        32.32
HNSW-ZoomSQ8-f32-M16 (self)                            1_752.38       936.52     2_688.90       0.9819          1.0019            1.0000        32.32
HNSW-ZoomSQ8-i16-M16-s50 (query)                       1_757.40        33.29     1_790.69       0.9844          1.0087            1.0000        32.32
HNSW-ZoomSQ8-i16-M16-s100 (query)                      1_757.40        58.74     1_816.14       0.9856          1.0022            1.0000        32.32
HNSW-ZoomSQ8-i16-M16-s200 (query)                      1_757.40       110.00     1_867.40       0.9860          1.0013            1.0000        32.32
HNSW-ZoomSQ8-i16-M16 (self)                            1_757.40       567.00     2_324.40       0.9819          1.0026            1.0000        32.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### Product quantisations

PQ and OPQ compress far harder than BF16 or SQ8: each vector is split into
subvectors and every subvector is replaced by a codebook index. These runs use
256, 512 and 768 dimensions at 50k samples, the regime these methods exist for.
Three synthetic types of increasing difficulty:

- `"correlated"`: subspace-clustered activation patterns.
- `"lowrank"`: embedded from a lower-dimensional manifold.
- `"embedding"`: foundation-model cell embeddings, which combine a shared
  anisotropy cone, a few rogue high-variance axes and per-cell-type oriented
  subspaces. Between them those break sign binarisation, axis-aligned subvector
  splits and any single global rotation.

#### Product quantisation (Exhaustive and IVF)

Harsh compression. At 192 dimensions with `m = 32` a vector goes from
*192 x f32 = 768 bytes* to *32 x u8 = 32 bytes*, a **24x reduction** plus the
codebook. Worth it when good enough is good enough and memory is the binding
constraint.

**Tunable parameters:**

- *Number of subvectors (m)*: How many subvectors to split each vector into.
  The dimensionality must be divisible by `m`. Each subvector becomes one `u8`,
  so `m` sets the compressed size directly.
- *Number of lists (nl)*: IVF only. Number of k-means clusters, `sqrt(n)` as a
  default.
- *Number of probes (np)*: IVF only. Typically `sqrt(nlist)` or up to 5% of
  `nlist`. The self queries default to `sqrt(nlist)`.

The self queries run against the compressed vectors held in the index. If you
want a high-quality kNN graph out of one of these, re-supply the uncompressed
data, at the obvious memory cost.

#### Why the IVF variant beats the exhaustive one

PQ's error is driven by the **variance** of whatever it is asked to encode:
lower variance lets 256 centroids per subspace tile the space more densely.
IVF-PQ clusters first and encodes **residuals** against the cell centroid, which
are small and tightly distributed. Exhaustive-PQ encodes raw vectors, so the
whole dataset's diversity competes for the same 256 centroids per subspace.

Clustering creates locality, and locality is what PQ needs. Mean-centring or a
rotation (OPQ) does not: it moves the data without reducing its intrinsic
spread. The clustering step is not optional for high-recall PQ search.

##### Correlated data

Let's start with correlated data.

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.37       727.43       759.79       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.37     2_365.24     2_397.60       1.0000          1.0000            1.0000        48.83
Exhaustive-PQ-m16 (query)                                310.74       507.54       818.28       0.2581          1.1827            1.1592         1.26
Exhaustive-PQ-m16 (self)                                 310.74     1_669.47     1_980.20       0.2365          1.1998            1.1748         1.26
Exhaustive-PQ-m32 (query)                                365.15       885.99     1_251.14       0.2961          1.1446            1.1423         2.03
Exhaustive-PQ-m32 (self)                                 365.15     2_923.47     3_288.62       0.2627          1.1633            1.1601         2.03
Exhaustive-PQ-m64 (query)                                451.95     1_896.66     2_348.61       0.3611          1.1111            1.1080         3.55
Exhaustive-PQ-m64 (self)                                 451.95     6_285.98     6_737.93       0.3106          1.1303            1.1270         3.55
IVF-PQ-nl158-m16-np7 (query)                             557.79        59.21       617.01       0.3758          1.0949            1.0962         3.89
IVF-PQ-nl158-m16-np12 (query)                            557.79        71.07       628.86       0.3758          1.0949            1.0962         3.89
IVF-PQ-nl158-m16-np17 (query)                            557.79        83.68       641.47       0.3758          1.0949            1.0962         3.89
IVF-PQ-nl158-m16 (self)                                  557.79       238.55       796.34       0.3054          1.1271            1.1311         3.89
IVF-PQ-nl158-m32-np7 (query)                             618.38        87.24       705.62       0.4848          1.0604            1.0560         7.12
IVF-PQ-nl158-m32-np12 (query)                            618.38       104.84       723.22       0.4848          1.0604            1.0560         7.12
IVF-PQ-nl158-m32-np17 (query)                            618.38       122.72       741.10       0.4848          1.0604            1.0560         7.12
IVF-PQ-nl158-m32 (self)                                  618.38       361.87       980.25       0.4073          1.0814            1.0789         7.12
IVF-PQ-nl158-m64-np7 (query)                             698.67       130.04       828.71       0.6933          1.0208            1.0162        13.58
IVF-PQ-nl158-m64-np12 (query)                            698.67       164.29       862.96       0.6933          1.0208            1.0162        13.58
IVF-PQ-nl158-m64-np17 (query)                            698.67       208.91       907.59       0.6933          1.0208            1.0162        13.58
IVF-PQ-nl158-m64 (self)                                  698.67       646.58     1_345.25       0.6343          1.0284            1.0242        13.58
IVF-PQ-nl223-m16-np11 (query)                            433.83        65.40       499.23       0.3901          1.0871            1.0885         4.97
IVF-PQ-nl223-m16-np14 (query)                            433.83        70.28       504.10       0.3901          1.0871            1.0885         4.97
IVF-PQ-nl223-m16-np21 (query)                            433.83        90.40       524.23       0.3901          1.0871            1.0885         4.97
IVF-PQ-nl223-m16 (self)                                  433.83       246.48       680.30       0.3120          1.1216            1.1261         4.97
IVF-PQ-nl223-m32-np11 (query)                            480.63        93.84       574.47       0.4995          1.0556            1.0517         9.21
IVF-PQ-nl223-m32-np14 (query)                            480.63       106.37       587.00       0.4995          1.0556            1.0517         9.21
IVF-PQ-nl223-m32-np21 (query)                            480.63       133.96       614.59       0.4995          1.0556            1.0517         9.21
IVF-PQ-nl223-m32 (self)                                  480.63       396.65       877.28       0.4161          1.0769            1.0757         9.21
IVF-PQ-nl223-m64-np11 (query)                            570.09       153.67       723.76       0.7007          1.0188            1.0153        17.71
IVF-PQ-nl223-m64-np14 (query)                            570.09       181.37       751.46       0.7007          1.0188            1.0153        17.71
IVF-PQ-nl223-m64-np21 (query)                            570.09       230.89       800.98       0.7007          1.0188            1.0153        17.71
IVF-PQ-nl223-m64 (self)                                  570.09       716.08     1_286.18       0.6428          1.0259            1.0230        17.71
IVF-PQ-nl316-m16-np15 (query)                            460.71        73.96       534.67       0.4014          1.0814            1.0842         6.51
IVF-PQ-nl316-m16-np17 (query)                            460.71        74.67       535.38       0.4014          1.0814            1.0842         6.51
IVF-PQ-nl316-m16-np25 (query)                            460.71        93.15       553.86       0.4014          1.0814            1.0842         6.51
IVF-PQ-nl316-m16 (self)                                  460.71       268.23       728.93       0.3174          1.1174            1.1224         6.51
IVF-PQ-nl316-m32-np15 (query)                            505.45       100.00       605.45       0.5121          1.0503            1.0485        12.21
IVF-PQ-nl316-m32-np17 (query)                            505.45       109.67       615.12       0.5121          1.0503            1.0485        12.21
IVF-PQ-nl316-m32-np25 (query)                            505.45       143.70       649.15       0.5121          1.0503            1.0485        12.21
IVF-PQ-nl316-m32 (self)                                  505.45       412.62       918.07       0.4252          1.0725            1.0727        12.21
IVF-PQ-nl316-m64-np15 (query)                            594.84       169.07       763.91       0.7103          1.0164            1.0144        23.61
IVF-PQ-nl316-m64-np17 (query)                            594.84       181.97       776.81       0.7103          1.0164            1.0144        23.61
IVF-PQ-nl316-m64-np25 (query)                            594.84       250.71       845.55       0.7103          1.0164            1.0144        23.61
IVF-PQ-nl316-m64 (self)                                  594.84       757.58     1_352.42       0.6508          1.0241            1.0218        23.61
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.11     1_230.47     1_298.59       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.11     4_101.37     4_169.48       1.0000          1.0000            1.0000        97.66
Exhaustive-PQ-m16 (query)                                570.56       521.33     1_091.90       0.2443          1.1297            1.1195         1.76
Exhaustive-PQ-m16 (self)                                 570.56     1_679.30     2_249.86       0.2277          1.1396            1.1265         1.76
Exhaustive-PQ-m32 (query)                                616.06       915.83     1_531.89       0.2649          1.1130            1.1155         2.53
Exhaustive-PQ-m32 (self)                                 616.06     2_894.45     3_510.51       0.2433          1.1221            1.1232         2.53
Exhaustive-PQ-m64 (query)                                709.35     1_863.07     2_572.42       0.2958          1.0991            1.1029         4.05
Exhaustive-PQ-m64 (self)                                 709.35     6_150.48     6_859.83       0.2627          1.1103            1.1143         4.05
IVF-PQ-nl158-m16-np7 (query)                             999.42        75.36     1_074.78       0.3110          1.0859            1.0897         4.54
IVF-PQ-nl158-m16-np12 (query)                            999.42        85.80     1_085.22       0.3110          1.0859            1.0897         4.54
IVF-PQ-nl158-m16-np17 (query)                            999.42        96.61     1_096.03       0.3110          1.0859            1.0897         4.54
IVF-PQ-nl158-m16 (self)                                  999.42       239.55     1_238.97       0.2639          1.1068            1.1134         4.54
IVF-PQ-nl158-m32-np7 (query)                           1_040.63       100.72     1_141.35       0.3588          1.0691            1.0702         7.77
IVF-PQ-nl158-m32-np12 (query)                          1_040.63       121.50     1_162.13       0.3588          1.0691            1.0702         7.77
IVF-PQ-nl158-m32-np17 (query)                          1_040.63       140.21     1_180.84       0.3588          1.0691            1.0702         7.77
IVF-PQ-nl158-m32 (self)                                1_040.63       381.04     1_421.67       0.2921          1.0908            1.0945         7.77
IVF-PQ-nl158-m64-np7 (query)                           1_133.52       140.76     1_274.28       0.4649          1.0465            1.0413        14.24
IVF-PQ-nl158-m64-np12 (query)                          1_133.52       179.74     1_313.26       0.4649          1.0465            1.0413        14.24
IVF-PQ-nl158-m64-np17 (query)                          1_133.52       217.33     1_350.85       0.4649          1.0465            1.0413        14.24
IVF-PQ-nl158-m64 (self)                                1_133.52       637.94     1_771.46       0.3908          1.0591            1.0568        14.24
IVF-PQ-nl223-m16-np11 (query)                            771.65        84.52       856.18       0.3240          1.0784            1.0829         5.68
IVF-PQ-nl223-m16-np14 (query)                            771.65        88.33       859.98       0.3240          1.0784            1.0829         5.68
IVF-PQ-nl223-m16-np21 (query)                            771.65       101.62       873.27       0.3240          1.0784            1.0829         5.68
IVF-PQ-nl223-m16 (self)                                  771.65       265.72     1_037.37       0.2682          1.1028            1.1098         5.68
IVF-PQ-nl223-m32-np11 (query)                            816.68       114.32       930.99       0.3733          1.0632            1.0645         9.93
IVF-PQ-nl223-m32-np14 (query)                            816.68       124.84       941.51       0.3733          1.0632            1.0645         9.93
IVF-PQ-nl223-m32-np21 (query)                            816.68       149.84       966.52       0.3733          1.0632            1.0645         9.93
IVF-PQ-nl223-m32 (self)                                  816.68       419.46     1_236.14       0.2958          1.0879            1.0916         9.93
IVF-PQ-nl223-m64-np11 (query)                            907.81       164.63     1_072.44       0.4834          1.0412            1.0372        18.43
IVF-PQ-nl223-m64-np14 (query)                            907.81       189.61     1_097.42       0.4834          1.0412            1.0372        18.43
IVF-PQ-nl223-m64-np21 (query)                            907.81       237.17     1_144.97       0.4834          1.0412            1.0372        18.43
IVF-PQ-nl223-m64 (self)                                  907.81       709.02     1_616.83       0.4000          1.0559            1.0544        18.43
IVF-PQ-nl316-m16-np15 (query)                            825.76        88.44       914.20       0.3302          1.0747            1.0799         7.32
IVF-PQ-nl316-m16-np17 (query)                            825.76        92.82       918.59       0.3302          1.0747            1.0799         7.32
IVF-PQ-nl316-m16-np25 (query)                            825.76       107.68       933.45       0.3302          1.0747            1.0799         7.32
IVF-PQ-nl316-m16 (self)                                  825.76       272.14     1_097.91       0.2716          1.0994            1.1064         7.32
IVF-PQ-nl316-m32-np15 (query)                            877.58       126.76     1_004.34       0.3833          1.0594            1.0614        13.02
IVF-PQ-nl316-m32-np17 (query)                            877.58       135.58     1_013.16       0.3833          1.0594            1.0614        13.02
IVF-PQ-nl316-m32-np25 (query)                            877.58       160.71     1_038.29       0.3833          1.0594            1.0614        13.02
IVF-PQ-nl316-m32 (self)                                  877.58       438.58     1_316.16       0.3010          1.0845            1.0888        13.02
IVF-PQ-nl316-m64-np15 (query)                            968.97       188.27     1_157.24       0.4950          1.0369            1.0355        24.42
IVF-PQ-nl316-m64-np17 (query)                            968.97       199.29     1_168.26       0.4950          1.0369            1.0355        24.42
IVF-PQ-nl316-m64-np25 (query)                            968.97       253.72     1_222.69       0.4950          1.0369            1.0355        24.42
IVF-PQ-nl316-m64 (self)                                  968.97       760.79     1_729.76       0.4089          1.0523            1.0526        24.42
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.39     1_805.49     1_904.88       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.39     6_080.41     6_179.80       1.0000          1.0000            1.0000       146.48
Exhaustive-PQ-m16 (query)                                862.15       542.14     1_404.29       0.2345          1.1095            1.1000         2.26
Exhaustive-PQ-m16 (self)                                 862.15     1_730.06     2_592.21       0.2206          1.1180            1.1048         2.26
Exhaustive-PQ-m32 (query)                                906.27       923.59     1_829.86       0.2567          1.0943            1.0974         3.03
Exhaustive-PQ-m32 (self)                                 906.27     2_998.39     3_904.66       0.2391          1.1012            1.1021         3.03
Exhaustive-PQ-m64 (query)                              1_009.88     1_898.46     2_908.34       0.2775          1.0855            1.0910         4.55
Exhaustive-PQ-m64 (self)                               1_009.88     6_243.25     7_253.12       0.2515          1.0934            1.0980         4.55
Exhaustive-PQ-m128 (query)                             1_153.20     3_642.50     4_795.69       0.3162          1.0712            1.0752         7.61
Exhaustive-PQ-m128 (self)                              1_153.20    12_082.25    13_235.44       0.2755          1.0817            1.0859         7.61
IVF-PQ-nl158-m16-np7 (query)                           1_476.38        83.98     1_560.36       0.2885          1.0765            1.0812         5.20
IVF-PQ-nl158-m16-np12 (query)                          1_476.38        97.65     1_574.03       0.2885          1.0765            1.0812         5.20
IVF-PQ-nl158-m16-np17 (query)                          1_476.38       109.72     1_586.10       0.2885          1.0765            1.0812         5.20
IVF-PQ-nl158-m16 (self)                                1_476.38       258.00     1_734.38       0.2519          1.0926            1.0992         5.20
IVF-PQ-nl158-m32-np7 (query)                           1_478.95       112.79     1_591.74       0.3202          1.0652            1.0679         8.43
IVF-PQ-nl158-m32-np12 (query)                          1_478.95       131.47     1_610.42       0.3202          1.0652            1.0679         8.43
IVF-PQ-nl158-m32-np17 (query)                          1_478.95       151.44     1_630.39       0.3202          1.0652            1.0679         8.43
IVF-PQ-nl158-m32 (self)                                1_478.95       408.23     1_887.18       0.2633          1.0847            1.0897         8.43
IVF-PQ-nl158-m64-np7 (query)                           1_561.44       151.56     1_713.00       0.3813          1.0520            1.0492        14.89
IVF-PQ-nl158-m64-np12 (query)                          1_561.44       188.59     1_750.03       0.3813          1.0520            1.0492        14.89
IVF-PQ-nl158-m64-np17 (query)                          1_561.44       223.57     1_785.01       0.3813          1.0520            1.0492        14.89
IVF-PQ-nl158-m64 (self)                                1_561.44       649.50     2_210.94       0.3089          1.0670            1.0671        14.89
IVF-PQ-nl158-m128-np7 (query)                          1_727.78       266.75     1_994.52       0.5361          1.0276            1.0226        27.82
IVF-PQ-nl158-m128-np12 (query)                         1_727.78       336.83     2_064.61       0.5361          1.0276            1.0226        27.82
IVF-PQ-nl158-m128-np17 (query)                         1_727.78       422.67     2_150.44       0.5361          1.0276            1.0226        27.82
IVF-PQ-nl158-m128 (self)                               1_727.78     1_288.45     3_016.22       0.4644          1.0345            1.0317        27.82
IVF-PQ-nl223-m16-np11 (query)                          1_115.65        91.39     1_207.04       0.2981          1.0713            1.0771         6.40
IVF-PQ-nl223-m16-np14 (query)                          1_115.65        98.79     1_214.44       0.2981          1.0713            1.0771         6.40
IVF-PQ-nl223-m16-np21 (query)                          1_115.65       110.36     1_226.01       0.2981          1.0713            1.0771         6.40
IVF-PQ-nl223-m16 (self)                                1_115.65       270.35     1_386.00       0.2560          1.0886            1.0956         6.40
IVF-PQ-nl223-m32-np11 (query)                          1_145.21       122.48     1_267.69       0.3312          1.0606            1.0639        10.65
IVF-PQ-nl223-m32-np14 (query)                          1_145.21       139.90     1_285.11       0.3312          1.0606            1.0639        10.65
IVF-PQ-nl223-m32-np21 (query)                          1_145.21       160.51     1_305.72       0.3312          1.0606            1.0639        10.65
IVF-PQ-nl223-m32 (self)                                1_145.21       430.14     1_575.35       0.2676          1.0816            1.0868        10.65
IVF-PQ-nl223-m64-np11 (query)                          1_239.62       182.45     1_422.07       0.3963          1.0464            1.0458        19.15
IVF-PQ-nl223-m64-np14 (query)                          1_239.62       198.45     1_438.08       0.3963          1.0464            1.0458        19.15
IVF-PQ-nl223-m64-np21 (query)                          1_239.62       247.20     1_486.82       0.3963          1.0464            1.0458        19.15
IVF-PQ-nl223-m64 (self)                                1_239.62       713.27     1_952.89       0.3162          1.0635            1.0652        19.15
IVF-PQ-nl223-m128-np11 (query)                         1_403.45       311.96     1_715.40       0.5499          1.0236            1.0212        36.14
IVF-PQ-nl223-m128-np14 (query)                         1_403.45       359.82     1_763.27       0.5499          1.0236            1.0212        36.14
IVF-PQ-nl223-m128-np21 (query)                         1_403.45       479.25     1_882.69       0.5499          1.0236            1.0212        36.14
IVF-PQ-nl223-m128 (self)                               1_403.45     1_479.35     2_882.79       0.4736          1.0318            1.0306        36.14
IVF-PQ-nl316-m16-np15 (query)                          1_190.36        98.43     1_288.79       0.3053          1.0677            1.0734         8.13
IVF-PQ-nl316-m16-np17 (query)                          1_190.36       104.90     1_295.26       0.3053          1.0677            1.0734         8.13
IVF-PQ-nl316-m16-np25 (query)                          1_190.36       119.14     1_309.51       0.3053          1.0677            1.0734         8.13
IVF-PQ-nl316-m16 (self)                                1_190.36       296.82     1_487.18       0.2586          1.0861            1.0927         8.13
IVF-PQ-nl316-m32-np15 (query)                          1_233.95       132.83     1_366.78       0.3393          1.0573            1.0609        13.83
IVF-PQ-nl316-m32-np17 (query)                          1_233.95       143.14     1_377.09       0.3393          1.0573            1.0609        13.83
IVF-PQ-nl316-m32-np25 (query)                          1_233.95       166.04     1_399.99       0.3393          1.0573            1.0609        13.83
IVF-PQ-nl316-m32 (self)                                1_233.95       454.69     1_688.64       0.2711          1.0790            1.0845        13.83
IVF-PQ-nl316-m64-np15 (query)                          1_319.47       198.63     1_518.10       0.4084          1.0427            1.0431        25.23
IVF-PQ-nl316-m64-np17 (query)                          1_319.47       210.24     1_529.71       0.4084          1.0427            1.0431        25.23
IVF-PQ-nl316-m64-np25 (query)                          1_319.47       262.19     1_581.66       0.4084          1.0427            1.0431        25.23
IVF-PQ-nl316-m64 (self)                                1_319.47       774.21     2_093.68       0.3237          1.0605            1.0632        25.23
IVF-PQ-nl316-m128-np15 (query)                         1_489.29       368.20     1_857.49       0.5612          1.0212            1.0201        48.03
IVF-PQ-nl316-m128-np17 (query)                         1_489.29       398.13     1_887.42       0.5612          1.0212            1.0201        48.03
IVF-PQ-nl316-m128-np25 (query)                         1_489.29       560.98     2_050.27       0.5612          1.0212            1.0201        48.03
IVF-PQ-nl316-m128 (self)                               1_489.29     1_713.61     3_202.90       0.4840          1.0301            1.0294        48.03
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

##### Lowrank data

Data where the structure resides on a lower-dimensional manifold.

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.61       701.29       733.90       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.61     2_317.91     2_350.51       1.0000          1.0000            1.0000        48.83
Exhaustive-PQ-m16 (query)                                314.61       501.78       816.39       0.2932          1.2577            1.2510         1.26
Exhaustive-PQ-m16 (self)                                 314.61     1_648.01     1_962.62       0.2301          1.3863            1.3798         1.26
Exhaustive-PQ-m32 (query)                                363.06       875.33     1_238.38       0.4008          1.1658            1.1600         2.03
Exhaustive-PQ-m32 (self)                                 363.06     2_888.40     3_251.45       0.3180          1.2686            1.2616         2.03
Exhaustive-PQ-m64 (query)                                443.50     1_852.01     2_295.51       0.5384          1.0881            1.0842         3.55
Exhaustive-PQ-m64 (self)                                 443.50     6_192.21     6_635.70       0.4587          1.1480            1.1426         3.55
IVF-PQ-nl158-m16-np7 (query)                             552.09        62.36       614.45       0.5353          1.0884            1.0851         3.89
IVF-PQ-nl158-m16-np12 (query)                            552.09        72.44       624.52       0.5353          1.0884            1.0851         3.89
IVF-PQ-nl158-m16-np17 (query)                            552.09        90.62       642.71       0.5353          1.0884            1.0851         3.89
IVF-PQ-nl158-m16 (self)                                  552.09       257.07       809.15       0.4288          1.1650            1.1608         3.89
IVF-PQ-nl158-m32-np7 (query)                             601.66        79.20       680.86       0.6743          1.0398            1.0375         7.12
IVF-PQ-nl158-m32-np12 (query)                            601.66       102.76       704.42       0.6743          1.0398            1.0375         7.12
IVF-PQ-nl158-m32-np17 (query)                            601.66       137.62       739.28       0.6743          1.0398            1.0375         7.12
IVF-PQ-nl158-m32 (self)                                  601.66       400.76     1_002.42       0.6056          1.0692            1.0645         7.12
IVF-PQ-nl158-m64-np7 (query)                             697.25       123.48       820.72       0.8340          1.0095            1.0081        13.58
IVF-PQ-nl158-m64-np12 (query)                            697.25       163.75       861.00       0.8340          1.0095            1.0081        13.58
IVF-PQ-nl158-m64-np17 (query)                            697.25       226.46       923.71       0.8340          1.0095            1.0081        13.58
IVF-PQ-nl158-m64 (self)                                  697.25       719.88     1_417.13       0.7984          1.0163            1.0142        13.58
IVF-PQ-nl223-m16-np11 (query)                            438.85        63.41       502.26       0.5365          1.0877            1.0844         4.97
IVF-PQ-nl223-m16-np14 (query)                            438.85        69.86       508.71       0.5365          1.0877            1.0844         4.97
IVF-PQ-nl223-m16-np21 (query)                            438.85        98.44       537.29       0.5365          1.0877            1.0844         4.97
IVF-PQ-nl223-m16 (self)                                  438.85       267.83       706.68       0.4228          1.1688            1.1643         4.97
IVF-PQ-nl223-m32-np11 (query)                            468.27        88.34       556.61       0.6763          1.0394            1.0371         9.21
IVF-PQ-nl223-m32-np14 (query)                            468.27       101.06       569.32       0.6763          1.0394            1.0371         9.21
IVF-PQ-nl223-m32-np21 (query)                            468.27       137.65       605.92       0.6763          1.0394            1.0371         9.21
IVF-PQ-nl223-m32 (self)                                  468.27       421.93       890.20       0.6025          1.0704            1.0658         9.21
IVF-PQ-nl223-m64-np11 (query)                            563.21       146.85       710.06       0.8366          1.0091            1.0079        17.71
IVF-PQ-nl223-m64-np14 (query)                            563.21       166.74       729.95       0.8366          1.0091            1.0079        17.71
IVF-PQ-nl223-m64-np21 (query)                            563.21       239.63       802.83       0.8366          1.0091            1.0079        17.71
IVF-PQ-nl223-m64 (self)                                  563.21       727.31     1_290.51       0.8009          1.0158            1.0139        17.71
IVF-PQ-nl316-m16-np15 (query)                            456.35        70.97       527.33       0.5357          1.0879            1.0852         6.51
IVF-PQ-nl316-m16-np17 (query)                            456.35        74.52       530.87       0.5357          1.0879            1.0852         6.51
IVF-PQ-nl316-m16-np25 (query)                            456.35        96.75       553.10       0.5357          1.0879            1.0852         6.51
IVF-PQ-nl316-m16 (self)                                  456.35       265.79       722.14       0.4167          1.1731            1.1687         6.51
IVF-PQ-nl316-m32-np15 (query)                            492.52       100.62       593.14       0.6783          1.0386            1.0366        12.21
IVF-PQ-nl316-m32-np17 (query)                            492.52       102.36       594.87       0.6783          1.0386            1.0366        12.21
IVF-PQ-nl316-m32-np25 (query)                            492.52       139.81       632.32       0.6783          1.0386            1.0366        12.21
IVF-PQ-nl316-m32 (self)                                  492.52       415.33       907.84       0.6014          1.0706            1.0662        12.21
IVF-PQ-nl316-m64-np15 (query)                            591.54       166.60       758.15       0.8387          1.0089            1.0077        23.61
IVF-PQ-nl316-m64-np17 (query)                            591.54       182.69       774.24       0.8387          1.0089            1.0077        23.61
IVF-PQ-nl316-m64-np25 (query)                            591.54       241.88       833.43       0.8387          1.0089            1.0077        23.61
IVF-PQ-nl316-m64 (self)                                  591.54       757.81     1_349.35       0.8029          1.0154            1.0136        23.61
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.95     1_257.92     1_325.87       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.95     4_213.26     4_281.22       1.0000          1.0000            1.0000        97.66
Exhaustive-PQ-m16 (query)                                583.57       524.82     1_108.39       0.2128          1.2291            1.2259         1.76
Exhaustive-PQ-m16 (self)                                 583.57     1_692.94     2_276.51       0.1772          1.3099            1.3107         1.76
Exhaustive-PQ-m32 (query)                                627.32       908.12     1_535.44       0.2801          1.1736            1.1700         2.53
Exhaustive-PQ-m32 (self)                                 627.32     2_941.76     3_569.09       0.2228          1.2514            1.2496         2.53
Exhaustive-PQ-m64 (query)                                722.61     2_028.06     2_750.66       0.3752          1.1186            1.1154         4.05
Exhaustive-PQ-m64 (self)                                 722.61     6_291.38     7_013.99       0.2986          1.1838            1.1817         4.05
IVF-PQ-nl158-m16-np7 (query)                           1_026.28        72.91     1_099.20       0.3816          1.1173            1.1177         4.54
IVF-PQ-nl158-m16-np12 (query)                          1_026.28        88.48     1_114.77       0.3816          1.1173            1.1177         4.54
IVF-PQ-nl158-m16-np17 (query)                          1_026.28       100.55     1_126.83       0.3816          1.1173            1.1177         4.54
IVF-PQ-nl158-m16 (self)                                1_026.28       243.99     1_270.28       0.2723          1.2088            1.2121         4.54
IVF-PQ-nl158-m32-np7 (query)                           1_063.27       100.52     1_163.78       0.4933          1.0717            1.0707         7.77
IVF-PQ-nl158-m32-np12 (query)                          1_063.27       116.32     1_179.59       0.4933          1.0717            1.0707         7.77
IVF-PQ-nl158-m32-np17 (query)                          1_063.27       135.37     1_198.63       0.4933          1.0717            1.0707         7.77
IVF-PQ-nl158-m32 (self)                                1_063.27       382.04     1_445.30       0.3919          1.1259            1.1242         7.77
IVF-PQ-nl158-m64-np7 (query)                           1_133.71       137.93     1_271.64       0.6329          1.0347            1.0332        14.24
IVF-PQ-nl158-m64-np12 (query)                          1_133.71       184.36     1_318.08       0.6329          1.0347            1.0332        14.24
IVF-PQ-nl158-m64-np17 (query)                          1_133.71       221.14     1_354.85       0.6329          1.0347            1.0332        14.24
IVF-PQ-nl158-m64 (self)                                1_133.71       650.29     1_784.00       0.5753          1.0544            1.0502        14.24
IVF-PQ-nl223-m16-np11 (query)                            781.38        80.72       862.10       0.3805          1.1171            1.1170         5.68
IVF-PQ-nl223-m16-np14 (query)                            781.38        88.40       869.78       0.3805          1.1171            1.1170         5.68
IVF-PQ-nl223-m16-np21 (query)                            781.38        98.95       880.32       0.3805          1.1171            1.1170         5.68
IVF-PQ-nl223-m16 (self)                                  781.38       256.14     1_037.51       0.2700          1.2105            1.2146         5.68
IVF-PQ-nl223-m32-np11 (query)                            817.14       107.40       924.53       0.4908          1.0720            1.0705         9.93
IVF-PQ-nl223-m32-np14 (query)                            817.14       120.40       937.53       0.4908          1.0720            1.0705         9.93
IVF-PQ-nl223-m32-np21 (query)                            817.14       149.46       966.60       0.4908          1.0720            1.0705         9.93
IVF-PQ-nl223-m32 (self)                                  817.14       399.68     1_216.82       0.3857          1.1288            1.1269         9.93
IVF-PQ-nl223-m64-np11 (query)                            919.12       160.56     1_079.68       0.6333          1.0343            1.0327        18.43
IVF-PQ-nl223-m64-np14 (query)                            919.12       184.84     1_103.96       0.6333          1.0343            1.0327        18.43
IVF-PQ-nl223-m64-np21 (query)                            919.12       241.05     1_160.17       0.6333          1.0343            1.0327        18.43
IVF-PQ-nl223-m64 (self)                                  919.12       698.48     1_617.59       0.5729          1.0547            1.0507        18.43
IVF-PQ-nl316-m16-np15 (query)                            843.88        86.31       930.19       0.3767          1.1183            1.1183         7.32
IVF-PQ-nl316-m16-np17 (query)                            843.88        92.11       935.99       0.3767          1.1183            1.1183         7.32
IVF-PQ-nl316-m16-np25 (query)                            843.88       109.48       953.36       0.3767          1.1183            1.1183         7.32
IVF-PQ-nl316-m16 (self)                                  843.88       267.91     1_111.79       0.2616          1.2171            1.2216         7.32
IVF-PQ-nl316-m32-np15 (query)                            883.73       118.57     1_002.30       0.4874          1.0732            1.0720        13.02
IVF-PQ-nl316-m32-np17 (query)                            883.73       124.23     1_007.96       0.4874          1.0732            1.0720        13.02
IVF-PQ-nl316-m32-np25 (query)                            883.73       153.12     1_036.85       0.4874          1.0732            1.0720        13.02
IVF-PQ-nl316-m32 (self)                                  883.73       429.58     1_313.31       0.3754          1.1341            1.1326        13.02
IVF-PQ-nl316-m64-np15 (query)                            972.66       186.98     1_159.63       0.6347          1.0339            1.0324        24.42
IVF-PQ-nl316-m64-np17 (query)                            972.66       195.57     1_168.22       0.6347          1.0339            1.0324        24.42
IVF-PQ-nl316-m64-np25 (query)                            972.66       253.58     1_226.24       0.6347          1.0339            1.0324        24.42
IVF-PQ-nl316-m64 (self)                                  972.66       766.72     1_739.37       0.5696          1.0555            1.0517        24.42
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.45     1_791.90     1_891.35       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.45     5_976.96     6_076.41       1.0000          1.0000            1.0000       146.48
Exhaustive-PQ-m16 (query)                                852.84       537.34     1_390.17       0.2070          1.2190            1.2147         2.26
Exhaustive-PQ-m16 (self)                                 852.84     1_716.98     2_569.82       0.1758          1.3086            1.3089         2.26
Exhaustive-PQ-m32 (query)                                901.73       916.51     1_818.24       0.2712          1.1686            1.1636         3.03
Exhaustive-PQ-m32 (self)                                 901.73     3_191.40     4_093.12       0.2191          1.2527            1.2506         3.03
Exhaustive-PQ-m64 (query)                              1_000.83     1_922.65     2_923.48       0.3546          1.1211            1.1168         4.55
Exhaustive-PQ-m64 (self)                               1_000.83     6_689.03     7_689.86       0.2870          1.1905            1.1878         4.55
Exhaustive-PQ-m128 (query)                             1_162.24     3_609.41     4_771.65       0.4597          1.0781            1.0752         7.61
Exhaustive-PQ-m128 (self)                              1_162.24    11_977.59    13_139.83       0.3908          1.1257            1.1234         7.61
IVF-PQ-nl158-m16-np7 (query)                           1_445.27        84.58     1_529.86       0.3627          1.1174            1.1168         5.20
IVF-PQ-nl158-m16-np12 (query)                          1_445.27        95.56     1_540.83       0.3627          1.1174            1.1168         5.20
IVF-PQ-nl158-m16-np17 (query)                          1_445.27       110.62     1_555.89       0.3627          1.1174            1.1168         5.20
IVF-PQ-nl158-m16 (self)                                1_445.27       266.91     1_712.18       0.2578          1.2215            1.2257         5.20
IVF-PQ-nl158-m32-np7 (query)                           1_488.86       110.85     1_599.71       0.4640          1.0760            1.0746         8.43
IVF-PQ-nl158-m32-np12 (query)                          1_488.86       129.56     1_618.42       0.4640          1.0760            1.0746         8.43
IVF-PQ-nl158-m32-np17 (query)                          1_488.86       149.26     1_638.12       0.4640          1.0760            1.0746         8.43
IVF-PQ-nl158-m32 (self)                                1_488.86       406.46     1_895.32       0.3621          1.1413            1.1410         8.43
IVF-PQ-nl158-m64-np7 (query)                           1_575.44       148.50     1_723.95       0.5769          1.0440            1.0423        14.89
IVF-PQ-nl158-m64-np12 (query)                          1_575.44       191.19     1_766.63       0.5769          1.0440            1.0423        14.89
IVF-PQ-nl158-m64-np17 (query)                          1_575.44       235.99     1_811.43       0.5769          1.0440            1.0423        14.89
IVF-PQ-nl158-m64 (self)                                1_575.44       673.62     2_249.07       0.5136          1.0728            1.0685        14.89
IVF-PQ-nl158-m128-np7 (query)                          1_725.49       262.62     1_988.12       0.7387          1.0158            1.0142        27.82
IVF-PQ-nl158-m128-np12 (query)                         1_725.49       342.17     2_067.66       0.7387          1.0158            1.0142        27.82
IVF-PQ-nl158-m128-np17 (query)                         1_725.49       434.77     2_160.26       0.7387          1.0158            1.0142        27.82
IVF-PQ-nl158-m128 (self)                               1_725.49     1_341.84     3_067.34       0.7130          1.0240            1.0196        27.82
IVF-PQ-nl223-m16-np11 (query)                          1_120.77        96.00     1_216.77       0.3623          1.1170            1.1169         6.40
IVF-PQ-nl223-m16-np14 (query)                          1_120.77       100.81     1_221.58       0.3623          1.1170            1.1169         6.40
IVF-PQ-nl223-m16-np21 (query)                          1_120.77       113.17     1_233.94       0.3623          1.1170            1.1169         6.40
IVF-PQ-nl223-m16 (self)                                1_120.77       282.75     1_403.51       0.2535          1.2252            1.2304         6.40
IVF-PQ-nl223-m32-np11 (query)                          1_157.17       120.78     1_277.95       0.4608          1.0765            1.0751        10.65
IVF-PQ-nl223-m32-np14 (query)                          1_157.17       130.80     1_287.97       0.4608          1.0765            1.0751        10.65
IVF-PQ-nl223-m32-np21 (query)                          1_157.17       160.59     1_317.76       0.4608          1.0765            1.0751        10.65
IVF-PQ-nl223-m32 (self)                                1_157.17       424.23     1_581.40       0.3520          1.1464            1.1458        10.65
IVF-PQ-nl223-m64-np11 (query)                          1_237.78       177.55     1_415.33       0.5740          1.0445            1.0427        19.15
IVF-PQ-nl223-m64-np14 (query)                          1_237.78       196.35     1_434.12       0.5740          1.0445            1.0427        19.15
IVF-PQ-nl223-m64-np21 (query)                          1_237.78       247.93     1_485.71       0.5740          1.0445            1.0427        19.15
IVF-PQ-nl223-m64 (self)                                1_237.78       725.27     1_963.04       0.5029          1.0763            1.0720        19.15
IVF-PQ-nl223-m128-np11 (query)                         1_407.58       316.30     1_723.88       0.7396          1.0156            1.0140        36.14
IVF-PQ-nl223-m128-np14 (query)                         1_407.58       359.87     1_767.45       0.7396          1.0156            1.0140        36.14
IVF-PQ-nl223-m128-np21 (query)                         1_407.58       497.12     1_904.70       0.7396          1.0156            1.0140        36.14
IVF-PQ-nl223-m128 (self)                               1_407.58     1_515.79     2_923.37       0.7120          1.0240            1.0200        36.14
IVF-PQ-nl316-m16-np15 (query)                          1_192.44       102.30     1_294.74       0.3584          1.1192            1.1195         8.13
IVF-PQ-nl316-m16-np17 (query)                          1_192.44       104.41     1_296.85       0.3584          1.1192            1.1195         8.13
IVF-PQ-nl316-m16-np25 (query)                          1_192.44       118.73     1_311.17       0.3584          1.1192            1.1195         8.13
IVF-PQ-nl316-m16 (self)                                1_192.44       303.50     1_495.94       0.2455          1.2315            1.2371         8.13
IVF-PQ-nl316-m32-np15 (query)                          1_236.35       134.86     1_371.21       0.4537          1.0788            1.0776        13.83
IVF-PQ-nl316-m32-np17 (query)                          1_236.35       142.38     1_378.72       0.4537          1.0788            1.0776        13.83
IVF-PQ-nl316-m32-np25 (query)                          1_236.35       166.45     1_402.80       0.4537          1.0788            1.0776        13.83
IVF-PQ-nl316-m32 (self)                                1_236.35       446.82     1_683.16       0.3334          1.1569            1.1576        13.83
IVF-PQ-nl316-m64-np15 (query)                          1_335.57       201.11     1_536.67       0.5722          1.0450            1.0435        25.23
IVF-PQ-nl316-m64-np17 (query)                          1_335.57       216.72     1_552.29       0.5722          1.0450            1.0435        25.23
IVF-PQ-nl316-m64-np25 (query)                          1_335.57       263.46     1_599.03       0.5722          1.0450            1.0435        25.23
IVF-PQ-nl316-m64 (self)                                1_335.57       782.89     2_118.46       0.4877          1.0813            1.0776        25.23
IVF-PQ-nl316-m128-np15 (query)                         1_528.23       371.09     1_899.32       0.7406          1.0155            1.0139        48.03
IVF-PQ-nl316-m128-np17 (query)                         1_528.23       395.61     1_923.84       0.7406          1.0155            1.0139        48.03
IVF-PQ-nl316-m128-np25 (query)                         1_528.23       561.50     2_089.73       0.7406          1.0155            1.0139        48.03
IVF-PQ-nl316-m128 (self)                               1_528.23     1_760.55     3_288.78       0.7100          1.0240            1.0206        48.03
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

##### Cell embeddings

Synthetic data that resembles the embeddings generated by single cell models
such as GeneFormer, scGPT, etc.

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.91       703.35       736.26       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.91     2_274.76     2_307.67       1.0000          1.0000            1.0000        48.83
Exhaustive-PQ-m16 (query)                                310.56       502.73       813.29       0.7118          1.1576            1.1395         1.26
Exhaustive-PQ-m16 (self)                                 310.56     1_650.83     1_961.39       0.6210          1.2885            1.2506         1.26
Exhaustive-PQ-m32 (query)                                356.24       868.90     1_225.13       0.7717          1.0965            1.0836         2.03
Exhaustive-PQ-m32 (self)                                 356.24     2_864.51     3_220.75       0.6993          1.1778            1.1516         2.03
Exhaustive-PQ-m64 (query)                                443.31     1_844.95     2_288.26       0.8251          1.0574            1.0468         3.55
Exhaustive-PQ-m64 (self)                                 443.31     6_135.06     6_578.37       0.7675          1.1055            1.0855         3.55
IVF-PQ-nl158-m16-np7 (query)                             540.34        67.14       607.48       0.8307          1.0503            1.0423         3.89
IVF-PQ-nl158-m16-np12 (query)                            540.34       102.99       643.33       0.8312          1.0499            1.0419         3.89
IVF-PQ-nl158-m16-np17 (query)                            540.34       134.39       674.72       0.8313          1.0499            1.0419         3.89
IVF-PQ-nl158-m16 (self)                                  540.34       392.81       933.15       0.7705          1.0961            1.0798         3.89
IVF-PQ-nl158-m32-np7 (query)                             595.60        96.29       691.89       0.8764          1.0262            1.0213         7.12
IVF-PQ-nl158-m32-np12 (query)                            595.60       145.85       741.45       0.8771          1.0257            1.0211         7.12
IVF-PQ-nl158-m32-np17 (query)                            595.60       206.57       802.17       0.8772          1.0257            1.0211         7.12
IVF-PQ-nl158-m32 (self)                                  595.60       612.67     1_208.28       0.8307          1.0502            1.0408         7.12
IVF-PQ-nl158-m64-np7 (query)                             678.10       150.43       828.54       0.9048          1.0150            1.0114        13.58
IVF-PQ-nl158-m64-np12 (query)                            678.10       241.59       919.69       0.9057          1.0145            1.0111        13.58
IVF-PQ-nl158-m64-np17 (query)                            678.10       332.26     1_010.36       0.9058          1.0145            1.0111        13.58
IVF-PQ-nl158-m64 (self)                                  678.10     1_021.16     1_699.26       0.8712          1.0283            1.0222        13.58
IVF-PQ-nl223-m16-np11 (query)                            421.02        79.48       500.50       0.8437          1.0424            1.0363         4.97
IVF-PQ-nl223-m16-np14 (query)                            421.02        89.08       510.10       0.8438          1.0424            1.0363         4.97
IVF-PQ-nl223-m16-np21 (query)                            421.02       133.12       554.14       0.8438          1.0424            1.0363         4.97
IVF-PQ-nl223-m16 (self)                                  421.02       370.64       791.65       0.7859          1.0824            1.0687         4.97
IVF-PQ-nl223-m32-np11 (query)                            462.91       111.53       574.44       0.8841          1.0224            1.0184         9.21
IVF-PQ-nl223-m32-np14 (query)                            462.91       137.25       600.17       0.8842          1.0224            1.0183         9.21
IVF-PQ-nl223-m32-np21 (query)                            462.91       184.56       647.47       0.8842          1.0224            1.0183         9.21
IVF-PQ-nl223-m32 (self)                                  462.91       577.96     1_040.87       0.8399          1.0442            1.0358         9.21
IVF-PQ-nl223-m64-np11 (query)                            563.15       175.55       738.70       0.9100          1.0133            1.0101        17.71
IVF-PQ-nl223-m64-np14 (query)                            563.15       221.32       784.47       0.9102          1.0132            1.0101        17.71
IVF-PQ-nl223-m64-np21 (query)                            563.15       312.77       875.92       0.9102          1.0132            1.0101        17.71
IVF-PQ-nl223-m64 (self)                                  563.15       971.16     1_534.31       0.8764          1.0258            1.0201        17.71
IVF-PQ-nl316-m16-np15 (query)                            458.10        80.80       538.90       0.8515          1.0384            1.0325         6.51
IVF-PQ-nl316-m16-np17 (query)                            458.10        87.29       545.38       0.8516          1.0384            1.0325         6.51
IVF-PQ-nl316-m16-np25 (query)                            458.10       118.13       576.23       0.8516          1.0384            1.0324         6.51
IVF-PQ-nl316-m16 (self)                                  458.10       343.12       801.22       0.7932          1.0774            1.0628         6.51
IVF-PQ-nl316-m32-np15 (query)                            501.65       119.04       620.69       0.8886          1.0207            1.0168        12.21
IVF-PQ-nl316-m32-np17 (query)                            501.65       127.95       629.60       0.8886          1.0207            1.0168        12.21
IVF-PQ-nl316-m32-np25 (query)                            501.65       174.58       676.23       0.8887          1.0207            1.0168        12.21
IVF-PQ-nl316-m32 (self)                                  501.65       537.55     1_039.20       0.8445          1.0420            1.0330        12.21
IVF-PQ-nl316-m64-np15 (query)                            585.81       193.32       779.12       0.9133          1.0124            1.0096        23.61
IVF-PQ-nl316-m64-np17 (query)                            585.81       216.35       802.16       0.9133          1.0124            1.0096        23.61
IVF-PQ-nl316-m64-np25 (query)                            585.81       306.67       892.48       0.9134          1.0124            1.0096        23.61
IVF-PQ-nl316-m64 (self)                                  585.81       948.78     1_534.59       0.8800          1.0242            1.0186        23.61
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.62     1_297.49     1_365.11       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.62     4_312.02     4_379.64       1.0000          1.0000            1.0000        97.66
Exhaustive-PQ-m16 (query)                                606.16       528.42     1_134.58       0.6791          1.1977            1.1746         1.76
Exhaustive-PQ-m16 (self)                                 606.16     1_704.02     2_310.18       0.5853          1.3494            1.3061         1.76
Exhaustive-PQ-m32 (query)                                640.03       910.58     1_550.60       0.7374          1.1283            1.1129         2.53
Exhaustive-PQ-m32 (self)                                 640.03     3_169.11     3_809.14       0.6552          1.2348            1.2026         2.53
Exhaustive-PQ-m64 (query)                                725.67     1_895.27     2_620.94       0.7805          1.0879            1.0755         4.05
Exhaustive-PQ-m64 (self)                                 725.67     6_250.76     6_976.43       0.7136          1.1583            1.1336         4.05
IVF-PQ-nl158-m16-np7 (query)                           1_011.10        86.95     1_098.05       0.8503          1.0423            1.0337         4.54
IVF-PQ-nl158-m16-np12 (query)                          1_011.10       120.03     1_131.13       0.8507          1.0421            1.0334         4.54
IVF-PQ-nl158-m16-np17 (query)                          1_011.10       146.20     1_157.30       0.8507          1.0421            1.0334         4.54
IVF-PQ-nl158-m16 (self)                                1_011.10       399.11     1_410.21       0.7899          1.0864            1.0609         4.54
IVF-PQ-nl158-m32-np7 (query)                           1_074.88       111.48     1_186.36       0.8764          1.0278            1.0217         7.77
IVF-PQ-nl158-m32-np12 (query)                          1_074.88       163.64     1_238.52       0.8768          1.0277            1.0215         7.77
IVF-PQ-nl158-m32-np17 (query)                          1_074.88       208.74     1_283.62       0.8768          1.0276            1.0215         7.77
IVF-PQ-nl158-m32 (self)                                1_074.88       624.11     1_698.98       0.8240          1.0591            1.0411         7.77
IVF-PQ-nl158-m64-np7 (query)                           1_137.70       165.61     1_303.31       0.8951          1.0196            1.0146        14.24
IVF-PQ-nl158-m64-np12 (query)                          1_137.70       255.79     1_393.49       0.8956          1.0194            1.0145        14.24
IVF-PQ-nl158-m64-np17 (query)                          1_137.70       342.24     1_479.94       0.8956          1.0194            1.0144        14.24
IVF-PQ-nl158-m64 (self)                                1_137.70     1_060.28     2_197.98       0.8504          1.0415            1.0283        14.24
IVF-PQ-nl223-m16-np11 (query)                            786.62        96.55       883.18       0.8603          1.0367            1.0290         5.68
IVF-PQ-nl223-m16-np14 (query)                            786.62       114.25       900.87       0.8603          1.0367            1.0289         5.68
IVF-PQ-nl223-m16-np21 (query)                            786.62       141.43       928.05       0.8603          1.0367            1.0289         5.68
IVF-PQ-nl223-m16 (self)                                  786.62       390.75     1_177.37       0.8010          1.0770            1.0539         5.68
IVF-PQ-nl223-m32-np11 (query)                            832.20       126.99       959.19       0.8835          1.0251            1.0189         9.93
IVF-PQ-nl223-m32-np14 (query)                            832.20       154.17       986.36       0.8836          1.0251            1.0188         9.93
IVF-PQ-nl223-m32-np21 (query)                            832.20       208.86     1_041.06       0.8836          1.0251            1.0188         9.93
IVF-PQ-nl223-m32 (self)                                  832.20       592.99     1_425.19       0.8325          1.0539            1.0361         9.93
IVF-PQ-nl223-m64-np11 (query)                            924.05       195.15     1_119.20       0.9025          1.0170            1.0127        18.43
IVF-PQ-nl223-m64-np14 (query)                            924.05       237.95     1_162.00       0.9026          1.0170            1.0126        18.43
IVF-PQ-nl223-m64-np21 (query)                            924.05       328.15     1_252.20       0.9026          1.0170            1.0126        18.43
IVF-PQ-nl223-m64 (self)                                  924.05       995.81     1_919.86       0.8592          1.0367            1.0244        18.43
IVF-PQ-nl316-m16-np15 (query)                            846.88        99.21       946.09       0.8711          1.0314            1.0245         7.32
IVF-PQ-nl316-m16-np17 (query)                            846.88       104.33       951.21       0.8711          1.0314            1.0245         7.32
IVF-PQ-nl316-m16-np25 (query)                            846.88       135.36       982.24       0.8711          1.0314            1.0245         7.32
IVF-PQ-nl316-m16 (self)                                  846.88       369.60     1_216.48       0.8168          1.0640            1.0447         7.32
IVF-PQ-nl316-m32-np15 (query)                            897.25       134.36     1_031.61       0.8924          1.0213            1.0158        13.02
IVF-PQ-nl316-m32-np17 (query)                            897.25       150.37     1_047.62       0.8924          1.0213            1.0158        13.02
IVF-PQ-nl316-m32-np25 (query)                            897.25       195.63     1_092.89       0.8924          1.0213            1.0158        13.02
IVF-PQ-nl316-m32 (self)                                  897.25       594.36     1_491.61       0.8456          1.0448            1.0302        13.02
IVF-PQ-nl316-m64-np15 (query)                            966.93       211.75     1_178.68       0.9077          1.0150            1.0109        24.42
IVF-PQ-nl316-m64-np17 (query)                            966.93       234.99     1_201.93       0.9077          1.0150            1.0109        24.42
IVF-PQ-nl316-m64-np25 (query)                            966.93       322.67     1_289.60       0.9077          1.0150            1.0108        24.42
IVF-PQ-nl316-m64 (self)                                  966.93       982.28     1_949.22       0.8670          1.0322            1.0213        24.42
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.32     1_807.75     1_907.07       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.32     6_112.87     6_212.19       1.0000          1.0000            1.0000       146.48
Exhaustive-PQ-m16 (query)                                869.03       543.85     1_412.87       0.6502          1.2419            1.2113         2.26
Exhaustive-PQ-m16 (self)                                 869.03     1_731.81     2_600.84       0.5522          1.4109            1.3575         2.26
Exhaustive-PQ-m32 (query)                                906.41       921.77     1_828.18       0.7657          1.0989            1.0852         3.03
Exhaustive-PQ-m32 (self)                                 906.41     2_982.40     3_888.81       0.6925          1.1782            1.1510         3.03
Exhaustive-PQ-m64 (query)                                989.61     1_911.07     2_900.68       0.8202          1.0558            1.0466         4.55
Exhaustive-PQ-m64 (self)                                 989.61     6_291.74     7_281.34       0.7633          1.1010            1.0854         4.55
Exhaustive-PQ-m128 (query)                             1_162.80     3_632.18     4_794.98       0.8668          1.0289            1.0236         7.61
Exhaustive-PQ-m128 (self)                              1_162.80    12_012.91    13_175.71       0.8261          1.0515            1.0424         7.61
IVF-PQ-nl158-m16-np7 (query)                           1_443.96        95.63     1_539.59       0.8557          1.0401            1.0312         5.20
IVF-PQ-nl158-m16-np12 (query)                          1_443.96       123.76     1_567.72       0.8558          1.0401            1.0311         5.20
IVF-PQ-nl158-m16-np17 (query)                          1_443.96       151.18     1_595.14       0.8558          1.0401            1.0311         5.20
IVF-PQ-nl158-m16 (self)                                1_443.96       397.51     1_841.47       0.7954          1.0798            1.0573         5.20
IVF-PQ-nl158-m32-np7 (query)                           1_484.94       127.83     1_612.77       0.9023          1.0199            1.0120         8.43
IVF-PQ-nl158-m32-np12 (query)                          1_484.94       178.57     1_663.51       0.9024          1.0199            1.0119         8.43
IVF-PQ-nl158-m32-np17 (query)                          1_484.94       221.85     1_706.78       0.9024          1.0199            1.0119         8.43
IVF-PQ-nl158-m32 (self)                                1_484.94       645.51     2_130.45       0.8581          1.0416            1.0226         8.43
IVF-PQ-nl158-m64-np7 (query)                           1_571.89       179.39     1_751.28       0.9233          1.0122            1.0064        14.89
IVF-PQ-nl158-m64-np12 (query)                          1_571.89       264.11     1_836.00       0.9235          1.0122            1.0063        14.89
IVF-PQ-nl158-m64-np17 (query)                          1_571.89       348.59     1_920.48       0.9235          1.0122            1.0063        14.89
IVF-PQ-nl158-m64 (self)                                1_571.89     1_024.89     2_596.78       0.8867          1.0269            1.0121        14.89
IVF-PQ-nl158-m128-np7 (query)                          1_726.89       311.40     2_038.29       0.9406          1.0069            1.0028        27.82
IVF-PQ-nl158-m128-np12 (query)                         1_726.89       479.50     2_206.39       0.9408          1.0068            1.0028        27.82
IVF-PQ-nl158-m128-np17 (query)                         1_726.89       653.71     2_380.60       0.9408          1.0068            1.0028        27.82
IVF-PQ-nl158-m128 (self)                               1_726.89     2_027.30     3_754.18       0.9089          1.0167            1.0066        27.82
IVF-PQ-nl223-m16-np11 (query)                          1_156.01       106.83     1_262.84       0.8629          1.0361            1.0286         6.40
IVF-PQ-nl223-m16-np14 (query)                          1_156.01       125.39     1_281.39       0.8629          1.0361            1.0286         6.40
IVF-PQ-nl223-m16-np21 (query)                          1_156.01       156.55     1_312.56       0.8629          1.0361            1.0286         6.40
IVF-PQ-nl223-m16 (self)                                1_156.01       401.20     1_557.21       0.8071          1.0694            1.0515         6.40
IVF-PQ-nl223-m32-np11 (query)                          1_150.77       143.65     1_294.42       0.9087          1.0175            1.0106        10.65
IVF-PQ-nl223-m32-np14 (query)                          1_150.77       166.08     1_316.85       0.9087          1.0175            1.0106        10.65
IVF-PQ-nl223-m32-np21 (query)                          1_150.77       220.78     1_371.55       0.9087          1.0175            1.0106        10.65
IVF-PQ-nl223-m32 (self)                                1_150.77       631.48     1_782.25       0.8679          1.0350            1.0196        10.65
IVF-PQ-nl223-m64-np11 (query)                          1_240.91       201.18     1_442.09       0.9273          1.0109            1.0055        19.15
IVF-PQ-nl223-m64-np14 (query)                          1_240.91       242.33     1_483.23       0.9273          1.0109            1.0055        19.15
IVF-PQ-nl223-m64-np21 (query)                          1_240.91       348.59     1_589.50       0.9273          1.0109            1.0055        19.15
IVF-PQ-nl223-m64 (self)                                1_240.91     1_001.38     2_242.28       0.8928          1.0233            1.0110        19.15
IVF-PQ-nl223-m128-np11 (query)                         1_400.29       373.70     1_773.99       0.9442          1.0059            1.0024        36.14
IVF-PQ-nl223-m128-np14 (query)                         1_400.29       460.03     1_860.32       0.9443          1.0059            1.0024        36.14
IVF-PQ-nl223-m128-np21 (query)                         1_400.29       670.98     2_071.27       0.9443          1.0059            1.0024        36.14
IVF-PQ-nl223-m128 (self)                               1_400.29     2_041.76     3_442.05       0.9138          1.0145            1.0057        36.14
IVF-PQ-nl316-m16-np15 (query)                          1_197.40       113.32     1_310.72       0.8688          1.0324            1.0254         8.13
IVF-PQ-nl316-m16-np17 (query)                          1_197.40       120.92     1_318.33       0.8688          1.0324            1.0254         8.13
IVF-PQ-nl316-m16-np25 (query)                          1_197.40       159.65     1_357.06       0.8688          1.0324            1.0254         8.13
IVF-PQ-nl316-m16 (self)                                1_197.40       388.54     1_585.94       0.8156          1.0629            1.0467         8.13
IVF-PQ-nl316-m32-np15 (query)                          1_312.22       154.88     1_467.10       0.9116          1.0160            1.0097        13.83
IVF-PQ-nl316-m32-np17 (query)                          1_312.22       169.96     1_482.19       0.9116          1.0160            1.0096        13.83
IVF-PQ-nl316-m32-np25 (query)                          1_312.22       212.01     1_524.23       0.9116          1.0160            1.0096        13.83
IVF-PQ-nl316-m32 (self)                                1_312.22       605.73     1_917.96       0.8732          1.0323            1.0180        13.83
IVF-PQ-nl316-m64-np15 (query)                          1_410.55       229.42     1_639.97       0.9296          1.0100            1.0049        25.23
IVF-PQ-nl316-m64-np17 (query)                          1_410.55       248.80     1_659.35       0.9296          1.0100            1.0049        25.23
IVF-PQ-nl316-m64-np25 (query)                          1_410.55       338.69     1_749.24       0.9296          1.0100            1.0049        25.23
IVF-PQ-nl316-m64 (self)                                1_410.55     1_024.09     2_434.64       0.8978          1.0211            1.0099        25.23
IVF-PQ-nl316-m128-np15 (query)                         1_580.30       419.23     1_999.53       0.9458          1.0054            1.0021        48.03
IVF-PQ-nl316-m128-np17 (query)                         1_580.30       478.46     2_058.76       0.9458          1.0054            1.0021        48.03
IVF-PQ-nl316-m128-np25 (query)                         1_580.30       674.70     2_255.00       0.9458          1.0054            1.0021        48.03
IVF-PQ-nl316-m128 (self)                               1_580.30     2_118.44     3_698.74       0.9179          1.0132            1.0050        48.03
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Optimised product quantisation (Exhaustive and IVF)

PQ with a learned rotation applied first, so the subvector splits land on axes
that carry independent variance. Same compression ratio as PQ, substantially
longer build. Worth reaching for when the data has a correlation structure a
single global rotation can actually align.

**Tunable parameters:** identical to [PQ](#product-quantisation-exhaustive-and-ivf),
with the rotation learned during the build rather than exposed as a knob.

The [locality argument](#why-the-ivf-variant-beats-the-exhaustive-one) from PQ
applies unchanged. OPQ's rotation improves subspace independence but does not
create locality: it transforms the data without reducing its intrinsic spread,
so the clustering step is still not optional.

##### Correlated data

As for PQ, let's start with correlated data.

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.39       688.45       720.84       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.39     2_279.20     2_311.59       1.0000          1.0000            1.0000        48.83
Exhaustive-OPQ-m16 (query)                             1_418.55       513.39     1_931.93       0.2858          1.1535            1.1327         1.51
Exhaustive-OPQ-m16 (self)                              1_418.55     1_658.15     3_076.70       0.2593          1.1721            1.1492         1.51
Exhaustive-OPQ-m32 (query)                             1_584.84       889.44     2_474.28       0.3254          1.1214            1.1169         2.28
Exhaustive-OPQ-m32 (self)                              1_584.84     2_914.66     4_499.50       0.2827          1.1442            1.1387         2.28
Exhaustive-OPQ-m64 (query)                             1_961.56     1_871.70     3_833.26       0.3791          1.0985            1.0952         3.80
Exhaustive-OPQ-m64 (self)                              1_961.56     6_294.63     8_256.19       0.3227          1.1203            1.1168         3.80
IVF-OPQ-nl158-m16-np7 (query)                          1_636.39        56.81     1_693.21       0.3889          1.0876            1.0892         4.39
IVF-OPQ-nl158-m16-np12 (query)                         1_636.39        65.70     1_702.09       0.3889          1.0876            1.0892         4.39
IVF-OPQ-nl158-m16-np17 (query)                         1_636.39        79.10     1_715.49       0.3889          1.0876            1.0892         4.39
IVF-OPQ-nl158-m16 (self)                               1_636.39       219.75     1_856.15       0.3177          1.1188            1.1221         4.39
IVF-OPQ-nl158-m32-np7 (query)                          1_802.47        79.83     1_882.30       0.4949          1.0560            1.0536         7.62
IVF-OPQ-nl158-m32-np12 (query)                         1_802.47       100.69     1_903.16       0.4949          1.0560            1.0536         7.62
IVF-OPQ-nl158-m32-np17 (query)                         1_802.47       117.46     1_919.93       0.4949          1.0560            1.0536         7.62
IVF-OPQ-nl158-m32 (self)                               1_802.47       322.56     2_125.03       0.4165          1.0770            1.0762         7.62
IVF-OPQ-nl158-m64-np7 (query)                          2_212.99       138.42     2_351.41       0.6962          1.0191            1.0160        14.08
IVF-OPQ-nl158-m64-np12 (query)                         2_212.99       169.07     2_382.06       0.6962          1.0191            1.0160        14.08
IVF-OPQ-nl158-m64-np17 (query)                         2_212.99       212.98     2_425.97       0.6962          1.0191            1.0160        14.08
IVF-OPQ-nl158-m64 (self)                               2_212.99       638.28     2_851.26       0.6379          1.0266            1.0237        14.08
IVF-OPQ-nl223-m16-np11 (query)                         1_605.60        65.07     1_670.67       0.3980          1.0832            1.0845         5.47
IVF-OPQ-nl223-m16-np14 (query)                         1_605.60        93.50     1_699.10       0.3980          1.0832            1.0845         5.47
IVF-OPQ-nl223-m16-np21 (query)                         1_605.60        92.75     1_698.34       0.3980          1.0832            1.0845         5.47
IVF-OPQ-nl223-m16 (self)                               1_605.60       224.98     1_830.58       0.3219          1.1154            1.1195         5.47
IVF-OPQ-nl223-m32-np11 (query)                         1_817.43        89.96     1_907.39       0.5079          1.0516            1.0497         9.71
IVF-OPQ-nl223-m32-np14 (query)                         1_817.43        99.66     1_917.09       0.5079          1.0516            1.0497         9.71
IVF-OPQ-nl223-m32-np21 (query)                         1_817.43       124.61     1_942.04       0.5079          1.0516            1.0497         9.71
IVF-OPQ-nl223-m32 (self)                               1_817.43       355.83     2_173.27       0.4258          1.0726            1.0728         9.71
IVF-OPQ-nl223-m64-np11 (query)                         2_106.04       153.61     2_259.65       0.7048          1.0174            1.0150        18.21
IVF-OPQ-nl223-m64-np14 (query)                         2_106.04       174.02     2_280.06       0.7048          1.0174            1.0150        18.21
IVF-OPQ-nl223-m64-np21 (query)                         2_106.04       231.14     2_337.17       0.7048          1.0174            1.0150        18.21
IVF-OPQ-nl223-m64 (self)                               2_106.04       695.62     2_801.65       0.6468          1.0247            1.0224        18.21
IVF-OPQ-nl316-m16-np15 (query)                         1_581.56        64.62     1_646.18       0.4097          1.0777            1.0806         7.26
IVF-OPQ-nl316-m16-np17 (query)                         1_581.56        71.25     1_652.81       0.4097          1.0777            1.0806         7.26
IVF-OPQ-nl316-m16-np25 (query)                         1_581.56        85.03     1_666.59       0.4097          1.0777            1.0806         7.26
IVF-OPQ-nl316-m16 (self)                               1_581.56       230.46     1_812.02       0.3273          1.1114            1.1168         7.26
IVF-OPQ-nl316-m32-np15 (query)                         1_825.37        96.52     1_921.89       0.5185          1.0477            1.0472        12.96
IVF-OPQ-nl316-m32-np17 (query)                         1_825.37       103.34     1_928.71       0.5185          1.0477            1.0472        12.96
IVF-OPQ-nl316-m32-np25 (query)                         1_825.37       127.96     1_953.33       0.5185          1.0477            1.0472        12.96
IVF-OPQ-nl316-m32 (self)                               1_825.37       364.65     2_190.02       0.4330          1.0696            1.0707        12.96
IVF-OPQ-nl316-m64-np15 (query)                         2_744.73       174.37     2_919.10       0.7140          1.0156            1.0141        24.36
IVF-OPQ-nl316-m64-np17 (query)                         2_744.73       188.08     2_932.81       0.7140          1.0156            1.0141        24.36
IVF-OPQ-nl316-m64-np25 (query)                         2_744.73       243.83     2_988.56       0.7140          1.0156            1.0141        24.36
IVF-OPQ-nl316-m64 (self)                               2_744.73       745.48     3_490.21       0.6548          1.0232            1.0214        24.36
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.81     1_221.81     1_289.62       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.81     4_078.07     4_145.88       1.0000          1.0000            1.0000        97.66
Exhaustive-OPQ-m16 (query)                             2_766.83       559.46     3_326.29       0.2661          1.1132            1.1009         2.76
Exhaustive-OPQ-m16 (self)                              2_766.83     1_672.34     4_439.16       0.2457          1.1248            1.1094         2.76
Exhaustive-OPQ-m32 (query)                             2_953.86       925.02     3_878.88       0.2884          1.0947            1.0956         3.53
Exhaustive-OPQ-m32 (self)                              2_953.86     2_901.03     5_854.89       0.2623          1.1062            1.1056         3.53
Exhaustive-OPQ-m64 (query)                             3_286.00     1_902.37     5_188.37       0.3208          1.0819            1.0844         5.05
Exhaustive-OPQ-m64 (self)                              3_286.00     6_140.86     9_426.86       0.2785          1.0968            1.0989         5.05
Exhaustive-OPQ-m128 (query)                            4_009.77     3_531.08     7_540.85       0.3695          1.0682            1.0688         8.11
Exhaustive-OPQ-m128 (self)                             4_009.77    11_737.23    15_747.00       0.3153          1.0826            1.0834         8.11
IVF-OPQ-nl158-m16-np7 (query)                          2_999.31        85.75     3_085.06       0.3249          1.0781            1.0817         6.04
IVF-OPQ-nl158-m16-np12 (query)                         2_999.31        92.30     3_091.61       0.3249          1.0781            1.0817         6.04
IVF-OPQ-nl158-m16-np17 (query)                         2_999.31        99.98     3_099.29       0.3249          1.0781            1.0817         6.04
IVF-OPQ-nl158-m16 (self)                               2_999.31       217.56     3_216.87       0.2760          1.0982            1.1035         6.04
IVF-OPQ-nl158-m32-np7 (query)                          3_158.75       102.24     3_260.99       0.3701          1.0645            1.0658         9.27
IVF-OPQ-nl158-m32-np12 (query)                         3_158.75       120.91     3_279.66       0.3701          1.0645            1.0658         9.27
IVF-OPQ-nl158-m32-np17 (query)                         3_158.75       135.01     3_293.76       0.3701          1.0645            1.0658         9.27
IVF-OPQ-nl158-m32 (self)                               3_158.75       343.93     3_502.68       0.3029          1.0857            1.0891         9.27
IVF-OPQ-nl158-m64-np7 (query)                          3_504.01       153.80     3_657.81       0.4751          1.0416            1.0398        15.74
IVF-OPQ-nl158-m64-np12 (query)                         3_504.01       195.56     3_699.58       0.4751          1.0416            1.0398        15.74
IVF-OPQ-nl158-m64-np17 (query)                         3_504.01       229.14     3_733.16       0.4751          1.0416            1.0398        15.74
IVF-OPQ-nl158-m64 (self)                               3_504.01       637.54     4_141.55       0.4005          1.0552            1.0550        15.74
IVF-OPQ-nl158-m128-np7 (query)                         4_171.60       265.57     4_437.17       0.6822          1.0146            1.0118        28.67
IVF-OPQ-nl158-m128-np12 (query)                        4_171.60       352.92     4_524.53       0.6822          1.0146            1.0118        28.67
IVF-OPQ-nl158-m128-np17 (query)                        4_171.60       426.29     4_597.89       0.6822          1.0146            1.0118        28.67
IVF-OPQ-nl158-m128 (self)                              4_171.60     1_270.88     5_442.49       0.6274          1.0193            1.0169        28.67
IVF-OPQ-nl223-m16-np11 (query)                         2_981.29        90.83     3_072.12       0.3319          1.0744            1.0789         7.18
IVF-OPQ-nl223-m16-np14 (query)                         2_981.29        94.74     3_076.04       0.3319          1.0744            1.0789         7.18
IVF-OPQ-nl223-m16-np21 (query)                         2_981.29       107.85     3_089.14       0.3319          1.0744            1.0789         7.18
IVF-OPQ-nl223-m16 (self)                               2_981.29       231.31     3_212.61       0.2771          1.0966            1.1032         7.18
IVF-OPQ-nl223-m32-np11 (query)                         3_091.12       114.88     3_205.99       0.3815          1.0601            1.0619        11.43
IVF-OPQ-nl223-m32-np14 (query)                         3_091.12       122.83     3_213.95       0.3815          1.0601            1.0619        11.43
IVF-OPQ-nl223-m32-np21 (query)                         3_091.12       145.81     3_236.93       0.3815          1.0601            1.0619        11.43
IVF-OPQ-nl223-m32 (self)                               3_091.12       370.31     3_461.43       0.3046          1.0836            1.0876        11.43
IVF-OPQ-nl223-m64-np11 (query)                         3_497.23       173.62     3_670.85       0.4927          1.0377            1.0365        19.93
IVF-OPQ-nl223-m64-np14 (query)                         3_497.23       198.05     3_695.28       0.4927          1.0377            1.0365        19.93
IVF-OPQ-nl223-m64-np21 (query)                         3_497.23       247.40     3_744.63       0.4927          1.0377            1.0365        19.93
IVF-OPQ-nl223-m64 (self)                               3_497.23       700.63     4_197.86       0.4096          1.0526            1.0530        19.93
IVF-OPQ-nl223-m128-np11 (query)                        4_222.56       318.74     4_541.30       0.6925          1.0129            1.0110        36.92
IVF-OPQ-nl223-m128-np14 (query)                        4_222.56       372.47     4_595.03       0.6925          1.0129            1.0110        36.92
IVF-OPQ-nl223-m128-np21 (query)                        4_222.56       482.59     4_705.15       0.6925          1.0129            1.0110        36.92
IVF-OPQ-nl223-m128 (self)                              4_222.56     1_473.44     5_696.00       0.6353          1.0180            1.0161        36.92
IVF-OPQ-nl316-m16-np15 (query)                         2_993.08        95.26     3_088.34       0.3389          1.0714            1.0763         9.32
IVF-OPQ-nl316-m16-np17 (query)                         2_993.08        97.34     3_090.42       0.3389          1.0714            1.0763         9.32
IVF-OPQ-nl316-m16-np25 (query)                         2_993.08       110.78     3_103.86       0.3389          1.0714            1.0763         9.32
IVF-OPQ-nl316-m16 (self)                               2_993.08       247.82     3_240.90       0.2802          1.0943            1.1011         9.32
IVF-OPQ-nl316-m32-np15 (query)                         3_183.91       122.44     3_306.35       0.3910          1.0568            1.0594        15.02
IVF-OPQ-nl316-m32-np17 (query)                         3_183.91       140.41     3_324.32       0.3910          1.0568            1.0594        15.02
IVF-OPQ-nl316-m32-np25 (query)                         3_183.91       151.89     3_335.80       0.3910          1.0568            1.0594        15.02
IVF-OPQ-nl316-m32 (self)                               3_183.91       382.71     3_566.62       0.3099          1.0809            1.0857        15.02
IVF-OPQ-nl316-m64-np15 (query)                         3_531.20       197.90     3_729.10       0.5032          1.0346            1.0346        26.42
IVF-OPQ-nl316-m64-np17 (query)                         3_531.20       215.40     3_746.60       0.5032          1.0346            1.0346        26.42
IVF-OPQ-nl316-m64-np25 (query)                         3_531.20       274.72     3_805.92       0.5032          1.0346            1.0346        26.42
IVF-OPQ-nl316-m64 (self)                               3_531.20       755.51     4_286.71       0.4170          1.0500            1.0512        26.42
IVF-OPQ-nl316-m128-np15 (query)                        4_297.14       368.83     4_665.98       0.7007          1.0115            1.0104        49.23
IVF-OPQ-nl316-m128-np17 (query)                        4_297.14       409.68     4_706.82       0.7007          1.0115            1.0104        49.23
IVF-OPQ-nl316-m128-np25 (query)                        4_297.14       555.45     4_852.59       0.7007          1.0115            1.0104        49.23
IVF-OPQ-nl316-m128 (self)                              4_297.14     1_701.79     5_998.93       0.6420          1.0168            1.0155        49.23
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Correlated data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.61     1_785.41     1_885.02       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.61     5_916.25     6_015.87       1.0000          1.0000            1.0000       146.48
Exhaustive-OPQ-m16 (query)                             4_386.05       626.35     5_012.40       0.2572          1.0953            1.0838         4.51
Exhaustive-OPQ-m16 (self)                              4_386.05     1_715.75     6_101.80       0.2411          1.1050            1.0895         4.51
Exhaustive-OPQ-m32 (query)                             4_529.11       990.82     5_519.92       0.2801          1.0776            1.0800         5.28
Exhaustive-OPQ-m32 (self)                              4_529.11     2_952.02     7_481.13       0.2567          1.0868            1.0870         5.28
Exhaustive-OPQ-m64 (query)                             4_879.59     2_032.32     6_911.92       0.2974          1.0722            1.0753         6.80
Exhaustive-OPQ-m64 (self)                              4_879.59     6_184.61    11_064.20       0.2647          1.0826            1.0853         6.80
Exhaustive-OPQ-m128 (query)                            5_554.44     3_604.46     9_158.89       0.3296          1.0636            1.0665         9.86
Exhaustive-OPQ-m128 (self)                             5_554.44    11_652.70    17_207.13       0.2830          1.0757            1.0788         9.86
IVF-OPQ-nl158-m16-np7 (query)                          4_587.27       110.15     4_697.41       0.3028          1.0687            1.0732         8.20
IVF-OPQ-nl158-m16-np12 (query)                         4_587.27       116.32     4_703.59       0.3028          1.0687            1.0732         8.20
IVF-OPQ-nl158-m16-np17 (query)                         4_587.27       126.04     4_713.30       0.3028          1.0687            1.0732         8.20
IVF-OPQ-nl158-m16 (self)                               4_587.27       241.30     4_828.56       0.2654          1.0827            1.0882         8.20
IVF-OPQ-nl158-m32-np7 (query)                          4_704.77       132.34     4_837.11       0.3314          1.0604            1.0632        11.43
IVF-OPQ-nl158-m32-np12 (query)                         4_704.77       149.45     4_854.22       0.3314          1.0604            1.0632        11.43
IVF-OPQ-nl158-m32-np17 (query)                         4_704.77       170.54     4_875.31       0.3314          1.0604            1.0632        11.43
IVF-OPQ-nl158-m32 (self)                               4_704.77       359.07     5_063.83       0.2747          1.0780            1.0826        11.43
IVF-OPQ-nl158-m64-np7 (query)                          5_035.24       185.44     5_220.68       0.3898          1.0483            1.0478        17.89
IVF-OPQ-nl158-m64-np12 (query)                         5_035.24       216.61     5_251.85       0.3898          1.0483            1.0478        17.89
IVF-OPQ-nl158-m64-np17 (query)                         5_035.24       258.61     5_293.85       0.3898          1.0483            1.0478        17.89
IVF-OPQ-nl158-m64 (self)                               5_035.24       647.98     5_683.22       0.3188          1.0635            1.0649        17.89
IVF-OPQ-nl158-m128-np7 (query)                         5_721.20       294.12     6_015.32       0.5441          1.0243            1.0221        30.82
IVF-OPQ-nl158-m128-np12 (query)                        5_721.20       368.18     6_089.38       0.5441          1.0243            1.0221        30.82
IVF-OPQ-nl158-m128-np17 (query)                        5_721.20       447.67     6_168.87       0.5441          1.0243            1.0221        30.82
IVF-OPQ-nl158-m128 (self)                              5_721.20     1_315.18     7_036.38       0.4745          1.0317            1.0306        30.82
IVF-OPQ-nl223-m16-np11 (query)                         4_585.98       118.30     4_704.28       0.3097          1.0660            1.0711         9.40
IVF-OPQ-nl223-m16-np14 (query)                         4_585.98       119.49     4_705.47       0.3097          1.0660            1.0711         9.40
IVF-OPQ-nl223-m16-np21 (query)                         4_585.98       132.77     4_718.75       0.3097          1.0660            1.0711         9.40
IVF-OPQ-nl223-m16 (self)                               4_585.98       256.14     4_842.12       0.2676          1.0815            1.0878         9.40
IVF-OPQ-nl223-m32-np11 (query)                         4_741.20       141.67     4_882.87       0.3403          1.0574            1.0606        13.65
IVF-OPQ-nl223-m32-np14 (query)                         4_741.20       155.61     4_896.81       0.3403          1.0574            1.0606        13.65
IVF-OPQ-nl223-m32-np21 (query)                         4_741.20       177.24     4_918.44       0.3403          1.0574            1.0606        13.65
IVF-OPQ-nl223-m32 (self)                               4_741.20       380.10     5_121.30       0.2769          1.0770            1.0821        13.65
IVF-OPQ-nl223-m64-np11 (query)                         5_091.68       204.89     5_296.57       0.4056          1.0433            1.0443        22.15
IVF-OPQ-nl223-m64-np14 (query)                         5_091.68       222.33     5_314.01       0.4056          1.0433            1.0443        22.15
IVF-OPQ-nl223-m64-np21 (query)                         5_091.68       279.45     5_371.13       0.4056          1.0433            1.0443        22.15
IVF-OPQ-nl223-m64 (self)                               5_091.68       707.02     5_798.70       0.3253          1.0604            1.0630        22.15
IVF-OPQ-nl223-m128-np11 (query)                        5_851.98       339.43     6_191.40       0.5564          1.0216            1.0207        39.14
IVF-OPQ-nl223-m128-np14 (query)                        5_851.98       392.16     6_244.13       0.5564          1.0216            1.0207        39.14
IVF-OPQ-nl223-m128-np21 (query)                        5_851.98       507.98     6_359.95       0.5564          1.0216            1.0207        39.14
IVF-OPQ-nl223-m128 (self)                              5_851.98     1_502.57     7_354.55       0.4809          1.0301            1.0299        39.14
IVF-OPQ-nl316-m16-np15 (query)                         4_782.22       121.26     4_903.48       0.3145          1.0637            1.0691        11.88
IVF-OPQ-nl316-m16-np17 (query)                         4_782.22       123.23     4_905.45       0.3145          1.0637            1.0691        11.88
IVF-OPQ-nl316-m16-np25 (query)                         4_782.22       139.84     4_922.06       0.3145          1.0637            1.0691        11.88
IVF-OPQ-nl316-m16 (self)                               4_782.22       270.05     5_052.27       0.2683          1.0802            1.0863        11.88
IVF-OPQ-nl316-m32-np15 (query)                         4_968.57       153.01     5_121.58       0.3455          1.0554            1.0591        17.58
IVF-OPQ-nl316-m32-np17 (query)                         4_968.57       157.34     5_125.91       0.3455          1.0554            1.0591        17.58
IVF-OPQ-nl316-m32-np25 (query)                         4_968.57       187.98     5_156.55       0.3455          1.0554            1.0591        17.58
IVF-OPQ-nl316-m32 (self)                               4_968.57       410.12     5_378.70       0.2785          1.0757            1.0812        17.58
IVF-OPQ-nl316-m64-np15 (query)                         5_287.06       224.40     5_511.46       0.4164          1.0405            1.0421        28.98
IVF-OPQ-nl316-m64-np17 (query)                         5_287.06       239.18     5_526.24       0.4164          1.0405            1.0421        28.98
IVF-OPQ-nl316-m64-np25 (query)                         5_287.06       296.62     5_583.68       0.4164          1.0405            1.0421        28.98
IVF-OPQ-nl316-m64 (self)                               5_287.06       785.46     6_072.52       0.3306          1.0583            1.0617        28.98
IVF-OPQ-nl316-m128-np15 (query)                        6_001.62       406.60     6_408.23       0.5665          1.0199            1.0196        51.78
IVF-OPQ-nl316-m128-np17 (query)                        6_001.62       441.33     6_442.96       0.5665          1.0199            1.0196        51.78
IVF-OPQ-nl316-m128-np25 (query)                        6_001.62       594.68     6_596.30       0.5665          1.0199            1.0196        51.78
IVF-OPQ-nl316-m128 (self)                              6_001.62     1_714.36     7_715.98       0.4890          1.0288            1.0288        51.78
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

##### Lowrank data

Let's test the manifold data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.49       673.96       706.45       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.49     2_249.04     2_281.53       1.0000          1.0000            1.0000        48.83
Exhaustive-OPQ-m16 (query)                             1_386.14       511.80     1_897.94       0.3003          1.2501            1.2435         1.51
Exhaustive-OPQ-m16 (self)                              1_386.14     1_642.15     3_028.29       0.2369          1.3780            1.3719         1.51
Exhaustive-OPQ-m32 (query)                             1_566.89       877.28     2_444.16       0.4212          1.1523            1.1471         2.28
Exhaustive-OPQ-m32 (self)                              1_566.89     3_030.81     4_597.70       0.3382          1.2478            1.2414         2.28
Exhaustive-OPQ-m64 (query)                             2_017.53     1_860.37     3_877.90       0.5666          1.0762            1.0730         3.80
Exhaustive-OPQ-m64 (self)                              2_017.53     6_146.26     8_163.79       0.4882          1.1282            1.1236         3.80
IVF-OPQ-nl158-m16-np7 (query)                          1_857.88        65.66     1_923.54       0.7002          1.0324            1.0308         4.39
IVF-OPQ-nl158-m16-np12 (query)                         1_857.88        79.52     1_937.40       0.7002          1.0324            1.0308         4.39
IVF-OPQ-nl158-m16-np17 (query)                         1_857.88        86.89     1_944.77       0.7002          1.0324            1.0308         4.39
IVF-OPQ-nl158-m16 (self)                               1_857.88       230.99     2_088.87       0.6216          1.0620            1.0593         4.39
IVF-OPQ-nl158-m32-np7 (query)                          2_056.06        92.00     2_148.05       0.7998          1.0139            1.0127         7.62
IVF-OPQ-nl158-m32-np12 (query)                         2_056.06       105.96     2_162.02       0.7998          1.0139            1.0127         7.62
IVF-OPQ-nl158-m32-np17 (query)                         2_056.06       133.70     2_189.75       0.7998          1.0139            1.0127         7.62
IVF-OPQ-nl158-m32 (self)                               2_056.06       378.27     2_434.32       0.7504          1.0254            1.0235         7.62
IVF-OPQ-nl158-m64-np7 (query)                          2_243.58       134.77     2_378.35       0.8616          1.0064            1.0054        14.08
IVF-OPQ-nl158-m64-np12 (query)                         2_243.58       176.96     2_420.55       0.8616          1.0064            1.0054        14.08
IVF-OPQ-nl158-m64-np17 (query)                         2_243.58       239.90     2_483.49       0.8616          1.0064            1.0054        14.08
IVF-OPQ-nl158-m64 (self)                               2_243.58       695.57     2_939.15       0.8318          1.0111            1.0096        14.08
IVF-OPQ-nl223-m16-np11 (query)                         1_668.18        62.34     1_730.52       0.7077          1.0308            1.0292         5.47
IVF-OPQ-nl223-m16-np14 (query)                         1_668.18        74.72     1_742.90       0.7077          1.0308            1.0292         5.47
IVF-OPQ-nl223-m16-np21 (query)                         1_668.18        87.27     1_755.45       0.7077          1.0308            1.0292         5.47
IVF-OPQ-nl223-m16 (self)                               1_668.18       244.26     1_912.44       0.6294          1.0591            1.0566         5.47
IVF-OPQ-nl223-m32-np11 (query)                         1_802.56        90.47     1_893.03       0.8047          1.0131            1.0119         9.71
IVF-OPQ-nl223-m32-np14 (query)                         1_802.56        96.87     1_899.43       0.8047          1.0131            1.0119         9.71
IVF-OPQ-nl223-m32-np21 (query)                         1_802.56       131.49     1_934.05       0.8047          1.0131            1.0119         9.71
IVF-OPQ-nl223-m32 (self)                               1_802.56       381.46     2_184.01       0.7555          1.0241            1.0224         9.71
IVF-OPQ-nl223-m64-np11 (query)                         2_104.59       150.19     2_254.78       0.8648          1.0060            1.0051        18.21
IVF-OPQ-nl223-m64-np14 (query)                         2_104.59       170.15     2_274.74       0.8648          1.0060            1.0051        18.21
IVF-OPQ-nl223-m64-np21 (query)                         2_104.59       244.01     2_348.60       0.8648          1.0060            1.0051        18.21
IVF-OPQ-nl223-m64 (self)                               2_104.59       733.65     2_838.23       0.8351          1.0105            1.0093        18.21
IVF-OPQ-nl316-m16-np15 (query)                         1_583.66        65.32     1_648.98       0.7116          1.0299            1.0284         7.26
IVF-OPQ-nl316-m16-np17 (query)                         1_583.66        70.79     1_654.45       0.7116          1.0299            1.0284         7.26
IVF-OPQ-nl316-m16-np25 (query)                         1_583.66        98.65     1_682.32       0.7116          1.0299            1.0284         7.26
IVF-OPQ-nl316-m16 (self)                               1_583.66       243.86     1_827.53       0.6361          1.0569            1.0546         7.26
IVF-OPQ-nl316-m32-np15 (query)                         1_777.59        96.11     1_873.70       0.8070          1.0127            1.0115        12.96
IVF-OPQ-nl316-m32-np17 (query)                         1_777.59        99.09     1_876.69       0.8070          1.0127            1.0115        12.96
IVF-OPQ-nl316-m32-np25 (query)                         1_777.59       129.81     1_907.40       0.8070          1.0127            1.0115        12.96
IVF-OPQ-nl316-m32 (self)                               1_777.59       396.34     2_173.93       0.7593          1.0233            1.0217        12.96
IVF-OPQ-nl316-m64-np15 (query)                         2_080.11       168.80     2_248.91       0.8655          1.0060            1.0050        24.36
IVF-OPQ-nl316-m64-np17 (query)                         2_080.11       185.52     2_265.63       0.8655          1.0060            1.0050        24.36
IVF-OPQ-nl316-m64-np25 (query)                         2_080.11       250.59     2_330.69       0.8655          1.0060            1.0050        24.36
IVF-OPQ-nl316-m64 (self)                               2_080.11       753.11     2_833.22       0.8374          1.0102            1.0089        24.36
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.94     1_243.16     1_311.09       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.94     4_104.49     4_172.42       1.0000          1.0000            1.0000        97.66
Exhaustive-OPQ-m16 (query)                             2_796.02       563.15     3_359.18       0.2324          1.2133            1.2098         2.76
Exhaustive-OPQ-m16 (self)                              2_796.02     1_682.77     4_478.79       0.1872          1.2980            1.2978         2.76
Exhaustive-OPQ-m32 (query)                             2_981.13       935.28     3_916.41       0.3204          1.1503            1.1475         3.53
Exhaustive-OPQ-m32 (self)                              2_981.13     2_913.69     5_894.83       0.2587          1.2172            1.2150         3.53
Exhaustive-OPQ-m64 (query)                             3_310.10     1_896.87     5_206.97       0.4335          1.0938            1.0916         5.05
Exhaustive-OPQ-m64 (self)                              3_310.10     6_149.14     9_459.24       0.3626          1.1418            1.1394         5.05
Exhaustive-OPQ-m128 (query)                            3_997.52     3_568.74     7_566.26       0.5701          1.0489            1.0475         8.11
Exhaustive-OPQ-m128 (self)                             3_997.52    11_640.03    15_637.55       0.5007          1.0772            1.0753         8.11
IVF-OPQ-nl158-m16-np7 (query)                          3_027.06        82.57     3_109.63       0.5433          1.0554            1.0540         6.04
IVF-OPQ-nl158-m16-np12 (query)                         3_027.06        92.69     3_119.75       0.5433          1.0554            1.0540         6.04
IVF-OPQ-nl158-m16-np17 (query)                         3_027.06       101.80     3_128.86       0.5433          1.0554            1.0540         6.04
IVF-OPQ-nl158-m16 (self)                               3_027.06       220.03     3_247.09       0.4425          1.0995            1.0975         6.04
IVF-OPQ-nl158-m32-np7 (query)                          3_175.86       103.43     3_279.29       0.6862          1.0242            1.0229         9.27
IVF-OPQ-nl158-m32-np12 (query)                         3_175.86       119.46     3_295.32       0.6862          1.0242            1.0229         9.27
IVF-OPQ-nl158-m32-np17 (query)                         3_175.86       141.51     3_317.37       0.6862          1.0242            1.0229         9.27
IVF-OPQ-nl158-m32 (self)                               3_175.86       346.07     3_521.93       0.6121          1.0431            1.0411         9.27
IVF-OPQ-nl158-m64-np7 (query)                          3_519.91       151.78     3_671.68       0.7816          1.0113            1.0102        15.74
IVF-OPQ-nl158-m64-np12 (query)                         3_519.91       192.32     3_712.23       0.7816          1.0113            1.0102        15.74
IVF-OPQ-nl158-m64-np17 (query)                         3_519.91       233.19     3_753.09       0.7816          1.0113            1.0102        15.74
IVF-OPQ-nl158-m64 (self)                               3_519.91       637.80     4_157.70       0.7331          1.0195            1.0176        15.74
IVF-OPQ-nl158-m128-np7 (query)                         4_157.25       263.73     4_420.98       0.8387          1.0061            1.0051        28.67
IVF-OPQ-nl158-m128-np12 (query)                        4_157.25       344.71     4_501.96       0.8387          1.0061            1.0051        28.67
IVF-OPQ-nl158-m128-np17 (query)                        4_157.25       446.61     4_603.86       0.8387          1.0061            1.0051        28.67
IVF-OPQ-nl158-m128 (self)                              4_157.25     1_311.32     5_468.57       0.8105          1.0097            1.0081        28.67
IVF-OPQ-nl223-m16-np11 (query)                         2_910.34        87.43     2_997.76       0.5464          1.0543            1.0531         7.18
IVF-OPQ-nl223-m16-np14 (query)                         2_910.34        92.30     3_002.63       0.5464          1.0543            1.0531         7.18
IVF-OPQ-nl223-m16-np21 (query)                         2_910.34       106.21     3_016.54       0.5464          1.0543            1.0531         7.18
IVF-OPQ-nl223-m16 (self)                               2_910.34       231.68     3_142.02       0.4469          1.0974            1.0955         7.18
IVF-OPQ-nl223-m32-np11 (query)                         3_082.90       113.28     3_196.18       0.6906          1.0234            1.0224        11.43
IVF-OPQ-nl223-m32-np14 (query)                         3_082.90       119.87     3_202.77       0.6906          1.0234            1.0224        11.43
IVF-OPQ-nl223-m32-np21 (query)                         3_082.90       149.82     3_232.72       0.6906          1.0234            1.0224        11.43
IVF-OPQ-nl223-m32 (self)                               3_082.90       363.06     3_445.95       0.6182          1.0416            1.0399        11.43
IVF-OPQ-nl223-m64-np11 (query)                         3_428.00       173.16     3_601.16       0.7831          1.0111            1.0101        19.93
IVF-OPQ-nl223-m64-np14 (query)                         3_428.00       194.86     3_622.86       0.7831          1.0111            1.0101        19.93
IVF-OPQ-nl223-m64-np21 (query)                         3_428.00       249.67     3_677.66       0.7831          1.0111            1.0101        19.93
IVF-OPQ-nl223-m64 (self)                               3_428.00       688.31     4_116.30       0.7362          1.0189            1.0173        19.93
IVF-OPQ-nl223-m128-np11 (query)                        4_230.10       305.53     4_535.63       0.8403          1.0059            1.0050        36.92
IVF-OPQ-nl223-m128-np14 (query)                        4_230.10       362.54     4_592.64       0.8403          1.0059            1.0050        36.92
IVF-OPQ-nl223-m128-np21 (query)                        4_230.10       491.73     4_721.83       0.8403          1.0059            1.0050        36.92
IVF-OPQ-nl223-m128 (self)                              4_230.10     1_481.90     5_711.99       0.8131          1.0093            1.0080        36.92
IVF-OPQ-nl316-m16-np15 (query)                         2_972.97        92.57     3_065.53       0.5522          1.0526            1.0515         9.32
IVF-OPQ-nl316-m16-np17 (query)                         2_972.97        96.81     3_069.77       0.5522          1.0526            1.0515         9.32
IVF-OPQ-nl316-m16-np25 (query)                         2_972.97       109.71     3_082.68       0.5522          1.0526            1.0515         9.32
IVF-OPQ-nl316-m16 (self)                               2_972.97       248.44     3_221.40       0.4548          1.0943            1.0926         9.32
IVF-OPQ-nl316-m32-np15 (query)                         3_151.36       123.50     3_274.87       0.6949          1.0228            1.0215        15.02
IVF-OPQ-nl316-m32-np17 (query)                         3_151.36       126.37     3_277.73       0.6949          1.0228            1.0215        15.02
IVF-OPQ-nl316-m32-np25 (query)                         3_151.36       152.62     3_303.98       0.6949          1.0228            1.0215        15.02
IVF-OPQ-nl316-m32 (self)                               3_151.36       381.09     3_532.45       0.6243          1.0401            1.0384        15.02
IVF-OPQ-nl316-m64-np15 (query)                         3_553.65       194.81     3_748.46       0.7844          1.0109            1.0100        26.42
IVF-OPQ-nl316-m64-np17 (query)                         3_553.65       208.07     3_761.72       0.7844          1.0109            1.0100        26.42
IVF-OPQ-nl316-m64-np25 (query)                         3_553.65       264.80     3_818.45       0.7844          1.0109            1.0100        26.42
IVF-OPQ-nl316-m64 (self)                               3_553.65       748.42     4_302.07       0.7395          1.0183            1.0168        26.42
IVF-OPQ-nl316-m128-np15 (query)                        4_256.04       370.15     4_626.19       0.8407          1.0059            1.0050        49.23
IVF-OPQ-nl316-m128-np17 (query)                        4_256.04       398.03     4_654.07       0.8407          1.0059            1.0050        49.23
IVF-OPQ-nl316-m128-np25 (query)                        4_256.04       552.87     4_808.91       0.8407          1.0059            1.0050        49.23
IVF-OPQ-nl316-m128 (self)                              4_256.04     1_705.04     5_961.08       0.8145          1.0092            1.0078        49.23
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Lowrank data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                       100.51     1_773.89     1_874.40       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                        100.51     5_931.84     6_032.34       1.0000          1.0000            1.0000       146.48
Exhaustive-OPQ-m16 (query)                             4_412.16       628.00     5_040.16       0.2278          1.2029            1.1998         4.51
Exhaustive-OPQ-m16 (self)                              4_412.16     1_725.82     6_137.97       0.1860          1.2978            1.2978         4.51
Exhaustive-OPQ-m32 (query)                             4_635.82       999.99     5_635.82       0.3126          1.1446            1.1410         5.28
Exhaustive-OPQ-m32 (self)                              4_635.82     2_958.51     7_594.33       0.2577          1.2169            1.2141         5.28
Exhaustive-OPQ-m64 (query)                             4_946.91     1_984.48     6_931.39       0.4083          1.0976            1.0948         6.80
Exhaustive-OPQ-m64 (self)                              4_946.91     6_217.52    11_164.43       0.3475          1.1498            1.1473         6.80
Exhaustive-OPQ-m128 (query)                            5_544.33     3_646.07     9_190.40       0.5288          1.0566            1.0549         9.86
Exhaustive-OPQ-m128 (self)                             5_544.33    12_697.75    18_242.08       0.4657          1.0908            1.0889         9.86
IVF-OPQ-nl158-m16-np7 (query)                          4_544.99       108.90     4_653.90       0.5343          1.0542            1.0529         8.20
IVF-OPQ-nl158-m16-np12 (query)                         4_544.99       115.33     4_660.32       0.5343          1.0542            1.0529         8.20
IVF-OPQ-nl158-m16-np17 (query)                         4_544.99       131.40     4_676.40       0.5343          1.0542            1.0529         8.20
IVF-OPQ-nl158-m16 (self)                               4_544.99       241.08     4_786.08       0.4318          1.1036            1.1016         8.20
IVF-OPQ-nl158-m32-np7 (query)                          4_703.58       129.82     4_833.40       0.6776          1.0239            1.0227        11.43
IVF-OPQ-nl158-m32-np12 (query)                         4_703.58       146.82     4_850.40       0.6776          1.0239            1.0227        11.43
IVF-OPQ-nl158-m32-np17 (query)                         4_703.58       167.99     4_871.57       0.6776          1.0239            1.0227        11.43
IVF-OPQ-nl158-m32 (self)                               4_703.58       371.89     5_075.47       0.6029          1.0451            1.0430        11.43
IVF-OPQ-nl158-m64-np7 (query)                          5_031.59       177.15     5_208.74       0.7736          1.0114            1.0103        17.89
IVF-OPQ-nl158-m64-np12 (query)                         5_031.59       216.00     5_247.58       0.7736          1.0114            1.0103        17.89
IVF-OPQ-nl158-m64-np17 (query)                         5_031.59       256.71     5_288.29       0.7736          1.0114            1.0103        17.89
IVF-OPQ-nl158-m64 (self)                               5_031.59       658.43     5_690.02       0.7256          1.0206            1.0185        17.89
IVF-OPQ-nl158-m128-np7 (query)                         5_707.51       295.33     6_002.84       0.8329          1.0061            1.0051        30.82
IVF-OPQ-nl158-m128-np12 (query)                        5_707.51       372.62     6_080.13       0.8329          1.0061            1.0051        30.82
IVF-OPQ-nl158-m128-np17 (query)                        5_707.51       463.46     6_170.97       0.8329          1.0061            1.0051        30.82
IVF-OPQ-nl158-m128 (self)                              5_707.51     1_325.22     7_032.74       0.8059          1.0103            1.0084        30.82
IVF-OPQ-nl223-m16-np11 (query)                         4_596.17       112.79     4_708.96       0.5404          1.0522            1.0508         9.40
IVF-OPQ-nl223-m16-np14 (query)                         4_596.17       119.31     4_715.48       0.5404          1.0522            1.0508         9.40
IVF-OPQ-nl223-m16-np21 (query)                         4_596.17       140.04     4_736.21       0.5404          1.0522            1.0508         9.40
IVF-OPQ-nl223-m16 (self)                               4_596.17       252.52     4_848.69       0.4416          1.0993            1.0976         9.40
IVF-OPQ-nl223-m32-np11 (query)                         4_752.11       140.26     4_892.37       0.6813          1.0233            1.0221        13.65
IVF-OPQ-nl223-m32-np14 (query)                         4_752.11       150.19     4_902.29       0.6813          1.0233            1.0221        13.65
IVF-OPQ-nl223-m32-np21 (query)                         4_752.11       177.74     4_929.84       0.6813          1.0233            1.0221        13.65
IVF-OPQ-nl223-m32 (self)                               4_752.11       389.08     5_141.19       0.6076          1.0439            1.0421        13.65
IVF-OPQ-nl223-m64-np11 (query)                         5_125.03       202.02     5_327.05       0.7776          1.0109            1.0099        22.15
IVF-OPQ-nl223-m64-np14 (query)                         5_125.03       227.17     5_352.21       0.7776          1.0109            1.0099        22.15
IVF-OPQ-nl223-m64-np21 (query)                         5_125.03       278.95     5_403.98       0.7776          1.0109            1.0099        22.15
IVF-OPQ-nl223-m64 (self)                               5_125.03       718.18     5_843.21       0.7310          1.0196            1.0179        22.15
IVF-OPQ-nl223-m128-np11 (query)                        5_841.72       341.74     6_183.46       0.8350          1.0059            1.0050        39.14
IVF-OPQ-nl223-m128-np14 (query)                        5_841.72       389.19     6_230.91       0.8350          1.0059            1.0050        39.14
IVF-OPQ-nl223-m128-np21 (query)                        5_841.72       508.45     6_350.16       0.8350          1.0059            1.0050        39.14
IVF-OPQ-nl223-m128 (self)                              5_841.72     1_509.81     7_351.53       0.8079          1.0099            1.0083        39.14
IVF-OPQ-nl316-m16-np15 (query)                         4_750.84       120.33     4_871.17       0.5469          1.0509            1.0498        11.88
IVF-OPQ-nl316-m16-np17 (query)                         4_750.84       125.51     4_876.35       0.5469          1.0509            1.0498        11.88
IVF-OPQ-nl316-m16-np25 (query)                         4_750.84       137.39     4_888.23       0.5469          1.0509            1.0498        11.88
IVF-OPQ-nl316-m16 (self)                               4_750.84       273.48     5_024.32       0.4474          1.0969            1.0954        11.88
IVF-OPQ-nl316-m32-np15 (query)                         4_889.78       157.47     5_047.24       0.6834          1.0230            1.0219        17.58
IVF-OPQ-nl316-m32-np17 (query)                         4_889.78       157.41     5_047.19       0.6834          1.0230            1.0219        17.58
IVF-OPQ-nl316-m32-np25 (query)                         4_889.78       181.86     5_071.64       0.6834          1.0230            1.0219        17.58
IVF-OPQ-nl316-m32 (self)                               4_889.78       421.27     5_311.05       0.6111          1.0430            1.0413        17.58
IVF-OPQ-nl316-m64-np15 (query)                         5_250.67       224.89     5_475.56       0.7798          1.0106            1.0097        28.98
IVF-OPQ-nl316-m64-np17 (query)                         5_250.67       236.64     5_487.30       0.7798          1.0106            1.0097        28.98
IVF-OPQ-nl316-m64-np25 (query)                         5_250.67       298.71     5_549.38       0.7798          1.0106            1.0097        28.98
IVF-OPQ-nl316-m64 (self)                               5_250.67       797.78     6_048.44       0.7344          1.0190            1.0175        28.98
IVF-OPQ-nl316-m128-np15 (query)                        5_935.04       394.92     6_329.96       0.8359          1.0058            1.0049        51.78
IVF-OPQ-nl316-m128-np17 (query)                        5_935.04       428.07     6_363.12       0.8359          1.0058            1.0049        51.78
IVF-OPQ-nl316-m128-np25 (query)                        5_935.04       594.61     6_529.65       0.8359          1.0058            1.0049        51.78
IVF-OPQ-nl316-m128 (self)                              5_935.04     1_781.01     7_716.05       0.8096          1.0096            1.0082        51.78
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

##### Cell embeddings

Lastly, also here the synthetic data that resembles the embeddings generated by
single cell models.

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.55       687.07       719.63       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.55     2_235.92     2_268.47       1.0000          1.0000            1.0000        48.83
Exhaustive-OPQ-m16 (query)                             1_375.76       515.90     1_891.66       0.7915          1.0818            1.0683         1.51
Exhaustive-OPQ-m16 (self)                              1_375.76     1_648.70     3_024.45       0.7235          1.1500            1.1252         1.51
Exhaustive-OPQ-m32 (query)                             1_568.67       876.66     2_445.33       0.8299          1.0537            1.0423         2.28
Exhaustive-OPQ-m32 (self)                              1_568.67     2_877.88     4_446.55       0.7758          1.0978            1.0769         2.28
Exhaustive-OPQ-m64 (query)                             1_941.62     1_859.42     3_801.03       0.8560          1.0398            1.0294         3.80
Exhaustive-OPQ-m64 (self)                              1_941.62     6_130.01     8_071.62       0.8090          1.0724            1.0538         3.80
IVF-OPQ-nl158-m16-np7 (query)                          1_569.91        71.80     1_641.72       0.8915          1.0202            1.0156         4.39
IVF-OPQ-nl158-m16-np12 (query)                         1_569.91       106.19     1_676.10       0.8922          1.0198            1.0154         4.39
IVF-OPQ-nl158-m16-np17 (query)                         1_569.91       143.84     1_713.75       0.8922          1.0197            1.0153         4.39
IVF-OPQ-nl158-m16 (self)                               1_569.91       391.42     1_961.34       0.8505          1.0392            1.0308         4.39
IVF-OPQ-nl158-m32-np7 (query)                          1_741.03        99.88     1_840.91       0.9116          1.0132            1.0096         7.62
IVF-OPQ-nl158-m32-np12 (query)                         1_741.03       157.26     1_898.29       0.9126          1.0127            1.0094         7.62
IVF-OPQ-nl158-m32-np17 (query)                         1_741.03       206.50     1_947.53       0.9127          1.0127            1.0094         7.62
IVF-OPQ-nl158-m32 (self)                               1_741.03       626.84     2_367.87       0.8784          1.0253            1.0192         7.62
IVF-OPQ-nl158-m64-np7 (query)                          2_086.49       153.55     2_240.04       0.9244          1.0100            1.0065        14.08
IVF-OPQ-nl158-m64-np12 (query)                         2_086.49       246.98     2_333.47       0.9255          1.0094            1.0062        14.08
IVF-OPQ-nl158-m64-np17 (query)                         2_086.49       338.94     2_425.43       0.9256          1.0094            1.0062        14.08
IVF-OPQ-nl158-m64 (self)                               2_086.49     1_024.61     3_111.10       0.8972          1.0182            1.0129        14.08
IVF-OPQ-nl223-m16-np11 (query)                         1_509.97        83.34     1_593.31       0.8969          1.0180            1.0137         5.47
IVF-OPQ-nl223-m16-np14 (query)                         1_509.97        93.61     1_603.59       0.8970          1.0180            1.0137         5.47
IVF-OPQ-nl223-m16-np21 (query)                         1_509.97       128.59     1_638.56       0.8970          1.0180            1.0137         5.47
IVF-OPQ-nl223-m16 (self)                               1_509.97       360.13     1_870.10       0.8574          1.0356            1.0273         5.47
IVF-OPQ-nl223-m32-np11 (query)                         1_684.60       115.17     1_799.77       0.9154          1.0118            1.0085         9.71
IVF-OPQ-nl223-m32-np14 (query)                         1_684.60       135.69     1_820.30       0.9155          1.0118            1.0085         9.71
IVF-OPQ-nl223-m32-np21 (query)                         1_684.60       193.60     1_878.21       0.9156          1.0118            1.0085         9.71
IVF-OPQ-nl223-m32 (self)                               1_684.60       574.60     2_259.20       0.8825          1.0234            1.0176         9.71
IVF-OPQ-nl223-m64-np11 (query)                         2_086.44       181.83     2_268.27       0.9266          1.0091            1.0060        18.21
IVF-OPQ-nl223-m64-np14 (query)                         2_086.44       220.26     2_306.70       0.9268          1.0090            1.0060        18.21
IVF-OPQ-nl223-m64-np21 (query)                         2_086.44       316.23     2_402.68       0.9268          1.0090            1.0060        18.21
IVF-OPQ-nl223-m64 (self)                               2_086.44       977.71     3_064.15       0.8988          1.0176            1.0123        18.21
IVF-OPQ-nl316-m16-np15 (query)                         1_503.86        80.13     1_583.99       0.9020          1.0163            1.0125         7.26
IVF-OPQ-nl316-m16-np17 (query)                         1_503.86        93.09     1_596.96       0.9021          1.0163            1.0124         7.26
IVF-OPQ-nl316-m16-np25 (query)                         1_503.86       117.68     1_621.55       0.9021          1.0163            1.0124         7.26
IVF-OPQ-nl316-m16 (self)                               1_503.86       341.43     1_845.29       0.8638          1.0327            1.0243         7.26
IVF-OPQ-nl316-m32-np15 (query)                         1_774.62       117.79     1_892.41       0.9182          1.0111            1.0079        12.96
IVF-OPQ-nl316-m32-np17 (query)                         1_774.62       134.95     1_909.57       0.9182          1.0111            1.0079        12.96
IVF-OPQ-nl316-m32-np25 (query)                         1_774.62       181.21     1_955.82       0.9183          1.0111            1.0079        12.96
IVF-OPQ-nl316-m32 (self)                               1_774.62       546.24     2_320.86       0.8852          1.0224            1.0166        12.96
IVF-OPQ-nl316-m64-np15 (query)                         2_079.01       198.41     2_277.41       0.9288          1.0085            1.0055        24.36
IVF-OPQ-nl316-m64-np17 (query)                         2_079.01       224.21     2_303.22       0.9289          1.0085            1.0055        24.36
IVF-OPQ-nl316-m64-np25 (query)                         2_079.01       311.17     2_390.18       0.9289          1.0085            1.0055        24.36
IVF-OPQ-nl316-m64 (self)                               2_079.01       942.64     3_021.65       0.9011          1.0166            1.0116        24.36
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 512 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.00     1_234.97     1_302.97       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.00     4_078.55     4_146.55       1.0000          1.0000            1.0000        97.66
Exhaustive-OPQ-m16 (query)                             2_775.95       559.17     3_335.11       0.7548          1.1139            1.0983         2.76
Exhaustive-OPQ-m16 (self)                              2_775.95     1_671.10     4_447.05       0.6783          1.2043            1.1743         2.76
Exhaustive-OPQ-m32 (query)                             2_900.96       926.15     3_827.10       0.8059          1.0693            1.0573         3.53
Exhaustive-OPQ-m32 (self)                              2_900.96     2_907.65     5_808.61       0.7451          1.1246            1.1019         3.53
Exhaustive-OPQ-m64 (query)                             3_271.47     1_911.31     5_182.77       0.8410          1.0458            1.0366         5.05
Exhaustive-OPQ-m64 (self)                              3_271.47     6_289.03     9_560.50       0.7916          1.0819            1.0657         5.05
Exhaustive-OPQ-m128 (query)                            3_970.47     3_807.46     7_777.93       0.9200          1.0107            1.0070         8.11
Exhaustive-OPQ-m128 (self)                             3_970.47    11_691.14    15_661.61       0.8931          1.0194            1.0139         8.11
IVF-OPQ-nl158-m16-np7 (query)                          2_976.54        99.59     3_076.13       0.8936          1.0208            1.0153         6.04
IVF-OPQ-nl158-m16-np12 (query)                         2_976.54       131.01     3_107.55       0.8941          1.0206            1.0152         6.04
IVF-OPQ-nl158-m16-np17 (query)                         2_976.54       162.78     3_139.32       0.8941          1.0206            1.0152         6.04
IVF-OPQ-nl158-m16 (self)                               2_976.54       409.67     3_386.21       0.8505          1.0423            1.0291         6.04
IVF-OPQ-nl158-m32-np7 (query)                          3_123.68       126.61     3_250.30       0.9028          1.0168            1.0122         9.27
IVF-OPQ-nl158-m32-np12 (query)                         3_123.68       182.15     3_305.83       0.9034          1.0166            1.0120         9.27
IVF-OPQ-nl158-m32-np17 (query)                         3_123.68       227.32     3_351.01       0.9034          1.0166            1.0120         9.27
IVF-OPQ-nl158-m32 (self)                               3_123.68       632.93     3_756.62       0.8642          1.0340            1.0236         9.27
IVF-OPQ-nl158-m64-np7 (query)                          3_508.89       181.62     3_690.51       0.9111          1.0142            1.0098        15.74
IVF-OPQ-nl158-m64-np12 (query)                         3_508.89       266.63     3_775.53       0.9117          1.0140            1.0097        15.74
IVF-OPQ-nl158-m64-np17 (query)                         3_508.89       354.61     3_863.50       0.9117          1.0140            1.0097        15.74
IVF-OPQ-nl158-m64 (self)                               3_508.89     1_023.06     4_531.95       0.8757          1.0280            1.0194        15.74
IVF-OPQ-nl158-m128-np7 (query)                         4_175.65       326.72     4_502.38       0.9636          1.0027            1.0000        28.67
IVF-OPQ-nl158-m128-np12 (query)                        4_175.65       493.35     4_669.00       0.9645          1.0025            1.0000        28.67
IVF-OPQ-nl158-m128-np17 (query)                        4_175.65       670.87     4_846.53       0.9645          1.0025            1.0000        28.67
IVF-OPQ-nl158-m128 (self)                              4_175.65     2_045.30     6_220.96       0.9469          1.0055            1.0011        28.67
IVF-OPQ-nl223-m16-np11 (query)                         2_901.56       106.21     3_007.77       0.9001          1.0182            1.0133         7.18
IVF-OPQ-nl223-m16-np14 (query)                         2_901.56       122.43     3_023.99       0.9002          1.0182            1.0133         7.18
IVF-OPQ-nl223-m16-np21 (query)                         2_901.56       160.04     3_061.61       0.9002          1.0182            1.0133         7.18
IVF-OPQ-nl223-m16 (self)                               2_901.56       397.95     3_299.51       0.8566          1.0385            1.0263         7.18
IVF-OPQ-nl223-m32-np11 (query)                         3_095.55       142.52     3_238.07       0.9080          1.0153            1.0109        11.43
IVF-OPQ-nl223-m32-np14 (query)                         3_095.55       166.88     3_262.44       0.9081          1.0152            1.0109        11.43
IVF-OPQ-nl223-m32-np21 (query)                         3_095.55       213.46     3_309.01       0.9081          1.0152            1.0109        11.43
IVF-OPQ-nl223-m32 (self)                               3_095.55       603.04     3_698.59       0.8697          1.0314            1.0212        11.43
IVF-OPQ-nl223-m64-np11 (query)                         3_455.38       204.96     3_660.34       0.9179          1.0117            1.0080        19.93
IVF-OPQ-nl223-m64-np14 (query)                         3_455.38       247.37     3_702.75       0.9180          1.0116            1.0080        19.93
IVF-OPQ-nl223-m64-np21 (query)                         3_455.38       342.02     3_797.39       0.9180          1.0116            1.0080        19.93
IVF-OPQ-nl223-m64 (self)                               3_455.38       987.55     4_442.93       0.8844          1.0239            1.0161        19.93
IVF-OPQ-nl223-m128-np11 (query)                        4_189.03       376.86     4_565.90       0.9664          1.0021            1.0000        36.92
IVF-OPQ-nl223-m128-np14 (query)                        4_189.03       460.02     4_649.05       0.9666          1.0021            1.0000        36.92
IVF-OPQ-nl223-m128-np21 (query)                        4_189.03       649.05     4_838.08       0.9666          1.0021            1.0000        36.92
IVF-OPQ-nl223-m128 (self)                              4_189.03     2_036.09     6_225.12       0.9487          1.0052            1.0008        36.92
IVF-OPQ-nl316-m16-np15 (query)                         2_985.35       113.89     3_099.24       0.9059          1.0164            1.0118         9.32
IVF-OPQ-nl316-m16-np17 (query)                         2_985.35       120.79     3_106.14       0.9060          1.0164            1.0118         9.32
IVF-OPQ-nl316-m16-np25 (query)                         2_985.35       151.43     3_136.78       0.9060          1.0164            1.0118         9.32
IVF-OPQ-nl316-m16 (self)                               2_985.35       380.17     3_365.52       0.8666          1.0330            1.0223         9.32
IVF-OPQ-nl316-m32-np15 (query)                         3_186.03       146.37     3_332.40       0.9150          1.0128            1.0089        15.02
IVF-OPQ-nl316-m32-np17 (query)                         3_186.03       162.03     3_348.06       0.9150          1.0128            1.0089        15.02
IVF-OPQ-nl316-m32-np25 (query)                         3_186.03       219.94     3_405.97       0.9150          1.0128            1.0089        15.02
IVF-OPQ-nl316-m32 (self)                               3_186.03       564.76     3_750.79       0.8798          1.0262            1.0176        15.02
IVF-OPQ-nl316-m64-np15 (query)                         3_524.03       222.05     3_746.08       0.9219          1.0105            1.0071        26.42
IVF-OPQ-nl316-m64-np17 (query)                         3_524.03       244.92     3_768.96       0.9219          1.0105            1.0071        26.42
IVF-OPQ-nl316-m64-np25 (query)                         3_524.03       332.03     3_856.06       0.9219          1.0105            1.0071        26.42
IVF-OPQ-nl316-m64 (self)                               3_524.03       978.98     4_503.01       0.8895          1.0216            1.0145        26.42
IVF-OPQ-nl316-m128-np15 (query)                        4_258.31       428.64     4_686.95       0.9684          1.0019            1.0000        49.23
IVF-OPQ-nl316-m128-np17 (query)                        4_258.31       472.27     4_730.58       0.9685          1.0019            1.0000        49.23
IVF-OPQ-nl316-m128-np25 (query)                        4_258.31       674.32     4_932.63       0.9685          1.0019            1.0000        49.23
IVF-OPQ-nl316-m128 (self)                              4_258.31     2_093.79     6_352.11       0.9511          1.0049            1.0005        49.23
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>Cell embedding data - 768 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 768D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.18     1_796.16     1_895.34       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.18     5_907.28     6_006.46       1.0000          1.0000            1.0000       146.48
Exhaustive-OPQ-m16 (query)                             4_397.94       630.75     5_028.69       0.7383          1.1310            1.1123         4.51
Exhaustive-OPQ-m16 (self)                              4_397.94     1_710.43     6_108.37       0.6589          1.2299            1.1973         4.51
Exhaustive-OPQ-m32 (query)                             4_523.66     1_004.44     5_528.11       0.8490          1.0412            1.0319         5.28
Exhaustive-OPQ-m32 (self)                              4_523.66     2_930.75     7_454.41       0.8007          1.0713            1.0579         5.28
Exhaustive-OPQ-m64 (query)                             4_910.37     1_963.93     6_874.30       0.8797          1.0255            1.0187         6.80
Exhaustive-OPQ-m64 (self)                              4_910.37     6_177.21    11_087.58       0.8412          1.0441            1.0343         6.80
Exhaustive-OPQ-m128 (query)                            5_567.77     3_629.81     9_197.58       0.9050          1.0147            1.0105         9.86
Exhaustive-OPQ-m128 (self)                             5_567.77    11_761.16    17_328.93       0.8745          1.0261            1.0199         9.86
IVF-OPQ-nl158-m16-np7 (query)                          4_590.80       119.49     4_710.29       0.8936          1.0218            1.0157         8.20
IVF-OPQ-nl158-m16-np12 (query)                         4_590.80       148.76     4_739.55       0.8938          1.0217            1.0156         8.20
IVF-OPQ-nl158-m16-np17 (query)                         4_590.80       168.05     4_758.85       0.8938          1.0217            1.0156         8.20
IVF-OPQ-nl158-m16 (self)                               4_590.80       366.79     4_957.59       0.8483          1.0431            1.0298         8.20
IVF-OPQ-nl158-m32-np7 (query)                          4_699.27       149.09     4_848.36       0.9373          1.0083            1.0034        11.43
IVF-OPQ-nl158-m32-np12 (query)                         4_699.27       192.43     4_891.70       0.9375          1.0082            1.0034        11.43
IVF-OPQ-nl158-m32-np17 (query)                         4_699.27       236.70     4_935.97       0.9375          1.0082            1.0034        11.43
IVF-OPQ-nl158-m32 (self)                               4_699.27       580.48     5_279.75       0.9091          1.0177            1.0070        11.43
IVF-OPQ-nl158-m64-np7 (query)                          5_048.39       210.17     5_258.56       0.9525          1.0049            1.0010        17.89
IVF-OPQ-nl158-m64-np12 (query)                         5_048.39       295.84     5_344.23       0.9527          1.0048            1.0010        17.89
IVF-OPQ-nl158-m64-np17 (query)                         5_048.39       367.27     5_415.67       0.9527          1.0048            1.0010        17.89
IVF-OPQ-nl158-m64 (self)                               5_048.39     1_020.66     6_069.05       0.9288          1.0112            1.0031        17.89
IVF-OPQ-nl158-m128-np7 (query)                         5_717.61       345.55     6_063.16       0.9615          1.0032            1.0000        30.82
IVF-OPQ-nl158-m128-np12 (query)                        5_717.61       515.46     6_233.07       0.9617          1.0031            1.0000        30.82
IVF-OPQ-nl158-m128-np17 (query)                        5_717.61       675.22     6_392.83       0.9617          1.0031            1.0000        30.82
IVF-OPQ-nl158-m128 (self)                              5_717.61     2_009.46     7_727.08       0.9400          1.0078            1.0015        30.82
IVF-OPQ-nl223-m16-np11 (query)                         4_549.00       129.01     4_678.01       0.8998          1.0192            1.0137         9.40
IVF-OPQ-nl223-m16-np14 (query)                         4_549.00       139.44     4_688.44       0.8998          1.0192            1.0137         9.40
IVF-OPQ-nl223-m16-np21 (query)                         4_549.00       171.54     4_720.54       0.8998          1.0192            1.0137         9.40
IVF-OPQ-nl223-m16 (self)                               4_549.00       370.65     4_919.65       0.8589          1.0368            1.0255         9.40
IVF-OPQ-nl223-m32-np11 (query)                         4_724.83       161.04     4_885.87       0.9411          1.0074            1.0028        13.65
IVF-OPQ-nl223-m32-np14 (query)                         4_724.83       183.10     4_907.93       0.9411          1.0074            1.0028        13.65
IVF-OPQ-nl223-m32-np21 (query)                         4_724.83       231.90     4_956.74       0.9411          1.0074            1.0028        13.65
IVF-OPQ-nl223-m32 (self)                               4_724.83       576.02     5_300.85       0.9147          1.0151            1.0061        13.65
IVF-OPQ-nl223-m64-np11 (query)                         5_125.12       232.59     5_357.70       0.9547          1.0045            1.0008        22.15
IVF-OPQ-nl223-m64-np14 (query)                         5_125.12       272.61     5_397.72       0.9547          1.0045            1.0008        22.15
IVF-OPQ-nl223-m64-np21 (query)                         5_125.12       364.73     5_489.85       0.9548          1.0045            1.0008        22.15
IVF-OPQ-nl223-m64 (self)                               5_125.12     1_010.55     6_135.67       0.9334          1.0097            1.0026        22.15
IVF-OPQ-nl223-m128-np11 (query)                        5_833.55       401.03     6_234.58       0.9641          1.0027            1.0000        39.14
IVF-OPQ-nl223-m128-np14 (query)                        5_833.55       484.43     6_317.98       0.9642          1.0027            1.0000        39.14
IVF-OPQ-nl223-m128-np21 (query)                        5_833.55       678.64     6_512.19       0.9642          1.0027            1.0000        39.14
IVF-OPQ-nl223-m128 (self)                              5_833.55     2_070.81     7_904.35       0.9436          1.0066            1.0011        39.14
IVF-OPQ-nl316-m16-np15 (query)                         4_829.55       130.70     4_960.25       0.9043          1.0171            1.0119        11.88
IVF-OPQ-nl316-m16-np17 (query)                         4_829.55       135.14     4_964.69       0.9044          1.0171            1.0119        11.88
IVF-OPQ-nl316-m16-np25 (query)                         4_829.55       162.35     4_991.90       0.9044          1.0171            1.0119        11.88
IVF-OPQ-nl316-m16 (self)                               4_829.55       354.27     5_183.82       0.8654          1.0330            1.0227        11.88
IVF-OPQ-nl316-m32-np15 (query)                         4_973.68       171.80     5_145.48       0.9435          1.0068            1.0024        17.58
IVF-OPQ-nl316-m32-np17 (query)                         4_973.68       180.01     5_153.69       0.9435          1.0068            1.0024        17.58
IVF-OPQ-nl316-m32-np25 (query)                         4_973.68       218.07     5_191.75       0.9435          1.0068            1.0024        17.58
IVF-OPQ-nl316-m32 (self)                               4_973.68       551.88     5_525.57       0.9189          1.0138            1.0053        17.58
IVF-OPQ-nl316-m64-np15 (query)                         5_267.82       250.28     5_518.10       0.9560          1.0042            1.0006        28.98
IVF-OPQ-nl316-m64-np17 (query)                         5_267.82       277.73     5_545.55       0.9560          1.0042            1.0006        28.98
IVF-OPQ-nl316-m64-np25 (query)                         5_267.82       362.64     5_630.46       0.9560          1.0042            1.0006        28.98
IVF-OPQ-nl316-m64 (self)                               5_267.82     1_075.68     6_343.50       0.9358          1.0090            1.0023        28.98
IVF-OPQ-nl316-m128-np15 (query)                        5_936.21       448.36     6_384.57       0.9650          1.0025            1.0000        51.78
IVF-OPQ-nl316-m128-np17 (query)                        5_936.21       499.32     6_435.52       0.9650          1.0025            1.0000        51.78
IVF-OPQ-nl316-m128-np25 (query)                        5_936.21       706.41     6_642.61       0.9650          1.0025            1.0000        51.78
IVF-OPQ-nl316-m128 (self)                              5_936.21     2_112.27     8_048.47       0.9466          1.0060            1.0008        51.78
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### SOAR-PQ and SOAR-OPQ

[SOAR](benchmarks_standard.md#soar) spilling on top of IVF-PQ and IVF-OPQ. On
exact full-vector search spilling loses, because probing one more cell there
costs nothing fixed. PQ changes the arithmetic a little: codes are residuals
against a cell centroid, so the ADC table differs per cell. The query part of
that table is built once per query (by GEMM over a block of queries in
`query_batch`), and the per-cell part is precomputed at build time (up to a
256 MiB budget, see `set_cell_terms_budget`), so each probed cell still pays `m * 256` additions before it scores a candidate. At
50k points and a few hundred cells that is the same order as scanning the cell
itself. Pulling the spilled candidates out of cells that are probed anyway is
the bet; whether it pays against simply probing more cells is what the tables
answer.

Spilling costs `2 * n * m` code bytes instead of `n * m`. The comparison that
matters is therefore against an IVF-PQ index with **twice the subspaces**, which
is the third column in sweep A. Beating IVF-PQ at the same `m` whilst using
twice the memory would prove nothing.

OPQ adds a learned rotation on top: codes are `PQ(R * r)`, and the lookup table
is built from the *rotated* query residual. `R` is orthogonal, so distances hold
only when both sides are rotated.

**Tunable parameters:**

- *Subvector width*: Fixed at 16 here, so `m = dim / 16` and the equal-memory
  column runs `2 * m`, which stays a divisor of `dim` for any `dim` that is a
  multiple of 16.
- *Number of lists (nl)*: Skewed lower than the exact-search SOAR sweep, since
  every probed cell carries the fixed `m * 256` table cost on top of its scan.
- *Number of probes (np)*: As SOAR, skewed low. Read recall against query time,
  not against `nprobe`.
- *Rule*: The three secondary-assignment rules from
  [SOAR](benchmarks_standard.md#soar), swept in the second table.

Default target is 50k cell embeddings at 512 dimensions, the foundation-model
regime where PQ earns its place.

#### SOAR-PQ

<details>
<summary><b>SOAR-PQ - Euclidean (Correlated, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-PQ vs IVF-PQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.68     1_238.24     1_305.92       1.0000          1.0000            1.0000        97.66
IVFPQ-m32-nl111-np1                                      821.96        64.57       886.53       0.3453          1.0768            1.0740         6.21
IVFPQ-m64-nl111-np1                                      913.22        87.02     1_000.24       0.4453          1.0516            1.0447        11.21
SOARPQ-shift0.5-m32-nl111-np1                            939.79        71.48     1_011.27       0.3359          1.1312            1.0767         8.70
IVFPQ-m32-nl111-np2                                      821.96        73.16       895.12       0.3491          1.0754            1.0730         6.21
IVFPQ-m64-nl111-np2                                      913.22       103.26     1_016.48       0.4541          1.0494            1.0433        11.21
SOARPQ-shift0.5-m32-nl111-np2                            939.79        79.02     1_018.81       0.3484          1.0760            1.0736         8.70
IVFPQ-m32-nl111-np4                                      821.96        83.40       905.36       0.3495          1.0752            1.0730         6.21
IVFPQ-m64-nl111-np4                                      913.22       127.09     1_040.31       0.4551          1.0492            1.0431        11.21
SOARPQ-shift0.5-m32-nl111-np4                            939.79        90.98     1_030.77       0.3494          1.0753            1.0730         8.70
IVFPQ-m32-nl111-np5                                      821.96        89.20       911.16       0.3496          1.0752            1.0730         6.21
IVFPQ-m64-nl111-np5                                      913.22       137.69     1_050.91       0.4552          1.0492            1.0431        11.21
SOARPQ-shift0.5-m32-nl111-np5                            939.79        99.11     1_038.90       0.3496          1.0752            1.0730         8.70
IVFPQ-m32-nl111-np8                                      821.96       103.17       925.13       0.3496          1.0752            1.0730         6.21
IVFPQ-m64-nl111-np8                                      913.22       160.89     1_074.11       0.4552          1.0492            1.0431        11.21
SOARPQ-shift0.5-m32-nl111-np8                            939.79       115.46     1_055.25       0.3496          1.0752            1.0730         8.70
IVFPQ-m32-nl111-np10                                     821.96       120.03       941.99       0.3496          1.0752            1.0730         6.21
IVFPQ-m64-nl111-np10                                     913.22       177.39     1_090.62       0.4552          1.0492            1.0431        11.21
SOARPQ-shift0.5-m32-nl111-np10                           939.79       126.30     1_066.09       0.3496          1.0752            1.0730         8.70
IVFPQ-m32-nl158-np1                                    1_029.32        59.21     1_088.53       0.3517          1.0716            1.0717         7.77
IVFPQ-m64-nl158-np1                                    1_106.76        78.43     1_185.19       0.4493          1.0502            1.0437        14.24
SOARPQ-shift0.5-m32-nl158-np1                          1_151.01        68.89     1_219.90       0.3259          1.1456            1.0776        10.26
IVFPQ-m32-nl158-np2                                    1_029.32        72.42     1_101.74       0.3584          1.0692            1.0703         7.77
IVFPQ-m64-nl158-np2                                    1_106.76        98.50     1_205.26       0.4638          1.0468            1.0415        14.24
SOARPQ-shift0.5-m32-nl158-np2                          1_151.01        76.82     1_227.83       0.3563          1.0728            1.0710        10.26
IVFPQ-m32-nl158-np4                                    1_029.32        82.00     1_111.32       0.3587          1.0691            1.0702         7.77
IVFPQ-m64-nl158-np4                                    1_106.76       119.83     1_226.58       0.4648          1.0465            1.0414        14.24
SOARPQ-shift0.5-m32-nl158-np4                          1_151.01        85.79     1_236.80       0.3585          1.0697            1.0702        10.26
IVFPQ-m32-nl158-np7                                    1_029.32        92.33     1_121.65       0.3588          1.0691            1.0702         7.77
IVFPQ-m64-nl158-np7                                    1_106.76       142.56     1_249.32       0.4649          1.0465            1.0413        14.24
SOARPQ-shift0.5-m32-nl158-np7                          1_151.01       102.54     1_253.56       0.3588          1.0691            1.0702        10.26
IVFPQ-m32-nl158-np8                                    1_029.32        98.93     1_128.26       0.3588          1.0691            1.0702         7.77
IVFPQ-m64-nl158-np8                                    1_106.76       148.94     1_255.70       0.4649          1.0465            1.0413        14.24
SOARPQ-shift0.5-m32-nl158-np8                          1_151.01       100.34     1_251.35       0.3588          1.0691            1.0702        10.26
IVFPQ-m32-nl158-np12                                   1_029.32       109.94     1_139.26       0.3588          1.0691            1.0702         7.77
IVFPQ-m64-nl158-np12                                   1_106.76       178.89     1_285.65       0.4649          1.0465            1.0413        14.24
SOARPQ-shift0.5-m32-nl158-np12                         1_151.01       120.40     1_271.41       0.3588          1.0691            1.0702        10.26
IVFPQ-m32-nl223-np1                                      810.33        50.29       860.62       0.3569          1.0686            1.0684         9.93
IVFPQ-m64-nl223-np1                                      903.27        63.24       966.52       0.4444          1.0490            1.0434        18.43
SOARPQ-shift0.5-m32-nl223-np1                            968.45        60.26     1_028.71       0.3265          1.1330            1.0759        12.42
IVFPQ-m32-nl223-np2                                      810.33        60.97       871.30       0.3710          1.0638            1.0651         9.93
IVFPQ-m64-nl223-np2                                      903.27        83.50       986.78       0.4763          1.0424            1.0384        18.43
SOARPQ-shift0.5-m32-nl223-np2                            968.45        70.45     1_038.90       0.3662          1.0680            1.0675        12.42
IVFPQ-m32-nl223-np4                                      810.33        76.17       886.50       0.3732          1.0633            1.0645         9.93
IVFPQ-m64-nl223-np4                                      903.27       108.46     1_011.73       0.4831          1.0413            1.0373        18.43
SOARPQ-shift0.5-m32-nl223-np4                            968.45        80.36     1_048.81       0.3720          1.0645            1.0650        12.42
IVFPQ-m32-nl223-np8                                      810.33        93.70       904.03       0.3733          1.0632            1.0645         9.93
IVFPQ-m64-nl223-np8                                      903.27       145.71     1_048.98       0.4834          1.0412            1.0372        18.43
SOARPQ-shift0.5-m32-nl223-np8                            968.45        95.76     1_064.21       0.3733          1.0632            1.0645        12.42
IVFPQ-m32-nl223-np11                                     810.33       104.70       915.03       0.3733          1.0632            1.0645         9.93
IVFPQ-m64-nl223-np11                                     903.27       169.14     1_072.41       0.4834          1.0412            1.0372        18.43
SOARPQ-shift0.5-m32-nl223-np11                           968.45       106.84     1_075.29       0.3733          1.0632            1.0645        12.42
IVFPQ-m32-nl223-np14                                     810.33       116.79       927.12       0.3733          1.0632            1.0645         9.93
IVFPQ-m64-nl223-np14                                     903.27       190.27     1_093.55       0.4834          1.0412            1.0372        18.43
SOARPQ-shift0.5-m32-nl223-np14                           968.45       116.91     1_085.36       0.3733          1.0632            1.0645        12.42
IVFPQ-m32-nl316-np1                                      872.37        49.51       921.88       0.3578          1.0669            1.0670        13.02
IVFPQ-m64-nl316-np1                                      961.57        58.73     1_020.29       0.4395          1.0477            1.0440        24.42
SOARPQ-shift0.5-m32-nl316-np1                          1_042.92        55.59     1_098.51       0.3237          1.1327            1.0722        15.52
IVFPQ-m32-nl316-np2                                      872.37        57.31       929.68       0.3780          1.0605            1.0626        13.02
IVFPQ-m64-nl316-np2                                      961.57        73.01     1_034.57       0.4801          1.0392            1.0376        24.42
SOARPQ-shift0.5-m32-nl316-np2                          1_042.92        66.20     1_109.12       0.3720          1.0646            1.0653        15.52
IVFPQ-m32-nl316-np4                                      872.37        70.36       942.72       0.3827          1.0595            1.0615        13.02
IVFPQ-m64-nl316-np4                                      961.57        96.97     1_058.53       0.4932          1.0373            1.0358        24.42
SOARPQ-shift0.5-m32-nl316-np4                          1_042.92        77.02     1_119.94       0.3789          1.0620            1.0627        15.52
IVFPQ-m32-nl316-np8                                      872.37        90.68       963.05       0.3833          1.0594            1.0614        13.02
IVFPQ-m64-nl316-np8                                      961.57       135.58     1_097.15       0.4950          1.0369            1.0355        24.42
SOARPQ-shift0.5-m32-nl316-np8                          1_042.92        94.48     1_137.40       0.3830          1.0597            1.0615        15.52
IVFPQ-m32-nl316-np15                                     872.37       111.86       984.23       0.3833          1.0594            1.0614        13.02
IVFPQ-m64-nl316-np15                                     961.57       186.23     1_147.80       0.4950          1.0369            1.0355        24.42
SOARPQ-shift0.5-m32-nl316-np15                         1_042.92       115.28     1_158.20       0.3833          1.0594            1.0614        15.52
IVFPQ-m32-nl316-np17                                     872.37       119.34       991.71       0.3833          1.0594            1.0614        13.02
IVFPQ-m64-nl316-np17                                     961.57       204.45     1_166.02       0.4950          1.0369            1.0355        24.42
SOARPQ-shift0.5-m32-nl316-np17                         1_042.92       122.39     1_165.31       0.3833          1.0594            1.0614        15.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
Sweep B: rule comparison at nlist=158
Building SOAR-PQ (rule=near, nlist=158)...
Running SOARPQ-near-np1...
Running SOARPQ-near-np2...
Running SOARPQ-near-np4...
Running SOARPQ-near-np7...
Running SOARPQ-near-np8...
Running SOARPQ-near-np12...
Building SOAR-PQ (rule=shift0.3, nlist=158)...
Running SOARPQ-shift0.3-np1...
Running SOARPQ-shift0.3-np2...
Running SOARPQ-shift0.3-np4...
Running SOARPQ-shift0.3-np7...
Running SOARPQ-shift0.3-np8...
Running SOARPQ-shift0.3-np12...
Building SOAR-PQ (rule=shift0.7, nlist=158)...
Running SOARPQ-shift0.7-np1...
Running SOARPQ-shift0.7-np2...
Running SOARPQ-shift0.7-np4...
Running SOARPQ-shift0.7-np7...
Running SOARPQ-shift0.7-np8...
Running SOARPQ-shift0.7-np12...
Building SOAR-PQ (rule=orth1, nlist=158)...
Running SOARPQ-orth1-np1...
Running SOARPQ-orth1-np2...
Running SOARPQ-orth1-np4...
Running SOARPQ-orth1-np7...
Running SOARPQ-orth1-np8...
Running SOARPQ-orth1-np12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.68     1_238.24     1_305.92       1.0000          1.0000            1.0000        97.66
SOARPQ-near-np1                                        1_166.47        70.26     1_236.73       0.3272          1.1430            1.0775        10.26
SOARPQ-near-np2                                        1_166.47        78.98     1_245.45       0.3565          1.0728            1.0710        10.26
SOARPQ-near-np4                                        1_166.47        83.51     1_249.99       0.3585          1.0697            1.0702        10.26
SOARPQ-near-np7                                        1_166.47        99.48     1_265.95       0.3588          1.0691            1.0702        10.26
SOARPQ-near-np8                                        1_166.47       102.20     1_268.67       0.3588          1.0691            1.0702        10.26
SOARPQ-near-np12                                       1_166.47       120.90     1_287.38       0.3588          1.0691            1.0702        10.26
SOARPQ-shift0.3-np1                                    1_194.60        71.48     1_266.07       0.3263          1.1447            1.0775        10.26
SOARPQ-shift0.3-np2                                    1_194.60        75.46     1_270.06       0.3564          1.0727            1.0710        10.26
SOARPQ-shift0.3-np4                                    1_194.60        84.72     1_279.32       0.3585          1.0697            1.0702        10.26
SOARPQ-shift0.3-np7                                    1_194.60        98.47     1_293.07       0.3588          1.0691            1.0702        10.26
SOARPQ-shift0.3-np8                                    1_194.60       103.43     1_298.02       0.3588          1.0691            1.0702        10.26
SOARPQ-shift0.3-np12                                   1_194.60       120.51     1_315.10       0.3588          1.0691            1.0702        10.26
SOARPQ-shift0.7-np1                                    1_176.24        68.45     1_244.69       0.3256          1.1467            1.0777        10.26
SOARPQ-shift0.7-np2                                    1_176.24        76.05     1_252.29       0.3563          1.0728            1.0710        10.26
SOARPQ-shift0.7-np4                                    1_176.24        85.71     1_261.95       0.3585          1.0697            1.0702        10.26
SOARPQ-shift0.7-np7                                    1_176.24        97.03     1_273.27       0.3588          1.0691            1.0702        10.26
SOARPQ-shift0.7-np8                                    1_176.24       102.97     1_279.21       0.3588          1.0691            1.0702        10.26
SOARPQ-shift0.7-np12                                   1_176.24       120.67     1_296.91       0.3588          1.0691            1.0702        10.26
SOARPQ-orth1-np1                                       1_188.16        68.79     1_256.94       0.3270          1.1458            1.0774        10.26
SOARPQ-orth1-np2                                       1_188.16        75.68     1_263.84       0.3566          1.0725            1.0709        10.26
SOARPQ-orth1-np4                                       1_188.16        83.24     1_271.40       0.3586          1.0696            1.0702        10.26
SOARPQ-orth1-np7                                       1_188.16        98.17     1_286.33       0.3588          1.0691            1.0702        10.26
SOARPQ-orth1-np8                                       1_188.16       100.67     1_288.83       0.3588          1.0691            1.0702        10.26
SOARPQ-orth1-np12                                      1_188.16       120.52     1_308.68       0.3588          1.0691            1.0702        10.26
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-PQ - Euclidean (LowRank, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-PQ vs IVF-PQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.08     1_285.21     1_353.29       1.0000          1.0000            1.0000        97.66
IVFPQ-m32-nl111-np1                                      828.03        66.44       894.47       0.4746          1.0789            1.0746         6.21
IVFPQ-m64-nl111-np1                                      915.09        90.64     1_005.73       0.6023          1.0429            1.0371        11.21
SOARPQ-shift0.5-m32-nl111-np1                            954.23        72.87     1_027.10       0.4705          1.0906            1.0758         8.70
IVFPQ-m32-nl111-np2                                      828.03        73.21       901.24       0.4887          1.0737            1.0716         6.21
IVFPQ-m64-nl111-np2                                      915.09        99.09     1_014.18       0.6262          1.0361            1.0344        11.21
SOARPQ-shift0.5-m32-nl111-np2                            954.23        79.31     1_033.54       0.4877          1.0746            1.0719         8.70
IVFPQ-m32-nl111-np4                                      828.03        86.13       914.16       0.4887          1.0737            1.0716         6.21
IVFPQ-m64-nl111-np4                                      915.09       120.42     1_035.51       0.6263          1.0360            1.0343        11.21
SOARPQ-shift0.5-m32-nl111-np4                            954.23        90.83     1_045.06       0.4887          1.0737            1.0716         8.70
IVFPQ-m32-nl111-np5                                      828.03        90.33       918.36       0.4887          1.0737            1.0716         6.21
IVFPQ-m64-nl111-np5                                      915.09       127.33     1_042.42       0.6263          1.0360            1.0343        11.21
SOARPQ-shift0.5-m32-nl111-np5                            954.23        98.17     1_052.40       0.4887          1.0737            1.0716         8.70
IVFPQ-m32-nl111-np8                                      828.03       105.69       933.72       0.4887          1.0737            1.0716         6.21
IVFPQ-m64-nl111-np8                                      915.09       157.62     1_072.72       0.6263          1.0360            1.0343        11.21
SOARPQ-shift0.5-m32-nl111-np8                            954.23       123.90     1_078.13       0.4887          1.0737            1.0716         8.70
IVFPQ-m32-nl111-np10                                     828.03       119.50       947.53       0.4887          1.0737            1.0716         6.21
IVFPQ-m64-nl111-np10                                     915.09       176.41     1_091.50       0.6263          1.0360            1.0343        11.21
SOARPQ-shift0.5-m32-nl111-np10                           954.23       143.02     1_097.25       0.4887          1.0737            1.0716         8.70
IVFPQ-m32-nl158-np1                                    1_038.52        62.44     1_100.96       0.4533          1.0858            1.0804         7.77
IVFPQ-m64-nl158-np1                                    1_126.66        80.19     1_206.85       0.5656          1.0517            1.0429        14.24
SOARPQ-shift0.5-m32-nl158-np1                          1_194.78        69.10     1_263.88       0.4822          1.0778            1.0745        10.26
IVFPQ-m32-nl158-np2                                    1_038.52        71.75     1_110.27       0.4893          1.0730            1.0718         7.77
IVFPQ-m64-nl158-np2                                    1_126.66        96.66     1_223.31       0.6252          1.0363            1.0342        14.24
SOARPQ-shift0.5-m32-nl158-np2                          1_194.78        76.88     1_271.65       0.4921          1.0726            1.0714        10.26
IVFPQ-m32-nl158-np4                                    1_038.52        81.93     1_120.45       0.4931          1.0718            1.0708         7.77
IVFPQ-m64-nl158-np4                                    1_126.66       112.05     1_238.71       0.6322          1.0348            1.0333        14.24
SOARPQ-shift0.5-m32-nl158-np4                          1_194.78        84.98     1_279.75       0.4932          1.0717            1.0707        10.26
IVFPQ-m32-nl158-np7                                    1_038.52        98.30     1_136.83       0.4933          1.0717            1.0707         7.77
IVFPQ-m64-nl158-np7                                    1_126.66       136.48     1_263.13       0.6329          1.0347            1.0332        14.24
SOARPQ-shift0.5-m32-nl158-np7                          1_194.78        96.44     1_291.22       0.4933          1.0717            1.0707        10.26
IVFPQ-m32-nl158-np8                                    1_038.52       101.84     1_140.37       0.4933          1.0717            1.0707         7.77
IVFPQ-m64-nl158-np8                                    1_126.66       145.43     1_272.09       0.6329          1.0347            1.0332        14.24
SOARPQ-shift0.5-m32-nl158-np8                          1_194.78       102.66     1_297.44       0.4933          1.0717            1.0707        10.26
IVFPQ-m32-nl158-np12                                   1_038.52       115.76     1_154.28       0.4933          1.0717            1.0707         7.77
IVFPQ-m64-nl158-np12                                   1_126.66       178.41     1_305.07       0.6329          1.0347            1.0332        14.24
SOARPQ-shift0.5-m32-nl158-np12                         1_194.78       125.01     1_319.79       0.4933          1.0717            1.0707        10.26
IVFPQ-m32-nl223-np1                                      848.30        54.08       902.39       0.4063          1.1015            1.0960         9.93
IVFPQ-m64-nl223-np1                                      921.11        70.38       991.49       0.4889          1.0698            1.0619        18.43
SOARPQ-shift0.5-m32-nl223-np1                            997.71        63.55     1_061.26       0.4647          1.0813            1.0790        12.42
IVFPQ-m32-nl223-np2                                      848.30        66.41       914.71       0.4684          1.0788            1.0771         9.93
IVFPQ-m64-nl223-np2                                      921.11        88.79     1_009.89       0.5916          1.0430            1.0398        18.43
SOARPQ-shift0.5-m32-nl223-np2                            997.71        74.72     1_072.43       0.4845          1.0744            1.0728        12.42
IVFPQ-m32-nl223-np4                                      848.30        78.74       927.04       0.4891          1.0725            1.0711         9.93
IVFPQ-m64-nl223-np4                                      921.11       108.50     1_029.60       0.6300          1.0350            1.0334        18.43
SOARPQ-shift0.5-m32-nl223-np4                            997.71        83.77     1_081.48       0.4906          1.0722            1.0705        12.42
IVFPQ-m32-nl223-np8                                      848.30        94.78       943.08       0.4908          1.0720            1.0705         9.93
IVFPQ-m64-nl223-np8                                      921.11       138.62     1_059.73       0.6333          1.0343            1.0327        18.43
SOARPQ-shift0.5-m32-nl223-np8                            997.71        97.11     1_094.82       0.4908          1.0720            1.0705        12.42
IVFPQ-m32-nl223-np11                                     848.30       107.56       955.87       0.4908          1.0720            1.0705         9.93
IVFPQ-m64-nl223-np11                                     921.11       163.68     1_084.79       0.6333          1.0343            1.0327        18.43
SOARPQ-shift0.5-m32-nl223-np11                           997.71       115.87     1_113.58       0.4908          1.0720            1.0705        12.42
IVFPQ-m32-nl223-np14                                     848.30       121.85       970.15       0.4908          1.0720            1.0705         9.93
IVFPQ-m64-nl223-np14                                     921.11       182.15     1_103.26       0.6333          1.0343            1.0327        18.43
SOARPQ-shift0.5-m32-nl223-np14                           997.71       118.68     1_116.39       0.4908          1.0720            1.0705        12.42
IVFPQ-m32-nl316-np1                                      885.01        50.01       935.02       0.3503          1.1213            1.1184        13.02
IVFPQ-m64-nl316-np1                                      985.29        58.35     1_043.64       0.3990          1.0925            1.0871        24.42
SOARPQ-shift0.5-m32-nl316-np1                          1_093.07        56.52     1_149.59       0.4261          1.0933            1.0924        15.52
IVFPQ-m32-nl316-np2                                      885.01        58.71       943.72       0.4261          1.0917            1.0908        13.02
IVFPQ-m64-nl316-np2                                      985.29        72.25     1_057.55       0.5212          1.0577            1.0551        24.42
SOARPQ-shift0.5-m32-nl316-np2                          1_093.07        68.53     1_161.60       0.4658          1.0802            1.0791        15.52
IVFPQ-m32-nl316-np4                                      885.01        72.98       957.99       0.4735          1.0772            1.0760        13.02
IVFPQ-m64-nl316-np4                                      985.29       100.15     1_085.44       0.6051          1.0398            1.0378        24.42
SOARPQ-shift0.5-m32-nl316-np4                          1_093.07        80.81     1_173.89       0.4837          1.0745            1.0734        15.52
IVFPQ-m32-nl316-np8                                      885.01       102.12       987.13       0.4869          1.0734            1.0722        13.02
IVFPQ-m64-nl316-np8                                      985.29       134.60     1_119.89       0.6333          1.0342            1.0327        24.42
SOARPQ-shift0.5-m32-nl316-np8                          1_093.07        94.69     1_187.76       0.4871          1.0733            1.0721        15.52
IVFPQ-m32-nl316-np15                                     885.01       121.16     1_006.17       0.4874          1.0732            1.0720        13.02
IVFPQ-m64-nl316-np15                                     985.29       183.80     1_169.09       0.6347          1.0339            1.0324        24.42
SOARPQ-shift0.5-m32-nl316-np15                         1_093.07       119.91     1_212.99       0.4874          1.0732            1.0720        15.52
IVFPQ-m32-nl316-np17                                     885.01       128.64     1_013.65       0.4874          1.0732            1.0720        13.02
IVFPQ-m64-nl316-np17                                     985.29       197.39     1_182.68       0.6347          1.0339            1.0324        24.42
SOARPQ-shift0.5-m32-nl316-np17                         1_093.07       125.94     1_219.02       0.4874          1.0732            1.0720        15.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
Sweep B: rule comparison at nlist=158
Building SOAR-PQ (rule=near, nlist=158)...
Running SOARPQ-near-np1...
Running SOARPQ-near-np2...
Running SOARPQ-near-np4...
Running SOARPQ-near-np7...
Running SOARPQ-near-np8...
Running SOARPQ-near-np12...
Building SOAR-PQ (rule=shift0.3, nlist=158)...
Running SOARPQ-shift0.3-np1...
Running SOARPQ-shift0.3-np2...
Running SOARPQ-shift0.3-np4...
Running SOARPQ-shift0.3-np7...
Running SOARPQ-shift0.3-np8...
Running SOARPQ-shift0.3-np12...
Building SOAR-PQ (rule=shift0.7, nlist=158)...
Running SOARPQ-shift0.7-np1...
Running SOARPQ-shift0.7-np2...
Running SOARPQ-shift0.7-np4...
Running SOARPQ-shift0.7-np7...
Running SOARPQ-shift0.7-np8...
Running SOARPQ-shift0.7-np12...
Building SOAR-PQ (rule=orth1, nlist=158)...
Running SOARPQ-orth1-np1...
Running SOARPQ-orth1-np2...
Running SOARPQ-orth1-np4...
Running SOARPQ-orth1-np7...
Running SOARPQ-orth1-np8...
Running SOARPQ-orth1-np12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.08     1_285.21     1_353.29       1.0000          1.0000            1.0000        97.66
SOARPQ-near-np1                                        1_179.45        69.86     1_249.31       0.4811          1.0783            1.0747        10.26
SOARPQ-near-np2                                        1_179.45        76.67     1_256.12       0.4920          1.0726            1.0714        10.26
SOARPQ-near-np4                                        1_179.45        85.76     1_265.21       0.4932          1.0717            1.0707        10.26
SOARPQ-near-np7                                        1_179.45        98.75     1_278.20       0.4933          1.0717            1.0707        10.26
SOARPQ-near-np8                                        1_179.45       100.40     1_279.85       0.4933          1.0717            1.0707        10.26
SOARPQ-near-np12                                       1_179.45       126.05     1_305.50       0.4933          1.0717            1.0707        10.26
SOARPQ-shift0.3-np1                                    1_194.05        70.92     1_264.97       0.4820          1.0779            1.0744        10.26
SOARPQ-shift0.3-np2                                    1_194.05        76.70     1_270.75       0.4922          1.0725            1.0714        10.26
SOARPQ-shift0.3-np4                                    1_194.05        85.05     1_279.10       0.4932          1.0717            1.0707        10.26
SOARPQ-shift0.3-np7                                    1_194.05        97.80     1_291.85       0.4933          1.0717            1.0707        10.26
SOARPQ-shift0.3-np8                                    1_194.05       103.47     1_297.52       0.4933          1.0717            1.0707        10.26
SOARPQ-shift0.3-np12                                   1_194.05       123.68     1_317.73       0.4933          1.0717            1.0707        10.26
SOARPQ-shift0.7-np1                                    1_190.03        69.92     1_259.95       0.4822          1.0778            1.0745        10.26
SOARPQ-shift0.7-np2                                    1_190.03        77.25     1_267.28       0.4921          1.0726            1.0714        10.26
SOARPQ-shift0.7-np4                                    1_190.03        86.45     1_276.48       0.4932          1.0717            1.0707        10.26
SOARPQ-shift0.7-np7                                    1_190.03        96.92     1_286.95       0.4933          1.0717            1.0707        10.26
SOARPQ-shift0.7-np8                                    1_190.03       102.78     1_292.81       0.4933          1.0717            1.0707        10.26
SOARPQ-shift0.7-np12                                   1_190.03       123.76     1_313.79       0.4933          1.0717            1.0707        10.26
SOARPQ-orth1-np1                                       1_237.63        69.36     1_306.99       0.4818          1.0780            1.0747        10.26
SOARPQ-orth1-np2                                       1_237.63        75.83     1_313.46       0.4921          1.0725            1.0714        10.26
SOARPQ-orth1-np4                                       1_237.63        86.13     1_323.76       0.4932          1.0717            1.0707        10.26
SOARPQ-orth1-np7                                       1_237.63        97.57     1_335.20       0.4933          1.0717            1.0707        10.26
SOARPQ-orth1-np8                                       1_237.63       103.87     1_341.50       0.4933          1.0717            1.0707        10.26
SOARPQ-orth1-np12                                      1_237.63       128.09     1_365.72       0.4933          1.0717            1.0707        10.26
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-PQ - Euclidean (Cell embeddings, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-PQ vs IVF-PQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.89     1_277.92     1_345.81       1.0000          1.0000            1.0000        97.66
IVFPQ-m32-nl111-np1                                      845.02        51.80       896.82       0.7161          1.1725            1.0913         6.21
IVFPQ-m64-nl111-np1                                      932.70        65.61       998.31       0.7271          1.1632            1.0814        11.21
SOARPQ-shift0.5-m32-nl111-np1                            950.64        62.93     1_013.57       0.8225          1.0684            1.0416         8.71
IVFPQ-m32-nl111-np2                                      845.02        65.95       910.97       0.8298          1.0580            1.0361         6.21
IVFPQ-m64-nl111-np2                                      932.70        89.30     1_022.00       0.8500          1.0474            1.0256        11.21
SOARPQ-shift0.5-m32-nl111-np2                            950.64        87.70     1_038.33       0.8541          1.0420            1.0307         8.71
IVFPQ-m32-nl111-np4                                      845.02        94.60       939.62       0.8597          1.0359            1.0284         6.21
IVFPQ-m64-nl111-np4                                      932.70       135.91     1_068.61       0.8830          1.0248            1.0183        11.21
SOARPQ-shift0.5-m32-nl111-np4                            950.64       123.28     1_073.92       0.8610          1.0364            1.0285         8.71
IVFPQ-m32-nl111-np5                                      845.02       106.71       951.73       0.8614          1.0348            1.0280         6.21
IVFPQ-m64-nl111-np5                                      932.70       158.06     1_090.77       0.8850          1.0236            1.0180        11.21
SOARPQ-shift0.5-m32-nl111-np5                            950.64       141.70     1_092.34       0.8616          1.0356            1.0282         8.71
IVFPQ-m32-nl111-np8                                      845.02       146.58       991.60       0.8625          1.0342            1.0276         6.21
IVFPQ-m64-nl111-np8                                      932.70       231.27     1_163.97       0.8863          1.0230            1.0176        11.21
SOARPQ-shift0.5-m32-nl111-np8                            950.64       190.49     1_141.13       0.8623          1.0346            1.0277         8.71
IVFPQ-m32-nl111-np10                                     845.02       172.40     1_017.42       0.8626          1.0342            1.0275         6.21
IVFPQ-m64-nl111-np10                                     932.70       270.36     1_203.07       0.8864          1.0230            1.0176        11.21
SOARPQ-shift0.5-m32-nl111-np10                           950.64       220.97     1_171.60       0.8625          1.0343            1.0276         8.71
IVFPQ-m32-nl158-np1                                    1_055.48        58.72     1_114.19       0.7153          1.1692            1.0921         7.77
IVFPQ-m64-nl158-np1                                    1_154.44        60.00     1_214.44       0.7237          1.1621            1.0841        14.24
SOARPQ-shift0.5-m32-nl158-np1                          1_194.82        58.34     1_253.16       0.8271          1.0664            1.0389        10.29
IVFPQ-m32-nl158-np2                                    1_055.48        60.01     1_115.48       0.8374          1.0537            1.0323         7.77
IVFPQ-m64-nl158-np2                                    1_154.44        84.34     1_238.79       0.8532          1.0459            1.0235        14.24
SOARPQ-shift0.5-m32-nl158-np2                          1_194.82        75.99     1_270.81       0.8651          1.0379            1.0263        10.29
IVFPQ-m32-nl158-np4                                    1_055.48        83.34     1_138.82       0.8722          1.0300            1.0228         7.77
IVFPQ-m64-nl158-np4                                    1_154.44       118.31     1_272.75       0.8907          1.0218            1.0154        14.24
SOARPQ-shift0.5-m32-nl158-np4                          1_194.82       105.70     1_300.52       0.8742          1.0308            1.0228        10.29
IVFPQ-m32-nl158-np7                                    1_055.48       115.67     1_171.14       0.8764          1.0278            1.0217         7.77
IVFPQ-m64-nl158-np7                                    1_154.44       171.61     1_326.05       0.8951          1.0196            1.0146        14.24
SOARPQ-shift0.5-m32-nl158-np7                          1_194.82       148.83     1_343.65       0.8762          1.0287            1.0220        10.29
IVFPQ-m32-nl158-np8                                    1_055.48       125.06     1_180.54       0.8766          1.0277            1.0216         7.77
IVFPQ-m64-nl158-np8                                    1_154.44       186.84     1_341.28       0.8954          1.0195            1.0145        14.24
SOARPQ-shift0.5-m32-nl158-np8                          1_194.82       158.64     1_353.46       0.8765          1.0284            1.0218        10.29
IVFPQ-m32-nl158-np12                                   1_055.48       164.65     1_220.13       0.8768          1.0277            1.0215         7.77
IVFPQ-m64-nl158-np12                                   1_154.44       259.13     1_413.58       0.8956          1.0194            1.0145        14.24
SOARPQ-shift0.5-m32-nl158-np12                         1_194.82       207.12     1_401.94       0.8767          1.0279            1.0216        10.29
IVFPQ-m32-nl223-np1                                      843.09        47.12       890.21       0.6921          1.1905            1.1182         9.93
IVFPQ-m64-nl223-np1                                      937.35        56.36       993.70       0.6987          1.1833            1.1111        18.43
SOARPQ-shift0.5-m32-nl223-np1                            989.06        52.61     1_041.67       0.8163          1.0795            1.0457        12.44
IVFPQ-m32-nl223-np2                                      843.09        55.58       898.67       0.8302          1.0608            1.0354         9.93
IVFPQ-m64-nl223-np2                                      937.35        70.66     1_008.01       0.8444          1.0531            1.0266        18.43
SOARPQ-shift0.5-m32-nl223-np2                            989.06        66.30     1_055.37       0.8673          1.0408            1.0255        12.44
IVFPQ-m32-nl223-np4                                      843.09        72.09       915.18       0.8770          1.0286            1.0206         9.93
IVFPQ-m64-nl223-np4                                      937.35        97.12     1_034.46       0.8951          1.0206            1.0142        18.43
SOARPQ-shift0.5-m32-nl223-np4                            989.06       120.03     1_109.09       0.8788          1.0317            1.0210        12.44
IVFPQ-m32-nl223-np8                                      843.09       104.14       947.23       0.8831          1.0253            1.0190         9.93
IVFPQ-m64-nl223-np8                                      937.35       150.37     1_087.71       0.9021          1.0172            1.0128        18.43
SOARPQ-shift0.5-m32-nl223-np8                            989.06       133.67     1_122.73       0.8825          1.0270            1.0194        12.44
IVFPQ-m32-nl223-np11                                     843.09       128.52       971.61       0.8835          1.0251            1.0189         9.93
IVFPQ-m64-nl223-np11                                     937.35       194.14     1_131.48       0.9025          1.0170            1.0127        18.43
SOARPQ-shift0.5-m32-nl223-np11                           989.06       164.62     1_153.69       0.8832          1.0259            1.0191        12.44
IVFPQ-m32-nl223-np14                                     843.09       151.66       994.75       0.8836          1.0251            1.0188         9.93
IVFPQ-m64-nl223-np14                                     937.35       235.42     1_172.76       0.9026          1.0170            1.0126        18.43
SOARPQ-shift0.5-m32-nl223-np14                           989.06       195.01     1_184.08       0.8835          1.0254            1.0189        12.44
IVFPQ-m32-nl316-np1                                      908.72        47.75       956.47       0.6743          1.2059            1.1402        13.02
IVFPQ-m64-nl316-np1                                      991.30        54.93     1_046.23       0.6787          1.2003            1.1353        24.42
SOARPQ-shift0.5-m32-nl316-np1                          1_067.43        51.41     1_118.84       0.8095          1.0848            1.0492        15.56
IVFPQ-m32-nl316-np2                                      908.72        53.88       962.60       0.8249          1.0652            1.0373        13.02
IVFPQ-m64-nl316-np2                                      991.30        67.36     1_058.65       0.8350          1.0594            1.0302        24.42
SOARPQ-shift0.5-m32-nl316-np2                          1_067.43        63.96     1_131.39       0.8720          1.0397            1.0237        15.56
IVFPQ-m32-nl316-np4                                      908.72        68.71       977.43       0.8833          1.0261            1.0182        13.02
IVFPQ-m64-nl316-np4                                      991.30        89.65     1_080.94       0.8979          1.0200            1.0129        24.42
SOARPQ-shift0.5-m32-nl316-np4                          1_067.43        82.07     1_149.50       0.8862          1.0293            1.0184        15.56
IVFPQ-m32-nl316-np8                                      908.72        92.87     1_001.59       0.8918          1.0216            1.0159        13.02
IVFPQ-m64-nl316-np8                                      991.30       133.14     1_124.44       0.9071          1.0153            1.0110        24.42
SOARPQ-shift0.5-m32-nl316-np8                          1_067.43       118.59     1_186.01       0.8908          1.0239            1.0166        15.56
IVFPQ-m32-nl316-np15                                     908.72       135.93     1_044.65       0.8924          1.0213            1.0158        13.02
IVFPQ-m64-nl316-np15                                     991.30       210.29     1_201.59       0.9077          1.0150            1.0109        24.42
SOARPQ-shift0.5-m32-nl316-np15                         1_067.43       168.66     1_236.09       0.8921          1.0217            1.0159        15.56
IVFPQ-m32-nl316-np17                                     908.72       155.78     1_064.50       0.8924          1.0213            1.0158        13.02
IVFPQ-m64-nl316-np17                                     991.30       235.14     1_226.44       0.9077          1.0150            1.0109        24.42
SOARPQ-shift0.5-m32-nl316-np17                         1_067.43       185.43     1_252.86       0.8922          1.0215            1.0158        15.56
-----------------------------------------------------------------------------------------------------------------------------------------------------
Sweep B: rule comparison at nlist=158
Building SOAR-PQ (rule=near, nlist=158)...
Running SOARPQ-near-np1...
Running SOARPQ-near-np2...
Running SOARPQ-near-np4...
Running SOARPQ-near-np7...
Running SOARPQ-near-np8...
Running SOARPQ-near-np12...
Building SOAR-PQ (rule=shift0.3, nlist=158)...
Running SOARPQ-shift0.3-np1...
Running SOARPQ-shift0.3-np2...
Running SOARPQ-shift0.3-np4...
Running SOARPQ-shift0.3-np7...
Running SOARPQ-shift0.3-np8...
Running SOARPQ-shift0.3-np12...
Building SOAR-PQ (rule=shift0.7, nlist=158)...
Running SOARPQ-shift0.7-np1...
Running SOARPQ-shift0.7-np2...
Running SOARPQ-shift0.7-np4...
Running SOARPQ-shift0.7-np7...
Running SOARPQ-shift0.7-np8...
Running SOARPQ-shift0.7-np12...
Building SOAR-PQ (rule=orth1, nlist=158)...
Running SOARPQ-orth1-np1...
Running SOARPQ-orth1-np2...
Running SOARPQ-orth1-np4...
Running SOARPQ-orth1-np7...
Running SOARPQ-orth1-np8...
Running SOARPQ-orth1-np12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.89     1_277.92     1_345.81       1.0000          1.0000            1.0000        97.66
SOARPQ-near-np1                                        1_201.06        57.66     1_258.71       0.8252          1.0682            1.0366        10.29
SOARPQ-near-np2                                        1_201.06        74.68     1_275.74       0.8660          1.0363            1.0250        10.29
SOARPQ-near-np4                                        1_201.06       105.98     1_307.04       0.8748          1.0297            1.0224        10.29
SOARPQ-near-np7                                        1_201.06       144.16     1_345.22       0.8765          1.0282            1.0218        10.29
SOARPQ-near-np8                                        1_201.06       156.29     1_357.34       0.8767          1.0280            1.0217        10.29
SOARPQ-near-np12                                       1_201.06       203.87     1_404.93       0.8768          1.0278            1.0215        10.29
SOARPQ-shift0.3-np1                                    1_197.54        57.90     1_255.44       0.8284          1.0648            1.0378        10.29
SOARPQ-shift0.3-np2                                    1_197.54        76.74     1_274.27       0.8659          1.0368            1.0256        10.29
SOARPQ-shift0.3-np4                                    1_197.54       103.07     1_300.61       0.8744          1.0302            1.0226        10.29
SOARPQ-shift0.3-np7                                    1_197.54       144.77     1_342.31       0.8763          1.0285            1.0219        10.29
SOARPQ-shift0.3-np8                                    1_197.54       158.83     1_356.36       0.8765          1.0282            1.0218        10.29
SOARPQ-shift0.3-np12                                   1_197.54       207.54     1_405.08       0.8767          1.0279            1.0216        10.29
SOARPQ-shift0.7-np1                                    1_188.98        58.16     1_247.13       0.8245          1.0690            1.0403        10.29
SOARPQ-shift0.7-np2                                    1_188.98        75.29     1_264.26       0.8641          1.0391            1.0267        10.29
SOARPQ-shift0.7-np4                                    1_188.98       106.57     1_295.55       0.8739          1.0314            1.0231        10.29
SOARPQ-shift0.7-np7                                    1_188.98       144.47     1_333.45       0.8761          1.0290            1.0220        10.29
SOARPQ-shift0.7-np8                                    1_188.98       159.00     1_347.98       0.8764          1.0286            1.0219        10.29
SOARPQ-shift0.7-np12                                   1_188.98       210.38     1_399.36       0.8767          1.0279            1.0216        10.29
SOARPQ-orth1-np1                                       1_234.22        57.84     1_292.05       0.8253          1.0684            1.0381        10.29
SOARPQ-orth1-np2                                       1_234.22        75.05     1_309.26       0.8655          1.0373            1.0256        10.29
SOARPQ-orth1-np4                                       1_234.22       103.28     1_337.50       0.8745          1.0303            1.0227        10.29
SOARPQ-orth1-np7                                       1_234.22       147.07     1_381.29       0.8763          1.0285            1.0219        10.29
SOARPQ-orth1-np8                                       1_234.22       159.36     1_393.58       0.8766          1.0282            1.0218        10.29
SOARPQ-orth1-np12                                      1_234.22       204.38     1_438.59       0.8768          1.0279            1.0216        10.29
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-PQ - Cosine (Cell embeddings, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-PQ vs IVF-PQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.00     1_324.56     1_393.55       1.0000          1.0000            1.0000        97.85
IVFPQ-m32-nl111-np1                                      863.28        50.10       913.38       0.7645          1.1434            1.0647         6.21
IVFPQ-m64-nl111-np1                                      943.74        62.43     1_006.16       0.7727          1.1362            1.0548        11.21
SOARPQ-orth1-m32-nl111-np1                             1_001.82        59.79     1_061.61       0.8457          1.0729            1.0369         8.71
IVFPQ-m32-nl111-np2                                      863.28        61.75       925.03       0.8646          1.0446            1.0276         6.21
IVFPQ-m64-nl111-np2                                      943.74        83.66     1_027.40       0.8771          1.0374            1.0205        11.21
SOARPQ-orth1-m32-nl111-np2                             1_001.82        79.30     1_081.11       0.8758          1.0440            1.0260         8.71
IVFPQ-m32-nl111-np4                                      863.28        85.82       949.10       0.8839          1.0305            1.0223         6.21
IVFPQ-m64-nl111-np4                                      943.74       128.20     1_071.94       0.8973          1.0232            1.0163        11.21
SOARPQ-orth1-m32-nl111-np4                             1_001.82       114.43     1_116.24       0.8831          1.0344            1.0229         8.71
IVFPQ-m32-nl111-np5                                      863.28       100.07       963.36       0.8848          1.0300            1.0220         6.21
IVFPQ-m64-nl111-np5                                      943.74       149.81     1_093.55       0.8984          1.0226            1.0160        11.21
SOARPQ-orth1-m32-nl111-np5                             1_001.82       128.88     1_130.70       0.8841          1.0327            1.0226         8.71
IVFPQ-m32-nl111-np8                                      863.28       135.87       999.15       0.8854          1.0297            1.0218         6.21
IVFPQ-m64-nl111-np8                                      943.74       215.51     1_159.24       0.8990          1.0224            1.0159        11.21
SOARPQ-orth1-m32-nl111-np8                             1_001.82       172.68     1_174.50       0.8850          1.0307            1.0220         8.71
IVFPQ-m32-nl111-np10                                     863.28       159.88     1_023.16       0.8854          1.0297            1.0218         6.21
IVFPQ-m64-nl111-np10                                     943.74       263.52     1_207.26       0.8990          1.0224            1.0159        11.21
SOARPQ-orth1-m32-nl111-np10                            1_001.82       197.46     1_199.28       0.8853          1.0301            1.0218         8.71
IVFPQ-m32-nl158-np1                                    1_082.98        46.83     1_129.82       0.7522          1.1555            1.0758         7.77
IVFPQ-m64-nl158-np1                                    1_173.62        57.15     1_230.77       0.7590          1.1505            1.0693        14.24
SOARPQ-orth1-m32-nl158-np1                             1_249.11        54.46     1_303.57       0.8447          1.0745            1.0354        10.29
IVFPQ-m32-nl158-np2                                    1_082.98        55.98     1_138.96       0.8653          1.0449            1.0256         7.77
IVFPQ-m64-nl158-np2                                    1_173.62        74.35     1_247.98       0.8761          1.0399            1.0200        14.24
SOARPQ-orth1-m32-nl158-np2                             1_249.11        72.25     1_321.36       0.8832          1.0401            1.0226        10.29
IVFPQ-m32-nl158-np4                                    1_082.98        72.22     1_155.21       0.8923          1.0252            1.0186         7.77
IVFPQ-m64-nl158-np4                                    1_173.62       104.72     1_278.35       0.9042          1.0202            1.0140        14.24
SOARPQ-orth1-m32-nl158-np4                             1_249.11        90.42     1_339.53       0.8917          1.0299            1.0194        10.29
IVFPQ-m32-nl158-np7                                    1_082.98       100.49     1_183.47       0.8945          1.0241            1.0181         7.77
IVFPQ-m64-nl158-np7                                    1_173.62       153.84     1_327.46       0.9065          1.0190            1.0136        14.24
SOARPQ-orth1-m32-nl158-np7                             1_249.11       126.88     1_375.99       0.8940          1.0257            1.0184        10.29
IVFPQ-m32-nl158-np8                                    1_082.98       107.88     1_190.87       0.8946          1.0240            1.0181         7.77
IVFPQ-m64-nl158-np8                                    1_173.62       172.27     1_345.89       0.9066          1.0190            1.0136        14.24
SOARPQ-orth1-m32-nl158-np8                             1_249.11       139.73     1_388.84       0.8943          1.0252            1.0183        10.29
IVFPQ-m32-nl158-np12                                   1_082.98       144.73     1_227.71       0.8947          1.0240            1.0181         7.77
IVFPQ-m64-nl158-np12                                   1_173.62       235.29     1_408.91       0.9067          1.0189            1.0135        14.24
SOARPQ-orth1-m32-nl158-np12                            1_249.11       179.72     1_428.83       0.8946          1.0243            1.0181        10.29
IVFPQ-m32-nl223-np1                                      859.95        45.69       905.64       0.7294          1.1793            1.1017         9.93
IVFPQ-m64-nl223-np1                                      954.55        55.01     1_009.56       0.7345          1.1745            1.0950        18.43
SOARPQ-orth1-m32-nl223-np1                             1_067.36        51.06     1_118.43       0.8375          1.0792            1.0390        12.44
IVFPQ-m32-nl223-np2                                      859.95        53.28       913.23       0.8598          1.0505            1.0273         9.93
IVFPQ-m64-nl223-np2                                      954.55        67.77     1_022.32       0.8698          1.0453            1.0215        18.43
SOARPQ-orth1-m32-nl223-np2                             1_067.36        62.02     1_129.38       0.8844          1.0391            1.0216        12.44
IVFPQ-m32-nl223-np4                                      859.95        65.67       925.62       0.8955          1.0240            1.0173         9.93
IVFPQ-m64-nl223-np4                                      954.55        92.43     1_046.98       0.9083          1.0185            1.0126        18.43
SOARPQ-orth1-m32-nl223-np4                             1_067.36        78.37     1_145.73       0.8948          1.0289            1.0180        12.44
IVFPQ-m32-nl223-np8                                      859.95        92.42       952.37       0.8984          1.0224            1.0166         9.93
IVFPQ-m64-nl223-np8                                      954.55       139.22     1_093.77       0.9116          1.0168            1.0119        18.43
SOARPQ-orth1-m32-nl223-np8                             1_067.36       113.10     1_180.46       0.8980          1.0237            1.0169        12.44
IVFPQ-m32-nl223-np11                                     859.95       110.16       970.11       0.8986          1.0223            1.0166         9.93
IVFPQ-m64-nl223-np11                                     954.55       176.00     1_130.55       0.9118          1.0168            1.0119        18.43
SOARPQ-orth1-m32-nl223-np11                            1_067.36       136.83     1_204.19       0.8984          1.0228            1.0167        12.44
IVFPQ-m32-nl223-np14                                     859.95       129.68       989.63       0.8986          1.0223            1.0166         9.93
IVFPQ-m64-nl223-np14                                     954.55       218.88     1_173.43       0.9118          1.0168            1.0119        18.43
SOARPQ-orth1-m32-nl223-np14                            1_067.36       165.87     1_233.23       0.8986          1.0225            1.0166        12.44
IVFPQ-m32-nl316-np1                                      922.26        47.37       969.64       0.7028          1.2100            1.1294        13.02
IVFPQ-m64-nl316-np1                                    1_006.49        54.68     1_061.18       0.7064          1.2057            1.1253        24.42
SOARPQ-orth1-m32-nl316-np1                             1_156.88        50.78     1_207.66       0.8276          1.0861            1.0428        15.56
IVFPQ-m32-nl316-np2                                      922.26        52.71       974.98       0.8497          1.0588            1.0299        13.02
IVFPQ-m64-nl316-np2                                    1_006.49        65.65     1_072.15       0.8576          1.0543            1.0245        24.42
SOARPQ-orth1-m32-nl316-np2                             1_156.88        59.82     1_216.70       0.8875          1.0362            1.0203        15.56
IVFPQ-m32-nl316-np4                                      922.26        62.58       984.85       0.8998          1.0219            1.0153        13.02
IVFPQ-m64-nl316-np4                                    1_006.49        84.07     1_090.56       0.9104          1.0175            1.0115        24.42
SOARPQ-orth1-m32-nl316-np4                             1_156.88        72.53     1_229.41       0.9009          1.0258            1.0159        15.56
IVFPQ-m32-nl316-np8                                      922.26        84.20     1_006.46       0.9045          1.0193            1.0143        13.02
IVFPQ-m64-nl316-np8                                    1_006.49       126.37     1_132.86       0.9154          1.0150            1.0105        24.42
SOARPQ-orth1-m32-nl316-np8                             1_156.88        99.10     1_255.97       0.9040          1.0211            1.0146        15.56
IVFPQ-m32-nl316-np15                                     922.26       117.86     1_040.12       0.9047          1.0192            1.0143        13.02
IVFPQ-m64-nl316-np15                                   1_006.49       199.91     1_206.40       0.9156          1.0149            1.0105        24.42
SOARPQ-orth1-m32-nl316-np15                            1_156.88       146.20     1_303.08       0.9046          1.0195            1.0143        15.56
IVFPQ-m32-nl316-np17                                     922.26       128.81     1_051.07       0.9047          1.0192            1.0143        13.02
IVFPQ-m64-nl316-np17                                   1_006.49       215.77     1_222.26       0.9156          1.0149            1.0105        24.42
SOARPQ-orth1-m32-nl316-np17                            1_156.88       160.36     1_317.24       0.9047          1.0193            1.0143        15.56
-----------------------------------------------------------------------------------------------------------------------------------------------------
Sweep B: rule comparison at nlist=158
Building SOAR-PQ (rule=near, nlist=158)...
Running SOARPQ-near-np1...
Running SOARPQ-near-np2...
Running SOARPQ-near-np4...
Running SOARPQ-near-np7...
Running SOARPQ-near-np8...
Running SOARPQ-near-np12...
Building SOAR-PQ (rule=shift0.3, nlist=158)...
Running SOARPQ-shift0.3-np1...
Running SOARPQ-shift0.3-np2...
Running SOARPQ-shift0.3-np4...
Running SOARPQ-shift0.3-np7...
Running SOARPQ-shift0.3-np8...
Running SOARPQ-shift0.3-np12...
Building SOAR-PQ (rule=shift0.7, nlist=158)...
Running SOARPQ-shift0.7-np1...
Running SOARPQ-shift0.7-np2...
Running SOARPQ-shift0.7-np4...
Running SOARPQ-shift0.7-np7...
Running SOARPQ-shift0.7-np8...
Running SOARPQ-shift0.7-np12...
Building SOAR-PQ (rule=orth1, nlist=158)...
Running SOARPQ-orth1-np1...
Running SOARPQ-orth1-np2...
Running SOARPQ-orth1-np4...
Running SOARPQ-orth1-np7...
Running SOARPQ-orth1-np8...
Running SOARPQ-orth1-np12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        69.00     1_324.56     1_393.55       1.0000          1.0000            1.0000        97.85
SOARPQ-near-np1                                        1_206.98        53.84     1_260.81       0.8509          1.0639            1.0332        10.27
SOARPQ-near-np2                                        1_206.98        67.40     1_274.38       0.8852          1.0347            1.0218        10.27
SOARPQ-near-np4                                        1_206.98        90.13     1_297.11       0.8926          1.0271            1.0191        10.27
SOARPQ-near-np7                                        1_206.98       122.98     1_329.96       0.8943          1.0248            1.0183        10.27
SOARPQ-near-np8                                        1_206.98       141.53     1_348.51       0.8945          1.0245            1.0182        10.27
SOARPQ-near-np12                                       1_206.98       182.16     1_389.13       0.8946          1.0241            1.0181        10.27
SOARPQ-shift0.3-np1                                    1_226.91        53.87     1_280.77       0.8494          1.0676            1.0347        10.29
SOARPQ-shift0.3-np2                                    1_226.91        69.68     1_296.59       0.8836          1.0379            1.0224        10.29
SOARPQ-shift0.3-np4                                    1_226.91        92.15     1_319.05       0.8915          1.0290            1.0195        10.29
SOARPQ-shift0.3-np7                                    1_226.91       126.69     1_353.59       0.8940          1.0254            1.0184        10.29
SOARPQ-shift0.3-np8                                    1_226.91       140.27     1_367.18       0.8942          1.0250            1.0183        10.29
SOARPQ-shift0.3-np12                                   1_226.91       178.96     1_405.86       0.8946          1.0242            1.0181        10.29
SOARPQ-shift0.7-np1                                    1_211.76        54.18     1_265.94       0.8440          1.0757            1.0365        10.29
SOARPQ-shift0.7-np2                                    1_211.76        69.19     1_280.95       0.8807          1.0430            1.0232        10.29
SOARPQ-shift0.7-np4                                    1_211.76        92.96     1_304.72       0.8902          1.0318            1.0200        10.29
SOARPQ-shift0.7-np7                                    1_211.76       130.16     1_341.92       0.8936          1.0264            1.0186        10.29
SOARPQ-shift0.7-np8                                    1_211.76       141.79     1_353.54       0.8939          1.0257            1.0184        10.29
SOARPQ-shift0.7-np12                                   1_211.76       182.58     1_394.34       0.8946          1.0244            1.0182        10.29
SOARPQ-orth1-np1                                       1_247.61        54.64     1_302.25       0.8447          1.0745            1.0354        10.29
SOARPQ-orth1-np2                                       1_247.61        67.48     1_315.09       0.8832          1.0401            1.0226        10.29
SOARPQ-orth1-np4                                       1_247.61        92.45     1_340.06       0.8917          1.0299            1.0194        10.29
SOARPQ-orth1-np7                                       1_247.61       134.95     1_382.56       0.8940          1.0257            1.0184        10.29
SOARPQ-orth1-np8                                       1_247.61       136.51     1_384.12       0.8943          1.0252            1.0183        10.29
SOARPQ-orth1-np12                                      1_247.61       180.24     1_427.86       0.8946          1.0243            1.0181        10.29
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### SOAR-OPQ

<details>
<summary><b>SOAR-OPQ - Euclidean (Correlated, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-OPQ vs IVF-OPQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.93     1_323.39     1_391.32       1.0000          1.0000            1.0000        97.66
IVFOPQ-m32-nl111-np1                                   2_952.28        78.58     3_030.86       0.3579          1.0708            1.0686         7.46
IVFOPQ-m64-nl111-np1                                   3_296.57        98.81     3_395.38       0.4544          1.0471            1.0432        12.46
SOAROPQ-shift0.5-m32-nl111-np1                         3_129.09        84.19     3_213.28       0.3494          1.1083            1.0702         9.95
IVFOPQ-m32-nl111-np2                                   2_952.28        83.19     3_035.48       0.3619          1.0692            1.0676         7.46
IVFOPQ-m64-nl111-np2                                   3_296.57       114.77     3_411.34       0.4633          1.0447            1.0417        12.46
SOAROPQ-shift0.5-m32-nl111-np2                         3_129.09        91.59     3_220.68       0.3613          1.0697            1.0679         9.95
IVFOPQ-m32-nl111-np4                                   2_952.28        96.29     3_048.57       0.3623          1.0691            1.0675         7.46
IVFOPQ-m64-nl111-np4                                   3_296.57       141.01     3_437.57       0.4643          1.0444            1.0416        12.46
SOAROPQ-shift0.5-m32-nl111-np4                         3_129.09       102.88     3_231.96       0.3622          1.0692            1.0676         9.95
IVFOPQ-m32-nl111-np5                                   2_952.28       101.01     3_053.30       0.3623          1.0691            1.0675         7.46
IVFOPQ-m64-nl111-np5                                   3_296.57       149.89     3_446.46       0.4643          1.0444            1.0416        12.46
SOAROPQ-shift0.5-m32-nl111-np5                         3_129.09       108.77     3_237.85       0.3623          1.0691            1.0675         9.95
IVFOPQ-m32-nl111-np8                                   2_952.28       114.60     3_066.89       0.3623          1.0691            1.0675         7.46
IVFOPQ-m64-nl111-np8                                   3_296.57       172.63     3_469.20       0.4643          1.0444            1.0416        12.46
SOAROPQ-shift0.5-m32-nl111-np8                         3_129.09       128.85     3_257.93       0.3623          1.0691            1.0675         9.95
IVFOPQ-m32-nl111-np10                                  2_952.28       123.54     3_075.82       0.3623          1.0691            1.0675         7.46
IVFOPQ-m64-nl111-np10                                  3_296.57       188.48     3_485.05       0.4643          1.0444            1.0416        12.46
SOAROPQ-shift0.5-m32-nl111-np10                        3_129.09       141.12     3_270.21       0.3623          1.0691            1.0675         9.95
IVFOPQ-m32-nl158-np1                                   3_366.23        72.38     3_438.61       0.3623          1.0673            1.0674         9.27
IVFOPQ-m64-nl158-np1                                   3_741.07        91.08     3_832.15       0.4589          1.0455            1.0422        15.74
SOAROPQ-shift0.5-m32-nl158-np1                         3_574.63        81.18     3_655.81       0.3393          1.1274            1.0713        11.76
IVFOPQ-m32-nl158-np2                                   3_366.23        83.24     3_449.47       0.3697          1.0647            1.0659         9.27
IVFOPQ-m64-nl158-np2                                   3_741.07       110.55     3_851.62       0.4739          1.0419            1.0400        15.74
SOAROPQ-shift0.5-m32-nl158-np2                         3_574.63        88.98     3_663.61       0.3679          1.0668            1.0664        11.76
IVFOPQ-m32-nl158-np4                                   3_366.23        92.30     3_458.53       0.3700          1.0646            1.0658         9.27
IVFOPQ-m64-nl158-np4                                   3_741.07       129.99     3_871.07       0.4750          1.0417            1.0398        15.74
SOAROPQ-shift0.5-m32-nl158-np4                         3_574.63        96.11     3_670.74       0.3699          1.0650            1.0658        11.76
IVFOPQ-m32-nl158-np7                                   3_366.23       106.64     3_472.87       0.3701          1.0645            1.0658         9.27
IVFOPQ-m64-nl158-np7                                   3_741.07       157.05     3_898.12       0.4751          1.0416            1.0398        15.74
SOAROPQ-shift0.5-m32-nl158-np7                         3_574.63       112.11     3_686.74       0.3701          1.0645            1.0658        11.76
IVFOPQ-m32-nl158-np8                                   3_366.23       108.37     3_474.60       0.3701          1.0645            1.0658         9.27
IVFOPQ-m64-nl158-np8                                   3_741.07       164.59     3_905.66       0.4751          1.0416            1.0398        15.74
SOAROPQ-shift0.5-m32-nl158-np8                         3_574.63       117.20     3_691.83       0.3701          1.0645            1.0658        11.76
IVFOPQ-m32-nl158-np12                                  3_366.23       123.77     3_490.00       0.3701          1.0645            1.0658         9.27
IVFOPQ-m64-nl158-np12                                  3_741.07       193.41     3_934.49       0.4751          1.0416            1.0398        15.74
SOAROPQ-shift0.5-m32-nl158-np12                        3_574.63       134.05     3_708.68       0.3701          1.0645            1.0658        11.76
IVFOPQ-m32-nl223-np1                                   3_303.90        62.47     3_366.38       0.3636          1.0657            1.0659        11.43
IVFOPQ-m64-nl223-np1                                   3_662.03        74.64     3_736.67       0.4527          1.0457            1.0425        19.93
SOAROPQ-shift0.5-m32-nl223-np1                         3_510.09        73.09     3_583.18       0.3388          1.1083            1.0710        13.92
IVFOPQ-m32-nl223-np2                                   3_303.90        74.20     3_378.11       0.3792          1.0607            1.0625        11.43
IVFOPQ-m64-nl223-np2                                   3_662.03        94.36     3_756.39       0.4857          1.0388            1.0376        19.93
SOAROPQ-shift0.5-m32-nl223-np2                         3_510.09        80.54     3_590.64       0.3752          1.0635            1.0642        13.92
IVFOPQ-m32-nl223-np4                                   3_303.90        88.69     3_392.59       0.3813          1.0601            1.0619        11.43
IVFOPQ-m64-nl223-np4                                   3_662.03       120.77     3_782.80       0.4923          1.0378            1.0366        19.93
SOAROPQ-shift0.5-m32-nl223-np4                         3_510.09        92.06     3_602.15       0.3804          1.0609            1.0622        13.92
IVFOPQ-m32-nl223-np8                                   3_303.90       106.90     3_410.80       0.3815          1.0601            1.0619        11.43
IVFOPQ-m64-nl223-np8                                   3_662.03       154.17     3_816.20       0.4927          1.0377            1.0365        19.93
SOAROPQ-shift0.5-m32-nl223-np8                         3_510.09       108.25     3_618.34       0.3815          1.0601            1.0619        13.92
IVFOPQ-m32-nl223-np11                                  3_303.90       118.27     3_422.17       0.3815          1.0601            1.0619        11.43
IVFOPQ-m64-nl223-np11                                  3_662.03       181.04     3_843.07       0.4927          1.0377            1.0365        19.93
SOAROPQ-shift0.5-m32-nl223-np11                        3_510.09       122.44     3_632.54       0.3815          1.0601            1.0619        13.92
IVFOPQ-m32-nl223-np14                                  3_303.90       126.41     3_430.32       0.3815          1.0601            1.0619        11.43
IVFOPQ-m64-nl223-np14                                  3_662.03       196.67     3_858.70       0.4927          1.0377            1.0365        19.93
SOAROPQ-shift0.5-m32-nl223-np14                        3_510.09       131.74     3_641.83       0.3815          1.0601            1.0619        13.92
IVFOPQ-m32-nl316-np1                                   3_307.16        61.11     3_368.26       0.3641          1.0647            1.0652        15.02
IVFOPQ-m64-nl316-np1                                   3_692.46        71.09     3_763.55       0.4454          1.0455            1.0429        26.42
SOAROPQ-shift0.5-m32-nl316-np1                         3_588.13        66.93     3_655.07       0.3369          1.1127            1.0691        17.52
IVFOPQ-m32-nl316-np2                                   3_307.16        68.64     3_375.80       0.3854          1.0581            1.0608        15.02
IVFOPQ-m64-nl316-np2                                   3_692.46        85.06     3_777.52       0.4876          1.0369            1.0368        26.42
SOAROPQ-shift0.5-m32-nl316-np2                         3_588.13        82.34     3_670.48       0.3812          1.0609            1.0626        17.52
IVFOPQ-m32-nl316-np4                                   3_307.16        83.08     3_390.24       0.3905          1.0570            1.0595        15.02
IVFOPQ-m64-nl316-np4                                   3_692.46       109.38     3_801.84       0.5014          1.0349            1.0349        26.42
SOAROPQ-shift0.5-m32-nl316-np4                         3_588.13        88.51     3_676.64       0.3874          1.0588            1.0605        17.52
IVFOPQ-m32-nl316-np8                                   3_307.16       105.80     3_412.96       0.3910          1.0568            1.0594        15.02
IVFOPQ-m64-nl316-np8                                   3_692.46       148.27     3_840.73       0.5032          1.0346            1.0346        26.42
SOAROPQ-shift0.5-m32-nl316-np8                         3_588.13       106.93     3_695.06       0.3908          1.0571            1.0595        17.52
IVFOPQ-m32-nl316-np15                                  3_307.16       125.53     3_432.68       0.3910          1.0568            1.0594        15.02
IVFOPQ-m64-nl316-np15                                  3_692.46       201.15     3_893.61       0.5032          1.0346            1.0346        26.42
SOAROPQ-shift0.5-m32-nl316-np15                        3_588.13       128.92     3_717.06       0.3910          1.0568            1.0594        17.52
IVFOPQ-m32-nl316-np17                                  3_307.16       134.90     3_442.06       0.3910          1.0568            1.0594        15.02
IVFOPQ-m64-nl316-np17                                  3_692.46       214.54     3_907.00       0.5032          1.0346            1.0346        26.42
SOAROPQ-shift0.5-m32-nl316-np17                        3_588.13       135.39     3_723.53       0.3910          1.0568            1.0594        17.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
Sweep B: rule comparison at nlist=158
Building SOAR-OPQ (rule=near, nlist=158)...
Running SOAROPQ-near-np1...
Running SOAROPQ-near-np2...
Running SOAROPQ-near-np4...
Running SOAROPQ-near-np7...
Running SOAROPQ-near-np8...
Running SOAROPQ-near-np12...
Building SOAR-OPQ (rule=shift0.3, nlist=158)...
Running SOAROPQ-shift0.3-np1...
Running SOAROPQ-shift0.3-np2...
Running SOAROPQ-shift0.3-np4...
Running SOAROPQ-shift0.3-np7...
Running SOAROPQ-shift0.3-np8...
Running SOAROPQ-shift0.3-np12...
Building SOAR-OPQ (rule=shift0.7, nlist=158)...
Running SOAROPQ-shift0.7-np1...
Running SOAROPQ-shift0.7-np2...
Running SOAROPQ-shift0.7-np4...
Running SOAROPQ-shift0.7-np7...
Running SOAROPQ-shift0.7-np8...
Running SOAROPQ-shift0.7-np12...
Building SOAR-OPQ (rule=orth1, nlist=158)...
Running SOAROPQ-orth1-np1...
Running SOAROPQ-orth1-np2...
Running SOAROPQ-orth1-np4...
Running SOAROPQ-orth1-np7...
Running SOAROPQ-orth1-np8...
Running SOAROPQ-orth1-np12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.93     1_323.39     1_391.32       1.0000          1.0000            1.0000        97.66
SOAROPQ-near-np1                                       3_485.31        82.64     3_567.94       0.3404          1.1256            1.0711        11.76
SOAROPQ-near-np2                                       3_485.31        88.61     3_573.92       0.3682          1.0667            1.0664        11.76
SOAROPQ-near-np4                                       3_485.31        98.21     3_583.52       0.3699          1.0650            1.0658        11.76
SOAROPQ-near-np7                                       3_485.31       108.43     3_593.73       0.3701          1.0645            1.0658        11.76
SOAROPQ-near-np8                                       3_485.31       113.08     3_598.38       0.3701          1.0645            1.0658        11.76
SOAROPQ-near-np12                                      3_485.31       128.65     3_613.95       0.3701          1.0645            1.0658        11.76
SOAROPQ-shift0.3-np1                                   3_492.49        81.14     3_573.63       0.3398          1.1267            1.0712        11.76
SOAROPQ-shift0.3-np2                                   3_492.49        86.95     3_579.44       0.3680          1.0668            1.0664        11.76
SOAROPQ-shift0.3-np4                                   3_492.49        96.28     3_588.77       0.3699          1.0650            1.0658        11.76
SOAROPQ-shift0.3-np7                                   3_492.49       109.69     3_602.18       0.3701          1.0645            1.0658        11.76
SOAROPQ-shift0.3-np8                                   3_492.49       113.94     3_606.43       0.3701          1.0645            1.0658        11.76
SOAROPQ-shift0.3-np12                                  3_492.49       129.01     3_621.50       0.3701          1.0645            1.0658        11.76
SOAROPQ-shift0.7-np1                                   3_455.13        81.39     3_536.52       0.3391          1.1278            1.0713        11.76
SOAROPQ-shift0.7-np2                                   3_455.13        89.41     3_544.54       0.3678          1.0669            1.0665        11.76
SOAROPQ-shift0.7-np4                                   3_455.13        97.99     3_553.11       0.3699          1.0650            1.0658        11.76
SOAROPQ-shift0.7-np7                                   3_455.13       108.85     3_563.98       0.3701          1.0645            1.0658        11.76
SOAROPQ-shift0.7-np8                                   3_455.13       112.31     3_567.44       0.3701          1.0645            1.0658        11.76
SOAROPQ-shift0.7-np12                                  3_455.13       131.47     3_586.60       0.3701          1.0645            1.0658        11.76
SOAROPQ-orth1-np1                                      3_487.08        80.22     3_567.31       0.3403          1.1269            1.0711        11.76
SOAROPQ-orth1-np2                                      3_487.08        90.05     3_577.14       0.3681          1.0665            1.0664        11.76
SOAROPQ-orth1-np4                                      3_487.08        96.44     3_583.52       0.3699          1.0650            1.0658        11.76
SOAROPQ-orth1-np7                                      3_487.08       110.97     3_598.05       0.3701          1.0645            1.0658        11.76
SOAROPQ-orth1-np8                                      3_487.08       113.27     3_600.35       0.3701          1.0645            1.0658        11.76
SOAROPQ-orth1-np12                                     3_487.08       129.96     3_617.04       0.3701          1.0645            1.0658        11.76
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-OPQ - Euclidean (LowRank, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-OPQ vs IVF-OPQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        70.40     1_287.03     1_357.42       1.0000          1.0000            1.0000        97.66
IVFOPQ-m32-nl111-np1                                   2_890.57        77.36     2_967.93       0.6473          1.0336            1.0267         7.46
IVFOPQ-m64-nl111-np1                                   3_224.39        99.89     3_324.28       0.7338          1.0206            1.0126        12.46
SOAROPQ-shift0.5-m32-nl111-np1                         3_090.07        83.37     3_173.44       0.6655          1.0323            1.0253         9.95
IVFOPQ-m32-nl111-np2                                   2_890.57        83.79     2_974.36       0.6783          1.0257            1.0244         7.46
IVFOPQ-m64-nl111-np2                                   3_224.39       114.64     3_339.03       0.7734          1.0123            1.0110        12.46
SOAROPQ-shift0.5-m32-nl111-np2                         3_090.07        89.63     3_179.70       0.6781          1.0259            1.0245         9.95
IVFOPQ-m32-nl111-np4                                   2_890.57        94.01     2_984.59       0.6784          1.0257            1.0244         7.46
IVFOPQ-m64-nl111-np4                                   3_224.39       133.55     3_357.94       0.7735          1.0123            1.0110        12.46
SOAROPQ-shift0.5-m32-nl111-np4                         3_090.07        98.72     3_188.79       0.6784          1.0257            1.0244         9.95
IVFOPQ-m32-nl111-np5                                   2_890.57        99.27     2_989.84       0.6784          1.0257            1.0244         7.46
IVFOPQ-m64-nl111-np5                                   3_224.39       141.39     3_365.78       0.7735          1.0123            1.0110        12.46
SOAROPQ-shift0.5-m32-nl111-np5                         3_090.07       108.20     3_198.26       0.6784          1.0257            1.0244         9.95
IVFOPQ-m32-nl111-np8                                   2_890.57       112.49     3_003.07       0.6784          1.0257            1.0244         7.46
IVFOPQ-m64-nl111-np8                                   3_224.39       167.03     3_391.42       0.7735          1.0123            1.0110        12.46
SOAROPQ-shift0.5-m32-nl111-np8                         3_090.07       132.32     3_222.39       0.6784          1.0257            1.0244         9.95
IVFOPQ-m32-nl111-np10                                  2_890.57       119.98     3_010.55       0.6784          1.0257            1.0244         7.46
IVFOPQ-m64-nl111-np10                                  3_224.39       188.27     3_412.66       0.7735          1.0123            1.0110        12.46
SOAROPQ-shift0.5-m32-nl111-np10                        3_090.07       150.60     3_240.67       0.6784          1.0257            1.0244         9.95
IVFOPQ-m32-nl158-np1                                   3_342.21        73.92     3_416.13       0.6027          1.0429            1.0325         9.27
IVFOPQ-m64-nl158-np1                                   3_716.52        93.62     3_810.14       0.6745          1.0309            1.0178        15.74
SOAROPQ-shift0.5-m32-nl158-np1                         3_561.93        80.83     3_642.76       0.6666          1.0291            1.0253        11.76
IVFOPQ-m32-nl158-np2                                   3_342.21        82.10     3_424.31       0.6766          1.0260            1.0239         9.27
IVFOPQ-m64-nl158-np2                                   3_716.52       110.33     3_826.85       0.7684          1.0132            1.0110        15.74
SOAROPQ-shift0.5-m32-nl158-np2                         3_561.93        86.69     3_648.62       0.6842          1.0247            1.0231        11.76
IVFOPQ-m32-nl158-np4                                   3_342.21        90.77     3_432.98       0.6855          1.0243            1.0230         9.27
IVFOPQ-m64-nl158-np4                                   3_716.52       127.63     3_844.15       0.7805          1.0115            1.0103        15.74
SOAROPQ-shift0.5-m32-nl158-np4                         3_561.93        95.11     3_657.04       0.6861          1.0242            1.0229        11.76
IVFOPQ-m32-nl158-np7                                   3_342.21       102.55     3_444.76       0.6862          1.0242            1.0229         9.27
IVFOPQ-m64-nl158-np7                                   3_716.52       149.99     3_866.51       0.7816          1.0113            1.0102        15.74
SOAROPQ-shift0.5-m32-nl158-np7                         3_561.93       105.24     3_667.17       0.6862          1.0242            1.0229        11.76
IVFOPQ-m32-nl158-np8                                   3_342.21       108.80     3_451.01       0.6862          1.0242            1.0229         9.27
IVFOPQ-m64-nl158-np8                                   3_716.52       159.83     3_876.35       0.7816          1.0113            1.0102        15.74
SOAROPQ-shift0.5-m32-nl158-np8                         3_561.93       109.05     3_670.97       0.6862          1.0242            1.0229        11.76
IVFOPQ-m32-nl158-np12                                  3_342.21       122.65     3_464.86       0.6862          1.0242            1.0229         9.27
IVFOPQ-m64-nl158-np12                                  3_716.52       189.84     3_906.36       0.7816          1.0113            1.0102        15.74
SOAROPQ-shift0.5-m32-nl158-np12                        3_561.93       133.45     3_695.37       0.6862          1.0242            1.0229        11.76
IVFOPQ-m32-nl223-np1                                   3_301.09        75.40     3_376.49       0.5148          1.0613            1.0521        11.43
IVFOPQ-m64-nl223-np1                                   3_690.22        83.30     3_773.52       0.5596          1.0502            1.0411        19.93
SOAROPQ-shift0.5-m32-nl223-np1                         3_495.26        81.02     3_576.28       0.6279          1.0356            1.0312        13.92
IVFOPQ-m32-nl223-np2                                   3_301.09        81.69     3_382.77       0.6390          1.0326            1.0291        11.43
IVFOPQ-m64-nl223-np2                                   3_690.22       100.55     3_790.77       0.7154          1.0207            1.0158        19.93
SOAROPQ-shift0.5-m32-nl223-np2                         3_495.26        86.99     3_582.24       0.6773          1.0259            1.0245        13.92
IVFOPQ-m32-nl223-np4                                   3_301.09        87.06     3_388.15       0.6861          1.0242            1.0230        11.43
IVFOPQ-m64-nl223-np4                                   3_690.22       125.22     3_815.44       0.7776          1.0119            1.0108        19.93
SOAROPQ-shift0.5-m32-nl223-np4                         3_495.26        91.94     3_587.20       0.6903          1.0235            1.0224        13.92
IVFOPQ-m32-nl223-np8                                   3_301.09       103.77     3_404.86       0.6906          1.0234            1.0224        11.43
IVFOPQ-m64-nl223-np8                                   3_690.22       157.08     3_847.30       0.7831          1.0111            1.0101        19.93
SOAROPQ-shift0.5-m32-nl223-np8                         3_495.26       114.74     3_610.00       0.6906          1.0234            1.0224        13.92
IVFOPQ-m32-nl223-np11                                  3_301.09       122.61     3_423.70       0.6906          1.0234            1.0224        11.43
IVFOPQ-m64-nl223-np11                                  3_690.22       175.68     3_865.90       0.7831          1.0111            1.0101        19.93
SOAROPQ-shift0.5-m32-nl223-np11                        3_495.26       119.92     3_615.17       0.6906          1.0234            1.0224        13.92
IVFOPQ-m32-nl223-np14                                  3_301.09       129.66     3_430.75       0.6906          1.0234            1.0224        11.43
IVFOPQ-m64-nl223-np14                                  3_690.22       195.84     3_886.06       0.7831          1.0111            1.0101        19.93
SOAROPQ-shift0.5-m32-nl223-np14                        3_495.26       125.39     3_620.65       0.6906          1.0234            1.0224        13.92
IVFOPQ-m32-nl316-np1                                   3_376.54        60.96     3_437.50       0.4112          1.0845            1.0784        15.02
IVFOPQ-m64-nl316-np1                                   3_710.75        70.89     3_781.64       0.4292          1.0746            1.0679        26.42
SOAROPQ-shift0.5-m32-nl316-np1                         3_559.48        67.65     3_627.13       0.5461          1.0506            1.0474        17.52
IVFOPQ-m32-nl316-np2                                   3_376.54        69.06     3_445.60       0.5566          1.0475            1.0444        15.02
IVFOPQ-m64-nl316-np2                                   3_710.75        86.22     3_796.97       0.6052          1.0365            1.0329        26.42
SOAROPQ-shift0.5-m32-nl316-np2                         3_559.48        80.87     3_640.35       0.6412          1.0320            1.0298        17.52
IVFOPQ-m32-nl316-np4                                   3_376.54        83.84     3_460.38       0.6579          1.0290            1.0271        15.02
IVFOPQ-m64-nl316-np4                                   3_710.75       110.21     3_820.96       0.7360          1.0174            1.0147        26.42
SOAROPQ-shift0.5-m32-nl316-np4                         3_559.48        92.07     3_651.55       0.6857          1.0243            1.0229        17.52
IVFOPQ-m32-nl316-np8                                   3_376.54        99.63     3_476.17       0.6929          1.0231            1.0217        15.02
IVFOPQ-m64-nl316-np8                                   3_710.75       152.64     3_863.39       0.7821          1.0112            1.0102        26.42
SOAROPQ-shift0.5-m32-nl316-np8                         3_559.48       106.60     3_666.08       0.6945          1.0228            1.0215        17.52
IVFOPQ-m32-nl316-np15                                  3_376.54       132.33     3_508.87       0.6949          1.0228            1.0215        15.02
IVFOPQ-m64-nl316-np15                                  3_710.75       195.72     3_906.47       0.7844          1.0109            1.0100        26.42
SOAROPQ-shift0.5-m32-nl316-np15                        3_559.48       130.88     3_690.36       0.6949          1.0228            1.0215        17.52
IVFOPQ-m32-nl316-np17                                  3_376.54       130.39     3_506.93       0.6949          1.0228            1.0215        15.02
IVFOPQ-m64-nl316-np17                                  3_710.75       212.59     3_923.33       0.7844          1.0109            1.0100        26.42
SOAROPQ-shift0.5-m32-nl316-np17                        3_559.48       132.07     3_691.55       0.6949          1.0228            1.0215        17.52
-----------------------------------------------------------------------------------------------------------------------------------------------------
Sweep B: rule comparison at nlist=158
Building SOAR-OPQ (rule=near, nlist=158)...
Running SOAROPQ-near-np1...
Running SOAROPQ-near-np2...
Running SOAROPQ-near-np4...
Running SOAROPQ-near-np7...
Running SOAROPQ-near-np8...
Running SOAROPQ-near-np12...
Building SOAR-OPQ (rule=shift0.3, nlist=158)...
Running SOAROPQ-shift0.3-np1...
Running SOAROPQ-shift0.3-np2...
Running SOAROPQ-shift0.3-np4...
Running SOAROPQ-shift0.3-np7...
Running SOAROPQ-shift0.3-np8...
Running SOAROPQ-shift0.3-np12...
Building SOAR-OPQ (rule=shift0.7, nlist=158)...
Running SOAROPQ-shift0.7-np1...
Running SOAROPQ-shift0.7-np2...
Running SOAROPQ-shift0.7-np4...
Running SOAROPQ-shift0.7-np7...
Running SOAROPQ-shift0.7-np8...
Running SOAROPQ-shift0.7-np12...
Building SOAR-OPQ (rule=orth1, nlist=158)...
Running SOAROPQ-orth1-np1...
Running SOAROPQ-orth1-np2...
Running SOAROPQ-orth1-np4...
Running SOAROPQ-orth1-np7...
Running SOAROPQ-orth1-np8...
Running SOAROPQ-orth1-np12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        70.40     1_287.03     1_357.42       1.0000          1.0000            1.0000        97.66
SOAROPQ-near-np1                                       3_511.45        82.00     3_593.45       0.6651          1.0298            1.0254        11.76
SOAROPQ-near-np2                                       3_511.45        85.90     3_597.35       0.6841          1.0247            1.0231        11.76
SOAROPQ-near-np4                                       3_511.45        94.40     3_605.85       0.6861          1.0242            1.0229        11.76
SOAROPQ-near-np7                                       3_511.45       106.39     3_617.84       0.6862          1.0242            1.0229        11.76
SOAROPQ-near-np8                                       3_511.45       110.13     3_621.58       0.6862          1.0242            1.0229        11.76
SOAROPQ-near-np12                                      3_511.45       131.64     3_643.09       0.6862          1.0242            1.0229        11.76
SOAROPQ-shift0.3-np1                                   3_460.16        80.58     3_540.75       0.6662          1.0293            1.0254        11.76
SOAROPQ-shift0.3-np2                                   3_460.16        87.67     3_547.83       0.6841          1.0247            1.0231        11.76
SOAROPQ-shift0.3-np4                                   3_460.16        98.06     3_558.22       0.6861          1.0242            1.0229        11.76
SOAROPQ-shift0.3-np7                                   3_460.16       106.70     3_566.86       0.6862          1.0242            1.0229        11.76
SOAROPQ-shift0.3-np8                                   3_460.16       110.10     3_570.26       0.6862          1.0242            1.0229        11.76
SOAROPQ-shift0.3-np12                                  3_460.16       130.21     3_590.38       0.6862          1.0242            1.0229        11.76
SOAROPQ-shift0.7-np1                                   3_472.97        80.85     3_553.82       0.6667          1.0291            1.0253        11.76
SOAROPQ-shift0.7-np2                                   3_472.97        84.72     3_557.69       0.6841          1.0247            1.0231        11.76
SOAROPQ-shift0.7-np4                                   3_472.97        95.37     3_568.34       0.6861          1.0242            1.0229        11.76
SOAROPQ-shift0.7-np7                                   3_472.97       110.05     3_583.02       0.6862          1.0242            1.0229        11.76
SOAROPQ-shift0.7-np8                                   3_472.97       109.93     3_582.90       0.6862          1.0242            1.0229        11.76
SOAROPQ-shift0.7-np12                                  3_472.97       134.07     3_607.04       0.6862          1.0242            1.0229        11.76
SOAROPQ-orth1-np1                                      3_504.43        81.15     3_585.57       0.6662          1.0292            1.0254        11.76
SOAROPQ-orth1-np2                                      3_504.43        86.52     3_590.95       0.6842          1.0247            1.0231        11.76
SOAROPQ-orth1-np4                                      3_504.43        95.01     3_599.44       0.6861          1.0242            1.0229        11.76
SOAROPQ-orth1-np7                                      3_504.43       105.62     3_610.05       0.6862          1.0242            1.0229        11.76
SOAROPQ-orth1-np8                                      3_504.43       109.75     3_614.18       0.6862          1.0242            1.0229        11.76
SOAROPQ-orth1-np12                                     3_504.43       134.92     3_639.35       0.6862          1.0242            1.0229        11.76
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-OPQ - Euclidean (Cell embeddings, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-OPQ vs IVF-OPQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.09     1_279.81     1_347.90       1.0000          1.0000            1.0000        97.66
IVFOPQ-m32-nl111-np1                                   2_927.99        71.94     2_999.92       0.7308          1.1603            1.0782         7.46
IVFOPQ-m64-nl111-np1                                   3_270.41        78.54     3_348.95       0.7352          1.1578            1.0761        12.46
SOAROPQ-shift0.5-m32-nl111-np1                         3_083.33        75.54     3_158.86       0.8498          1.0520            1.0258         9.96
IVFOPQ-m32-nl111-np2                                   2_927.99        75.43     3_003.42       0.8574          1.0442            1.0221         7.46
IVFOPQ-m64-nl111-np2                                   3_270.41       101.87     3_372.28       0.8661          1.0410            1.0181        12.46
SOAROPQ-shift0.5-m32-nl111-np2                         3_083.33        98.55     3_181.88       0.8880          1.0248            1.0166         9.96
IVFOPQ-m32-nl111-np4                                   2_927.99       103.57     3_031.56       0.8923          1.0212            1.0153         7.46
IVFOPQ-m64-nl111-np4                                   3_270.41       150.33     3_420.74       0.9029          1.0176            1.0118        12.46
SOAROPQ-shift0.5-m32-nl111-np4                         3_083.33       134.75     3_218.08       0.8945          1.0204            1.0150         9.96
IVFOPQ-m32-nl111-np5                                   2_927.99       119.25     3_047.24       0.8944          1.0200            1.0148         7.46
IVFOPQ-m64-nl111-np5                                   3_270.41       172.66     3_443.07       0.9051          1.0164            1.0114        12.46
SOAROPQ-shift0.5-m32-nl111-np5                         3_083.33       152.11     3_235.44       0.8951          1.0200            1.0148         9.96
IVFOPQ-m32-nl111-np8                                   2_927.99       153.67     3_081.65       0.8958          1.0194            1.0145         7.46
IVFOPQ-m64-nl111-np8                                   3_270.41       243.79     3_514.20       0.9065          1.0158            1.0111        12.46
SOAROPQ-shift0.5-m32-nl111-np8                         3_083.33       231.05     3_314.38       0.8957          1.0195            1.0145         9.96
IVFOPQ-m32-nl111-np10                                  2_927.99       266.05     3_194.03       0.8959          1.0193            1.0144         7.46
IVFOPQ-m64-nl111-np10                                  3_270.41       331.83     3_602.24       0.9066          1.0157            1.0111        12.46
SOAROPQ-shift0.5-m32-nl111-np10                        3_083.33       229.28     3_312.61       0.8958          1.0194            1.0145         9.96
IVFOPQ-m32-nl158-np1                                   3_395.71        59.81     3_455.53       0.7261          1.1603            1.0825         9.27
IVFOPQ-m64-nl158-np1                                   3_712.12        74.36     3_786.49       0.7297          1.1579            1.0799        15.74
SOAROPQ-shift0.5-m32-nl158-np1                         3_528.76        68.74     3_597.49       0.8479          1.0531            1.0260        11.79
IVFOPQ-m32-nl158-np2                                   3_395.71        70.46     3_466.18       0.8584          1.0437            1.0210         9.27
IVFOPQ-m64-nl158-np2                                   3_712.12        89.90     3_802.02       0.8656          1.0410            1.0180        15.74
SOAROPQ-shift0.5-m32-nl158-np2                         3_528.76        85.95     3_614.71       0.8924          1.0236            1.0147        11.79
IVFOPQ-m32-nl158-np4                                   3_395.71        91.66     3_487.37       0.8980          1.0191            1.0131         9.27
IVFOPQ-m64-nl158-np4                                   3_712.12       126.67     3_838.80       0.9062          1.0165            1.0106        15.74
SOAROPQ-shift0.5-m32-nl158-np4                         3_528.76       115.60     3_644.36       0.9015          1.0182            1.0127        11.79
IVFOPQ-m32-nl158-np7                                   3_395.71       118.18     3_513.89       0.9028          1.0168            1.0122         9.27
IVFOPQ-m64-nl158-np7                                   3_712.12       181.57     3_893.69       0.9111          1.0142            1.0098        15.74
SOAROPQ-shift0.5-m32-nl158-np7                         3_528.76       152.60     3_681.35       0.9030          1.0171            1.0122        11.79
IVFOPQ-m32-nl158-np8                                   3_395.71       129.11     3_524.83       0.9032          1.0167            1.0121         9.27
IVFOPQ-m64-nl158-np8                                   3_712.12       201.50     3_913.63       0.9114          1.0141            1.0098        15.74
SOAROPQ-shift0.5-m32-nl158-np8                         3_528.76       168.30     3_697.05       0.9032          1.0169            1.0121        11.79
IVFOPQ-m32-nl158-np12                                  3_395.71       166.41     3_562.12       0.9034          1.0166            1.0120         9.27
IVFOPQ-m64-nl158-np12                                  3_712.12       273.80     3_985.92       0.9117          1.0140            1.0097        15.74
SOAROPQ-shift0.5-m32-nl158-np12                        3_528.76       209.35     3_738.11       0.9034          1.0166            1.0120        11.79
IVFOPQ-m32-nl223-np1                                   3_274.67        58.59     3_333.26       0.6999          1.1824            1.1101        11.43
IVFOPQ-m64-nl223-np1                                   3_652.94        68.33     3_721.27       0.7028          1.1792            1.1075        19.93
SOAROPQ-shift0.5-m32-nl223-np1                         3_477.47        64.84     3_542.31       0.8355          1.0643            1.0322        13.94
IVFOPQ-m32-nl223-np2                                   3_274.67        67.44     3_342.10       0.8479          1.0517            1.0252        11.43
IVFOPQ-m64-nl223-np2                                   3_652.94        82.80     3_735.74       0.8547          1.0483            1.0209        19.93
SOAROPQ-shift0.5-m32-nl223-np2                         3_477.47        77.20     3_554.67       0.8928          1.0254            1.0149        13.94
IVFOPQ-m32-nl223-np4                                   3_274.67        81.97     3_356.64       0.9003          1.0190            1.0125        11.43
IVFOPQ-m64-nl223-np4                                   3_652.94       108.60     3_761.54       0.9096          1.0155            1.0096        19.93
SOAROPQ-shift0.5-m32-nl223-np4                         3_477.47       101.16     3_578.63       0.9049          1.0181            1.0119        13.94
IVFOPQ-m32-nl223-np8                                   3_274.67       111.00     3_385.66       0.9076          1.0155            1.0110        11.43
IVFOPQ-m64-nl223-np8                                   3_652.94       169.85     3_822.79       0.9174          1.0119            1.0081        19.93
SOAROPQ-shift0.5-m32-nl223-np8                         3_477.47       138.91     3_616.38       0.9075          1.0160            1.0111        13.94
IVFOPQ-m32-nl223-np11                                  3_274.67       131.58     3_406.25       0.9080          1.0153            1.0109        11.43
IVFOPQ-m64-nl223-np11                                  3_652.94       208.38     3_861.32       0.9179          1.0117            1.0080        19.93
SOAROPQ-shift0.5-m32-nl223-np11                        3_477.47       170.86     3_648.33       0.9079          1.0156            1.0110        13.94
IVFOPQ-m32-nl223-np14                                  3_274.67       154.01     3_428.68       0.9081          1.0152            1.0109        11.43
IVFOPQ-m64-nl223-np14                                  3_652.94       249.36     3_902.30       0.9180          1.0116            1.0080        19.93
SOAROPQ-shift0.5-m32-nl223-np14                        3_477.47       199.13     3_676.61       0.9081          1.0154            1.0109        13.94
IVFOPQ-m32-nl316-np1                                   3_320.39        60.31     3_380.70       0.6802          1.1986            1.1335        15.02
IVFOPQ-m64-nl316-np1                                   3_688.65        67.72     3_756.37       0.6816          1.1968            1.1316        26.42
SOAROPQ-shift0.5-m32-nl316-np1                         3_525.47        64.12     3_589.59       0.8253          1.0714            1.0362        17.57
IVFOPQ-m32-nl316-np2                                   3_320.39        67.87     3_388.27       0.8395          1.0575            1.0274        15.02
IVFOPQ-m64-nl316-np2                                   3_688.65        79.17     3_767.83       0.8437          1.0555            1.0255        26.42
SOAROPQ-shift0.5-m32-nl316-np2                         3_525.47        72.02     3_597.49       0.8947          1.0260            1.0140        17.57
IVFOPQ-m32-nl316-np4                                   3_320.39        78.45     3_398.84       0.9044          1.0178            1.0110        15.02
IVFOPQ-m64-nl316-np4                                   3_688.65       101.51     3_790.16       0.9109          1.0157            1.0090        26.42
SOAROPQ-shift0.5-m32-nl316-np4                         3_525.47        92.16     3_617.63       0.9104          1.0168            1.0101        17.57
IVFOPQ-m32-nl316-np8                                   3_320.39       100.20     3_420.59       0.9143          1.0131            1.0090        15.02
IVFOPQ-m64-nl316-np8                                   3_688.65       144.26     3_832.91       0.9211          1.0108            1.0073        26.42
SOAROPQ-shift0.5-m32-nl316-np8                         3_525.47       122.83     3_648.29       0.9140          1.0139            1.0092        17.57
IVFOPQ-m32-nl316-np15                                  3_320.39       140.76     3_461.16       0.9150          1.0128            1.0089        15.02
IVFOPQ-m64-nl316-np15                                  3_688.65       227.18     3_915.83       0.9219          1.0105            1.0071        26.42
SOAROPQ-shift0.5-m32-nl316-np15                        3_525.47       172.71     3_698.18       0.9149          1.0129            1.0089        17.57
IVFOPQ-m32-nl316-np17                                  3_320.39       150.01     3_470.40       0.9150          1.0128            1.0089        15.02
IVFOPQ-m64-nl316-np17                                  3_688.65       248.83     3_937.48       0.9219          1.0105            1.0071        26.42
SOAROPQ-shift0.5-m32-nl316-np17                        3_525.47       189.42     3_714.89       0.9150          1.0129            1.0089        17.57
-----------------------------------------------------------------------------------------------------------------------------------------------------
Sweep B: rule comparison at nlist=158
Building SOAR-OPQ (rule=near, nlist=158)...
Running SOAROPQ-near-np1...
Running SOAROPQ-near-np2...
Running SOAROPQ-near-np4...
Running SOAROPQ-near-np7...
Running SOAROPQ-near-np8...
Running SOAROPQ-near-np12...
Building SOAR-OPQ (rule=shift0.3, nlist=158)...
Running SOAROPQ-shift0.3-np1...
Running SOAROPQ-shift0.3-np2...
Running SOAROPQ-shift0.3-np4...
Running SOAROPQ-shift0.3-np7...
Running SOAROPQ-shift0.3-np8...
Running SOAROPQ-shift0.3-np12...
Building SOAR-OPQ (rule=shift0.7, nlist=158)...
Running SOAROPQ-shift0.7-np1...
Running SOAROPQ-shift0.7-np2...
Running SOAROPQ-shift0.7-np4...
Running SOAROPQ-shift0.7-np7...
Running SOAROPQ-shift0.7-np8...
Running SOAROPQ-shift0.7-np12...
Building SOAR-OPQ (rule=orth1, nlist=158)...
Running SOAROPQ-orth1-np1...
Running SOAROPQ-orth1-np2...
Running SOAROPQ-orth1-np4...
Running SOAROPQ-orth1-np7...
Running SOAROPQ-orth1-np8...
Running SOAROPQ-orth1-np12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.09     1_279.81     1_347.90       1.0000          1.0000            1.0000        97.66
SOAROPQ-near-np1                                       3_458.75        69.18     3_527.92       0.8451          1.0557            1.0249        11.79
SOAROPQ-near-np2                                       3_458.75        84.96     3_543.71       0.8921          1.0235            1.0144        11.79
SOAROPQ-near-np4                                       3_458.75       112.53     3_571.28       0.9019          1.0177            1.0125        11.79
SOAROPQ-near-np7                                       3_458.75       151.55     3_610.30       0.9032          1.0169            1.0121        11.79
SOAROPQ-near-np8                                       3_458.75       164.78     3_623.52       0.9033          1.0168            1.0121        11.79
SOAROPQ-near-np12                                      3_458.75       206.54     3_665.28       0.9034          1.0166            1.0120        11.79
SOAROPQ-shift0.3-np1                                   3_462.27        67.70     3_529.97       0.8491          1.0519            1.0253        11.79
SOAROPQ-shift0.3-np2                                   3_462.27        86.07     3_548.34       0.8928          1.0231            1.0145        11.79
SOAROPQ-shift0.3-np4                                   3_462.27       112.72     3_574.99       0.9016          1.0180            1.0126        11.79
SOAROPQ-shift0.3-np7                                   3_462.27       151.96     3_614.23       0.9031          1.0170            1.0122        11.79
SOAROPQ-shift0.3-np8                                   3_462.27       163.97     3_626.24       0.9032          1.0169            1.0121        11.79
SOAROPQ-shift0.3-np12                                  3_462.27       209.64     3_671.91       0.9034          1.0166            1.0120        11.79
SOAROPQ-shift0.7-np1                                   3_466.49        70.41     3_536.90       0.8456          1.0552            1.0268        11.79
SOAROPQ-shift0.7-np2                                   3_466.49        86.60     3_553.08       0.8915          1.0244            1.0149        11.79
SOAROPQ-shift0.7-np4                                   3_466.49       112.60     3_579.09       0.9012          1.0185            1.0127        11.79
SOAROPQ-shift0.7-np7                                   3_466.49       150.86     3_617.35       0.9029          1.0172            1.0122        11.79
SOAROPQ-shift0.7-np8                                   3_466.49       165.63     3_632.12       0.9031          1.0170            1.0121        11.79
SOAROPQ-shift0.7-np12                                  3_466.49       211.72     3_678.21       0.9034          1.0166            1.0120        11.79
SOAROPQ-orth1-np1                                      3_545.77        68.93     3_614.70       0.8458          1.0551            1.0257        11.79
SOAROPQ-orth1-np2                                      3_545.77        84.77     3_630.54       0.8923          1.0236            1.0146        11.79
SOAROPQ-orth1-np4                                      3_545.77       111.89     3_657.66       0.9017          1.0180            1.0126        11.79
SOAROPQ-orth1-np7                                      3_545.77       153.11     3_698.89       0.9031          1.0169            1.0121        11.79
SOAROPQ-orth1-np8                                      3_545.77       164.41     3_710.18       0.9033          1.0168            1.0121        11.79
SOAROPQ-orth1-np12                                     3_545.77       207.07     3_752.85       0.9034          1.0166            1.0120        11.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

---

<details>
<summary><b>SOAR-OPQ - Cosine (Cell embeddings, 512D)</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: Sweep A: SOAR-OPQ vs IVF-OPQ, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.91     1_285.66     1_354.56       1.0000          1.0000            1.0000        97.85
IVFOPQ-m32-nl111-np1                                   2_984.69        62.42     3_047.11       0.7738          1.1352            1.0542         7.46
IVFOPQ-m64-nl111-np1                                   3_282.30        74.92     3_357.22       0.7773          1.1328            1.0504        12.46
SOAROPQ-orth1-m32-nl111-np1                            3_155.61        74.10     3_229.71       0.8615          1.0575            1.0260         9.96
IVFOPQ-m32-nl111-np2                                   2_984.69        74.73     3_059.42       0.8796          1.0362            1.0195         7.46
IVFOPQ-m64-nl111-np2                                   3_282.30        97.54     3_379.84       0.8855          1.0336            1.0169        12.46
SOAROPQ-orth1-m32-nl111-np2                            3_155.61        93.29     3_248.90       0.8932          1.0304            1.0177         9.96
IVFOPQ-m32-nl111-np4                                   2_984.69        99.32     3_084.01       0.9001          1.0218            1.0154         7.46
IVFOPQ-m64-nl111-np4                                   3_282.30       142.80     3_425.10       0.9073          1.0191            1.0128        12.46
SOAROPQ-orth1-m32-nl111-np4                            3_155.61       129.75     3_285.36       0.9001          1.0235            1.0156         9.96
IVFOPQ-m32-nl111-np5                                   2_984.69       113.55     3_098.25       0.9011          1.0213            1.0151         7.46
IVFOPQ-m64-nl111-np5                                   3_282.30       167.98     3_450.28       0.9083          1.0186            1.0125        12.46
SOAROPQ-orth1-m32-nl111-np5                            3_155.61       143.93     3_299.54       0.9009          1.0225            1.0153         9.96
IVFOPQ-m32-nl111-np8                                   2_984.69       151.05     3_135.75       0.9017          1.0211            1.0149         7.46
IVFOPQ-m64-nl111-np8                                   3_282.30       228.01     3_510.31       0.9089          1.0184            1.0124        12.46
SOAROPQ-orth1-m32-nl111-np8                            3_155.61       195.73     3_351.35       0.9016          1.0214            1.0150         9.96
IVFOPQ-m32-nl111-np10                                  2_984.69       177.46     3_162.15       0.9018          1.0210            1.0149         7.46
IVFOPQ-m64-nl111-np10                                  3_282.30       274.67     3_556.97       0.9090          1.0183            1.0124        12.46
SOAROPQ-orth1-m32-nl111-np10                           3_155.61       218.96     3_374.57       0.9017          1.0212            1.0149         9.96
IVFOPQ-m32-nl158-np1                                   3_297.86        59.83     3_357.68       0.7587          1.1502            1.0697         9.27
IVFOPQ-m64-nl158-np1                                   3_705.33        69.96     3_775.29       0.7625          1.1481            1.0666        15.74
SOAROPQ-orth1-m32-nl158-np1                            3_576.05        67.60     3_643.65       0.8568          1.0634            1.0273        11.79
IVFOPQ-m32-nl158-np2                                   3_297.86        68.83     3_366.68       0.8765          1.0393            1.0198         9.27
IVFOPQ-m64-nl158-np2                                   3_705.33        86.46     3_791.79       0.8824          1.0373            1.0170        15.74
SOAROPQ-orth1-m32-nl158-np2                            3_576.05        82.63     3_658.68       0.8964          1.0297            1.0164        11.79
IVFOPQ-m32-nl158-np4                                   3_297.86        87.67     3_385.53       0.9047          1.0195            1.0135         9.27
IVFOPQ-m64-nl158-np4                                   3_705.33       118.81     3_824.14       0.9117          1.0174            1.0116        15.74
SOAROPQ-orth1-m32-nl158-np4                            3_576.05       106.91     3_682.96       0.9048          1.0219            1.0138        11.79
IVFOPQ-m32-nl158-np7                                   3_297.86       117.91     3_415.77       0.9070          1.0183            1.0130         9.27
IVFOPQ-m64-nl158-np7                                   3_705.33       168.61     3_873.94       0.9142          1.0163            1.0111        15.74
SOAROPQ-orth1-m32-nl158-np7                            3_576.05       145.52     3_721.57       0.9066          1.0192            1.0132        11.79
IVFOPQ-m32-nl158-np8                                   3_297.86       125.45     3_423.31       0.9071          1.0183            1.0130         9.27
IVFOPQ-m64-nl158-np8                                   3_705.33       182.07     3_887.41       0.9143          1.0162            1.0110        15.74
SOAROPQ-orth1-m32-nl158-np8                            3_576.05       159.15     3_735.20       0.9068          1.0190            1.0131        11.79
IVFOPQ-m32-nl158-np12                                  3_297.86       166.72     3_464.58       0.9071          1.0183            1.0130         9.27
IVFOPQ-m64-nl158-np12                                  3_705.33       251.67     3_957.01       0.9143          1.0162            1.0110        15.74
SOAROPQ-orth1-m32-nl158-np12                           3_576.05       205.10     3_781.15       0.9070          1.0185            1.0130        11.79
IVFOPQ-m32-nl223-np1                                   3_302.48        59.84     3_362.32       0.7350          1.1743            1.0954        11.43
IVFOPQ-m64-nl223-np1                                   3_671.91        66.59     3_738.50       0.7371          1.1717            1.0929        19.93
SOAROPQ-orth1-m32-nl223-np1                            3_515.36        63.44     3_578.80       0.8488          1.0698            1.0308        13.94
IVFOPQ-m32-nl223-np2                                   3_302.48        65.14     3_367.62       0.8710          1.0451            1.0209        11.43
IVFOPQ-m64-nl223-np2                                   3_671.91        79.24     3_751.16       0.8752          1.0426            1.0184        19.93
SOAROPQ-orth1-m32-nl223-np2                            3_515.36        75.27     3_590.63       0.8987          1.0296            1.0151        13.94
IVFOPQ-m32-nl223-np4                                   3_302.48        79.16     3_381.64       0.9096          1.0183            1.0120        11.43
IVFOPQ-m64-nl223-np4                                   3_671.91       105.01     3_776.92       0.9156          1.0157            1.0102        19.93
SOAROPQ-orth1-m32-nl223-np4                            3_515.36        93.15     3_608.50       0.9099          1.0206            1.0123        13.94
IVFOPQ-m32-nl223-np8                                   3_302.48       109.23     3_411.71       0.9129          1.0166            1.0113        11.43
IVFOPQ-m64-nl223-np8                                   3_671.91       154.11     3_826.02       0.9193          1.0140            1.0094        19.93
SOAROPQ-orth1-m32-nl223-np8                            3_515.36       130.71     3_646.07       0.9126          1.0174            1.0115        13.94
IVFOPQ-m32-nl223-np11                                  3_302.48       130.28     3_432.75       0.9131          1.0165            1.0113        11.43
IVFOPQ-m64-nl223-np11                                  3_671.91       193.37     3_865.28       0.9194          1.0140            1.0093        19.93
SOAROPQ-orth1-m32-nl223-np11                           3_515.36       162.76     3_678.11       0.9130          1.0168            1.0113        13.94
IVFOPQ-m32-nl223-np14                                  3_302.48       148.41     3_450.89       0.9131          1.0165            1.0113        11.43
IVFOPQ-m64-nl223-np14                                  3_671.91       229.63     3_901.55       0.9194          1.0140            1.0093        19.93
SOAROPQ-orth1-m32-nl223-np14                           3_515.36       188.48     3_703.84       0.9131          1.0166            1.0113        13.94
IVFOPQ-m32-nl316-np1                                   3_296.78        59.18     3_355.96       0.7069          1.2052            1.1249        15.02
IVFOPQ-m64-nl316-np1                                   3_713.75        66.93     3_780.68       0.7085          1.2033            1.1226        26.42
SOAROPQ-orth1-m32-nl316-np1                            3_603.84        65.62     3_669.46       0.8365          1.0789            1.0355        17.57
IVFOPQ-m32-nl316-np2                                   3_296.78        66.59     3_363.37       0.8592          1.0540            1.0239        15.02
IVFOPQ-m64-nl316-np2                                   3_713.75        78.81     3_792.56       0.8628          1.0520            1.0215        26.42
SOAROPQ-orth1-m32-nl316-np2                            3_603.84        73.81     3_677.65       0.9007          1.0281            1.0144        17.57
IVFOPQ-m32-nl316-np4                                   3_296.78        78.01     3_374.79       0.9127          1.0170            1.0107        15.02
IVFOPQ-m64-nl316-np4                                   3_713.75       106.90     3_820.65       0.9183          1.0150            1.0089        26.42
SOAROPQ-orth1-m32-nl316-np4                            3_603.84        88.22     3_692.06       0.9147          1.0182            1.0106        17.57
IVFOPQ-m32-nl316-np8                                   3_296.78        98.11     3_394.89       0.9177          1.0143            1.0097        15.02
IVFOPQ-m64-nl316-np8                                   3_713.75       138.78     3_852.53       0.9240          1.0122            1.0078        26.42
SOAROPQ-orth1-m32-nl316-np8                            3_603.84       117.13     3_720.97       0.9175          1.0151            1.0099        17.57
IVFOPQ-m32-nl316-np15                                  3_296.78       137.18     3_433.96       0.9181          1.0142            1.0096        15.02
IVFOPQ-m64-nl316-np15                                  3_713.75       207.92     3_921.67       0.9244          1.0121            1.0077        26.42
SOAROPQ-orth1-m32-nl316-np15                           3_603.84       164.48     3_768.32       0.9180          1.0142            1.0097        17.57
IVFOPQ-m32-nl316-np17                                  3_296.78       149.33     3_446.12       0.9181          1.0141            1.0096        15.02
IVFOPQ-m64-nl316-np17                                  3_713.75       231.06     3_944.80       0.9244          1.0121            1.0077        26.42
SOAROPQ-orth1-m32-nl316-np17                           3_603.84       185.65     3_789.49       0.9180          1.0142            1.0096        17.57
-----------------------------------------------------------------------------------------------------------------------------------------------------
Sweep B: rule comparison at nlist=158
Building SOAR-OPQ (rule=near, nlist=158)...
Running SOAROPQ-near-np1...
Running SOAROPQ-near-np2...
Running SOAROPQ-near-np4...
Running SOAROPQ-near-np7...
Running SOAROPQ-near-np8...
Running SOAROPQ-near-np12...
Building SOAR-OPQ (rule=shift0.3, nlist=158)...
Running SOAROPQ-shift0.3-np1...
Running SOAROPQ-shift0.3-np2...
Running SOAROPQ-shift0.3-np4...
Running SOAROPQ-shift0.3-np7...
Running SOAROPQ-shift0.3-np8...
Running SOAROPQ-shift0.3-np12...
Building SOAR-OPQ (rule=shift0.7, nlist=158)...
Running SOAROPQ-shift0.7-np1...
Running SOAROPQ-shift0.7-np2...
Running SOAROPQ-shift0.7-np4...
Running SOAROPQ-shift0.7-np7...
Running SOAROPQ-shift0.7-np8...
Running SOAROPQ-shift0.7-np12...
Building SOAR-OPQ (rule=orth1, nlist=158)...
Running SOAROPQ-orth1-np1...
Running SOAROPQ-orth1-np2...
Running SOAROPQ-orth1-np4...
Running SOAROPQ-orth1-np7...
Running SOAROPQ-orth1-np8...
Running SOAROPQ-orth1-np12...
=====================================================================================================================================================
Benchmark: Sweep B: rules at nlist=158, 50k samples, 512D
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.91     1_285.66     1_354.56       1.0000          1.0000            1.0000        97.85
SOAROPQ-near-np1                                       3_471.39        67.45     3_538.84       0.8624          1.0550            1.0256        11.77
SOAROPQ-near-np2                                       3_471.39        80.72     3_552.12       0.8984          1.0263            1.0158        11.77
SOAROPQ-near-np4                                       3_471.39       105.20     3_576.59       0.9055          1.0201            1.0135        11.77
SOAROPQ-near-np7                                       3_471.39       143.77     3_615.17       0.9069          1.0187            1.0131        11.77
SOAROPQ-near-np8                                       3_471.39       159.18     3_630.57       0.9070          1.0185            1.0131        11.77
SOAROPQ-near-np12                                      3_471.39       199.44     3_670.83       0.9071          1.0183            1.0130        11.77
SOAROPQ-shift0.3-np1                                   3_474.80        66.21     3_541.00       0.8611          1.0574            1.0269        11.79
SOAROPQ-shift0.3-np2                                   3_474.80        82.12     3_556.92       0.8970          1.0285            1.0163        11.79
SOAROPQ-shift0.3-np4                                   3_474.80       106.83     3_581.63       0.9045          1.0216            1.0139        11.79
SOAROPQ-shift0.3-np7                                   3_474.80       143.76     3_618.56       0.9066          1.0191            1.0132        11.79
SOAROPQ-shift0.3-np8                                   3_474.80       154.81     3_629.61       0.9067          1.0189            1.0131        11.79
SOAROPQ-shift0.3-np12                                  3_474.80       204.61     3_679.41       0.9070          1.0184            1.0130        11.79
SOAROPQ-shift0.7-np1                                   3_495.75        67.62     3_563.37       0.8560          1.0643            1.0281        11.79
SOAROPQ-shift0.7-np2                                   3_495.75        82.30     3_578.05       0.8945          1.0321            1.0170        11.79
SOAROPQ-shift0.7-np4                                   3_495.75       106.41     3_602.16       0.9035          1.0233            1.0142        11.79
SOAROPQ-shift0.7-np7                                   3_495.75       145.93     3_641.68       0.9061          1.0199            1.0133        11.79
SOAROPQ-shift0.7-np8                                   3_495.75       160.71     3_656.46       0.9065          1.0194            1.0132        11.79
SOAROPQ-shift0.7-np12                                  3_495.75       199.87     3_695.61       0.9070          1.0186            1.0130        11.79
SOAROPQ-orth1-np1                                      3_503.42        66.54     3_569.96       0.8568          1.0634            1.0273        11.79
SOAROPQ-orth1-np2                                      3_503.42        81.42     3_584.85       0.8964          1.0297            1.0164        11.79
SOAROPQ-orth1-np4                                      3_503.42       105.26     3_608.68       0.9048          1.0219            1.0138        11.79
SOAROPQ-orth1-np7                                      3_503.42       147.13     3_650.55       0.9066          1.0192            1.0132        11.79
SOAROPQ-orth1-np8                                      3_503.42       155.24     3_658.67       0.9068          1.0190            1.0131        11.79
SOAROPQ-orth1-np12                                     3_503.42       204.07     3_707.50       0.9070          1.0185            1.0130        11.79
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### Runtime info

*Each table starts with the ann-search-rs version and commit it was run on.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
