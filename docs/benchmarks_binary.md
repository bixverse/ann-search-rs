## Binarised indices benchmarks and parameter

Binarised indices push the compression to (roughly) bits. Three consequences:

1. The index footprint collapses.
2. Queries usually get faster, because bitwise operations are cheap on modern
   CPUs.
3. Without re-ranking the top candidates, recall drops hard. Less so for RaBitQ,
   and for TurboQuant it depends on the data.

The two graph indices split on that first point. The quantised graph (QG)
spends its bits on locality rather than on compression and comes out *larger*
than the raw vectors, so read it as a speed structure that happens to use
RaBitQ codes. HNSW-RaBitQ goes the other way and drops the vectors entirely.
Both live in their own section below.

The benchmarks below show both, with and without re-ranking. For the simple
binary versions use:

```bash
cargo run -p ann-search-bench --example gridsearch_binary --release --features quantised -- --dim 512 --n-samples 50000 --data embedding
```

For RaBitQ:

```bash
cargo run -p ann-search-bench --example gridsearch_rabitq --release --features quantised -- --dim 512 --n-samples 50000 --data embedding
```

For the two RaBitQ graph indices, which need both feature flags:

```bash
cargo run -p ann-search-bench --example gridsearch_rabitq_graphs --release --features quantised -- --dim 512 --n-samples 50000 --data embedding
```

For TurboQuantisation

```bash
cargo run -p ann-search-bench --example gridsearch_tq --release --features quantised -- --dim 512 --n-samples 50000 --data embedding
```

For SAQ, whose example also covers its graph index and so needs both flags:

```bash
cargo run -p ann-search-bench --example gridsearch_saq --release --features quantised -- --dim 512 --n-samples 50000 --data embedding
```

As with the other benchmarks: index build, query against a 10% subsample with
noise added, and full self-kNN generation, plus the in-memory index size. These
runs use `"correlated"`, `"lowrank"` and `"embedding"` at higher dimensionality
with fewer samples, since that is where binarisation belongs.

**On the distance-ratio column.** A binarised index reports an approximate
distance, not the distance. Every ratio here is recomputed in `f32` from the
original vectors against the neighbours the index returned, so it measures
retrieval quality alone and the re-ranked and non-re-ranked rows sit on the same
footing.

## Table of Contents

- [Binarisation](#binary-ivf-and-exhaustive)
- [RaBitQ](#rabitq-ivf-and-exhaustive)
- [RaBitQ graphs](#rabitq-graphs-qg-and-hnsw-rabitq)
  - [Quantised graph](#quantised-graph-qg)
  - [HNSW-RaBitQ](#hnsw-rabitq)
- [TurboQuant](#turboquant-ivf-and-exhaustive)
- [SAQ](#saq-exhaustive-ivf-and-hnsw-saq)

### <u>Binary (IVF and exhaustive)</u>

Three binarisations are offered in this crate:

- **SimHash**: Projects vectors onto random hyperplanes and encodes the sign of
  each projection as a bit. The random planes are orthogonalised to improve
  coverage of the vector space. The training data is only used to fit a
  per-feature mean: the hyperplanes pass through the origin, so on data sitting
  far from it every bit would otherwise land on the same side of every plane.
- **PCA Hashing**: Fits PCA on the (centred) training data and takes the sign of
  each point's score on a principal component as a bit. Only the leading
  components that cumulatively explain 90% of the variance are kept, and that
  count is capped at a sixteenth of the bit budget. The retained block is then
  rotated by ITQ (Gong and Lazebnik, "Iterative Quantization: A Procrustean
  Approach to Learning Binary Codes", CVPR 2011), which spreads variance evenly
  across those bits: raw PCA loadings pile nearly all of it into the first few
  components, leaving the trailing sign bits decided by rounding noise while
  they still count for a full unit of Hamming distance.

  Every bit past the retained block is a random orthogonal hyperplane, and that
  padding is the normal case rather than an edge case. At 512 bits at most 32
  are PCA bits, whatever the dimensionality. The cap is deliberate: past the
  genuinely structured directions a random hyperplane beats a PCA one, because
  it preserves angular distance by construction and a low-variance loading does
  not.

  More expensive to build than SimHash. Whether the data-adapted bits actually
  buy recall depends on the spectrum, so read it off the tables below rather
  than assuming they do.
- **Sign-based**: Simply encodes the sign of each embedding dimension directly
  as a bit, meaning `n_bits` is fixed to the number of dimensions.
  Straightforward but only sensible for high-dimensional data; at low
  dimensionality the recall degrades dramatically. Codes live in one global
  frame, on the IVF index too, so Hamming distances compare across Voronoi
  cells and widening `nprobe` can only add candidates.

These indices can keep the original vectors in a `VecStore` on disk for
re-ranking. Recommended if you want the recall to stay usable. Their home ground
is very high-dimensional data where memory is the binding constraint.

**Tunable parameters *(general)*:**

- *n_bits*: How many bits to encode each vector into. More bits, better recall,
  bigger index. For `"pca"` it also sets how many principal components can be
  spent, since the retained count is capped at `n_bits / 16`. The grid runs
  `256` and `512`, plus `1024` past 128 dimensions, each with `"random"` and
  `"pca"`. `"sign"` ignores the value and always emits `dim` bits, so it gets
  one row rather than a sweep.
- *binarisation_init*: Three options are provided in the crate. `"random"` for
  random planes that are subsequently orthogonalised, `"pca"` to identify axes
  of maximum variation, or `"sign"` to just use the sign of the respective
  embedding dimensions. In that last case
  `n_bits` is set automatically to `n_dim`. Sign-based only really makes sense
  if you have a lot of dimensions; otherwise the performance is not great (at
  all). Unrecognised strings print a warning and fall back to `"random"`, so
  watch the spelling: `"random_projections"`, `"pca_hashing"` and `"sign_based"`
  are the accepted long forms, and `"signed"` is not one of them.
- *reranking_factor*: Hamming distance picks the candidates, then the on-disk
  vectors are loaded and the candidates re-scored exactly. The factor is how
  many more than `k` get re-scored, so `10` means `10 * k` vectors. More
  candidates, better recall. Default `20`; the grid runs `10` and `20`, plus a
  `no_rr` row with no re-ranking at all.

**Tunable parameters *(IVF-specific)*:**

- *Number of lists (nl)*: Number of k-means clusters, `sqrt(n)` as a default.
  The grid runs `sqrt(n/2)`, `sqrt(n)` and `sqrt(2n)`.
- *Number of probes (np)*: `sqrt(nlist)`, `sqrt(2 * nlist)` and 5% of `nlist`,
  deduplicated.

Self queries run with `reranking_factor = 10`, the IVF ones at
`np = sqrt(nlist)`.

#### Correlated data

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.72       715.91       748.63       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.72     2_426.49     2_459.21       1.0000          1.0000            1.0000        48.83
ExhaustiveBinary-256-random_no_rr (query)                 66.76       238.20       304.96       0.1199          1.4617            1.4199         1.78
ExhaustiveBinary-256-random-rf10 (query)                  66.76       334.91       401.67       0.3411          1.0941            1.0814         1.78
ExhaustiveBinary-256-random-rf20 (query)                  66.76       433.15       499.91       0.4467          1.0571            1.0475         1.78
ExhaustiveBinary-256-random (self)                        66.76     1_080.15     1_146.91       0.3454          1.0895            1.0798         1.78
ExhaustiveBinary-256-pca_no_rr (query)                   101.24       236.51       337.75       0.1153          1.4748            1.4212         1.78
ExhaustiveBinary-256-pca-rf10 (query)                    101.24       333.28       434.52       0.3323          1.1029            1.0834         1.78
ExhaustiveBinary-256-pca-rf20 (query)                    101.24       431.43       532.67       0.4387          1.0631            1.0485         1.78
ExhaustiveBinary-256-pca (self)                          101.24     1_088.30     1_189.54       0.3391          1.0957            1.0813         1.78
ExhaustiveBinary-512-random_no_rr (query)                 83.28       349.82       433.10       0.1588          1.3547            1.3300         3.55
ExhaustiveBinary-512-random-rf10 (query)                  83.28       456.84       540.12       0.3786          1.0692            1.0677         3.55
ExhaustiveBinary-512-random-rf20 (query)                  83.28       561.45       644.73       0.4874          1.0424            1.0395         3.55
ExhaustiveBinary-512-random (self)                        83.28     1_491.91     1_575.19       0.3805          1.0675            1.0675         3.55
ExhaustiveBinary-512-pca_no_rr (query)                   116.34       352.75       469.09       0.1564          1.3535            1.3265         3.55
ExhaustiveBinary-512-pca-rf10 (query)                    116.34       455.58       571.92       0.3789          1.0710            1.0663         3.55
ExhaustiveBinary-512-pca-rf20 (query)                    116.34       568.76       685.10       0.4903          1.0433            1.0387         3.55
ExhaustiveBinary-512-pca (self)                          116.34     1_490.79     1_607.13       0.3823          1.0678            1.0665         3.55
ExhaustiveBinary-1024-random_no_rr (query)               116.26       509.18       625.44       0.1929          1.2764            1.2696         7.10
ExhaustiveBinary-1024-random-rf10 (query)                116.26       623.61       739.87       0.4214          1.0550            1.0552         7.10
ExhaustiveBinary-1024-random-rf20 (query)                116.26       725.67       841.92       0.5434          1.0327            1.0308         7.10
ExhaustiveBinary-1024-random (self)                      116.26     2_047.97     2_164.23       0.4232          1.0547            1.0552         7.10
ExhaustiveBinary-1024-pca_no_rr (query)                  148.38       510.15       658.53       0.1921          1.2733            1.2652         7.10
ExhaustiveBinary-1024-pca-rf10 (query)                   148.38       618.01       766.39       0.4226          1.0546            1.0544         7.10
ExhaustiveBinary-1024-pca-rf20 (query)                   148.38       725.04       873.42       0.5443          1.0326            1.0305         7.10
ExhaustiveBinary-1024-pca (self)                         148.38     2_046.19     2_194.57       0.4236          1.0546            1.0548         7.10
ExhaustiveBinary-256-sign_no_rr (query)                   41.48       412.55       454.03       0.1211          1.4987            1.4523         1.53
ExhaustiveBinary-256-sign-rf10 (query)                    41.48       448.30       489.78       0.3284          1.1039            1.0884         1.53
ExhaustiveBinary-256-sign-rf20 (query)                    41.48       668.71       710.19       0.4385          1.0624            1.0494         1.53
ExhaustiveBinary-256-sign (self)                          41.48     1_437.88     1_479.37       0.3334          1.0988            1.0859         1.53
IVF-Binary-256-nl158-np7-rf0-random (query)              304.14        50.34       354.47       0.1307          1.4016            1.3609         1.93
IVF-Binary-256-nl158-np12-rf0-random (query)             304.14        54.30       358.43       0.1307          1.4016            1.3609         1.93
IVF-Binary-256-nl158-np17-rf0-random (query)             304.14        56.56       360.70       0.1307          1.4016            1.3609         1.93
IVF-Binary-256-nl158-np7-rf10-random (query)             304.14        96.38       400.52       0.3679          1.0779            1.0700         1.93
IVF-Binary-256-nl158-np7-rf20-random (query)             304.14       146.50       450.64       0.4775          1.0471            1.0411         1.93
IVF-Binary-256-nl158-np12-rf10-random (query)            304.14        92.64       396.77       0.3679          1.0779            1.0700         1.93
IVF-Binary-256-nl158-np12-rf20-random (query)            304.14       147.26       451.40       0.4775          1.0471            1.0411         1.93
IVF-Binary-256-nl158-np17-rf10-random (query)            304.14        99.39       403.52       0.3679          1.0779            1.0700         1.93
IVF-Binary-256-nl158-np17-rf20-random (query)            304.14       148.80       452.93       0.4775          1.0471            1.0411         1.93
IVF-Binary-256-nl158-random (self)                       304.14       204.48       508.62       0.3726          1.0740            1.0688         1.93
IVF-Binary-256-nl223-np11-rf0-random (query)             172.59        44.89       217.48       0.1408          1.3609            1.3173         2.00
IVF-Binary-256-nl223-np14-rf0-random (query)             172.59        48.18       220.76       0.1408          1.3609            1.3173         2.00
IVF-Binary-256-nl223-np21-rf0-random (query)             172.59        49.30       221.89       0.1408          1.3609            1.3173         2.00
IVF-Binary-256-nl223-np11-rf10-random (query)            172.59        93.71       266.30       0.3889          1.0686            1.0624         2.00
IVF-Binary-256-nl223-np11-rf20-random (query)            172.59       144.48       317.07       0.4942          1.0435            1.0378         2.00
IVF-Binary-256-nl223-np14-rf10-random (query)            172.59        95.16       267.75       0.3889          1.0686            1.0624         2.00
IVF-Binary-256-nl223-np14-rf20-random (query)            172.59       148.04       320.63       0.4942          1.0435            1.0378         2.00
IVF-Binary-256-nl223-np21-rf10-random (query)            172.59        98.01       270.60       0.3889          1.0686            1.0624         2.00
IVF-Binary-256-nl223-np21-rf20-random (query)            172.59       148.80       321.39       0.4942          1.0435            1.0378         2.00
IVF-Binary-256-nl223-random (self)                       172.59       210.31       382.89       0.3927          1.0646            1.0619         2.00
IVF-Binary-256-nl316-np15-rf0-random (query)             200.23        48.49       248.72       0.1497          1.3331            1.2916         2.09
IVF-Binary-256-nl316-np17-rf0-random (query)             200.23        48.11       248.34       0.1497          1.3331            1.2916         2.09
IVF-Binary-256-nl316-np25-rf0-random (query)             200.23        51.06       251.30       0.1497          1.3331            1.2916         2.09
IVF-Binary-256-nl316-np15-rf10-random (query)            200.23        96.60       296.83       0.4042          1.0638            1.0580         2.09
IVF-Binary-256-nl316-np15-rf20-random (query)            200.23       147.40       347.63       0.5080          1.0410            1.0353         2.09
IVF-Binary-256-nl316-np17-rf10-random (query)            200.23        96.05       296.28       0.4042          1.0638            1.0580         2.09
IVF-Binary-256-nl316-np17-rf20-random (query)            200.23       148.25       348.48       0.5080          1.0410            1.0353         2.09
IVF-Binary-256-nl316-np25-rf10-random (query)            200.23       100.35       300.58       0.4042          1.0638            1.0580         2.09
IVF-Binary-256-nl316-np25-rf20-random (query)            200.23       153.13       353.36       0.5080          1.0410            1.0353         2.09
IVF-Binary-256-nl316-random (self)                       200.23       221.43       421.66       0.4082          1.0595            1.0572         2.09
IVF-Binary-256-nl158-np7-rf0-pca (query)                 334.35        41.08       375.43       0.1265          1.4148            1.3653         1.93
IVF-Binary-256-nl158-np12-rf0-pca (query)                334.35        42.33       376.69       0.1265          1.4148            1.3653         1.93
IVF-Binary-256-nl158-np17-rf0-pca (query)                334.35        44.74       379.10       0.1265          1.4148            1.3653         1.93
IVF-Binary-256-nl158-np7-rf10-pca (query)                334.35        89.95       424.31       0.3615          1.0856            1.0712         1.93
IVF-Binary-256-nl158-np7-rf20-pca (query)                334.35       142.32       476.68       0.4750          1.0520            1.0410         1.93
IVF-Binary-256-nl158-np12-rf10-pca (query)               334.35        90.59       424.95       0.3615          1.0856            1.0712         1.93
IVF-Binary-256-nl158-np12-rf20-pca (query)               334.35       142.22       476.58       0.4750          1.0520            1.0410         1.93
IVF-Binary-256-nl158-np17-rf10-pca (query)               334.35        93.28       427.63       0.3615          1.0856            1.0712         1.93
IVF-Binary-256-nl158-np17-rf20-pca (query)               334.35       143.60       477.95       0.4750          1.0520            1.0410         1.93
IVF-Binary-256-nl158-pca (self)                          334.35       199.16       533.51       0.3686          1.0792            1.0697         1.93
IVF-Binary-256-nl223-np11-rf0-pca (query)                208.23        44.44       252.66       0.1368          1.3713            1.3234         2.00
IVF-Binary-256-nl223-np14-rf0-pca (query)                208.23        45.73       253.95       0.1368          1.3713            1.3234         2.00
IVF-Binary-256-nl223-np21-rf0-pca (query)                208.23        48.08       256.31       0.1368          1.3713            1.3234         2.00
IVF-Binary-256-nl223-np11-rf10-pca (query)               208.23        93.02       301.25       0.3818          1.0759            1.0639         2.00
IVF-Binary-256-nl223-np11-rf20-pca (query)               208.23       144.37       352.60       0.4945          1.0462            1.0376         2.00
IVF-Binary-256-nl223-np14-rf10-pca (query)               208.23        94.10       302.33       0.3818          1.0759            1.0639         2.00
IVF-Binary-256-nl223-np14-rf20-pca (query)               208.23       143.91       352.14       0.4945          1.0462            1.0376         2.00
IVF-Binary-256-nl223-np21-rf10-pca (query)               208.23        95.40       303.63       0.3818          1.0759            1.0639         2.00
IVF-Binary-256-nl223-np21-rf20-pca (query)               208.23       146.41       354.63       0.4945          1.0462            1.0376         2.00
IVF-Binary-256-nl223-pca (self)                          208.23       206.85       415.08       0.3882          1.0696            1.0628         2.00
IVF-Binary-256-nl316-np15-rf0-pca (query)                227.79        47.39       275.18       0.1484          1.3354            1.2914         2.09
IVF-Binary-256-nl316-np17-rf0-pca (query)                227.79        48.35       276.15       0.1484          1.3354            1.2914         2.09
IVF-Binary-256-nl316-np25-rf0-pca (query)                227.79        51.93       279.72       0.1484          1.3354            1.2914         2.09
IVF-Binary-256-nl316-np15-rf10-pca (query)               227.79        97.19       324.98       0.4017          1.0681            1.0585         2.09
IVF-Binary-256-nl316-np15-rf20-pca (query)               227.79       150.36       378.16       0.5108          1.0426            1.0349         2.09
IVF-Binary-256-nl316-np17-rf10-pca (query)               227.79        97.32       325.11       0.4017          1.0681            1.0585         2.09
IVF-Binary-256-nl316-np17-rf20-pca (query)               227.79       151.63       379.42       0.5108          1.0426            1.0349         2.09
IVF-Binary-256-nl316-np25-rf10-pca (query)               227.79        99.09       326.89       0.4017          1.0681            1.0585         2.09
IVF-Binary-256-nl316-np25-rf20-pca (query)               227.79       150.27       378.06       0.5108          1.0426            1.0349         2.09
IVF-Binary-256-nl316-pca (self)                          227.79       218.40       446.19       0.4073          1.0624            1.0573         2.09
IVF-Binary-512-nl158-np7-rf0-random (query)              330.01        60.81       390.82       0.1652          1.3231            1.3010         3.71
IVF-Binary-512-nl158-np12-rf0-random (query)             330.01        61.70       391.71       0.1652          1.3231            1.3010         3.71
IVF-Binary-512-nl158-np17-rf0-random (query)             330.01        64.53       394.54       0.1652          1.3231            1.3010         3.71
IVF-Binary-512-nl158-np7-rf10-random (query)             330.01       115.28       445.29       0.3931          1.0636            1.0623         3.71
IVF-Binary-512-nl158-np7-rf20-random (query)             330.01       162.61       492.62       0.5052          1.0389            1.0364         3.71
IVF-Binary-512-nl158-np12-rf10-random (query)            330.01       113.04       443.05       0.3931          1.0636            1.0623         3.71
IVF-Binary-512-nl158-np12-rf20-random (query)            330.01       167.28       497.29       0.5052          1.0389            1.0364         3.71
IVF-Binary-512-nl158-np17-rf10-random (query)            330.01       116.09       446.10       0.3931          1.0636            1.0623         3.71
IVF-Binary-512-nl158-np17-rf20-random (query)            330.01       169.90       499.91       0.5052          1.0389            1.0364         3.71
IVF-Binary-512-nl158-random (self)                       330.01       282.23       612.24       0.3952          1.0620            1.0623         3.71
IVF-Binary-512-nl223-np11-rf0-random (query)             198.10        61.80       259.90       0.1715          1.2995            1.2791         3.77
IVF-Binary-512-nl223-np14-rf0-random (query)             198.10        64.23       262.33       0.1715          1.2995            1.2791         3.77
IVF-Binary-512-nl223-np21-rf0-random (query)             198.10        67.38       265.48       0.1715          1.2995            1.2791         3.77
IVF-Binary-512-nl223-np11-rf10-random (query)            198.10       114.16       312.26       0.4022          1.0605            1.0593         3.77
IVF-Binary-512-nl223-np11-rf20-random (query)            198.10       165.53       363.63       0.5135          1.0375            1.0348         3.77
IVF-Binary-512-nl223-np14-rf10-random (query)            198.10       115.65       313.75       0.4022          1.0605            1.0593         3.77
IVF-Binary-512-nl223-np14-rf20-random (query)            198.10       168.55       366.65       0.5135          1.0375            1.0348         3.77
IVF-Binary-512-nl223-np21-rf10-random (query)            198.10       118.80       316.90       0.4022          1.0605            1.0593         3.77
IVF-Binary-512-nl223-np21-rf20-random (query)            198.10       171.34       369.44       0.5135          1.0375            1.0348         3.77
IVF-Binary-512-nl223-random (self)                       198.10       287.92       486.02       0.4038          1.0593            1.0592         3.77
IVF-Binary-512-nl316-np15-rf0-random (query)             217.33        64.86       282.19       0.1751          1.2887            1.2673         3.86
IVF-Binary-512-nl316-np17-rf0-random (query)             217.33        65.97       283.30       0.1751          1.2887            1.2673         3.86
IVF-Binary-512-nl316-np25-rf0-random (query)             217.33        70.02       287.35       0.1751          1.2887            1.2673         3.86
IVF-Binary-512-nl316-np15-rf10-random (query)            217.33       116.84       334.17       0.4084          1.0592            1.0577         3.86
IVF-Binary-512-nl316-np15-rf20-random (query)            217.33       167.60       384.93       0.5194          1.0367            1.0337         3.86
IVF-Binary-512-nl316-np17-rf10-random (query)            217.33       129.88       347.21       0.4084          1.0592            1.0577         3.86
IVF-Binary-512-nl316-np17-rf20-random (query)            217.33       168.79       386.12       0.5194          1.0367            1.0337         3.86
IVF-Binary-512-nl316-np25-rf10-random (query)            217.33       122.41       339.74       0.4084          1.0592            1.0577         3.86
IVF-Binary-512-nl316-np25-rf20-random (query)            217.33       173.83       391.16       0.5194          1.0367            1.0337         3.86
IVF-Binary-512-nl316-random (self)                       217.33       300.69       518.02       0.4103          1.0578            1.0576         3.86
IVF-Binary-512-nl158-np7-rf0-pca (query)                 357.60        59.85       417.46       0.1628          1.3261            1.2984         3.71
IVF-Binary-512-nl158-np12-rf0-pca (query)                357.60        62.76       420.36       0.1628          1.3261            1.2984         3.71
IVF-Binary-512-nl158-np17-rf0-pca (query)                357.60        65.87       423.47       0.1628          1.3261            1.2984         3.71
IVF-Binary-512-nl158-np7-rf10-pca (query)                357.60       110.35       467.96       0.3941          1.0651            1.0613         3.71
IVF-Binary-512-nl158-np7-rf20-pca (query)                357.60       164.48       522.08       0.5083          1.0398            1.0356         3.71
IVF-Binary-512-nl158-np12-rf10-pca (query)               357.60       113.17       470.78       0.3941          1.0651            1.0613         3.71
IVF-Binary-512-nl158-np12-rf20-pca (query)               357.60       169.07       526.68       0.5083          1.0398            1.0356         3.71
IVF-Binary-512-nl158-np17-rf10-pca (query)               357.60       115.64       473.24       0.3941          1.0651            1.0613         3.71
IVF-Binary-512-nl158-np17-rf20-pca (query)               357.60       170.18       527.78       0.5083          1.0398            1.0356         3.71
IVF-Binary-512-nl158-pca (self)                          357.60       284.27       641.87       0.3972          1.0627            1.0613         3.71
IVF-Binary-512-nl223-np11-rf0-pca (query)                221.31        64.31       285.62       0.1692          1.3036            1.2757         3.77
IVF-Binary-512-nl223-np14-rf0-pca (query)                221.31        64.44       285.75       0.1692          1.3036            1.2757         3.77
IVF-Binary-512-nl223-np21-rf0-pca (query)                221.31        67.08       288.40       0.1692          1.3036            1.2757         3.77
IVF-Binary-512-nl223-np11-rf10-pca (query)               221.31       113.66       334.97       0.4045          1.0617            1.0580         3.77
IVF-Binary-512-nl223-np11-rf20-pca (query)               221.31       164.67       385.99       0.5170          1.0381            1.0341         3.77
IVF-Binary-512-nl223-np14-rf10-pca (query)               221.31       114.40       335.71       0.4045          1.0617            1.0580         3.77
IVF-Binary-512-nl223-np14-rf20-pca (query)               221.31       168.21       389.52       0.5170          1.0381            1.0341         3.77
IVF-Binary-512-nl223-np21-rf10-pca (query)               221.31       117.83       339.14       0.4045          1.0617            1.0580         3.77
IVF-Binary-512-nl223-np21-rf20-pca (query)               221.31       171.24       392.56       0.5170          1.0381            1.0341         3.77
IVF-Binary-512-nl223-pca (self)                          221.31       292.87       514.18       0.4068          1.0596            1.0581         3.77
IVF-Binary-512-nl316-np15-rf0-pca (query)                255.02        64.93       319.95       0.1738          1.2897            1.2644         3.86
IVF-Binary-512-nl316-np17-rf0-pca (query)                255.02        66.87       321.89       0.1738          1.2897            1.2644         3.86
IVF-Binary-512-nl316-np25-rf0-pca (query)                255.02        69.37       324.39       0.1738          1.2897            1.2644         3.86
IVF-Binary-512-nl316-np15-rf10-pca (query)               255.02       118.43       373.45       0.4116          1.0598            1.0561         3.86
IVF-Binary-512-nl316-np15-rf20-pca (query)               255.02       169.22       424.24       0.5247          1.0370            1.0330         3.86
IVF-Binary-512-nl316-np17-rf10-pca (query)               255.02       118.54       373.56       0.4116          1.0598            1.0561         3.86
IVF-Binary-512-nl316-np17-rf20-pca (query)               255.02       168.33       423.35       0.5247          1.0370            1.0330         3.86
IVF-Binary-512-nl316-np25-rf10-pca (query)               255.02       121.62       376.64       0.4116          1.0598            1.0561         3.86
IVF-Binary-512-nl316-np25-rf20-pca (query)               255.02       173.86       428.88       0.5247          1.0370            1.0330         3.86
IVF-Binary-512-nl316-pca (self)                          255.02       293.90       548.92       0.4141          1.0578            1.0561         3.86
IVF-Binary-1024-nl158-np7-rf0-random (query)             351.76        89.87       441.63       0.1959          1.2629            1.2564         7.26
IVF-Binary-1024-nl158-np12-rf0-random (query)            351.76        93.79       445.55       0.1959          1.2629            1.2564         7.26
IVF-Binary-1024-nl158-np17-rf0-random (query)            351.76        98.84       450.60       0.1959          1.2629            1.2564         7.26
IVF-Binary-1024-nl158-np7-rf10-random (query)            351.76       145.86       497.62       0.4305          1.0525            1.0527         7.26
IVF-Binary-1024-nl158-np7-rf20-random (query)            351.76       199.93       551.69       0.5526          1.0313            1.0293         7.26
IVF-Binary-1024-nl158-np12-rf10-random (query)           351.76       149.42       501.17       0.4305          1.0525            1.0527         7.26
IVF-Binary-1024-nl158-np12-rf20-random (query)           351.76       204.34       556.10       0.5526          1.0313            1.0293         7.26
IVF-Binary-1024-nl158-np17-rf10-random (query)           351.76       153.49       505.25       0.4305          1.0525            1.0527         7.26
IVF-Binary-1024-nl158-np17-rf20-random (query)           351.76       209.94       561.70       0.5526          1.0313            1.0293         7.26
IVF-Binary-1024-nl158-random (self)                      351.76       409.13       760.89       0.4322          1.0523            1.0527         7.26
IVF-Binary-1024-nl223-np11-rf0-random (query)            227.28        94.32       321.60       0.1975          1.2557            1.2492         7.32
IVF-Binary-1024-nl223-np14-rf0-random (query)            227.28        95.92       323.20       0.1975          1.2557            1.2492         7.32
IVF-Binary-1024-nl223-np21-rf0-random (query)            227.28       103.40       330.69       0.1975          1.2557            1.2492         7.32
IVF-Binary-1024-nl223-np11-rf10-random (query)           227.28       149.66       376.95       0.4340          1.0517            1.0515         7.32
IVF-Binary-1024-nl223-np11-rf20-random (query)           227.28       203.50       430.78       0.5561          1.0309            1.0289         7.32
IVF-Binary-1024-nl223-np14-rf10-random (query)           227.28       150.21       377.50       0.4340          1.0517            1.0515         7.32
IVF-Binary-1024-nl223-np14-rf20-random (query)           227.28       204.47       431.76       0.5561          1.0309            1.0289         7.32
IVF-Binary-1024-nl223-np21-rf10-random (query)           227.28       155.23       382.52       0.4340          1.0517            1.0515         7.32
IVF-Binary-1024-nl223-np21-rf20-random (query)           227.28       217.15       444.43       0.5561          1.0309            1.0289         7.32
IVF-Binary-1024-nl223-random (self)                      227.28       416.31       643.60       0.4356          1.0515            1.0517         7.32
IVF-Binary-1024-nl316-np15-rf0-random (query)            256.61        97.24       353.85       0.1992          1.2506            1.2436         7.41
IVF-Binary-1024-nl316-np17-rf0-random (query)            256.61       100.29       356.90       0.1992          1.2506            1.2436         7.41
IVF-Binary-1024-nl316-np25-rf0-random (query)            256.61       104.58       361.20       0.1992          1.2506            1.2436         7.41
IVF-Binary-1024-nl316-np15-rf10-random (query)           256.61       153.34       409.96       0.4377          1.0511            1.0508         7.41
IVF-Binary-1024-nl316-np15-rf20-random (query)           256.61       210.04       466.65       0.5586          1.0306            1.0286         7.41
IVF-Binary-1024-nl316-np17-rf10-random (query)           256.61       151.86       408.48       0.4377          1.0511            1.0508         7.41
IVF-Binary-1024-nl316-np17-rf20-random (query)           256.61       206.97       463.58       0.5586          1.0306            1.0286         7.41
IVF-Binary-1024-nl316-np25-rf10-random (query)           256.61       157.09       413.70       0.4377          1.0511            1.0508         7.41
IVF-Binary-1024-nl316-np25-rf20-random (query)           256.61       212.07       468.69       0.5586          1.0306            1.0286         7.41
IVF-Binary-1024-nl316-random (self)                      256.61       426.67       683.29       0.4392          1.0507            1.0509         7.41
IVF-Binary-1024-nl158-np7-rf0-pca (query)                384.86        92.73       477.59       0.1948          1.2611            1.2531         7.26
IVF-Binary-1024-nl158-np12-rf0-pca (query)               384.86        96.66       481.53       0.1948          1.2611            1.2531         7.26
IVF-Binary-1024-nl158-np17-rf0-pca (query)               384.86       103.49       488.35       0.1948          1.2611            1.2531         7.26
IVF-Binary-1024-nl158-np7-rf10-pca (query)               384.86       167.04       551.90       0.4318          1.0522            1.0517         7.26
IVF-Binary-1024-nl158-np7-rf20-pca (query)               384.86       209.16       594.02       0.5549          1.0311            1.0287         7.26
IVF-Binary-1024-nl158-np12-rf10-pca (query)              384.86       159.16       544.02       0.4318          1.0522            1.0517         7.26
IVF-Binary-1024-nl158-np12-rf20-pca (query)              384.86       212.39       597.25       0.5549          1.0311            1.0287         7.26
IVF-Binary-1024-nl158-np17-rf10-pca (query)              384.86       162.83       547.69       0.4318          1.0522            1.0517         7.26
IVF-Binary-1024-nl158-np17-rf20-pca (query)              384.86       212.74       597.60       0.5549          1.0311            1.0287         7.26
IVF-Binary-1024-nl158-pca (self)                         384.86       445.01       829.87       0.4324          1.0522            1.0523         7.26
IVF-Binary-1024-nl223-np11-rf0-pca (query)               256.10        95.83       351.93       0.1972          1.2521            1.2451         7.32
IVF-Binary-1024-nl223-np14-rf0-pca (query)               256.10        96.16       352.25       0.1972          1.2521            1.2451         7.32
IVF-Binary-1024-nl223-np21-rf0-pca (query)               256.10       100.85       356.94       0.1972          1.2521            1.2451         7.32
IVF-Binary-1024-nl223-np11-rf10-pca (query)              256.10       148.23       404.32       0.4364          1.0509            1.0507         7.32
IVF-Binary-1024-nl223-np11-rf20-pca (query)              256.10       199.21       455.30       0.5588          1.0306            1.0281         7.32
IVF-Binary-1024-nl223-np14-rf10-pca (query)              256.10       150.31       406.40       0.4364          1.0509            1.0507         7.32
IVF-Binary-1024-nl223-np14-rf20-pca (query)              256.10       200.98       457.07       0.5588          1.0306            1.0281         7.32
IVF-Binary-1024-nl223-np21-rf10-pca (query)              256.10       154.82       410.92       0.4364          1.0509            1.0507         7.32
IVF-Binary-1024-nl223-np21-rf20-pca (query)              256.10       206.57       462.66       0.5588          1.0306            1.0281         7.32
IVF-Binary-1024-nl223-pca (self)                         256.10       422.21       678.30       0.4366          1.0511            1.0511         7.32
IVF-Binary-1024-nl316-np15-rf0-pca (query)               283.27       110.96       394.24       0.1991          1.2470            1.2400         7.41
IVF-Binary-1024-nl316-np17-rf0-pca (query)               283.27       114.61       397.89       0.1991          1.2470            1.2400         7.41
IVF-Binary-1024-nl316-np25-rf0-pca (query)               283.27       133.32       416.60       0.1991          1.2470            1.2400         7.41
IVF-Binary-1024-nl316-np15-rf10-pca (query)              283.27       179.90       463.17       0.4397          1.0502            1.0497         7.41
IVF-Binary-1024-nl316-np15-rf20-pca (query)              283.27       225.48       508.76       0.5626          1.0302            1.0277         7.41
IVF-Binary-1024-nl316-np17-rf10-pca (query)              283.27       177.57       460.85       0.4397          1.0502            1.0497         7.41
IVF-Binary-1024-nl316-np17-rf20-pca (query)              283.27       224.82       508.10       0.5626          1.0302            1.0277         7.41
IVF-Binary-1024-nl316-np25-rf10-pca (query)              283.27       182.72       466.00       0.4397          1.0502            1.0497         7.41
IVF-Binary-1024-nl316-np25-rf20-pca (query)              283.27       229.24       512.52       0.5626          1.0302            1.0277         7.41
IVF-Binary-1024-nl316-pca (self)                         283.27       525.71       808.99       0.4409          1.0502            1.0503         7.41
IVF-Binary-256-nl158-np7-rf0-sign (query)                278.50       125.54       404.04       0.1223          1.4849            1.4284         1.68
IVF-Binary-256-nl158-np12-rf0-sign (query)               278.50       127.88       406.38       0.1223          1.4848            1.4284         1.68
IVF-Binary-256-nl158-np17-rf0-sign (query)               278.50       129.20       407.70       0.1223          1.4848            1.4284         1.68
IVF-Binary-256-nl158-np7-rf10-sign (query)               278.50       158.24       436.74       0.3464          1.0943            1.0794         1.68
IVF-Binary-256-nl158-np7-rf20-sign (query)               278.50       278.22       556.72       0.4507          1.0584            1.0462         1.68
IVF-Binary-256-nl158-np12-rf10-sign (query)              278.50       159.66       438.16       0.3464          1.0943            1.0794         1.68
IVF-Binary-256-nl158-np12-rf20-sign (query)              278.50       286.87       565.37       0.4507          1.0584            1.0462         1.68
IVF-Binary-256-nl158-np17-rf10-sign (query)              278.50       162.53       441.03       0.3464          1.0943            1.0794         1.68
IVF-Binary-256-nl158-np17-rf20-sign (query)              278.50       283.35       561.85       0.4507          1.0584            1.0462         1.68
IVF-Binary-256-nl158-sign (self)                         278.50       416.09       694.59       0.3517          1.0890            1.0773         1.68
IVF-Binary-256-nl223-np11-rf0-sign (query)               146.56       127.66       274.22       0.1229          1.4837            1.4301         1.74
IVF-Binary-256-nl223-np14-rf0-sign (query)               146.56       133.59       280.15       0.1229          1.4837            1.4301         1.74
IVF-Binary-256-nl223-np21-rf0-sign (query)               146.56       130.51       277.07       0.1229          1.4837            1.4301         1.74
IVF-Binary-256-nl223-np11-rf10-sign (query)              146.56       159.96       306.52       0.3580          1.0888            1.0743         1.74
IVF-Binary-256-nl223-np11-rf20-sign (query)              146.56       279.57       426.13       0.4581          1.0560            1.0446         1.74
IVF-Binary-256-nl223-np14-rf10-sign (query)              146.56       166.82       313.38       0.3580          1.0888            1.0743         1.74
IVF-Binary-256-nl223-np14-rf20-sign (query)              146.56       303.51       450.07       0.4581          1.0560            1.0446         1.74
IVF-Binary-256-nl223-np21-rf10-sign (query)              146.56       165.81       312.37       0.3580          1.0888            1.0743         1.74
IVF-Binary-256-nl223-np21-rf20-sign (query)              146.56       285.84       432.40       0.4581          1.0560            1.0446         1.74
IVF-Binary-256-nl223-sign (self)                         146.56       425.75       572.31       0.3631          1.0837            1.0727         1.74
IVF-Binary-256-nl316-np15-rf0-sign (query)               178.08       129.31       307.38       0.1238          1.4746            1.4172         1.84
IVF-Binary-256-nl316-np17-rf0-sign (query)               178.08       129.57       307.65       0.1238          1.4746            1.4172         1.84
IVF-Binary-256-nl316-np25-rf0-sign (query)               178.08       131.65       309.72       0.1238          1.4746            1.4172         1.84
IVF-Binary-256-nl316-np15-rf10-sign (query)              178.08       163.11       341.19       0.3594          1.0870            1.0734         1.84
IVF-Binary-256-nl316-np15-rf20-sign (query)              178.08       293.02       471.09       0.4564          1.0564            1.0447         1.84
IVF-Binary-256-nl316-np17-rf10-sign (query)              178.08       163.18       341.25       0.3594          1.0870            1.0734         1.84
IVF-Binary-256-nl316-np17-rf20-sign (query)              178.08       292.34       470.42       0.4564          1.0564            1.0447         1.84
IVF-Binary-256-nl316-np25-rf10-sign (query)              178.08       165.48       343.56       0.3594          1.0870            1.0734         1.84
IVF-Binary-256-nl316-np25-rf20-sign (query)              178.08       287.19       465.27       0.4564          1.0564            1.0447         1.84
IVF-Binary-256-nl316-sign (self)                         178.08       435.60       613.68       0.3649          1.0824            1.0718         1.84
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
Benchmark: 50k samples, 512D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.84     1_324.65     1_392.50       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.84     4_598.97     4_666.81       1.0000          1.0000            1.0000        97.66
ExhaustiveBinary-256-random_no_rr (query)                127.13       262.52       389.65       0.1109          1.3512            1.3092         2.03
ExhaustiveBinary-256-random-rf10 (query)                 127.13       376.13       503.27       0.3143          1.0825            1.0613         2.03
ExhaustiveBinary-256-random-rf20 (query)                 127.13       513.06       640.20       0.4100          1.0523            1.0368         2.03
ExhaustiveBinary-256-random (self)                       127.13     1_175.68     1_302.82       0.3161          1.0784            1.0600         2.03
ExhaustiveBinary-256-pca_no_rr (query)                   223.78       263.53       487.32       0.1167          1.3480            1.2981         2.03
ExhaustiveBinary-256-pca-rf10 (query)                    223.78       376.70       600.48       0.3159          1.0791            1.0596         2.03
ExhaustiveBinary-256-pca-rf20 (query)                    223.78       508.53       732.32       0.4121          1.0505            1.0362         2.03
ExhaustiveBinary-256-pca (self)                          223.78     1_182.83     1_406.61       0.3171          1.0782            1.0588         2.03
ExhaustiveBinary-512-random_no_rr (query)                202.14       376.46       578.60       0.1528          1.2601            1.2299         4.05
ExhaustiveBinary-512-random-rf10 (query)                 202.14       504.72       706.86       0.3465          1.0565            1.0514         4.05
ExhaustiveBinary-512-random-rf20 (query)                 202.14       640.85       842.99       0.4452          1.0358            1.0312         4.05
ExhaustiveBinary-512-random (self)                       202.14     1_634.52     1_836.66       0.3476          1.0547            1.0512         4.05
ExhaustiveBinary-512-pca_no_rr (query)                   295.36       376.17       671.54       0.1558          1.2535            1.2254         4.05
ExhaustiveBinary-512-pca-rf10 (query)                    295.36       503.97       799.34       0.3512          1.0523            1.0507         4.05
ExhaustiveBinary-512-pca-rf20 (query)                    295.36       641.09       936.45       0.4484          1.0329            1.0309         4.05
ExhaustiveBinary-512-pca (self)                          295.36     1_630.16     1_925.52       0.3515          1.0522            1.0505         4.05
ExhaustiveBinary-1024-random_no_rr (query)               253.72       576.75       830.47       0.1816          1.2043            1.1936         8.11
ExhaustiveBinary-1024-random-rf10 (query)                253.72       707.93       961.65       0.3747          1.0447            1.0452         8.11
ExhaustiveBinary-1024-random-rf20 (query)                253.72       840.49     1_094.21       0.4789          1.0282            1.0270         8.11
ExhaustiveBinary-1024-random (self)                      253.72     2_327.96     2_581.69       0.3754          1.0447            1.0451         8.11
ExhaustiveBinary-1024-pca_no_rr (query)                  351.44       579.21       930.65       0.1832          1.2013            1.1905         8.11
ExhaustiveBinary-1024-pca-rf10 (query)                   351.44       709.60     1_061.04       0.3798          1.0434            1.0443         8.11
ExhaustiveBinary-1024-pca-rf20 (query)                   351.44       843.70     1_195.14       0.4867          1.0272            1.0261         8.11
ExhaustiveBinary-1024-pca (self)                         351.44     2_313.87     2_665.31       0.3787          1.0436            1.0444         8.11
ExhaustiveBinary-512-sign_no_rr (query)                   84.59       637.24       721.83       0.1518          1.2701            1.2528         3.05
ExhaustiveBinary-512-sign-rf10 (query)                    84.59       683.31       767.90       0.3399          1.0607            1.0535         3.05
ExhaustiveBinary-512-sign-rf20 (query)                    84.59     1_097.72     1_182.31       0.4406          1.0369            1.0319         3.05
ExhaustiveBinary-512-sign (self)                          84.59     2_209.42     2_294.01       0.3409          1.0595            1.0531         3.05
IVF-Binary-256-nl158-np7-rf0-random (query)              544.19        74.12       618.31       0.1199          1.3119            1.2736         2.34
IVF-Binary-256-nl158-np12-rf0-random (query)             544.19        75.27       619.46       0.1199          1.3119            1.2736         2.34
IVF-Binary-256-nl158-np17-rf0-random (query)             544.19        82.03       626.22       0.1199          1.3119            1.2736         2.34
IVF-Binary-256-nl158-np7-rf10-random (query)             544.19       149.59       693.78       0.3399          1.0674            1.0528         2.34
IVF-Binary-256-nl158-np7-rf20-random (query)             544.19       243.08       787.27       0.4414          1.0422            1.0315         2.34
IVF-Binary-256-nl158-np12-rf10-random (query)            544.19       148.06       692.25       0.3399          1.0674            1.0528         2.34
IVF-Binary-256-nl158-np12-rf20-random (query)            544.19       237.80       781.99       0.4414          1.0422            1.0315         2.34
IVF-Binary-256-nl158-np17-rf10-random (query)            544.19       150.26       694.45       0.3399          1.0674            1.0528         2.34
IVF-Binary-256-nl158-np17-rf20-random (query)            544.19       241.41       785.60       0.4414          1.0422            1.0315         2.34
IVF-Binary-256-nl158-random (self)                       544.19       292.21       836.40       0.3417          1.0637            1.0519         2.34
IVF-Binary-256-nl223-np11-rf0-random (query)             307.35        71.45       378.80       0.1327          1.2745            1.2362         2.46
IVF-Binary-256-nl223-np14-rf0-random (query)             307.35        75.25       382.59       0.1327          1.2745            1.2362         2.46
IVF-Binary-256-nl223-np21-rf0-random (query)             307.35        75.70       383.05       0.1327          1.2745            1.2362         2.46
IVF-Binary-256-nl223-np11-rf10-random (query)            307.35       154.47       461.82       0.3705          1.0551            1.0451         2.46
IVF-Binary-256-nl223-np11-rf20-random (query)            307.35       248.07       555.41       0.4727          1.0355            1.0273         2.46
IVF-Binary-256-nl223-np14-rf10-random (query)            307.35       159.05       466.40       0.3705          1.0551            1.0451         2.46
IVF-Binary-256-nl223-np14-rf20-random (query)            307.35       251.81       559.16       0.4727          1.0355            1.0273         2.46
IVF-Binary-256-nl223-np21-rf10-random (query)            307.35       168.12       475.46       0.3705          1.0551            1.0451         2.46
IVF-Binary-256-nl223-np21-rf20-random (query)            307.35       253.65       560.99       0.4727          1.0355            1.0273         2.46
IVF-Binary-256-nl223-random (self)                       307.35       312.17       619.51       0.3719          1.0512            1.0446         2.46
IVF-Binary-256-nl316-np15-rf0-random (query)             356.86        76.73       433.58       0.1423          1.2543            1.2154         2.65
IVF-Binary-256-nl316-np17-rf0-random (query)             356.86        78.43       435.29       0.1423          1.2543            1.2154         2.65
IVF-Binary-256-nl316-np25-rf0-random (query)             356.86        83.97       440.83       0.1423          1.2543            1.2154         2.65
IVF-Binary-256-nl316-np15-rf10-random (query)            356.86       161.24       518.09       0.3810          1.0511            1.0426         2.65
IVF-Binary-256-nl316-np15-rf20-random (query)            356.86       246.78       603.64       0.4794          1.0335            1.0265         2.65
IVF-Binary-256-nl316-np17-rf10-random (query)            356.86       159.31       516.16       0.3810          1.0511            1.0426         2.65
IVF-Binary-256-nl316-np17-rf20-random (query)            356.86       258.53       615.39       0.4794          1.0335            1.0265         2.65
IVF-Binary-256-nl316-np25-rf10-random (query)            356.86       162.58       519.44       0.3810          1.0511            1.0426         2.65
IVF-Binary-256-nl316-np25-rf20-random (query)            356.86       251.19       608.05       0.4794          1.0335            1.0265         2.65
IVF-Binary-256-nl316-random (self)                       356.86       329.31       686.17       0.3830          1.0473            1.0420         2.65
IVF-Binary-256-nl158-np7-rf0-pca (query)                 638.43        65.51       703.94       0.1253          1.3102            1.2666         2.34
IVF-Binary-256-nl158-np12-rf0-pca (query)                638.43        66.93       705.36       0.1253          1.3102            1.2666         2.34
IVF-Binary-256-nl158-np17-rf0-pca (query)                638.43        68.53       706.96       0.1253          1.3102            1.2666         2.34
IVF-Binary-256-nl158-np7-rf10-pca (query)                638.43       150.00       788.43       0.3383          1.0670            1.0526         2.34
IVF-Binary-256-nl158-np7-rf20-pca (query)                638.43       237.04       875.47       0.4426          1.0411            1.0312         2.34
IVF-Binary-256-nl158-np12-rf10-pca (query)               638.43       150.42       788.85       0.3383          1.0670            1.0526         2.34
IVF-Binary-256-nl158-np12-rf20-pca (query)               638.43       238.82       877.25       0.4426          1.0411            1.0312         2.34
IVF-Binary-256-nl158-np17-rf10-pca (query)               638.43       150.75       789.18       0.3383          1.0670            1.0526         2.34
IVF-Binary-256-nl158-np17-rf20-pca (query)               638.43       238.71       877.14       0.4426          1.0411            1.0312         2.34
IVF-Binary-256-nl158-pca (self)                          638.43       294.17       932.59       0.3398          1.0657            1.0521         2.34
IVF-Binary-256-nl223-np11-rf0-pca (query)                405.87        71.82       477.69       0.1369          1.2750            1.2317         2.46
IVF-Binary-256-nl223-np14-rf0-pca (query)                405.87        73.21       479.08       0.1369          1.2750            1.2317         2.46
IVF-Binary-256-nl223-np21-rf0-pca (query)                405.87        78.24       484.11       0.1369          1.2750            1.2317         2.46
IVF-Binary-256-nl223-np11-rf10-pca (query)               405.87       155.60       561.47       0.3675          1.0532            1.0453         2.46
IVF-Binary-256-nl223-np11-rf20-pca (query)               405.87       248.91       654.78       0.4689          1.0345            1.0279         2.46
IVF-Binary-256-nl223-np14-rf10-pca (query)               405.87       154.58       560.45       0.3675          1.0532            1.0453         2.46
IVF-Binary-256-nl223-np14-rf20-pca (query)               405.87       248.00       653.87       0.4689          1.0345            1.0279         2.46
IVF-Binary-256-nl223-np21-rf10-pca (query)               405.87       156.70       562.56       0.3675          1.0532            1.0453         2.46
IVF-Binary-256-nl223-np21-rf20-pca (query)               405.87       250.97       656.84       0.4689          1.0345            1.0279         2.46
IVF-Binary-256-nl223-pca (self)                          405.87       311.59       717.46       0.3695          1.0523            1.0446         2.46
IVF-Binary-256-nl316-np15-rf0-pca (query)                451.38        77.00       528.38       0.1441          1.2600            1.2139         2.65
IVF-Binary-256-nl316-np17-rf0-pca (query)                451.38        76.68       528.05       0.1441          1.2600            1.2139         2.65
IVF-Binary-256-nl316-np25-rf0-pca (query)                451.38        80.13       531.51       0.1441          1.2600            1.2139         2.65
IVF-Binary-256-nl316-np15-rf10-pca (query)               451.38       161.19       612.56       0.3777          1.0505            1.0427         2.65
IVF-Binary-256-nl316-np15-rf20-pca (query)               451.38       250.80       702.17       0.4765          1.0335            1.0268         2.65
IVF-Binary-256-nl316-np17-rf10-pca (query)               451.38       158.93       610.31       0.3777          1.0505            1.0427         2.65
IVF-Binary-256-nl316-np17-rf20-pca (query)               451.38       249.98       701.36       0.4765          1.0335            1.0268         2.65
IVF-Binary-256-nl316-np25-rf10-pca (query)               451.38       162.57       613.94       0.3777          1.0505            1.0427         2.65
IVF-Binary-256-nl316-np25-rf20-pca (query)               451.38       254.11       705.49       0.4765          1.0335            1.0268         2.65
IVF-Binary-256-nl316-pca (self)                          451.38       333.73       785.11       0.3797          1.0486            1.0422         2.65
IVF-Binary-512-nl158-np7-rf0-random (query)              622.89        90.55       713.44       0.1582          1.2397            1.2134         4.36
IVF-Binary-512-nl158-np12-rf0-random (query)             622.89        94.79       717.68       0.1582          1.2397            1.2134         4.36
IVF-Binary-512-nl158-np17-rf0-random (query)             622.89        96.97       719.85       0.1582          1.2397            1.2134         4.36
IVF-Binary-512-nl158-np7-rf10-random (query)             622.89       178.44       801.32       0.3599          1.0510            1.0474         4.36
IVF-Binary-512-nl158-np7-rf20-random (query)             622.89       266.34       889.22       0.4606          1.0326            1.0289         4.36
IVF-Binary-512-nl158-np12-rf10-random (query)            622.89       179.03       801.92       0.3599          1.0510            1.0474         4.36
IVF-Binary-512-nl158-np12-rf20-random (query)            622.89       268.40       891.28       0.4606          1.0326            1.0289         4.36
IVF-Binary-512-nl158-np17-rf10-random (query)            622.89       182.67       805.55       0.3599          1.0510            1.0474         4.36
IVF-Binary-512-nl158-np17-rf20-random (query)            622.89       271.71       894.59       0.4606          1.0326            1.0289         4.36
IVF-Binary-512-nl158-random (self)                       622.89       420.01     1_042.90       0.3606          1.0497            1.0475         4.36
IVF-Binary-512-nl223-np11-rf0-random (query)             389.97        96.98       486.94       0.1639          1.2226            1.1963         4.49
IVF-Binary-512-nl223-np14-rf0-random (query)             389.97        98.61       488.57       0.1639          1.2226            1.1963         4.49
IVF-Binary-512-nl223-np21-rf0-random (query)             389.97       105.21       495.18       0.1639          1.2226            1.1963         4.49
IVF-Binary-512-nl223-np11-rf10-random (query)            389.97       184.81       574.78       0.3712          1.0477            1.0447         4.49
IVF-Binary-512-nl223-np11-rf20-random (query)            389.97       273.68       663.64       0.4708          1.0311            1.0276         4.49
IVF-Binary-512-nl223-np14-rf10-random (query)            389.97       185.68       575.64       0.3712          1.0477            1.0447         4.49
IVF-Binary-512-nl223-np14-rf20-random (query)            389.97       273.74       663.71       0.4708          1.0311            1.0276         4.49
IVF-Binary-512-nl223-np21-rf10-random (query)            389.97       187.88       577.84       0.3712          1.0477            1.0447         4.49
IVF-Binary-512-nl223-np21-rf20-random (query)            389.97       277.19       667.15       0.4708          1.0311            1.0276         4.49
IVF-Binary-512-nl223-random (self)                       389.97       432.57       822.54       0.3718          1.0466            1.0447         4.49
IVF-Binary-512-nl316-np15-rf0-random (query)             431.13       103.49       534.62       0.1670          1.2153            1.1895         4.67
IVF-Binary-512-nl316-np17-rf0-random (query)             431.13       103.94       535.07       0.1670          1.2153            1.1895         4.67
IVF-Binary-512-nl316-np25-rf0-random (query)             431.13       107.37       538.51       0.1670          1.2153            1.1895         4.67
IVF-Binary-512-nl316-np15-rf10-random (query)            431.13       190.16       621.30       0.3745          1.0468            1.0440         4.67
IVF-Binary-512-nl316-np15-rf20-random (query)            431.13       278.08       709.21       0.4729          1.0307            1.0274         4.67
IVF-Binary-512-nl316-np17-rf10-random (query)            431.13       188.96       620.09       0.3745          1.0468            1.0440         4.67
IVF-Binary-512-nl316-np17-rf20-random (query)            431.13       280.56       711.69       0.4729          1.0307            1.0274         4.67
IVF-Binary-512-nl316-np25-rf10-random (query)            431.13       192.25       623.38       0.3745          1.0468            1.0440         4.67
IVF-Binary-512-nl316-np25-rf20-random (query)            431.13       285.65       716.78       0.4729          1.0307            1.0274         4.67
IVF-Binary-512-nl316-random (self)                       431.13       457.88       889.02       0.3752          1.0456            1.0439         4.67
IVF-Binary-512-nl158-np7-rf0-pca (query)                 713.30        90.23       803.54       0.1606          1.2358            1.2091         4.36
IVF-Binary-512-nl158-np12-rf0-pca (query)                713.30        93.84       807.15       0.1606          1.2358            1.2091         4.36
IVF-Binary-512-nl158-np17-rf0-pca (query)                713.30        97.05       810.35       0.1606          1.2358            1.2091         4.36
IVF-Binary-512-nl158-np7-rf10-pca (query)                713.30       181.92       895.23       0.3620          1.0485            1.0474         4.36
IVF-Binary-512-nl158-np7-rf20-pca (query)                713.30       265.34       978.64       0.4632          1.0306            1.0286         4.36
IVF-Binary-512-nl158-np12-rf10-pca (query)               713.30       179.93       893.23       0.3620          1.0485            1.0474         4.36
IVF-Binary-512-nl158-np12-rf20-pca (query)               713.30       272.42       985.72       0.4632          1.0306            1.0286         4.36
IVF-Binary-512-nl158-np17-rf10-pca (query)               713.30       182.06       895.36       0.3620          1.0485            1.0474         4.36
IVF-Binary-512-nl158-np17-rf20-pca (query)               713.30       274.08       987.38       0.4632          1.0306            1.0286         4.36
IVF-Binary-512-nl158-pca (self)                          713.30       419.77     1_133.08       0.3625          1.0483            1.0472         4.36
IVF-Binary-512-nl223-np11-rf0-pca (query)                475.75        96.78       572.53       0.1675          1.2167            1.1920         4.49
IVF-Binary-512-nl223-np14-rf0-pca (query)                475.75       100.33       576.08       0.1675          1.2167            1.1920         4.49
IVF-Binary-512-nl223-np21-rf0-pca (query)                475.75       102.25       577.99       0.1675          1.2167            1.1920         4.49
IVF-Binary-512-nl223-np11-rf10-pca (query)               475.75       194.79       670.53       0.3732          1.0455            1.0447         4.49
IVF-Binary-512-nl223-np11-rf20-pca (query)               475.75       277.71       753.45       0.4741          1.0292            1.0272         4.49
IVF-Binary-512-nl223-np14-rf10-pca (query)               475.75       184.99       660.73       0.3732          1.0455            1.0447         4.49
IVF-Binary-512-nl223-np14-rf20-pca (query)               475.75       275.25       750.99       0.4741          1.0292            1.0272         4.49
IVF-Binary-512-nl223-np21-rf10-pca (query)               475.75       187.01       662.75       0.3732          1.0455            1.0447         4.49
IVF-Binary-512-nl223-np21-rf20-pca (query)               475.75       278.87       754.61       0.4741          1.0292            1.0272         4.49
IVF-Binary-512-nl223-pca (self)                          475.75       436.61       912.36       0.3737          1.0457            1.0445         4.49
IVF-Binary-512-nl316-np15-rf0-pca (query)                521.79       103.18       624.97       0.1704          1.2102            1.1853         4.67
IVF-Binary-512-nl316-np17-rf0-pca (query)                521.79       103.47       625.26       0.1704          1.2102            1.1853         4.67
IVF-Binary-512-nl316-np25-rf0-pca (query)                521.79       106.98       628.77       0.1704          1.2102            1.1853         4.67
IVF-Binary-512-nl316-np15-rf10-pca (query)               521.79       192.20       713.99       0.3768          1.0447            1.0438         4.67
IVF-Binary-512-nl316-np15-rf20-pca (query)               521.79       279.71       801.51       0.4766          1.0288            1.0269         4.67
IVF-Binary-512-nl316-np17-rf10-pca (query)               521.79       189.67       711.46       0.3768          1.0447            1.0438         4.67
IVF-Binary-512-nl316-np17-rf20-pca (query)               521.79       279.74       801.53       0.4766          1.0288            1.0269         4.67
IVF-Binary-512-nl316-np25-rf10-pca (query)               521.79       192.59       714.38       0.3768          1.0447            1.0438         4.67
IVF-Binary-512-nl316-np25-rf20-pca (query)               521.79       288.82       810.61       0.4766          1.0288            1.0269         4.67
IVF-Binary-512-nl316-pca (self)                          521.79       457.67       979.46       0.3771          1.0448            1.0438         4.67
IVF-Binary-1024-nl158-np7-rf0-random (query)             669.98       142.65       812.63       0.1838          1.1958            1.1863         8.42
IVF-Binary-1024-nl158-np12-rf0-random (query)            669.98       146.10       816.08       0.1838          1.1958            1.1863         8.42
IVF-Binary-1024-nl158-np17-rf0-random (query)            669.98       151.04       821.02       0.1838          1.1958            1.1863         8.42
IVF-Binary-1024-nl158-np7-rf10-random (query)            669.98       230.03       900.01       0.3813          1.0430            1.0434         8.42
IVF-Binary-1024-nl158-np7-rf20-random (query)            669.98       325.23       995.21       0.4879          1.0270            1.0258         8.42
IVF-Binary-1024-nl158-np12-rf10-random (query)           669.98       235.52       905.50       0.3813          1.0430            1.0434         8.42
IVF-Binary-1024-nl158-np12-rf20-random (query)           669.98       330.12     1_000.10       0.4879          1.0270            1.0258         8.42
IVF-Binary-1024-nl158-np17-rf10-random (query)           669.98       240.22       910.20       0.3813          1.0430            1.0434         8.42
IVF-Binary-1024-nl158-np17-rf20-random (query)           669.98       338.90     1_008.89       0.4879          1.0270            1.0258         8.42
IVF-Binary-1024-nl158-random (self)                      669.98       635.09     1_305.08       0.3825          1.0429            1.0433         8.42
IVF-Binary-1024-nl223-np11-rf0-random (query)            434.83       150.18       585.01       0.1863          1.1878            1.1788         8.54
IVF-Binary-1024-nl223-np14-rf0-random (query)            434.83       151.64       586.47       0.1863          1.1878            1.1788         8.54
IVF-Binary-1024-nl223-np21-rf0-random (query)            434.83       156.71       591.54       0.1863          1.1878            1.1788         8.54
IVF-Binary-1024-nl223-np11-rf10-random (query)           434.83       247.55       682.38       0.3872          1.0418            1.0421         8.54
IVF-Binary-1024-nl223-np11-rf20-random (query)           434.83       333.67       768.50       0.4937          1.0264            1.0251         8.54
IVF-Binary-1024-nl223-np14-rf10-random (query)           434.83       239.77       674.59       0.3872          1.0418            1.0421         8.54
IVF-Binary-1024-nl223-np14-rf20-random (query)           434.83       339.16       773.98       0.4937          1.0264            1.0251         8.54
IVF-Binary-1024-nl223-np21-rf10-random (query)           434.83       245.95       680.78       0.3872          1.0418            1.0421         8.54
IVF-Binary-1024-nl223-np21-rf20-random (query)           434.83       341.44       776.27       0.4937          1.0264            1.0251         8.54
IVF-Binary-1024-nl223-random (self)                      434.83       644.67     1_079.50       0.3883          1.0417            1.0420         8.54
IVF-Binary-1024-nl316-np15-rf0-random (query)            483.04       166.27       649.31       0.1869          1.1852            1.1759         8.72
IVF-Binary-1024-nl316-np17-rf0-random (query)            483.04       157.93       640.97       0.1869          1.1852            1.1759         8.72
IVF-Binary-1024-nl316-np25-rf0-random (query)            483.04       163.60       646.64       0.1869          1.1852            1.1759         8.72
IVF-Binary-1024-nl316-np15-rf10-random (query)           483.04       250.58       733.63       0.3887          1.0414            1.0418         8.72
IVF-Binary-1024-nl316-np15-rf20-random (query)           483.04       343.30       826.34       0.4942          1.0263            1.0248         8.72
IVF-Binary-1024-nl316-np17-rf10-random (query)           483.04       246.47       729.51       0.3887          1.0414            1.0418         8.72
IVF-Binary-1024-nl316-np17-rf20-random (query)           483.04       344.31       827.35       0.4942          1.0263            1.0248         8.72
IVF-Binary-1024-nl316-np25-rf10-random (query)           483.04       252.40       735.44       0.3887          1.0414            1.0418         8.72
IVF-Binary-1024-nl316-np25-rf20-random (query)           483.04       346.86       829.91       0.4942          1.0263            1.0248         8.72
IVF-Binary-1024-nl316-random (self)                      483.04       671.27     1_154.31       0.3898          1.0413            1.0417         8.72
IVF-Binary-1024-nl158-np7-rf0-pca (query)                778.02       143.25       921.27       0.1851          1.1942            1.1842         8.42
IVF-Binary-1024-nl158-np12-rf0-pca (query)               778.02       155.89       933.91       0.1851          1.1942            1.1842         8.42
IVF-Binary-1024-nl158-np17-rf0-pca (query)               778.02       150.73       928.75       0.1851          1.1942            1.1842         8.42
IVF-Binary-1024-nl158-np7-rf10-pca (query)               778.02       230.92     1_008.94       0.3865          1.0420            1.0426         8.42
IVF-Binary-1024-nl158-np7-rf20-pca (query)               778.02       320.29     1_098.31       0.4942          1.0262            1.0251         8.42
IVF-Binary-1024-nl158-np12-rf10-pca (query)              778.02       234.63     1_012.65       0.3865          1.0420            1.0426         8.42
IVF-Binary-1024-nl158-np12-rf20-pca (query)              778.02       327.88     1_105.90       0.4942          1.0262            1.0251         8.42
IVF-Binary-1024-nl158-np17-rf10-pca (query)              778.02       240.29     1_018.31       0.3865          1.0420            1.0426         8.42
IVF-Binary-1024-nl158-np17-rf20-pca (query)              778.02       335.46     1_113.48       0.4942          1.0262            1.0251         8.42
IVF-Binary-1024-nl158-pca (self)                         778.02       639.54     1_417.57       0.3851          1.0421            1.0428         8.42
IVF-Binary-1024-nl223-np11-rf0-pca (query)               533.79       151.41       685.20       0.1873          1.1862            1.1771         8.54
IVF-Binary-1024-nl223-np14-rf0-pca (query)               533.79       158.32       692.10       0.1873          1.1862            1.1771         8.54
IVF-Binary-1024-nl223-np21-rf0-pca (query)               533.79       157.00       690.79       0.1873          1.1862            1.1771         8.54
IVF-Binary-1024-nl223-np11-rf10-pca (query)              533.79       237.91       771.70       0.3923          1.0406            1.0413         8.54
IVF-Binary-1024-nl223-np11-rf20-pca (query)              533.79       330.68       864.47       0.5008          1.0254            1.0245         8.54
IVF-Binary-1024-nl223-np14-rf10-pca (query)              533.79       240.72       774.51       0.3923          1.0406            1.0413         8.54
IVF-Binary-1024-nl223-np14-rf20-pca (query)              533.79       339.67       873.46       0.5008          1.0254            1.0245         8.54
IVF-Binary-1024-nl223-np21-rf10-pca (query)              533.79       250.82       784.60       0.3923          1.0406            1.0413         8.54
IVF-Binary-1024-nl223-np21-rf20-pca (query)              533.79       340.54       874.33       0.5008          1.0254            1.0245         8.54
IVF-Binary-1024-nl223-pca (self)                         533.79       654.27     1_188.06       0.3913          1.0407            1.0414         8.54
IVF-Binary-1024-nl316-np15-rf0-pca (query)               591.83       163.97       755.80       0.1884          1.1834            1.1743         8.72
IVF-Binary-1024-nl316-np17-rf0-pca (query)               591.83       162.41       754.24       0.1884          1.1834            1.1743         8.72
IVF-Binary-1024-nl316-np25-rf0-pca (query)               591.83       166.75       758.58       0.1884          1.1834            1.1743         8.72
IVF-Binary-1024-nl316-np15-rf10-pca (query)              591.83       250.05       841.87       0.3933          1.0404            1.0410         8.72
IVF-Binary-1024-nl316-np15-rf20-pca (query)              591.83       343.40       935.23       0.5013          1.0254            1.0244         8.72
IVF-Binary-1024-nl316-np17-rf10-pca (query)              591.83       266.79       858.62       0.3933          1.0404            1.0410         8.72
IVF-Binary-1024-nl316-np17-rf20-pca (query)              591.83       342.56       934.39       0.5013          1.0254            1.0244         8.72
IVF-Binary-1024-nl316-np25-rf10-pca (query)              591.83       253.10       844.93       0.3933          1.0404            1.0410         8.72
IVF-Binary-1024-nl316-np25-rf20-pca (query)              591.83       366.08       957.91       0.5013          1.0254            1.0244         8.72
IVF-Binary-1024-nl316-pca (self)                         591.83       681.52     1_273.34       0.3927          1.0405            1.0411         8.72
IVF-Binary-512-nl158-np7-rf0-sign (query)                509.17       249.45       758.62       0.1524          1.2655            1.2493         3.36
IVF-Binary-512-nl158-np12-rf0-sign (query)               509.17       259.13       768.30       0.1524          1.2655            1.2493         3.36
IVF-Binary-512-nl158-np17-rf0-sign (query)               509.17       256.61       765.78       0.1524          1.2655            1.2493         3.36
IVF-Binary-512-nl158-np7-rf10-sign (query)               509.17       310.06       819.23       0.3464          1.0573            1.0510         3.36
IVF-Binary-512-nl158-np7-rf20-sign (query)               509.17       551.54     1_060.71       0.4453          1.0358            1.0312         3.36
IVF-Binary-512-nl158-np12-rf10-sign (query)              509.17       317.26       826.43       0.3464          1.0573            1.0510         3.36
IVF-Binary-512-nl158-np12-rf20-sign (query)              509.17       557.29     1_066.46       0.4453          1.0358            1.0312         3.36
IVF-Binary-512-nl158-np17-rf10-sign (query)              509.17       316.46       825.63       0.3464          1.0573            1.0510         3.36
IVF-Binary-512-nl158-np17-rf20-sign (query)              509.17       565.18     1_074.35       0.4453          1.0358            1.0312         3.36
IVF-Binary-512-nl158-sign (self)                         509.17       851.88     1_361.05       0.3479          1.0562            1.0508         3.36
IVF-Binary-512-nl223-np11-rf0-sign (query)               264.62       255.03       519.66       0.1523          1.2671            1.2491         3.49
IVF-Binary-512-nl223-np14-rf0-sign (query)               264.62       256.12       520.74       0.1523          1.2671            1.2491         3.49
IVF-Binary-512-nl223-np21-rf0-sign (query)               264.62       259.89       524.52       0.1523          1.2671            1.2491         3.49
IVF-Binary-512-nl223-np11-rf10-sign (query)              264.62       316.50       581.12       0.3518          1.0555            1.0499         3.49
IVF-Binary-512-nl223-np11-rf20-sign (query)              264.62       565.59       830.21       0.4484          1.0349            1.0307         3.49
IVF-Binary-512-nl223-np14-rf10-sign (query)              264.62       317.70       582.33       0.3518          1.0555            1.0499         3.49
IVF-Binary-512-nl223-np14-rf20-sign (query)              264.62       559.47       824.10       0.4484          1.0349            1.0307         3.49
IVF-Binary-512-nl223-np21-rf10-sign (query)              264.62       321.25       585.87       0.3518          1.0555            1.0499         3.49
IVF-Binary-512-nl223-np21-rf20-sign (query)              264.62       570.18       834.81       0.4484          1.0349            1.0307         3.49
IVF-Binary-512-nl223-sign (self)                         264.62       859.41     1_124.04       0.3526          1.0544            1.0494         3.49
IVF-Binary-512-nl316-np15-rf0-sign (query)               316.46       259.13       575.59       0.1527          1.2740            1.2488         3.67
IVF-Binary-512-nl316-np17-rf0-sign (query)               316.46       259.56       576.02       0.1527          1.2740            1.2488         3.67
IVF-Binary-512-nl316-np25-rf0-sign (query)               316.46       263.69       580.15       0.1527          1.2740            1.2488         3.67
IVF-Binary-512-nl316-np15-rf10-sign (query)              316.46       329.06       645.52       0.3528          1.0553            1.0495         3.67
IVF-Binary-512-nl316-np15-rf20-sign (query)              316.46       562.26       878.72       0.4490          1.0348            1.0306         3.67
IVF-Binary-512-nl316-np17-rf10-sign (query)              316.46       325.94       642.40       0.3528          1.0553            1.0495         3.67
IVF-Binary-512-nl316-np17-rf20-sign (query)              316.46       566.06       882.52       0.4490          1.0348            1.0306         3.67
IVF-Binary-512-nl316-np25-rf10-sign (query)              316.46       324.61       641.07       0.3528          1.0553            1.0495         3.67
IVF-Binary-512-nl316-np25-rf20-sign (query)              316.46       571.96       888.42       0.4490          1.0348            1.0306         3.67
IVF-Binary-512-nl316-sign (self)                         316.46       881.02     1_197.48       0.3536          1.0540            1.0493         3.67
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
Benchmark: 50k samples, 768D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.65     1_915.03     2_014.68       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.65     6_493.72     6_593.37       1.0000          1.0000            1.0000       146.48
ExhaustiveBinary-256-random_no_rr (query)                185.30       279.94       465.25       0.1140          1.2809            1.2433         2.28
ExhaustiveBinary-256-random-rf10 (query)                 185.30       414.13       599.43       0.3148          1.0656            1.0476         2.28
ExhaustiveBinary-256-random-rf20 (query)                 185.30       557.84       743.15       0.4075          1.0420            1.0293         2.28
ExhaustiveBinary-256-random (self)                       185.30     1_299.51     1_484.81       0.3168          1.0618            1.0471         2.28
ExhaustiveBinary-256-pca_no_rr (query)                   391.74       278.29       670.03       0.1054          1.3026            1.2617         2.28
ExhaustiveBinary-256-pca-rf10 (query)                    391.74       412.21       803.95       0.3012          1.0735            1.0517         2.28
ExhaustiveBinary-256-pca-rf20 (query)                    391.74       547.07       938.81       0.3931          1.0471            1.0315         2.28
ExhaustiveBinary-256-pca (self)                          391.74     1_277.17     1_668.91       0.3048          1.0710            1.0504         2.28
ExhaustiveBinary-512-random_no_rr (query)                295.10       414.77       709.87       0.1506          1.2094            1.1809         4.55
ExhaustiveBinary-512-random-rf10 (query)                 295.10       561.93       857.03       0.3395          1.0453            1.0426         4.55
ExhaustiveBinary-512-random-rf20 (query)                 295.10       706.96     1_002.06       0.4326          1.0293            1.0264         4.55
ExhaustiveBinary-512-random (self)                       295.10     1_784.74     2_079.83       0.3401          1.0435            1.0423         4.55
ExhaustiveBinary-512-pca_no_rr (query)                   496.60       415.45       912.06       0.1459          1.2162            1.1914         4.55
ExhaustiveBinary-512-pca-rf10 (query)                    496.60       558.34     1_054.94       0.3341          1.0468            1.0435         4.55
ExhaustiveBinary-512-pca-rf20 (query)                    496.60       708.01     1_204.61       0.4278          1.0295            1.0269         4.55
ExhaustiveBinary-512-pca (self)                          496.60     1_789.68     2_286.28       0.3355          1.0454            1.0433         4.55
ExhaustiveBinary-1024-random_no_rr (query)               495.91       632.66     1_128.57       0.1761          1.1673            1.1571         9.11
ExhaustiveBinary-1024-random-rf10 (query)                495.91       779.96     1_275.87       0.3603          1.0383            1.0383         9.11
ExhaustiveBinary-1024-random-rf20 (query)                495.91       954.56     1_450.47       0.4618          1.0244            1.0230         9.11
ExhaustiveBinary-1024-random (self)                      495.91     2_543.44     3_039.35       0.3602          1.0377            1.0383         9.11
ExhaustiveBinary-1024-pca_no_rr (query)                  700.16       622.92     1_323.08       0.1756          1.1686            1.1586         9.11
ExhaustiveBinary-1024-pca-rf10 (query)                   700.16       789.58     1_489.74       0.3594          1.0382            1.0385         9.11
ExhaustiveBinary-1024-pca-rf20 (query)                   700.16       951.86     1_652.03       0.4576          1.0246            1.0237         9.11
ExhaustiveBinary-1024-pca (self)                         700.16     2_574.43     3_274.60       0.3584          1.0383            1.0389         9.11
ExhaustiveBinary-768-sign_no_rr (query)                  128.06       806.53       934.59       0.1691          1.1871            1.1718         4.58
ExhaustiveBinary-768-sign-rf10 (query)                   128.06       880.21     1_008.27       0.3431          1.0433            1.0415         4.58
ExhaustiveBinary-768-sign-rf20 (query)                   128.06     1_346.58     1_474.64       0.4437          1.0266            1.0250         4.58
ExhaustiveBinary-768-sign (self)                         128.06     2_852.25     2_980.31       0.3438          1.0424            1.0413         4.58
IVF-Binary-256-nl158-np7-rf0-random (query)              780.56        96.04       876.60       0.1221          1.2535            1.2184         2.74
IVF-Binary-256-nl158-np12-rf0-random (query)             780.56        98.80       879.36       0.1221          1.2535            1.2184         2.74
IVF-Binary-256-nl158-np17-rf0-random (query)             780.56        98.00       878.55       0.1221          1.2535            1.2184         2.74
IVF-Binary-256-nl158-np7-rf10-random (query)             780.56       194.22       974.78       0.3325          1.0564            1.0429         2.74
IVF-Binary-256-nl158-np7-rf20-random (query)             780.56       301.33     1_081.88       0.4298          1.0361            1.0261         2.74
IVF-Binary-256-nl158-np12-rf10-random (query)            780.56       193.24       973.79       0.3325          1.0564            1.0429         2.74
IVF-Binary-256-nl158-np12-rf20-random (query)            780.56       305.29     1_085.84       0.4298          1.0361            1.0261         2.74
IVF-Binary-256-nl158-np17-rf10-random (query)            780.56       196.24       976.79       0.3325          1.0564            1.0429         2.74
IVF-Binary-256-nl158-np17-rf20-random (query)            780.56       306.03     1_086.58       0.4298          1.0361            1.0261         2.74
IVF-Binary-256-nl158-random (self)                       780.56       389.59     1_170.14       0.3344          1.0534            1.0425         2.74
IVF-Binary-256-nl223-np11-rf0-random (query)             437.82        98.89       536.70       0.1302          1.2329            1.1991         2.93
IVF-Binary-256-nl223-np14-rf0-random (query)             437.82        97.58       535.40       0.1302          1.2329            1.1991         2.93
IVF-Binary-256-nl223-np21-rf0-random (query)             437.82        99.08       536.90       0.1302          1.2329            1.1991         2.93
IVF-Binary-256-nl223-np11-rf10-random (query)            437.82       197.27       635.09       0.3508          1.0493            1.0391         2.93
IVF-Binary-256-nl223-np11-rf20-random (query)            437.82       311.98       749.80       0.4513          1.0316            1.0237         2.93
IVF-Binary-256-nl223-np14-rf10-random (query)            437.82       205.84       643.66       0.3508          1.0493            1.0391         2.93
IVF-Binary-256-nl223-np14-rf20-random (query)            437.82       310.19       748.01       0.4513          1.0316            1.0237         2.93
IVF-Binary-256-nl223-np21-rf10-random (query)            437.82       206.33       644.15       0.3508          1.0493            1.0391         2.93
IVF-Binary-256-nl223-np21-rf20-random (query)            437.82       316.52       754.34       0.4513          1.0316            1.0237         2.93
IVF-Binary-256-nl223-random (self)                       437.82       411.49       849.31       0.3526          1.0462            1.0387         2.93
IVF-Binary-256-nl316-np15-rf0-random (query)             510.49       101.10       611.60       0.1390          1.2157            1.1768         3.21
IVF-Binary-256-nl316-np17-rf0-random (query)             510.49       101.64       612.13       0.1390          1.2157            1.1768         3.21
IVF-Binary-256-nl316-np25-rf0-random (query)             510.49       104.23       614.73       0.1390          1.2157            1.1768         3.21
IVF-Binary-256-nl316-np15-rf10-random (query)            510.49       209.28       719.78       0.3634          1.0448            1.0364         3.21
IVF-Binary-256-nl316-np15-rf20-random (query)            510.49       318.07       828.56       0.4635          1.0295            1.0225         3.21
IVF-Binary-256-nl316-np17-rf10-random (query)            510.49       207.69       718.18       0.3634          1.0448            1.0364         3.21
IVF-Binary-256-nl316-np17-rf20-random (query)            510.49       318.88       829.38       0.4635          1.0295            1.0225         3.21
IVF-Binary-256-nl316-np25-rf10-random (query)            510.49       207.85       718.35       0.3634          1.0448            1.0364         3.21
IVF-Binary-256-nl316-np25-rf20-random (query)            510.49       321.84       832.34       0.4635          1.0295            1.0225         3.21
IVF-Binary-256-nl316-random (self)                       510.49       452.96       963.46       0.3652          1.0415            1.0361         3.21
IVF-Binary-256-nl158-np7-rf0-pca (query)                 981.33        87.46     1_068.79       0.1142          1.2693            1.2315         2.74
IVF-Binary-256-nl158-np12-rf0-pca (query)                981.33        86.04     1_067.37       0.1142          1.2693            1.2315         2.74
IVF-Binary-256-nl158-np17-rf0-pca (query)                981.33        89.43     1_070.76       0.1142          1.2693            1.2315         2.74
IVF-Binary-256-nl158-np7-rf10-pca (query)                981.33       188.73     1_170.06       0.3261          1.0601            1.0450         2.74
IVF-Binary-256-nl158-np7-rf20-pca (query)                981.33       300.83     1_282.16       0.4277          1.0368            1.0268         2.74
IVF-Binary-256-nl158-np12-rf10-pca (query)               981.33       186.92     1_168.25       0.3261          1.0601            1.0450         2.74
IVF-Binary-256-nl158-np12-rf20-pca (query)               981.33       300.82     1_282.15       0.4277          1.0368            1.0268         2.74
IVF-Binary-256-nl158-np17-rf10-pca (query)               981.33       189.09     1_170.42       0.3261          1.0601            1.0450         2.74
IVF-Binary-256-nl158-np17-rf20-pca (query)               981.33       301.53     1_282.86       0.4277          1.0368            1.0268         2.74
IVF-Binary-256-nl158-pca (self)                          981.33       376.17     1_357.50       0.3288          1.0574            1.0442         2.74
IVF-Binary-256-nl223-np11-rf0-pca (query)                639.16        95.02       734.18       0.1236          1.2441            1.2112         2.93
IVF-Binary-256-nl223-np14-rf0-pca (query)                639.16        96.17       735.33       0.1236          1.2441            1.2112         2.93
IVF-Binary-256-nl223-np21-rf0-pca (query)                639.16        98.93       738.09       0.1236          1.2441            1.2112         2.93
IVF-Binary-256-nl223-np11-rf10-pca (query)               639.16       199.28       838.44       0.3467          1.0533            1.0400         2.93
IVF-Binary-256-nl223-np11-rf20-pca (query)               639.16       306.49       945.65       0.4492          1.0332            1.0241         2.93
IVF-Binary-256-nl223-np14-rf10-pca (query)               639.16       199.31       838.47       0.3467          1.0533            1.0400         2.93
IVF-Binary-256-nl223-np14-rf20-pca (query)               639.16       306.34       945.50       0.4492          1.0332            1.0241         2.93
IVF-Binary-256-nl223-np21-rf10-pca (query)               639.16       198.73       837.89       0.3467          1.0533            1.0400         2.93
IVF-Binary-256-nl223-np21-rf20-pca (query)               639.16       308.47       947.63       0.4492          1.0332            1.0241         2.93
IVF-Binary-256-nl223-pca (self)                          639.16       398.22     1_037.38       0.3497          1.0507            1.0393         2.93
IVF-Binary-256-nl316-np15-rf0-pca (query)                715.57       100.55       816.13       0.1340          1.2222            1.1895         3.21
IVF-Binary-256-nl316-np17-rf0-pca (query)                715.57       101.41       816.99       0.1340          1.2222            1.1895         3.21
IVF-Binary-256-nl316-np25-rf0-pca (query)                715.57       103.76       819.33       0.1340          1.2222            1.1895         3.21
IVF-Binary-256-nl316-np15-rf10-pca (query)               715.57       205.68       921.25       0.3691          1.0452            1.0357         3.21
IVF-Binary-256-nl316-np15-rf20-pca (query)               715.57       318.58     1_034.16       0.4697          1.0284            1.0220         3.21
IVF-Binary-256-nl316-np17-rf10-pca (query)               715.57       202.89       918.47       0.3691          1.0452            1.0357         3.21
IVF-Binary-256-nl316-np17-rf20-pca (query)               715.57       315.06     1_030.64       0.4697          1.0284            1.0220         3.21
IVF-Binary-256-nl316-np25-rf10-pca (query)               715.57       205.92       921.49       0.3691          1.0452            1.0357         3.21
IVF-Binary-256-nl316-np25-rf20-pca (query)               715.57       318.34     1_033.92       0.4697          1.0284            1.0220         3.21
IVF-Binary-256-nl316-pca (self)                          715.57       437.19     1_152.77       0.3727          1.0425            1.0352         3.21
IVF-Binary-512-nl158-np7-rf0-random (query)              891.63       120.40     1_012.03       0.1551          1.1967            1.1702         5.02
IVF-Binary-512-nl158-np12-rf0-random (query)             891.63       128.42     1_020.05       0.1551          1.1967            1.1702         5.02
IVF-Binary-512-nl158-np17-rf0-random (query)             891.63       128.35     1_019.98       0.1551          1.1967            1.1702         5.02
IVF-Binary-512-nl158-np7-rf10-random (query)             891.63       229.50     1_121.13       0.3476          1.0428            1.0402         5.02
IVF-Binary-512-nl158-np7-rf20-random (query)             891.63       338.84     1_230.47       0.4428          1.0279            1.0249         5.02
IVF-Binary-512-nl158-np12-rf10-random (query)            891.63       228.33     1_119.96       0.3476          1.0428            1.0402         5.02
IVF-Binary-512-nl158-np12-rf20-random (query)            891.63       354.59     1_246.22       0.4428          1.0279            1.0249         5.02
IVF-Binary-512-nl158-np17-rf10-random (query)            891.63       233.12     1_124.75       0.3476          1.0428            1.0402         5.02
IVF-Binary-512-nl158-np17-rf20-random (query)            891.63       347.07     1_238.70       0.4428          1.0279            1.0249         5.02
IVF-Binary-512-nl158-random (self)                       891.63       552.55     1_444.18       0.3482          1.0412            1.0402         5.02
IVF-Binary-512-nl223-np11-rf0-random (query)             547.30       127.51       674.81       0.1594          1.1855            1.1597         5.21
IVF-Binary-512-nl223-np14-rf0-random (query)             547.30       129.16       676.46       0.1594          1.1855            1.1597         5.21
IVF-Binary-512-nl223-np21-rf0-random (query)             547.30       132.36       679.66       0.1594          1.1855            1.1597         5.21
IVF-Binary-512-nl223-np11-rf10-random (query)            547.30       236.56       783.86       0.3564          1.0404            1.0382         5.21
IVF-Binary-512-nl223-np11-rf20-random (query)            547.30       349.91       897.21       0.4533          1.0263            1.0239         5.21
IVF-Binary-512-nl223-np14-rf10-random (query)            547.30       234.99       782.29       0.3564          1.0404            1.0382         5.21
IVF-Binary-512-nl223-np14-rf20-random (query)            547.30       358.61       905.91       0.4533          1.0263            1.0239         5.21
IVF-Binary-512-nl223-np21-rf10-random (query)            547.30       239.05       786.34       0.3564          1.0404            1.0382         5.21
IVF-Binary-512-nl223-np21-rf20-random (query)            547.30       356.29       903.59       0.4533          1.0263            1.0239         5.21
IVF-Binary-512-nl223-random (self)                       547.30       575.63     1_122.92       0.3569          1.0390            1.0383         5.21
IVF-Binary-512-nl316-np15-rf0-random (query)             614.22       137.72       751.94       0.1628          1.1775            1.1525         5.48
IVF-Binary-512-nl316-np17-rf0-random (query)             614.22       138.16       752.37       0.1628          1.1775            1.1525         5.48
IVF-Binary-512-nl316-np25-rf0-random (query)             614.22       142.12       756.34       0.1628          1.1775            1.1525         5.48
IVF-Binary-512-nl316-np15-rf10-random (query)            614.22       252.83       867.05       0.3616          1.0395            1.0373         5.48
IVF-Binary-512-nl316-np15-rf20-random (query)            614.22       361.86       976.08       0.4582          1.0259            1.0234         5.48
IVF-Binary-512-nl316-np17-rf10-random (query)            614.22       243.90       858.12       0.3616          1.0395            1.0373         5.48
IVF-Binary-512-nl316-np17-rf20-random (query)            614.22       363.25       977.47       0.4582          1.0259            1.0234         5.48
IVF-Binary-512-nl316-np25-rf10-random (query)            614.22       249.61       863.82       0.3616          1.0395            1.0373         5.48
IVF-Binary-512-nl316-np25-rf20-random (query)            614.22       368.71       982.93       0.4582          1.0259            1.0234         5.48
IVF-Binary-512-nl316-random (self)                       614.22       621.41     1_235.63       0.3618          1.0380            1.0373         5.48
IVF-Binary-512-nl158-np7-rf0-pca (query)               1_106.70       120.33     1_227.03       0.1517          1.1993            1.1755         5.02
IVF-Binary-512-nl158-np12-rf0-pca (query)              1_106.70       123.02     1_229.72       0.1517          1.1993            1.1755         5.02
IVF-Binary-512-nl158-np17-rf0-pca (query)              1_106.70       129.26     1_235.97       0.1517          1.1993            1.1755         5.02
IVF-Binary-512-nl158-np7-rf10-pca (query)              1_106.70       227.05     1_333.75       0.3462          1.0425            1.0405         5.02
IVF-Binary-512-nl158-np7-rf20-pca (query)              1_106.70       339.95     1_446.65       0.4418          1.0275            1.0251         5.02
IVF-Binary-512-nl158-np12-rf10-pca (query)             1_106.70       235.16     1_341.87       0.3462          1.0425            1.0405         5.02
IVF-Binary-512-nl158-np12-rf20-pca (query)             1_106.70       342.41     1_449.12       0.4418          1.0275            1.0251         5.02
IVF-Binary-512-nl158-np17-rf10-pca (query)             1_106.70       232.79     1_339.49       0.3462          1.0425            1.0405         5.02
IVF-Binary-512-nl158-np17-rf20-pca (query)             1_106.70       347.82     1_454.53       0.4418          1.0275            1.0251         5.02
IVF-Binary-512-nl158-pca (self)                        1_106.70       571.48     1_678.18       0.3473          1.0414            1.0403         5.02
IVF-Binary-512-nl223-np11-rf0-pca (query)                750.07       127.77       877.83       0.1561          1.1880            1.1643         5.21
IVF-Binary-512-nl223-np14-rf0-pca (query)                750.07       135.93       886.00       0.1561          1.1880            1.1643         5.21
IVF-Binary-512-nl223-np21-rf0-pca (query)                750.07       136.23       886.29       0.1561          1.1880            1.1643         5.21
IVF-Binary-512-nl223-np11-rf10-pca (query)               750.07       236.32       986.39       0.3559          1.0404            1.0385         5.21
IVF-Binary-512-nl223-np11-rf20-pca (query)               750.07       350.26     1_100.33       0.4523          1.0263            1.0239         5.21
IVF-Binary-512-nl223-np14-rf10-pca (query)               750.07       235.07       985.14       0.3559          1.0404            1.0385         5.21
IVF-Binary-512-nl223-np14-rf20-pca (query)               750.07       350.78     1_100.85       0.4523          1.0263            1.0239         5.21
IVF-Binary-512-nl223-np21-rf10-pca (query)               750.07       249.12       999.19       0.3559          1.0404            1.0385         5.21
IVF-Binary-512-nl223-np21-rf20-pca (query)               750.07       358.53     1_108.60       0.4523          1.0263            1.0239         5.21
IVF-Binary-512-nl223-pca (self)                          750.07       579.51     1_329.58       0.3565          1.0396            1.0384         5.21
IVF-Binary-512-nl316-np15-rf0-pca (query)                826.15       139.65       965.80       0.1609          1.1777            1.1539         5.48
IVF-Binary-512-nl316-np17-rf0-pca (query)                826.15       139.22       965.37       0.1609          1.1777            1.1539         5.48
IVF-Binary-512-nl316-np25-rf0-pca (query)                826.15       142.76       968.91       0.1609          1.1777            1.1539         5.48
IVF-Binary-512-nl316-np15-rf10-pca (query)               826.15       246.28     1_072.43       0.3620          1.0392            1.0373         5.48
IVF-Binary-512-nl316-np15-rf20-pca (query)               826.15       362.41     1_188.56       0.4573          1.0258            1.0233         5.48
IVF-Binary-512-nl316-np17-rf10-pca (query)               826.15       243.94     1_070.08       0.3620          1.0392            1.0373         5.48
IVF-Binary-512-nl316-np17-rf20-pca (query)               826.15       367.91     1_194.06       0.4573          1.0258            1.0233         5.48
IVF-Binary-512-nl316-np25-rf10-pca (query)               826.15       247.74     1_073.88       0.3620          1.0392            1.0373         5.48
IVF-Binary-512-nl316-np25-rf20-pca (query)               826.15       366.32     1_192.47       0.4573          1.0258            1.0233         5.48
IVF-Binary-512-nl316-pca (self)                          826.15       614.21     1_440.36       0.3629          1.0383            1.0371         5.48
IVF-Binary-1024-nl158-np7-rf0-random (query)           1_096.89       195.37     1_292.26       0.1776          1.1622            1.1522         9.57
IVF-Binary-1024-nl158-np12-rf0-random (query)          1_096.89       199.12     1_296.01       0.1776          1.1622            1.1522         9.57
IVF-Binary-1024-nl158-np17-rf0-random (query)          1_096.89       203.71     1_300.60       0.1776          1.1622            1.1522         9.57
IVF-Binary-1024-nl158-np7-rf10-random (query)          1_096.89       303.44     1_400.33       0.3653          1.0372            1.0372         9.57
IVF-Binary-1024-nl158-np7-rf20-random (query)          1_096.89       426.82     1_523.71       0.4672          1.0237            1.0225         9.57
IVF-Binary-1024-nl158-np12-rf10-random (query)         1_096.89       310.30     1_407.19       0.3653          1.0372            1.0372         9.57
IVF-Binary-1024-nl158-np12-rf20-random (query)         1_096.89       435.78     1_532.67       0.4672          1.0237            1.0225         9.57
IVF-Binary-1024-nl158-np17-rf10-random (query)         1_096.89       316.87     1_413.76       0.3653          1.0372            1.0372         9.57
IVF-Binary-1024-nl158-np17-rf20-random (query)         1_096.89       441.47     1_538.36       0.4672          1.0237            1.0225         9.57
IVF-Binary-1024-nl158-random (self)                    1_096.89       843.61     1_940.50       0.3651          1.0366            1.0372         9.57
IVF-Binary-1024-nl223-np11-rf0-random (query)            759.63       204.19       963.82       0.1792          1.1574            1.1483         9.76
IVF-Binary-1024-nl223-np14-rf0-random (query)            759.63       220.33       979.96       0.1792          1.1574            1.1483         9.76
IVF-Binary-1024-nl223-np21-rf0-random (query)            759.63       211.02       970.65       0.1792          1.1574            1.1483         9.76
IVF-Binary-1024-nl223-np11-rf10-random (query)           759.63       314.18     1_073.81       0.3701          1.0362            1.0363         9.76
IVF-Binary-1024-nl223-np11-rf20-random (query)           759.63       439.64     1_199.27       0.4729          1.0231            1.0219         9.76
IVF-Binary-1024-nl223-np14-rf10-random (query)           759.63       333.99     1_093.62       0.3701          1.0362            1.0363         9.76
IVF-Binary-1024-nl223-np14-rf20-random (query)           759.63       446.96     1_206.59       0.4729          1.0231            1.0219         9.76
IVF-Binary-1024-nl223-np21-rf10-random (query)           759.63       322.73     1_082.36       0.3701          1.0362            1.0363         9.76
IVF-Binary-1024-nl223-np21-rf20-random (query)           759.63       452.42     1_212.05       0.4729          1.0231            1.0219         9.76
IVF-Binary-1024-nl223-random (self)                      759.63       873.53     1_633.16       0.3699          1.0357            1.0362         9.76
IVF-Binary-1024-nl316-np15-rf0-random (query)            818.67       216.16     1_034.83       0.1805          1.1543            1.1451        10.03
IVF-Binary-1024-nl316-np17-rf0-random (query)            818.67       215.87     1_034.54       0.1805          1.1543            1.1451        10.03
IVF-Binary-1024-nl316-np25-rf0-random (query)            818.67       221.81     1_040.48       0.1805          1.1543            1.1451        10.03
IVF-Binary-1024-nl316-np15-rf10-random (query)           818.67       331.59     1_150.26       0.3732          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np15-rf20-random (query)           818.67       456.55     1_275.22       0.4751          1.0229            1.0217        10.03
IVF-Binary-1024-nl316-np17-rf10-random (query)           818.67       330.49     1_149.16       0.3732          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np17-rf20-random (query)           818.67       458.24     1_276.91       0.4751          1.0229            1.0217        10.03
IVF-Binary-1024-nl316-np25-rf10-random (query)           818.67       348.54     1_167.21       0.3732          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np25-rf20-random (query)           818.67       466.93     1_285.60       0.4751          1.0229            1.0217        10.03
IVF-Binary-1024-nl316-random (self)                      818.67       911.79     1_730.47       0.3729          1.0352            1.0358        10.03
IVF-Binary-1024-nl158-np7-rf0-pca (query)              1_304.23       196.69     1_500.93       0.1777          1.1621            1.1523         9.57
IVF-Binary-1024-nl158-np12-rf0-pca (query)             1_304.23       200.21     1_504.44       0.1777          1.1621            1.1523         9.57
IVF-Binary-1024-nl158-np17-rf0-pca (query)             1_304.23       206.16     1_510.40       0.1777          1.1621            1.1523         9.57
IVF-Binary-1024-nl158-np7-rf10-pca (query)             1_304.23       302.81     1_607.05       0.3649          1.0369            1.0374         9.57
IVF-Binary-1024-nl158-np7-rf20-pca (query)             1_304.23       432.18     1_736.41       0.4640          1.0238            1.0230         9.57
IVF-Binary-1024-nl158-np12-rf10-pca (query)            1_304.23       308.92     1_613.15       0.3649          1.0369            1.0374         9.57
IVF-Binary-1024-nl158-np12-rf20-pca (query)            1_304.23       435.26     1_739.49       0.4640          1.0238            1.0230         9.57
IVF-Binary-1024-nl158-np17-rf10-pca (query)            1_304.23       316.71     1_620.94       0.3649          1.0369            1.0374         9.57
IVF-Binary-1024-nl158-np17-rf20-pca (query)            1_304.23       443.83     1_748.06       0.4640          1.0238            1.0230         9.57
IVF-Binary-1024-nl158-pca (self)                       1_304.23       854.35     2_158.59       0.3637          1.0371            1.0377         9.57
IVF-Binary-1024-nl223-np11-rf0-pca (query)               964.06       211.45     1_175.51       0.1789          1.1577            1.1482         9.76
IVF-Binary-1024-nl223-np14-rf0-pca (query)               964.06       209.58     1_173.64       0.1789          1.1577            1.1482         9.76
IVF-Binary-1024-nl223-np21-rf0-pca (query)               964.06       220.72     1_184.78       0.1789          1.1577            1.1482         9.76
IVF-Binary-1024-nl223-np11-rf10-pca (query)              964.06       319.79     1_283.86       0.3696          1.0361            1.0363         9.76
IVF-Binary-1024-nl223-np11-rf20-pca (query)              964.06       443.46     1_407.53       0.4707          1.0233            1.0223         9.76
IVF-Binary-1024-nl223-np14-rf10-pca (query)              964.06       319.97     1_284.03       0.3696          1.0361            1.0363         9.76
IVF-Binary-1024-nl223-np14-rf20-pca (query)              964.06       444.99     1_409.06       0.4707          1.0233            1.0223         9.76
IVF-Binary-1024-nl223-np21-rf10-pca (query)              964.06       328.87     1_292.93       0.3696          1.0361            1.0363         9.76
IVF-Binary-1024-nl223-np21-rf20-pca (query)              964.06       453.53     1_417.59       0.4707          1.0233            1.0223         9.76
IVF-Binary-1024-nl223-pca (self)                         964.06       877.33     1_841.39       0.3689          1.0362            1.0366         9.76
IVF-Binary-1024-nl316-np15-rf0-pca (query)             1_033.81       217.84     1_251.65       0.1807          1.1540            1.1446        10.03
IVF-Binary-1024-nl316-np17-rf0-pca (query)             1_033.81       217.93     1_251.73       0.1807          1.1540            1.1446        10.03
IVF-Binary-1024-nl316-np25-rf0-pca (query)             1_033.81       226.40     1_260.20       0.1807          1.1540            1.1446        10.03
IVF-Binary-1024-nl316-np15-rf10-pca (query)            1_033.81       330.98     1_364.78       0.3726          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np15-rf20-pca (query)            1_033.81       459.79     1_493.60       0.4729          1.0230            1.0220        10.03
IVF-Binary-1024-nl316-np17-rf10-pca (query)            1_033.81       329.86     1_363.67       0.3726          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np17-rf20-pca (query)            1_033.81       459.81     1_493.62       0.4729          1.0230            1.0220        10.03
IVF-Binary-1024-nl316-np25-rf10-pca (query)            1_033.81       340.05     1_373.85       0.3726          1.0357            1.0359        10.03
IVF-Binary-1024-nl316-np25-rf20-pca (query)            1_033.81       530.60     1_564.41       0.4729          1.0230            1.0220        10.03
IVF-Binary-1024-nl316-pca (self)                       1_033.81       950.75     1_984.55       0.3717          1.0357            1.0362        10.03
IVF-Binary-768-nl158-np7-rf0-sign (query)                818.32       406.82     1_225.14       0.1693          1.1871            1.1717         5.04
IVF-Binary-768-nl158-np12-rf0-sign (query)               818.32       381.60     1_199.92       0.1693          1.1871            1.1717         5.04
IVF-Binary-768-nl158-np17-rf0-sign (query)               818.32       379.74     1_198.06       0.1693          1.1871            1.1717         5.04
IVF-Binary-768-nl158-np7-rf10-sign (query)               818.32       450.84     1_269.17       0.3461          1.0424            1.0408         5.04
IVF-Binary-768-nl158-np7-rf20-sign (query)               818.32       814.21     1_632.54       0.4461          1.0262            1.0247         5.04
IVF-Binary-768-nl158-np12-rf10-sign (query)              818.32       461.61     1_279.93       0.3461          1.0424            1.0408         5.04
IVF-Binary-768-nl158-np12-rf20-sign (query)              818.32       818.82     1_637.14       0.4461          1.0262            1.0247         5.04
IVF-Binary-768-nl158-np17-rf10-sign (query)              818.32       463.43     1_281.75       0.3461          1.0424            1.0408         5.04
IVF-Binary-768-nl158-np17-rf20-sign (query)              818.32       831.36     1_649.68       0.4461          1.0262            1.0247         5.04
IVF-Binary-768-nl158-sign (self)                         818.32     1_281.84     2_100.16       0.3469          1.0415            1.0407         5.04
IVF-Binary-768-nl223-np11-rf0-sign (query)               377.89       392.55       770.44       0.1694          1.1862            1.1716         5.23
IVF-Binary-768-nl223-np14-rf0-sign (query)               377.89       380.46       758.35       0.1694          1.1862            1.1716         5.23
IVF-Binary-768-nl223-np21-rf0-sign (query)               377.89       388.47       766.36       0.1694          1.1862            1.1716         5.23
IVF-Binary-768-nl223-np11-rf10-sign (query)              377.89       457.09       834.97       0.3484          1.0415            1.0401         5.23
IVF-Binary-768-nl223-np11-rf20-sign (query)              377.89       817.88     1_195.77       0.4478          1.0258            1.0245         5.23
IVF-Binary-768-nl223-np14-rf10-sign (query)              377.89       456.59       834.47       0.3484          1.0415            1.0401         5.23
IVF-Binary-768-nl223-np14-rf20-sign (query)              377.89       822.00     1_199.89       0.4478          1.0258            1.0245         5.23
IVF-Binary-768-nl223-np21-rf10-sign (query)              377.89       462.99       840.88       0.3484          1.0415            1.0401         5.23
IVF-Binary-768-nl223-np21-rf20-sign (query)              377.89       839.86     1_217.75       0.4478          1.0258            1.0245         5.23
IVF-Binary-768-nl223-sign (self)                         377.89     1_302.15     1_680.04       0.3488          1.0409            1.0401         5.23
IVF-Binary-768-nl316-np15-rf0-sign (query)               449.27       385.47       834.74       0.1693          1.1868            1.1718         5.51
IVF-Binary-768-nl316-np17-rf0-sign (query)               449.27       386.15       835.42       0.1693          1.1868            1.1718         5.51
IVF-Binary-768-nl316-np25-rf0-sign (query)               449.27       390.10       839.37       0.1693          1.1868            1.1718         5.51
IVF-Binary-768-nl316-np15-rf10-sign (query)              449.27       466.77       916.04       0.3497          1.0413            1.0399         5.51
IVF-Binary-768-nl316-np15-rf20-sign (query)              449.27       831.59     1_280.86       0.4484          1.0258            1.0245         5.51
IVF-Binary-768-nl316-np17-rf10-sign (query)              449.27       466.97       916.24       0.3497          1.0413            1.0399         5.51
IVF-Binary-768-nl316-np17-rf20-sign (query)              449.27       830.28     1_279.55       0.4484          1.0258            1.0245         5.51
IVF-Binary-768-nl316-np25-rf10-sign (query)              449.27       469.96       919.23       0.3497          1.0413            1.0399         5.51
IVF-Binary-768-nl316-np25-rf20-sign (query)              449.27       836.69     1_285.96       0.4484          1.0258            1.0245         5.51
IVF-Binary-768-nl316-sign (self)                         449.27     1_331.03     1_780.30       0.3502          1.0406            1.0398         5.51
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.30       722.94       755.23       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.30     2_406.03     2_438.33       1.0000          1.0000            1.0000        48.83
ExhaustiveBinary-256-random_no_rr (query)                 66.37       237.43       303.80       0.0970          1.6334            1.6378         1.78
ExhaustiveBinary-256-random-rf10 (query)                  66.37       341.40       407.77       0.3643          1.1391            1.1302         1.78
ExhaustiveBinary-256-random-rf20 (query)                  66.37       441.85       508.22       0.5087          1.0798            1.0701         1.78
ExhaustiveBinary-256-random (self)                        66.37     1_093.10     1_159.47       0.3862          1.1443            1.1409         1.78
ExhaustiveBinary-256-pca_no_rr (query)                    91.92       239.57       331.49       0.0922          1.6524            1.6606         1.78
ExhaustiveBinary-256-pca-rf10 (query)                     91.92       338.04       429.96       0.3517          1.1465            1.1384         1.78
ExhaustiveBinary-256-pca-rf20 (query)                     91.92       437.76       529.68       0.4943          1.0846            1.0744         1.78
ExhaustiveBinary-256-pca (self)                           91.92     1_101.55     1_193.47       0.3764          1.1502            1.1477         1.78
ExhaustiveBinary-512-random_no_rr (query)                 82.67       347.44       430.11       0.1464          1.5035            1.5085         3.55
ExhaustiveBinary-512-random-rf10 (query)                  82.67       455.40       538.08       0.4596          1.0936            1.0901         3.55
ExhaustiveBinary-512-random-rf20 (query)                  82.67       558.18       640.85       0.6085          1.0504            1.0459         3.55
ExhaustiveBinary-512-random (self)                        82.67     1_495.82     1_578.49       0.4800          1.0996            1.0995         3.55
ExhaustiveBinary-512-pca_no_rr (query)                   107.92       347.61       455.53       0.1458          1.5041            1.5097         3.55
ExhaustiveBinary-512-pca-rf10 (query)                    107.92       456.12       564.04       0.4543          1.0952            1.0911         3.55
ExhaustiveBinary-512-pca-rf20 (query)                    107.92       564.21       672.13       0.6037          1.0513            1.0464         3.55
ExhaustiveBinary-512-pca (self)                          107.92     1_582.79     1_690.71       0.4777          1.1003            1.0997         3.55
ExhaustiveBinary-1024-random_no_rr (query)               112.30       516.46       628.76       0.2155          1.3655            1.3721         7.10
ExhaustiveBinary-1024-random-rf10 (query)                112.30       632.13       744.43       0.5869          1.0540            1.0515         7.10
ExhaustiveBinary-1024-random-rf20 (query)                112.30       733.02       845.32       0.7380          1.0260            1.0224         7.10
ExhaustiveBinary-1024-random (self)                      112.30     2_127.79     2_240.08       0.6118          1.0576            1.0546         7.10
ExhaustiveBinary-1024-pca_no_rr (query)                  139.64       518.82       658.47       0.2122          1.3735            1.3798         7.10
ExhaustiveBinary-1024-pca-rf10 (query)                   139.64       637.83       777.48       0.5776          1.0560            1.0532         7.10
ExhaustiveBinary-1024-pca-rf20 (query)                   139.64       746.13       885.77       0.7291          1.0273            1.0232         7.10
ExhaustiveBinary-1024-pca (self)                         139.64     2_089.58     2_229.22       0.6017          1.0602            1.0571         7.10
ExhaustiveBinary-256-sign_no_rr (query)                   41.13       428.62       469.75       0.1044          1.6421            1.6499         1.53
ExhaustiveBinary-256-sign-rf10 (query)                    41.13       453.57       494.70       0.3737          1.1368            1.1275         1.53
ExhaustiveBinary-256-sign-rf20 (query)                    41.13       680.47       721.60       0.5265          1.0745            1.0646         1.53
ExhaustiveBinary-256-sign (self)                          41.13     1_473.30     1_514.43       0.3940          1.1439            1.1394         1.53
IVF-Binary-256-nl158-np7-rf0-random (query)              328.37        49.54       377.90       0.1061          1.6062            1.6113         1.93
IVF-Binary-256-nl158-np12-rf0-random (query)             328.37        53.55       381.92       0.1061          1.6063            1.6114         1.93
IVF-Binary-256-nl158-np17-rf0-random (query)             328.37        57.45       385.81       0.1061          1.6063            1.6114         1.93
IVF-Binary-256-nl158-np7-rf10-random (query)             328.37       109.44       437.80       0.3840          1.1288            1.1213         1.93
IVF-Binary-256-nl158-np7-rf20-random (query)             328.37       148.74       477.11       0.5271          1.0737            1.0654         1.93
IVF-Binary-256-nl158-np12-rf10-random (query)            328.37        99.78       428.15       0.3836          1.1289            1.1213         1.93
IVF-Binary-256-nl158-np12-rf20-random (query)            328.37       146.86       475.23       0.5266          1.0738            1.0654         1.93
IVF-Binary-256-nl158-np17-rf10-random (query)            328.37       102.41       430.78       0.3836          1.1289            1.1213         1.93
IVF-Binary-256-nl158-np17-rf20-random (query)            328.37       150.69       479.06       0.5266          1.0738            1.0654         1.93
IVF-Binary-256-nl158-random (self)                       328.37       225.34       553.71       0.4051          1.1337            1.1323         1.93
IVF-Binary-256-nl223-np11-rf0-random (query)             169.87        44.54       214.41       0.1131          1.5832            1.5861         2.00
IVF-Binary-256-nl223-np14-rf0-random (query)             169.87        46.29       216.16       0.1131          1.5833            1.5862         2.00
IVF-Binary-256-nl223-np21-rf0-random (query)             169.87        49.77       219.64       0.1131          1.5833            1.5862         2.00
IVF-Binary-256-nl223-np11-rf10-random (query)            169.87        97.95       267.82       0.3976          1.1211            1.1139         2.00
IVF-Binary-256-nl223-np11-rf20-random (query)            169.87       148.77       318.64       0.5393          1.0695            1.0619         2.00
IVF-Binary-256-nl223-np14-rf10-random (query)            169.87        98.52       268.39       0.3975          1.1212            1.1139         2.00
IVF-Binary-256-nl223-np14-rf20-random (query)            169.87       149.50       319.37       0.5392          1.0695            1.0619         2.00
IVF-Binary-256-nl223-np21-rf10-random (query)            169.87       103.51       273.38       0.3975          1.1212            1.1139         2.00
IVF-Binary-256-nl223-np21-rf20-random (query)            169.87       153.37       323.24       0.5391          1.0695            1.0619         2.00
IVF-Binary-256-nl223-random (self)                       169.87       232.49       402.36       0.4179          1.1260            1.1253         2.00
IVF-Binary-256-nl316-np15-rf0-random (query)             197.82        49.46       247.28       0.1179          1.5669            1.5683         2.09
IVF-Binary-256-nl316-np17-rf0-random (query)             197.82        47.69       245.52       0.1179          1.5669            1.5683         2.09
IVF-Binary-256-nl316-np25-rf0-random (query)             197.82        52.14       249.96       0.1179          1.5669            1.5683         2.09
IVF-Binary-256-nl316-np15-rf10-random (query)            197.82       102.13       299.95       0.4042          1.1173            1.1107         2.09
IVF-Binary-256-nl316-np15-rf20-random (query)            197.82       148.49       346.31       0.5466          1.0673            1.0605         2.09
IVF-Binary-256-nl316-np17-rf10-random (query)            197.82       100.45       298.27       0.4041          1.1173            1.1107         2.09
IVF-Binary-256-nl316-np17-rf20-random (query)            197.82       148.61       346.44       0.5465          1.0674            1.0605         2.09
IVF-Binary-256-nl316-np25-rf10-random (query)            197.82       104.20       302.02       0.4040          1.1173            1.1107         2.09
IVF-Binary-256-nl316-np25-rf20-random (query)            197.82       153.72       351.55       0.5464          1.0674            1.0605         2.09
IVF-Binary-256-nl316-random (self)                       197.82       240.05       437.87       0.4258          1.1212            1.1215         2.09
IVF-Binary-256-nl158-np7-rf0-pca (query)                 328.98        41.89       370.87       0.1029          1.6182            1.6270         1.93
IVF-Binary-256-nl158-np12-rf0-pca (query)                328.98        45.72       374.70       0.1029          1.6183            1.6270         1.93
IVF-Binary-256-nl158-np17-rf0-pca (query)                328.98        46.65       375.62       0.1029          1.6183            1.6270         1.93
IVF-Binary-256-nl158-np7-rf10-pca (query)                328.98        94.02       423.00       0.3742          1.1338            1.1272         1.93
IVF-Binary-256-nl158-np7-rf20-pca (query)                328.98       141.72       470.70       0.5153          1.0770            1.0692         1.93
IVF-Binary-256-nl158-np12-rf10-pca (query)               328.98        97.29       426.26       0.3740          1.1338            1.1272         1.93
IVF-Binary-256-nl158-np12-rf20-pca (query)               328.98       144.26       473.24       0.5149          1.0771            1.0692         1.93
IVF-Binary-256-nl158-np17-rf10-pca (query)               328.98        99.84       428.82       0.3740          1.1338            1.1272         1.93
IVF-Binary-256-nl158-np17-rf20-pca (query)               328.98       153.94       482.92       0.5149          1.0771            1.0692         1.93
IVF-Binary-256-nl158-pca (self)                          328.98       220.93       549.91       0.3986          1.1371            1.1370         1.93
IVF-Binary-256-nl223-np11-rf0-pca (query)                197.23        43.60       240.83       0.1108          1.5929            1.5980         2.00
IVF-Binary-256-nl223-np14-rf0-pca (query)                197.23        45.29       242.52       0.1108          1.5930            1.5981         2.00
IVF-Binary-256-nl223-np21-rf0-pca (query)                197.23        49.89       247.12       0.1108          1.5930            1.5981         2.00
IVF-Binary-256-nl223-np11-rf10-pca (query)               197.23        97.12       294.35       0.3884          1.1259            1.1194         2.00
IVF-Binary-256-nl223-np11-rf20-pca (query)               197.23       145.41       342.64       0.5286          1.0726            1.0651         2.00
IVF-Binary-256-nl223-np14-rf10-pca (query)               197.23       103.52       300.75       0.3883          1.1259            1.1194         2.00
IVF-Binary-256-nl223-np14-rf20-pca (query)               197.23       146.03       343.26       0.5285          1.0726            1.0651         2.00
IVF-Binary-256-nl223-np21-rf10-pca (query)               197.23       101.46       298.69       0.3883          1.1259            1.1194         2.00
IVF-Binary-256-nl223-np21-rf20-pca (query)               197.23       150.83       348.06       0.5284          1.0726            1.0651         2.00
IVF-Binary-256-nl223-pca (self)                          197.23       238.78       436.01       0.4110          1.1294            1.1295         2.00
IVF-Binary-256-nl316-np15-rf0-pca (query)                219.21        47.81       267.03       0.1162          1.5739            1.5756         2.09
IVF-Binary-256-nl316-np17-rf0-pca (query)                219.21        47.95       267.16       0.1161          1.5740            1.5756         2.09
IVF-Binary-256-nl316-np25-rf0-pca (query)                219.21        52.17       271.38       0.1161          1.5740            1.5756         2.09
IVF-Binary-256-nl316-np15-rf10-pca (query)               219.21       101.99       321.20       0.3964          1.1214            1.1153         2.09
IVF-Binary-256-nl316-np15-rf20-pca (query)               219.21       147.99       367.20       0.5365          1.0702            1.0629         2.09
IVF-Binary-256-nl316-np17-rf10-pca (query)               219.21       101.17       320.38       0.3963          1.1214            1.1153         2.09
IVF-Binary-256-nl316-np17-rf20-pca (query)               219.21       149.32       368.54       0.5363          1.0703            1.0629         2.09
IVF-Binary-256-nl316-np25-rf10-pca (query)               219.21       104.56       323.77       0.3963          1.1214            1.1153         2.09
IVF-Binary-256-nl316-np25-rf20-pca (query)               219.21       155.89       375.10       0.5363          1.0703            1.0629         2.09
IVF-Binary-256-nl316-pca (self)                          219.21       253.89       473.11       0.4201          1.1244            1.1253         2.09
IVF-Binary-512-nl158-np7-rf0-random (query)              324.71        59.82       384.53       0.1526          1.4891            1.4944         3.71
IVF-Binary-512-nl158-np12-rf0-random (query)             324.71        60.90       385.61       0.1526          1.4891            1.4944         3.71
IVF-Binary-512-nl158-np17-rf0-random (query)             324.71        68.78       393.49       0.1526          1.4891            1.4944         3.71
IVF-Binary-512-nl158-np7-rf10-random (query)             324.71       115.46       440.18       0.4696          1.0899            1.0876         3.71
IVF-Binary-512-nl158-np7-rf20-random (query)             324.71       167.31       492.03       0.6168          1.0485            1.0443         3.71
IVF-Binary-512-nl158-np12-rf10-random (query)            324.71       117.69       442.41       0.4695          1.0900            1.0876         3.71
IVF-Binary-512-nl158-np12-rf20-random (query)            324.71       171.91       496.62       0.6168          1.0485            1.0443         3.71
IVF-Binary-512-nl158-np17-rf10-random (query)            324.71       124.81       449.52       0.4695          1.0900            1.0876         3.71
IVF-Binary-512-nl158-np17-rf20-random (query)            324.71       176.06       500.78       0.6168          1.0485            1.0443         3.71
IVF-Binary-512-nl158-random (self)                       324.71       298.49       623.21       0.4896          1.0961            1.0959         3.71
IVF-Binary-512-nl223-np11-rf0-random (query)             190.36        60.65       251.00       0.1575          1.4765            1.4813         3.77
IVF-Binary-512-nl223-np14-rf0-random (query)             190.36        62.91       253.26       0.1575          1.4766            1.4813         3.77
IVF-Binary-512-nl223-np21-rf0-random (query)             190.36        69.56       259.92       0.1575          1.4766            1.4813         3.77
IVF-Binary-512-nl223-np11-rf10-random (query)            190.36       118.75       309.11       0.4765          1.0872            1.0844         3.77
IVF-Binary-512-nl223-np11-rf20-random (query)            190.36       166.12       356.48       0.6238          1.0469            1.0430         3.77
IVF-Binary-512-nl223-np14-rf10-random (query)            190.36       115.01       305.36       0.4765          1.0872            1.0844         3.77
IVF-Binary-512-nl223-np14-rf20-random (query)            190.36       169.72       360.07       0.6238          1.0469            1.0430         3.77
IVF-Binary-512-nl223-np21-rf10-random (query)            190.36       122.07       312.42       0.4765          1.0872            1.0844         3.77
IVF-Binary-512-nl223-np21-rf20-random (query)            190.36       176.91       367.26       0.6238          1.0469            1.0430         3.77
IVF-Binary-512-nl223-random (self)                       190.36       290.84       481.19       0.4964          1.0933            1.0930         3.77
IVF-Binary-512-nl316-np15-rf0-random (query)             220.54        64.43       284.97       0.1599          1.4702            1.4747         3.86
IVF-Binary-512-nl316-np17-rf0-random (query)             220.54        65.98       286.52       0.1599          1.4702            1.4747         3.86
IVF-Binary-512-nl316-np25-rf0-random (query)             220.54        70.91       291.45       0.1599          1.4702            1.4747         3.86
IVF-Binary-512-nl316-np15-rf10-random (query)            220.54       118.55       339.09       0.4803          1.0858            1.0829         3.86
IVF-Binary-512-nl316-np15-rf20-random (query)            220.54       169.28       389.82       0.6266          1.0464            1.0422         3.86
IVF-Binary-512-nl316-np17-rf10-random (query)            220.54       119.21       339.75       0.4803          1.0858            1.0829         3.86
IVF-Binary-512-nl316-np17-rf20-random (query)            220.54       170.02       390.56       0.6266          1.0464            1.0422         3.86
IVF-Binary-512-nl316-np25-rf10-random (query)            220.54       123.55       344.09       0.4803          1.0858            1.0829         3.86
IVF-Binary-512-nl316-np25-rf20-random (query)            220.54       176.08       396.62       0.6266          1.0464            1.0422         3.86
IVF-Binary-512-nl316-random (self)                       220.54       299.87       520.41       0.4998          1.0920            1.0916         3.86
IVF-Binary-512-nl158-np7-rf0-pca (query)                 348.44        59.10       407.54       0.1522          1.4895            1.4946         3.71
IVF-Binary-512-nl158-np12-rf0-pca (query)                348.44        61.05       409.49       0.1522          1.4895            1.4946         3.71
IVF-Binary-512-nl158-np17-rf0-pca (query)                348.44        70.34       418.78       0.1522          1.4895            1.4946         3.71
IVF-Binary-512-nl158-np7-rf10-pca (query)                348.44       112.59       461.03       0.4645          1.0914            1.0877         3.71
IVF-Binary-512-nl158-np7-rf20-pca (query)                348.44       165.37       513.81       0.6124          1.0493            1.0445         3.71
IVF-Binary-512-nl158-np12-rf10-pca (query)               348.44       114.83       463.27       0.4645          1.0914            1.0877         3.71
IVF-Binary-512-nl158-np12-rf20-pca (query)               348.44       167.77       516.21       0.6123          1.0493            1.0445         3.71
IVF-Binary-512-nl158-np17-rf10-pca (query)               348.44       123.58       472.02       0.4645          1.0914            1.0877         3.71
IVF-Binary-512-nl158-np17-rf20-pca (query)               348.44       175.69       524.13       0.6123          1.0493            1.0445         3.71
IVF-Binary-512-nl158-pca (self)                          348.44       289.75       638.19       0.4875          1.0968            1.0963         3.71
IVF-Binary-512-nl223-np11-rf0-pca (query)                216.13        61.54       277.66       0.1566          1.4793            1.4840         3.77
IVF-Binary-512-nl223-np14-rf0-pca (query)                216.13        63.84       279.96       0.1566          1.4793            1.4840         3.77
IVF-Binary-512-nl223-np21-rf0-pca (query)                216.13        70.15       286.28       0.1566          1.4793            1.4840         3.77
IVF-Binary-512-nl223-np11-rf10-pca (query)               216.13       115.36       331.48       0.4720          1.0885            1.0852         3.77
IVF-Binary-512-nl223-np11-rf20-pca (query)               216.13       166.94       383.06       0.6195          1.0476            1.0433         3.77
IVF-Binary-512-nl223-np14-rf10-pca (query)               216.13       116.44       332.56       0.4720          1.0885            1.0852         3.77
IVF-Binary-512-nl223-np14-rf20-pca (query)               216.13       171.87       387.99       0.6194          1.0476            1.0433         3.77
IVF-Binary-512-nl223-np21-rf10-pca (query)               216.13       122.63       338.75       0.4720          1.0885            1.0852         3.77
IVF-Binary-512-nl223-np21-rf20-pca (query)               216.13       176.42       392.55       0.6194          1.0476            1.0433         3.77
IVF-Binary-512-nl223-pca (self)                          216.13       297.96       514.08       0.4939          1.0941            1.0935         3.77
IVF-Binary-512-nl316-np15-rf0-pca (query)                241.65        64.83       306.48       0.1590          1.4722            1.4760         3.86
IVF-Binary-512-nl316-np17-rf0-pca (query)                241.65        66.02       307.67       0.1590          1.4722            1.4760         3.86
IVF-Binary-512-nl316-np25-rf0-pca (query)                241.65        73.00       314.64       0.1590          1.4722            1.4760         3.86
IVF-Binary-512-nl316-np15-rf10-pca (query)               241.65       119.30       360.95       0.4756          1.0872            1.0838         3.86
IVF-Binary-512-nl316-np15-rf20-pca (query)               241.65       169.50       411.15       0.6233          1.0468            1.0424         3.86
IVF-Binary-512-nl316-np17-rf10-pca (query)               241.65       118.71       360.36       0.4756          1.0872            1.0838         3.86
IVF-Binary-512-nl316-np17-rf20-pca (query)               241.65       170.42       412.07       0.6233          1.0468            1.0424         3.86
IVF-Binary-512-nl316-np25-rf10-pca (query)               241.65       123.33       364.98       0.4756          1.0872            1.0838         3.86
IVF-Binary-512-nl316-np25-rf20-pca (query)               241.65       176.01       417.65       0.6233          1.0468            1.0424         3.86
IVF-Binary-512-nl316-pca (self)                          241.65       300.82       542.47       0.4983          1.0925            1.0920         3.86
IVF-Binary-1024-nl158-np7-rf0-random (query)             351.81        88.09       439.90       0.2187          1.3601            1.3671         7.26
IVF-Binary-1024-nl158-np12-rf0-random (query)            351.81        93.12       444.93       0.2187          1.3601            1.3671         7.26
IVF-Binary-1024-nl158-np17-rf0-random (query)            351.81       102.54       454.36       0.2187          1.3601            1.3671         7.26
IVF-Binary-1024-nl158-np7-rf10-random (query)            351.81       146.83       498.64       0.5909          1.0530            1.0506         7.26
IVF-Binary-1024-nl158-np7-rf20-random (query)            351.81       199.61       551.42       0.7412          1.0255            1.0217         7.26
IVF-Binary-1024-nl158-np12-rf10-random (query)           351.81       149.87       501.68       0.5909          1.0530            1.0506         7.26
IVF-Binary-1024-nl158-np12-rf20-random (query)           351.81       205.49       557.30       0.7412          1.0255            1.0217         7.26
IVF-Binary-1024-nl158-np17-rf10-random (query)           351.81       160.59       512.40       0.5909          1.0530            1.0506         7.26
IVF-Binary-1024-nl158-np17-rf20-random (query)           351.81       222.61       574.42       0.7412          1.0255            1.0217         7.26
IVF-Binary-1024-nl158-random (self)                      351.81       425.16       776.97       0.6162          1.0565            1.0535         7.26
IVF-Binary-1024-nl223-np11-rf0-random (query)            224.62        91.69       316.31       0.2206          1.3565            1.3634         7.32
IVF-Binary-1024-nl223-np14-rf0-random (query)            224.62        94.34       318.96       0.2206          1.3565            1.3634         7.32
IVF-Binary-1024-nl223-np21-rf0-random (query)            224.62       105.15       329.77       0.2206          1.3565            1.3634         7.32
IVF-Binary-1024-nl223-np11-rf10-random (query)           224.62       148.72       373.34       0.5949          1.0521            1.0498         7.32
IVF-Binary-1024-nl223-np11-rf20-random (query)           224.62       204.33       428.95       0.7440          1.0252            1.0215         7.32
IVF-Binary-1024-nl223-np14-rf10-random (query)           224.62       150.81       375.43       0.5949          1.0521            1.0498         7.32
IVF-Binary-1024-nl223-np14-rf20-random (query)           224.62       205.00       429.63       0.7440          1.0252            1.0215         7.32
IVF-Binary-1024-nl223-np21-rf10-random (query)           224.62       160.27       384.89       0.5949          1.0521            1.0498         7.32
IVF-Binary-1024-nl223-np21-rf20-random (query)           224.62       217.02       441.65       0.7440          1.0252            1.0215         7.32
IVF-Binary-1024-nl223-random (self)                      224.62       414.26       638.88       0.6190          1.0557            1.0528         7.32
IVF-Binary-1024-nl316-np15-rf0-random (query)            246.05       100.50       346.55       0.2221          1.3535            1.3614         7.41
IVF-Binary-1024-nl316-np17-rf0-random (query)            246.05        97.34       343.40       0.2221          1.3535            1.3614         7.41
IVF-Binary-1024-nl316-np25-rf0-random (query)            246.05       107.16       353.21       0.2221          1.3535            1.3614         7.41
IVF-Binary-1024-nl316-np15-rf10-random (query)           246.05       153.76       399.81       0.5967          1.0516            1.0491         7.41
IVF-Binary-1024-nl316-np15-rf20-random (query)           246.05       206.00       452.06       0.7457          1.0249            1.0212         7.41
IVF-Binary-1024-nl316-np17-rf10-random (query)           246.05       151.46       397.52       0.5967          1.0516            1.0491         7.41
IVF-Binary-1024-nl316-np17-rf20-random (query)           246.05       207.97       454.03       0.7457          1.0249            1.0212         7.41
IVF-Binary-1024-nl316-np25-rf10-random (query)           246.05       160.25       406.31       0.5967          1.0516            1.0491         7.41
IVF-Binary-1024-nl316-np25-rf20-random (query)           246.05       223.40       469.45       0.7457          1.0249            1.0212         7.41
IVF-Binary-1024-nl316-random (self)                      246.05       430.64       676.69       0.6207          1.0553            1.0525         7.41
IVF-Binary-1024-nl158-np7-rf0-pca (query)                378.17        89.82       467.99       0.2154          1.3679            1.3748         7.26
IVF-Binary-1024-nl158-np12-rf0-pca (query)               378.17        93.63       471.80       0.2154          1.3679            1.3748         7.26
IVF-Binary-1024-nl158-np17-rf0-pca (query)               378.17       103.27       481.44       0.2154          1.3679            1.3748         7.26
IVF-Binary-1024-nl158-np7-rf10-pca (query)               378.17       146.45       524.62       0.5819          1.0549            1.0522         7.26
IVF-Binary-1024-nl158-np7-rf20-pca (query)               378.17       202.08       580.25       0.7325          1.0268            1.0228         7.26
IVF-Binary-1024-nl158-np12-rf10-pca (query)              378.17       149.18       527.35       0.5819          1.0549            1.0522         7.26
IVF-Binary-1024-nl158-np12-rf20-pca (query)              378.17       207.47       585.64       0.7325          1.0268            1.0228         7.26
IVF-Binary-1024-nl158-np17-rf10-pca (query)              378.17       159.71       537.87       0.5819          1.0549            1.0522         7.26
IVF-Binary-1024-nl158-np17-rf20-pca (query)              378.17       215.28       593.45       0.7325          1.0268            1.0228         7.26
IVF-Binary-1024-nl158-pca (self)                         378.17       418.75       796.92       0.6065          1.0589            1.0559         7.26
IVF-Binary-1024-nl223-np11-rf0-pca (query)               248.00        93.02       341.01       0.2181          1.3633            1.3703         7.32
IVF-Binary-1024-nl223-np14-rf0-pca (query)               248.00        95.71       343.70       0.2181          1.3633            1.3703         7.32
IVF-Binary-1024-nl223-np21-rf0-pca (query)               248.00       103.92       351.92       0.2181          1.3633            1.3703         7.32
IVF-Binary-1024-nl223-np11-rf10-pca (query)              248.00       152.10       400.10       0.5854          1.0540            1.0509         7.32
IVF-Binary-1024-nl223-np11-rf20-pca (query)              248.00       202.51       450.50       0.7356          1.0263            1.0225         7.32
IVF-Binary-1024-nl223-np14-rf10-pca (query)              248.00       149.63       397.63       0.5854          1.0540            1.0510         7.32
IVF-Binary-1024-nl223-np14-rf20-pca (query)              248.00       204.82       452.82       0.7356          1.0263            1.0225         7.32
IVF-Binary-1024-nl223-np21-rf10-pca (query)              248.00       165.13       413.12       0.5854          1.0540            1.0510         7.32
IVF-Binary-1024-nl223-np21-rf20-pca (query)              248.00       215.22       463.22       0.7356          1.0263            1.0225         7.32
IVF-Binary-1024-nl223-pca (self)                         248.00       422.24       670.24       0.6099          1.0580            1.0548         7.32
IVF-Binary-1024-nl316-np15-rf0-pca (query)               274.89        97.31       372.20       0.2192          1.3606            1.3677         7.41
IVF-Binary-1024-nl316-np17-rf0-pca (query)               274.89        98.61       373.50       0.2192          1.3606            1.3677         7.41
IVF-Binary-1024-nl316-np25-rf0-pca (query)               274.89       106.05       380.94       0.2192          1.3606            1.3677         7.41
IVF-Binary-1024-nl316-np15-rf10-pca (query)              274.89       152.47       427.36       0.5874          1.0535            1.0507         7.41
IVF-Binary-1024-nl316-np15-rf20-pca (query)              274.89       204.82       479.71       0.7376          1.0260            1.0222         7.41
IVF-Binary-1024-nl316-np17-rf10-pca (query)              274.89       152.29       427.18       0.5874          1.0535            1.0507         7.41
IVF-Binary-1024-nl316-np17-rf20-pca (query)              274.89       206.48       481.37       0.7376          1.0260            1.0222         7.41
IVF-Binary-1024-nl316-np25-rf10-pca (query)              274.89       160.19       435.08       0.5874          1.0535            1.0507         7.41
IVF-Binary-1024-nl316-np25-rf20-pca (query)              274.89       215.80       490.69       0.7376          1.0260            1.0222         7.41
IVF-Binary-1024-nl316-pca (self)                         274.89       430.38       705.27       0.6119          1.0574            1.0542         7.41
IVF-Binary-256-nl158-np7-rf0-sign (query)                282.10       132.76       414.86       0.1049          1.6402            1.6477         1.68
IVF-Binary-256-nl158-np12-rf0-sign (query)               282.10       134.99       417.10       0.1049          1.6403            1.6477         1.68
IVF-Binary-256-nl158-np17-rf0-sign (query)               282.10       140.83       422.94       0.1049          1.6403            1.6477         1.68
IVF-Binary-256-nl158-np7-rf10-sign (query)               282.10       166.10       448.20       0.3832          1.1317            1.1230         1.68
IVF-Binary-256-nl158-np7-rf20-sign (query)               282.10       286.01       568.12       0.5332          1.0725            1.0633         1.68
IVF-Binary-256-nl158-np12-rf10-sign (query)              282.10       174.22       456.33       0.3827          1.1318            1.1230         1.68
IVF-Binary-256-nl158-np12-rf20-sign (query)              282.10       291.76       573.86       0.5326          1.0726            1.0633         1.68
IVF-Binary-256-nl158-np17-rf10-sign (query)              282.10       176.75       458.85       0.3826          1.1318            1.1230         1.68
IVF-Binary-256-nl158-np17-rf20-sign (query)              282.10       300.29       582.39       0.5325          1.0726            1.0633         1.68
IVF-Binary-256-nl158-sign (self)                         282.10       452.97       735.08       0.4024          1.1395            1.1357         1.68
IVF-Binary-256-nl223-np11-rf0-sign (query)               149.47       133.46       282.92       0.1045          1.6388            1.6464         1.74
IVF-Binary-256-nl223-np14-rf0-sign (query)               149.47       134.72       284.19       0.1045          1.6389            1.6465         1.74
IVF-Binary-256-nl223-np21-rf0-sign (query)               149.47       139.78       289.24       0.1045          1.6389            1.6465         1.74
IVF-Binary-256-nl223-np11-rf10-sign (query)              149.47       167.87       317.33       0.3881          1.1285            1.1206         1.74
IVF-Binary-256-nl223-np11-rf20-sign (query)              149.47       286.40       435.86       0.5362          1.0716            1.0629         1.74
IVF-Binary-256-nl223-np14-rf10-sign (query)              149.47       167.39       316.85       0.3879          1.1285            1.1206         1.74
IVF-Binary-256-nl223-np14-rf20-sign (query)              149.47       287.82       437.29       0.5360          1.0716            1.0629         1.74
IVF-Binary-256-nl223-np21-rf10-sign (query)              149.47       172.86       322.33       0.3878          1.1285            1.1206         1.74
IVF-Binary-256-nl223-np21-rf20-sign (query)              149.47       293.52       442.98       0.5358          1.0717            1.0630         1.74
IVF-Binary-256-nl223-sign (self)                         149.47       451.61       601.07       0.4072          1.1361            1.1333         1.74
IVF-Binary-256-nl316-np15-rf0-sign (query)               175.65       136.22       311.87       0.1053          1.6356            1.6439         1.84
IVF-Binary-256-nl316-np17-rf0-sign (query)               175.65       137.79       313.44       0.1052          1.6357            1.6441         1.84
IVF-Binary-256-nl316-np25-rf0-sign (query)               175.65       146.48       322.14       0.1052          1.6358            1.6441         1.84
IVF-Binary-256-nl316-np15-rf10-sign (query)              175.65       173.87       349.53       0.3920          1.1263            1.1192         1.84
IVF-Binary-256-nl316-np15-rf20-sign (query)              175.65       291.23       466.88       0.5384          1.0708            1.0621         1.84
IVF-Binary-256-nl316-np17-rf10-sign (query)              175.65       171.35       347.00       0.3919          1.1264            1.1192         1.84
IVF-Binary-256-nl316-np17-rf20-sign (query)              175.65       291.63       467.28       0.5382          1.0708            1.0621         1.84
IVF-Binary-256-nl316-np25-rf10-sign (query)              175.65       175.84       351.49       0.3918          1.1264            1.1192         1.84
IVF-Binary-256-nl316-np25-rf20-sign (query)              175.65       295.28       470.93       0.5380          1.0708            1.0622         1.84
IVF-Binary-256-nl316-sign (self)                         175.65       463.16       638.81       0.4115          1.1336            1.1313         1.84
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
Benchmark: 50k samples, 512D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.93     1_327.07     1_395.01       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.93     4_519.77     4_587.70       1.0000          1.0000            1.0000        97.66
ExhaustiveBinary-256-random_no_rr (query)                126.80       262.54       389.34       0.0733          1.4884            1.4968         2.03
ExhaustiveBinary-256-random-rf10 (query)                 126.80       378.41       505.21       0.2947          1.1327            1.1260         2.03
ExhaustiveBinary-256-random-rf20 (query)                 126.80       500.97       627.77       0.4174          1.0830            1.0716         2.03
ExhaustiveBinary-256-random (self)                       126.80     1_193.47     1_320.27       0.3150          1.1321            1.1268         2.03
ExhaustiveBinary-256-pca_no_rr (query)                   218.66       260.98       479.64       0.0722          1.4941            1.5001         2.03
ExhaustiveBinary-256-pca-rf10 (query)                    218.66       379.38       598.04       0.2934          1.1324            1.1267         2.03
ExhaustiveBinary-256-pca-rf20 (query)                    218.66       510.73       729.39       0.4181          1.0813            1.0715         2.03
ExhaustiveBinary-256-pca (self)                          218.66     1_194.97     1_413.63       0.3112          1.1338            1.1298         2.03
ExhaustiveBinary-512-random_no_rr (query)                201.15       395.48       596.63       0.1110          1.4064            1.4153         4.05
ExhaustiveBinary-512-random-rf10 (query)                 201.15       516.92       718.08       0.3695          1.0935            1.0919         4.05
ExhaustiveBinary-512-random-rf20 (query)                 201.15       651.61       852.76       0.4981          1.0544            1.0517         4.05
ExhaustiveBinary-512-random (self)                       201.15     1_669.47     1_870.62       0.3856          1.0953            1.0998         4.05
ExhaustiveBinary-512-pca_no_rr (query)                   288.88       391.18       680.06       0.1063          1.4156            1.4272         4.05
ExhaustiveBinary-512-pca-rf10 (query)                    288.88       513.56       802.43       0.3574          1.0990            1.0958         4.05
ExhaustiveBinary-512-pca-rf20 (query)                    288.88       642.44       931.32       0.4853          1.0582            1.0544         4.05
ExhaustiveBinary-512-pca (self)                          288.88     1_659.14     1_948.01       0.3753          1.0995            1.1040         4.05
ExhaustiveBinary-1024-random_no_rr (query)               252.62       577.56       830.18       0.1593          1.3242            1.3318         8.11
ExhaustiveBinary-1024-random-rf10 (query)                252.62       715.99       968.61       0.4456          1.0660            1.0678         8.11
ExhaustiveBinary-1024-random-rf20 (query)                252.62       854.39     1_107.01       0.5824          1.0370            1.0362         8.11
ExhaustiveBinary-1024-random (self)                      252.62     2_347.44     2_600.07       0.4595          1.0714            1.0740         8.11
ExhaustiveBinary-1024-pca_no_rr (query)                  340.44       570.76       911.21       0.1599          1.3236            1.3333         8.11
ExhaustiveBinary-1024-pca-rf10 (query)                   340.44       712.10     1_052.54       0.4446          1.0658            1.0680         8.11
ExhaustiveBinary-1024-pca-rf20 (query)                   340.44       849.08     1_189.52       0.5812          1.0370            1.0362         8.11
ExhaustiveBinary-1024-pca (self)                         340.44     2_327.27     2_667.71       0.4582          1.0716            1.0746         8.11
ExhaustiveBinary-512-sign_no_rr (query)                   84.11       636.68       720.79       0.1292          1.3815            1.3877         3.05
ExhaustiveBinary-512-sign-rf10 (query)                    84.11       700.21       784.32       0.3927          1.0844            1.0833         3.05
ExhaustiveBinary-512-sign-rf20 (query)                    84.11     1_043.31     1_127.41       0.5336          1.0464            1.0444         3.05
ExhaustiveBinary-512-sign (self)                          84.11     2_237.14     2_321.25       0.4063          1.0885            1.0916         3.05
IVF-Binary-256-nl158-np7-rf0-random (query)              546.87        72.42       619.29       0.0803          1.4710            1.4819         2.34
IVF-Binary-256-nl158-np12-rf0-random (query)             546.87        77.30       624.16       0.0803          1.4711            1.4820         2.34
IVF-Binary-256-nl158-np17-rf0-random (query)             546.87        82.76       629.62       0.0803          1.4711            1.4820         2.34
IVF-Binary-256-nl158-np7-rf10-random (query)             546.87       183.27       730.14       0.3097          1.1243            1.1184         2.34
IVF-Binary-256-nl158-np7-rf20-random (query)             546.87       241.21       788.08       0.4329          1.0766            1.0678         2.34
IVF-Binary-256-nl158-np12-rf10-random (query)            546.87       151.44       698.31       0.3094          1.1243            1.1184         2.34
IVF-Binary-256-nl158-np12-rf20-random (query)            546.87       243.49       790.36       0.4326          1.0766            1.0678         2.34
IVF-Binary-256-nl158-np17-rf10-random (query)            546.87       154.50       701.36       0.3094          1.1243            1.1184         2.34
IVF-Binary-256-nl158-np17-rf20-random (query)            546.87       249.11       795.98       0.4326          1.0766            1.0678         2.34
IVF-Binary-256-nl158-random (self)                       546.87       297.44       844.30       0.3294          1.1234            1.1215         2.34
IVF-Binary-256-nl223-np11-rf0-random (query)             361.89        70.71       432.60       0.0864          1.4571            1.4649         2.46
IVF-Binary-256-nl223-np14-rf0-random (query)             361.89        71.62       433.51       0.0864          1.4571            1.4649         2.46
IVF-Binary-256-nl223-np21-rf0-random (query)             361.89        73.80       435.69       0.0864          1.4571            1.4649         2.46
IVF-Binary-256-nl223-np11-rf10-random (query)            361.89       153.55       515.44       0.3210          1.1178            1.1110         2.46
IVF-Binary-256-nl223-np11-rf20-random (query)            361.89       243.73       605.62       0.4453          1.0725            1.0641         2.46
IVF-Binary-256-nl223-np14-rf10-random (query)            361.89       151.15       513.04       0.3209          1.1178            1.1110         2.46
IVF-Binary-256-nl223-np14-rf20-random (query)            361.89       254.14       616.03       0.4452          1.0725            1.0641         2.46
IVF-Binary-256-nl223-np21-rf10-random (query)            361.89       153.74       515.63       0.3209          1.1178            1.1110         2.46
IVF-Binary-256-nl223-np21-rf20-random (query)            361.89       246.37       608.26       0.4451          1.0725            1.0641         2.46
IVF-Binary-256-nl223-random (self)                       361.89       307.55       669.44       0.3394          1.1177            1.1162         2.46
IVF-Binary-256-nl316-np15-rf0-random (query)             389.89        82.14       472.03       0.0939          1.4392            1.4433         2.65
IVF-Binary-256-nl316-np17-rf0-random (query)             389.89        78.83       468.72       0.0939          1.4392            1.4433         2.65
IVF-Binary-256-nl316-np25-rf0-random (query)             389.89        83.57       473.46       0.0939          1.4392            1.4433         2.65
IVF-Binary-256-nl316-np15-rf10-random (query)            389.89       161.22       551.10       0.3359          1.1090            1.1039         2.65
IVF-Binary-256-nl316-np15-rf20-random (query)            389.89       294.43       684.32       0.4642          1.0651            1.0594         2.65
IVF-Binary-256-nl316-np17-rf10-random (query)            389.89       175.46       565.35       0.3358          1.1090            1.1039         2.65
IVF-Binary-256-nl316-np17-rf20-random (query)            389.89       275.23       665.12       0.4641          1.0651            1.0594         2.65
IVF-Binary-256-nl316-np25-rf10-random (query)            389.89       182.65       572.54       0.3358          1.1090            1.1039         2.65
IVF-Binary-256-nl316-np25-rf20-random (query)            389.89       266.21       656.10       0.4640          1.0651            1.0594         2.65
IVF-Binary-256-nl316-random (self)                       389.89       348.32       738.21       0.3546          1.1076            1.1101         2.65
IVF-Binary-256-nl158-np7-rf0-pca (query)                 675.88        65.45       741.33       0.0794          1.4745            1.4850         2.34
IVF-Binary-256-nl158-np12-rf0-pca (query)                675.88        69.83       745.71       0.0794          1.4746            1.4850         2.34
IVF-Binary-256-nl158-np17-rf0-pca (query)                675.88        70.24       746.12       0.0794          1.4746            1.4850         2.34
IVF-Binary-256-nl158-np7-rf10-pca (query)                675.88       149.72       825.59       0.3112          1.1223            1.1160         2.34
IVF-Binary-256-nl158-np7-rf20-pca (query)                675.88       251.74       927.61       0.4339          1.0751            1.0673         2.34
IVF-Binary-256-nl158-np12-rf10-pca (query)               675.88       154.94       830.82       0.3110          1.1224            1.1160         2.34
IVF-Binary-256-nl158-np12-rf20-pca (query)               675.88       240.16       916.04       0.4334          1.0751            1.0673         2.34
IVF-Binary-256-nl158-np17-rf10-pca (query)               675.88       153.46       829.33       0.3110          1.1224            1.1160         2.34
IVF-Binary-256-nl158-np17-rf20-pca (query)               675.88       242.49       918.37       0.4334          1.0751            1.0673         2.34
IVF-Binary-256-nl158-pca (self)                          675.88       291.64       967.52       0.3299          1.1214            1.1216         2.34
IVF-Binary-256-nl223-np11-rf0-pca (query)                496.13        70.59       566.72       0.0856          1.4582            1.4654         2.46
IVF-Binary-256-nl223-np14-rf0-pca (query)                496.13        71.71       567.85       0.0856          1.4583            1.4654         2.46
IVF-Binary-256-nl223-np21-rf0-pca (query)                496.13        79.08       575.22       0.0856          1.4583            1.4654         2.46
IVF-Binary-256-nl223-np11-rf10-pca (query)               496.13       158.24       654.37       0.3255          1.1136            1.1084         2.46
IVF-Binary-256-nl223-np11-rf20-pca (query)               496.13       244.98       741.12       0.4490          1.0696            1.0626         2.46
IVF-Binary-256-nl223-np14-rf10-pca (query)               496.13       155.25       651.39       0.3253          1.1137            1.1084         2.46
IVF-Binary-256-nl223-np14-rf20-pca (query)               496.13       272.86       768.99       0.4488          1.0696            1.0626         2.46
IVF-Binary-256-nl223-np21-rf10-pca (query)               496.13       159.53       655.66       0.3253          1.1137            1.1084         2.46
IVF-Binary-256-nl223-np21-rf20-pca (query)               496.13       251.63       747.77       0.4488          1.0696            1.0626         2.46
IVF-Binary-256-nl223-pca (self)                          496.13       352.11       848.25       0.3435          1.1121            1.1151         2.46
IVF-Binary-256-nl316-np15-rf0-pca (query)                467.25        78.11       545.36       0.0943          1.4379            1.4397         2.65
IVF-Binary-256-nl316-np17-rf0-pca (query)                467.25        78.89       546.15       0.0943          1.4380            1.4397         2.65
IVF-Binary-256-nl316-np25-rf0-pca (query)                467.25        81.45       548.70       0.0943          1.4380            1.4397         2.65
IVF-Binary-256-nl316-np15-rf10-pca (query)               467.25       160.97       628.22       0.3383          1.1069            1.1014         2.65
IVF-Binary-256-nl316-np15-rf20-pca (query)               467.25       252.10       719.36       0.4601          1.0666            1.0601         2.65
IVF-Binary-256-nl316-np17-rf10-pca (query)               467.25       161.91       629.16       0.3383          1.1069            1.1014         2.65
IVF-Binary-256-nl316-np17-rf20-pca (query)               467.25       267.22       734.47       0.4601          1.0666            1.0601         2.65
IVF-Binary-256-nl316-np25-rf10-pca (query)               467.25       167.34       634.59       0.3383          1.1069            1.1014         2.65
IVF-Binary-256-nl316-np25-rf20-pca (query)               467.25       252.86       720.11       0.4600          1.0666            1.0601         2.65
IVF-Binary-256-nl316-pca (self)                          467.25       335.86       803.11       0.3564          1.1050            1.1086         2.65
IVF-Binary-512-nl158-np7-rf0-random (query)              720.33        90.42       810.75       0.1157          1.3967            1.4064         4.36
IVF-Binary-512-nl158-np12-rf0-random (query)             720.33        95.09       815.42       0.1157          1.3967            1.4064         4.36
IVF-Binary-512-nl158-np17-rf0-random (query)             720.33        97.50       817.84       0.1157          1.3967            1.4064         4.36
IVF-Binary-512-nl158-np7-rf10-random (query)             720.33       179.82       900.15       0.3762          1.0906            1.0900         4.36
IVF-Binary-512-nl158-np7-rf20-random (query)             720.33       270.95       991.29       0.5048          1.0526            1.0505         4.36
IVF-Binary-512-nl158-np12-rf10-random (query)            720.33       185.09       905.43       0.3761          1.0906            1.0900         4.36
IVF-Binary-512-nl158-np12-rf20-random (query)            720.33       277.68       998.02       0.5047          1.0526            1.0505         4.36
IVF-Binary-512-nl158-np17-rf10-random (query)            720.33       196.28       916.61       0.3761          1.0906            1.0900         4.36
IVF-Binary-512-nl158-np17-rf20-random (query)            720.33       281.13     1_001.47       0.5047          1.0526            1.0505         4.36
IVF-Binary-512-nl158-random (self)                       720.33       439.06     1_159.40       0.3923          1.0928            1.0976         4.36
IVF-Binary-512-nl223-np11-rf0-random (query)             412.02        98.38       510.40       0.1199          1.3890            1.3964         4.49
IVF-Binary-512-nl223-np14-rf0-random (query)             412.02        98.79       510.81       0.1199          1.3890            1.3964         4.49
IVF-Binary-512-nl223-np21-rf0-random (query)             412.02       106.86       518.88       0.1199          1.3890            1.3964         4.49
IVF-Binary-512-nl223-np11-rf10-random (query)            412.02       182.94       594.96       0.3824          1.0882            1.0877         4.49
IVF-Binary-512-nl223-np11-rf20-random (query)            412.02       278.02       690.04       0.5105          1.0513            1.0495         4.49
IVF-Binary-512-nl223-np14-rf10-random (query)            412.02       185.86       597.88       0.3824          1.0882            1.0877         4.49
IVF-Binary-512-nl223-np14-rf20-random (query)            412.02       280.12       692.14       0.5104          1.0513            1.0495         4.49
IVF-Binary-512-nl223-np21-rf10-random (query)            412.02       186.33       598.35       0.3824          1.0882            1.0877         4.49
IVF-Binary-512-nl223-np21-rf20-random (query)            412.02       288.19       700.21       0.5104          1.0513            1.0495         4.49
IVF-Binary-512-nl223-random (self)                       412.02       436.42       848.44       0.3975          1.0909            1.0956         4.49
IVF-Binary-512-nl316-np15-rf0-random (query)             454.08       103.93       558.01       0.1243          1.3792            1.3845         4.67
IVF-Binary-512-nl316-np17-rf0-random (query)             454.08       104.61       558.69       0.1243          1.3792            1.3845         4.67
IVF-Binary-512-nl316-np25-rf0-random (query)             454.08       107.46       561.54       0.1243          1.3792            1.3845         4.67
IVF-Binary-512-nl316-np15-rf10-random (query)            454.08       200.54       654.63       0.3890          1.0856            1.0851         4.67
IVF-Binary-512-nl316-np15-rf20-random (query)            454.08       288.74       742.82       0.5169          1.0501            1.0480         4.67
IVF-Binary-512-nl316-np17-rf10-random (query)            454.08       189.33       643.41       0.3890          1.0856            1.0851         4.67
IVF-Binary-512-nl316-np17-rf20-random (query)            454.08       281.37       735.45       0.5168          1.0501            1.0480         4.67
IVF-Binary-512-nl316-np25-rf10-random (query)            454.08       193.06       647.14       0.3890          1.0856            1.0851         4.67
IVF-Binary-512-nl316-np25-rf20-random (query)            454.08       293.12       747.20       0.5168          1.0501            1.0480         4.67
IVF-Binary-512-nl316-random (self)                       454.08       453.75       907.83       0.4038          1.0884            1.0931         4.67
IVF-Binary-512-nl158-np7-rf0-pca (query)                 720.08        92.88       812.96       0.1114          1.4053            1.4158         4.36
IVF-Binary-512-nl158-np12-rf0-pca (query)                720.08        95.11       815.19       0.1114          1.4053            1.4158         4.36
IVF-Binary-512-nl158-np17-rf0-pca (query)                720.08        99.60       819.68       0.1114          1.4053            1.4158         4.36
IVF-Binary-512-nl158-np7-rf10-pca (query)                720.08       179.15       899.24       0.3659          1.0952            1.0929         4.36
IVF-Binary-512-nl158-np7-rf20-pca (query)                720.08       267.25       987.33       0.4923          1.0562            1.0532         4.36
IVF-Binary-512-nl158-np12-rf10-pca (query)               720.08       180.36       900.45       0.3659          1.0952            1.0929         4.36
IVF-Binary-512-nl158-np12-rf20-pca (query)               720.08       270.20       990.28       0.4922          1.0562            1.0532         4.36
IVF-Binary-512-nl158-np17-rf10-pca (query)               720.08       186.58       906.67       0.3659          1.0952            1.0929         4.36
IVF-Binary-512-nl158-np17-rf20-pca (query)               720.08       299.75     1_019.83       0.4922          1.0562            1.0532         4.36
IVF-Binary-512-nl158-pca (self)                          720.08       422.96     1_143.04       0.3830          1.0961            1.1014         4.36
IVF-Binary-512-nl223-np11-rf0-pca (query)                498.38        97.63       596.01       0.1165          1.3954            1.4036         4.49
IVF-Binary-512-nl223-np14-rf0-pca (query)                498.38       101.42       599.80       0.1165          1.3954            1.4036         4.49
IVF-Binary-512-nl223-np21-rf0-pca (query)                498.38       105.61       603.99       0.1165          1.3954            1.4036         4.49
IVF-Binary-512-nl223-np11-rf10-pca (query)               498.38       184.71       683.08       0.3727          1.0920            1.0903         4.49
IVF-Binary-512-nl223-np11-rf20-pca (query)               498.38       282.57       780.95       0.5003          1.0542            1.0515         4.49
IVF-Binary-512-nl223-np14-rf10-pca (query)               498.38       185.45       683.82       0.3727          1.0920            1.0903         4.49
IVF-Binary-512-nl223-np14-rf20-pca (query)               498.38       277.16       775.54       0.5002          1.0542            1.0515         4.49
IVF-Binary-512-nl223-np21-rf10-pca (query)               498.38       186.16       684.54       0.3727          1.0920            1.0903         4.49
IVF-Binary-512-nl223-np21-rf20-pca (query)               498.38       280.09       778.47       0.5002          1.0542            1.0515         4.49
IVF-Binary-512-nl223-pca (self)                          498.38       439.62       938.00       0.3895          1.0936            1.0987         4.49
IVF-Binary-512-nl316-np15-rf0-pca (query)                567.13       104.60       671.73       0.1211          1.3849            1.3913         4.67
IVF-Binary-512-nl316-np17-rf0-pca (query)                567.13       105.41       672.54       0.1211          1.3849            1.3913         4.67
IVF-Binary-512-nl316-np25-rf0-pca (query)                567.13       110.91       678.04       0.1211          1.3849            1.3913         4.67
IVF-Binary-512-nl316-np15-rf10-pca (query)               567.13       190.75       757.89       0.3797          1.0890            1.0878         4.67
IVF-Binary-512-nl316-np15-rf20-pca (query)               567.13       283.32       850.46       0.5070          1.0525            1.0502         4.67
IVF-Binary-512-nl316-np17-rf10-pca (query)               567.13       189.50       756.63       0.3797          1.0890            1.0878         4.67
IVF-Binary-512-nl316-np17-rf20-pca (query)               567.13       283.14       850.27       0.5070          1.0525            1.0502         4.67
IVF-Binary-512-nl316-np25-rf10-pca (query)               567.13       193.38       760.52       0.3797          1.0890            1.0878         4.67
IVF-Binary-512-nl316-np25-rf20-pca (query)               567.13       286.69       853.82       0.5070          1.0525            1.0502         4.67
IVF-Binary-512-nl316-pca (self)                          567.13       459.88     1_027.01       0.3954          1.0912            1.0960         4.67
IVF-Binary-1024-nl158-np7-rf0-random (query)             685.57       147.33       832.90       0.1619          1.3200            1.3286         8.42
IVF-Binary-1024-nl158-np12-rf0-random (query)            685.57       160.09       845.67       0.1619          1.3200            1.3286         8.42
IVF-Binary-1024-nl158-np17-rf0-random (query)            685.57       155.35       840.93       0.1619          1.3200            1.3286         8.42
IVF-Binary-1024-nl158-np7-rf10-random (query)            685.57       229.86       915.43       0.4483          1.0651            1.0669         8.42
IVF-Binary-1024-nl158-np7-rf20-random (query)            685.57       329.65     1_015.22       0.5855          1.0365            1.0358         8.42
IVF-Binary-1024-nl158-np12-rf10-random (query)           685.57       235.50       921.07       0.4483          1.0651            1.0669         8.42
IVF-Binary-1024-nl158-np12-rf20-random (query)           685.57       341.86     1_027.43       0.5855          1.0365            1.0358         8.42
IVF-Binary-1024-nl158-np17-rf10-random (query)           685.57       241.78       927.36       0.4483          1.0651            1.0669         8.42
IVF-Binary-1024-nl158-np17-rf20-random (query)           685.57       345.58     1_031.16       0.5855          1.0365            1.0358         8.42
IVF-Binary-1024-nl158-random (self)                      685.57       633.90     1_319.48       0.4629          1.0704            1.0733         8.42
IVF-Binary-1024-nl223-np11-rf0-random (query)            487.64       152.02       639.66       0.1637          1.3169            1.3260         8.54
IVF-Binary-1024-nl223-np14-rf0-random (query)            487.64       152.42       640.06       0.1637          1.3169            1.3260         8.54
IVF-Binary-1024-nl223-np21-rf0-random (query)            487.64       158.62       646.26       0.1637          1.3169            1.3260         8.54
IVF-Binary-1024-nl223-np11-rf10-random (query)           487.64       244.95       732.59       0.4516          1.0643            1.0661         8.54
IVF-Binary-1024-nl223-np11-rf20-random (query)           487.64       350.71       838.35       0.5885          1.0359            1.0353         8.54
IVF-Binary-1024-nl223-np14-rf10-random (query)           487.64       243.09       730.73       0.4516          1.0643            1.0661         8.54
IVF-Binary-1024-nl223-np14-rf20-random (query)           487.64       346.69       834.33       0.5885          1.0359            1.0353         8.54
IVF-Binary-1024-nl223-np21-rf10-random (query)           487.64       252.86       740.50       0.4516          1.0643            1.0661         8.54
IVF-Binary-1024-nl223-np21-rf20-random (query)           487.64       361.69       849.33       0.5885          1.0359            1.0353         8.54
IVF-Binary-1024-nl223-random (self)                      487.64       650.26     1_137.90       0.4664          1.0695            1.0722         8.54
IVF-Binary-1024-nl316-np15-rf0-random (query)            551.31       159.13       710.44       0.1655          1.3135            1.3227         8.72
IVF-Binary-1024-nl316-np17-rf0-random (query)            551.31       159.97       711.28       0.1655          1.3135            1.3227         8.72
IVF-Binary-1024-nl316-np25-rf0-random (query)            551.31       165.07       716.39       0.1655          1.3135            1.3227         8.72
IVF-Binary-1024-nl316-np15-rf10-random (query)           551.31       254.95       806.26       0.4555          1.0633            1.0652         8.72
IVF-Binary-1024-nl316-np15-rf20-random (query)           551.31       345.41       896.72       0.5912          1.0355            1.0347         8.72
IVF-Binary-1024-nl316-np17-rf10-random (query)           551.31       255.18       806.50       0.4555          1.0633            1.0652         8.72
IVF-Binary-1024-nl316-np17-rf20-random (query)           551.31       368.08       919.40       0.5912          1.0355            1.0347         8.72
IVF-Binary-1024-nl316-np25-rf10-random (query)           551.31       267.73       819.04       0.4555          1.0633            1.0652         8.72
IVF-Binary-1024-nl316-np25-rf20-random (query)           551.31       358.74       910.05       0.5912          1.0355            1.0347         8.72
IVF-Binary-1024-nl316-random (self)                      551.31       675.49     1_226.80       0.4694          1.0686            1.0714         8.72
IVF-Binary-1024-nl158-np7-rf0-pca (query)                768.77       147.24       916.01       0.1619          1.3203            1.3307         8.42
IVF-Binary-1024-nl158-np12-rf0-pca (query)               768.77       148.07       916.84       0.1619          1.3203            1.3307         8.42
IVF-Binary-1024-nl158-np17-rf0-pca (query)               768.77       152.81       921.58       0.1619          1.3203            1.3307         8.42
IVF-Binary-1024-nl158-np7-rf10-pca (query)               768.77       233.85     1_002.63       0.4478          1.0649            1.0672         8.42
IVF-Binary-1024-nl158-np7-rf20-pca (query)               768.77       331.91     1_100.68       0.5838          1.0365            1.0358         8.42
IVF-Binary-1024-nl158-np12-rf10-pca (query)              768.77       235.64     1_004.41       0.4478          1.0649            1.0672         8.42
IVF-Binary-1024-nl158-np12-rf20-pca (query)              768.77       346.03     1_114.81       0.5838          1.0365            1.0358         8.42
IVF-Binary-1024-nl158-np17-rf10-pca (query)              768.77       240.69     1_009.46       0.4478          1.0649            1.0672         8.42
IVF-Binary-1024-nl158-np17-rf20-pca (query)              768.77       342.88     1_111.65       0.5838          1.0365            1.0358         8.42
IVF-Binary-1024-nl158-pca (self)                         768.77       640.21     1_408.98       0.4611          1.0708            1.0739         8.42
IVF-Binary-1024-nl223-np11-rf0-pca (query)               538.25       152.21       690.46       0.1642          1.3165            1.3271         8.54
IVF-Binary-1024-nl223-np14-rf0-pca (query)               538.25       151.63       689.88       0.1642          1.3165            1.3271         8.54
IVF-Binary-1024-nl223-np21-rf0-pca (query)               538.25       158.04       696.29       0.1642          1.3165            1.3271         8.54
IVF-Binary-1024-nl223-np11-rf10-pca (query)              538.25       238.78       777.03       0.4509          1.0640            1.0665         8.54
IVF-Binary-1024-nl223-np11-rf20-pca (query)              538.25       338.70       876.95       0.5863          1.0361            1.0356         8.54
IVF-Binary-1024-nl223-np14-rf10-pca (query)              538.25       245.23       783.48       0.4509          1.0640            1.0665         8.54
IVF-Binary-1024-nl223-np14-rf20-pca (query)              538.25       338.69       876.94       0.5863          1.0361            1.0356         8.54
IVF-Binary-1024-nl223-np21-rf10-pca (query)              538.25       245.77       784.02       0.4509          1.0640            1.0665         8.54
IVF-Binary-1024-nl223-np21-rf20-pca (query)              538.25       360.19       898.44       0.5863          1.0361            1.0356         8.54
IVF-Binary-1024-nl223-pca (self)                         538.25       639.81     1_178.06       0.4642          1.0699            1.0728         8.54
IVF-Binary-1024-nl316-np15-rf0-pca (query)               582.24       158.82       741.06       0.1662          1.3128            1.3236         8.72
IVF-Binary-1024-nl316-np17-rf0-pca (query)               582.24       156.74       738.98       0.1662          1.3128            1.3236         8.72
IVF-Binary-1024-nl316-np25-rf0-pca (query)               582.24       165.14       747.39       0.1662          1.3128            1.3236         8.72
IVF-Binary-1024-nl316-np15-rf10-pca (query)              582.24       248.29       830.53       0.4540          1.0631            1.0656         8.72
IVF-Binary-1024-nl316-np15-rf20-pca (query)              582.24       345.50       927.74       0.5899          1.0355            1.0352         8.72
IVF-Binary-1024-nl316-np17-rf10-pca (query)              582.24       247.79       830.03       0.4540          1.0631            1.0656         8.72
IVF-Binary-1024-nl316-np17-rf20-pca (query)              582.24       347.32       929.56       0.5899          1.0355            1.0352         8.72
IVF-Binary-1024-nl316-np25-rf10-pca (query)              582.24       260.36       842.60       0.4540          1.0631            1.0656         8.72
IVF-Binary-1024-nl316-np25-rf20-pca (query)              582.24       360.72       942.96       0.5899          1.0355            1.0352         8.72
IVF-Binary-1024-nl316-pca (self)                         582.24       683.19     1_265.43       0.4672          1.0690            1.0721         8.72
IVF-Binary-512-nl158-np7-rf0-sign (query)                499.99       256.93       756.92       0.1293          1.3812            1.3873         3.36
IVF-Binary-512-nl158-np12-rf0-sign (query)               499.99       256.87       756.86       0.1293          1.3812            1.3873         3.36
IVF-Binary-512-nl158-np17-rf0-sign (query)               499.99       259.63       759.62       0.1293          1.3812            1.3873         3.36
IVF-Binary-512-nl158-np7-rf10-sign (query)               499.99       313.67       813.66       0.3957          1.0833            1.0825         3.36
IVF-Binary-512-nl158-np7-rf20-sign (query)               499.99       561.04     1_061.03       0.5350          1.0460            1.0443         3.36
IVF-Binary-512-nl158-np12-rf10-sign (query)              499.99       317.31       817.30       0.3956          1.0833            1.0825         3.36
IVF-Binary-512-nl158-np12-rf20-sign (query)              499.99       564.73     1_064.72       0.5350          1.0460            1.0443         3.36
IVF-Binary-512-nl158-np17-rf10-sign (query)              499.99       321.90       821.89       0.3956          1.0833            1.0825         3.36
IVF-Binary-512-nl158-np17-rf20-sign (query)              499.99       581.78     1_081.77       0.5350          1.0460            1.0443         3.36
IVF-Binary-512-nl158-sign (self)                         499.99       869.37     1_369.36       0.4088          1.0877            1.0910         3.36
IVF-Binary-512-nl223-np11-rf0-sign (query)               266.58       256.29       522.87       0.1294          1.3807            1.3868         3.49
IVF-Binary-512-nl223-np14-rf0-sign (query)               266.58       259.43       526.01       0.1294          1.3807            1.3868         3.49
IVF-Binary-512-nl223-np21-rf0-sign (query)               266.58       262.25       528.83       0.1294          1.3807            1.3868         3.49
IVF-Binary-512-nl223-np11-rf10-sign (query)              266.58       318.80       585.38       0.3980          1.0823            1.0820         3.49
IVF-Binary-512-nl223-np11-rf20-sign (query)              266.58       563.57       830.15       0.5369          1.0456            1.0440         3.49
IVF-Binary-512-nl223-np14-rf10-sign (query)              266.58       319.41       585.99       0.3980          1.0823            1.0820         3.49
IVF-Binary-512-nl223-np14-rf20-sign (query)              266.58       567.31       833.89       0.5369          1.0456            1.0440         3.49
IVF-Binary-512-nl223-np21-rf10-sign (query)              266.58       334.95       601.53       0.3980          1.0823            1.0820         3.49
IVF-Binary-512-nl223-np21-rf20-sign (query)              266.58       572.89       839.47       0.5369          1.0456            1.0440         3.49
IVF-Binary-512-nl223-sign (self)                         266.58       875.65     1_142.23       0.4111          1.0869            1.0902         3.49
IVF-Binary-512-nl316-np15-rf0-sign (query)               313.77       262.96       576.72       0.1294          1.3806            1.3862         3.67
IVF-Binary-512-nl316-np17-rf0-sign (query)               313.77       265.85       579.62       0.1294          1.3806            1.3862         3.67
IVF-Binary-512-nl316-np25-rf0-sign (query)               313.77       271.10       584.87       0.1294          1.3806            1.3862         3.67
IVF-Binary-512-nl316-np15-rf10-sign (query)              313.77       328.32       642.08       0.4004          1.0812            1.0811         3.67
IVF-Binary-512-nl316-np15-rf20-sign (query)              313.77       575.73       889.50       0.5387          1.0452            1.0436         3.67
IVF-Binary-512-nl316-np17-rf10-sign (query)              313.77       327.12       640.89       0.4004          1.0812            1.0811         3.67
IVF-Binary-512-nl316-np17-rf20-sign (query)              313.77       585.08       898.85       0.5387          1.0452            1.0436         3.67
IVF-Binary-512-nl316-np25-rf10-sign (query)              313.77       332.51       646.28       0.4004          1.0812            1.0811         3.67
IVF-Binary-512-nl316-np25-rf20-sign (query)              313.77       579.47       893.24       0.5387          1.0452            1.0436         3.67
IVF-Binary-512-nl316-sign (self)                         313.77       892.79     1_206.56       0.4138          1.0859            1.0894         3.67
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
Benchmark: 50k samples, 768D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.50     1_906.67     2_006.17       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.50     6_361.38     6_460.88       1.0000          1.0000            1.0000       146.48
ExhaustiveBinary-256-random_no_rr (query)                185.58       285.99       471.56       0.0662          1.3769            1.3786         2.28
ExhaustiveBinary-256-random-rf10 (query)                 185.58       414.35       599.92       0.2741          1.1112            1.1017         2.28
ExhaustiveBinary-256-random-rf20 (query)                 185.58       548.42       734.00       0.3877          1.0706            1.0590         2.28
ExhaustiveBinary-256-random (self)                       185.58     1_275.21     1_460.79       0.2874          1.1077            1.0994         2.28
ExhaustiveBinary-256-pca_no_rr (query)                   379.28       275.89       655.17       0.0653          1.3793            1.3770         2.28
ExhaustiveBinary-256-pca-rf10 (query)                    379.28       421.40       800.67       0.2701          1.1138            1.1018         2.28
ExhaustiveBinary-256-pca-rf20 (query)                    379.28       553.57       932.85       0.3852          1.0726            1.0585         2.28
ExhaustiveBinary-256-pca (self)                          379.28     1_276.11     1_655.39       0.2820          1.1100            1.0990         2.28
ExhaustiveBinary-512-random_no_rr (query)                294.42       413.91       708.33       0.0934          1.3249            1.3316         4.55
ExhaustiveBinary-512-random-rf10 (query)                 294.42       553.53       847.95       0.3220          1.0860            1.0806         4.55
ExhaustiveBinary-512-random-rf20 (query)                 294.42       703.27       997.69       0.4345          1.0527            1.0485         4.55
ExhaustiveBinary-512-random (self)                       294.42     1_773.64     2_068.06       0.3344          1.0826            1.0842         4.55
ExhaustiveBinary-512-pca_no_rr (query)                   484.97       409.07       894.04       0.0951          1.3226            1.3263         4.55
ExhaustiveBinary-512-pca-rf10 (query)                    484.97       550.34     1_035.31       0.3246          1.0847            1.0788         4.55
ExhaustiveBinary-512-pca-rf20 (query)                    484.97       698.45     1_183.42       0.4400          1.0517            1.0468         4.55
ExhaustiveBinary-512-pca (self)                          484.97     1_749.45     2_234.41       0.3361          1.0819            1.0825         4.55
ExhaustiveBinary-1024-random_no_rr (query)               494.02       618.66     1_112.68       0.1319          1.2685            1.2723         9.11
ExhaustiveBinary-1024-random-rf10 (query)                494.02       779.22     1_273.23       0.3742          1.0644            1.0666         9.11
ExhaustiveBinary-1024-random-rf20 (query)                494.02       951.28     1_445.30       0.4906          1.0386            1.0390         9.11
ExhaustiveBinary-1024-random (self)                      494.02     2_551.44     3_045.46       0.3823          1.0666            1.0715         9.11
ExhaustiveBinary-1024-pca_no_rr (query)                  684.85       629.02     1_313.87       0.1355          1.2623            1.2651         9.11
ExhaustiveBinary-1024-pca-rf10 (query)                   684.85       790.34     1_475.19       0.3804          1.0622            1.0643         9.11
ExhaustiveBinary-1024-pca-rf20 (query)                   684.85       964.78     1_649.63       0.4993          1.0369            1.0374         9.11
ExhaustiveBinary-1024-pca (self)                         684.85     2_592.07     3_276.92       0.3870          1.0651            1.0695         9.11
ExhaustiveBinary-768-sign_no_rr (query)                  127.50       809.38       936.88       0.1284          1.2822            1.2821         4.58
ExhaustiveBinary-768-sign-rf10 (query)                   127.50       882.57     1_010.07       0.3618          1.0706            1.0699         4.58
ExhaustiveBinary-768-sign-rf20 (query)                   127.50     1_369.60     1_497.10       0.4847          1.0407            1.0395         4.58
ExhaustiveBinary-768-sign (self)                         127.50     2_854.87     2_982.37       0.3694          1.0716            1.0747         4.58
IVF-Binary-256-nl158-np7-rf0-random (query)              784.27        93.59       877.86       0.0716          1.3655            1.3719         2.74
IVF-Binary-256-nl158-np12-rf0-random (query)             784.27        95.09       879.36       0.0716          1.3656            1.3719         2.74
IVF-Binary-256-nl158-np17-rf0-random (query)             784.27       101.76       886.03       0.0716          1.3656            1.3719         2.74
IVF-Binary-256-nl158-np7-rf10-random (query)             784.27       187.36       971.63       0.2857          1.1052            1.0969         2.74
IVF-Binary-256-nl158-np7-rf20-random (query)             784.27       290.81     1_075.08       0.3990          1.0658            1.0567         2.74
IVF-Binary-256-nl158-np12-rf10-random (query)            784.27       188.39       972.66       0.2856          1.1052            1.0969         2.74
IVF-Binary-256-nl158-np12-rf20-random (query)            784.27       300.52     1_084.79       0.3986          1.0659            1.0567         2.74
IVF-Binary-256-nl158-np17-rf10-random (query)            784.27       183.88       968.15       0.2856          1.1052            1.0969         2.74
IVF-Binary-256-nl158-np17-rf20-random (query)            784.27       297.68     1_081.95       0.3986          1.0659            1.0567         2.74
IVF-Binary-256-nl158-random (self)                       784.27       372.55     1_156.82       0.2991          1.1015            1.0963         2.74
IVF-Binary-256-nl223-np11-rf0-random (query)             437.28        89.91       527.19       0.0767          1.3556            1.3613         2.93
IVF-Binary-256-nl223-np14-rf0-random (query)             437.28        91.54       528.82       0.0766          1.3556            1.3613         2.93
IVF-Binary-256-nl223-np21-rf0-random (query)             437.28        94.00       531.27       0.0766          1.3556            1.3613         2.93
IVF-Binary-256-nl223-np11-rf10-random (query)            437.28       193.30       630.58       0.2997          1.0966            1.0891         2.93
IVF-Binary-256-nl223-np11-rf20-random (query)            437.28       302.75       740.03       0.4133          1.0600            1.0531         2.93
IVF-Binary-256-nl223-np14-rf10-random (query)            437.28       195.71       632.99       0.2997          1.0966            1.0891         2.93
IVF-Binary-256-nl223-np14-rf20-random (query)            437.28       303.81       741.08       0.4132          1.0600            1.0531         2.93
IVF-Binary-256-nl223-np21-rf10-random (query)            437.28       193.40       630.68       0.2997          1.0966            1.0891         2.93
IVF-Binary-256-nl223-np21-rf20-random (query)            437.28       306.65       743.93       0.4132          1.0600            1.0531         2.93
IVF-Binary-256-nl223-random (self)                       437.28       421.91       859.19       0.3130          1.0920            1.0906         2.93
IVF-Binary-256-nl316-np15-rf0-random (query)             505.93       101.10       607.04       0.0842          1.3401            1.3418         3.21
IVF-Binary-256-nl316-np17-rf0-random (query)             505.93        99.93       605.87       0.0842          1.3401            1.3418         3.21
IVF-Binary-256-nl316-np25-rf0-random (query)             505.93       101.56       607.49       0.0842          1.3401            1.3418         3.21
IVF-Binary-256-nl316-np15-rf10-random (query)            505.93       202.62       708.56       0.3158          1.0872            1.0819         3.21
IVF-Binary-256-nl316-np15-rf20-random (query)            505.93       313.73       819.67       0.4294          1.0546            1.0494         3.21
IVF-Binary-256-nl316-np17-rf10-random (query)            505.93       200.55       706.49       0.3157          1.0872            1.0819         3.21
IVF-Binary-256-nl316-np17-rf20-random (query)            505.93       312.77       818.70       0.4293          1.0546            1.0494         3.21
IVF-Binary-256-nl316-np25-rf10-random (query)            505.93       203.00       708.94       0.3157          1.0872            1.0819         3.21
IVF-Binary-256-nl316-np25-rf20-random (query)            505.93       317.55       823.48       0.4293          1.0547            1.0494         3.21
IVF-Binary-256-nl316-random (self)                       505.93       437.10       943.03       0.3296          1.0820            1.0840         3.21
IVF-Binary-256-nl158-np7-rf0-pca (query)                 968.96        81.24     1_050.20       0.0706          1.3666            1.3700         2.74
IVF-Binary-256-nl158-np12-rf0-pca (query)                968.96        84.31     1_053.28       0.0706          1.3667            1.3700         2.74
IVF-Binary-256-nl158-np17-rf0-pca (query)                968.96        86.45     1_055.41       0.0706          1.3667            1.3700         2.74
IVF-Binary-256-nl158-np7-rf10-pca (query)                968.96       186.21     1_155.17       0.2826          1.1062            1.0963         2.74
IVF-Binary-256-nl158-np7-rf20-pca (query)                968.96       292.32     1_261.28       0.3963          1.0673            1.0565         2.74
IVF-Binary-256-nl158-np12-rf10-pca (query)               968.96       185.10     1_154.06       0.2824          1.1063            1.0963         2.74
IVF-Binary-256-nl158-np12-rf20-pca (query)               968.96       296.60     1_265.56       0.3958          1.0673            1.0565         2.74
IVF-Binary-256-nl158-np17-rf10-pca (query)               968.96       196.09     1_165.05       0.2823          1.1063            1.0963         2.74
IVF-Binary-256-nl158-np17-rf20-pca (query)               968.96       296.43     1_265.39       0.3958          1.0673            1.0565         2.74
IVF-Binary-256-nl158-pca (self)                          968.96       377.48     1_346.44       0.2946          1.1018            1.0956         2.74
IVF-Binary-256-nl223-np11-rf0-pca (query)                631.02        90.22       721.25       0.0759          1.3561            1.3594         2.93
IVF-Binary-256-nl223-np14-rf0-pca (query)                631.02        92.90       723.92       0.0759          1.3561            1.3594         2.93
IVF-Binary-256-nl223-np21-rf0-pca (query)                631.02       100.66       731.68       0.0759          1.3561            1.3594         2.93
IVF-Binary-256-nl223-np11-rf10-pca (query)               631.02       192.46       823.48       0.2958          1.0975            1.0889         2.93
IVF-Binary-256-nl223-np11-rf20-pca (query)               631.02       301.66       932.68       0.4111          1.0605            1.0529         2.93
IVF-Binary-256-nl223-np14-rf10-pca (query)               631.02       191.04       822.06       0.2958          1.0975            1.0889         2.93
IVF-Binary-256-nl223-np14-rf20-pca (query)               631.02       305.20       936.22       0.4109          1.0605            1.0529         2.93
IVF-Binary-256-nl223-np21-rf10-pca (query)               631.02       194.49       825.52       0.2958          1.0975            1.0889         2.93
IVF-Binary-256-nl223-np21-rf20-pca (query)               631.02       307.20       938.22       0.4109          1.0605            1.0529         2.93
IVF-Binary-256-nl223-pca (self)                          631.02       403.78     1_034.80       0.3086          1.0922            1.0903         2.93
IVF-Binary-256-nl316-np15-rf0-pca (query)                724.26       102.09       826.35       0.0841          1.3410            1.3409         3.21
IVF-Binary-256-nl316-np17-rf0-pca (query)                724.26       101.39       825.64       0.0841          1.3410            1.3409         3.21
IVF-Binary-256-nl316-np25-rf0-pca (query)                724.26       103.55       827.80       0.0841          1.3410            1.3409         3.21
IVF-Binary-256-nl316-np15-rf10-pca (query)               724.26       208.09       932.35       0.3099          1.0899            1.0826         3.21
IVF-Binary-256-nl316-np15-rf20-pca (query)               724.26       314.91     1_039.16       0.4237          1.0569            1.0501         3.21
IVF-Binary-256-nl316-np17-rf10-pca (query)               724.26       201.07       925.32       0.3098          1.0899            1.0826         3.21
IVF-Binary-256-nl316-np17-rf20-pca (query)               724.26       313.89     1_038.15       0.4237          1.0569            1.0501         3.21
IVF-Binary-256-nl316-np25-rf10-pca (query)               724.26       205.99       930.24       0.3098          1.0899            1.0826         3.21
IVF-Binary-256-nl316-np25-rf20-pca (query)               724.26       319.14     1_043.40       0.4236          1.0569            1.0501         3.21
IVF-Binary-256-nl316-pca (self)                          724.26       451.35     1_175.60       0.3216          1.0842            1.0848         3.21
IVF-Binary-512-nl158-np7-rf0-random (query)              899.80       120.54     1_020.34       0.0971          1.3184            1.3252         5.02
IVF-Binary-512-nl158-np12-rf0-random (query)             899.80       122.61     1_022.40       0.0971          1.3184            1.3252         5.02
IVF-Binary-512-nl158-np17-rf0-random (query)             899.80       125.42     1_025.22       0.0971          1.3184            1.3252         5.02
IVF-Binary-512-nl158-np7-rf10-random (query)             899.80       225.68     1_125.48       0.3275          1.0834            1.0795         5.02
IVF-Binary-512-nl158-np7-rf20-random (query)             899.80       337.14     1_236.94       0.4393          1.0510            1.0479         5.02
IVF-Binary-512-nl158-np12-rf10-random (query)            899.80       224.67     1_124.47       0.3275          1.0834            1.0795         5.02
IVF-Binary-512-nl158-np12-rf20-random (query)            899.80       347.02     1_246.82       0.4393          1.0510            1.0479         5.02
IVF-Binary-512-nl158-np17-rf10-random (query)            899.80       228.15     1_127.95       0.3275          1.0834            1.0795         5.02
IVF-Binary-512-nl158-np17-rf20-random (query)            899.80       346.13     1_245.93       0.4393          1.0510            1.0479         5.02
IVF-Binary-512-nl158-random (self)                       899.80       542.33     1_442.13       0.3397          1.0801            1.0830         5.02
IVF-Binary-512-nl223-np11-rf0-random (query)             546.93       134.12       681.04       0.1021          1.3103            1.3128         5.21
IVF-Binary-512-nl223-np14-rf0-random (query)             546.93       131.78       678.71       0.1021          1.3103            1.3128         5.21
IVF-Binary-512-nl223-np21-rf0-random (query)             546.93       133.50       680.43       0.1021          1.3103            1.3128         5.21
IVF-Binary-512-nl223-np11-rf10-random (query)            546.93       232.56       779.49       0.3351          1.0796            1.0772         5.21
IVF-Binary-512-nl223-np11-rf20-random (query)            546.93       347.57       894.50       0.4471          1.0486            1.0462         5.21
IVF-Binary-512-nl223-np14-rf10-random (query)            546.93       247.04       793.97       0.3351          1.0796            1.0772         5.21
IVF-Binary-512-nl223-np14-rf20-random (query)            546.93       353.08       900.00       0.4471          1.0486            1.0462         5.21
IVF-Binary-512-nl223-np21-rf10-random (query)            546.93       239.48       786.41       0.3351          1.0796            1.0772         5.21
IVF-Binary-512-nl223-np21-rf20-random (query)            546.93       356.65       903.58       0.4471          1.0486            1.0462         5.21
IVF-Binary-512-nl223-random (self)                       546.93       573.12     1_120.05       0.3467          1.0771            1.0811         5.21
IVF-Binary-512-nl316-np15-rf0-random (query)             619.74       137.52       757.26       0.1072          1.3004            1.2998         5.48
IVF-Binary-512-nl316-np17-rf0-random (query)             619.74       144.38       764.12       0.1072          1.3004            1.2998         5.48
IVF-Binary-512-nl316-np25-rf0-random (query)             619.74       141.69       761.44       0.1072          1.3004            1.2998         5.48
IVF-Binary-512-nl316-np15-rf10-random (query)            619.74       248.37       868.11       0.3428          1.0761            1.0745         5.48
IVF-Binary-512-nl316-np15-rf20-random (query)            619.74       364.29       984.03       0.4550          1.0469            1.0448         5.48
IVF-Binary-512-nl316-np17-rf10-random (query)            619.74       243.04       862.78       0.3428          1.0761            1.0745         5.48
IVF-Binary-512-nl316-np17-rf20-random (query)            619.74       363.01       982.75       0.4549          1.0469            1.0448         5.48
IVF-Binary-512-nl316-np25-rf10-random (query)            619.74       252.09       871.83       0.3428          1.0761            1.0745         5.48
IVF-Binary-512-nl316-np25-rf20-random (query)            619.74       368.16       987.91       0.4549          1.0469            1.0448         5.48
IVF-Binary-512-nl316-random (self)                       619.74       612.75     1_232.50       0.3533          1.0738            1.0787         5.48
IVF-Binary-512-nl158-np7-rf0-pca (query)               1_091.46       121.66     1_213.12       0.0985          1.3161            1.3200         5.02
IVF-Binary-512-nl158-np12-rf0-pca (query)              1_091.46       122.54     1_214.00       0.0985          1.3161            1.3201         5.02
IVF-Binary-512-nl158-np17-rf0-pca (query)              1_091.46       123.56     1_215.02       0.0985          1.3161            1.3201         5.02
IVF-Binary-512-nl158-np7-rf10-pca (query)              1_091.46       241.60     1_333.07       0.3300          1.0823            1.0776         5.02
IVF-Binary-512-nl158-np7-rf20-pca (query)              1_091.46       334.52     1_425.99       0.4447          1.0502            1.0463         5.02
IVF-Binary-512-nl158-np12-rf10-pca (query)             1_091.46       241.49     1_332.96       0.3299          1.0823            1.0776         5.02
IVF-Binary-512-nl158-np12-rf20-pca (query)             1_091.46       338.56     1_430.02       0.4446          1.0502            1.0463         5.02
IVF-Binary-512-nl158-np17-rf10-pca (query)             1_091.46       244.05     1_335.51       0.3299          1.0823            1.0776         5.02
IVF-Binary-512-nl158-np17-rf20-pca (query)             1_091.46       361.82     1_453.29       0.4446          1.0502            1.0463         5.02
IVF-Binary-512-nl158-pca (self)                        1_091.46       576.84     1_668.31       0.3406          1.0801            1.0817         5.02
IVF-Binary-512-nl223-np11-rf0-pca (query)                739.91       129.57       869.48       0.1034          1.3085            1.3094         5.21
IVF-Binary-512-nl223-np14-rf0-pca (query)                739.91       128.51       868.42       0.1034          1.3085            1.3094         5.21
IVF-Binary-512-nl223-np21-rf0-pca (query)                739.91       131.47       871.38       0.1034          1.3085            1.3094         5.21
IVF-Binary-512-nl223-np11-rf10-pca (query)               739.91       232.19       972.09       0.3378          1.0782            1.0753         5.21
IVF-Binary-512-nl223-np11-rf20-pca (query)               739.91       347.79     1_087.70       0.4528          1.0475            1.0447         5.21
IVF-Binary-512-nl223-np14-rf10-pca (query)               739.91       234.59       974.50       0.3378          1.0782            1.0753         5.21
IVF-Binary-512-nl223-np14-rf20-pca (query)               739.91       351.88     1_091.78       0.4528          1.0475            1.0447         5.21
IVF-Binary-512-nl223-np21-rf10-pca (query)               739.91       236.27       976.18       0.3378          1.0782            1.0753         5.21
IVF-Binary-512-nl223-np21-rf20-pca (query)               739.91       356.59     1_096.50       0.4528          1.0475            1.0447         5.21
IVF-Binary-512-nl223-pca (self)                          739.91       571.92     1_311.83       0.3477          1.0767            1.0799         5.21
IVF-Binary-512-nl316-np15-rf0-pca (query)                818.99       138.85       957.84       0.1085          1.2990            1.2960         5.48
IVF-Binary-512-nl316-np17-rf0-pca (query)                818.99       139.53       958.52       0.1085          1.2990            1.2960         5.48
IVF-Binary-512-nl316-np25-rf0-pca (query)                818.99       139.52       958.51       0.1085          1.2990            1.2960         5.48
IVF-Binary-512-nl316-np15-rf10-pca (query)               818.99       246.76     1_065.75       0.3440          1.0755            1.0732         5.48
IVF-Binary-512-nl316-np15-rf20-pca (query)               818.99       362.99     1_181.98       0.4586          1.0462            1.0438         5.48
IVF-Binary-512-nl316-np17-rf10-pca (query)               818.99       240.60     1_059.59       0.3440          1.0755            1.0732         5.48
IVF-Binary-512-nl316-np17-rf20-pca (query)               818.99       363.38     1_182.37       0.4586          1.0462            1.0438         5.48
IVF-Binary-512-nl316-np25-rf10-pca (query)               818.99       243.03     1_062.02       0.3440          1.0755            1.0732         5.48
IVF-Binary-512-nl316-np25-rf20-pca (query)               818.99       366.57     1_185.56       0.4586          1.0462            1.0438         5.48
IVF-Binary-512-nl316-pca (self)                          818.99       619.54     1_438.53       0.3534          1.0743            1.0778         5.48
IVF-Binary-1024-nl158-np7-rf0-random (query)           1_087.79       192.72     1_280.51       0.1341          1.2658            1.2704         9.57
IVF-Binary-1024-nl158-np12-rf0-random (query)          1_087.79       194.44     1_282.23       0.1341          1.2658            1.2704         9.57
IVF-Binary-1024-nl158-np17-rf0-random (query)          1_087.79       200.84     1_288.62       0.1341          1.2658            1.2704         9.57
IVF-Binary-1024-nl158-np7-rf10-random (query)          1_087.79       301.66     1_389.45       0.3765          1.0637            1.0663         9.57
IVF-Binary-1024-nl158-np7-rf20-random (query)          1_087.79       428.98     1_516.77       0.4925          1.0382            1.0388         9.57
IVF-Binary-1024-nl158-np12-rf10-random (query)         1_087.79       308.55     1_396.34       0.3764          1.0637            1.0663         9.57
IVF-Binary-1024-nl158-np12-rf20-random (query)         1_087.79       439.37     1_527.16       0.4925          1.0382            1.0388         9.57
IVF-Binary-1024-nl158-np17-rf10-random (query)         1_087.79       321.60     1_409.39       0.3764          1.0637            1.0663         9.57
IVF-Binary-1024-nl158-np17-rf20-random (query)         1_087.79       448.30     1_536.09       0.4925          1.0382            1.0388         9.57
IVF-Binary-1024-nl158-random (self)                    1_087.79       851.34     1_939.13       0.3846          1.0659            1.0709         9.57
IVF-Binary-1024-nl223-np11-rf0-random (query)            745.61       202.30       947.91       0.1365          1.2617            1.2659         9.76
IVF-Binary-1024-nl223-np14-rf0-random (query)            745.61       203.67       949.27       0.1365          1.2617            1.2659         9.76
IVF-Binary-1024-nl223-np21-rf0-random (query)            745.61       212.40       958.01       0.1365          1.2617            1.2659         9.76
IVF-Binary-1024-nl223-np11-rf10-random (query)           745.61       317.23     1_062.84       0.3808          1.0623            1.0653         9.76
IVF-Binary-1024-nl223-np11-rf20-random (query)           745.61       440.79     1_186.40       0.4963          1.0374            1.0381         9.76
IVF-Binary-1024-nl223-np14-rf10-random (query)           745.61       317.19     1_062.80       0.3808          1.0623            1.0653         9.76
IVF-Binary-1024-nl223-np14-rf20-random (query)           745.61       449.48     1_195.09       0.4963          1.0374            1.0381         9.76
IVF-Binary-1024-nl223-np21-rf10-random (query)           745.61       328.03     1_073.64       0.3808          1.0623            1.0653         9.76
IVF-Binary-1024-nl223-np21-rf20-random (query)           745.61       455.55     1_201.16       0.4963          1.0374            1.0381         9.76
IVF-Binary-1024-nl223-random (self)                      745.61       868.18     1_613.79       0.3882          1.0648            1.0699         9.76
IVF-Binary-1024-nl316-np15-rf0-random (query)            813.74       214.10     1_027.84       0.1394          1.2572            1.2623        10.03
IVF-Binary-1024-nl316-np17-rf0-random (query)            813.74       212.67     1_026.40       0.1394          1.2572            1.2623        10.03
IVF-Binary-1024-nl316-np25-rf0-random (query)            813.74       217.87     1_031.61       0.1394          1.2572            1.2623        10.03
IVF-Binary-1024-nl316-np15-rf10-random (query)           813.74       333.95     1_147.69       0.3841          1.0611            1.0642        10.03
IVF-Binary-1024-nl316-np15-rf20-random (query)           813.74       454.83     1_268.57       0.5009          1.0366            1.0374        10.03
IVF-Binary-1024-nl316-np17-rf10-random (query)           813.74       335.47     1_149.21       0.3841          1.0611            1.0642        10.03
IVF-Binary-1024-nl316-np17-rf20-random (query)           813.74       462.23     1_275.97       0.5009          1.0366            1.0374        10.03
IVF-Binary-1024-nl316-np25-rf10-random (query)           813.74       357.41     1_171.15       0.3841          1.0611            1.0642        10.03
IVF-Binary-1024-nl316-np25-rf20-random (query)           813.74       467.58     1_281.32       0.5009          1.0366            1.0374        10.03
IVF-Binary-1024-nl316-random (self)                      813.74       909.82     1_723.56       0.3916          1.0637            1.0688        10.03
IVF-Binary-1024-nl158-np7-rf0-pca (query)              1_287.70       193.62     1_481.32       0.1374          1.2596            1.2638         9.57
IVF-Binary-1024-nl158-np12-rf0-pca (query)             1_287.70       195.32     1_483.02       0.1374          1.2596            1.2638         9.57
IVF-Binary-1024-nl158-np17-rf0-pca (query)             1_287.70       212.27     1_499.97       0.1374          1.2596            1.2638         9.57
IVF-Binary-1024-nl158-np7-rf10-pca (query)             1_287.70       301.98     1_589.68       0.3825          1.0615            1.0641         9.57
IVF-Binary-1024-nl158-np7-rf20-pca (query)             1_287.70       430.44     1_718.14       0.5015          1.0365            1.0370         9.57
IVF-Binary-1024-nl158-np12-rf10-pca (query)            1_287.70       312.47     1_600.17       0.3825          1.0615            1.0641         9.57
IVF-Binary-1024-nl158-np12-rf20-pca (query)            1_287.70       440.90     1_728.60       0.5015          1.0365            1.0370         9.57
IVF-Binary-1024-nl158-np17-rf10-pca (query)            1_287.70       320.98     1_608.68       0.3825          1.0615            1.0641         9.57
IVF-Binary-1024-nl158-np17-rf20-pca (query)            1_287.70       447.35     1_735.05       0.5015          1.0365            1.0370         9.57
IVF-Binary-1024-nl158-pca (self)                       1_287.70       855.04     2_142.74       0.3891          1.0645            1.0691         9.57
IVF-Binary-1024-nl223-np11-rf0-pca (query)               944.62       206.46     1_151.08       0.1397          1.2562            1.2608         9.76
IVF-Binary-1024-nl223-np14-rf0-pca (query)               944.62       207.30     1_151.92       0.1397          1.2562            1.2608         9.76
IVF-Binary-1024-nl223-np21-rf0-pca (query)               944.62       210.39     1_155.01       0.1397          1.2562            1.2608         9.76
IVF-Binary-1024-nl223-np11-rf10-pca (query)              944.62       318.33     1_262.94       0.3865          1.0602            1.0631         9.76
IVF-Binary-1024-nl223-np11-rf20-pca (query)              944.62       467.45     1_412.07       0.5043          1.0359            1.0367         9.76
IVF-Binary-1024-nl223-np14-rf10-pca (query)              944.62       322.06     1_266.68       0.3865          1.0602            1.0631         9.76
IVF-Binary-1024-nl223-np14-rf20-pca (query)              944.62       453.75     1_398.37       0.5043          1.0359            1.0367         9.76
IVF-Binary-1024-nl223-np21-rf10-pca (query)              944.62       342.19     1_286.81       0.3865          1.0602            1.0631         9.76
IVF-Binary-1024-nl223-np21-rf20-pca (query)              944.62       464.41     1_409.03       0.5043          1.0359            1.0367         9.76
IVF-Binary-1024-nl223-pca (self)                         944.62       887.49     1_832.10       0.3926          1.0635            1.0681         9.76
IVF-Binary-1024-nl316-np15-rf0-pca (query)             1_031.61       215.83     1_247.44       0.1416          1.2529            1.2573        10.03
IVF-Binary-1024-nl316-np17-rf0-pca (query)             1_031.61       217.85     1_249.45       0.1416          1.2529            1.2573        10.03
IVF-Binary-1024-nl316-np25-rf0-pca (query)             1_031.61       220.26     1_251.87       0.1416          1.2529            1.2573        10.03
IVF-Binary-1024-nl316-np15-rf10-pca (query)            1_031.61       337.33     1_368.93       0.3898          1.0592            1.0622        10.03
IVF-Binary-1024-nl316-np15-rf20-pca (query)            1_031.61       460.03     1_491.63       0.5084          1.0353            1.0362        10.03
IVF-Binary-1024-nl316-np17-rf10-pca (query)            1_031.61       335.51     1_367.11       0.3898          1.0592            1.0622        10.03
IVF-Binary-1024-nl316-np17-rf20-pca (query)            1_031.61       491.63     1_523.23       0.5084          1.0353            1.0362        10.03
IVF-Binary-1024-nl316-np25-rf10-pca (query)            1_031.61       346.88     1_378.49       0.3898          1.0592            1.0622        10.03
IVF-Binary-1024-nl316-np25-rf20-pca (query)            1_031.61       477.12     1_508.73       0.5084          1.0353            1.0362        10.03
IVF-Binary-1024-nl316-pca (self)                       1_031.61       926.15     1_957.76       0.3956          1.0626            1.0672        10.03
IVF-Binary-768-nl158-np7-rf0-sign (query)                743.03       374.40     1_117.43       0.1282          1.2835            1.2813         5.04
IVF-Binary-768-nl158-np12-rf0-sign (query)               743.03       377.33     1_120.36       0.1282          1.2835            1.2813         5.04
IVF-Binary-768-nl158-np17-rf0-sign (query)               743.03       379.21     1_122.25       0.1282          1.2835            1.2813         5.04
IVF-Binary-768-nl158-np7-rf10-sign (query)               743.03       452.56     1_195.59       0.3638          1.0698            1.0696         5.04
IVF-Binary-768-nl158-np7-rf20-sign (query)               743.03       828.96     1_572.00       0.4860          1.0403            1.0395         5.04
IVF-Binary-768-nl158-np12-rf10-sign (query)              743.03       452.42     1_195.46       0.3638          1.0698            1.0696         5.04
IVF-Binary-768-nl158-np12-rf20-sign (query)              743.03       816.27     1_559.30       0.4859          1.0403            1.0395         5.04
IVF-Binary-768-nl158-np17-rf10-sign (query)              743.03       457.07     1_200.10       0.3638          1.0698            1.0696         5.04
IVF-Binary-768-nl158-np17-rf20-sign (query)              743.03       823.20     1_566.23       0.4859          1.0403            1.0395         5.04
IVF-Binary-768-nl158-sign (self)                         743.03     1_274.13     2_017.16       0.3710          1.0711            1.0744         5.04
IVF-Binary-768-nl223-np11-rf0-sign (query)               397.99       378.87       776.85       0.1285          1.2803            1.2810         5.23
IVF-Binary-768-nl223-np14-rf0-sign (query)               397.99       382.52       780.51       0.1285          1.2803            1.2810         5.23
IVF-Binary-768-nl223-np21-rf0-sign (query)               397.99       382.94       780.93       0.1285          1.2803            1.2810         5.23
IVF-Binary-768-nl223-np11-rf10-sign (query)              397.99       456.14       854.12       0.3655          1.0688            1.0690         5.23
IVF-Binary-768-nl223-np11-rf20-sign (query)              397.99       815.16     1_213.15       0.4876          1.0399            1.0393         5.23
IVF-Binary-768-nl223-np14-rf10-sign (query)              397.99       456.26       854.24       0.3655          1.0688            1.0690         5.23
IVF-Binary-768-nl223-np14-rf20-sign (query)              397.99       824.30     1_222.28       0.4876          1.0399            1.0393         5.23
IVF-Binary-768-nl223-np21-rf10-sign (query)              397.99       469.36       867.35       0.3655          1.0688            1.0690         5.23
IVF-Binary-768-nl223-np21-rf20-sign (query)              397.99       825.96     1_223.95       0.4876          1.0399            1.0393         5.23
IVF-Binary-768-nl223-sign (self)                         397.99     1_291.06     1_689.05       0.3732          1.0703            1.0739         5.23
IVF-Binary-768-nl316-np15-rf0-sign (query)               447.58       391.52       839.10       0.1286          1.2804            1.2812         5.51
IVF-Binary-768-nl316-np17-rf0-sign (query)               447.58       388.93       836.51       0.1286          1.2804            1.2812         5.51
IVF-Binary-768-nl316-np25-rf0-sign (query)               447.58       391.89       839.46       0.1286          1.2804            1.2812         5.51
IVF-Binary-768-nl316-np15-rf10-sign (query)              447.58       481.08       928.65       0.3675          1.0684            1.0684         5.51
IVF-Binary-768-nl316-np15-rf20-sign (query)              447.58       830.27     1_277.85       0.4883          1.0398            1.0390         5.51
IVF-Binary-768-nl316-np17-rf10-sign (query)              447.58       465.39       912.97       0.3675          1.0684            1.0684         5.51
IVF-Binary-768-nl316-np17-rf20-sign (query)              447.58       839.23     1_286.81       0.4883          1.0398            1.0390         5.51
IVF-Binary-768-nl316-np25-rf10-sign (query)              447.58       468.77       916.35       0.3675          1.0684            1.0684         5.51
IVF-Binary-768-nl316-np25-rf20-sign (query)              447.58       836.85     1_284.42       0.4883          1.0398            1.0390         5.51
IVF-Binary-768-nl316-sign (self)                         447.58     1_351.35     1_798.93       0.3745          1.0699            1.0735         5.51
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.70       719.99       752.68       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.70     2_441.73     2_474.43       1.0000          1.0000            1.0000        48.83
ExhaustiveBinary-256-random_no_rr (query)                 72.17       260.44       332.61       0.5519          1.8826            1.5884         1.78
ExhaustiveBinary-256-random-rf10 (query)                  72.17       359.75       431.92       0.9881          1.0022            1.0000         1.78
ExhaustiveBinary-256-random-rf20 (query)                  72.17       466.74       538.91       0.9980          1.0003            1.0000         1.78
ExhaustiveBinary-256-random (self)                        72.17     1_162.56     1_234.73       0.9881          1.0022            1.0000         1.78
ExhaustiveBinary-256-pca_no_rr (query)                    92.85       239.51       332.36       0.5930          1.6081            1.4152         1.78
ExhaustiveBinary-256-pca-rf10 (query)                     92.85       355.76       448.61       0.9919          1.0013            1.0000         1.78
ExhaustiveBinary-256-pca-rf20 (query)                     92.85       475.32       568.17       0.9988          1.0001            1.0000         1.78
ExhaustiveBinary-256-pca (self)                           92.85     1_151.58     1_244.42       0.9915          1.0014            1.0000         1.78
ExhaustiveBinary-512-random_no_rr (query)                 82.55       349.45       432.01       0.6306          1.5767            1.3633         3.55
ExhaustiveBinary-512-random-rf10 (query)                  82.55       468.38       550.93       0.9975          1.0004            1.0000         3.55
ExhaustiveBinary-512-random-rf20 (query)                  82.55       575.06       657.61       0.9998          1.0000            1.0000         3.55
ExhaustiveBinary-512-random (self)                        82.55     1_556.20     1_638.75       0.9973          1.0004            1.0000         3.55
ExhaustiveBinary-512-pca_no_rr (query)                   108.26       357.65       465.91       0.6479          1.4884            1.3147         3.55
ExhaustiveBinary-512-pca-rf10 (query)                    108.26       468.34       576.61       0.9983          1.0002            1.0000         3.55
ExhaustiveBinary-512-pca-rf20 (query)                    108.26       588.47       696.73       0.9998          1.0000            1.0000         3.55
ExhaustiveBinary-512-pca (self)                          108.26     1_537.01     1_645.28       0.9981          1.0002            1.0000         3.55
ExhaustiveBinary-1024-random_no_rr (query)               114.18       520.72       634.89       0.6758          1.4452            1.2804         7.10
ExhaustiveBinary-1024-random-rf10 (query)                114.18       638.31       752.48       0.9995          1.0001            1.0000         7.10
ExhaustiveBinary-1024-random-rf20 (query)                114.18       756.29       870.47       0.9999          1.0000            1.0000         7.10
ExhaustiveBinary-1024-random (self)                      114.18     2_120.09     2_234.27       0.9993          1.0001            1.0000         7.10
ExhaustiveBinary-1024-pca_no_rr (query)                  140.14       522.15       662.29       0.6838          1.4142            1.2651         7.10
ExhaustiveBinary-1024-pca-rf10 (query)                   140.14       635.97       776.11       0.9996          1.0000            1.0000         7.10
ExhaustiveBinary-1024-pca-rf20 (query)                   140.14       754.22       894.36       1.0000          1.0000            1.0000         7.10
ExhaustiveBinary-1024-pca (self)                         140.14     2_107.72     2_247.86       0.9995          1.0001            1.0000         7.10
ExhaustiveBinary-256-sign_no_rr (query)                   40.82       410.51       451.33       0.0376         19.4734           14.8778         1.53
ExhaustiveBinary-256-sign-rf10 (query)                    40.82       437.95       478.77       0.1617          2.7567            2.6548         1.53
ExhaustiveBinary-256-sign-rf20 (query)                    40.82       652.51       693.33       0.2739          1.9837            1.9249         1.53
ExhaustiveBinary-256-sign (self)                          40.82     1_415.95     1_456.77       0.1691          2.7353            2.6299         1.53
IVF-Binary-256-nl158-np7-rf0-random (query)              304.91        57.57       362.48       0.5655          1.6662            1.5158         1.93
IVF-Binary-256-nl158-np12-rf0-random (query)             304.91        66.18       371.10       0.5590          1.7299            1.5513         1.93
IVF-Binary-256-nl158-np17-rf0-random (query)             304.91        74.40       379.31       0.5570          1.7646            1.5642         1.93
IVF-Binary-256-nl158-np7-rf10-random (query)             304.91       114.19       419.10       0.9900          1.0018            1.0000         1.93
IVF-Binary-256-nl158-np7-rf20-random (query)             304.91       164.33       469.25       0.9963          1.0007            1.0000         1.93
IVF-Binary-256-nl158-np12-rf10-random (query)            304.91       123.80       428.71       0.9905          1.0016            1.0000         1.93
IVF-Binary-256-nl158-np12-rf20-random (query)            304.91       173.54       478.46       0.9985          1.0002            1.0000         1.93
IVF-Binary-256-nl158-np17-rf10-random (query)            304.91       129.32       434.23       0.9897          1.0018            1.0000         1.93
IVF-Binary-256-nl158-np17-rf20-random (query)            304.91       181.49       486.40       0.9984          1.0002            1.0000         1.93
IVF-Binary-256-nl158-random (self)                       304.91       314.71       619.62       0.9903          1.0017            1.0000         1.93
IVF-Binary-256-nl223-np11-rf0-random (query)             175.06        49.06       224.12       0.5628          1.6781            1.5260         2.00
IVF-Binary-256-nl223-np14-rf0-random (query)             175.06        53.16       228.22       0.5603          1.7037            1.5421         2.00
IVF-Binary-256-nl223-np21-rf0-random (query)             175.06        60.41       235.47       0.5576          1.7448            1.5600         2.00
IVF-Binary-256-nl223-np11-rf10-random (query)            175.06       110.82       285.87       0.9913          1.0015            1.0000         2.00
IVF-Binary-256-nl223-np11-rf20-random (query)            175.06       161.63       336.69       0.9984          1.0002            1.0000         2.00
IVF-Binary-256-nl223-np14-rf10-random (query)            175.06       112.97       288.03       0.9910          1.0016            1.0000         2.00
IVF-Binary-256-nl223-np14-rf20-random (query)            175.06       165.88       340.94       0.9986          1.0002            1.0000         2.00
IVF-Binary-256-nl223-np21-rf10-random (query)            175.06       121.47       296.53       0.9900          1.0017            1.0000         2.00
IVF-Binary-256-nl223-np21-rf20-random (query)            175.06       179.84       354.90       0.9985          1.0002            1.0000         2.00
IVF-Binary-256-nl223-random (self)                       175.06       289.85       464.90       0.9907          1.0016            1.0000         2.00
IVF-Binary-256-nl316-np15-rf0-random (query)             197.93        52.22       250.15       0.5631          1.6756            1.5249         2.09
IVF-Binary-256-nl316-np17-rf0-random (query)             197.93        54.20       252.13       0.5617          1.6898            1.5331         2.09
IVF-Binary-256-nl316-np25-rf0-random (query)             197.93        60.10       258.03       0.5587          1.7346            1.5511         2.09
IVF-Binary-256-nl316-np15-rf10-random (query)            197.93       110.25       308.18       0.9916          1.0014            1.0000         2.09
IVF-Binary-256-nl316-np15-rf20-random (query)            197.93       161.53       359.46       0.9987          1.0002            1.0000         2.09
IVF-Binary-256-nl316-np17-rf10-random (query)            197.93       111.50       309.43       0.9914          1.0014            1.0000         2.09
IVF-Binary-256-nl316-np17-rf20-random (query)            197.93       170.31       368.24       0.9988          1.0002            1.0000         2.09
IVF-Binary-256-nl316-np25-rf10-random (query)            197.93       118.60       316.52       0.9904          1.0017            1.0000         2.09
IVF-Binary-256-nl316-np25-rf20-random (query)            197.93       173.12       371.04       0.9986          1.0002            1.0000         2.09
IVF-Binary-256-nl316-random (self)                       197.93       282.90       480.82       0.9912          1.0015            1.0000         2.09
IVF-Binary-256-nl158-np7-rf0-pca (query)                 348.66        45.28       393.94       0.6035          1.4891            1.3739         1.93
IVF-Binary-256-nl158-np12-rf0-pca (query)                348.66        53.46       402.11       0.5988          1.5247            1.3917         1.93
IVF-Binary-256-nl158-np17-rf0-pca (query)                348.66        61.11       409.77       0.5973          1.5433            1.3985         1.93
IVF-Binary-256-nl158-np7-rf10-pca (query)                348.66       107.13       455.79       0.9921          1.0014            1.0000         1.93
IVF-Binary-256-nl158-np7-rf20-pca (query)                348.66       158.41       507.07       0.9966          1.0007            1.0000         1.93
IVF-Binary-256-nl158-np12-rf10-pca (query)               348.66       115.00       463.65       0.9932          1.0010            1.0000         1.93
IVF-Binary-256-nl158-np12-rf20-pca (query)               348.66       169.42       518.08       0.9990          1.0001            1.0000         1.93
IVF-Binary-256-nl158-np17-rf10-pca (query)               348.66       124.18       472.84       0.9926          1.0012            1.0000         1.93
IVF-Binary-256-nl158-np17-rf20-pca (query)               348.66       177.07       525.73       0.9989          1.0001            1.0000         1.93
IVF-Binary-256-nl158-pca (self)                          348.66       304.33       652.99       0.9928          1.0012            1.0000         1.93
IVF-Binary-256-nl223-np11-rf0-pca (query)                201.22        48.85       250.07       0.6022          1.4952            1.3803         2.00
IVF-Binary-256-nl223-np14-rf0-pca (query)                201.22        52.44       253.66       0.6001          1.5103            1.3880         2.00
IVF-Binary-256-nl223-np21-rf0-pca (query)                201.22        60.62       261.84       0.5981          1.5331            1.3963         2.00
IVF-Binary-256-nl223-np11-rf10-pca (query)               201.22       110.44       311.66       0.9935          1.0010            1.0000         2.00
IVF-Binary-256-nl223-np11-rf20-pca (query)               201.22       159.23       360.45       0.9987          1.0002            1.0000         2.00
IVF-Binary-256-nl223-np14-rf10-pca (query)               201.22       112.18       313.40       0.9933          1.0010            1.0000         2.00
IVF-Binary-256-nl223-np14-rf20-pca (query)               201.22       163.91       365.13       0.9990          1.0001            1.0000         2.00
IVF-Binary-256-nl223-np21-rf10-pca (query)               201.22       121.46       322.68       0.9928          1.0011            1.0000         2.00
IVF-Binary-256-nl223-np21-rf20-pca (query)               201.22       178.33       379.55       0.9990          1.0001            1.0000         2.00
IVF-Binary-256-nl223-pca (self)                          201.22       286.19       487.40       0.9930          1.0011            1.0000         2.00
IVF-Binary-256-nl316-np15-rf0-pca (query)                226.41        51.28       277.68       0.6016          1.4963            1.3821         2.09
IVF-Binary-256-nl316-np17-rf0-pca (query)                226.41        52.86       279.27       0.6007          1.5047            1.3864         2.09
IVF-Binary-256-nl316-np25-rf0-pca (query)                226.41        61.24       287.64       0.5987          1.5267            1.3946         2.09
IVF-Binary-256-nl316-np15-rf10-pca (query)               226.41       115.17       341.57       0.9938          1.0009            1.0000         2.09
IVF-Binary-256-nl316-np15-rf20-pca (query)               226.41       159.91       386.31       0.9989          1.0001            1.0000         2.09
IVF-Binary-256-nl316-np17-rf10-pca (query)               226.41       109.50       335.90       0.9937          1.0010            1.0000         2.09
IVF-Binary-256-nl316-np17-rf20-pca (query)               226.41       161.98       388.38       0.9991          1.0001            1.0000         2.09
IVF-Binary-256-nl316-np25-rf10-pca (query)               226.41       117.78       344.18       0.9931          1.0011            1.0000         2.09
IVF-Binary-256-nl316-np25-rf20-pca (query)               226.41       172.99       399.40       0.9991          1.0001            1.0000         2.09
IVF-Binary-256-nl316-pca (self)                          226.41       276.80       503.21       0.9933          1.0011            1.0000         2.09
IVF-Binary-512-nl158-np7-rf0-random (query)              323.03        63.37       386.40       0.6411          1.4462            1.3312         3.71
IVF-Binary-512-nl158-np12-rf0-random (query)             323.03        75.52       398.56       0.6354          1.4906            1.3498         3.71
IVF-Binary-512-nl158-np17-rf0-random (query)             323.03        88.46       411.50       0.6337          1.5132            1.3552         3.71
IVF-Binary-512-nl158-np7-rf10-random (query)             323.03       134.38       457.41       0.9957          1.0008            1.0000         3.71
IVF-Binary-512-nl158-np7-rf20-random (query)             323.03       182.37       505.41       0.9971          1.0006            1.0000         3.71
IVF-Binary-512-nl158-np12-rf10-random (query)            323.03       142.72       465.75       0.9979          1.0003            1.0000         3.71
IVF-Binary-512-nl158-np12-rf20-random (query)            323.03       199.41       522.44       0.9997          1.0000            1.0000         3.71
IVF-Binary-512-nl158-np17-rf10-random (query)            323.03       153.63       476.66       0.9978          1.0003            1.0000         3.71
IVF-Binary-512-nl158-np17-rf20-random (query)            323.03       206.98       530.01       0.9998          1.0000            1.0000         3.71
IVF-Binary-512-nl158-random (self)                       323.03       386.37       709.40       0.9978          1.0003            1.0000         3.71
IVF-Binary-512-nl223-np11-rf0-random (query)             193.40        68.63       262.04       0.6386          1.4543            1.3368         3.77
IVF-Binary-512-nl223-np14-rf0-random (query)             193.40        75.19       268.59       0.6363          1.4730            1.3448         3.77
IVF-Binary-512-nl223-np21-rf0-random (query)             193.40        86.82       280.22       0.6339          1.5008            1.3535         3.77
IVF-Binary-512-nl223-np11-rf10-random (query)            193.40       127.72       321.12       0.9978          1.0003            1.0000         3.77
IVF-Binary-512-nl223-np11-rf20-random (query)            193.40       180.93       374.33       0.9993          1.0001            1.0000         3.77
IVF-Binary-512-nl223-np14-rf10-random (query)            193.40       133.80       327.20       0.9980          1.0003            1.0000         3.77
IVF-Binary-512-nl223-np14-rf20-random (query)            193.40       187.46       380.86       0.9997          1.0000            1.0000         3.77
IVF-Binary-512-nl223-np21-rf10-random (query)            193.40       145.88       339.28       0.9979          1.0003            1.0000         3.77
IVF-Binary-512-nl223-np21-rf20-random (query)            193.40       200.33       393.74       0.9998          1.0000            1.0000         3.77
IVF-Binary-512-nl223-random (self)                       193.40       368.20       561.61       0.9978          1.0003            1.0000         3.77
IVF-Binary-512-nl316-np15-rf0-random (query)             217.60        69.50       287.10       0.6384          1.4561            1.3391         3.86
IVF-Binary-512-nl316-np17-rf0-random (query)             217.60        71.81       289.41       0.6372          1.4667            1.3435         3.86
IVF-Binary-512-nl316-np25-rf0-random (query)             217.60        82.10       299.70       0.6344          1.4971            1.3518         3.86
IVF-Binary-512-nl316-np15-rf10-random (query)            217.60       129.31       346.91       0.9980          1.0003            1.0000         3.86
IVF-Binary-512-nl316-np15-rf20-random (query)            217.60       181.41       399.01       0.9995          1.0001            1.0000         3.86
IVF-Binary-512-nl316-np17-rf10-random (query)            217.60       130.79       348.39       0.9981          1.0003            1.0000         3.86
IVF-Binary-512-nl316-np17-rf20-random (query)            217.60       184.56       402.15       0.9998          1.0000            1.0000         3.86
IVF-Binary-512-nl316-np25-rf10-random (query)            217.60       140.46       358.06       0.9980          1.0003            1.0000         3.86
IVF-Binary-512-nl316-np25-rf20-random (query)            217.60       195.25       412.85       0.9998          1.0000            1.0000         3.86
IVF-Binary-512-nl316-random (self)                       217.60       345.91       563.51       0.9980          1.0003            1.0000         3.86
IVF-Binary-512-nl158-np7-rf0-pca (query)                 346.78        63.70       410.48       0.6573          1.3888            1.2879         3.71
IVF-Binary-512-nl158-np12-rf0-pca (query)                346.78        75.58       422.37       0.6522          1.4239            1.3018         3.71
IVF-Binary-512-nl158-np17-rf0-pca (query)                346.78        88.54       435.32       0.6507          1.4424            1.3057         3.71
IVF-Binary-512-nl158-np7-rf10-pca (query)                346.78       128.94       475.72       0.9962          1.0007            1.0000         3.71
IVF-Binary-512-nl158-np7-rf20-pca (query)                346.78       184.87       531.65       0.9971          1.0006            1.0000         3.71
IVF-Binary-512-nl158-np12-rf10-pca (query)               346.78       139.23       486.01       0.9985          1.0002            1.0000         3.71
IVF-Binary-512-nl158-np12-rf20-pca (query)               346.78       193.98       540.76       0.9998          1.0000            1.0000         3.71
IVF-Binary-512-nl158-np17-rf10-pca (query)               346.78       151.48       498.26       0.9984          1.0002            1.0000         3.71
IVF-Binary-512-nl158-np17-rf20-pca (query)               346.78       208.11       554.89       0.9999          1.0000            1.0000         3.71
IVF-Binary-512-nl158-pca (self)                          346.78       385.29       732.07       0.9984          1.0002            1.0000         3.71
IVF-Binary-512-nl223-np11-rf0-pca (query)                218.19        68.68       286.87       0.6553          1.3966            1.2913         3.77
IVF-Binary-512-nl223-np14-rf0-pca (query)                218.19        73.60       291.79       0.6532          1.4106            1.2977         3.77
IVF-Binary-512-nl223-np21-rf0-pca (query)                218.19        85.45       303.64       0.6513          1.4322            1.3056         3.77
IVF-Binary-512-nl223-np11-rf10-pca (query)               218.19       129.14       347.33       0.9983          1.0002            1.0000         3.77
IVF-Binary-512-nl223-np11-rf20-pca (query)               218.19       181.04       399.22       0.9994          1.0001            1.0000         3.77
IVF-Binary-512-nl223-np14-rf10-pca (query)               218.19       132.52       350.71       0.9985          1.0002            1.0000         3.77
IVF-Binary-512-nl223-np14-rf20-pca (query)               218.19       187.58       405.77       0.9998          1.0000            1.0000         3.77
IVF-Binary-512-nl223-np21-rf10-pca (query)               218.19       145.70       363.89       0.9984          1.0002            1.0000         3.77
IVF-Binary-512-nl223-np21-rf20-pca (query)               218.19       199.73       417.92       0.9999          1.0000            1.0000         3.77
IVF-Binary-512-nl223-pca (self)                          218.19       359.37       577.56       0.9985          1.0002            1.0000         3.77
IVF-Binary-512-nl316-np15-rf0-pca (query)                242.73        69.92       312.65       0.6548          1.3991            1.2940         3.86
IVF-Binary-512-nl316-np17-rf0-pca (query)                242.73        74.64       317.37       0.6538          1.4070            1.2973         3.86
IVF-Binary-512-nl316-np25-rf0-pca (query)                242.73        81.64       324.37       0.6515          1.4289            1.3052         3.86
IVF-Binary-512-nl316-np15-rf10-pca (query)               242.73       128.52       371.25       0.9985          1.0002            1.0000         3.86
IVF-Binary-512-nl316-np15-rf20-pca (query)               242.73       185.94       428.67       0.9995          1.0001            1.0000         3.86
IVF-Binary-512-nl316-np17-rf10-pca (query)               242.73       131.09       373.82       0.9986          1.0002            1.0000         3.86
IVF-Binary-512-nl316-np17-rf20-pca (query)               242.73       190.58       433.31       0.9998          1.0000            1.0000         3.86
IVF-Binary-512-nl316-np25-rf10-pca (query)               242.73       139.39       382.12       0.9985          1.0002            1.0000         3.86
IVF-Binary-512-nl316-np25-rf20-pca (query)               242.73       195.29       438.02       0.9999          1.0000            1.0000         3.86
IVF-Binary-512-nl316-pca (self)                          242.73       348.31       591.05       0.9986          1.0002            1.0000         3.86
IVF-Binary-1024-nl158-np7-rf0-random (query)             352.67        95.79       448.46       0.6847          1.3538            1.2559         7.26
IVF-Binary-1024-nl158-np12-rf0-random (query)            352.67       113.26       465.92       0.6795          1.3875            1.2706         7.26
IVF-Binary-1024-nl158-np17-rf0-random (query)            352.67       130.86       483.53       0.6780          1.4052            1.2742         7.26
IVF-Binary-1024-nl158-np7-rf10-random (query)            352.67       161.06       513.73       0.9969          1.0007            1.0000         7.26
IVF-Binary-1024-nl158-np7-rf20-random (query)            352.67       216.46       569.12       0.9971          1.0006            1.0000         7.26
IVF-Binary-1024-nl158-np12-rf10-random (query)           352.67       178.71       531.38       0.9995          1.0001            1.0000         7.26
IVF-Binary-1024-nl158-np12-rf20-random (query)           352.67       236.93       589.60       0.9998          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np17-rf10-random (query)           352.67       196.93       549.60       0.9996          1.0001            1.0000         7.26
IVF-Binary-1024-nl158-np17-rf20-random (query)           352.67       256.58       609.25       0.9999          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-random (self)                      352.67       527.09       879.76       0.9994          1.0001            1.0000         7.26
IVF-Binary-1024-nl223-np11-rf0-random (query)            224.11       101.41       325.52       0.6827          1.3604            1.2598         7.32
IVF-Binary-1024-nl223-np14-rf0-random (query)            224.11       108.57       332.68       0.6806          1.3751            1.2657         7.32
IVF-Binary-1024-nl223-np21-rf0-random (query)            224.11       124.18       348.29       0.6785          1.3958            1.2733         7.32
IVF-Binary-1024-nl223-np11-rf10-random (query)           224.11       163.97       388.09       0.9991          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np11-rf20-random (query)           224.11       224.96       449.07       0.9994          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np14-rf10-random (query)           224.11       170.62       394.74       0.9995          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np14-rf20-random (query)           224.11       227.88       451.99       0.9998          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-np21-rf10-random (query)           224.11       186.73       410.84       0.9996          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np21-rf20-random (query)           224.11       247.52       471.64       0.9999          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-random (self)                      224.11       493.17       717.28       0.9994          1.0001            1.0000         7.32
IVF-Binary-1024-nl316-np15-rf0-random (query)            251.04       103.55       354.59       0.6820          1.3626            1.2613         7.41
IVF-Binary-1024-nl316-np17-rf0-random (query)            251.04       106.61       357.65       0.6810          1.3706            1.2646         7.41
IVF-Binary-1024-nl316-np25-rf0-random (query)            251.04       121.65       372.69       0.6786          1.3927            1.2726         7.41
IVF-Binary-1024-nl316-np15-rf10-random (query)           251.04       165.78       416.82       0.9993          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np15-rf20-random (query)           251.04       219.49       470.53       0.9996          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np17-rf10-random (query)           251.04       166.64       417.68       0.9995          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np17-rf20-random (query)           251.04       223.77       474.81       0.9998          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-np25-rf10-random (query)           251.04       184.22       435.25       0.9996          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-np25-rf20-random (query)           251.04       240.66       491.70       0.9999          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-random (self)                      251.04       477.99       729.03       0.9994          1.0001            1.0000         7.41
IVF-Binary-1024-nl158-np7-rf0-pca (query)                376.62        99.26       475.88       0.6923          1.3338            1.2424         7.26
IVF-Binary-1024-nl158-np12-rf0-pca (query)               376.62       114.33       490.95       0.6873          1.3631            1.2556         7.26
IVF-Binary-1024-nl158-np17-rf0-pca (query)               376.62       139.00       515.63       0.6859          1.3795            1.2593         7.26
IVF-Binary-1024-nl158-np7-rf10-pca (query)               376.62       164.63       541.25       0.9969          1.0006            1.0000         7.26
IVF-Binary-1024-nl158-np7-rf20-pca (query)               376.62       219.74       596.36       0.9971          1.0006            1.0000         7.26
IVF-Binary-1024-nl158-np12-rf10-pca (query)              376.62       181.79       558.42       0.9996          1.0001            1.0000         7.26
IVF-Binary-1024-nl158-np12-rf20-pca (query)              376.62       244.55       621.18       0.9998          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np17-rf10-pca (query)              376.62       200.04       576.66       0.9996          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-np17-rf20-pca (query)              376.62       263.18       639.80       1.0000          1.0000            1.0000         7.26
IVF-Binary-1024-nl158-pca (self)                         376.62       535.76       912.38       0.9995          1.0001            1.0000         7.26
IVF-Binary-1024-nl223-np11-rf0-pca (query)               251.71       102.27       353.98       0.6901          1.3419            1.2466         7.32
IVF-Binary-1024-nl223-np14-rf0-pca (query)               251.71       109.70       361.41       0.6881          1.3546            1.2524         7.32
IVF-Binary-1024-nl223-np21-rf0-pca (query)               251.71       125.45       377.16       0.6861          1.3743            1.2579         7.32
IVF-Binary-1024-nl223-np11-rf10-pca (query)              251.71       163.24       414.95       0.9992          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np11-rf20-pca (query)              251.71       218.42       470.13       0.9994          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np14-rf10-pca (query)              251.71       171.16       422.87       0.9996          1.0001            1.0000         7.32
IVF-Binary-1024-nl223-np14-rf20-pca (query)              251.71       231.41       483.12       0.9998          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-np21-rf10-pca (query)              251.71       187.85       439.56       0.9996          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-np21-rf20-pca (query)              251.71       247.49       499.20       1.0000          1.0000            1.0000         7.32
IVF-Binary-1024-nl223-pca (self)                         251.71       504.16       755.87       0.9995          1.0001            1.0000         7.32
IVF-Binary-1024-nl316-np15-rf0-pca (query)               272.85       124.10       396.95       0.6896          1.3424            1.2461         7.41
IVF-Binary-1024-nl316-np17-rf0-pca (query)               272.85       128.57       401.42       0.6887          1.3491            1.2492         7.41
IVF-Binary-1024-nl316-np25-rf0-pca (query)               272.85       141.50       414.36       0.6866          1.3683            1.2569         7.41
IVF-Binary-1024-nl316-np15-rf10-pca (query)              272.85       189.64       462.49       0.9994          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np15-rf20-pca (query)              272.85       241.19       514.04       0.9996          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np17-rf10-pca (query)              272.85       190.09       462.94       0.9996          1.0001            1.0000         7.41
IVF-Binary-1024-nl316-np17-rf20-pca (query)              272.85       242.63       515.48       0.9998          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-np25-rf10-pca (query)              272.85       201.91       474.76       0.9997          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-np25-rf20-pca (query)              272.85       257.51       530.37       1.0000          1.0000            1.0000         7.41
IVF-Binary-1024-nl316-pca (self)                         272.85       561.86       834.71       0.9995          1.0001            1.0000         7.41
IVF-Binary-256-nl158-np7-rf0-sign (query)                283.29       149.90       433.19       0.0709          6.4043            5.8813         1.68
IVF-Binary-256-nl158-np12-rf0-sign (query)               283.29       163.74       447.04       0.0578          7.4958            6.8258         1.68
IVF-Binary-256-nl158-np17-rf0-sign (query)               283.29       175.87       459.16       0.0521          8.3156            7.5390         1.68
IVF-Binary-256-nl158-np7-rf10-sign (query)               283.29       182.98       466.27       0.4102          1.5878            1.5083         1.68
IVF-Binary-256-nl158-np7-rf20-sign (query)               283.29       326.25       609.54       0.6562          1.2288            1.1749         1.68
IVF-Binary-256-nl158-np12-rf10-sign (query)              283.29       208.97       492.27       0.3194          1.8121            1.7172         1.68
IVF-Binary-256-nl158-np12-rf20-sign (query)              283.29       348.93       632.22       0.5017          1.4118            1.3460         1.68
IVF-Binary-256-nl158-np17-rf10-sign (query)              283.29       207.76       491.05       0.2824          1.9498            1.8531         1.68
IVF-Binary-256-nl158-np17-rf20-sign (query)              283.29       365.24       648.53       0.4283          1.5323            1.4577         1.68
IVF-Binary-256-nl158-sign (self)                         283.29       576.78       860.08       0.3258          1.7992            1.7072         1.68
IVF-Binary-256-nl223-np11-rf0-sign (query)               152.93       149.10       302.04       0.0657          6.5478            6.0793         1.74
IVF-Binary-256-nl223-np14-rf0-sign (query)               152.93       153.10       306.03       0.0605          7.0103            6.4875         1.74
IVF-Binary-256-nl223-np21-rf0-sign (query)               152.93       164.70       317.63       0.0536          7.9113            7.3016         1.74
IVF-Binary-256-nl223-np11-rf10-sign (query)              152.93       182.24       335.17       0.3689          1.6592            1.5777         1.74
IVF-Binary-256-nl223-np11-rf20-sign (query)              152.93       319.64       472.57       0.5986          1.2821            1.2287         1.74
IVF-Binary-256-nl223-np14-rf10-sign (query)              152.93       187.05       339.98       0.3351          1.7485            1.6627         1.74
IVF-Binary-256-nl223-np14-rf20-sign (query)              152.93       329.02       481.95       0.5338          1.3563            1.2976         1.74
IVF-Binary-256-nl223-np21-rf10-sign (query)              152.93       202.19       355.12       0.2928          1.8998            1.8082         1.74
IVF-Binary-256-nl223-np21-rf20-sign (query)              152.93       369.43       522.36       0.4453          1.4917            1.4259         1.74
IVF-Binary-256-nl223-sign (self)                         152.93       546.24       699.17       0.3404          1.7398            1.6540         1.74
IVF-Binary-256-nl316-np15-rf0-sign (query)               175.87       145.78       321.65       0.0654          6.5521            6.1037         1.84
IVF-Binary-256-nl316-np17-rf0-sign (query)               175.87       148.03       323.90       0.0628          6.7792            6.3025         1.84
IVF-Binary-256-nl316-np25-rf0-sign (query)               175.87       157.40       333.27       0.0562          7.5430            6.9699         1.84
IVF-Binary-256-nl316-np15-rf10-sign (query)              175.87       186.36       362.23       0.3629          1.6757            1.5919         1.84
IVF-Binary-256-nl316-np15-rf20-sign (query)              175.87       316.90       492.77       0.5856          1.2996            1.2410         1.84
IVF-Binary-256-nl316-np17-rf10-sign (query)              175.87       182.28       358.15       0.3461          1.7205            1.6321         1.84
IVF-Binary-256-nl316-np17-rf20-sign (query)              175.87       325.73       501.60       0.5530          1.3369            1.2786         1.84
IVF-Binary-256-nl316-np25-rf10-sign (query)              175.87       191.94       367.81       0.3042          1.8584            1.7663         1.84
IVF-Binary-256-nl316-np25-rf20-sign (query)              175.87       338.63       514.50       0.4668          1.4566            1.3918         1.84
IVF-Binary-256-nl316-sign (self)                         175.87       519.20       695.07       0.3516          1.7088            1.6228         1.84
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
Benchmark: 50k samples, 512D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        68.32     1_347.58     1_415.90       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         68.32     4_521.47     4_589.79       1.0000          1.0000            1.0000        97.66
ExhaustiveBinary-256-random_no_rr (query)                126.92       266.16       393.08       0.5547          1.7646            1.5366         2.03
ExhaustiveBinary-256-random-rf10 (query)                 126.92       400.93       527.85       0.9898          1.0017            1.0000         2.03
ExhaustiveBinary-256-random-rf20 (query)                 126.92       533.33       660.26       0.9985          1.0002            1.0000         2.03
ExhaustiveBinary-256-random (self)                       126.92     1_270.76     1_397.68       0.9899          1.0016            1.0000         2.03
ExhaustiveBinary-256-pca_no_rr (query)                   217.91       265.38       483.29       0.5767          1.6243            1.4311         2.03
ExhaustiveBinary-256-pca-rf10 (query)                    217.91       407.34       625.25       0.9904          1.0016            1.0000         2.03
ExhaustiveBinary-256-pca-rf20 (query)                    217.91       553.20       771.12       0.9984          1.0002            1.0000         2.03
ExhaustiveBinary-256-pca (self)                          217.91     1_276.20     1_494.11       0.9905          1.0016            1.0000         2.03
ExhaustiveBinary-512-random_no_rr (query)                202.13       382.07       584.20       0.6013          1.6760            1.4608         4.05
ExhaustiveBinary-512-random-rf10 (query)                 202.13       522.65       724.78       0.9977          1.0003            1.0000         4.05
ExhaustiveBinary-512-random-rf20 (query)                 202.13       658.86       860.99       0.9998          1.0000            1.0000         4.05
ExhaustiveBinary-512-random (self)                       202.13     1_684.06     1_886.19       0.9975          1.0003            1.0000         4.05
ExhaustiveBinary-512-pca_no_rr (query)                   288.62       381.52       670.14       0.6443          1.4426            1.3064         4.05
ExhaustiveBinary-512-pca-rf10 (query)                    288.62       524.19       812.81       0.9985          1.0002            1.0000         4.05
ExhaustiveBinary-512-pca-rf20 (query)                    288.62       658.58       947.20       0.9999          1.0000            1.0000         4.05
ExhaustiveBinary-512-pca (self)                          288.62     1_684.71     1_973.33       0.9984          1.0002            1.0000         4.05
ExhaustiveBinary-1024-random_no_rr (query)               253.49       571.37       824.87       0.6624          1.4553            1.3048         8.11
ExhaustiveBinary-1024-random-rf10 (query)                253.49       729.35       982.84       0.9995          1.0001            1.0000         8.11
ExhaustiveBinary-1024-random-rf20 (query)                253.49       872.03     1_125.53       1.0000          1.0000            1.0000         8.11
ExhaustiveBinary-1024-random (self)                      253.49     2_366.43     2_619.93       0.9994          1.0001            1.0000         8.11
ExhaustiveBinary-1024-pca_no_rr (query)                  340.68       573.34       914.03       0.6865          1.3603            1.2383         8.11
ExhaustiveBinary-1024-pca-rf10 (query)                   340.68       723.69     1_064.37       0.9996          1.0001            1.0000         8.11
ExhaustiveBinary-1024-pca-rf20 (query)                   340.68       866.57     1_207.25       1.0000          1.0000            1.0000         8.11
ExhaustiveBinary-1024-pca (self)                         340.68     2_349.70     2_690.38       0.9996          1.0001            1.0000         8.11
ExhaustiveBinary-512-sign_no_rr (query)                   83.68       625.51       709.19       0.0400         18.1511           13.6734         3.05
ExhaustiveBinary-512-sign-rf10 (query)                    83.68       682.73       766.41       0.1821          2.5573            2.4620         3.05
ExhaustiveBinary-512-sign-rf20 (query)                    83.68     1_053.29     1_136.97       0.3140          1.8429            1.7786         3.05
ExhaustiveBinary-512-sign (self)                          83.68     2_180.11     2_263.79       0.1897          2.5286            2.4283         3.05
IVF-Binary-256-nl158-np7-rf0-random (query)              542.54        79.34       621.87       0.5633          1.6356            1.4880         2.34
IVF-Binary-256-nl158-np12-rf0-random (query)             542.54        91.70       634.23       0.5597          1.6690            1.5061         2.34
IVF-Binary-256-nl158-np17-rf0-random (query)             542.54        97.89       640.43       0.5581          1.6971            1.5140         2.34
IVF-Binary-256-nl158-np7-rf10-random (query)             542.54       166.85       709.38       0.9914          1.0013            1.0000         2.34
IVF-Binary-256-nl158-np7-rf20-random (query)             542.54       251.76       794.30       0.9975          1.0004            1.0000         2.34
IVF-Binary-256-nl158-np12-rf10-random (query)            542.54       166.76       709.30       0.9915          1.0013            1.0000         2.34
IVF-Binary-256-nl158-np12-rf20-random (query)            542.54       260.09       802.62       0.9988          1.0001            1.0000         2.34
IVF-Binary-256-nl158-np17-rf10-random (query)            542.54       173.29       715.82       0.9908          1.0015            1.0000         2.34
IVF-Binary-256-nl158-np17-rf20-random (query)            542.54       267.56       810.10       0.9987          1.0002            1.0000         2.34
IVF-Binary-256-nl158-random (self)                       542.54       372.25       914.79       0.9916          1.0013            1.0000         2.34
IVF-Binary-256-nl223-np11-rf0-random (query)             336.44        77.35       413.79       0.5614          1.6502            1.4940         2.46
IVF-Binary-256-nl223-np14-rf0-random (query)             336.44        80.90       417.35       0.5601          1.6630            1.5026         2.46
IVF-Binary-256-nl223-np21-rf0-random (query)             336.44        98.05       434.49       0.5587          1.6842            1.5117         2.46
IVF-Binary-256-nl223-np11-rf10-random (query)            336.44       167.74       504.18       0.9922          1.0012            1.0000         2.46
IVF-Binary-256-nl223-np11-rf20-random (query)            336.44       255.78       592.22       0.9988          1.0002            1.0000         2.46
IVF-Binary-256-nl223-np14-rf10-random (query)            336.44       168.54       504.98       0.9918          1.0013            1.0000         2.46
IVF-Binary-256-nl223-np14-rf20-random (query)            336.44       259.63       596.07       0.9989          1.0001            1.0000         2.46
IVF-Binary-256-nl223-np21-rf10-random (query)            336.44       179.79       516.23       0.9910          1.0014            1.0000         2.46
IVF-Binary-256-nl223-np21-rf20-random (query)            336.44       269.52       605.97       0.9988          1.0002            1.0000         2.46
IVF-Binary-256-nl223-random (self)                       336.44       366.17       702.62       0.9920          1.0012            1.0000         2.46
IVF-Binary-256-nl316-np15-rf0-random (query)             356.76        81.12       437.88       0.5614          1.6495            1.4999         2.65
IVF-Binary-256-nl316-np17-rf0-random (query)             356.76        82.85       439.61       0.5610          1.6549            1.5018         2.65
IVF-Binary-256-nl316-np25-rf0-random (query)             356.76        89.19       445.95       0.5597          1.6741            1.5100         2.65
IVF-Binary-256-nl316-np15-rf10-random (query)            356.76       169.94       526.70       0.9924          1.0011            1.0000         2.65
IVF-Binary-256-nl316-np15-rf20-random (query)            356.76       258.27       615.04       0.9991          1.0001            1.0000         2.65
IVF-Binary-256-nl316-np17-rf10-random (query)            356.76       169.41       526.17       0.9922          1.0012            1.0000         2.65
IVF-Binary-256-nl316-np17-rf20-random (query)            356.76       259.99       616.75       0.9990          1.0001            1.0000         2.65
IVF-Binary-256-nl316-np25-rf10-random (query)            356.76       174.98       531.74       0.9914          1.0013            1.0000         2.65
IVF-Binary-256-nl316-np25-rf20-random (query)            356.76       270.30       627.07       0.9988          1.0001            1.0000         2.65
IVF-Binary-256-nl316-random (self)                       356.76       365.30       722.06       0.9922          1.0012            1.0000         2.65
IVF-Binary-256-nl158-np7-rf0-pca (query)                 627.35        70.03       697.38       0.5839          1.5258            1.4050         2.34
IVF-Binary-256-nl158-np12-rf0-pca (query)                627.35        78.62       705.97       0.5810          1.5504            1.4175         2.34
IVF-Binary-256-nl158-np17-rf0-pca (query)                627.35        85.01       712.36       0.5799          1.5702            1.4226         2.34
IVF-Binary-256-nl158-np7-rf10-pca (query)                627.35       166.32       793.67       0.9914          1.0014            1.0000         2.34
IVF-Binary-256-nl158-np7-rf20-pca (query)                627.35       258.07       885.42       0.9975          1.0004            1.0000         2.34
IVF-Binary-256-nl158-np12-rf10-pca (query)               627.35       165.87       793.22       0.9915          1.0013            1.0000         2.34
IVF-Binary-256-nl158-np12-rf20-pca (query)               627.35       260.04       887.39       0.9988          1.0002            1.0000         2.34
IVF-Binary-256-nl158-np17-rf10-pca (query)               627.35       173.31       800.66       0.9910          1.0014            1.0000         2.34
IVF-Binary-256-nl158-np17-rf20-pca (query)               627.35       266.14       893.49       0.9986          1.0002            1.0000         2.34
IVF-Binary-256-nl158-pca (self)                          627.35       369.39       996.74       0.9917          1.0013            1.0000         2.34
IVF-Binary-256-nl223-np11-rf0-pca (query)                397.52        77.51       475.03       0.5829          1.5345            1.4098         2.46
IVF-Binary-256-nl223-np14-rf0-pca (query)                397.52        79.76       477.28       0.5819          1.5433            1.4140         2.46
IVF-Binary-256-nl223-np21-rf0-pca (query)                397.52        87.29       484.81       0.5807          1.5577            1.4197         2.46
IVF-Binary-256-nl223-np11-rf10-pca (query)               397.52       164.32       561.84       0.9924          1.0012            1.0000         2.46
IVF-Binary-256-nl223-np11-rf20-pca (query)               397.52       261.41       658.93       0.9988          1.0002            1.0000         2.46
IVF-Binary-256-nl223-np14-rf10-pca (query)               397.52       167.21       564.72       0.9919          1.0013            1.0000         2.46
IVF-Binary-256-nl223-np14-rf20-pca (query)               397.52       260.37       657.89       0.9989          1.0001            1.0000         2.46
IVF-Binary-256-nl223-np21-rf10-pca (query)               397.52       178.04       575.56       0.9913          1.0014            1.0000         2.46
IVF-Binary-256-nl223-np21-rf20-pca (query)               397.52       268.73       666.25       0.9987          1.0002            1.0000         2.46
IVF-Binary-256-nl223-pca (self)                          397.52       363.07       760.59       0.9921          1.0013            1.0000         2.46
IVF-Binary-256-nl316-np15-rf0-pca (query)                445.83        84.83       530.65       0.5828          1.5372            1.4101         2.65
IVF-Binary-256-nl316-np17-rf0-pca (query)                445.83        82.06       527.89       0.5823          1.5411            1.4120         2.65
IVF-Binary-256-nl316-np25-rf0-pca (query)                445.83        89.13       534.96       0.5813          1.5534            1.4174         2.65
IVF-Binary-256-nl316-np15-rf10-pca (query)               445.83       169.13       614.95       0.9923          1.0012            1.0000         2.65
IVF-Binary-256-nl316-np15-rf20-pca (query)               445.83       257.46       703.29       0.9989          1.0001            1.0000         2.65
IVF-Binary-256-nl316-np17-rf10-pca (query)               445.83       166.61       612.43       0.9922          1.0012            1.0000         2.65
IVF-Binary-256-nl316-np17-rf20-pca (query)               445.83       261.63       707.46       0.9989          1.0001            1.0000         2.65
IVF-Binary-256-nl316-np25-rf10-pca (query)               445.83       175.42       621.24       0.9915          1.0013            1.0000         2.65
IVF-Binary-256-nl316-np25-rf20-pca (query)               445.83       267.42       713.24       0.9988          1.0002            1.0000         2.65
IVF-Binary-256-nl316-pca (self)                          445.83       365.30       811.13       0.9923          1.0012            1.0000         2.65
IVF-Binary-512-nl158-np7-rf0-random (query)              618.65        96.53       715.19       0.6089          1.5654            1.4193         4.36
IVF-Binary-512-nl158-np12-rf0-random (query)             618.65       109.28       727.94       0.6052          1.5982            1.4384         4.36
IVF-Binary-512-nl158-np17-rf0-random (query)             618.65       120.57       739.22       0.6035          1.6256            1.4466         4.36
IVF-Binary-512-nl158-np7-rf10-random (query)             618.65       187.04       805.69       0.9969          1.0005            1.0000         4.36
IVF-Binary-512-nl158-np7-rf20-random (query)             618.65       277.02       895.67       0.9983          1.0003            1.0000         4.36
IVF-Binary-512-nl158-np12-rf10-random (query)            618.65       197.63       816.28       0.9981          1.0002            1.0000         4.36
IVF-Binary-512-nl158-np12-rf20-random (query)            618.65       297.72       916.38       0.9998          1.0000            1.0000         4.36
IVF-Binary-512-nl158-np17-rf10-random (query)            618.65       210.51       829.16       0.9979          1.0003            1.0000         4.36
IVF-Binary-512-nl158-np17-rf20-random (query)            618.65       309.38       928.03       0.9998          1.0000            1.0000         4.36
IVF-Binary-512-nl158-random (self)                       618.65       488.29     1_106.94       0.9980          1.0003            1.0000         4.36
IVF-Binary-512-nl223-np11-rf0-random (query)             382.75       104.27       487.02       0.6070          1.5829            1.4302         4.49
IVF-Binary-512-nl223-np14-rf0-random (query)             382.75       110.87       493.62       0.6056          1.5947            1.4377         4.49
IVF-Binary-512-nl223-np21-rf0-random (query)             382.75       119.78       502.53       0.6042          1.6130            1.4461         4.49
IVF-Binary-512-nl223-np11-rf10-random (query)            382.75       192.24       574.99       0.9982          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np11-rf20-random (query)            382.75       297.26       680.02       0.9996          1.0001            1.0000         4.49
IVF-Binary-512-nl223-np14-rf10-random (query)            382.75       201.12       583.87       0.9983          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np14-rf20-random (query)            382.75       291.54       674.30       0.9998          1.0000            1.0000         4.49
IVF-Binary-512-nl223-np21-rf10-random (query)            382.75       206.76       589.51       0.9980          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np21-rf20-random (query)            382.75       302.52       685.27       0.9998          1.0000            1.0000         4.49
IVF-Binary-512-nl223-random (self)                       382.75       472.72       855.47       0.9982          1.0002            1.0000         4.49
IVF-Binary-512-nl316-np15-rf0-random (query)             434.13       109.17       543.30       0.6066          1.5816            1.4306         4.67
IVF-Binary-512-nl316-np17-rf0-random (query)             434.13       111.37       545.50       0.6060          1.5872            1.4332         4.67
IVF-Binary-512-nl316-np25-rf0-random (query)             434.13       122.30       556.43       0.6046          1.6067            1.4417         4.67
IVF-Binary-512-nl316-np15-rf10-random (query)            434.13       196.89       631.02       0.9984          1.0002            1.0000         4.67
IVF-Binary-512-nl316-np15-rf20-random (query)            434.13       298.15       732.28       0.9998          1.0000            1.0000         4.67
IVF-Binary-512-nl316-np17-rf10-random (query)            434.13       196.65       630.78       0.9984          1.0002            1.0000         4.67
IVF-Binary-512-nl316-np17-rf20-random (query)            434.13       305.02       739.15       0.9998          1.0000            1.0000         4.67
IVF-Binary-512-nl316-np25-rf10-random (query)            434.13       206.95       641.08       0.9982          1.0002            1.0000         4.67
IVF-Binary-512-nl316-np25-rf20-random (query)            434.13       315.84       749.97       0.9998          1.0000            1.0000         4.67
IVF-Binary-512-nl316-random (self)                       434.13       473.70       907.83       0.9983          1.0002            1.0000         4.67
IVF-Binary-512-nl158-np7-rf0-pca (query)                 708.03        96.24       804.26       0.6496          1.3862            1.2880         4.36
IVF-Binary-512-nl158-np12-rf0-pca (query)                708.03       108.95       816.98       0.6471          1.4035            1.2972         4.36
IVF-Binary-512-nl158-np17-rf0-pca (query)                708.03       120.41       828.44       0.6460          1.4168            1.3005         4.36
IVF-Binary-512-nl158-np7-rf10-pca (query)                708.03       188.10       896.13       0.9973          1.0004            1.0000         4.36
IVF-Binary-512-nl158-np7-rf20-pca (query)                708.03       277.83       985.85       0.9983          1.0003            1.0000         4.36
IVF-Binary-512-nl158-np12-rf10-pca (query)               708.03       197.67       905.70       0.9986          1.0001            1.0000         4.36
IVF-Binary-512-nl158-np12-rf20-pca (query)               708.03       291.69       999.71       0.9998          1.0000            1.0000         4.36
IVF-Binary-512-nl158-np17-rf10-pca (query)               708.03       207.11       915.14       0.9985          1.0002            1.0000         4.36
IVF-Binary-512-nl158-np17-rf20-pca (query)               708.03       307.51     1_015.53       0.9999          1.0000            1.0000         4.36
IVF-Binary-512-nl158-pca (self)                          708.03       488.78     1_196.81       0.9986          1.0002            1.0000         4.36
IVF-Binary-512-nl223-np11-rf0-pca (query)                481.03       103.11       584.14       0.6485          1.3923            1.2910         4.49
IVF-Binary-512-nl223-np14-rf0-pca (query)                481.03       109.53       590.56       0.6475          1.3989            1.2951         4.49
IVF-Binary-512-nl223-np21-rf0-pca (query)                481.03       119.61       600.64       0.6463          1.4102            1.2992         4.49
IVF-Binary-512-nl223-np11-rf10-pca (query)               481.03       192.64       673.66       0.9986          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np11-rf20-pca (query)               481.03       287.33       768.36       0.9996          1.0001            1.0000         4.49
IVF-Binary-512-nl223-np14-rf10-pca (query)               481.03       196.67       677.69       0.9987          1.0001            1.0000         4.49
IVF-Binary-512-nl223-np14-rf20-pca (query)               481.03       292.38       773.41       0.9998          1.0000            1.0000         4.49
IVF-Binary-512-nl223-np21-rf10-pca (query)               481.03       206.70       687.73       0.9986          1.0002            1.0000         4.49
IVF-Binary-512-nl223-np21-rf20-pca (query)               481.03       304.29       785.31       0.9999          1.0000            1.0000         4.49
IVF-Binary-512-nl223-pca (self)                          481.03       473.36       954.38       0.9987          1.0002            1.0000         4.49
IVF-Binary-512-nl316-np15-rf0-pca (query)                521.94       109.90       631.84       0.6479          1.3962            1.2944         4.67
IVF-Binary-512-nl316-np17-rf0-pca (query)                521.94       111.67       633.60       0.6475          1.3988            1.2956         4.67
IVF-Binary-512-nl316-np25-rf0-pca (query)                521.94       119.81       641.75       0.6465          1.4082            1.2988         4.67
IVF-Binary-512-nl316-np15-rf10-pca (query)               521.94       202.72       724.65       0.9987          1.0001            1.0000         4.67
IVF-Binary-512-nl316-np15-rf20-pca (query)               521.94       290.15       812.09       0.9998          1.0000            1.0000         4.67
IVF-Binary-512-nl316-np17-rf10-pca (query)               521.94       197.57       719.51       0.9987          1.0001            1.0000         4.67
IVF-Binary-512-nl316-np17-rf20-pca (query)               521.94       295.11       817.05       0.9999          1.0000            1.0000         4.67
IVF-Binary-512-nl316-np25-rf10-pca (query)               521.94       206.42       728.36       0.9986          1.0001            1.0000         4.67
IVF-Binary-512-nl316-np25-rf20-pca (query)               521.94       301.95       823.89       0.9999          1.0000            1.0000         4.67
IVF-Binary-512-nl316-pca (self)                          521.94       477.63       999.57       0.9987          1.0001            1.0000         4.67
IVF-Binary-1024-nl158-np7-rf0-random (query)             670.67       150.20       820.86       0.6683          1.3900            1.2849         8.42
IVF-Binary-1024-nl158-np12-rf0-random (query)            670.67       164.93       835.60       0.6652          1.4110            1.2953         8.42
IVF-Binary-1024-nl158-np17-rf0-random (query)            670.67       182.20       852.86       0.6637          1.4280            1.3003         8.42
IVF-Binary-1024-nl158-np7-rf10-random (query)            670.67       240.25       910.91       0.9980          1.0003            1.0000         8.42
IVF-Binary-1024-nl158-np7-rf20-random (query)            670.67       338.00     1_008.66       0.9983          1.0003            1.0000         8.42
IVF-Binary-1024-nl158-np12-rf10-random (query)           670.67       260.25       930.91       0.9995          1.0001            1.0000         8.42
IVF-Binary-1024-nl158-np12-rf20-random (query)           670.67       358.67     1_029.34       0.9999          1.0000            1.0000         8.42
IVF-Binary-1024-nl158-np17-rf10-random (query)           670.67       274.13       944.79       0.9995          1.0001            1.0000         8.42
IVF-Binary-1024-nl158-np17-rf20-random (query)           670.67       379.22     1_049.88       1.0000          1.0000            1.0000         8.42
IVF-Binary-1024-nl158-random (self)                      670.67       713.32     1_383.99       0.9995          1.0001            1.0000         8.42
IVF-Binary-1024-nl223-np11-rf0-random (query)            436.47       158.36       594.83       0.6665          1.4019            1.2893         8.54
IVF-Binary-1024-nl223-np14-rf0-random (query)            436.47       165.12       601.59       0.6653          1.4101            1.2935         8.54
IVF-Binary-1024-nl223-np21-rf0-random (query)            436.47       181.16       617.63       0.6639          1.4229            1.2995         8.54
IVF-Binary-1024-nl223-np11-rf10-random (query)           436.47       248.56       685.04       0.9994          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np11-rf20-random (query)           436.47       353.73       790.20       0.9997          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np14-rf10-random (query)           436.47       256.08       692.55       0.9996          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np14-rf20-random (query)           436.47       363.66       800.13       0.9999          1.0000            1.0000         8.54
IVF-Binary-1024-nl223-np21-rf10-random (query)           436.47       272.95       709.42       0.9996          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np21-rf20-random (query)           436.47       382.38       818.85       0.9999          1.0000            1.0000         8.54
IVF-Binary-1024-nl223-random (self)                      436.47       698.58     1_135.05       0.9995          1.0001            1.0000         8.54
IVF-Binary-1024-nl316-np15-rf0-random (query)            487.67       165.29       652.96       0.6661          1.4029            1.2911         8.72
IVF-Binary-1024-nl316-np17-rf0-random (query)            487.67       165.35       653.01       0.6658          1.4056            1.2923         8.72
IVF-Binary-1024-nl316-np25-rf0-random (query)            487.67       180.20       667.86       0.6646          1.4176            1.2976         8.72
IVF-Binary-1024-nl316-np15-rf10-random (query)           487.67       252.68       740.35       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np15-rf20-random (query)           487.67       388.43       876.09       0.9999          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np17-rf10-random (query)           487.67       256.28       743.94       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np17-rf20-random (query)           487.67       363.30       850.97       0.9999          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np25-rf10-random (query)           487.67       277.10       764.77       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np25-rf20-random (query)           487.67       386.52       874.18       1.0000          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-random (self)                      487.67       709.23     1_196.89       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl158-np7-rf0-pca (query)                766.62       150.88       917.50       0.6911          1.3154            1.2261         8.42
IVF-Binary-1024-nl158-np12-rf0-pca (query)               766.62       168.39       935.01       0.6885          1.3304            1.2319         8.42
IVF-Binary-1024-nl158-np17-rf0-pca (query)               766.62       184.71       951.34       0.6873          1.3433            1.2348         8.42
IVF-Binary-1024-nl158-np7-rf10-pca (query)               766.62       239.48     1_006.11       0.9981          1.0003            1.0000         8.42
IVF-Binary-1024-nl158-np7-rf20-pca (query)               766.62       335.09     1_101.72       0.9983          1.0003            1.0000         8.42
IVF-Binary-1024-nl158-np12-rf10-pca (query)              766.62       257.61     1_024.23       0.9996          1.0001            1.0000         8.42
IVF-Binary-1024-nl158-np12-rf20-pca (query)              766.62       355.52     1_122.14       0.9999          1.0000            1.0000         8.42
IVF-Binary-1024-nl158-np17-rf10-pca (query)              766.62       275.07     1_041.69       0.9996          1.0001            1.0000         8.42
IVF-Binary-1024-nl158-np17-rf20-pca (query)              766.62       383.79     1_150.41       1.0000          1.0000            1.0000         8.42
IVF-Binary-1024-nl158-pca (self)                         766.62       723.83     1_490.45       0.9996          1.0001            1.0000         8.42
IVF-Binary-1024-nl223-np11-rf0-pca (query)               526.22       160.96       687.18       0.6899          1.3227            1.2295         8.54
IVF-Binary-1024-nl223-np14-rf0-pca (query)               526.22       166.10       692.32       0.6889          1.3281            1.2312         8.54
IVF-Binary-1024-nl223-np21-rf0-pca (query)               526.22       182.43       708.66       0.6878          1.3378            1.2349         8.54
IVF-Binary-1024-nl223-np11-rf10-pca (query)              526.22       248.40       774.62       0.9994          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np11-rf20-pca (query)              526.22       347.50       873.72       0.9997          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np14-rf10-pca (query)              526.22       262.63       788.85       0.9996          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np14-rf20-pca (query)              526.22       357.07       883.29       0.9999          1.0000            1.0000         8.54
IVF-Binary-1024-nl223-np21-rf10-pca (query)              526.22       274.18       800.40       0.9996          1.0001            1.0000         8.54
IVF-Binary-1024-nl223-np21-rf20-pca (query)              526.22       379.95       906.17       1.0000          1.0000            1.0000         8.54
IVF-Binary-1024-nl223-pca (self)                         526.22       712.55     1_238.77       0.9996          1.0000            1.0000         8.54
IVF-Binary-1024-nl316-np15-rf0-pca (query)               577.72       165.04       742.76       0.6894          1.3254            1.2310         8.72
IVF-Binary-1024-nl316-np17-rf0-pca (query)               577.72       166.94       744.66       0.6891          1.3273            1.2321         8.72
IVF-Binary-1024-nl316-np25-rf0-pca (query)               577.72       181.01       758.73       0.6881          1.3357            1.2348         8.72
IVF-Binary-1024-nl316-np15-rf10-pca (query)              577.72       253.39       831.11       0.9996          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np15-rf20-pca (query)              577.72       353.21       930.93       0.9999          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np17-rf10-pca (query)              577.72       259.80       837.52       0.9997          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np17-rf20-pca (query)              577.72       366.71       944.43       0.9999          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-np25-rf10-pca (query)              577.72       272.66       850.38       0.9997          1.0001            1.0000         8.72
IVF-Binary-1024-nl316-np25-rf20-pca (query)              577.72       375.77       953.49       1.0000          1.0000            1.0000         8.72
IVF-Binary-1024-nl316-pca (self)                         577.72       708.26     1_285.98       0.9996          1.0000            1.0000         8.72
IVF-Binary-512-nl158-np7-rf0-sign (query)                506.64       248.56       755.20       0.0594          7.8928            7.1728         3.36
IVF-Binary-512-nl158-np12-rf0-sign (query)               506.64       265.37       772.00       0.0522          8.9811            7.9802         3.36
IVF-Binary-512-nl158-np17-rf0-sign (query)               506.64       278.28       784.91       0.0489          9.8338            8.5323         3.36
IVF-Binary-512-nl158-np7-rf10-sign (query)               506.64       308.82       815.46       0.3266          1.8315            1.7215         3.36
IVF-Binary-512-nl158-np7-rf20-sign (query)               506.64       553.51     1_060.14       0.5211          1.3994            1.3268         3.36
IVF-Binary-512-nl158-np12-rf10-sign (query)              506.64       323.74       830.38       0.2821          1.9774            1.8621         3.36
IVF-Binary-512-nl158-np12-rf20-sign (query)              506.64       573.51     1_080.15       0.4442          1.5187            1.4378         3.36
IVF-Binary-512-nl158-np17-rf10-sign (query)              506.64       337.31       843.95       0.2620          2.0660            1.9369         3.36
IVF-Binary-512-nl158-np17-rf20-sign (query)              506.64       601.35     1_107.98       0.4069          1.5918            1.5127         3.36
IVF-Binary-512-nl158-sign (self)                         506.64       899.52     1_406.16       0.2881          1.9605            1.8379         3.36
IVF-Binary-512-nl223-np11-rf0-sign (query)               261.97       255.08       517.05       0.0577          7.8281            7.1585         3.49
IVF-Binary-512-nl223-np14-rf0-sign (query)               261.97       261.27       523.23       0.0546          8.3001            7.5057         3.49
IVF-Binary-512-nl223-np21-rf0-sign (query)               261.97       277.52       539.48       0.0505          9.1439            8.1402         3.49
IVF-Binary-512-nl223-np11-rf10-sign (query)              261.97       320.12       582.09       0.3147          1.8520            1.7431         3.49
IVF-Binary-512-nl223-np11-rf20-sign (query)              261.97       563.23       825.19       0.5027          1.4125            1.3453         3.49
IVF-Binary-512-nl223-np14-rf10-sign (query)              261.97       343.95       605.92       0.2947          1.9188            1.8045         3.49
IVF-Binary-512-nl223-np14-rf20-sign (query)              261.97       573.96       835.92       0.4678          1.4692            1.3975         3.49
IVF-Binary-512-nl223-np21-rf10-sign (query)              261.97       342.24       604.20       0.2692          2.0240            1.8933         3.49
IVF-Binary-512-nl223-np21-rf20-sign (query)              261.97       593.58       855.55       0.4177          1.5636            1.4849         3.49
IVF-Binary-512-nl223-sign (self)                         261.97       901.90     1_163.87       0.3024          1.8948            1.7792         3.49
IVF-Binary-512-nl316-np15-rf0-sign (query)               314.00       275.05       589.05       0.0577          7.7120            7.0592         3.67
IVF-Binary-512-nl316-np17-rf0-sign (query)               314.00       263.66       577.66       0.0559          7.9326            7.2580         3.67
IVF-Binary-512-nl316-np25-rf0-sign (query)               314.00       273.57       587.58       0.0521          8.6287            7.8200         3.67
IVF-Binary-512-nl316-np15-rf10-sign (query)              314.00       322.98       636.98       0.3158          1.8398            1.7379         3.67
IVF-Binary-512-nl316-np15-rf20-sign (query)              314.00       568.69       882.69       0.5020          1.4135            1.3477         3.67
IVF-Binary-512-nl316-np17-rf10-sign (query)              314.00       328.00       642.00       0.3056          1.8727            1.7707         3.67
IVF-Binary-512-nl316-np17-rf20-sign (query)              314.00       580.54       894.54       0.4830          1.4414            1.3763         3.67
IVF-Binary-512-nl316-np25-rf10-sign (query)              314.00       338.00       652.00       0.2803          1.9713            1.8511         3.67
IVF-Binary-512-nl316-np25-rf20-sign (query)              314.00       589.80       903.80       0.4348          1.5263            1.4540         3.67
IVF-Binary-512-nl316-sign (self)                         314.00       898.11     1_212.11       0.3123          1.8552            1.7464         3.67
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
Benchmark: 50k samples, 768D - Binary Quantisation
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.27     1_910.51     2_009.78       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.27     6_480.27     6_579.54       1.0000          1.0000            1.0000       146.48
ExhaustiveBinary-256-random_no_rr (query)                188.84       283.72       472.56       0.5361          1.8068            1.5908         2.28
ExhaustiveBinary-256-random-rf10 (query)                 188.84       436.40       625.24       0.9868          1.0022            1.0000         2.28
ExhaustiveBinary-256-random-rf20 (query)                 188.84       588.76       777.60       0.9980          1.0003            1.0000         2.28
ExhaustiveBinary-256-random (self)                       188.84     1_373.49     1_562.33       0.9876          1.0021            1.0000         2.28
ExhaustiveBinary-256-pca_no_rr (query)                   387.31       286.19       673.50       0.5754          1.5495            1.4128         2.28
ExhaustiveBinary-256-pca-rf10 (query)                    387.31       438.17       825.47       0.9895          1.0018            1.0000         2.28
ExhaustiveBinary-256-pca-rf20 (query)                    387.31       588.41       975.71       0.9983          1.0002            1.0000         2.28
ExhaustiveBinary-256-pca (self)                          387.31     1_369.76     1_757.06       0.9897          1.0017            1.0000         2.28
ExhaustiveBinary-512-random_no_rr (query)                296.98       405.99       702.97       0.5866          1.6778            1.4946         4.55
ExhaustiveBinary-512-random-rf10 (query)                 296.98       560.40       857.38       0.9966          1.0005            1.0000         4.55
ExhaustiveBinary-512-random-rf20 (query)                 296.98       719.74     1_016.73       0.9997          1.0001            1.0000         4.55
ExhaustiveBinary-512-random (self)                       296.98     1_795.17     2_092.15       0.9969          1.0004            1.0000         4.55
ExhaustiveBinary-512-pca_no_rr (query)                   489.89       404.04       893.93       0.6388          1.4217            1.3032         4.55
ExhaustiveBinary-512-pca-rf10 (query)                    489.89       564.51     1_054.40       0.9979          1.0003            1.0000         4.55
ExhaustiveBinary-512-pca-rf20 (query)                    489.89       730.54     1_220.43       0.9998          1.0000            1.0000         4.55
ExhaustiveBinary-512-pca (self)                          489.89     1_825.71     2_315.60       0.9981          1.0002            1.0000         4.55
ExhaustiveBinary-1024-random_no_rr (query)               490.55       623.25     1_113.80       0.6446          1.4909            1.3512         9.11
ExhaustiveBinary-1024-random-rf10 (query)                490.55       791.16     1_281.72       0.9993          1.0001            1.0000         9.11
ExhaustiveBinary-1024-random-rf20 (query)                490.55       975.39     1_465.94       0.9999          1.0000            1.0000         9.11
ExhaustiveBinary-1024-random (self)                      490.55     2_590.83     3_081.39       0.9994          1.0001            1.0000         9.11
ExhaustiveBinary-1024-pca_no_rr (query)                  686.20       618.58     1_304.78       0.6795          1.3452            1.2483         9.11
ExhaustiveBinary-1024-pca-rf10 (query)                   686.20       812.49     1_498.69       0.9996          1.0001            1.0000         9.11
ExhaustiveBinary-1024-pca-rf20 (query)                   686.20       967.44     1_653.64       1.0000          1.0000            1.0000         9.11
ExhaustiveBinary-1024-pca (self)                         686.20     2_582.75     3_268.95       0.9997          1.0000            1.0000         9.11
ExhaustiveBinary-768-sign_no_rr (query)                  126.07       793.40       919.47       0.0420         17.7082           13.0970         4.58
ExhaustiveBinary-768-sign-rf10 (query)                   126.07       864.11       990.17       0.1896          2.5240            2.4052         4.58
ExhaustiveBinary-768-sign-rf20 (query)                   126.07     1_329.87     1_455.94       0.3229          1.8300            1.7348         4.58
ExhaustiveBinary-768-sign (self)                         126.07     2_771.21     2_897.27       0.1997          2.4832            2.3546         4.58
IVF-Binary-256-nl158-np7-rf0-random (query)              780.63       100.32       880.96       0.5431          1.7082            1.5479         2.74
IVF-Binary-256-nl158-np12-rf0-random (query)             780.63       110.31       890.94       0.5409          1.7307            1.5618         2.74
IVF-Binary-256-nl158-np17-rf0-random (query)             780.63       119.98       900.61       0.5401          1.7465            1.5689         2.74
IVF-Binary-256-nl158-np7-rf10-random (query)             780.63       202.60       983.23       0.9890          1.0018            1.0000         2.74
IVF-Binary-256-nl158-np7-rf20-random (query)             780.63       313.26     1_093.89       0.9982          1.0003            1.0000         2.74
IVF-Binary-256-nl158-np12-rf10-random (query)            780.63       208.81       989.44       0.9883          1.0020            1.0000         2.74
IVF-Binary-256-nl158-np12-rf20-random (query)            780.63       323.28     1_103.91       0.9984          1.0002            1.0000         2.74
IVF-Binary-256-nl158-np17-rf10-random (query)            780.63       223.65     1_004.28       0.9878          1.0021            1.0000         2.74
IVF-Binary-256-nl158-np17-rf20-random (query)            780.63       330.17     1_110.80       0.9983          1.0002            1.0000         2.74
IVF-Binary-256-nl158-random (self)                       780.63       483.25     1_263.88       0.9890          1.0018            1.0000         2.74
IVF-Binary-256-nl223-np11-rf0-random (query)             432.48       107.68       540.16       0.5422          1.7157            1.5515         2.93
IVF-Binary-256-nl223-np14-rf0-random (query)             432.48       110.34       542.82       0.5414          1.7255            1.5576         2.93
IVF-Binary-256-nl223-np21-rf0-random (query)             432.48       122.53       555.01       0.5404          1.7477            1.5654         2.93
IVF-Binary-256-nl223-np11-rf10-random (query)            432.48       210.14       642.62       0.9890          1.0018            1.0000         2.93
IVF-Binary-256-nl223-np11-rf20-random (query)            432.48       321.99       754.47       0.9986          1.0002            1.0000         2.93
IVF-Binary-256-nl223-np14-rf10-random (query)            432.48       214.76       647.24       0.9885          1.0019            1.0000         2.93
IVF-Binary-256-nl223-np14-rf20-random (query)            432.48       323.54       756.02       0.9985          1.0002            1.0000         2.93
IVF-Binary-256-nl223-np21-rf10-random (query)            432.48       215.54       648.02       0.9878          1.0021            1.0000         2.93
IVF-Binary-256-nl223-np21-rf20-random (query)            432.48       332.95       765.43       0.9983          1.0002            1.0000         2.93
IVF-Binary-256-nl223-random (self)                       432.48       457.91       890.39       0.9892          1.0018            1.0000         2.93
IVF-Binary-256-nl316-np15-rf0-random (query)             505.69       105.33       611.02       0.5421          1.7133            1.5522         3.21
IVF-Binary-256-nl316-np17-rf0-random (query)             505.69       106.91       612.60       0.5417          1.7180            1.5546         3.21
IVF-Binary-256-nl316-np25-rf0-random (query)             505.69       113.51       619.20       0.5407          1.7339            1.5610         3.21
IVF-Binary-256-nl316-np15-rf10-random (query)            505.69       212.49       718.18       0.9892          1.0018            1.0000         3.21
IVF-Binary-256-nl316-np15-rf20-random (query)            505.69       325.72       831.41       0.9987          1.0002            1.0000         3.21
IVF-Binary-256-nl316-np17-rf10-random (query)            505.69       211.39       717.08       0.9889          1.0018            1.0000         3.21
IVF-Binary-256-nl316-np17-rf20-random (query)            505.69       328.11       833.80       0.9987          1.0002            1.0000         3.21
IVF-Binary-256-nl316-np25-rf10-random (query)            505.69       217.16       722.86       0.9882          1.0020            1.0000         3.21
IVF-Binary-256-nl316-np25-rf20-random (query)            505.69       335.54       841.23       0.9985          1.0002            1.0000         3.21
IVF-Binary-256-nl316-random (self)                       505.69       467.39       973.09       0.9895          1.0017            1.0000         3.21
IVF-Binary-256-nl158-np7-rf0-pca (query)                 984.31        89.10     1_073.41       0.5805          1.4997            1.3940         2.74
IVF-Binary-256-nl158-np12-rf0-pca (query)                984.31       100.58     1_084.89       0.5790          1.5115            1.4002         2.74
IVF-Binary-256-nl158-np17-rf0-pca (query)                984.31       103.35     1_087.66       0.5784          1.5193            1.4023         2.74
IVF-Binary-256-nl158-np7-rf10-pca (query)                984.31       198.50     1_182.82       0.9911          1.0014            1.0000         2.74
IVF-Binary-256-nl158-np7-rf20-pca (query)                984.31       314.92     1_299.23       0.9984          1.0002            1.0000         2.74
IVF-Binary-256-nl158-np12-rf10-pca (query)               984.31       201.19     1_185.50       0.9906          1.0015            1.0000         2.74
IVF-Binary-256-nl158-np12-rf20-pca (query)               984.31       322.04     1_306.35       0.9986          1.0002            1.0000         2.74
IVF-Binary-256-nl158-np17-rf10-pca (query)               984.31       208.29     1_192.61       0.9902          1.0016            1.0000         2.74
IVF-Binary-256-nl158-np17-rf20-pca (query)               984.31       326.81     1_311.12       0.9985          1.0002            1.0000         2.74
IVF-Binary-256-nl158-pca (self)                          984.31       450.42     1_434.74       0.9909          1.0014            1.0000         2.74
IVF-Binary-256-nl223-np11-rf0-pca (query)                641.92        96.55       738.48       0.5803          1.5034            1.3951         2.93
IVF-Binary-256-nl223-np14-rf0-pca (query)                641.92       105.93       747.85       0.5797          1.5083            1.3974         2.93
IVF-Binary-256-nl223-np21-rf0-pca (query)                641.92       110.24       752.16       0.5789          1.5174            1.3997         2.93
IVF-Binary-256-nl223-np11-rf10-pca (query)               641.92       204.71       846.63       0.9910          1.0015            1.0000         2.93
IVF-Binary-256-nl223-np11-rf20-pca (query)               641.92       317.63       959.56       0.9987          1.0002            1.0000         2.93
IVF-Binary-256-nl223-np14-rf10-pca (query)               641.92       203.65       845.57       0.9906          1.0015            1.0000         2.93
IVF-Binary-256-nl223-np14-rf20-pca (query)               641.92       327.31       969.23       0.9987          1.0002            1.0000         2.93
IVF-Binary-256-nl223-np21-rf10-pca (query)               641.92       212.28       854.20       0.9902          1.0016            1.0000         2.93
IVF-Binary-256-nl223-np21-rf20-pca (query)               641.92       327.79       969.72       0.9985          1.0002            1.0000         2.93
IVF-Binary-256-nl223-pca (self)                          641.92       449.41     1_091.33       0.9910          1.0014            1.0000         2.93
IVF-Binary-256-nl316-np15-rf0-pca (query)                710.55       105.08       815.63       0.5801          1.5018            1.3952         3.21
IVF-Binary-256-nl316-np17-rf0-pca (query)                710.55       108.57       819.12       0.5799          1.5047            1.3966         3.21
IVF-Binary-256-nl316-np25-rf0-pca (query)                710.55       113.30       823.85       0.5792          1.5123            1.3987         3.21
IVF-Binary-256-nl316-np15-rf10-pca (query)               710.55       220.57       931.12       0.9912          1.0014            1.0000         3.21
IVF-Binary-256-nl316-np15-rf20-pca (query)               710.55       323.64     1_034.19       0.9988          1.0001            1.0000         3.21
IVF-Binary-256-nl316-np17-rf10-pca (query)               710.55       209.69       920.25       0.9910          1.0014            1.0000         3.21
IVF-Binary-256-nl316-np17-rf20-pca (query)               710.55       327.29     1_037.84       0.9988          1.0001            1.0000         3.21
IVF-Binary-256-nl316-np25-rf10-pca (query)               710.55       217.84       928.40       0.9903          1.0016            1.0000         3.21
IVF-Binary-256-nl316-np25-rf20-pca (query)               710.55       332.06     1_042.62       0.9986          1.0002            1.0000         3.21
IVF-Binary-256-nl316-pca (self)                          710.55       466.57     1_177.12       0.9914          1.0013            1.0000         3.21
IVF-Binary-512-nl158-np7-rf0-random (query)              884.92       126.50     1_011.42       0.5923          1.6024            1.4637         5.02
IVF-Binary-512-nl158-np12-rf0-random (query)             884.92       137.29     1_022.21       0.5899          1.6236            1.4762         5.02
IVF-Binary-512-nl158-np17-rf0-random (query)             884.92       147.57     1_032.49       0.5889          1.6376            1.4825         5.02
IVF-Binary-512-nl158-np7-rf10-random (query)             884.92       233.33     1_118.25       0.9970          1.0004            1.0000         5.02
IVF-Binary-512-nl158-np7-rf20-random (query)             884.92       347.38     1_232.30       0.9992          1.0001            1.0000         5.02
IVF-Binary-512-nl158-np12-rf10-random (query)            884.92       242.40     1_127.32       0.9971          1.0004            1.0000         5.02
IVF-Binary-512-nl158-np12-rf20-random (query)            884.92       360.81     1_245.73       0.9997          1.0000            1.0000         5.02
IVF-Binary-512-nl158-np17-rf10-random (query)            884.92       252.53     1_137.44       0.9969          1.0004            1.0000         5.02
IVF-Binary-512-nl158-np17-rf20-random (query)            884.92       373.97     1_258.88       0.9997          1.0000            1.0000         5.02
IVF-Binary-512-nl158-random (self)                       884.92       605.21     1_490.13       0.9974          1.0003            1.0000         5.02
IVF-Binary-512-nl223-np11-rf0-random (query)             545.73       134.65       680.37       0.5911          1.6103            1.4676         5.21
IVF-Binary-512-nl223-np14-rf0-random (query)             545.73       138.91       684.64       0.5902          1.6197            1.4730         5.21
IVF-Binary-512-nl223-np21-rf0-random (query)             545.73       151.82       697.55       0.5889          1.6399            1.4803         5.21
IVF-Binary-512-nl223-np11-rf10-random (query)            545.73       253.68       799.41       0.9973          1.0004            1.0000         5.21
IVF-Binary-512-nl223-np11-rf20-random (query)            545.73       379.44       925.17       0.9997          1.0000            1.0000         5.21
IVF-Binary-512-nl223-np14-rf10-random (query)            545.73       248.20       793.93       0.9972          1.0004            1.0000         5.21
IVF-Binary-512-nl223-np14-rf20-random (query)            545.73       380.75       926.48       0.9997          1.0000            1.0000         5.21
IVF-Binary-512-nl223-np21-rf10-random (query)            545.73       261.41       807.14       0.9970          1.0004            1.0000         5.21
IVF-Binary-512-nl223-np21-rf20-random (query)            545.73       385.86       931.59       0.9997          1.0000            1.0000         5.21
IVF-Binary-512-nl223-random (self)                       545.73       614.42     1_160.15       0.9974          1.0003            1.0000         5.21
IVF-Binary-512-nl316-np15-rf0-random (query)             618.89       142.77       761.67       0.5912          1.6086            1.4684         5.48
IVF-Binary-512-nl316-np17-rf0-random (query)             618.89       145.25       764.15       0.5909          1.6125            1.4703         5.48
IVF-Binary-512-nl316-np25-rf0-random (query)             618.89       154.28       773.17       0.5898          1.6268            1.4764         5.48
IVF-Binary-512-nl316-np15-rf10-random (query)            618.89       250.08       868.98       0.9974          1.0003            1.0000         5.48
IVF-Binary-512-nl316-np15-rf20-random (query)            618.89       380.09       998.99       0.9998          1.0000            1.0000         5.48
IVF-Binary-512-nl316-np17-rf10-random (query)            618.89       250.71       869.60       0.9974          1.0004            1.0000         5.48
IVF-Binary-512-nl316-np17-rf20-random (query)            618.89       382.28     1_001.17       0.9998          1.0000            1.0000         5.48
IVF-Binary-512-nl316-np25-rf10-random (query)            618.89       259.53       878.42       0.9971          1.0004            1.0000         5.48
IVF-Binary-512-nl316-np25-rf20-random (query)            618.89       388.46     1_007.35       0.9997          1.0000            1.0000         5.48
IVF-Binary-512-nl316-random (self)                       618.89       620.21     1_239.10       0.9976          1.0003            1.0000         5.48
IVF-Binary-512-nl158-np7-rf0-pca (query)               1_086.84       125.00     1_211.85       0.6430          1.3848            1.2898         5.02
IVF-Binary-512-nl158-np12-rf0-pca (query)              1_086.84       142.82     1_229.67       0.6414          1.3948            1.2956         5.02
IVF-Binary-512-nl158-np17-rf0-pca (query)              1_086.84       147.76     1_234.60       0.6408          1.4027            1.2984         5.02
IVF-Binary-512-nl158-np7-rf10-pca (query)              1_086.84       248.60     1_335.45       0.9980          1.0003            1.0000         5.02
IVF-Binary-512-nl158-np7-rf20-pca (query)              1_086.84       346.36     1_433.21       0.9993          1.0001            1.0000         5.02
IVF-Binary-512-nl158-np12-rf10-pca (query)             1_086.84       246.43     1_333.27       0.9982          1.0002            1.0000         5.02
IVF-Binary-512-nl158-np12-rf20-pca (query)             1_086.84       362.11     1_448.95       0.9998          1.0000            1.0000         5.02
IVF-Binary-512-nl158-np17-rf10-pca (query)             1_086.84       253.76     1_340.60       0.9981          1.0003            1.0000         5.02
IVF-Binary-512-nl158-np17-rf20-pca (query)             1_086.84       377.71     1_464.55       0.9998          1.0000            1.0000         5.02
IVF-Binary-512-nl158-pca (self)                        1_086.84       610.99     1_697.84       0.9983          1.0002            1.0000         5.02
IVF-Binary-512-nl223-np11-rf0-pca (query)                748.32       134.71       883.03       0.6422          1.3884            1.2919         5.21
IVF-Binary-512-nl223-np14-rf0-pca (query)                748.32       139.43       887.75       0.6415          1.3935            1.2938         5.21
IVF-Binary-512-nl223-np21-rf0-pca (query)                748.32       149.63       897.96       0.6407          1.4024            1.2975         5.21
IVF-Binary-512-nl223-np11-rf10-pca (query)               748.32       247.76       996.08       0.9983          1.0002            1.0000         5.21
IVF-Binary-512-nl223-np11-rf20-pca (query)               748.32       371.96     1_120.28       0.9997          1.0000            1.0000         5.21
IVF-Binary-512-nl223-np14-rf10-pca (query)               748.32       248.26       996.59       0.9983          1.0002            1.0000         5.21
IVF-Binary-512-nl223-np14-rf20-pca (query)               748.32       373.28     1_121.61       0.9998          1.0000            1.0000         5.21
IVF-Binary-512-nl223-np21-rf10-pca (query)               748.32       259.70     1_008.03       0.9981          1.0003            1.0000         5.21
IVF-Binary-512-nl223-np21-rf20-pca (query)               748.32       390.57     1_138.89       0.9998          1.0000            1.0000         5.21
IVF-Binary-512-nl223-pca (self)                          748.32       605.94     1_354.26       0.9984          1.0002            1.0000         5.21
IVF-Binary-512-nl316-np15-rf0-pca (query)                815.35       148.06       963.41       0.6423          1.3903            1.2927         5.48
IVF-Binary-512-nl316-np17-rf0-pca (query)                815.35       148.94       964.29       0.6420          1.3925            1.2937         5.48
IVF-Binary-512-nl316-np25-rf0-pca (query)                815.35       157.70       973.06       0.6414          1.3991            1.2961         5.48
IVF-Binary-512-nl316-np15-rf10-pca (query)               815.35       268.76     1_084.11       0.9984          1.0002            1.0000         5.48
IVF-Binary-512-nl316-np15-rf20-pca (query)               815.35       374.68     1_190.03       0.9998          1.0000            1.0000         5.48
IVF-Binary-512-nl316-np17-rf10-pca (query)               815.35       249.60     1_064.95       0.9983          1.0002            1.0000         5.48
IVF-Binary-512-nl316-np17-rf20-pca (query)               815.35       378.96     1_194.31       0.9999          1.0000            1.0000         5.48
IVF-Binary-512-nl316-np25-rf10-pca (query)               815.35       260.31     1_075.66       0.9982          1.0002            1.0000         5.48
IVF-Binary-512-nl316-np25-rf20-pca (query)               815.35       385.69     1_201.04       0.9999          1.0000            1.0000         5.48
IVF-Binary-512-nl316-pca (self)                          815.35       623.60     1_438.95       0.9985          1.0002            1.0000         5.48
IVF-Binary-1024-nl158-np7-rf0-random (query)           1_091.12       201.69     1_292.80       0.6490          1.4418            1.3313         9.57
IVF-Binary-1024-nl158-np12-rf0-random (query)          1_091.12       217.93     1_309.05       0.6468          1.4581            1.3407         9.57
IVF-Binary-1024-nl158-np17-rf0-random (query)          1_091.12       234.60     1_325.72       0.6459          1.4688            1.3450         9.57
IVF-Binary-1024-nl158-np7-rf10-random (query)          1_091.12       316.54     1_407.65       0.9990          1.0002            1.0000         9.57
IVF-Binary-1024-nl158-np7-rf20-random (query)          1_091.12       446.27     1_537.38       0.9993          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np12-rf10-random (query)         1_091.12       339.00     1_430.12       0.9994          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np12-rf20-random (query)         1_091.12       475.30     1_566.42       0.9999          1.0000            1.0000         9.57
IVF-Binary-1024-nl158-np17-rf10-random (query)         1_091.12       360.13     1_451.25       0.9994          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np17-rf20-random (query)         1_091.12       499.32     1_590.44       0.9999          1.0000            1.0000         9.57
IVF-Binary-1024-nl158-random (self)                    1_091.12       937.12     2_028.24       0.9995          1.0001            1.0000         9.57
IVF-Binary-1024-nl223-np11-rf0-random (query)            744.04       212.95       957.00       0.6479          1.4492            1.3354         9.76
IVF-Binary-1024-nl223-np14-rf0-random (query)            744.04       216.94       960.98       0.6470          1.4558            1.3394         9.76
IVF-Binary-1024-nl223-np21-rf0-random (query)            744.04       237.75       981.79       0.6459          1.4693            1.3443         9.76
IVF-Binary-1024-nl223-np11-rf10-random (query)           744.04       332.66     1_076.71       0.9993          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np11-rf20-random (query)           744.04       466.75     1_210.79       0.9998          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-np14-rf10-random (query)           744.04       339.49     1_083.53       0.9994          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np14-rf20-random (query)           744.04       496.89     1_240.93       0.9999          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-np21-rf10-random (query)           744.04       361.55     1_105.59       0.9994          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np21-rf20-random (query)           744.04       498.90     1_242.94       0.9999          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-random (self)                      744.04       929.67     1_673.71       0.9995          1.0001            1.0000         9.76
IVF-Binary-1024-nl316-np15-rf0-random (query)            817.09       222.25     1_039.34       0.6477          1.4477            1.3364        10.03
IVF-Binary-1024-nl316-np17-rf0-random (query)            817.09       225.39     1_042.48       0.6473          1.4509            1.3386        10.03
IVF-Binary-1024-nl316-np25-rf0-random (query)            817.09       239.19     1_056.28       0.6464          1.4612            1.3420        10.03
IVF-Binary-1024-nl316-np15-rf10-random (query)           817.09       345.90     1_162.99       0.9995          1.0001            1.0000        10.03
IVF-Binary-1024-nl316-np15-rf20-random (query)           817.09       471.91     1_289.00       0.9999          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np17-rf10-random (query)           817.09       349.98     1_167.07       0.9995          1.0001            1.0000        10.03
IVF-Binary-1024-nl316-np17-rf20-random (query)           817.09       484.61     1_301.70       0.9999          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np25-rf10-random (query)           817.09       372.13     1_189.22       0.9994          1.0001            1.0000        10.03
IVF-Binary-1024-nl316-np25-rf20-random (query)           817.09       498.07     1_315.16       0.9999          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-random (self)                      817.09       943.60     1_760.70       0.9995          1.0001            1.0000        10.03
IVF-Binary-1024-nl158-np7-rf0-pca (query)              1_302.59       206.63     1_509.21       0.6824          1.3199            1.2381         9.57
IVF-Binary-1024-nl158-np12-rf0-pca (query)             1_302.59       218.96     1_521.55       0.6809          1.3292            1.2440         9.57
IVF-Binary-1024-nl158-np17-rf0-pca (query)             1_302.59       237.01     1_539.60       0.6803          1.3354            1.2457         9.57
IVF-Binary-1024-nl158-np7-rf10-pca (query)             1_302.59       312.70     1_615.29       0.9991          1.0002            1.0000         9.57
IVF-Binary-1024-nl158-np7-rf20-pca (query)             1_302.59       440.99     1_743.58       0.9994          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np12-rf10-pca (query)            1_302.59       339.34     1_641.93       0.9996          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np12-rf20-pca (query)            1_302.59       469.01     1_771.60       0.9999          1.0000            1.0000         9.57
IVF-Binary-1024-nl158-np17-rf10-pca (query)            1_302.59       353.68     1_656.27       0.9996          1.0001            1.0000         9.57
IVF-Binary-1024-nl158-np17-rf20-pca (query)            1_302.59       490.60     1_793.19       1.0000          1.0000            1.0000         9.57
IVF-Binary-1024-nl158-pca (self)                       1_302.59       953.31     2_255.90       0.9997          1.0000            1.0000         9.57
IVF-Binary-1024-nl223-np11-rf0-pca (query)               956.49       213.01     1_169.51       0.6818          1.3245            1.2403         9.76
IVF-Binary-1024-nl223-np14-rf0-pca (query)               956.49       217.86     1_174.35       0.6812          1.3284            1.2421         9.76
IVF-Binary-1024-nl223-np21-rf0-pca (query)               956.49       237.63     1_194.12       0.6805          1.3347            1.2444         9.76
IVF-Binary-1024-nl223-np11-rf10-pca (query)              956.49       326.62     1_283.12       0.9996          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np11-rf20-pca (query)              956.49       456.45     1_412.94       0.9998          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-np14-rf10-pca (query)              956.49       336.75     1_293.24       0.9996          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np14-rf20-pca (query)              956.49       467.01     1_423.50       0.9999          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-np21-rf10-pca (query)              956.49       355.92     1_312.41       0.9996          1.0001            1.0000         9.76
IVF-Binary-1024-nl223-np21-rf20-pca (query)              956.49       493.64     1_450.14       1.0000          1.0000            1.0000         9.76
IVF-Binary-1024-nl223-pca (self)                         956.49       935.18     1_891.67       0.9997          1.0000            1.0000         9.76
IVF-Binary-1024-nl316-np15-rf0-pca (query)             1_024.08       225.14     1_249.22       0.6816          1.3253            1.2414        10.03
IVF-Binary-1024-nl316-np17-rf0-pca (query)             1_024.08       225.31     1_249.39       0.6814          1.3274            1.2423        10.03
IVF-Binary-1024-nl316-np25-rf0-pca (query)             1_024.08       243.78     1_267.86       0.6807          1.3324            1.2441        10.03
IVF-Binary-1024-nl316-np15-rf10-pca (query)            1_024.08       347.48     1_371.56       0.9996          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np15-rf20-pca (query)            1_024.08       469.71     1_493.79       0.9999          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np17-rf10-pca (query)            1_024.08       348.61     1_372.69       0.9997          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np17-rf20-pca (query)            1_024.08       479.87     1_503.95       1.0000          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np25-rf10-pca (query)            1_024.08       370.73     1_394.81       0.9996          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-np25-rf20-pca (query)            1_024.08       499.63     1_523.71       1.0000          1.0000            1.0000        10.03
IVF-Binary-1024-nl316-pca (self)                       1_024.08       987.53     2_011.61       0.9997          1.0000            1.0000        10.03
IVF-Binary-768-nl158-np7-rf0-sign (query)                731.49       364.23     1_095.71       0.0586          8.1028            7.3268         5.04
IVF-Binary-768-nl158-np12-rf0-sign (query)               731.49       381.35     1_112.84       0.0528          9.2510            8.0343         5.04
IVF-Binary-768-nl158-np17-rf0-sign (query)               731.49       394.74     1_126.23       0.0502         10.0667            8.5611         5.04
IVF-Binary-768-nl158-np7-rf10-sign (query)               731.49       460.07     1_191.56       0.3183          1.8648            1.7517         5.04
IVF-Binary-768-nl158-np7-rf20-sign (query)               731.49       797.71     1_529.19       0.4866          1.4716            1.3702         5.04
IVF-Binary-768-nl158-np12-rf10-sign (query)              731.49       461.50     1_192.99       0.2828          1.9816            1.8596         5.04
IVF-Binary-768-nl158-np12-rf20-sign (query)              731.49       833.99     1_565.48       0.4301          1.5624            1.4527         5.04
IVF-Binary-768-nl158-np17-rf10-sign (query)              731.49       476.67     1_208.16       0.2674          2.0498            1.9133         5.04
IVF-Binary-768-nl158-np17-rf20-sign (query)              731.49       849.87     1_581.36       0.4054          1.6078            1.4987         5.04
IVF-Binary-768-nl158-sign (self)                         731.49     1_308.22     2_039.71       0.2944          1.9461            1.8230         5.04
IVF-Binary-768-nl223-np11-rf0-sign (query)               382.19       372.07       754.26       0.0576          8.2518            7.3733         5.23
IVF-Binary-768-nl223-np14-rf0-sign (query)               382.19       380.83       763.02       0.0551          8.6834            7.6674         5.23
IVF-Binary-768-nl223-np21-rf0-sign (query)               382.19       394.33       776.52       0.0516          9.5662            8.2933         5.23
IVF-Binary-768-nl223-np11-rf10-sign (query)              382.19       455.21       837.40       0.3089          1.8833            1.7710         5.23
IVF-Binary-768-nl223-np11-rf20-sign (query)              382.19       812.95     1_195.14       0.4712          1.4806            1.3939         5.23
IVF-Binary-768-nl223-np14-rf10-sign (query)              382.19       461.42       843.61       0.2945          1.9305            1.8092         5.23
IVF-Binary-768-nl223-np14-rf20-sign (query)              382.19       830.24     1_212.43       0.4486          1.5152            1.4266         5.23
IVF-Binary-768-nl223-np21-rf10-sign (query)              382.19       477.10       859.28       0.2746          2.0094            1.8730         5.23
IVF-Binary-768-nl223-np21-rf20-sign (query)              382.19       845.47     1_227.66       0.4160          1.5734            1.4836         5.23
IVF-Binary-768-nl223-sign (self)                         382.19     1_315.70     1_697.89       0.3066          1.8971            1.7753         5.23
IVF-Binary-768-nl316-np15-rf0-sign (query)               456.48       381.25       837.73       0.0578          8.0396            7.2472         5.51
IVF-Binary-768-nl316-np17-rf0-sign (query)               456.48       390.64       847.12       0.0567          8.2545            7.4105         5.51
IVF-Binary-768-nl316-np25-rf0-sign (query)               456.48       399.11       855.59       0.0535          8.9914            7.9034         5.51
IVF-Binary-768-nl316-np15-rf10-sign (query)              456.48       464.25       920.73       0.3154          1.8548            1.7481         5.51
IVF-Binary-768-nl316-np15-rf20-sign (query)              456.48       824.34     1_280.82       0.4766          1.4696            1.3796         5.51
IVF-Binary-768-nl316-np17-rf10-sign (query)              456.48       468.09       924.57       0.3078          1.8784            1.7688         5.51
IVF-Binary-768-nl316-np17-rf20-sign (query)              456.48       828.98     1_285.46       0.4650          1.4877            1.3979         5.51
IVF-Binary-768-nl316-np25-rf10-sign (query)              456.48       478.52       935.00       0.2871          1.9530            1.8316         5.51
IVF-Binary-768-nl316-np25-rf20-sign (query)              456.48       857.19     1_313.67       0.4311          1.5454            1.4535         5.51
IVF-Binary-768-nl316-sign (self)                         456.48     1_322.80     1_779.29       0.3198          1.8447            1.7339         5.51
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### <u>RaBitQ (IVF and exhaustive)</u>

[RaBitQ](https://arxiv.org/abs/2405.12497) binarises against a centroid and
keeps enough side information to reconstruct an unbiased distance estimate, so
it holds up without re-ranking where plain sign bits do not. Better the higher
the dimensionality. `ExhaustiveRaBitQ` trains its own `sqrt(n)` centroids;
`IVF-RaBitQ` reuses the IVF centroids directly. The price against a plain binary
index is query speed, since the approximate distance is more work than a popcount.

**Tunable parameters *(RaBitQ)*:**

- *n_probe*: `ExhaustiveRaBitQ` is exhaustive only in the sense that there is no
  IVF above it. The query still probes a share of its own `sqrt(n)` centroids,
  25% of them when left at `None`, which is what the grid runs. It is not swept.
- *reranking_factor (rf)*: The RaBitQ estimate picks the candidates, then the
  on-disk vectors are loaded and re-scored exactly. `10` means `10 * k` vectors
  get re-scored. `rfB` is the default (`None`): every estimate carries an error
  bound, and only candidates whose lower bound still beats the current k-th
  distance are re-scored, so the shortlist sizes itself per query. The
  exhaustive grid runs `rf0` (the estimate alone, no re-ranking), `5`, `10`,
  `20` and `B`; the IVF grid runs `rf0`, `10`, `20` and `B`.
- *ex_bits (ex)*: Magnitude bits per coordinate on top of the sign bit, `0` by
  default. With `ex_bits > 0` the candidates the one-bit bound cannot rule out
  are re-scored on the wider code instead of from disk, so there is no store at
  all. The `ex` rows run `2`, `4` and `8` at `nl = sqrt(n)` with `np` at
  `sqrt(nlist)` and 5% of `nlist`.

**Tunable parameters *(IVF-specific)*:**

- *Number of lists (nl)*: Number of k-means clusters, `sqrt(n)` as a default.
  The grid runs `sqrt(n/2)`, `sqrt(n)` and `sqrt(2n)`.
- *Number of probes (np)*: `sqrt(nlist)`, `sqrt(2 * nlist)` and 5% of `nlist`,
  deduplicated.

Self queries run at `reranking_factor = 10` for the exhaustive index and at the
bound-gated default for IVF, the latter at `np = sqrt(2 * nlist)`.

#### Correlated data

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.37       711.54       743.91       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.37     2_424.40     2_456.78       1.0000          1.0000            1.0000        48.83
ExhaustiveRaBitQ-rf0 (query)                             281.74        58.95       340.69       0.4606          1.0607            1.0622         2.57
ExhaustiveRaBitQ-rf5 (query)                             281.74       111.58       393.32       0.8112          1.0066            1.0052         2.57
ExhaustiveRaBitQ-rf10 (query)                            281.74       159.42       441.16       0.9218          1.0021            1.0006         2.57
ExhaustiveRaBitQ-rf20 (query)                            281.74       243.00       524.74       0.9808          1.0004            1.0000         2.57
ExhaustiveRaBitQ-rfB (query)                             281.74       154.38       436.12       0.9781          1.0005            1.0000         2.57
ExhaustiveRaBitQ (self)                                  281.74       491.61       773.35       0.9223          1.0021            1.0006         2.57
IVF-RaBitQ-nl158-np7-rf0 (query)                         318.17        46.99       365.16       0.4734          1.0570            1.0595         2.68
IVF-RaBitQ-nl158-np12-rf0 (query)                        318.17        49.44       367.60       0.4734          1.0570            1.0595         2.68
IVF-RaBitQ-nl158-np17-rf0 (query)                        318.17        52.27       370.44       0.4734          1.0570            1.0595         2.68
IVF-RaBitQ-nl158-np7-rf10 (query)                        318.17       122.58       440.75       0.9288          1.0018            1.0003         2.68
IVF-RaBitQ-nl158-np7-rf20 (query)                        318.17       190.44       508.61       0.9834          1.0003            1.0000         2.68
IVF-RaBitQ-nl158-np7-rfB (query)                         318.17       108.01       426.17       0.9780          1.0005            1.0000         2.68
IVF-RaBitQ-nl158-np12-rf10 (query)                       318.17       129.55       447.72       0.9288          1.0018            1.0003         2.68
IVF-RaBitQ-nl158-np12-rf20 (query)                       318.17       194.01       512.18       0.9834          1.0003            1.0000         2.68
IVF-RaBitQ-nl158-np12-rfB (query)                        318.17       110.63       428.79       0.9780          1.0005            1.0000         2.68
IVF-RaBitQ-nl158-np17-rf10 (query)                       318.17       128.51       446.68       0.9288          1.0018            1.0003         2.68
IVF-RaBitQ-nl158-np17-rf20 (query)                       318.17       196.65       514.82       0.9834          1.0003            1.0000         2.68
IVF-RaBitQ-nl158-np17-rfB (query)                        318.17       112.33       430.50       0.9780          1.0005            1.0000         2.68
IVF-RaBitQ-nl158 (self)                                  318.17       342.85       661.02       0.9784          1.0005            1.0000         2.68
IVF-RaBitQ-nl223-np11-rf0 (query)                        186.32        50.11       236.44       0.4803          1.0550            1.0574         2.83
IVF-RaBitQ-nl223-np14-rf0 (query)                        186.32        51.73       238.06       0.4803          1.0550            1.0574         2.83
IVF-RaBitQ-nl223-np21-rf0 (query)                        186.32        54.95       241.27       0.4803          1.0550            1.0574         2.83
IVF-RaBitQ-nl223-np11-rf10 (query)                       186.32       122.57       308.89       0.9340          1.0017            1.0001         2.83
IVF-RaBitQ-nl223-np11-rf20 (query)                       186.32       190.39       376.72       0.9847          1.0003            1.0000         2.83
IVF-RaBitQ-nl223-np11-rfB (query)                        186.32       109.01       295.33       0.9783          1.0005            1.0000         2.83
IVF-RaBitQ-nl223-np14-rf10 (query)                       186.32       124.34       310.66       0.9340          1.0017            1.0001         2.83
IVF-RaBitQ-nl223-np14-rf20 (query)                       186.32       191.91       378.23       0.9847          1.0003            1.0000         2.83
IVF-RaBitQ-nl223-np14-rfB (query)                        186.32       111.14       297.47       0.9783          1.0005            1.0000         2.83
IVF-RaBitQ-nl223-np21-rf10 (query)                       186.32       129.44       315.76       0.9340          1.0017            1.0001         2.83
IVF-RaBitQ-nl223-np21-rf20 (query)                       186.32       195.03       381.35       0.9847          1.0003            1.0000         2.83
IVF-RaBitQ-nl223-np21-rfB (query)                        186.32       111.62       297.94       0.9783          1.0005            1.0000         2.83
IVF-RaBitQ-nl223 (self)                                  186.32       337.46       523.79       0.9781          1.0005            1.0000         2.83
IVF-RaBitQ-nl316-np15-rf0 (query)                        210.29        52.90       263.19       0.4874          1.0531            1.0555         3.05
IVF-RaBitQ-nl316-np17-rf0 (query)                        210.29        53.26       263.55       0.4874          1.0531            1.0555         3.05
IVF-RaBitQ-nl316-np25-rf0 (query)                        210.29        57.98       268.27       0.4874          1.0531            1.0555         3.05
IVF-RaBitQ-nl316-np15-rf10 (query)                       210.29       123.48       333.77       0.9356          1.0016            1.0001         3.05
IVF-RaBitQ-nl316-np15-rf20 (query)                       210.29       188.70       398.99       0.9853          1.0003            1.0000         3.05
IVF-RaBitQ-nl316-np15-rfB (query)                        210.29       108.20       318.49       0.9779          1.0005            1.0000         3.05
IVF-RaBitQ-nl316-np17-rf10 (query)                       210.29       122.91       333.21       0.9356          1.0016            1.0001         3.05
IVF-RaBitQ-nl316-np17-rf20 (query)                       210.29       194.67       404.97       0.9853          1.0003            1.0000         3.05
IVF-RaBitQ-nl316-np17-rfB (query)                        210.29       107.05       317.35       0.9779          1.0005            1.0000         3.05
IVF-RaBitQ-nl316-np25-rf10 (query)                       210.29       126.97       337.27       0.9356          1.0016            1.0001         3.05
IVF-RaBitQ-nl316-np25-rf20 (query)                       210.29       207.24       417.53       0.9853          1.0003            1.0000         3.05
IVF-RaBitQ-nl316-np25-rfB (query)                        210.29       110.74       321.03       0.9779          1.0005            1.0000         3.05
IVF-RaBitQ-nl316 (self)                                  210.29       335.42       545.71       0.9781          1.0005            1.0000         3.05
IVF-RaBitQ-nl223-ex2-np14 (query)                        218.11       119.77       337.88       0.8667          1.0029            1.0025         6.26
IVF-RaBitQ-nl223-ex2-np21 (query)                        218.11       123.96       342.08       0.8667          1.0029            1.0025         6.26
IVF-RaBitQ-nl223-ex4-np14 (query)                        215.27       134.69       349.96       0.9451          1.0007            1.0002         9.32
IVF-RaBitQ-nl223-ex4-np21 (query)                        215.27       140.66       355.93       0.9451          1.0007            1.0002         9.32
IVF-RaBitQ-nl223-ex8-np14 (query)                        242.96       121.59       364.55       0.9713          1.0005            1.0000        15.42
IVF-RaBitQ-nl223-ex8-np21 (query)                        242.96       124.30       367.26       0.9713          1.0005            1.0000        15.42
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
Benchmark: 50k samples, 512D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.46     1_316.95     1_384.40       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.46     4_464.35     4_531.81       1.0000          1.0000            1.0000        97.66
ExhaustiveRaBitQ-rf0 (query)                             477.25        95.92       573.17       0.4507          1.0423            1.0441         4.36
ExhaustiveRaBitQ-rf5 (query)                             477.25       160.46       637.70       0.7819          1.0054            1.0046         4.36
ExhaustiveRaBitQ-rf10 (query)                            477.25       220.45       697.70       0.9002          1.0019            1.0009         4.36
ExhaustiveRaBitQ-rf20 (query)                            477.25       338.64       815.89       0.9722          1.0004            1.0000         4.36
ExhaustiveRaBitQ-rfB (query)                             477.25       313.40       790.65       0.9712          1.0005            1.0000         4.36
ExhaustiveRaBitQ (self)                                  477.25       663.07     1_140.31       0.9006          1.0019            1.0009         4.36
IVF-RaBitQ-nl158-np7-rf0 (query)                         596.43        81.73       678.16       0.4608          1.0404            1.0426         4.58
IVF-RaBitQ-nl158-np12-rf0 (query)                        596.43        85.49       681.92       0.4608          1.0404            1.0426         4.58
IVF-RaBitQ-nl158-np17-rf0 (query)                        596.43        88.82       685.25       0.4608          1.0404            1.0426         4.58
IVF-RaBitQ-nl158-np7-rf10 (query)                        596.43       193.81       790.24       0.9057          1.0018            1.0008         4.58
IVF-RaBitQ-nl158-np7-rf20 (query)                        596.43       296.49       892.91       0.9743          1.0004            1.0000         4.58
IVF-RaBitQ-nl158-np7-rfB (query)                         596.43       222.98       819.40       0.9716          1.0004            1.0000         4.58
IVF-RaBitQ-nl158-np12-rf10 (query)                       596.43       195.08       791.51       0.9057          1.0018            1.0008         4.58
IVF-RaBitQ-nl158-np12-rf20 (query)                       596.43       301.91       898.33       0.9743          1.0004            1.0000         4.58
IVF-RaBitQ-nl158-np12-rfB (query)                        596.43       232.60       829.03       0.9716          1.0004            1.0000         4.58
IVF-RaBitQ-nl158-np17-rf10 (query)                       596.43       202.82       799.25       0.9057          1.0018            1.0008         4.58
IVF-RaBitQ-nl158-np17-rf20 (query)                       596.43       305.52       901.95       0.9743          1.0004            1.0000         4.58
IVF-RaBitQ-nl158-np17-rfB (query)                        596.43       232.42       828.85       0.9716          1.0004            1.0000         4.58
IVF-RaBitQ-nl158 (self)                                  596.43       698.96     1_295.39       0.9713          1.0005            1.0000         4.58
IVF-RaBitQ-nl223-np11-rf0 (query)                        339.53        86.50       426.03       0.4649          1.0394            1.0418         4.89
IVF-RaBitQ-nl223-np14-rf0 (query)                        339.53        89.91       429.44       0.4649          1.0394            1.0418         4.89
IVF-RaBitQ-nl223-np21-rf0 (query)                        339.53        93.22       432.75       0.4649          1.0394            1.0418         4.89
IVF-RaBitQ-nl223-np11-rf10 (query)                       339.53       198.62       538.15       0.9108          1.0016            1.0007         4.89
IVF-RaBitQ-nl223-np11-rf20 (query)                       339.53       307.84       647.37       0.9760          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np11-rfB (query)                        339.53       220.37       559.90       0.9720          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np14-rf10 (query)                       339.53       200.91       540.44       0.9108          1.0016            1.0007         4.89
IVF-RaBitQ-nl223-np14-rf20 (query)                       339.53       304.69       644.22       0.9760          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np14-rfB (query)                        339.53       221.22       560.75       0.9720          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np21-rf10 (query)                       339.53       201.87       541.40       0.9108          1.0016            1.0007         4.89
IVF-RaBitQ-nl223-np21-rf20 (query)                       339.53       307.00       646.53       0.9760          1.0004            1.0000         4.89
IVF-RaBitQ-nl223-np21-rfB (query)                        339.53       223.24       562.77       0.9720          1.0004            1.0000         4.89
IVF-RaBitQ-nl223 (self)                                  339.53       670.95     1_010.48       0.9717          1.0004            1.0000         4.89
IVF-RaBitQ-nl316-np15-rf0 (query)                        395.17        93.24       488.41       0.4716          1.0383            1.0409         5.34
IVF-RaBitQ-nl316-np17-rf0 (query)                        395.17        92.90       488.06       0.4716          1.0383            1.0409         5.34
IVF-RaBitQ-nl316-np25-rf0 (query)                        395.17        97.81       492.97       0.4716          1.0383            1.0409         5.34
IVF-RaBitQ-nl316-np15-rf10 (query)                       395.17       202.42       597.59       0.9131          1.0016            1.0006         5.34
IVF-RaBitQ-nl316-np15-rf20 (query)                       395.17       301.49       696.66       0.9766          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np15-rfB (query)                        395.17       215.49       610.66       0.9718          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np17-rf10 (query)                       395.17       203.34       598.51       0.9131          1.0016            1.0006         5.34
IVF-RaBitQ-nl316-np17-rf20 (query)                       395.17       303.71       698.88       0.9766          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np17-rfB (query)                        395.17       215.98       611.15       0.9718          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np25-rf10 (query)                       395.17       207.23       602.40       0.9131          1.0016            1.0006         5.34
IVF-RaBitQ-nl316-np25-rf20 (query)                       395.17       309.75       704.91       0.9766          1.0004            1.0000         5.34
IVF-RaBitQ-nl316-np25-rfB (query)                        395.17       221.46       616.63       0.9718          1.0004            1.0000         5.34
IVF-RaBitQ-nl316 (self)                                  395.17       669.92     1_065.09       0.9718          1.0004            1.0000         5.34
IVF-RaBitQ-nl223-ex2-np14 (query)                        388.29       231.45       619.75       0.8652          1.0020            1.0017        11.37
IVF-RaBitQ-nl223-ex2-np21 (query)                        388.29       233.49       621.78       0.8652          1.0020            1.0017        11.37
IVF-RaBitQ-nl223-ex4-np14 (query)                        428.41       260.92       689.33       0.9419          1.0006            1.0002        17.48
IVF-RaBitQ-nl223-ex4-np21 (query)                        428.41       272.48       700.88       0.9419          1.0006            1.0002        17.48
IVF-RaBitQ-nl223-ex8-np14 (query)                        470.87       233.31       704.18       0.9676          1.0004            1.0000        29.68
IVF-RaBitQ-nl223-ex8-np21 (query)                        470.87       237.03       707.90       0.9676          1.0004            1.0000        29.68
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
Benchmark: 50k samples, 768D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.37     1_914.27     2_013.64       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.37     6_465.46     6_564.83       1.0000          1.0000            1.0000       146.48
ExhaustiveRaBitQ-rf0 (query)                             664.51       124.64       789.15       0.4433          1.0347            1.0365         6.14
ExhaustiveRaBitQ-rf5 (query)                             664.51       200.81       865.32       0.7655          1.0048            1.0041         6.14
ExhaustiveRaBitQ-rf10 (query)                            664.51       275.73       940.24       0.8877          1.0018            1.0009         6.14
ExhaustiveRaBitQ-rf20 (query)                            664.51       413.40     1_077.91       0.9654          1.0004            1.0000         6.14
ExhaustiveRaBitQ-rfB (query)                             664.51       425.51     1_090.02       0.9698          1.0004            1.0000         6.14
ExhaustiveRaBitQ (self)                                  664.51       817.40     1_481.91       0.8874          1.0018            1.0010         6.14
IVF-RaBitQ-nl158-np7-rf0 (query)                         861.45       105.02       966.47       0.4568          1.0324            1.0349         6.49
IVF-RaBitQ-nl158-np12-rf0 (query)                        861.45       110.13       971.58       0.4568          1.0324            1.0349         6.49
IVF-RaBitQ-nl158-np17-rf0 (query)                        861.45       114.97       976.42       0.4568          1.0324            1.0349         6.49
IVF-RaBitQ-nl158-np7-rf10 (query)                        861.45       242.82     1_104.27       0.8989          1.0015            1.0008         6.49
IVF-RaBitQ-nl158-np7-rf20 (query)                        861.45       365.15     1_226.59       0.9711          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np7-rfB (query)                         861.45       294.91     1_156.36       0.9698          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np12-rf10 (query)                       861.45       244.14     1_105.59       0.8989          1.0015            1.0008         6.49
IVF-RaBitQ-nl158-np12-rf20 (query)                       861.45       373.55     1_234.99       0.9711          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np12-rfB (query)                        861.45       302.61     1_164.05       0.9698          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np17-rf10 (query)                       861.45       248.57     1_110.02       0.8989          1.0015            1.0008         6.49
IVF-RaBitQ-nl158-np17-rf20 (query)                       861.45       378.91     1_240.36       0.9711          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np17-rfB (query)                        861.45       307.15     1_168.59       0.9698          1.0004            1.0000         6.49
IVF-RaBitQ-nl158 (self)                                  861.45       942.68     1_804.12       0.9691          1.0004            1.0000         6.49
IVF-RaBitQ-nl223-np11-rf0 (query)                        473.50       112.36       585.85       0.4625          1.0317            1.0342         6.99
IVF-RaBitQ-nl223-np14-rf0 (query)                        473.50       115.85       589.35       0.4625          1.0317            1.0342         6.99
IVF-RaBitQ-nl223-np21-rf0 (query)                        473.50       121.31       594.81       0.4625          1.0317            1.0342         6.99
IVF-RaBitQ-nl223-np11-rf10 (query)                       473.50       247.26       720.75       0.9024          1.0015            1.0007         6.99
IVF-RaBitQ-nl223-np11-rf20 (query)                       473.50       390.64       864.13       0.9720          1.0003            1.0000         6.99
IVF-RaBitQ-nl223-np11-rfB (query)                        473.50       290.44       763.94       0.9698          1.0004            1.0000         6.99
IVF-RaBitQ-nl223-np14-rf10 (query)                       473.50       248.93       722.43       0.9024          1.0015            1.0007         6.99
IVF-RaBitQ-nl223-np14-rf20 (query)                       473.50       375.31       848.81       0.9720          1.0003            1.0000         6.99
IVF-RaBitQ-nl223-np14-rfB (query)                        473.50       294.34       767.84       0.9698          1.0004            1.0000         6.99
IVF-RaBitQ-nl223-np21-rf10 (query)                       473.50       255.75       729.25       0.9024          1.0015            1.0007         6.99
IVF-RaBitQ-nl223-np21-rf20 (query)                       473.50       387.57       861.07       0.9720          1.0003            1.0000         6.99
IVF-RaBitQ-nl223-np21-rfB (query)                        473.50       298.79       772.29       0.9698          1.0004            1.0000         6.99
IVF-RaBitQ-nl223 (self)                                  473.50       915.70     1_389.20       0.9692          1.0004            1.0000         6.99
IVF-RaBitQ-nl316-np15-rf0 (query)                        544.70       122.18       666.89       0.4653          1.0312            1.0337         7.64
IVF-RaBitQ-nl316-np17-rf0 (query)                        544.70       124.22       668.92       0.4653          1.0312            1.0337         7.64
IVF-RaBitQ-nl316-np25-rf0 (query)                        544.70       132.04       676.74       0.4653          1.0312            1.0337         7.64
IVF-RaBitQ-nl316-np15-rf10 (query)                       544.70       257.99       802.70       0.9042          1.0014            1.0007         7.64
IVF-RaBitQ-nl316-np15-rf20 (query)                       544.70       384.40       929.10       0.9727          1.0003            1.0000         7.64
IVF-RaBitQ-nl316-np15-rfB (query)                        544.70       290.94       835.64       0.9696          1.0004            1.0000         7.64
IVF-RaBitQ-nl316-np17-rf10 (query)                       544.70       264.93       809.63       0.9042          1.0014            1.0007         7.64
IVF-RaBitQ-nl316-np17-rf20 (query)                       544.70       386.83       931.53       0.9727          1.0003            1.0000         7.64
IVF-RaBitQ-nl316-np17-rfB (query)                        544.70       293.79       838.49       0.9696          1.0004            1.0000         7.64
IVF-RaBitQ-nl316-np25-rf10 (query)                       544.70       264.44       809.14       0.9042          1.0014            1.0007         7.64
IVF-RaBitQ-nl316-np25-rf20 (query)                       544.70       399.11       943.81       0.9727          1.0003            1.0000         7.64
IVF-RaBitQ-nl316-np25-rfB (query)                        544.70       304.99       849.70       0.9696          1.0004            1.0000         7.64
IVF-RaBitQ-nl316 (self)                                  544.70       919.55     1_464.26       0.9693          1.0004            1.0000         7.64
IVF-RaBitQ-nl223-ex2-np14 (query)                        536.81       333.20       870.01       0.8637          1.0016            1.0014        16.49
IVF-RaBitQ-nl223-ex2-np21 (query)                        536.81       358.03       894.84       0.8637          1.0016            1.0014        16.49
IVF-RaBitQ-nl223-ex4-np14 (query)                        560.75       383.40       944.15       0.9396          1.0005            1.0001        25.65
IVF-RaBitQ-nl223-ex4-np21 (query)                        560.75       387.29       948.04       0.9396          1.0005            1.0001        25.65
IVF-RaBitQ-nl223-ex8-np14 (query)                        645.97       344.88       990.85       0.9652          1.0004            1.0000        43.96
IVF-RaBitQ-nl223-ex8-np21 (query)                        645.97       345.55       991.52       0.9652          1.0004            1.0000        43.96
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.39       721.53       753.92       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.39     2_434.45     2_466.84       1.0000          1.0000            1.0000        48.83
ExhaustiveRaBitQ-rf0 (query)                             280.28        78.62       358.90       0.6880          1.0345            1.0329         2.56
ExhaustiveRaBitQ-rf5 (query)                             280.28       131.10       411.38       0.9898          1.0003            1.0000         2.56
ExhaustiveRaBitQ-rf10 (query)                            280.28       189.63       469.91       0.9996          1.0000            1.0000         2.56
ExhaustiveRaBitQ-rf20 (query)                            280.28       279.30       559.58       1.0000          1.0000            1.0000         2.56
ExhaustiveRaBitQ-rfB (query)                             280.28       127.89       408.17       0.9961          1.0001            1.0000         2.56
ExhaustiveRaBitQ (self)                                  280.28       586.00       866.28       0.9997          1.0000            1.0000         2.56
IVF-RaBitQ-nl158-np7-rf0 (query)                         317.13        48.95       366.08       0.6915          1.0337            1.0323         2.67
IVF-RaBitQ-nl158-np12-rf0 (query)                        317.13        50.32       367.45       0.6915          1.0337            1.0323         2.67
IVF-RaBitQ-nl158-np17-rf0 (query)                        317.13        54.16       371.29       0.6915          1.0337            1.0323         2.67
IVF-RaBitQ-nl158-np7-rf10 (query)                        317.13       124.62       441.75       0.9996          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np7-rf20 (query)                        317.13       196.25       513.38       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np7-rfB (query)                         317.13        80.26       397.39       0.9961          1.0001            1.0000         2.67
IVF-RaBitQ-nl158-np12-rf10 (query)                       317.13       130.27       447.40       0.9996          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np12-rf20 (query)                       317.13       205.00       522.14       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np12-rfB (query)                        317.13        82.58       399.71       0.9961          1.0001            1.0000         2.67
IVF-RaBitQ-nl158-np17-rf10 (query)                       317.13       130.85       447.98       0.9996          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np17-rf20 (query)                       317.13       213.51       530.64       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np17-rfB (query)                        317.13        87.47       404.60       0.9961          1.0001            1.0000         2.67
IVF-RaBitQ-nl158 (self)                                  317.13       244.93       562.06       0.9958          1.0001            1.0000         2.67
IVF-RaBitQ-nl223-np11-rf0 (query)                        182.60        50.20       232.80       0.6962          1.0327            1.0313         2.84
IVF-RaBitQ-nl223-np14-rf0 (query)                        182.60        53.15       235.76       0.6962          1.0327            1.0313         2.84
IVF-RaBitQ-nl223-np21-rf0 (query)                        182.60        58.07       240.67       0.6962          1.0327            1.0313         2.84
IVF-RaBitQ-nl223-np11-rf10 (query)                       182.60       126.67       309.27       0.9996          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np11-rf20 (query)                       182.60       196.56       379.16       1.0000          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np11-rfB (query)                        182.60        83.29       265.90       0.9960          1.0001            1.0000         2.84
IVF-RaBitQ-nl223-np14-rf10 (query)                       182.60       127.35       309.96       0.9996          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np14-rf20 (query)                       182.60       215.65       398.25       1.0000          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np14-rfB (query)                        182.60        85.89       268.49       0.9960          1.0001            1.0000         2.84
IVF-RaBitQ-nl223-np21-rf10 (query)                       182.60       132.73       315.33       0.9996          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np21-rf20 (query)                       182.60       204.37       386.97       1.0000          1.0000            1.0000         2.84
IVF-RaBitQ-nl223-np21-rfB (query)                        182.60        88.45       271.05       0.9960          1.0001            1.0000         2.84
IVF-RaBitQ-nl223 (self)                                  182.60       255.02       437.62       0.9959          1.0001            1.0000         2.84
IVF-RaBitQ-nl316-np15-rf0 (query)                        208.09        53.91       262.00       0.6995          1.0319            1.0306         3.06
IVF-RaBitQ-nl316-np17-rf0 (query)                        208.09        54.85       262.94       0.6995          1.0319            1.0306         3.06
IVF-RaBitQ-nl316-np25-rf0 (query)                        208.09        58.92       267.01       0.6995          1.0319            1.0306         3.06
IVF-RaBitQ-nl316-np15-rf10 (query)                       208.09       129.96       338.05       0.9996          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np15-rf20 (query)                       208.09       197.27       405.36       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np15-rfB (query)                        208.09        84.45       292.54       0.9963          1.0001            1.0000         3.06
IVF-RaBitQ-nl316-np17-rf10 (query)                       208.09       131.77       339.86       0.9996          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rf20 (query)                       208.09       197.21       405.30       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rfB (query)                        208.09        87.20       295.29       0.9963          1.0001            1.0000         3.06
IVF-RaBitQ-nl316-np25-rf10 (query)                       208.09       135.26       343.35       0.9996          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rf20 (query)                       208.09       201.58       409.67       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rfB (query)                        208.09        89.71       297.80       0.9963          1.0001            1.0000         3.06
IVF-RaBitQ-nl316 (self)                                  208.09       256.05       464.14       0.9960          1.0001            1.0000         3.06
IVF-RaBitQ-nl223-ex2-np14 (query)                        209.01        93.21       302.22       0.9249          1.0016            1.0012         6.27
IVF-RaBitQ-nl223-ex2-np21 (query)                        209.01        99.71       308.73       0.9249          1.0016            1.0012         6.27
IVF-RaBitQ-nl223-ex4-np14 (query)                        215.30       101.71       317.01       0.9733          1.0002            1.0000         9.32
IVF-RaBitQ-nl223-ex4-np21 (query)                        215.30       109.38       324.67       0.9733          1.0002            1.0000         9.32
IVF-RaBitQ-nl223-ex8-np14 (query)                        247.07        94.34       341.41       0.9915          1.0001            1.0000        15.42
IVF-RaBitQ-nl223-ex8-np21 (query)                        247.07        99.10       346.17       0.9915          1.0001            1.0000        15.42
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
Benchmark: 50k samples, 512D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.58     1_338.84     1_406.43       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.58     4_473.19     4_540.77       1.0000          1.0000            1.0000        97.66
ExhaustiveRaBitQ-rf0 (query)                             489.69       126.92       616.61       0.6572          1.0284            1.0282         4.36
ExhaustiveRaBitQ-rf5 (query)                             489.69       198.17       687.85       0.9779          1.0005            1.0000         4.36
ExhaustiveRaBitQ-rf10 (query)                            489.69       261.72       751.40       0.9980          1.0000            1.0000         4.36
ExhaustiveRaBitQ-rf20 (query)                            489.69       391.98       881.67       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ-rfB (query)                             489.69       245.99       735.67       0.9902          1.0002            1.0000         4.36
ExhaustiveRaBitQ (self)                                  489.69       800.36     1_290.04       0.9985          1.0000            1.0000         4.36
IVF-RaBitQ-nl158-np7-rf0 (query)                         599.00        82.44       681.44       0.6605          1.0279            1.0276         4.60
IVF-RaBitQ-nl158-np12-rf0 (query)                        599.00        86.14       685.14       0.6605          1.0279            1.0276         4.60
IVF-RaBitQ-nl158-np17-rf0 (query)                        599.00        89.35       688.35       0.6605          1.0279            1.0276         4.60
IVF-RaBitQ-nl158-np7-rf10 (query)                        599.00       193.21       792.21       0.9981          1.0000            1.0000         4.60
IVF-RaBitQ-nl158-np7-rf20 (query)                        599.00       304.49       903.49       1.0000          1.0000            1.0000         4.60
IVF-RaBitQ-nl158-np7-rfB (query)                         599.00       148.78       747.78       0.9903          1.0002            1.0000         4.60
IVF-RaBitQ-nl158-np12-rf10 (query)                       599.00       194.91       793.91       0.9981          1.0000            1.0000         4.60
IVF-RaBitQ-nl158-np12-rf20 (query)                       599.00       305.70       904.70       1.0000          1.0000            1.0000         4.60
IVF-RaBitQ-nl158-np12-rfB (query)                        599.00       153.24       752.24       0.9903          1.0002            1.0000         4.60
IVF-RaBitQ-nl158-np17-rf10 (query)                       599.00       200.43       799.43       0.9981          1.0000            1.0000         4.60
IVF-RaBitQ-nl158-np17-rf20 (query)                       599.00       306.09       905.09       1.0000          1.0000            1.0000         4.60
IVF-RaBitQ-nl158-np17-rfB (query)                        599.00       156.53       755.53       0.9903          1.0002            1.0000         4.60
IVF-RaBitQ-nl158 (self)                                  599.00       436.06     1_035.06       0.9890          1.0003            1.0000         4.60
IVF-RaBitQ-nl223-np11-rf0 (query)                        336.93        89.63       426.56       0.6631          1.0275            1.0275         4.88
IVF-RaBitQ-nl223-np14-rf0 (query)                        336.93        89.93       426.86       0.6631          1.0275            1.0275         4.88
IVF-RaBitQ-nl223-np21-rf0 (query)                        336.93        93.68       430.62       0.6631          1.0275            1.0275         4.88
IVF-RaBitQ-nl223-np11-rf10 (query)                       336.93       199.64       536.57       0.9982          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np11-rf20 (query)                       336.93       302.70       639.63       1.0000          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np11-rfB (query)                        336.93       153.59       490.52       0.9901          1.0002            1.0000         4.88
IVF-RaBitQ-nl223-np14-rf10 (query)                       336.93       200.13       537.06       0.9982          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np14-rf20 (query)                       336.93       307.08       644.01       1.0000          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np14-rfB (query)                        336.93       157.75       494.69       0.9901          1.0002            1.0000         4.88
IVF-RaBitQ-nl223-np21-rf10 (query)                       336.93       205.17       542.11       0.9982          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np21-rf20 (query)                       336.93       320.14       657.07       1.0000          1.0000            1.0000         4.88
IVF-RaBitQ-nl223-np21-rfB (query)                        336.93       161.17       498.11       0.9901          1.0002            1.0000         4.88
IVF-RaBitQ-nl223 (self)                                  336.93       448.80       785.74       0.9890          1.0003            1.0000         4.88
IVF-RaBitQ-nl316-np15-rf0 (query)                        392.93        93.27       486.20       0.6662          1.0269            1.0267         5.36
IVF-RaBitQ-nl316-np17-rf0 (query)                        392.93        93.99       486.92       0.6662          1.0269            1.0267         5.36
IVF-RaBitQ-nl316-np25-rf0 (query)                        392.93        99.01       491.94       0.6662          1.0269            1.0267         5.36
IVF-RaBitQ-nl316-np15-rf10 (query)                       392.93       207.82       600.75       0.9982          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np15-rf20 (query)                       392.93       310.47       703.40       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np15-rfB (query)                        392.93       164.19       557.13       0.9906          1.0002            1.0000         5.36
IVF-RaBitQ-nl316-np17-rf10 (query)                       392.93       206.20       599.13       0.9982          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rf20 (query)                       392.93       312.18       705.12       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rfB (query)                        392.93       159.49       552.42       0.9906          1.0002            1.0000         5.36
IVF-RaBitQ-nl316-np25-rf10 (query)                       392.93       211.91       604.84       0.9982          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rf20 (query)                       392.93       319.33       712.27       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rfB (query)                        392.93       164.52       557.45       0.9906          1.0002            1.0000         5.36
IVF-RaBitQ-nl316 (self)                                  392.93       466.39       859.32       0.9893          1.0003            1.0000         5.36
IVF-RaBitQ-nl223-ex2-np14 (query)                        392.29       170.96       563.25       0.9257          1.0011            1.0008        11.37
IVF-RaBitQ-nl223-ex2-np21 (query)                        392.29       176.71       569.00       0.9257          1.0011            1.0008        11.37
IVF-RaBitQ-nl223-ex4-np14 (query)                        406.22       195.73       601.95       0.9699          1.0003            1.0000        17.47
IVF-RaBitQ-nl223-ex4-np21 (query)                        406.22       194.55       600.77       0.9699          1.0003            1.0000        17.47
IVF-RaBitQ-nl223-ex8-np14 (query)                        462.06       176.17       638.23       0.9867          1.0002            1.0000        29.68
IVF-RaBitQ-nl223-ex8-np21 (query)                        462.06       179.83       641.89       0.9867          1.0002            1.0000        29.68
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
Benchmark: 50k samples, 768D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.30     1_877.00     1_976.30       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.30     6_359.38     6_458.68       1.0000          1.0000            1.0000       146.48
ExhaustiveRaBitQ-rf0 (query)                             675.08       161.28       836.36       0.5796          1.0320            1.0329         6.16
ExhaustiveRaBitQ-rf5 (query)                             675.08       244.99       920.06       0.9293          1.0016            1.0005         6.16
ExhaustiveRaBitQ-rf10 (query)                            675.08       329.70     1_004.78       0.9847          1.0003            1.0000         6.16
ExhaustiveRaBitQ-rf20 (query)                            675.08       478.98     1_154.06       0.9986          1.0000            1.0000         6.16
ExhaustiveRaBitQ-rfB (query)                             675.08       368.44     1_043.52       0.9776          1.0004            1.0000         6.16
ExhaustiveRaBitQ (self)                                  675.08     1_025.14     1_700.22       0.9856          1.0003            1.0000         6.16
IVF-RaBitQ-nl158-np7-rf0 (query)                         876.12       104.76       980.88       0.5844          1.0313            1.0323         6.49
IVF-RaBitQ-nl158-np12-rf0 (query)                        876.12       117.07       993.19       0.5844          1.0313            1.0323         6.49
IVF-RaBitQ-nl158-np17-rf0 (query)                        876.12       114.86       990.98       0.5844          1.0313            1.0323         6.49
IVF-RaBitQ-nl158-np7-rf10 (query)                        876.12       245.02     1_121.14       0.9852          1.0003            1.0000         6.49
IVF-RaBitQ-nl158-np7-rf20 (query)                        876.12       369.40     1_245.52       0.9987          1.0000            1.0000         6.49
IVF-RaBitQ-nl158-np7-rfB (query)                         876.12       217.94     1_094.06       0.9776          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np12-rf10 (query)                       876.12       244.82     1_120.94       0.9852          1.0003            1.0000         6.49
IVF-RaBitQ-nl158-np12-rf20 (query)                       876.12       375.34     1_251.46       0.9987          1.0000            1.0000         6.49
IVF-RaBitQ-nl158-np12-rfB (query)                        876.12       220.62     1_096.74       0.9776          1.0004            1.0000         6.49
IVF-RaBitQ-nl158-np17-rf10 (query)                       876.12       255.95     1_132.07       0.9852          1.0003            1.0000         6.49
IVF-RaBitQ-nl158-np17-rf20 (query)                       876.12       383.78     1_259.90       0.9987          1.0000            1.0000         6.49
IVF-RaBitQ-nl158-np17-rfB (query)                        876.12       226.24     1_102.36       0.9776          1.0004            1.0000         6.49
IVF-RaBitQ-nl158 (self)                                  876.12       653.15     1_529.27       0.9756          1.0005            1.0000         6.49
IVF-RaBitQ-nl223-np11-rf0 (query)                        471.48       112.30       583.78       0.5855          1.0312            1.0322         6.94
IVF-RaBitQ-nl223-np14-rf0 (query)                        471.48       114.75       586.23       0.5855          1.0312            1.0322         6.94
IVF-RaBitQ-nl223-np21-rf0 (query)                        471.48       120.30       591.78       0.5855          1.0312            1.0322         6.94
IVF-RaBitQ-nl223-np11-rf10 (query)                       471.48       252.78       724.26       0.9855          1.0002            1.0000         6.94
IVF-RaBitQ-nl223-np11-rf20 (query)                       471.48       376.48       847.96       0.9988          1.0000            1.0000         6.94
IVF-RaBitQ-nl223-np11-rfB (query)                        471.48       219.90       691.38       0.9771          1.0004            1.0000         6.94
IVF-RaBitQ-nl223-np14-rf10 (query)                       471.48       254.73       726.21       0.9855          1.0002            1.0000         6.94
IVF-RaBitQ-nl223-np14-rf20 (query)                       471.48       393.53       865.01       0.9988          1.0000            1.0000         6.94
IVF-RaBitQ-nl223-np14-rfB (query)                        471.48       226.26       697.74       0.9771          1.0004            1.0000         6.94
IVF-RaBitQ-nl223-np21-rf10 (query)                       471.48       258.88       730.36       0.9855          1.0002            1.0000         6.94
IVF-RaBitQ-nl223-np21-rf20 (query)                       471.48       391.32       862.80       0.9988          1.0000            1.0000         6.94
IVF-RaBitQ-nl223-np21-rfB (query)                        471.48       229.10       700.58       0.9771          1.0004            1.0000         6.94
IVF-RaBitQ-nl223 (self)                                  471.48       668.40     1_139.88       0.9758          1.0005            1.0000         6.94
IVF-RaBitQ-nl316-np15-rf0 (query)                        539.92       121.92       661.83       0.5876          1.0308            1.0321         7.65
IVF-RaBitQ-nl316-np17-rf0 (query)                        539.92       123.73       663.65       0.5876          1.0308            1.0321         7.65
IVF-RaBitQ-nl316-np25-rf0 (query)                        539.92       130.98       670.90       0.5876          1.0308            1.0321         7.65
IVF-RaBitQ-nl316-np15-rf10 (query)                       539.92       261.99       801.91       0.9861          1.0002            1.0000         7.65
IVF-RaBitQ-nl316-np15-rf20 (query)                       539.92       395.67       935.59       0.9989          1.0000            1.0000         7.65
IVF-RaBitQ-nl316-np15-rfB (query)                        539.92       229.34       769.25       0.9774          1.0004            1.0000         7.65
IVF-RaBitQ-nl316-np17-rf10 (query)                       539.92       259.97       799.89       0.9861          1.0002            1.0000         7.65
IVF-RaBitQ-nl316-np17-rf20 (query)                       539.92       390.00       929.92       0.9989          1.0000            1.0000         7.65
IVF-RaBitQ-nl316-np17-rfB (query)                        539.92       232.80       772.72       0.9774          1.0004            1.0000         7.65
IVF-RaBitQ-nl316-np25-rf10 (query)                       539.92       271.46       811.38       0.9861          1.0002            1.0000         7.65
IVF-RaBitQ-nl316-np25-rf20 (query)                       539.92       404.57       944.48       0.9989          1.0000            1.0000         7.65
IVF-RaBitQ-nl316-np25-rfB (query)                        539.92       238.05       777.97       0.9774          1.0004            1.0000         7.65
IVF-RaBitQ-nl316 (self)                                  539.92       693.18     1_233.10       0.9760          1.0005            1.0000         7.65
IVF-RaBitQ-nl223-ex2-np14 (query)                        534.47       264.46       798.93       0.9138          1.0012            1.0008        16.49
IVF-RaBitQ-nl223-ex2-np21 (query)                        534.47       273.38       807.84       0.9138          1.0012            1.0008        16.49
IVF-RaBitQ-nl223-ex4-np14 (query)                        561.12       294.41       855.53       0.9590          1.0005            1.0000        25.65
IVF-RaBitQ-nl223-ex4-np21 (query)                        561.12       298.00       859.12       0.9590          1.0005            1.0000        25.65
IVF-RaBitQ-nl223-ex8-np14 (query)                        646.13       268.06       914.19       0.9748          1.0004            1.0000        43.96
IVF-RaBitQ-nl223-ex8-np21 (query)                        646.13       271.52       917.65       0.9748          1.0004            1.0000        43.96
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.68       723.97       756.65       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.68     2_439.29     2_471.97       1.0000          1.0000            1.0000        48.83
ExhaustiveRaBitQ-rf0 (query)                             409.24        92.30       501.53       0.8701          1.0285            1.0237         2.56
ExhaustiveRaBitQ-rf5 (query)                             409.24       153.04       562.28       1.0000          1.0000            1.0000         2.56
ExhaustiveRaBitQ-rf10 (query)                            409.24       208.45       617.69       1.0000          1.0000            1.0000         2.56
ExhaustiveRaBitQ-rf20 (query)                            409.24       310.37       719.61       1.0000          1.0000            1.0000         2.56
ExhaustiveRaBitQ-rfB (query)                             409.24       133.16       542.40       1.0000          1.0000            1.0000         2.56
ExhaustiveRaBitQ (self)                                  409.24       674.45     1_083.69       1.0000          1.0000            1.0000         2.56
IVF-RaBitQ-nl158-np7-rf0 (query)                         314.94        49.47       364.41       0.8740          1.0266            1.0221         2.67
IVF-RaBitQ-nl158-np12-rf0 (query)                        314.94        56.98       371.92       0.8745          1.0262            1.0219         2.67
IVF-RaBitQ-nl158-np17-rf0 (query)                        314.94        64.48       379.42       0.8746          1.0262            1.0219         2.67
IVF-RaBitQ-nl158-np7-rf10 (query)                        314.94       130.46       445.40       0.9973          1.0006            1.0000         2.67
IVF-RaBitQ-nl158-np7-rf20 (query)                        314.94       209.10       524.04       0.9973          1.0006            1.0000         2.67
IVF-RaBitQ-nl158-np7-rfB (query)                         314.94        70.08       385.02       0.9973          1.0006            1.0000         2.67
IVF-RaBitQ-nl158-np12-rf10 (query)                       314.94       139.04       453.98       0.9999          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np12-rf20 (query)                       314.94       215.71       530.65       0.9999          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np12-rfB (query)                        314.94        77.95       392.88       0.9999          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np17-rf10 (query)                       314.94       145.72       460.66       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np17-rf20 (query)                       314.94       225.05       539.98       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl158-np17-rfB (query)                        314.94        86.05       400.99       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl158 (self)                                  314.94       252.67       567.61       1.0000          1.0000            1.0000         2.67
IVF-RaBitQ-nl223-np11-rf0 (query)                        185.85        52.76       238.61       0.8826          1.0229            1.0188         2.83
IVF-RaBitQ-nl223-np14-rf0 (query)                        185.85        56.60       242.44       0.8827          1.0228            1.0187         2.83
IVF-RaBitQ-nl223-np21-rf0 (query)                        185.85        64.46       250.31       0.8828          1.0228            1.0187         2.83
IVF-RaBitQ-nl223-np11-rf10 (query)                       185.85       130.09       315.94       0.9994          1.0001            1.0000         2.83
IVF-RaBitQ-nl223-np11-rf20 (query)                       185.85       204.68       390.53       0.9994          1.0001            1.0000         2.83
IVF-RaBitQ-nl223-np11-rfB (query)                        185.85        73.10       258.95       0.9993          1.0001            1.0000         2.83
IVF-RaBitQ-nl223-np14-rf10 (query)                       185.85       132.94       318.78       0.9998          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np14-rf20 (query)                       185.85       213.15       398.99       0.9998          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np14-rfB (query)                        185.85        77.00       262.85       0.9998          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np21-rf10 (query)                       185.85       141.72       327.57       1.0000          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np21-rf20 (query)                       185.85       225.24       411.09       1.0000          1.0000            1.0000         2.83
IVF-RaBitQ-nl223-np21-rfB (query)                        185.85        83.73       269.57       1.0000          1.0000            1.0000         2.83
IVF-RaBitQ-nl223 (self)                                  185.85       248.08       433.93       1.0000          1.0000            1.0000         2.83
IVF-RaBitQ-nl316-np15-rf0 (query)                        209.76        55.69       265.45       0.8900          1.0198            1.0162         3.06
IVF-RaBitQ-nl316-np17-rf0 (query)                        209.76        56.70       266.47       0.8900          1.0198            1.0162         3.06
IVF-RaBitQ-nl316-np25-rf0 (query)                        209.76        64.12       273.88       0.8900          1.0198            1.0162         3.06
IVF-RaBitQ-nl316-np15-rf10 (query)                       209.76       131.28       341.05       0.9997          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np15-rf20 (query)                       209.76       201.76       411.52       0.9997          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np15-rfB (query)                        209.76        79.58       289.34       0.9997          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rf10 (query)                       209.76       131.76       341.52       0.9998          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rf20 (query)                       209.76       211.26       421.02       0.9998          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np17-rfB (query)                        209.76        79.08       288.84       0.9998          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rf10 (query)                       209.76       138.35       348.11       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rf20 (query)                       209.76       213.53       423.29       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316-np25-rfB (query)                        209.76        83.15       292.91       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl316 (self)                                  209.76       242.40       452.16       1.0000          1.0000            1.0000         3.06
IVF-RaBitQ-nl223-ex2-np14 (query)                        206.13        84.72       290.85       0.9661          1.0014            1.0000         6.27
IVF-RaBitQ-nl223-ex2-np21 (query)                        206.13        92.66       298.80       0.9661          1.0014            1.0000         6.27
IVF-RaBitQ-nl223-ex4-np14 (query)                        216.11        88.51       304.63       0.9886          1.0002            1.0000         9.32
IVF-RaBitQ-nl223-ex4-np21 (query)                        216.11        98.07       314.19       0.9887          1.0001            1.0000         9.32
IVF-RaBitQ-nl223-ex8-np14 (query)                        241.95        83.41       325.37       0.9977          1.0000            1.0000        15.42
IVF-RaBitQ-nl223-ex8-np21 (query)                        241.95        91.23       333.19       0.9978          1.0000            1.0000        15.42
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
Benchmark: 50k samples, 512D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.68     1_334.19     1_401.87       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.68     4_469.76     4_537.44       1.0000          1.0000            1.0000        97.66
ExhaustiveRaBitQ-rf0 (query)                             662.34       148.08       810.42       0.9118          1.0121            1.0091         4.36
ExhaustiveRaBitQ-rf5 (query)                             662.34       231.99       894.33       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ-rf10 (query)                            662.34       286.26       948.61       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ-rf20 (query)                            662.34       417.12     1_079.46       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ-rfB (query)                             662.34       217.95       880.29       1.0000          1.0000            1.0000         4.36
ExhaustiveRaBitQ (self)                                  662.34       890.84     1_553.18       1.0000          1.0000            1.0000         4.36
IVF-RaBitQ-nl158-np7-rf0 (query)                         597.90        85.19       683.09       0.9158          1.0109            1.0079         4.59
IVF-RaBitQ-nl158-np12-rf0 (query)                        597.90        99.33       697.23       0.9163          1.0107            1.0078         4.59
IVF-RaBitQ-nl158-np17-rf0 (query)                        597.90       109.44       707.33       0.9163          1.0107            1.0078         4.59
IVF-RaBitQ-nl158-np7-rf10 (query)                        597.90       197.27       795.17       0.9986          1.0002            1.0000         4.59
IVF-RaBitQ-nl158-np7-rf20 (query)                        597.90       300.88       898.78       0.9986          1.0002            1.0000         4.59
IVF-RaBitQ-nl158-np7-rfB (query)                         597.90       117.68       715.58       0.9986          1.0002            1.0000         4.59
IVF-RaBitQ-nl158-np12-rf10 (query)                       597.90       209.45       807.35       0.9999          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np12-rf20 (query)                       597.90       318.15       916.05       0.9999          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np12-rfB (query)                        597.90       129.58       727.48       0.9999          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np17-rf10 (query)                       597.90       218.49       816.39       1.0000          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np17-rf20 (query)                       597.90       332.30       930.20       1.0000          1.0000            1.0000         4.59
IVF-RaBitQ-nl158-np17-rfB (query)                        597.90       141.75       739.65       1.0000          1.0000            1.0000         4.59
IVF-RaBitQ-nl158 (self)                                  597.90       402.54     1_000.44       1.0000          1.0000            1.0000         4.59
IVF-RaBitQ-nl223-np11-rf0 (query)                        339.34        90.06       429.40       0.9215          1.0093            1.0069         4.90
IVF-RaBitQ-nl223-np14-rf0 (query)                        339.34        98.15       437.49       0.9216          1.0093            1.0068         4.90
IVF-RaBitQ-nl223-np21-rf0 (query)                        339.34       107.51       446.85       0.9216          1.0093            1.0068         4.90
IVF-RaBitQ-nl223-np11-rf10 (query)                       339.34       200.67       540.01       0.9997          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np11-rf20 (query)                       339.34       306.65       645.99       0.9997          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np11-rfB (query)                        339.34       121.44       460.78       0.9997          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np14-rf10 (query)                       339.34       205.20       544.54       0.9999          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np14-rf20 (query)                       339.34       314.81       654.15       0.9999          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np14-rfB (query)                        339.34       129.03       468.37       0.9999          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np21-rf10 (query)                       339.34       216.11       555.45       1.0000          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np21-rf20 (query)                       339.34       329.73       669.07       1.0000          1.0000            1.0000         4.90
IVF-RaBitQ-nl223-np21-rfB (query)                        339.34       138.14       477.48       1.0000          1.0000            1.0000         4.90
IVF-RaBitQ-nl223 (self)                                  339.34       394.28       733.62       1.0000          1.0000            1.0000         4.90
IVF-RaBitQ-nl316-np15-rf0 (query)                        387.90        98.30       486.20       0.9263          1.0081            1.0058         5.36
IVF-RaBitQ-nl316-np17-rf0 (query)                        387.90        99.13       487.03       0.9263          1.0081            1.0058         5.36
IVF-RaBitQ-nl316-np25-rf0 (query)                        387.90       108.79       496.69       0.9263          1.0081            1.0058         5.36
IVF-RaBitQ-nl316-np15-rf10 (query)                       387.90       207.57       595.46       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np15-rf20 (query)                       387.90       317.46       705.35       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np15-rfB (query)                        387.90       125.60       513.49       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rf10 (query)                       387.90       209.48       597.37       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rf20 (query)                       387.90       323.58       711.47       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np17-rfB (query)                        387.90       127.38       515.27       0.9999          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rf10 (query)                       387.90       222.94       610.84       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rf20 (query)                       387.90       328.79       716.68       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316-np25-rfB (query)                        387.90       137.15       525.05       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl316 (self)                                  387.90       396.01       783.91       1.0000          1.0000            1.0000         5.36
IVF-RaBitQ-nl223-ex2-np14 (query)                        397.96       137.44       535.39       0.9761          1.0007            1.0000        11.39
IVF-RaBitQ-nl223-ex2-np21 (query)                        397.96       148.70       546.65       0.9761          1.0007            1.0000        11.39
IVF-RaBitQ-nl223-ex4-np14 (query)                        405.80       147.23       553.03       0.9921          1.0001            1.0000        17.49
IVF-RaBitQ-nl223-ex4-np21 (query)                        405.80       158.86       564.66       0.9921          1.0001            1.0000        17.49
IVF-RaBitQ-nl223-ex8-np14 (query)                        462.13       139.82       601.95       0.9988          1.0000            1.0000        29.70
IVF-RaBitQ-nl223-ex8-np21 (query)                        462.13       152.00       614.13       0.9989          1.0000            1.0000        29.70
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
Benchmark: 50k samples, 768D - RaBitQ (IVF and exhaustive)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.37     1_768.19     1_867.55       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.37     5_847.93     5_947.30       1.0000          1.0000            1.0000       146.48
ExhaustiveRaBitQ-rf0 (query)                             980.37       189.03     1_169.39       0.9146          1.0115            1.0085         6.14
ExhaustiveRaBitQ-rf5 (query)                             980.37       275.10     1_255.47       1.0000          1.0000            1.0000         6.14
ExhaustiveRaBitQ-rf10 (query)                            980.37       355.76     1_336.13       1.0000          1.0000            1.0000         6.14
ExhaustiveRaBitQ-rf20 (query)                            980.37       510.03     1_490.40       1.0000          1.0000            1.0000         6.14
ExhaustiveRaBitQ-rfB (query)                             980.37       295.04     1_275.41       0.9999          1.0000            1.0000         6.14
ExhaustiveRaBitQ (self)                                  980.37     1_105.20     2_085.56       1.0000          1.0000            1.0000         6.14
IVF-RaBitQ-nl158-np7-rf0 (query)                         839.09       109.46       948.55       0.9175          1.0106            1.0077         6.50
IVF-RaBitQ-nl158-np12-rf0 (query)                        839.09       127.08       966.18       0.9176          1.0106            1.0077         6.50
IVF-RaBitQ-nl158-np17-rf0 (query)                        839.09       147.03       986.12       0.9177          1.0106            1.0077         6.50
IVF-RaBitQ-nl158-np7-rf10 (query)                        839.09       244.72     1_083.81       0.9995          1.0001            1.0000         6.50
IVF-RaBitQ-nl158-np7-rf20 (query)                        839.09       373.86     1_212.96       0.9995          1.0001            1.0000         6.50
IVF-RaBitQ-nl158-np7-rfB (query)                         839.09       158.79       997.88       0.9995          1.0001            1.0000         6.50
IVF-RaBitQ-nl158-np12-rf10 (query)                       839.09       258.27     1_097.36       1.0000          1.0000            1.0000         6.50
IVF-RaBitQ-nl158-np12-rf20 (query)                       839.09       391.75     1_230.84       1.0000          1.0000            1.0000         6.50
IVF-RaBitQ-nl158-np12-rfB (query)                        839.09       168.97     1_008.06       0.9999          1.0000            1.0000         6.50
IVF-RaBitQ-nl158-np17-rf10 (query)                       839.09       274.85     1_113.95       1.0000          1.0000            1.0000         6.50
IVF-RaBitQ-nl158-np17-rf20 (query)                       839.09       431.42     1_270.52       1.0000          1.0000            1.0000         6.50
IVF-RaBitQ-nl158-np17-rfB (query)                        839.09       184.87     1_023.97       0.9999          1.0000            1.0000         6.50
IVF-RaBitQ-nl158 (self)                                  839.09       530.44     1_369.54       0.9999          1.0000            1.0000         6.50
IVF-RaBitQ-nl223-np11-rf0 (query)                        472.71       119.52       592.24       0.9222          1.0095            1.0066         6.95
IVF-RaBitQ-nl223-np14-rf0 (query)                        472.71       126.41       599.12       0.9223          1.0094            1.0066         6.95
IVF-RaBitQ-nl223-np21-rf0 (query)                        472.71       143.32       616.03       0.9223          1.0094            1.0066         6.95
IVF-RaBitQ-nl223-np11-rf10 (query)                       472.71       254.46       727.17       0.9998          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np11-rf20 (query)                       472.71       380.93       853.65       0.9998          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np11-rfB (query)                        472.71       161.51       634.22       0.9997          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np14-rf10 (query)                       472.71       260.85       733.56       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np14-rf20 (query)                       472.71       403.66       876.37       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np14-rfB (query)                        472.71       169.82       642.53       0.9999          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np21-rf10 (query)                       472.71       277.37       750.08       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np21-rf20 (query)                       472.71       416.44       889.16       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl223-np21-rfB (query)                        472.71       183.40       656.12       0.9999          1.0000            1.0000         6.95
IVF-RaBitQ-nl223 (self)                                  472.71       530.58     1_003.29       1.0000          1.0000            1.0000         6.95
IVF-RaBitQ-nl316-np15-rf0 (query)                        537.17       128.70       665.86       0.9259          1.0083            1.0058         7.66
IVF-RaBitQ-nl316-np17-rf0 (query)                        537.17       130.44       667.60       0.9259          1.0083            1.0058         7.66
IVF-RaBitQ-nl316-np25-rf0 (query)                        537.17       144.44       681.61       0.9259          1.0083            1.0058         7.66
IVF-RaBitQ-nl316-np15-rf10 (query)                       537.17       262.77       799.94       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np15-rf20 (query)                       537.17       396.42       933.58       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np15-rfB (query)                        537.17       166.53       703.69       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np17-rf10 (query)                       537.17       264.14       801.31       1.0000          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np17-rf20 (query)                       537.17       404.07       941.24       1.0000          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np17-rfB (query)                        537.17       168.63       705.79       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np25-rf10 (query)                       537.17       283.23       820.39       1.0000          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np25-rf20 (query)                       537.17       432.87       970.03       1.0000          1.0000            1.0000         7.66
IVF-RaBitQ-nl316-np25-rfB (query)                        537.17       184.70       721.86       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl316 (self)                                  537.17       533.99     1_071.16       0.9999          1.0000            1.0000         7.66
IVF-RaBitQ-nl223-ex2-np14 (query)                        536.39       185.69       722.08       0.9645          1.0018            1.0000        16.49
IVF-RaBitQ-nl223-ex2-np21 (query)                        536.39       199.32       735.71       0.9645          1.0018            1.0000        16.49
IVF-RaBitQ-nl223-ex4-np14 (query)                        561.22       198.37       759.59       0.9777          1.0007            1.0000        25.64
IVF-RaBitQ-nl223-ex4-np21 (query)                        561.22       212.27       773.49       0.9777          1.0007            1.0000        25.64
IVF-RaBitQ-nl223-ex8-np14 (query)                        652.58       189.54       842.12       0.9835          1.0004            1.0000        43.95
IVF-RaBitQ-nl223-ex8-np21 (query)                        652.58       206.32       858.90       0.9835          1.0004            1.0000        43.95
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### <u>RaBitQ graphs (QG and HNSW-RaBitQ)</u>

Two graph indices built on RaBitQ codes, pulling in opposite directions. QG
keeps the float vectors and duplicates every code once per in-edge to make one
hop a single SIMD sweep: fast, but bigger than the data. HNSW-RaBitQ throws the
vectors away and keeps one multi-bit code per vertex: small, and the `ex_bits`
width is what buys the accuracy back. The column to read across the two is
`index_size_mb` at matched recall.

Both run from one example:

```bash
cargo run -p ann-search-bench --example gridsearch_rabitq_graphs --release --features quantised -- --data embedding --n-samples 50000 --dim 512
```

Euclidean and cosine only for both, no Manhattan.

#### Quantised graph (QG)

`QgIndex` is a SymphonyQG-style index (Gou et al., SIGMOD 2025): a Vamana graph
where every vertex additionally stores its own neighbours' one-bit RaBitQ codes,
quantised against that vertex and pre-transposed into the fast-scan block
layout. One hop is therefore a contiguous read plus one byte-shuffle sweep that
estimates all 32 neighbour distances at once, instead of one random memory
access and one distance kernel per neighbour. Exact distances are computed only
for the vertices the walk actually pops, which the estimator needs as its anchor
anyway, so there is no separate re-ranking stage and no `VecStore`.

**This one is not about memory.** Each vector's code is duplicated once per
in-edge, and the raw vectors have to stay resident for the exact distances, so
the index lands at roughly two to three times the size of the data. The point is
query speed at a given recall. If memory is the binding constraint, look at
HNSW-RaBitQ below or at `IVF-RaBitQ` above.

The graph is not from the paper. SymphonyQG builds its own topology with
random init, repeated search-prune-reverse rounds and a cosine-threshold refill
to force exact degree; here `VamanaIndex` builds the topology and what is kept
from the paper is the storage layout and the estimator. Vamana's pruning leaves
slots empty, and an empty fast-scan lane costs the same as a full one, so the
build fills the empty slots of every partly filled batch with the nearest 2-hop
neighbours, and the query stops at the first batch that is empty throughout.

**Tunable parameters *(QG)*:**

- *degree (d)*: Neighbour slots per vertex, a non-zero multiple of 32. Default
  `32`, which is exactly one fast-scan sweep per hop. Doubling it doubles both
  the code footprint and the per-hop work, so it wants a reason; the grid runs
  `32` and `64` to show whether the extra edges pay.
- *l_build (l)*: Beam width during construction, second Vamana pass. This is
  where the build time goes: the encoding is a flat few hundred milliseconds and
  everything else is Vamana. The first pass runs at the crate default, which is
  a small constant, because a wide first pass is both slower and worse. The grid
  runs `64` and `128`.
- *ef_search (ef)*: Beam width at query time, the usual recall/latency dial. The
  grid runs `k`, `2k`, `4k` and `8k`.

#### HNSW-RaBitQ

`HnswRaBitQIndex` links an ordinary HNSW graph on exact distances and then drops
the float vectors. What is left is the topology plus one RaBitQ+ code per
vertex, so the search answers from the codes alone and the footprint falls to a
fraction of the raw data. No `VecStore`, no re-ranking stage: if you need exact
distances back, re-rank against your own vectors.

Quantisation happens after the graph is built, so `ex_bits` moves accuracy and
size together without touching the topology. `ex_bits = 0` is plain one-bit
RaBitQ; the grid starts at `1`, so the codes are 2, 4, 6 and 9 bits wide per
coordinate. That is the dial worth sweeping first, and the tables are where you
read off what each step costs.

**Tunable parameters *(HNSW-RaBitQ)*:**

- *m*: Base connectivity. Layer 0 gets `2 * m` slots. The grid runs `16` and
  `32`.
- *ef_construction*: Beam width during construction, fixed at `200` in the grid.
- *ex_bits (ex)*: Magnitude bits per coordinate on top of the sign bit, so the
  code is `ex_bits + 1` bits wide. `0` is plain one-bit RaBitQ; the grid runs
  `1`, `3`, `5` and `8`.
- *ef_search (ef)*: Beam width at query time. Same `k`, `2k`, `4k`, `8k` grid as
  QG.

Self queries run at `ef_search = 4k` for both.

#### Correlated data

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.43       709.86       742.30       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.43     2_479.05     2_511.48       1.0000          1.0000            1.0000        48.83
QG-d32-l64-ef15 (query)                                2_264.47       283.53     2_548.00       0.9860          1.3889            1.0000       116.16
QG-d32-l64-ef30 (query)                                2_264.47       403.18     2_667.66       0.9921          1.1305            1.0000       116.16
QG-d32-l64-ef60 (query)                                2_264.47       577.20     2_841.67       0.9946          1.0197            1.0000       116.16
QG-d32-l64-ef120 (query)                               2_264.47       844.26     3_108.73       0.9957          1.0076            1.0000       116.16
QG-d32-l64 (self)                                      2_264.47     1_888.76     4_153.24       0.9947          1.0213            1.0000       116.16
QG-d32-l128-ef15 (query)                               2_476.57       281.96     2_758.53       0.9874          1.3630            1.0000       116.16
QG-d32-l128-ef30 (query)                               2_476.57       401.24     2_877.82       0.9932          1.1300            1.0000       116.16
QG-d32-l128-ef60 (query)                               2_476.57       581.21     3_057.78       0.9954          1.0193            1.0000       116.16
QG-d32-l128-ef120 (query)                              2_476.57       852.21     3_328.78       0.9966          1.0070            1.0000       116.16
QG-d32-l128 (self)                                     2_476.57     2_010.40     4_486.97       0.9957          1.0207            1.0000       116.16
QG-d64-l64-ef15 (query)                                8_382.78       631.40     9_014.18       0.9993          1.0003            1.0000       183.30
QG-d64-l64-ef30 (query)                                8_382.78       859.33     9_242.11       0.9996          1.0002            1.0000       183.30
QG-d64-l64-ef60 (query)                                8_382.78     1_184.50     9_567.28       0.9996          1.0002            1.0000       183.30
QG-d64-l64-ef120 (query)                               8_382.78     1_725.63    10_108.42       0.9997          1.0002            1.0000       183.30
QG-d64-l64 (self)                                      8_382.78     3_929.65    12_312.43       0.9997          1.0002            1.0000       183.30
QG-d64-l128-ef15 (query)                               8_679.79       634.86     9_314.65       0.9995          1.0002            1.0000       183.30
QG-d64-l128-ef30 (query)                               8_679.79       862.09     9_541.88       0.9997          1.0002            1.0000       183.30
QG-d64-l128-ef60 (query)                               8_679.79     1_209.74     9_889.54       0.9998          1.0002            1.0000       183.30
QG-d64-l128-ef120 (query)                              8_679.79     1_723.77    10_403.56       0.9998          1.0002            1.0000       183.30
QG-d64-l128 (self)                                     8_679.79     3_960.34    12_640.13       0.9997          1.0002            1.0000       183.30
HnswRaBitQ-m16-ex1-ef15 (query)                        1_108.96        84.61     1_193.57       0.7518         56.2550            1.0084        10.85
HnswRaBitQ-m16-ex1-ef30 (query)                        1_108.96       105.99     1_214.95       0.7750          1.6877            1.0079        10.85
HnswRaBitQ-m16-ex1-ef60 (query)                        1_108.96       132.71     1_241.67       0.7781          1.0115            1.0079        10.85
HnswRaBitQ-m16-ex1-ef120 (query)                       1_108.96       168.38     1_277.33       0.7787          1.0094            1.0079        10.85
HnswRaBitQ-m16-ex1 (self)                              1_108.96     4_766.21     5_875.17       0.6971          1.0191            1.0160        10.85
HnswRaBitQ-m16-ex3-ef15 (query)                        1_194.96        92.29     1_287.25       0.8997          1.0747            1.0010        13.90
HnswRaBitQ-m16-ex3-ef30 (query)                        1_194.96       116.69     1_311.65       0.9196          1.0101            1.0007        13.90
HnswRaBitQ-m16-ex3-ef60 (query)                        1_194.96       153.80     1_348.76       0.9268          1.0015            1.0006        13.90
HnswRaBitQ-m16-ex3-ef120 (query)                       1_194.96       184.26     1_379.22       0.9286          1.0009            1.0005        13.90
HnswRaBitQ-m16-ex3 (self)                              1_194.96     4_760.69     5_955.65       0.9034          1.0019            1.0012        13.90
HnswRaBitQ-m16-ex5-ef15 (query)                        1_291.46       104.58     1_396.04       0.9362          1.5982            1.0001        16.95
HnswRaBitQ-m16-ex5-ef30 (query)                        1_291.46       127.35     1_418.81       0.9625          1.5777            1.0000        16.95
HnswRaBitQ-m16-ex5-ef60 (query)                        1_291.46       158.96     1_450.42       0.9738          1.0774            1.0000        16.95
HnswRaBitQ-m16-ex5-ef120 (query)                       1_291.46       218.92     1_510.38       0.9760          1.0005            1.0000        16.95
HnswRaBitQ-m16-ex5 (self)                              1_291.46     4_904.52     6_195.98       0.9693          1.0012            1.0000        16.95
HnswRaBitQ-m16-ex8-ef15 (query)                        1_988.43       101.72     2_090.15       0.9480          1.0151            1.0000        21.53
HnswRaBitQ-m16-ex8-ef30 (query)                        1_988.43       127.21     2_115.63       0.9789          1.0023            1.0000        21.53
HnswRaBitQ-m16-ex8-ef60 (query)                        1_988.43       166.10     2_154.53       0.9910          1.0007            1.0000        21.53
HnswRaBitQ-m16-ex8-ef120 (query)                       1_988.43       198.76     2_187.19       0.9936          1.0005            1.0000        21.53
HnswRaBitQ-m16-ex8 (self)                              1_988.43     4_886.43     6_874.86       0.9929          1.0007            1.0000        21.53
HnswRaBitQ-m32-ex1-ef15 (query)                        1_153.61        98.55     1_252.16       0.7767          1.0165            1.0079        16.95
HnswRaBitQ-m32-ex1-ef30 (query)                        1_153.61       121.94     1_275.55       0.7784          1.0121            1.0079        16.95
HnswRaBitQ-m32-ex1-ef60 (query)                        1_153.61       149.79     1_303.40       0.7789          1.0089            1.0079        16.95
HnswRaBitQ-m32-ex1-ef120 (query)                       1_153.61       196.37     1_349.98       0.7793          1.0083            1.0079        16.95
HnswRaBitQ-m32-ex1 (self)                              1_153.61     6_109.18     7_262.79       0.6970          1.0173            1.0160        16.95
HnswRaBitQ-m32-ex3-ef15 (query)                        1_228.13       106.54     1_334.67       0.9170          1.0055            1.0007        20.00
HnswRaBitQ-m32-ex3-ef30 (query)                        1_228.13       130.26     1_358.39       0.9259          1.0014            1.0006        20.00
HnswRaBitQ-m32-ex3-ef60 (query)                        1_228.13       160.90     1_389.03       0.9281          1.0012            1.0005        20.00
HnswRaBitQ-m32-ex3-ef120 (query)                       1_228.13       202.76     1_430.89       0.9288          1.0008            1.0005        20.00
HnswRaBitQ-m32-ex3 (self)                              1_228.13     5_906.22     7_134.35       0.9044          1.0015            1.0011        20.00
HnswRaBitQ-m32-ex5-ef15 (query)                        1_336.02       115.66     1_451.68       0.9588          1.0057            1.0000        23.06
HnswRaBitQ-m32-ex5-ef30 (query)                        1_336.02       144.67     1_480.69       0.9721          1.0010            1.0000        23.06
HnswRaBitQ-m32-ex5-ef60 (query)                        1_336.02       181.51     1_517.52       0.9759          1.0004            1.0000        23.06
HnswRaBitQ-m32-ex5-ef120 (query)                       1_336.02       221.70     1_557.72       0.9766          1.0002            1.0000        23.06
HnswRaBitQ-m32-ex5 (self)                              1_336.02     6_046.89     7_382.90       0.9712          1.0003            1.0000        23.06
HnswRaBitQ-m32-ex8-ef15 (query)                        2_028.47       113.10     2_141.57       0.9720          1.0085            1.0000        27.63
HnswRaBitQ-m32-ex8-ef30 (query)                        2_028.47       141.93     2_170.41       0.9885          1.0011            1.0000        27.63
HnswRaBitQ-m32-ex8-ef60 (query)                        2_028.47       174.53     2_203.00       0.9934          1.0002            1.0000        27.63
HnswRaBitQ-m32-ex8-ef120 (query)                       2_028.47       227.40     2_255.87       0.9942          1.0001            1.0000        27.63
HnswRaBitQ-m32-ex8 (self)                              2_028.47     6_009.58     8_038.05       0.9951          1.0001            1.0000        27.63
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
Benchmark: 50k samples, 512D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.79     1_318.38     1_386.17       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.79     4_471.67     4_539.46       1.0000          1.0000            1.0000        97.66
QG-d32-l64-ef15 (query)                                4_250.03       482.83     4_732.87       0.9806          1.3086            1.0000       213.81
QG-d32-l64-ef30 (query)                                4_250.03       652.12     4_902.15       0.9858          1.3083            1.0000       213.81
QG-d32-l64-ef60 (query)                                4_250.03       880.86     5_130.89       0.9880          1.3081            1.0000       213.81
QG-d32-l64-ef120 (query)                               4_250.03     1_204.94     5_454.98       0.9890          1.3080            1.0000       213.81
QG-d32-l64 (self)                                      4_250.03     2_864.59     7_114.63       0.9883          1.2734            1.0000       213.81
QG-d32-l128-ef15 (query)                               4_670.85       486.16     5_157.01       0.9843          1.0044            1.0000       213.81
QG-d32-l128-ef30 (query)                               4_670.85       647.95     5_318.81       0.9894          1.0041            1.0000       213.81
QG-d32-l128-ef60 (query)                               4_670.85       877.85     5_548.70       0.9915          1.0039            1.0000       213.81
QG-d32-l128-ef120 (query)                              4_670.85     1_211.75     5_882.60       0.9925          1.0039            1.0000       213.81
QG-d32-l128 (self)                                     4_670.85     2_861.60     7_532.45       0.9913          1.0041            1.0000       213.81
QG-d64-l64-ef15 (query)                               16_225.84       987.19    17_213.03       0.9923          1.3972            1.0000       329.78
QG-d64-l64-ef30 (query)                               16_225.84     1_268.95    17_494.78       0.9937          1.3123            1.0000       329.78
QG-d64-l64-ef60 (query)                               16_225.84     1_671.19    17_897.03       0.9957          1.1082            1.0000       329.78
QG-d64-l64-ef120 (query)                              16_225.84     2_255.19    18_481.03       0.9972          1.0242            1.0000       329.78
QG-d64-l64 (self)                                     16_225.84     5_502.99    21_728.82       0.9956          1.0931            1.0000       329.78
QG-d64-l128-ef15 (query)                              16_485.79       978.63    17_464.42       0.9959          1.0016            1.0000       329.78
QG-d64-l128-ef30 (query)                              16_485.79     1_272.85    17_758.64       0.9966          1.0015            1.0000       329.78
QG-d64-l128-ef60 (query)                              16_485.79     1_685.74    18_171.54       0.9971          1.0014            1.0000       329.78
QG-d64-l128-ef120 (query)                             16_485.79     2_256.90    18_742.69       0.9974          1.0012            1.0000       329.78
QG-d64-l128 (self)                                    16_485.79     5_492.15    21_977.94       0.9969          1.0017            1.0000       329.78
HnswRaBitQ-m16-ex1-ef15 (query)                        2_140.62       161.67     2_302.29       0.7517         40.4525            1.0057        14.15
HnswRaBitQ-m16-ex1-ef30 (query)                        2_140.62       202.95     2_343.57       0.7615         40.3388            1.0054        14.15
HnswRaBitQ-m16-ex1-ef60 (query)                        2_140.62       243.95     2_384.57       0.7761          3.8445            1.0053        14.15
HnswRaBitQ-m16-ex1-ef120 (query)                       2_140.62       299.82     2_440.45       0.7794          1.0060            1.0052        14.15
HnswRaBitQ-m16-ex1 (self)                              2_140.62     9_266.13    11_406.75       0.6939          4.2309            1.0107        14.15
HnswRaBitQ-m16-ex3-ef15 (query)                        2_308.47       185.48     2_493.95       0.8904          1.0458            1.0008        20.25
HnswRaBitQ-m16-ex3-ef30 (query)                        2_308.47       222.27     2_530.74       0.9149          1.0087            1.0005        20.25
HnswRaBitQ-m16-ex3-ef60 (query)                        2_308.47       270.46     2_578.93       0.9251          1.0016            1.0004        20.25
HnswRaBitQ-m16-ex3-ef120 (query)                       2_308.47       334.02     2_642.49       0.9277          1.0007            1.0004        20.25
HnswRaBitQ-m16-ex3 (self)                              2_308.47    10_097.45    12_405.92       0.9004          1.0023            1.0008        20.25
HnswRaBitQ-m16-ex5-ef15 (query)                        2_491.60       195.55     2_687.15       0.9170         19.8878            1.0002        26.36
HnswRaBitQ-m16-ex5-ef30 (query)                        2_491.60       238.30     2_729.90       0.9521         16.2929            1.0000        26.36
HnswRaBitQ-m16-ex5-ef60 (query)                        2_491.60       297.07     2_788.67       0.9714          1.0009            1.0000        26.36
HnswRaBitQ-m16-ex5-ef120 (query)                       2_491.60       364.49     2_856.09       0.9749          1.0003            1.0000        26.36
HnswRaBitQ-m16-ex5 (self)                              2_491.60     9_784.43    12_276.03       0.9663          1.0008            1.0000        26.36
HnswRaBitQ-m16-ex8-ef15 (query)                        3_930.16       189.88     4_120.04       0.9338          1.4531            1.0000        35.51
HnswRaBitQ-m16-ex8-ef30 (query)                        3_930.16       229.89     4_160.04       0.9715          1.1611            1.0000        35.51
HnswRaBitQ-m16-ex8-ef60 (query)                        3_930.16       284.51     4_214.67       0.9886          1.0006            1.0000        35.51
HnswRaBitQ-m16-ex8-ef120 (query)                       3_930.16       354.24     4_284.40       0.9930          1.0003            1.0000        35.51
HnswRaBitQ-m16-ex8 (self)                              3_930.16     9_579.70    13_509.86       0.9900          1.0007            1.0000        35.51
HnswRaBitQ-m32-ex1-ef15 (query)                        2_215.52       192.01     2_407.53       0.7760          1.0257            1.0053        20.25
HnswRaBitQ-m32-ex1-ef30 (query)                        2_215.52       232.68     2_448.20       0.7798          1.0060            1.0052        20.25
HnswRaBitQ-m32-ex1-ef60 (query)                        2_215.52       279.77     2_495.29       0.7798          1.0058            1.0052        20.25
HnswRaBitQ-m32-ex1-ef120 (query)                       2_215.52       337.82     2_553.34       0.7799          1.0054            1.0052        20.25
HnswRaBitQ-m32-ex1 (self)                              2_215.52    11_620.50    13_836.02       0.6968          1.0114            1.0107        20.25
HnswRaBitQ-m32-ex3-ef15 (query)                        2_394.53       210.73     2_605.26       0.9122          1.0116            1.0005        26.36
HnswRaBitQ-m32-ex3-ef30 (query)                        2_394.53       261.94     2_656.46       0.9234          1.0013            1.0004        26.36
HnswRaBitQ-m32-ex3-ef60 (query)                        2_394.53       307.22     2_701.75       0.9270          1.0007            1.0004        26.36
HnswRaBitQ-m32-ex3-ef120 (query)                       2_394.53       363.84     2_758.37       0.9280          1.0005            1.0004        26.36
HnswRaBitQ-m32-ex3 (self)                              2_394.53    12_063.05    14_457.58       0.9027          1.0011            1.0008        26.36
HnswRaBitQ-m32-ex5-ef15 (query)                        2_582.75       235.95     2_818.70       0.9494          1.5974            1.0000        32.46
HnswRaBitQ-m32-ex5-ef30 (query)                        2_582.75       300.57     2_883.32       0.9696          1.0013            1.0000        32.46
HnswRaBitQ-m32-ex5-ef60 (query)                        2_582.75       335.29     2_918.04       0.9746          1.0002            1.0000        32.46
HnswRaBitQ-m32-ex5-ef120 (query)                       2_582.75       406.61     2_989.36       0.9756          1.0001            1.0000        32.46
HnswRaBitQ-m32-ex5 (self)                              2_582.75    12_409.24    14_991.99       0.9692          1.0003            1.0000        32.46
HnswRaBitQ-m32-ex8-ef15 (query)                        4_036.76       220.76     4_257.52       0.9652          1.0359            1.0000        41.62
HnswRaBitQ-m32-ex8-ef30 (query)                        4_036.76       270.03     4_306.79       0.9858          1.0021            1.0000        41.62
HnswRaBitQ-m32-ex8-ef60 (query)                        4_036.76       315.14     4_351.90       0.9924          1.0009            1.0000        41.62
HnswRaBitQ-m32-ex8-ef120 (query)                       4_036.76       375.08     4_411.84       0.9940          1.0001            1.0000        41.62
HnswRaBitQ-m32-ex8 (self)                              4_036.76    12_061.29    16_098.05       0.9938          1.0008            1.0000        41.62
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
Benchmark: 50k samples, 768D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.18     1_928.85     2_028.03       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.18     6_471.24     6_570.42       1.0000          1.0000            1.0000       146.48
QG-d32-l64-ef15 (query)                                6_265.55       619.74     6_885.29       0.9738          1.0106            1.0000       311.47
QG-d32-l64-ef30 (query)                                6_265.55       826.39     7_091.94       0.9794          1.0099            1.0000       311.47
QG-d32-l64-ef60 (query)                                6_265.55     1_084.04     7_349.60       0.9823          1.0097            1.0000       311.47
QG-d32-l64-ef120 (query)                               6_265.55     1_469.68     7_735.24       0.9835          1.0095            1.0000       311.47
QG-d32-l64 (self)                                      6_265.55     3_599.15     9_864.70       0.9821          1.0094            1.0000       311.47
QG-d32-l128-ef15 (query)                               6_899.26       624.04     7_523.30       0.9754          1.0100            1.0000       311.47
QG-d32-l128-ef30 (query)                               6_899.26       833.67     7_732.94       0.9811          1.0095            1.0000       311.47
QG-d32-l128-ef60 (query)                               6_899.26     1_101.10     8_000.36       0.9837          1.0092            1.0000       311.47
QG-d32-l128-ef120 (query)                              6_899.26     1_464.28     8_363.54       0.9848          1.0091            1.0000       311.47
QG-d32-l128 (self)                                     6_899.26     3_573.35    10_472.61       0.9836          1.0091            1.0000       311.47
QG-d64-l64-ef15 (query)                               24_947.07     1_367.32    26_314.39       0.9887          1.0061            1.0000       476.27
QG-d64-l64-ef30 (query)                               24_947.07     1_653.15    26_600.22       0.9896          1.0059            1.0000       476.27
QG-d64-l64-ef60 (query)                               24_947.07     2_125.22    27_072.30       0.9904          1.0058            1.0000       476.27
QG-d64-l64-ef120 (query)                              24_947.07     2_785.87    27_732.94       0.9909          1.0057            1.0000       476.27
QG-d64-l64 (self)                                     24_947.07     6_900.79    31_847.87       0.9902          1.0057            1.0000       476.27
QG-d64-l128-ef15 (query)                              25_016.59     1_307.20    26_323.79       0.9944          1.0021            1.0000       476.27
QG-d64-l128-ef30 (query)                              25_016.59     1_659.78    26_676.37       0.9953          1.0020            1.0000       476.27
QG-d64-l128-ef60 (query)                              25_016.59     2_140.03    27_156.62       0.9960          1.0019            1.0000       476.27
QG-d64-l128-ef120 (query)                             25_016.59     2_745.96    27_762.56       0.9962          1.0019            1.0000       476.27
QG-d64-l128 (self)                                    25_016.59     6_934.09    31_950.68       0.9959          1.0019            1.0000       476.27
HnswRaBitQ-m16-ex1-ef15 (query)                        3_083.40       232.34     3_315.74       0.7584          1.9085            1.0045        17.45
HnswRaBitQ-m16-ex1-ef30 (query)                        3_083.40       283.24     3_366.64       0.7713          1.7068            1.0042        17.45
HnswRaBitQ-m16-ex1-ef60 (query)                        3_083.40       348.26     3_431.66       0.7782          1.0065            1.0041        17.45
HnswRaBitQ-m16-ex1-ef120 (query)                       3_083.40       421.44     3_504.84       0.7792          1.0047            1.0041        17.45
HnswRaBitQ-m16-ex1 (self)                              3_083.40    13_828.15    16_911.55       0.6951          1.0108            1.0085        17.45
HnswRaBitQ-m16-ex3-ef15 (query)                        3_346.51       259.46     3_605.97       0.8874          1.1581            1.0007        26.61
HnswRaBitQ-m16-ex3-ef30 (query)                        3_346.51       318.05     3_664.57       0.9133          1.0245            1.0004        26.61
HnswRaBitQ-m16-ex3-ef60 (query)                        3_346.51       380.93     3_727.45       0.9244          1.0013            1.0003        26.61
HnswRaBitQ-m16-ex3-ef120 (query)                       3_346.51       461.63     3_808.14       0.9274          1.0007            1.0003        26.61
HnswRaBitQ-m16-ex3 (self)                              3_346.51    14_292.64    17_639.15       0.8997          1.0015            1.0007        26.61
HnswRaBitQ-m16-ex5-ef15 (query)                        3_602.43       282.50     3_884.93       0.9123          2.0843            1.0002        35.76
HnswRaBitQ-m16-ex5-ef30 (query)                        3_602.43       344.07     3_946.50       0.9543          1.0589            1.0000        35.76
HnswRaBitQ-m16-ex5-ef60 (query)                        3_602.43       416.87     4_019.30       0.9706          1.0009            1.0000        35.76
HnswRaBitQ-m16-ex5-ef120 (query)                       3_602.43       507.85     4_110.28       0.9746          1.0003            1.0000        35.76
HnswRaBitQ-m16-ex5 (self)                              3_602.43    14_717.35    18_319.78       0.9649          1.0010            1.0000        35.76
HnswRaBitQ-m16-ex8-ef15 (query)                        5_782.51       261.10     6_043.61       0.9254          1.0701            1.0001        49.50
HnswRaBitQ-m16-ex8-ef30 (query)                        5_782.51       316.62     6_099.13       0.9662          1.0277            1.0000        49.50
HnswRaBitQ-m16-ex8-ef60 (query)                        5_782.51       390.05     6_172.56       0.9865          1.0029            1.0000        49.50
HnswRaBitQ-m16-ex8-ef120 (query)                       5_782.51       472.43     6_254.94       0.9919          1.0005            1.0000        49.50
HnswRaBitQ-m16-ex8 (self)                              5_782.51    14_255.67    20_038.18       0.9890          1.0009            1.0000        49.50
HnswRaBitQ-m32-ex1-ef15 (query)                        3_094.24       270.85     3_365.09       0.7732          1.4174            1.0042        23.56
HnswRaBitQ-m32-ex1-ef30 (query)                        3_094.24       327.19     3_421.43       0.7770          1.3740            1.0041        23.56
HnswRaBitQ-m32-ex1-ef60 (query)                        3_094.24       395.02     3_489.26       0.7786          1.2949            1.0041        23.56
HnswRaBitQ-m32-ex1-ef120 (query)                       3_094.24       469.17     3_563.41       0.7796          1.0045            1.0041        23.56
HnswRaBitQ-m32-ex1 (self)                              3_094.24    17_284.95    20_379.19       0.6952          1.0091            1.0086        23.56
HnswRaBitQ-m32-ex3-ef15 (query)                        3_351.75       306.67     3_658.43       0.9108          1.0664            1.0004        32.71
HnswRaBitQ-m32-ex3-ef30 (query)                        3_351.75       373.83     3_725.58       0.9233          1.0011            1.0003        32.71
HnswRaBitQ-m32-ex3-ef60 (query)                        3_351.75       439.31     3_791.06       0.9273          1.0005            1.0003        32.71
HnswRaBitQ-m32-ex3-ef120 (query)                       3_351.75       515.69     3_867.45       0.9281          1.0005            1.0003        32.71
HnswRaBitQ-m32-ex3 (self)                              3_351.75    17_906.24    21_257.99       0.9017          1.0010            1.0006        32.71
HnswRaBitQ-m32-ex5-ef15 (query)                        3_760.92       334.20     4_095.12       0.9471          1.3009            1.0000        41.87
HnswRaBitQ-m32-ex5-ef30 (query)                        3_760.92       409.43     4_170.35       0.9679          1.0103            1.0000        41.87
HnswRaBitQ-m32-ex5-ef60 (query)                        3_760.92       479.53     4_240.45       0.9741          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5-ef120 (query)                       3_760.92       568.93     4_329.85       0.9753          1.0001            1.0000        41.87
HnswRaBitQ-m32-ex5 (self)                              3_760.92    19_822.42    23_583.35       0.9679          1.0009            1.0000        41.87
HnswRaBitQ-m32-ex8-ef15 (query)                        5_915.71       307.20     6_222.91       0.9633          1.0581            1.0000        55.60
HnswRaBitQ-m32-ex8-ef30 (query)                        5_915.71       374.78     6_290.49       0.9844          1.0042            1.0000        55.60
HnswRaBitQ-m32-ex8-ef60 (query)                        5_915.71       437.31     6_353.02       0.9915          1.0005            1.0000        55.60
HnswRaBitQ-m32-ex8-ef120 (query)                       5_915.71       512.61     6_428.32       0.9933          1.0001            1.0000        55.60
HnswRaBitQ-m32-ex8 (self)                              5_915.71    17_976.64    23_892.35       0.9935          1.0002            1.0000        55.60
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.41       718.17       750.58       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.41     2_447.82     2_480.23       1.0000          1.0000            1.0000        48.83
QG-d32-l64-ef15 (query)                                2_658.63        79.71     2_738.34       0.9735          1.0008            1.0000       116.16
QG-d32-l64-ef30 (query)                                2_658.63       134.04     2_792.68       0.9986          1.0001            1.0000       116.16
QG-d32-l64-ef60 (query)                                2_658.63       247.04     2_905.67       1.0000          1.0000            1.0000       116.16
QG-d32-l64-ef120 (query)                               2_658.63       479.56     3_138.19       1.0000          1.0000            1.0000       116.16
QG-d32-l64 (self)                                      2_658.63       758.64     3_417.27       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef15 (query)                               2_928.63        86.04     3_014.67       0.9733          1.0008            1.0000       116.16
QG-d32-l128-ef30 (query)                               2_928.63       140.21     3_068.84       0.9986          1.0000            1.0000       116.16
QG-d32-l128-ef60 (query)                               2_928.63       253.07     3_181.69       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef120 (query)                              2_928.63       480.90     3_409.53       1.0000          1.0000            1.0000       116.16
QG-d32-l128 (self)                                     2_928.63       776.33     3_704.96       1.0000          1.0000            1.0000       116.16
QG-d64-l64-ef15 (query)                                5_409.16       129.40     5_538.56       0.9942          1.0001            1.0000       183.30
QG-d64-l64-ef30 (query)                                5_409.16       225.13     5_634.29       1.0000          1.0000            1.0000       183.30
QG-d64-l64-ef60 (query)                                5_409.16       426.21     5_835.36       1.0000          1.0000            1.0000       183.30
QG-d64-l64-ef120 (query)                               5_409.16       820.06     6_229.21       1.0000          1.0000            1.0000       183.30
QG-d64-l64 (self)                                      5_409.16     1_314.80     6_723.96       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef15 (query)                               5_976.94       123.01     6_099.95       0.9941          1.0001            1.0000       183.30
QG-d64-l128-ef30 (query)                               5_976.94       225.17     6_202.10       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef60 (query)                               5_976.94       427.84     6_404.78       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef120 (query)                              5_976.94       826.91     6_803.85       1.0000          1.0000            1.0000       183.30
QG-d64-l128 (self)                                     5_976.94     1_320.45     7_297.39       1.0000          1.0000            1.0000       183.30
HnswRaBitQ-m16-ex1-ef15 (query)                        1_195.50        78.80     1_274.30       0.8536          1.0234            1.0059        10.85
HnswRaBitQ-m16-ex1-ef30 (query)                        1_195.50        96.66     1_292.16       0.8660          1.0217            1.0049        10.85
HnswRaBitQ-m16-ex1-ef60 (query)                        1_195.50       123.67     1_319.17       0.8693          1.0053            1.0046        10.85
HnswRaBitQ-m16-ex1-ef120 (query)                       1_195.50       160.66     1_356.16       0.8696          1.0053            1.0046        10.85
HnswRaBitQ-m16-ex1 (self)                              1_195.50     5_182.84     6_378.33       0.8312          1.0108            1.0097        10.85
HnswRaBitQ-m16-ex3-ef15 (query)                        1_266.24        85.04     1_351.28       0.9277          1.0028            1.0008        13.90
HnswRaBitQ-m16-ex3-ef30 (query)                        1_266.24       105.22     1_371.47       0.9503          1.0010            1.0003        13.90
HnswRaBitQ-m16-ex3-ef60 (query)                        1_266.24       132.29     1_398.54       0.9566          1.0006            1.0001        13.90
HnswRaBitQ-m16-ex3-ef120 (query)                       1_266.24       172.03     1_438.28       0.9575          1.0005            1.0001        13.90
HnswRaBitQ-m16-ex3 (self)                              1_266.24     5_399.91     6_666.16       0.9470          1.0010            1.0005        13.90
HnswRaBitQ-m16-ex5-ef15 (query)                        1_362.39        89.43     1_451.82       0.9471          1.0024            1.0001        16.95
HnswRaBitQ-m16-ex5-ef30 (query)                        1_362.39       108.75     1_471.14       0.9768          1.0006            1.0000        16.95
HnswRaBitQ-m16-ex5-ef60 (query)                        1_362.39       141.77     1_504.16       0.9852          1.0002            1.0000        16.95
HnswRaBitQ-m16-ex5-ef120 (query)                       1_362.39       180.95     1_543.33       0.9865          1.0001            1.0000        16.95
HnswRaBitQ-m16-ex5 (self)                              1_362.39     5_240.14     6_602.53       0.9836          1.0002            1.0000        16.95
HnswRaBitQ-m16-ex8-ef15 (query)                        2_067.88        85.42     2_153.31       0.9536          1.0024            1.0000        21.53
HnswRaBitQ-m16-ex8-ef30 (query)                        2_067.88       106.95     2_174.83       0.9858          1.0006            1.0000        21.53
HnswRaBitQ-m16-ex8-ef60 (query)                        2_067.88       134.46     2_202.35       0.9954          1.0002            1.0000        21.53
HnswRaBitQ-m16-ex8-ef120 (query)                       2_067.88       176.46     2_244.34       0.9971          1.0001            1.0000        21.53
HnswRaBitQ-m16-ex8 (self)                              2_067.88     5_422.54     7_490.43       0.9965          1.0001            1.0000        21.53
HnswRaBitQ-m32-ex1-ef15 (query)                        1_220.27        88.40     1_308.66       0.8624          1.0061            1.0052        16.95
HnswRaBitQ-m32-ex1-ef30 (query)                        1_220.27       109.04     1_329.31       0.8686          1.0054            1.0047        16.95
HnswRaBitQ-m32-ex1-ef60 (query)                        1_220.27       139.69     1_359.96       0.8696          1.0052            1.0046        16.95
HnswRaBitQ-m32-ex1-ef120 (query)                       1_220.27       180.97     1_401.23       0.8697          1.0052            1.0046        16.95
HnswRaBitQ-m32-ex1 (self)                              1_220.27     6_301.53     7_521.79       0.8314          1.0108            1.0097        16.95
HnswRaBitQ-m32-ex3-ef15 (query)                        1_285.30        95.13     1_380.43       0.9427          1.0016            1.0004        20.00
HnswRaBitQ-m32-ex3-ef30 (query)                        1_285.30       116.13     1_401.43       0.9547          1.0007            1.0002        20.00
HnswRaBitQ-m32-ex3-ef60 (query)                        1_285.30       147.44     1_432.74       0.9574          1.0005            1.0001        20.00
HnswRaBitQ-m32-ex3-ef120 (query)                       1_285.30       191.15     1_476.45       0.9577          1.0005            1.0001        20.00
HnswRaBitQ-m32-ex3 (self)                              1_285.30     6_269.38     7_554.68       0.9475          1.0009            1.0005        20.00
HnswRaBitQ-m32-ex5-ef15 (query)                        1_390.87       100.34     1_491.21       0.9662          1.0012            1.0000        23.06
HnswRaBitQ-m32-ex5-ef30 (query)                        1_390.87       124.19     1_515.06       0.9829          1.0003            1.0000        23.06
HnswRaBitQ-m32-ex5-ef60 (query)                        1_390.87       165.19     1_556.06       0.9864          1.0001            1.0000        23.06
HnswRaBitQ-m32-ex5-ef120 (query)                       1_390.87       199.65     1_590.52       0.9868          1.0001            1.0000        23.06
HnswRaBitQ-m32-ex5 (self)                              1_390.87     6_385.50     7_776.37       0.9845          1.0001            1.0000        23.06
HnswRaBitQ-m32-ex8-ef15 (query)                        2_091.28        99.55     2_190.83       0.9745          1.0011            1.0000        27.63
HnswRaBitQ-m32-ex8-ef30 (query)                        2_091.28       130.24     2_221.52       0.9927          1.0002            1.0000        27.63
HnswRaBitQ-m32-ex8-ef60 (query)                        2_091.28       154.26     2_245.54       0.9969          1.0001            1.0000        27.63
HnswRaBitQ-m32-ex8-ef120 (query)                       2_091.28       200.12     2_291.40       0.9973          1.0000            1.0000        27.63
HnswRaBitQ-m32-ex8 (self)                              2_091.28     6_137.88     8_229.16       0.9975          1.0000            1.0000        27.63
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
Benchmark: 50k samples, 512D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.51     1_330.22     1_397.73       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.51     4_425.20     4_492.72       1.0000          1.0000            1.0000        97.66
QG-d32-l64-ef15 (query)                                5_054.69       142.03     5_196.72       0.9605          1.0032            1.0000       213.81
QG-d32-l64-ef30 (query)                                5_054.69       230.90     5_285.59       0.9919          1.0013            1.0000       213.81
QG-d32-l64-ef60 (query)                                5_054.69       401.59     5_456.28       0.9978          1.0007            1.0000       213.81
QG-d32-l64-ef120 (query)                               5_054.69       706.36     5_761.05       0.9991          1.0004            1.0000       213.81
QG-d32-l64 (self)                                      5_054.69     1_204.06     6_258.75       0.9979          1.0007            1.0000       213.81
QG-d32-l128-ef15 (query)                               5_430.22       139.91     5_570.13       0.9613          1.0032            1.0000       213.81
QG-d32-l128-ef30 (query)                               5_430.22       230.29     5_660.50       0.9930          1.0013            1.0000       213.81
QG-d32-l128-ef60 (query)                               5_430.22       396.62     5_826.84       0.9986          1.0006            1.0000       213.81
QG-d32-l128-ef120 (query)                              5_430.22       709.71     6_139.93       0.9995          1.0003            1.0000       213.81
QG-d32-l128 (self)                                     5_430.22     1_206.58     6_636.80       0.9985          1.0007            1.0000       213.81
QG-d64-l64-ef15 (query)                               15_293.65       228.34    15_521.98       0.9930          1.0002            1.0000       329.78
QG-d64-l64-ef30 (query)                               15_293.65       388.01    15_681.65       0.9997          1.0000            1.0000       329.78
QG-d64-l64-ef60 (query)                               15_293.65       687.71    15_981.36       1.0000          1.0000            1.0000       329.78
QG-d64-l64-ef120 (query)                              15_293.65     1_243.74    16_537.39       1.0000          1.0000            1.0000       329.78
QG-d64-l64 (self)                                     15_293.65     2_123.51    17_417.16       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef15 (query)                              15_527.81       220.58    15_748.38       0.9930          1.0002            1.0000       329.78
QG-d64-l128-ef30 (query)                              15_527.81       385.06    15_912.87       0.9998          1.0000            1.0000       329.78
QG-d64-l128-ef60 (query)                              15_527.81       690.32    16_218.12       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef120 (query)                             15_527.81     1_228.00    16_755.80       1.0000          1.0000            1.0000       329.78
QG-d64-l128 (self)                                    15_527.81     2_156.98    17_684.79       1.0000          1.0000            1.0000       329.78
HnswRaBitQ-m16-ex1-ef15 (query)                        2_247.18       146.78     2_393.96       0.8456          1.0072            1.0043        14.15
HnswRaBitQ-m16-ex1-ef30 (query)                        2_247.18       174.90     2_422.08       0.8674          1.0043            1.0033        14.15
HnswRaBitQ-m16-ex1-ef60 (query)                        2_247.18       217.07     2_464.25       0.8740          1.0035            1.0029        14.15
HnswRaBitQ-m16-ex1-ef120 (query)                       2_247.18       270.70     2_517.89       0.8750          1.0034            1.0029        14.15
HnswRaBitQ-m16-ex1 (self)                              2_247.18    10_881.51    13_128.69       0.8356          1.0069            1.0060        14.15
HnswRaBitQ-m16-ex3-ef15 (query)                        2_426.84       159.74     2_586.58       0.9093          1.0038            1.0011        20.25
HnswRaBitQ-m16-ex3-ef30 (query)                        2_426.84       189.80     2_616.64       0.9441          1.0013            1.0003        20.25
HnswRaBitQ-m16-ex3-ef60 (query)                        2_426.84       235.78     2_662.62       0.9561          1.0006            1.0001        20.25
HnswRaBitQ-m16-ex3-ef120 (query)                       2_426.84       291.20     2_718.04       0.9584          1.0005            1.0001        20.25
HnswRaBitQ-m16-ex3 (self)                              2_426.84    11_208.20    13_635.04       0.9465          1.0009            1.0003        20.25
HnswRaBitQ-m16-ex5-ef15 (query)                        2_621.51       171.31     2_792.82       0.9241          1.0034            1.0007        26.36
HnswRaBitQ-m16-ex5-ef30 (query)                        2_621.51       204.20     2_825.71       0.9661          1.0011            1.0000        26.36
HnswRaBitQ-m16-ex5-ef60 (query)                        2_621.51       248.61     2_870.12       0.9825          1.0003            1.0000        26.36
HnswRaBitQ-m16-ex5-ef120 (query)                       2_621.51       309.80     2_931.31       0.9858          1.0002            1.0000        26.36
HnswRaBitQ-m16-ex5 (self)                              2_621.51    11_561.01    14_182.52       0.9810          1.0004            1.0000        26.36
HnswRaBitQ-m16-ex8-ef15 (query)                        4_134.06       166.64     4_300.71       0.9284          1.0034            1.0007        35.51
HnswRaBitQ-m16-ex8-ef30 (query)                        4_134.06       200.00     4_334.06       0.9737          1.0010            1.0000        35.51
HnswRaBitQ-m16-ex8-ef60 (query)                        4_134.06       246.43     4_380.50       0.9924          1.0003            1.0000        35.51
HnswRaBitQ-m16-ex8-ef120 (query)                       4_134.06       337.85     4_471.91       0.9962          1.0002            1.0000        35.51
HnswRaBitQ-m16-ex8 (self)                              4_134.06    11_348.65    15_482.71       0.9937          1.0003            1.0000        35.51
HnswRaBitQ-m32-ex1-ef15 (query)                        2_296.45       171.24     2_467.69       0.8630          1.0045            1.0034        20.25
HnswRaBitQ-m32-ex1-ef30 (query)                        2_296.45       205.46     2_501.91       0.8728          1.0034            1.0030        20.25
HnswRaBitQ-m32-ex1-ef60 (query)                        2_296.45       257.32     2_553.77       0.8750          1.0033            1.0029        20.25
HnswRaBitQ-m32-ex1-ef120 (query)                       2_296.45       311.99     2_608.44       0.8752          1.0032            1.0028        20.25
HnswRaBitQ-m32-ex1 (self)                              2_296.45    13_502.50    15_798.95       0.8364          1.0066            1.0059        20.25
HnswRaBitQ-m32-ex3-ef15 (query)                        2_477.08       187.27     2_664.35       0.9369          1.0017            1.0004        26.36
HnswRaBitQ-m32-ex3-ef30 (query)                        2_477.08       226.03     2_703.11       0.9543          1.0006            1.0001        26.36
HnswRaBitQ-m32-ex3-ef60 (query)                        2_477.08       272.83     2_749.91       0.9582          1.0004            1.0001        26.36
HnswRaBitQ-m32-ex3-ef120 (query)                       2_477.08       329.81     2_806.89       0.9588          1.0003            1.0001        26.36
HnswRaBitQ-m32-ex3 (self)                              2_477.08    13_931.14    16_408.21       0.9481          1.0006            1.0003        26.36
HnswRaBitQ-m32-ex5-ef15 (query)                        2_663.36       197.85     2_861.21       0.9568          1.0015            1.0000        32.46
HnswRaBitQ-m32-ex5-ef30 (query)                        2_663.36       235.45     2_898.81       0.9795          1.0004            1.0000        32.46
HnswRaBitQ-m32-ex5-ef60 (query)                        2_663.36       284.82     2_948.18       0.9852          1.0001            1.0000        32.46
HnswRaBitQ-m32-ex5-ef120 (query)                       2_663.36       347.83     3_011.19       0.9863          1.0001            1.0000        32.46
HnswRaBitQ-m32-ex5 (self)                              2_663.36    14_343.13    17_006.49       0.9836          1.0001            1.0000        32.46
HnswRaBitQ-m32-ex8-ef15 (query)                        4_113.38       195.64     4_309.02       0.9644          1.0016            1.0000        41.62
HnswRaBitQ-m32-ex8-ef30 (query)                        4_113.38       230.90     4_344.28       0.9893          1.0005            1.0000        41.62
HnswRaBitQ-m32-ex8-ef60 (query)                        4_113.38       280.84     4_394.21       0.9961          1.0001            1.0000        41.62
HnswRaBitQ-m32-ex8-ef120 (query)                       4_113.38       336.20     4_449.57       0.9970          1.0001            1.0000        41.62
HnswRaBitQ-m32-ex8 (self)                              4_113.38    14_711.07    18_824.44       0.9969          1.0001            1.0000        41.62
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
Benchmark: 50k samples, 768D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.49     1_753.70     1_853.19       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.49     5_747.43     5_846.92       1.0000          1.0000            1.0000       146.48
QG-d32-l64-ef15 (query)                                6_629.83       244.10     6_873.93       0.9475          1.0087            1.0000       311.47
QG-d32-l64-ef30 (query)                                6_629.83       389.39     7_019.23       0.9773          1.0067            1.0000       311.47
QG-d32-l64-ef60 (query)                                6_629.83       637.99     7_267.82       0.9871          1.0057            1.0000       311.47
QG-d32-l64-ef120 (query)                               6_629.83     1_038.84     7_668.67       0.9908          1.0047            1.0000       311.47
QG-d32-l64 (self)                                      6_629.83     2_140.15     8_769.98       0.9864          1.0065            1.0000       311.47
QG-d32-l128-ef15 (query)                               7_093.14       251.94     7_345.08       0.9539          1.0067            1.0000       311.47
QG-d32-l128-ef30 (query)                               7_093.14       401.68     7_494.82       0.9826          1.0048            1.0000       311.47
QG-d32-l128-ef60 (query)                               7_093.14       645.62     7_738.76       0.9914          1.0040            1.0000       311.47
QG-d32-l128-ef120 (query)                              7_093.14     1_048.01     8_141.15       0.9939          1.0035            1.0000       311.47
QG-d32-l128 (self)                                     7_093.14     2_039.27     9_132.41       0.9916          1.0042            1.0000       311.47
QG-d64-l64-ef15 (query)                               26_076.70       480.66    26_557.36       0.9920          1.0012            1.0000       476.27
QG-d64-l64-ef30 (query)                               26_076.70       794.97    26_871.67       0.9982          1.0005            1.0000       476.27
QG-d64-l64-ef60 (query)                               26_076.70     1_260.41    27_337.10       0.9994          1.0002            1.0000       476.27
QG-d64-l64-ef120 (query)                              26_076.70     2_008.30    28_085.00       0.9996          1.0001            1.0000       476.27
QG-d64-l64 (self)                                     26_076.70     4_091.23    30_167.93       0.9994          1.0002            1.0000       476.27
QG-d64-l128-ef15 (query)                              27_208.33       490.01    27_698.35       0.9928          1.0009            1.0000       476.27
QG-d64-l128-ef30 (query)                              27_208.33       800.28    28_008.61       0.9985          1.0005            1.0000       476.27
QG-d64-l128-ef60 (query)                              27_208.33     1_299.09    28_507.43       0.9996          1.0002            1.0000       476.27
QG-d64-l128-ef120 (query)                             27_208.33     2_037.84    29_246.18       0.9999          1.0001            1.0000       476.27
QG-d64-l128 (self)                                    27_208.33     4_341.75    31_550.08       0.9997          1.0002            1.0000       476.27
HnswRaBitQ-m16-ex1-ef15 (query)                        3_256.00       227.12     3_483.12       0.8235          1.0091            1.0039        17.45
HnswRaBitQ-m16-ex1-ef30 (query)                        3_256.00       274.95     3_530.95       0.8515          1.0048            1.0029        17.45
HnswRaBitQ-m16-ex1-ef60 (query)                        3_256.00       338.72     3_594.72       0.8626          1.0034            1.0025        17.45
HnswRaBitQ-m16-ex1-ef120 (query)                       3_256.00       409.31     3_665.30       0.8654          1.0029            1.0024        17.45
HnswRaBitQ-m16-ex1 (self)                              3_256.00    16_480.20    19_736.19       0.8185          1.0060            1.0051        17.45
HnswRaBitQ-m16-ex3-ef15 (query)                        3_530.84       253.77     3_784.61       0.8187        315.1928            1.0016        26.61
HnswRaBitQ-m16-ex3-ef30 (query)                        3_530.84       314.71     3_845.55       0.8933        170.7184            1.0004        26.61
HnswRaBitQ-m16-ex3-ef60 (query)                        3_530.84       391.45     3_922.29       0.9447         21.6518            1.0001        26.61
HnswRaBitQ-m16-ex3-ef120 (query)                       3_530.84       474.03     4_004.87       0.9545          1.0005            1.0001        26.61
HnswRaBitQ-m16-ex3 (self)                              3_530.84    16_873.76    20_404.60       0.9386          1.0011            1.0003        26.61
HnswRaBitQ-m16-ex5-ef15 (query)                        3_808.53       256.69     4_065.22       0.9012          1.0069            1.0010        35.76
HnswRaBitQ-m16-ex5-ef30 (query)                        3_808.53       304.02     4_112.55       0.9536          1.0020            1.0000        35.76
HnswRaBitQ-m16-ex5-ef60 (query)                        3_808.53       362.61     4_171.14       0.9774          1.0008            1.0000        35.76
HnswRaBitQ-m16-ex5-ef120 (query)                       3_808.53       472.72     4_281.25       0.9834          1.0003            1.0000        35.76
HnswRaBitQ-m16-ex5 (self)                              3_808.53    17_292.34    21_100.87       0.9756          1.0006            1.0000        35.76
HnswRaBitQ-m16-ex8-ef15 (query)                        5_996.66       266.61     6_263.27       0.9057          1.0057            1.0010        49.50
HnswRaBitQ-m16-ex8-ef30 (query)                        5_996.66       294.70     6_291.36       0.9603          1.0019            1.0000        49.50
HnswRaBitQ-m16-ex8-ef60 (query)                        5_996.66       367.19     6_363.85       0.9870          1.0008            1.0000        49.50
HnswRaBitQ-m16-ex8-ef120 (query)                       5_996.66       434.96     6_431.63       0.9945          1.0003            1.0000        49.50
HnswRaBitQ-m16-ex8 (self)                              5_996.66    16_775.58    22_772.24       0.9892          1.0007            1.0000        49.50
HnswRaBitQ-m32-ex1-ef15 (query)                        3_193.25       274.30     3_467.55       0.7985        304.0987            1.0032        23.56
HnswRaBitQ-m32-ex1-ef30 (query)                        3_193.25       349.17     3_542.42       0.8575         12.7016            1.0026        23.56
HnswRaBitQ-m32-ex1-ef60 (query)                        3_193.25       416.46     3_609.72       0.8651          1.0028            1.0024        23.56
HnswRaBitQ-m32-ex1-ef120 (query)                       3_193.25       487.73     3_680.99       0.8659          1.0027            1.0024        23.56
HnswRaBitQ-m32-ex1 (self)                              3_193.25    20_934.28    24_127.53       0.8199          1.0056            1.0050        23.56
HnswRaBitQ-m32-ex3-ef15 (query)                        3_466.31       292.83     3_759.14       0.9251          1.3391            1.0004        32.71
HnswRaBitQ-m32-ex3-ef30 (query)                        3_466.31       350.71     3_817.02       0.9479          1.0130            1.0002        32.71
HnswRaBitQ-m32-ex3-ef60 (query)                        3_466.31       414.98     3_881.30       0.9544          1.0004            1.0001        32.71
HnswRaBitQ-m32-ex3-ef120 (query)                       3_466.31       484.00     3_950.31       0.9555          1.0004            1.0001        32.71
HnswRaBitQ-m32-ex3 (self)                              3_466.31    21_323.48    24_789.79       0.9421          1.0006            1.0003        32.71
HnswRaBitQ-m32-ex5-ef15 (query)                        3_836.35       306.11     4_142.46       0.8656        336.7737            1.0001        41.87
HnswRaBitQ-m32-ex5-ef30 (query)                        3_836.35       385.96     4_222.31       0.9698          1.8424            1.0000        41.87
HnswRaBitQ-m32-ex5-ef60 (query)                        3_836.35       447.17     4_283.52       0.9833          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5-ef120 (query)                       3_836.35       524.57     4_360.92       0.9848          1.0001            1.0000        41.87
HnswRaBitQ-m32-ex5 (self)                              3_836.35    22_588.01    26_424.36       0.9806          1.0042            1.0000        41.87
HnswRaBitQ-m32-ex8-ef15 (query)                        6_511.18       305.18     6_816.36       0.9371         61.5668            1.0000        55.60
HnswRaBitQ-m32-ex8-ef30 (query)                        6_511.18       359.72     6_870.89       0.9813          1.4420            1.0000        55.60
HnswRaBitQ-m32-ex8-ef60 (query)                        6_511.18       441.00     6_952.18       0.9940          1.0198            1.0000        55.60
HnswRaBitQ-m32-ex8-ef120 (query)                       6_511.18       505.83     7_017.01       0.9962          1.0001            1.0000        55.60
HnswRaBitQ-m32-ex8 (self)                              6_511.18    21_643.77    28_154.95       0.9954          1.0002            1.0000        55.60
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings data

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.24       712.54       744.78       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.24     2_397.43     2_429.67       1.0000          1.0000            1.0000        48.83
QG-d32-l64-ef15 (query)                                2_578.37        58.71     2_637.09       0.9965          1.0001            1.0000       116.16
QG-d32-l64-ef30 (query)                                2_578.37        89.88     2_668.25       1.0000          1.0000            1.0000       116.16
QG-d32-l64-ef60 (query)                                2_578.37       160.35     2_738.72       1.0000          1.0000            1.0000       116.16
QG-d32-l64-ef120 (query)                               2_578.37       308.32     2_886.69       1.0000          1.0000            1.0000       116.16
QG-d32-l64 (self)                                      2_578.37       496.74     3_075.12       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef15 (query)                               3_658.51        56.75     3_715.27       0.9959          1.0001            1.0000       116.16
QG-d32-l128-ef30 (query)                               3_658.51        89.62     3_748.14       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef60 (query)                               3_658.51       156.45     3_814.97       1.0000          1.0000            1.0000       116.16
QG-d32-l128-ef120 (query)                              3_658.51       299.99     3_958.50       1.0000          1.0000            1.0000       116.16
QG-d32-l128 (self)                                     3_658.51       488.90     4_147.41       1.0000          1.0000            1.0000       116.16
QG-d64-l64-ef15 (query)                                3_226.08        64.90     3_290.98       0.9980          1.0000            1.0000       183.30
QG-d64-l64-ef30 (query)                                3_226.08       102.77     3_328.86       1.0000          1.0000            1.0000       183.30
QG-d64-l64-ef60 (query)                                3_226.08       186.49     3_412.57       1.0000          1.0000            1.0000       183.30
QG-d64-l64-ef120 (query)                               3_226.08       369.09     3_595.18       1.0000          1.0000            1.0000       183.30
QG-d64-l64 (self)                                      3_226.08       592.14     3_818.23       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef15 (query)                               4_686.81        65.33     4_752.14       0.9982          1.0000            1.0000       183.30
QG-d64-l128-ef30 (query)                               4_686.81       107.00     4_793.81       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef60 (query)                               4_686.81       192.28     4_879.09       1.0000          1.0000            1.0000       183.30
QG-d64-l128-ef120 (query)                              4_686.81       379.64     5_066.46       1.0000          1.0000            1.0000       183.30
QG-d64-l128 (self)                                     4_686.81       613.84     5_300.65       1.0000          1.0000            1.0000       183.30
HnswRaBitQ-m16-ex1-ef15 (query)                        1_198.53        61.95     1_260.48       0.9364          1.0297            1.0033        10.85
HnswRaBitQ-m16-ex1-ef30 (query)                        1_198.53        72.97     1_271.50       0.9382          1.0224            1.0032        10.85
HnswRaBitQ-m16-ex1-ef60 (query)                        1_198.53        90.15     1_288.68       0.9395          1.0156            1.0032        10.85
HnswRaBitQ-m16-ex1-ef120 (query)                       1_198.53       121.67     1_320.20       0.9404          1.0073            1.0032        10.85
HnswRaBitQ-m16-ex1 (self)                              1_198.53     3_209.93     4_408.46       0.9117          1.0241            1.0087        10.85
HnswRaBitQ-m16-ex3-ef15 (query)                        1_270.69        65.10     1_335.80       0.9770          1.0109            1.0000        13.90
HnswRaBitQ-m16-ex3-ef30 (query)                        1_270.69        76.58     1_347.27       0.9795          1.0069            1.0000        13.90
HnswRaBitQ-m16-ex3-ef60 (query)                        1_270.69        95.95     1_366.64       0.9802          1.0023            1.0000        13.90
HnswRaBitQ-m16-ex3-ef120 (query)                       1_270.69       131.47     1_402.16       0.9803          1.0018            1.0000        13.90
HnswRaBitQ-m16-ex3 (self)                              1_270.69     3_216.36     4_487.06       0.9736          1.0030            1.0000        13.90
HnswRaBitQ-m16-ex5-ef15 (query)                        1_381.34        69.53     1_450.87       0.9907          1.0098            1.0000        16.95
HnswRaBitQ-m16-ex5-ef30 (query)                        1_381.34        90.68     1_472.02       0.9930          1.0080            1.0000        16.95
HnswRaBitQ-m16-ex5-ef60 (query)                        1_381.34       101.60     1_482.94       0.9938          1.0035            1.0000        16.95
HnswRaBitQ-m16-ex5-ef120 (query)                       1_381.34       135.95     1_517.30       0.9942          1.0017            1.0000        16.95
HnswRaBitQ-m16-ex5 (self)                              1_381.34     3_273.12     4_654.46       0.9916          1.0060            1.0000        16.95
HnswRaBitQ-m16-ex8-ef15 (query)                        2_080.30        69.35     2_149.65       0.9956          1.0081            1.0000        21.53
HnswRaBitQ-m16-ex8-ef30 (query)                        2_080.30        80.30     2_160.60       0.9984          1.0058            1.0000        21.53
HnswRaBitQ-m16-ex8-ef60 (query)                        2_080.30       100.78     2_181.08       0.9989          1.0026            1.0000        21.53
HnswRaBitQ-m16-ex8-ef120 (query)                       2_080.30       134.01     2_214.31       0.9990          1.0015            1.0000        21.53
HnswRaBitQ-m16-ex8 (self)                              2_080.30     3_124.15     5_204.44       0.9982          1.0055            1.0000        21.53
HnswRaBitQ-m32-ex1-ef15 (query)                        1_250.14        70.20     1_320.34       0.9393          1.0104            1.0033        16.95
HnswRaBitQ-m32-ex1-ef30 (query)                        1_250.14        85.42     1_335.56       0.9404          1.0079            1.0032        16.95
HnswRaBitQ-m32-ex1-ef60 (query)                        1_250.14       104.40     1_354.54       0.9406          1.0074            1.0032        16.95
HnswRaBitQ-m32-ex1-ef120 (query)                       1_250.14       141.86     1_392.00       0.9409          1.0054            1.0031        16.95
HnswRaBitQ-m32-ex1 (self)                              1_250.14     3_373.44     4_623.59       0.9131          1.0140            1.0086        16.95
HnswRaBitQ-m32-ex3-ef15 (query)                        1_340.81        74.52     1_415.33       0.9775          1.0101            1.0000        20.00
HnswRaBitQ-m32-ex3-ef30 (query)                        1_340.81        88.69     1_429.50       0.9790          1.0079            1.0000        20.00
HnswRaBitQ-m32-ex3-ef60 (query)                        1_340.81       111.61     1_452.42       0.9799          1.0032            1.0000        20.00
HnswRaBitQ-m32-ex3-ef120 (query)                       1_340.81       151.30     1_492.11       0.9803          1.0011            1.0000        20.00
HnswRaBitQ-m32-ex3 (self)                              1_340.81     3_842.56     5_183.37       0.9735          1.0037            1.0000        20.00
HnswRaBitQ-m32-ex5-ef15 (query)                        1_422.76        79.91     1_502.67       0.9913          1.0090            1.0000        23.06
HnswRaBitQ-m32-ex5-ef30 (query)                        1_422.76        94.16     1_516.92       0.9935          1.0053            1.0000        23.06
HnswRaBitQ-m32-ex5-ef60 (query)                        1_422.76       119.65     1_542.41       0.9942          1.0023            1.0000        23.06
HnswRaBitQ-m32-ex5-ef120 (query)                       1_422.76       158.86     1_581.62       0.9944          1.0013            1.0000        23.06
HnswRaBitQ-m32-ex5 (self)                              1_422.76     4_035.54     5_458.30       0.9923          1.0019            1.0000        23.06
HnswRaBitQ-m32-ex8-ef15 (query)                        2_145.06        78.34     2_223.40       0.9964          1.0044            1.0000        27.63
HnswRaBitQ-m32-ex8-ef30 (query)                        2_145.06        92.99     2_238.05       0.9982          1.0040            1.0000        27.63
HnswRaBitQ-m32-ex8-ef60 (query)                        2_145.06       114.80     2_259.86       0.9991          1.0011            1.0000        27.63
HnswRaBitQ-m32-ex8-ef120 (query)                       2_145.06       155.22     2_300.28       0.9992          1.0006            1.0000        27.63
HnswRaBitQ-m32-ex8 (self)                              2_145.06     3_869.46     6_014.53       0.9986          1.0019            1.0000        27.63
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
Benchmark: 50k samples, 512D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.61     1_327.35     1_394.96       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.61     4_437.41     4_505.02       1.0000          1.0000            1.0000        97.66
QG-d32-l64-ef15 (query)                                4_721.83        89.14     4_810.97       0.9977          1.0001            1.0000       213.81
QG-d32-l64-ef30 (query)                                4_721.83       125.71     4_847.54       1.0000          1.0000            1.0000       213.81
QG-d32-l64-ef60 (query)                                4_721.83       205.69     4_927.53       1.0000          1.0000            1.0000       213.81
QG-d32-l64-ef120 (query)                               4_721.83       380.17     5_102.00       1.0000          1.0000            1.0000       213.81
QG-d32-l64 (self)                                      4_721.83       620.91     5_342.75       1.0000          1.0000            1.0000       213.81
QG-d32-l128-ef15 (query)                               6_916.86        87.82     7_004.68       0.9971          1.0001            1.0000       213.81
QG-d32-l128-ef30 (query)                               6_916.86       126.71     7_043.57       1.0000          1.0000            1.0000       213.81
QG-d32-l128-ef60 (query)                               6_916.86       203.93     7_120.79       1.0000          1.0000            1.0000       213.81
QG-d32-l128-ef120 (query)                              6_916.86       369.28     7_286.14       1.0000          1.0000            1.0000       213.81
QG-d32-l128 (self)                                     6_916.86       614.31     7_531.17       1.0000          1.0000            1.0000       213.81
QG-d64-l64-ef15 (query)                                6_071.41        92.70     6_164.11       0.9985          1.0000            1.0000       329.78
QG-d64-l64-ef30 (query)                                6_071.41       136.18     6_207.59       1.0000          1.0000            1.0000       329.78
QG-d64-l64-ef60 (query)                                6_071.41       235.87     6_307.28       1.0000          1.0000            1.0000       329.78
QG-d64-l64-ef120 (query)                               6_071.41       422.66     6_494.07       1.0000          1.0000            1.0000       329.78
QG-d64-l64 (self)                                      6_071.41       692.72     6_764.13       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef15 (query)                               8_944.50        94.24     9_038.75       0.9984          1.0000            1.0000       329.78
QG-d64-l128-ef30 (query)                               8_944.50       137.56     9_082.07       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef60 (query)                               8_944.50       230.39     9_174.89       1.0000          1.0000            1.0000       329.78
QG-d64-l128-ef120 (query)                              8_944.50       434.18     9_378.68       1.0000          1.0000            1.0000       329.78
QG-d64-l128 (self)                                     8_944.50       703.73     9_648.23       1.0000          1.0000            1.0000       329.78
HnswRaBitQ-m16-ex1-ef15 (query)                        2_179.22       111.64     2_290.86       0.9487          1.1171            1.0007        14.15
HnswRaBitQ-m16-ex1-ef30 (query)                        2_179.22       127.63     2_306.85       0.9519          1.0857            1.0006        14.15
HnswRaBitQ-m16-ex1-ef60 (query)                        2_179.22       151.01     2_330.23       0.9543          1.0506            1.0005        14.15
HnswRaBitQ-m16-ex1-ef120 (query)                       2_179.22       193.22     2_372.44       0.9560          1.0256            1.0005        14.15
HnswRaBitQ-m16-ex1 (self)                              2_179.22     5_591.78     7_771.00       0.9324          1.0391            1.0039        14.15
HnswRaBitQ-m16-ex3-ef15 (query)                        2_357.49       121.56     2_479.06       0.9733          1.1844            1.0000        20.25
HnswRaBitQ-m16-ex3-ef30 (query)                        2_357.49       140.79     2_498.29       0.9785          1.1081            1.0000        20.25
HnswRaBitQ-m16-ex3-ef60 (query)                        2_357.49       165.15     2_522.64       0.9816          1.0614            1.0000        20.25
HnswRaBitQ-m16-ex3-ef120 (query)                       2_357.49       210.93     2_568.42       0.9841          1.0213            1.0000        20.25
HnswRaBitQ-m16-ex3 (self)                              2_357.49     5_835.91     8_193.40       0.9785          1.0339            1.0000        20.25
HnswRaBitQ-m16-ex5-ef15 (query)                        2_557.00       128.57     2_685.58       0.9891          1.0491            1.0000        26.36
HnswRaBitQ-m16-ex5-ef30 (query)                        2_557.00       142.99     2_699.99       0.9924          1.0330            1.0000        26.36
HnswRaBitQ-m16-ex5-ef60 (query)                        2_557.00       170.21     2_727.21       0.9936          1.0216            1.0000        26.36
HnswRaBitQ-m16-ex5-ef120 (query)                       2_557.00       215.37     2_772.37       0.9944          1.0132            1.0000        26.36
HnswRaBitQ-m16-ex5 (self)                              2_557.00     5_960.66     8_517.66       0.9926          1.0204            1.0000        26.36
HnswRaBitQ-m16-ex8-ef15 (query)                        4_014.17       124.28     4_138.45       0.9792          1.2529            1.0000        35.51
HnswRaBitQ-m16-ex8-ef30 (query)                        4_014.17       155.28     4_169.45       0.9858          1.1810            1.0000        35.51
HnswRaBitQ-m16-ex8-ef60 (query)                        4_014.17       167.70     4_181.87       0.9903          1.1129            1.0000        35.51
HnswRaBitQ-m16-ex8-ef120 (query)                       4_014.17       213.78     4_227.95       0.9940          1.0639            1.0000        35.51
HnswRaBitQ-m16-ex8 (self)                              4_014.17     5_830.20     9_844.37       0.9931          1.0659            1.0000        35.51
HnswRaBitQ-m32-ex1-ef15 (query)                        2_268.36       126.52     2_394.88       0.9572          1.0033            1.0006        20.25
HnswRaBitQ-m32-ex1-ef30 (query)                        2_268.36       141.96     2_410.32       0.9581          1.0028            1.0005        20.25
HnswRaBitQ-m32-ex1-ef60 (query)                        2_268.36       170.36     2_438.72       0.9583          1.0022            1.0005        20.25
HnswRaBitQ-m32-ex1-ef120 (query)                       2_268.36       217.37     2_485.73       0.9583          1.0022            1.0005        20.25
HnswRaBitQ-m32-ex1 (self)                              2_268.36     6_440.29     8_708.65       0.9351          1.0068            1.0039        20.25
HnswRaBitQ-m32-ex3-ef15 (query)                        2_452.61       136.41     2_589.02       0.9852          1.0009            1.0000        26.36
HnswRaBitQ-m32-ex3-ef30 (query)                        2_452.61       153.11     2_605.71       0.9864          1.0007            1.0000        26.36
HnswRaBitQ-m32-ex3-ef60 (query)                        2_452.61       181.68     2_634.29       0.9865          1.0002            1.0000        26.36
HnswRaBitQ-m32-ex3-ef120 (query)                       2_452.61       247.75     2_700.36       0.9865          1.0002            1.0000        26.36
HnswRaBitQ-m32-ex3 (self)                              2_452.61     6_684.66     9_137.27       0.9817          1.0007            1.0000        26.36
HnswRaBitQ-m32-ex5-ef15 (query)                        2_649.49       142.82     2_792.31       0.9944          1.0002            1.0000        32.46
HnswRaBitQ-m32-ex5-ef30 (query)                        2_649.49       162.15     2_811.64       0.9960          1.0000            1.0000        32.46
HnswRaBitQ-m32-ex5-ef60 (query)                        2_649.49       188.49     2_837.98       0.9960          1.0000            1.0000        32.46
HnswRaBitQ-m32-ex5-ef120 (query)                       2_649.49       249.18     2_898.68       0.9961          1.0000            1.0000        32.46
HnswRaBitQ-m32-ex5 (self)                              2_649.49     6_826.60     9_476.09       0.9947          1.0003            1.0000        32.46
HnswRaBitQ-m32-ex8-ef15 (query)                        4_094.25       139.46     4_233.71       0.9979          1.0003            1.0000        41.62
HnswRaBitQ-m32-ex8-ef30 (query)                        4_094.25       155.86     4_250.12       0.9994          1.0000            1.0000        41.62
HnswRaBitQ-m32-ex8-ef60 (query)                        4_094.25       180.84     4_275.09       0.9995          1.0000            1.0000        41.62
HnswRaBitQ-m32-ex8-ef120 (query)                       4_094.25       237.63     4_331.88       0.9995          1.0000            1.0000        41.62
HnswRaBitQ-m32-ex8 (self)                              4_094.25     6_636.25    10_730.50       0.9993          1.0002            1.0000        41.62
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
Benchmark: 50k samples, 768D - RaBitQ graph indices
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.29     1_884.57     1_983.86       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.29     6_391.85     6_491.15       1.0000          1.0000            1.0000       146.48
QG-d32-l64-ef15 (query)                                6_673.57       109.68     6_783.26       0.9973          1.0001            1.0000       311.47
QG-d32-l64-ef30 (query)                                6_673.57       154.53     6_828.10       1.0000          1.0000            1.0000       311.47
QG-d32-l64-ef60 (query)                                6_673.57       246.23     6_919.81       1.0000          1.0000            1.0000       311.47
QG-d32-l64-ef120 (query)                               6_673.57       437.17     7_110.75       1.0000          1.0000            1.0000       311.47
QG-d32-l64 (self)                                      6_673.57       726.92     7_400.49       1.0000          1.0000            1.0000       311.47
QG-d32-l128-ef15 (query)                               9_715.65       107.90     9_823.54       0.9968          1.0001            1.0000       311.47
QG-d32-l128-ef30 (query)                               9_715.65       154.86     9_870.51       1.0000          1.0000            1.0000       311.47
QG-d32-l128-ef60 (query)                               9_715.65       241.11     9_956.75       1.0000          1.0000            1.0000       311.47
QG-d32-l128-ef120 (query)                              9_715.65       436.28    10_151.93       1.0000          1.0000            1.0000       311.47
QG-d32-l128 (self)                                     9_715.65       721.08    10_436.73       1.0000          1.0000            1.0000       311.47
QG-d64-l64-ef15 (query)                                8_472.80       114.67     8_587.48       0.9981          1.0000            1.0000       476.27
QG-d64-l64-ef30 (query)                                8_472.80       161.70     8_634.51       1.0000          1.0000            1.0000       476.27
QG-d64-l64-ef60 (query)                                8_472.80       264.69     8_737.50       1.0000          1.0000            1.0000       476.27
QG-d64-l64-ef120 (query)                               8_472.80       478.80     8_951.60       1.0000          1.0000            1.0000       476.27
QG-d64-l64 (self)                                      8_472.80       802.71     9_275.51       1.0000          1.0000            1.0000       476.27
QG-d64-l128-ef15 (query)                              12_425.93       113.58    12_539.51       0.9980          1.0000            1.0000       476.27
QG-d64-l128-ef30 (query)                              12_425.93       161.41    12_587.34       1.0000          1.0000            1.0000       476.27
QG-d64-l128-ef60 (query)                              12_425.93       264.53    12_690.45       1.0000          1.0000            1.0000       476.27
QG-d64-l128-ef120 (query)                             12_425.93       484.78    12_910.71       1.0000          1.0000            1.0000       476.27
QG-d64-l128 (self)                                    12_425.93       802.83    13_228.76       1.0000          1.0000            1.0000       476.27
HnswRaBitQ-m16-ex1-ef15 (query)                        2_870.48       156.84     3_027.32       0.9482          1.0358            1.0015        17.45
HnswRaBitQ-m16-ex1-ef30 (query)                        2_870.48       170.67     3_041.15       0.9497          1.0291            1.0014        17.45
HnswRaBitQ-m16-ex1-ef60 (query)                        2_870.48       201.21     3_071.69       0.9505          1.0164            1.0014        17.45
HnswRaBitQ-m16-ex1-ef120 (query)                       2_870.48       255.24     3_125.72       0.9510          1.0073            1.0014        17.45
HnswRaBitQ-m16-ex1 (self)                              2_870.48     7_598.73    10_469.21       0.9208          1.0192            1.0063        17.45
HnswRaBitQ-m16-ex3-ef15 (query)                        3_084.16       162.26     3_246.41       0.9755          1.0110            1.0000        26.61
HnswRaBitQ-m16-ex3-ef30 (query)                        3_084.16       182.04     3_266.20       0.9772          1.0097            1.0000        26.61
HnswRaBitQ-m16-ex3-ef60 (query)                        3_084.16       210.97     3_295.12       0.9775          1.0067            1.0000        26.61
HnswRaBitQ-m16-ex3-ef120 (query)                       3_084.16       272.81     3_356.96       0.9776          1.0050            1.0000        26.61
HnswRaBitQ-m16-ex3 (self)                              3_084.16     7_851.19    10_935.35       0.9704          1.0041            1.0000        26.61
HnswRaBitQ-m16-ex5-ef15 (query)                        3_312.53       170.58     3_483.11       0.9915          1.0171            1.0000        35.76
HnswRaBitQ-m16-ex5-ef30 (query)                        3_312.53       192.62     3_505.15       0.9939          1.0132            1.0000        35.76
HnswRaBitQ-m16-ex5-ef60 (query)                        3_312.53       223.24     3_535.77       0.9944          1.0088            1.0000        35.76
HnswRaBitQ-m16-ex5-ef120 (query)                       3_312.53       274.91     3_587.44       0.9948          1.0029            1.0000        35.76
HnswRaBitQ-m16-ex5 (self)                              3_312.53     8_049.53    11_362.06       0.9928          1.0056            1.0000        35.76
HnswRaBitQ-m16-ex8-ef15 (query)                        5_071.80       163.44     5_235.24       0.9957          1.0097            1.0000        49.50
HnswRaBitQ-m16-ex8-ef30 (query)                        5_071.80       186.76     5_258.56       0.9982          1.0087            1.0000        49.50
HnswRaBitQ-m16-ex8-ef60 (query)                        5_071.80       212.55     5_284.35       0.9984          1.0075            1.0000        49.50
HnswRaBitQ-m16-ex8-ef120 (query)                       5_071.80       268.33     5_340.13       0.9985          1.0066            1.0000        49.50
HnswRaBitQ-m16-ex8 (self)                              5_071.80     7_780.69    12_852.49       0.9986          1.0058            1.0000        49.50
HnswRaBitQ-m32-ex1-ef15 (query)                        2_978.41       171.62     3_150.03       0.9508          1.0037            1.0015        23.56
HnswRaBitQ-m32-ex1-ef30 (query)                        2_978.41       191.38     3_169.78       0.9514          1.0036            1.0014        23.56
HnswRaBitQ-m32-ex1-ef60 (query)                        2_978.41       223.70     3_202.11       0.9514          1.0036            1.0014        23.56
HnswRaBitQ-m32-ex1-ef120 (query)                       2_978.41       279.19     3_257.60       0.9514          1.0036            1.0014        23.56
HnswRaBitQ-m32-ex1 (self)                              2_978.41     9_195.19    12_173.59       0.9215          1.0109            1.0063        23.56
HnswRaBitQ-m32-ex3-ef15 (query)                        3_211.75       181.70     3_393.45       0.9767          1.0010            1.0000        32.71
HnswRaBitQ-m32-ex3-ef30 (query)                        3_211.75       202.35     3_414.10       0.9779          1.0008            1.0000        32.71
HnswRaBitQ-m32-ex3-ef60 (query)                        3_211.75       234.56     3_446.31       0.9780          1.0008            1.0000        32.71
HnswRaBitQ-m32-ex3-ef120 (query)                       3_211.75       299.66     3_511.41       0.9779          1.0008            1.0000        32.71
HnswRaBitQ-m32-ex3 (self)                              3_211.75     9_088.31    12_300.06       0.9706          1.0015            1.0000        32.71
HnswRaBitQ-m32-ex5-ef15 (query)                        3_428.83       205.02     3_633.86       0.9933          1.0004            1.0000        41.87
HnswRaBitQ-m32-ex5-ef30 (query)                        3_428.83       214.24     3_643.08       0.9949          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5-ef60 (query)                        3_428.83       244.93     3_673.76       0.9950          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5-ef120 (query)                       3_428.83       303.22     3_732.05       0.9950          1.0002            1.0000        41.87
HnswRaBitQ-m32-ex5 (self)                              3_428.83     9_305.14    12_733.97       0.9931          1.0005            1.0000        41.87
HnswRaBitQ-m32-ex8-ef15 (query)                        5_154.25       181.98     5_336.23       0.9974          1.0004            1.0000        55.60
HnswRaBitQ-m32-ex8-ef30 (query)                        5_154.25       201.14     5_355.39       0.9992          1.0002            1.0000        55.60
HnswRaBitQ-m32-ex8-ef60 (query)                        5_154.25       240.65     5_394.90       0.9993          1.0002            1.0000        55.60
HnswRaBitQ-m32-ex8-ef120 (query)                       5_154.25       293.08     5_447.33       0.9993          1.0002            1.0000        55.60
HnswRaBitQ-m32-ex8 (self)                              5_154.25     9_019.17    14_173.41       0.9992          1.0004            1.0000        55.60
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### <u>TurboQuant (IVF and exhaustive)</u>

[TurboQuant](https://arxiv.org/abs/2504.19874) is a scalar quantisation scheme.
It applies a fixed random orthogonal rotation to each unit-normalised vector,
which drives every coordinate towards the same Beta distribution, and then
quantises each rotated coordinate against a Lloyd-Max codebook that is optimal
for that distribution. Codes are stored in bit-plane format and scored with a
FAISS PQ4-style fast-scan lookup table, so distance estimation is SIMD-friendly
and fast.

Encoding is data-oblivious: a single shared rotation and a single shared
codebook are used for every vector, with no per-cluster residuals. For the
`ExhaustiveTurboQuant` index every query scans the whole set via the block-fused
SIMD kernel. For the `IVF-TurboQuant` index the clustering is routing only — the
same global encoding is reused and vectors are merely bucketed into cells, so
the IVF centroids do not feed the quantiser (unlike IVF-RaBitQ). As with the
other indices, the original vectors can be stored on disk for exact re-ranking.

**Tunable parameters *(TurboQuant)*:**

- *bits*: Bits per coordinate, 2, 3 or 4. More bits, better recall, more memory.
  3-bit has no SIMD kernel and falls back to the scalar scorer, which is
  markedly slower, so prefer 4-bit unless memory forces otherwise. The grid runs
  2-bit and 4-bit.
- *reranking_factor (rf)*: As for the other indices. Default `20`. The
  exhaustive grid runs `rf0`, `5`, `10` and `20`; the IVF grid runs `rf0`, `10`
  and `20`.

**Tunable parameters *(IVF-specific)*:**

- *Number of lists (nl)*: Number of k-means clusters, `sqrt(n)` as a default.
  The grid runs `sqrt(n/2)`, `sqrt(n)` and `sqrt(2n)`.
- *Number of probes (np)*: `sqrt(nlist)`, `sqrt(2 * nlist)` and 5% of `nlist`,
  deduplicated.

Self queries run with `reranking_factor = 20`. The encoding is data-oblivious,
so this one was designed for high-dimensional neural-network output rather than
for strongly clustered data.

#### Correlated data

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.22       714.18       746.40       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.22     2_459.58     2_491.81       1.0000          1.0000            1.0000        48.83
ExhaustiveTQ-b2-rf0 (query)                              140.54       363.55       504.09       0.0971          1.7176            1.5960         7.12
ExhaustiveTQ-b2-rf5 (query)                              140.54       438.68       579.22       0.2336          1.2025            1.2205         7.12
ExhaustiveTQ-b2-rf10 (query)                             140.54       566.72       707.26       0.2853          1.1453            1.1620         7.12
ExhaustiveTQ-b2-rf20 (query)                             140.54       936.51     1_077.05       0.3809          1.0970            1.0941         7.12
ExhaustiveTQ-b2 (self)                                   140.54     3_084.79     3_225.33       0.3815          1.0980            1.0956         7.12
ExhaustiveTQ-b4-rf0 (query)                              222.05       582.14       804.19       0.1094          1.5329            1.4998        13.22
ExhaustiveTQ-b4-rf5 (query)                              222.05       661.37       883.42       0.2368          1.1884            1.2090        13.22
ExhaustiveTQ-b4-rf10 (query)                             222.05       791.93     1_013.98       0.2884          1.1372            1.1544        13.22
ExhaustiveTQ-b4-rf20 (query)                             222.05     1_156.01     1_378.06       0.3823          1.0940            1.0971        13.22
ExhaustiveTQ-b4 (self)                                   222.05     3_822.18     4_044.22       0.3841          1.0937            1.0948        13.22
IVF-TQ-b2-nl158-np7-rf0 (query)                          392.91       108.79       501.70       0.0971          1.7176            1.5960         7.62
IVF-TQ-b2-nl158-np12-rf0 (query)                         392.91       118.00       510.91       0.0971          1.7176            1.5960         7.62
IVF-TQ-b2-nl158-np17-rf0 (query)                         392.91       127.22       520.13       0.0971          1.7176            1.5960         7.62
IVF-TQ-b2-nl158-np7-rf10 (query)                         392.91       306.97       699.88       0.2853          1.1453            1.1620         7.62
IVF-TQ-b2-nl158-np7-rf20 (query)                         392.91       597.89       990.79       0.3809          1.0970            1.0940         7.62
IVF-TQ-b2-nl158-np12-rf10 (query)                        392.91       328.79       721.69       0.2853          1.1453            1.1620         7.62
IVF-TQ-b2-nl158-np12-rf20 (query)                        392.91       633.85     1_026.75       0.3809          1.0970            1.0940         7.62
IVF-TQ-b2-nl158-np17-rf10 (query)                        392.91       338.35       731.25       0.2853          1.1453            1.1620         7.62
IVF-TQ-b2-nl158-np17-rf20 (query)                        392.91       666.37     1_059.27       0.3809          1.0970            1.0940         7.62
IVF-TQ-b2-nl158 (self)                                   392.91     1_026.17     1_419.07       0.3815          1.0980            1.0957         7.62
IVF-TQ-b2-nl223-np11-rf0 (query)                         242.96       111.71       354.67       0.0971          1.7176            1.5959         7.74
IVF-TQ-b2-nl223-np14-rf0 (query)                         242.96       119.25       362.21       0.0971          1.7176            1.5959         7.74
IVF-TQ-b2-nl223-np21-rf0 (query)                         242.96       129.40       372.35       0.0971          1.7176            1.5959         7.74
IVF-TQ-b2-nl223-np11-rf10 (query)                        242.96       306.24       549.20       0.2853          1.1453            1.1620         7.74
IVF-TQ-b2-nl223-np11-rf20 (query)                        242.96       566.40       809.36       0.3809          1.0970            1.0941         7.74
IVF-TQ-b2-nl223-np14-rf10 (query)                        242.96       295.65       538.60       0.2853          1.1453            1.1620         7.74
IVF-TQ-b2-nl223-np14-rf20 (query)                        242.96       566.09       809.04       0.3809          1.0970            1.0941         7.74
IVF-TQ-b2-nl223-np21-rf10 (query)                        242.96       307.17       550.13       0.2853          1.1453            1.1620         7.74
IVF-TQ-b2-nl223-np21-rf20 (query)                        242.96       595.64       838.60       0.3809          1.0970            1.0940         7.74
IVF-TQ-b2-nl223 (self)                                   242.96     1_028.00     1_270.96       0.3815          1.0980            1.0956         7.74
IVF-TQ-b2-nl316-np15-rf0 (query)                         264.77       114.31       379.08       0.0971          1.7176            1.5960         7.93
IVF-TQ-b2-nl316-np17-rf0 (query)                         264.77       118.92       383.70       0.0971          1.7176            1.5960         7.93
IVF-TQ-b2-nl316-np25-rf0 (query)                         264.77       131.25       396.02       0.0971          1.7176            1.5960         7.93
IVF-TQ-b2-nl316-np15-rf10 (query)                        264.77       277.11       541.88       0.2853          1.1453            1.1620         7.93
IVF-TQ-b2-nl316-np15-rf20 (query)                        264.77       510.08       774.85       0.3809          1.0970            1.0941         7.93
IVF-TQ-b2-nl316-np17-rf10 (query)                        264.77       282.09       546.86       0.2853          1.1453            1.1620         7.93
IVF-TQ-b2-nl316-np17-rf20 (query)                        264.77       523.54       788.31       0.3809          1.0970            1.0941         7.93
IVF-TQ-b2-nl316-np25-rf10 (query)                        264.77       299.56       564.33       0.2853          1.1453            1.1620         7.93
IVF-TQ-b2-nl316-np25-rf20 (query)                        264.77       550.31       815.09       0.3809          1.0970            1.0941         7.93
IVF-TQ-b2-nl316 (self)                                   264.77       981.13     1_245.91       0.3815          1.0980            1.0957         7.93
IVF-TQ-b4-nl158-np7-rf0 (query)                          454.57       145.32       599.88       0.1094          1.5329            1.4998        13.88
IVF-TQ-b4-nl158-np12-rf0 (query)                         454.57       164.48       619.05       0.1094          1.5329            1.4998        13.88
IVF-TQ-b4-nl158-np17-rf0 (query)                         454.57       185.96       640.53       0.1094          1.5329            1.4998        13.88
IVF-TQ-b4-nl158-np7-rf10 (query)                         454.57       352.31       806.87       0.2884          1.1372            1.1544        13.88
IVF-TQ-b4-nl158-np7-rf20 (query)                         454.57       642.24     1_096.81       0.3823          1.0940            1.0971        13.88
IVF-TQ-b4-nl158-np12-rf10 (query)                        454.57       376.00       830.56       0.2884          1.1372            1.1544        13.88
IVF-TQ-b4-nl158-np12-rf20 (query)                        454.57       683.20     1_137.77       0.3823          1.0940            1.0971        13.88
IVF-TQ-b4-nl158-np17-rf10 (query)                        454.57       392.89       847.46       0.2884          1.1372            1.1544        13.88
IVF-TQ-b4-nl158-np17-rf20 (query)                        454.57       725.15     1_179.72       0.3823          1.0940            1.0971        13.88
IVF-TQ-b4-nl158 (self)                                   454.57     1_049.47     1_504.04       0.3841          1.0937            1.0948        13.88
IVF-TQ-b4-nl223-np11-rf0 (query)                         336.62       157.98       494.60       0.1094          1.5329            1.4998        14.05
IVF-TQ-b4-nl223-np14-rf0 (query)                         336.62       162.55       499.17       0.1094          1.5329            1.4998        14.05
IVF-TQ-b4-nl223-np21-rf0 (query)                         336.62       183.51       520.13       0.1094          1.5329            1.4998        14.05
IVF-TQ-b4-nl223-np11-rf10 (query)                        336.62       341.59       678.21       0.2884          1.1372            1.1544        14.05
IVF-TQ-b4-nl223-np11-rf20 (query)                        336.62       610.69       947.30       0.3823          1.0940            1.0971        14.05
IVF-TQ-b4-nl223-np14-rf10 (query)                        336.62       349.55       686.17       0.2884          1.1372            1.1544        14.05
IVF-TQ-b4-nl223-np14-rf20 (query)                        336.62       632.16       968.78       0.3823          1.0940            1.0971        14.05
IVF-TQ-b4-nl223-np21-rf10 (query)                        336.62       373.39       710.00       0.2884          1.1372            1.1544        14.05
IVF-TQ-b4-nl223-np21-rf20 (query)                        336.62       670.06     1_006.67       0.3823          1.0940            1.0971        14.05
IVF-TQ-b4-nl223 (self)                                   336.62     1_057.16     1_393.77       0.3841          1.0937            1.0948        14.05
IVF-TQ-b4-nl316-np15-rf0 (query)                         369.65       157.90       527.55       0.1094          1.5329            1.4998        14.34
IVF-TQ-b4-nl316-np17-rf0 (query)                         369.65       163.83       533.48       0.1094          1.5329            1.4998        14.34
IVF-TQ-b4-nl316-np25-rf0 (query)                         369.65       188.37       558.03       0.1094          1.5329            1.4998        14.34
IVF-TQ-b4-nl316-np15-rf10 (query)                        369.65       333.00       702.65       0.2884          1.1372            1.1544        14.34
IVF-TQ-b4-nl316-np15-rf20 (query)                        369.65       573.51       943.17       0.3823          1.0940            1.0971        14.34
IVF-TQ-b4-nl316-np17-rf10 (query)                        369.65       339.02       708.68       0.2884          1.1372            1.1544        14.34
IVF-TQ-b4-nl316-np17-rf20 (query)                        369.65       587.45       957.10       0.3823          1.0940            1.0971        14.34
IVF-TQ-b4-nl316-np25-rf10 (query)                        369.65       363.54       733.19       0.2884          1.1372            1.1544        14.34
IVF-TQ-b4-nl316-np25-rf20 (query)                        369.65       627.46       997.12       0.3823          1.0940            1.0971        14.34
IVF-TQ-b4-nl316 (self)                                   369.65     1_066.02     1_435.68       0.3841          1.0937            1.0948        14.34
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
Benchmark: 50k samples, 512D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.50     1_323.43     1_390.94       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.50     4_477.29     4_544.79       1.0000          1.0000            1.0000        97.66
ExhaustiveTQ-b2-rf0 (query)                              331.46       639.14       970.61       0.1208          1.3711            1.3321        13.97
ExhaustiveTQ-b2-rf5 (query)                              331.46       751.02     1_082.49       0.2421          1.1334            1.1574        13.97
ExhaustiveTQ-b2-rf10 (query)                             331.46       858.57     1_190.04       0.2935          1.0981            1.1178        13.97
ExhaustiveTQ-b2-rf20 (query)                             331.46     1_235.16     1_566.62       0.3880          1.0664            1.0469        13.97
ExhaustiveTQ-b2 (self)                                   331.46     4_073.30     4_404.76       0.3879          1.0667            1.0471        13.97
ExhaustiveTQ-b4-rf0 (query)                              443.94     1_127.18     1_571.12       0.1315          1.3171            1.3127        26.18
ExhaustiveTQ-b4-rf5 (query)                              443.94     1_229.91     1_673.86       0.2471          1.1254            1.1483        26.18
ExhaustiveTQ-b4-rf10 (query)                             443.94     1_357.73     1_801.67       0.2970          1.0929            1.0979        26.18
ExhaustiveTQ-b4-rf20 (query)                             443.94     1_732.39     2_176.33       0.3883          1.0643            1.0493        26.18
ExhaustiveTQ-b4 (self)                                   443.94     5_716.48     6_160.42       0.3882          1.0646            1.0495        26.18
IVF-TQ-b2-nl158-np7-rf0 (query)                          737.81       188.81       926.62       0.1208          1.3711            1.3321        14.76
IVF-TQ-b2-nl158-np12-rf0 (query)                         737.81       209.41       947.22       0.1208          1.3711            1.3321        14.76
IVF-TQ-b2-nl158-np17-rf0 (query)                         737.81       222.00       959.81       0.1208          1.3711            1.3321        14.76
IVF-TQ-b2-nl158-np7-rf10 (query)                         737.81       405.61     1_143.42       0.2935          1.0981            1.1178        14.76
IVF-TQ-b2-nl158-np7-rf20 (query)                         737.81       717.79     1_455.60       0.3880          1.0664            1.0469        14.76
IVF-TQ-b2-nl158-np12-rf10 (query)                        737.81       427.28     1_165.09       0.2935          1.0981            1.1178        14.76
IVF-TQ-b2-nl158-np12-rf20 (query)                        737.81       755.49     1_493.30       0.3880          1.0664            1.0469        14.76
IVF-TQ-b2-nl158-np17-rf10 (query)                        737.81       454.15     1_191.96       0.2934          1.0981            1.1178        14.76
IVF-TQ-b2-nl158-np17-rf20 (query)                        737.81       793.32     1_531.13       0.3880          1.0664            1.0469        14.76
IVF-TQ-b2-nl158 (self)                                   737.81     1_376.45     2_114.26       0.3879          1.0667            1.0471        14.76
IVF-TQ-b2-nl223-np11-rf0 (query)                         495.57       201.77       697.33       0.1208          1.3711            1.3321        15.00
IVF-TQ-b2-nl223-np14-rf0 (query)                         495.57       215.46       711.03       0.1208          1.3711            1.3321        15.00
IVF-TQ-b2-nl223-np21-rf0 (query)                         495.57       230.32       725.89       0.1208          1.3711            1.3321        15.00
IVF-TQ-b2-nl223-np11-rf10 (query)                        495.57       400.13       895.69       0.2935          1.0981            1.1178        15.00
IVF-TQ-b2-nl223-np11-rf20 (query)                        495.57       688.39     1_183.96       0.3880          1.0664            1.0469        15.00
IVF-TQ-b2-nl223-np14-rf10 (query)                        495.57       405.33       900.90       0.2935          1.0981            1.1178        15.00
IVF-TQ-b2-nl223-np14-rf20 (query)                        495.57       701.72     1_197.29       0.3880          1.0664            1.0469        15.00
IVF-TQ-b2-nl223-np21-rf10 (query)                        495.57       429.94       925.50       0.2934          1.0981            1.1178        15.00
IVF-TQ-b2-nl223-np21-rf20 (query)                        495.57       743.44     1_239.01       0.3880          1.0664            1.0469        15.00
IVF-TQ-b2-nl223 (self)                                   495.57     1_396.94     1_892.51       0.3879          1.0667            1.0471        15.00
IVF-TQ-b2-nl316-np15-rf0 (query)                         539.94       208.28       748.22       0.1208          1.3711            1.3321        15.38
IVF-TQ-b2-nl316-np17-rf0 (query)                         539.94       215.31       755.25       0.1208          1.3711            1.3321        15.38
IVF-TQ-b2-nl316-np25-rf0 (query)                         539.94       232.00       771.94       0.1208          1.3711            1.3321        15.38
IVF-TQ-b2-nl316-np15-rf10 (query)                        539.94       399.46       939.40       0.2934          1.0981            1.1178        15.38
IVF-TQ-b2-nl316-np15-rf20 (query)                        539.94       672.66     1_212.60       0.3880          1.0664            1.0469        15.38
IVF-TQ-b2-nl316-np17-rf10 (query)                        539.94       406.32       946.26       0.2934          1.0981            1.1178        15.38
IVF-TQ-b2-nl316-np17-rf20 (query)                        539.94       686.68     1_226.62       0.3880          1.0664            1.0469        15.38
IVF-TQ-b2-nl316-np25-rf10 (query)                        539.94       435.72       975.65       0.2934          1.0981            1.1178        15.38
IVF-TQ-b2-nl316-np25-rf20 (query)                        539.94       723.16     1_263.10       0.3880          1.0664            1.0469        15.38
IVF-TQ-b2-nl316 (self)                                   539.94     1_432.40     1_972.33       0.3879          1.0667            1.0471        15.38
IVF-TQ-b4-nl158-np7-rf0 (query)                          853.14       264.44     1_117.58       0.1315          1.3171            1.3127        27.25
IVF-TQ-b4-nl158-np12-rf0 (query)                         853.14       297.67     1_150.81       0.1315          1.3171            1.3127        27.25
IVF-TQ-b4-nl158-np17-rf0 (query)                         853.14       322.27     1_175.41       0.1315          1.3171            1.3127        27.25
IVF-TQ-b4-nl158-np7-rf10 (query)                         853.14       494.08     1_347.22       0.2970          1.0929            1.0979        27.25
IVF-TQ-b4-nl158-np7-rf20 (query)                         853.14       836.38     1_689.52       0.3883          1.0643            1.0493        27.25
IVF-TQ-b4-nl158-np12-rf10 (query)                        853.14       542.45     1_395.59       0.2970          1.0929            1.0979        27.25
IVF-TQ-b4-nl158-np12-rf20 (query)                        853.14       878.86     1_732.00       0.3883          1.0643            1.0493        27.25
IVF-TQ-b4-nl158-np17-rf10 (query)                        853.14       570.55     1_423.69       0.2970          1.0929            1.0979        27.25
IVF-TQ-b4-nl158-np17-rf20 (query)                        853.14       921.11     1_774.25       0.3883          1.0643            1.0493        27.25
IVF-TQ-b4-nl158 (self)                                   853.14     1_572.54     2_425.68       0.3882          1.0646            1.0495        27.25
IVF-TQ-b4-nl223-np11-rf0 (query)                         639.01       288.91       927.92       0.1315          1.3171            1.3127        27.61
IVF-TQ-b4-nl223-np14-rf0 (query)                         639.01       299.88       938.89       0.1315          1.3171            1.3127        27.61
IVF-TQ-b4-nl223-np21-rf0 (query)                         639.01       333.09       972.10       0.1315          1.3171            1.3127        27.61
IVF-TQ-b4-nl223-np11-rf10 (query)                        639.01       490.18     1_129.19       0.2970          1.0929            1.0979        27.61
IVF-TQ-b4-nl223-np11-rf20 (query)                        639.01       779.22     1_418.23       0.3883          1.0643            1.0493        27.61
IVF-TQ-b4-nl223-np14-rf10 (query)                        639.01       508.27     1_147.28       0.2970          1.0929            1.0979        27.61
IVF-TQ-b4-nl223-np14-rf20 (query)                        639.01       808.95     1_447.96       0.3883          1.0643            1.0493        27.61
IVF-TQ-b4-nl223-np21-rf10 (query)                        639.01       553.17     1_192.18       0.2970          1.0929            1.0979        27.61
IVF-TQ-b4-nl223-np21-rf20 (query)                        639.01       861.41     1_500.42       0.3883          1.0643            1.0493        27.61
IVF-TQ-b4-nl223 (self)                                   639.01     1_589.44     2_228.45       0.3882          1.0646            1.0495        27.61
IVF-TQ-b4-nl316-np15-rf0 (query)                         663.94       291.46       955.39       0.1315          1.3171            1.3127        28.19
IVF-TQ-b4-nl316-np17-rf0 (query)                         663.94       303.34       967.28       0.1315          1.3171            1.3127        28.19
IVF-TQ-b4-nl316-np25-rf0 (query)                         663.94       335.33       999.27       0.1315          1.3171            1.3127        28.19
IVF-TQ-b4-nl316-np15-rf10 (query)                        663.94       507.92     1_171.85       0.2970          1.0929            1.0979        28.19
IVF-TQ-b4-nl316-np15-rf20 (query)                        663.94       777.54     1_441.48       0.3883          1.0643            1.0493        28.19
IVF-TQ-b4-nl316-np17-rf10 (query)                        663.94       512.06     1_176.00       0.2970          1.0929            1.0979        28.19
IVF-TQ-b4-nl316-np17-rf20 (query)                        663.94       796.09     1_460.03       0.3883          1.0643            1.0493        28.19
IVF-TQ-b4-nl316-np25-rf10 (query)                        663.94       549.39     1_213.33       0.2970          1.0929            1.0979        28.19
IVF-TQ-b4-nl316-np25-rf20 (query)                        663.94       851.48     1_515.42       0.3883          1.0643            1.0493        28.19
IVF-TQ-b4-nl316 (self)                                   663.94     1_620.17     2_284.11       0.3882          1.0646            1.0495        28.19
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
Benchmark: 50k samples, 768D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.22     1_935.06     2_034.29       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.22     6_439.42     6_538.64       1.0000          1.0000            1.0000       146.48
ExhaustiveTQ-b2-rf0 (query)                              596.06       941.63     1_537.69       0.1292          1.2710            1.2627        21.33
ExhaustiveTQ-b2-rf5 (query)                              596.06     1_032.87     1_628.93       0.2468          1.1062            1.1333        21.33
ExhaustiveTQ-b2-rf10 (query)                             596.06     1_178.44     1_774.50       0.3000          1.0773            1.0631        21.33
ExhaustiveTQ-b2-rf20 (query)                             596.06     1_569.17     2_165.23       0.3956          1.0509            1.0334        21.33
ExhaustiveTQ-b2 (self)                                   596.06     5_157.85     5_753.91       0.3973          1.0507            1.0331        21.33
ExhaustiveTQ-b4-rf0 (query)                              740.54     1_743.38     2_483.92       0.1340          1.2532            1.2592        39.64
ExhaustiveTQ-b4-rf5 (query)                              740.54     1_834.24     2_574.78       0.2400          1.1136            1.1402        39.64
ExhaustiveTQ-b4-rf10 (query)                             740.54     1_998.96     2_739.50       0.2870          1.0888            1.1143        39.64
ExhaustiveTQ-b4-rf20 (query)                             740.54     2_357.16     3_097.70       0.3752          1.0657            1.0806        39.64
ExhaustiveTQ-b4 (self)                                   740.54     7_819.74     8_560.28       0.3767          1.0654            1.0640        39.64
IVF-TQ-b2-nl158-np7-rf0 (query)                        1_177.31       289.84     1_467.15       0.1292          1.2710            1.2627        22.42
IVF-TQ-b2-nl158-np12-rf0 (query)                       1_177.31       318.50     1_495.81       0.1292          1.2710            1.2627        22.42
IVF-TQ-b2-nl158-np17-rf0 (query)                       1_177.31       336.23     1_513.54       0.1292          1.2710            1.2627        22.42
IVF-TQ-b2-nl158-np7-rf10 (query)                       1_177.31       527.50     1_704.81       0.3000          1.0773            1.0631        22.42
IVF-TQ-b2-nl158-np7-rf20 (query)                       1_177.31       875.20     2_052.51       0.3956          1.0509            1.0334        22.42
IVF-TQ-b2-nl158-np12-rf10 (query)                      1_177.31       561.18     1_738.49       0.3000          1.0773            1.0631        22.42
IVF-TQ-b2-nl158-np12-rf20 (query)                      1_177.31       916.76     2_094.07       0.3956          1.0509            1.0334        22.42
IVF-TQ-b2-nl158-np17-rf10 (query)                      1_177.31       583.48     1_760.79       0.3000          1.0773            1.0631        22.42
IVF-TQ-b2-nl158-np17-rf20 (query)                      1_177.31       956.23     2_133.54       0.3956          1.0509            1.0334        22.42
IVF-TQ-b2-nl158 (self)                                 1_177.31     1_772.00     2_949.31       0.3973          1.0507            1.0331        22.42
IVF-TQ-b2-nl223-np11-rf0 (query)                         813.24       301.40     1_114.64       0.1292          1.2710            1.2627        22.78
IVF-TQ-b2-nl223-np14-rf0 (query)                         813.24       315.71     1_128.95       0.1292          1.2710            1.2627        22.78
IVF-TQ-b2-nl223-np21-rf0 (query)                         813.24       338.94     1_152.18       0.1292          1.2710            1.2627        22.78
IVF-TQ-b2-nl223-np11-rf10 (query)                        813.24       524.55     1_337.79       0.3000          1.0773            1.0631        22.78
IVF-TQ-b2-nl223-np11-rf20 (query)                        813.24       835.66     1_648.90       0.3956          1.0509            1.0334        22.78
IVF-TQ-b2-nl223-np14-rf10 (query)                        813.24       545.63     1_358.87       0.3000          1.0773            1.0631        22.78
IVF-TQ-b2-nl223-np14-rf20 (query)                        813.24       866.18     1_679.42       0.3956          1.0509            1.0334        22.78
IVF-TQ-b2-nl223-np21-rf10 (query)                        813.24       576.07     1_389.31       0.3000          1.0773            1.0631        22.78
IVF-TQ-b2-nl223-np21-rf20 (query)                        813.24       914.80     1_728.04       0.3956          1.0509            1.0334        22.78
IVF-TQ-b2-nl223 (self)                                   813.24     1_771.20     2_584.44       0.3973          1.0507            1.0331        22.78
IVF-TQ-b2-nl316-np15-rf0 (query)                         878.94       317.38     1_196.32       0.1292          1.2710            1.2627        23.39
IVF-TQ-b2-nl316-np17-rf0 (query)                         878.94       323.29     1_202.23       0.1292          1.2710            1.2627        23.39
IVF-TQ-b2-nl316-np25-rf0 (query)                         878.94       350.97     1_229.91       0.1292          1.2710            1.2627        23.39
IVF-TQ-b2-nl316-np15-rf10 (query)                        878.94       534.34     1_413.29       0.3000          1.0773            1.0631        23.39
IVF-TQ-b2-nl316-np15-rf20 (query)                        878.94       817.35     1_696.29       0.3956          1.0509            1.0334        23.39
IVF-TQ-b2-nl316-np17-rf10 (query)                        878.94       543.07     1_422.02       0.3000          1.0773            1.0631        23.39
IVF-TQ-b2-nl316-np17-rf20 (query)                        878.94       849.17     1_728.11       0.3956          1.0509            1.0334        23.39
IVF-TQ-b2-nl316-np25-rf10 (query)                        878.94       575.14     1_454.08       0.3000          1.0773            1.0631        23.39
IVF-TQ-b2-nl316-np25-rf20 (query)                        878.94       876.00     1_754.94       0.3956          1.0509            1.0334        23.39
IVF-TQ-b2-nl316 (self)                                   878.94     1_825.23     2_704.17       0.3973          1.0507            1.0331        23.39
IVF-TQ-b4-nl158-np7-rf0 (query)                        1_298.51       405.45     1_703.96       0.1340          1.2532            1.2592        41.17
IVF-TQ-b4-nl158-np12-rf0 (query)                       1_298.51       459.18     1_757.69       0.1340          1.2532            1.2592        41.17
IVF-TQ-b4-nl158-np17-rf0 (query)                       1_298.51       498.33     1_796.84       0.1340          1.2532            1.2592        41.17
IVF-TQ-b4-nl158-np7-rf10 (query)                       1_298.51       664.76     1_963.27       0.2870          1.0888            1.1143        41.17
IVF-TQ-b4-nl158-np7-rf20 (query)                       1_298.51     1_012.02     2_310.53       0.3752          1.0657            1.0806        41.17
IVF-TQ-b4-nl158-np12-rf10 (query)                      1_298.51       728.85     2_027.36       0.2870          1.0888            1.1143        41.17
IVF-TQ-b4-nl158-np12-rf20 (query)                      1_298.51     1_085.20     2_383.70       0.3752          1.0657            1.0807        41.17
IVF-TQ-b4-nl158-np17-rf10 (query)                      1_298.51       761.32     2_059.83       0.2870          1.0888            1.1143        41.17
IVF-TQ-b4-nl158-np17-rf20 (query)                      1_298.51     1_145.86     2_444.37       0.3752          1.0657            1.0807        41.17
IVF-TQ-b4-nl158 (self)                                 1_298.51     2_085.70     3_384.21       0.3767          1.0654            1.0640        41.17
IVF-TQ-b4-nl223-np11-rf0 (query)                         982.33       432.52     1_414.85       0.1340          1.2532            1.2592        41.69
IVF-TQ-b4-nl223-np14-rf0 (query)                         982.33       472.56     1_454.89       0.1340          1.2532            1.2592        41.69
IVF-TQ-b4-nl223-np21-rf0 (query)                         982.33       511.63     1_493.97       0.1340          1.2532            1.2592        41.69
IVF-TQ-b4-nl223-np11-rf10 (query)                        982.33       665.80     1_648.13       0.2870          1.0888            1.1143        41.69
IVF-TQ-b4-nl223-np11-rf20 (query)                        982.33       986.45     1_968.79       0.3752          1.0657            1.0807        41.69
IVF-TQ-b4-nl223-np14-rf10 (query)                        982.33       695.49     1_677.82       0.2870          1.0888            1.1143        41.69
IVF-TQ-b4-nl223-np14-rf20 (query)                        982.33     1_025.97     2_008.31       0.3752          1.0657            1.0807        41.69
IVF-TQ-b4-nl223-np21-rf10 (query)                        982.33       750.01     1_732.34       0.2870          1.0888            1.1143        41.69
IVF-TQ-b4-nl223-np21-rf20 (query)                        982.33     1_089.91     2_072.25       0.3752          1.0657            1.0807        41.69
IVF-TQ-b4-nl223 (self)                                   982.33     2_143.19     3_125.52       0.3767          1.0654            1.0640        41.69
IVF-TQ-b4-nl316-np15-rf0 (query)                       1_052.53       454.05     1_506.58       0.1340          1.2532            1.2592        42.65
IVF-TQ-b4-nl316-np17-rf0 (query)                       1_052.53       472.60     1_525.12       0.1340          1.2532            1.2592        42.65
IVF-TQ-b4-nl316-np25-rf0 (query)                       1_052.53       527.65     1_580.18       0.1340          1.2532            1.2592        42.65
IVF-TQ-b4-nl316-np15-rf10 (query)                      1_052.53       689.32     1_741.85       0.2870          1.0888            1.1143        42.65
IVF-TQ-b4-nl316-np15-rf20 (query)                      1_052.53     1_055.66     2_108.18       0.3752          1.0657            1.0806        42.65
IVF-TQ-b4-nl316-np17-rf10 (query)                      1_052.53       697.08     1_749.60       0.2870          1.0888            1.1143        42.65
IVF-TQ-b4-nl316-np17-rf20 (query)                      1_052.53     1_006.05     2_058.58       0.3752          1.0657            1.0806        42.65
IVF-TQ-b4-nl316-np25-rf10 (query)                      1_052.53       751.89     1_804.41       0.2870          1.0888            1.1143        42.65
IVF-TQ-b4-nl316-np25-rf20 (query)                      1_052.53     1_069.84     2_122.36       0.3752          1.0657            1.0807        42.65
IVF-TQ-b4-nl316 (self)                                 1_052.53     2_190.65     3_243.17       0.3767          1.0654            1.0641        42.65
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.29       726.81       759.10       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.29     2_386.92     2_419.21       1.0000          1.0000            1.0000        48.83
ExhaustiveTQ-b2-rf0 (query)                              141.09       365.45       506.54       0.0755          2.3282            1.9295         7.12
ExhaustiveTQ-b2-rf5 (query)                              141.09       447.06       588.15       0.2072          1.3307            1.3578         7.12
ExhaustiveTQ-b2-rf10 (query)                             141.09       566.84       707.93       0.2886          1.2207            1.2321         7.12
ExhaustiveTQ-b2-rf20 (query)                             141.09       932.41     1_073.50       0.4151          1.1328            1.1147         7.12
ExhaustiveTQ-b2 (self)                                   141.09     3_071.52     3_212.62       0.4136          1.1619            1.1367         7.12
ExhaustiveTQ-b4-rf0 (query)                              224.35       583.90       808.25       0.1023          1.7129            1.7532        13.22
ExhaustiveTQ-b4-rf5 (query)                              224.35       662.02       886.37       0.2385          1.2770            1.2999        13.22
ExhaustiveTQ-b4-rf10 (query)                             224.35       790.34     1_014.69       0.3201          1.1873            1.1952        13.22
ExhaustiveTQ-b4-rf20 (query)                             224.35     1_149.24     1_373.59       0.4480          1.1142            1.1029        13.22
ExhaustiveTQ-b4 (self)                                   224.35     3_790.19     4_014.53       0.4462          1.1397            1.1285        13.22
IVF-TQ-b2-nl158-np7-rf0 (query)                          373.95       100.84       474.79       0.0756          2.3281            1.9295         7.61
IVF-TQ-b2-nl158-np12-rf0 (query)                         373.95       114.41       488.36       0.0755          2.3282            1.9295         7.61
IVF-TQ-b2-nl158-np17-rf0 (query)                         373.95       137.20       511.15       0.0755          2.3282            1.9295         7.61
IVF-TQ-b2-nl158-np7-rf10 (query)                         373.95       300.64       674.59       0.2886          1.2207            1.2321         7.61
IVF-TQ-b2-nl158-np7-rf20 (query)                         373.95       559.18       933.13       0.4151          1.1328            1.1147         7.61
IVF-TQ-b2-nl158-np12-rf10 (query)                        373.95       302.09       676.04       0.2886          1.2207            1.2321         7.61
IVF-TQ-b2-nl158-np12-rf20 (query)                        373.95       593.79       967.74       0.4151          1.1328            1.1147         7.61
IVF-TQ-b2-nl158-np17-rf10 (query)                        373.95       352.22       726.17       0.2886          1.2207            1.2321         7.61
IVF-TQ-b2-nl158-np17-rf20 (query)                        373.95       656.78     1_030.73       0.4151          1.1328            1.1147         7.61
IVF-TQ-b2-nl158 (self)                                   373.95     1_050.59     1_424.54       0.4136          1.1619            1.1367         7.61
IVF-TQ-b2-nl223-np11-rf0 (query)                         243.22       106.18       349.39       0.0756          2.3281            1.9295         7.74
IVF-TQ-b2-nl223-np14-rf0 (query)                         243.22       111.96       355.18       0.0755          2.3282            1.9295         7.74
IVF-TQ-b2-nl223-np21-rf0 (query)                         243.22       136.85       380.06       0.0755          2.3282            1.9295         7.74
IVF-TQ-b2-nl223-np11-rf10 (query)                        243.22       267.04       510.25       0.2886          1.2207            1.2321         7.74
IVF-TQ-b2-nl223-np11-rf20 (query)                        243.22       513.39       756.60       0.4151          1.1328            1.1147         7.74
IVF-TQ-b2-nl223-np14-rf10 (query)                        243.22       275.42       518.64       0.2886          1.2207            1.2321         7.74
IVF-TQ-b2-nl223-np14-rf20 (query)                        243.22       529.57       772.78       0.4151          1.1328            1.1147         7.74
IVF-TQ-b2-nl223-np21-rf10 (query)                        243.22       314.47       557.69       0.2886          1.2207            1.2321         7.74
IVF-TQ-b2-nl223-np21-rf20 (query)                        243.22       588.95       832.16       0.4151          1.1328            1.1147         7.74
IVF-TQ-b2-nl223 (self)                                   243.22     1_041.66     1_284.88       0.4136          1.1619            1.1367         7.74
IVF-TQ-b2-nl316-np15-rf0 (query)                         264.90       111.07       375.97       0.0756          2.3281            1.9295         7.92
IVF-TQ-b2-nl316-np17-rf0 (query)                         264.90       117.99       382.89       0.0755          2.3282            1.9295         7.92
IVF-TQ-b2-nl316-np25-rf0 (query)                         264.90       134.62       399.53       0.0755          2.3282            1.9295         7.92
IVF-TQ-b2-nl316-np15-rf10 (query)                        264.90       275.51       540.41       0.2886          1.2207            1.2321         7.92
IVF-TQ-b2-nl316-np15-rf20 (query)                        264.90       507.61       772.51       0.4151          1.1328            1.1147         7.92
IVF-TQ-b2-nl316-np17-rf10 (query)                        264.90       277.10       542.00       0.2886          1.2207            1.2321         7.92
IVF-TQ-b2-nl316-np17-rf20 (query)                        264.90       514.37       779.27       0.4151          1.1328            1.1147         7.92
IVF-TQ-b2-nl316-np25-rf10 (query)                        264.90       300.52       565.42       0.2886          1.2207            1.2322         7.92
IVF-TQ-b2-nl316-np25-rf20 (query)                        264.90       553.94       818.84       0.4151          1.1328            1.1147         7.92
IVF-TQ-b2-nl316 (self)                                   264.90     1_020.13     1_285.03       0.4136          1.1619            1.1367         7.92
IVF-TQ-b4-nl158-np7-rf0 (query)                          461.73       138.28       600.00       0.1023          1.7129            1.7532        13.86
IVF-TQ-b4-nl158-np12-rf0 (query)                         461.73       163.22       624.95       0.1023          1.7129            1.7532        13.86
IVF-TQ-b4-nl158-np17-rf0 (query)                         461.73       198.11       659.83       0.1023          1.7129            1.7532        13.86
IVF-TQ-b4-nl158-np7-rf10 (query)                         461.73       326.97       788.69       0.3201          1.1873            1.1952        13.86
IVF-TQ-b4-nl158-np7-rf20 (query)                         461.73       603.69     1_065.42       0.4480          1.1142            1.1029        13.86
IVF-TQ-b4-nl158-np12-rf10 (query)                        461.73       356.93       818.66       0.3201          1.1873            1.1952        13.86
IVF-TQ-b4-nl158-np12-rf20 (query)                        461.73       659.34     1_121.07       0.4480          1.1142            1.1029        13.86
IVF-TQ-b4-nl158-np17-rf10 (query)                        461.73       429.92       891.64       0.3201          1.1873            1.1952        13.86
IVF-TQ-b4-nl158-np17-rf20 (query)                        461.73       748.79     1_210.52       0.4480          1.1142            1.1029        13.86
IVF-TQ-b4-nl158 (self)                                   461.73     1_070.27     1_532.00       0.4462          1.1397            1.1285        13.86
IVF-TQ-b4-nl223-np11-rf0 (query)                         334.20       146.57       480.77       0.1023          1.7129            1.7532        14.05
IVF-TQ-b4-nl223-np14-rf0 (query)                         334.20       155.87       490.06       0.1023          1.7129            1.7532        14.05
IVF-TQ-b4-nl223-np21-rf0 (query)                         334.20       200.90       535.09       0.1023          1.7129            1.7532        14.05
IVF-TQ-b4-nl223-np11-rf10 (query)                        334.20       319.68       653.88       0.3201          1.1873            1.1952        14.05
IVF-TQ-b4-nl223-np11-rf20 (query)                        334.20       575.40       909.59       0.4480          1.1142            1.1029        14.05
IVF-TQ-b4-nl223-np14-rf10 (query)                        334.20       328.45       662.64       0.3201          1.1873            1.1952        14.05
IVF-TQ-b4-nl223-np14-rf20 (query)                        334.20       588.64       922.84       0.4480          1.1142            1.1029        14.05
IVF-TQ-b4-nl223-np21-rf10 (query)                        334.20       388.10       722.30       0.3201          1.1873            1.1952        14.05
IVF-TQ-b4-nl223-np21-rf20 (query)                        334.20       662.76       996.96       0.4480          1.1142            1.1029        14.05
IVF-TQ-b4-nl223 (self)                                   334.20     1_071.32     1_405.52       0.4462          1.1397            1.1285        14.05
IVF-TQ-b4-nl316-np15-rf0 (query)                         351.57       152.68       504.25       0.1023          1.7129            1.7532        14.32
IVF-TQ-b4-nl316-np17-rf0 (query)                         351.57       158.16       509.73       0.1023          1.7129            1.7532        14.32
IVF-TQ-b4-nl316-np25-rf0 (query)                         351.57       188.82       540.38       0.1023          1.7129            1.7532        14.32
IVF-TQ-b4-nl316-np15-rf10 (query)                        351.57       318.84       670.41       0.3201          1.1873            1.1952        14.32
IVF-TQ-b4-nl316-np15-rf20 (query)                        351.57       557.64       909.20       0.4480          1.1142            1.1029        14.32
IVF-TQ-b4-nl316-np17-rf10 (query)                        351.57       324.89       676.46       0.3201          1.1873            1.1952        14.32
IVF-TQ-b4-nl316-np17-rf20 (query)                        351.57       570.10       921.67       0.4480          1.1142            1.1029        14.32
IVF-TQ-b4-nl316-np25-rf10 (query)                        351.57       373.95       725.52       0.3201          1.1873            1.1952        14.32
IVF-TQ-b4-nl316-np25-rf20 (query)                        351.57       619.11       970.68       0.4480          1.1142            1.1029        14.32
IVF-TQ-b4-nl316 (self)                                   351.57     1_066.27     1_417.83       0.4462          1.1397            1.1286        14.32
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
Benchmark: 50k samples, 512D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.44     1_290.91     1_358.35       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.44     4_423.70     4_491.15       1.0000          1.0000            1.0000        97.66
ExhaustiveTQ-b2-rf0 (query)                              329.63       632.84       962.47       0.0844          1.6537            1.5906        13.97
ExhaustiveTQ-b2-rf5 (query)                              329.63       722.72     1_052.35       0.2173          1.2230            1.2550        13.97
ExhaustiveTQ-b2-rf10 (query)                             329.63       881.99     1_211.62       0.2887          1.1550            1.1707        13.97
ExhaustiveTQ-b2-rf20 (query)                             329.63     1_237.62     1_567.25       0.4020          1.0974            1.0847        13.97
ExhaustiveTQ-b2 (self)                                   329.63     4_055.79     4_385.42       0.4025          1.1135            1.0971        13.97
ExhaustiveTQ-b4-rf0 (query)                              443.41     1_107.39     1_550.80       0.1045          1.5026            1.5346        26.18
ExhaustiveTQ-b4-rf5 (query)                              443.41     1_210.61     1_654.02       0.2294          1.2109            1.2410        26.18
ExhaustiveTQ-b4-rf10 (query)                             443.41     1_356.50     1_799.92       0.2943          1.1499            1.1675        26.18
ExhaustiveTQ-b4-rf20 (query)                             443.41     1_725.83     2_169.24       0.4029          1.0975            1.0930        26.18
ExhaustiveTQ-b4 (self)                                   443.41     5_671.10     6_114.52       0.4037          1.1130            1.1087        26.18
IVF-TQ-b2-nl158-np7-rf0 (query)                          736.19       186.43       922.61       0.0844          1.6537            1.5906        14.77
IVF-TQ-b2-nl158-np12-rf0 (query)                         736.19       213.95       950.14       0.0844          1.6537            1.5906        14.77
IVF-TQ-b2-nl158-np17-rf0 (query)                         736.19       227.17       963.36       0.0844          1.6537            1.5906        14.77
IVF-TQ-b2-nl158-np7-rf10 (query)                         736.19       391.05     1_127.24       0.2887          1.1550            1.1707        14.77
IVF-TQ-b2-nl158-np7-rf20 (query)                         736.19       703.32     1_439.51       0.4020          1.0974            1.0847        14.77
IVF-TQ-b2-nl158-np12-rf10 (query)                        736.19       418.05     1_154.24       0.2887          1.1550            1.1707        14.77
IVF-TQ-b2-nl158-np12-rf20 (query)                        736.19       748.19     1_484.38       0.4020          1.0974            1.0847        14.77
IVF-TQ-b2-nl158-np17-rf10 (query)                        736.19       442.88     1_179.07       0.2887          1.1550            1.1707        14.77
IVF-TQ-b2-nl158-np17-rf20 (query)                        736.19       793.85     1_530.04       0.4020          1.0974            1.0847        14.77
IVF-TQ-b2-nl158 (self)                                   736.19     1_458.42     2_194.60       0.4025          1.1135            1.0972        14.77
IVF-TQ-b2-nl223-np11-rf0 (query)                         495.38       193.96       689.34       0.0844          1.6537            1.5906        14.99
IVF-TQ-b2-nl223-np14-rf0 (query)                         495.38       203.42       698.80       0.0844          1.6537            1.5906        14.99
IVF-TQ-b2-nl223-np21-rf0 (query)                         495.38       226.66       722.04       0.0844          1.6537            1.5906        14.99
IVF-TQ-b2-nl223-np11-rf10 (query)                        495.38       404.85       900.22       0.2887          1.1550            1.1707        14.99
IVF-TQ-b2-nl223-np11-rf20 (query)                        495.38       694.55     1_189.93       0.4020          1.0974            1.0847        14.99
IVF-TQ-b2-nl223-np14-rf10 (query)                        495.38       408.47       903.85       0.2887          1.1550            1.1707        14.99
IVF-TQ-b2-nl223-np14-rf20 (query)                        495.38       708.72     1_204.10       0.4020          1.0974            1.0847        14.99
IVF-TQ-b2-nl223-np21-rf10 (query)                        495.38       439.12       934.50       0.2887          1.1550            1.1707        14.99
IVF-TQ-b2-nl223-np21-rf20 (query)                        495.38       756.38     1_251.76       0.4020          1.0974            1.0847        14.99
IVF-TQ-b2-nl223 (self)                                   495.38     1_400.61     1_895.99       0.4025          1.1135            1.0971        14.99
IVF-TQ-b2-nl316-np15-rf0 (query)                         541.54       202.49       744.03       0.0844          1.6537            1.5906        15.33
IVF-TQ-b2-nl316-np17-rf0 (query)                         541.54       209.46       750.99       0.0844          1.6537            1.5906        15.33
IVF-TQ-b2-nl316-np25-rf0 (query)                         541.54       230.49       772.03       0.0844          1.6537            1.5905        15.33
IVF-TQ-b2-nl316-np15-rf10 (query)                        541.54       400.47       942.00       0.2887          1.1550            1.1707        15.33
IVF-TQ-b2-nl316-np15-rf20 (query)                        541.54       664.47     1_206.01       0.4020          1.0974            1.0847        15.33
IVF-TQ-b2-nl316-np17-rf10 (query)                        541.54       399.59       941.12       0.2887          1.1550            1.1707        15.33
IVF-TQ-b2-nl316-np17-rf20 (query)                        541.54       662.70     1_204.24       0.4020          1.0974            1.0847        15.33
IVF-TQ-b2-nl316-np25-rf10 (query)                        541.54       430.68       972.22       0.2887          1.1550            1.1707        15.33
IVF-TQ-b2-nl316-np25-rf20 (query)                        541.54       704.37     1_245.90       0.4020          1.0974            1.0847        15.33
IVF-TQ-b2-nl316 (self)                                   541.54     1_376.18     1_917.72       0.4025          1.1135            1.0971        15.33
IVF-TQ-b4-nl158-np7-rf0 (query)                          849.18       255.34     1_104.52       0.1045          1.5026            1.5346        27.28
IVF-TQ-b4-nl158-np12-rf0 (query)                         849.18       297.85     1_147.03       0.1045          1.5026            1.5346        27.28
IVF-TQ-b4-nl158-np17-rf0 (query)                         849.18       329.59     1_178.77       0.1045          1.5026            1.5346        27.28
IVF-TQ-b4-nl158-np7-rf10 (query)                         849.18       477.25     1_326.43       0.2943          1.1499            1.1675        27.28
IVF-TQ-b4-nl158-np7-rf20 (query)                         849.18       797.65     1_646.82       0.4029          1.0975            1.0930        27.28
IVF-TQ-b4-nl158-np12-rf10 (query)                        849.18       520.96     1_370.14       0.2943          1.1499            1.1675        27.28
IVF-TQ-b4-nl158-np12-rf20 (query)                        849.18       855.98     1_705.15       0.4029          1.0975            1.0930        27.28
IVF-TQ-b4-nl158-np17-rf10 (query)                        849.18       570.69     1_419.86       0.2943          1.1499            1.1675        27.28
IVF-TQ-b4-nl158-np17-rf20 (query)                        849.18       913.77     1_762.95       0.4029          1.0975            1.0930        27.28
IVF-TQ-b4-nl158 (self)                                   849.18     1_564.96     2_414.13       0.4037          1.1130            1.1087        27.28
IVF-TQ-b4-nl223-np11-rf0 (query)                         617.34       270.00       887.34       0.1045          1.5027            1.5346        27.58
IVF-TQ-b4-nl223-np14-rf0 (query)                         617.34       289.07       906.40       0.1045          1.5027            1.5346        27.58
IVF-TQ-b4-nl223-np21-rf0 (query)                         617.34       329.61       946.95       0.1045          1.5026            1.5346        27.58
IVF-TQ-b4-nl223-np11-rf10 (query)                        617.34       500.12     1_117.46       0.2943          1.1499            1.1675        27.58
IVF-TQ-b4-nl223-np11-rf20 (query)                        617.34       791.89     1_409.23       0.4029          1.0975            1.0930        27.58
IVF-TQ-b4-nl223-np14-rf10 (query)                        617.34       513.66     1_131.00       0.2943          1.1499            1.1675        27.58
IVF-TQ-b4-nl223-np14-rf20 (query)                        617.34       816.47     1_433.81       0.4029          1.0975            1.0930        27.58
IVF-TQ-b4-nl223-np21-rf10 (query)                        617.34       551.20     1_168.53       0.2943          1.1499            1.1675        27.58
IVF-TQ-b4-nl223-np21-rf20 (query)                        617.34       879.43     1_496.76       0.4029          1.0975            1.0930        27.58
IVF-TQ-b4-nl223 (self)                                   617.34     1_577.03     2_194.36       0.4037          1.1130            1.1087        27.58
IVF-TQ-b4-nl316-np15-rf0 (query)                         660.26       286.88       947.14       0.1045          1.5026            1.5346        28.09
IVF-TQ-b4-nl316-np17-rf0 (query)                         660.26       301.71       961.98       0.1045          1.5026            1.5346        28.09
IVF-TQ-b4-nl316-np25-rf0 (query)                         660.26       335.64       995.90       0.1045          1.5026            1.5346        28.09
IVF-TQ-b4-nl316-np15-rf10 (query)                        660.26       491.61     1_151.87       0.2943          1.1499            1.1675        28.09
IVF-TQ-b4-nl316-np15-rf20 (query)                        660.26       755.76     1_416.02       0.4029          1.0975            1.0930        28.09
IVF-TQ-b4-nl316-np17-rf10 (query)                        660.26       504.87     1_165.13       0.2943          1.1499            1.1675        28.09
IVF-TQ-b4-nl316-np17-rf20 (query)                        660.26       775.31     1_435.57       0.4029          1.0975            1.0930        28.09
IVF-TQ-b4-nl316-np25-rf10 (query)                        660.26       547.32     1_207.58       0.2943          1.1499            1.1675        28.09
IVF-TQ-b4-nl316-np25-rf20 (query)                        660.26       832.47     1_492.73       0.4029          1.0975            1.0930        28.09
IVF-TQ-b4-nl316 (self)                                   660.26     1_623.84     2_284.10       0.4037          1.1130            1.1087        28.09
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
Benchmark: 50k samples, 768D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.49     1_870.98     1_970.47       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.49     6_342.52     6_442.00       1.0000          1.0000            1.0000       146.48
ExhaustiveTQ-b2-rf0 (query)                              594.88       937.87     1_532.76       0.0841          1.5107            1.4226        21.33
ExhaustiveTQ-b2-rf5 (query)                              594.88     1_035.33     1_630.21       0.2144          1.1739            1.2057        21.33
ExhaustiveTQ-b2-rf10 (query)                             594.88     1_249.27     1_844.16       0.2771          1.1266            1.1512        21.33
ExhaustiveTQ-b2-rf20 (query)                             594.88     1_585.51     2_180.40       0.3769          1.0843            1.0725        21.33
ExhaustiveTQ-b2 (self)                                   594.88     5_196.35     5_791.23       0.3767          1.0935            1.0803        21.33
ExhaustiveTQ-b4-rf0 (query)                              732.61     1_760.25     2_492.86       0.0985          1.4232            1.4110        39.64
ExhaustiveTQ-b4-rf5 (query)                              732.61     1_855.25     2_587.87       0.2167          1.1746            1.2047        39.64
ExhaustiveTQ-b4-rf10 (query)                             732.61     1_977.80     2_710.41       0.2692          1.1311            1.1558        39.64
ExhaustiveTQ-b4-rf20 (query)                             732.61     2_424.07     3_156.68       0.3604          1.0923            1.1071        39.64
ExhaustiveTQ-b4 (self)                                   732.61     7_781.24     8_513.85       0.3608          1.1024            1.1182        39.64
IVF-TQ-b2-nl158-np7-rf0 (query)                        1_183.88       283.64     1_467.52       0.0841          1.5106            1.4226        22.43
IVF-TQ-b2-nl158-np12-rf0 (query)                       1_183.88       311.33     1_495.21       0.0841          1.5107            1.4226        22.43
IVF-TQ-b2-nl158-np17-rf0 (query)                       1_183.88       337.60     1_521.49       0.0841          1.5107            1.4226        22.43
IVF-TQ-b2-nl158-np7-rf10 (query)                       1_183.88       510.95     1_694.83       0.2771          1.1266            1.1512        22.43
IVF-TQ-b2-nl158-np7-rf20 (query)                       1_183.88       851.70     2_035.58       0.3770          1.0843            1.0725        22.43
IVF-TQ-b2-nl158-np12-rf10 (query)                      1_183.88       542.51     1_726.40       0.2771          1.1266            1.1512        22.43
IVF-TQ-b2-nl158-np12-rf20 (query)                      1_183.88       910.40     2_094.28       0.3770          1.0843            1.0725        22.43
IVF-TQ-b2-nl158-np17-rf10 (query)                      1_183.88       569.79     1_753.67       0.2771          1.1267            1.1512        22.43
IVF-TQ-b2-nl158-np17-rf20 (query)                      1_183.88       950.25     2_134.13       0.3770          1.0843            1.0724        22.43
IVF-TQ-b2-nl158 (self)                                 1_183.88     1_827.40     3_011.28       0.3768          1.0935            1.0803        22.43
IVF-TQ-b2-nl223-np11-rf0 (query)                         837.25       295.06     1_132.31       0.0841          1.5107            1.4226        22.78
IVF-TQ-b2-nl223-np14-rf0 (query)                         837.25       309.53     1_146.78       0.0841          1.5107            1.4226        22.78
IVF-TQ-b2-nl223-np21-rf0 (query)                         837.25       340.13     1_177.38       0.0841          1.5107            1.4226        22.78
IVF-TQ-b2-nl223-np11-rf10 (query)                        837.25       532.41     1_369.66       0.2771          1.1266            1.1512        22.78
IVF-TQ-b2-nl223-np11-rf20 (query)                        837.25       858.19     1_695.44       0.3770          1.0843            1.0725        22.78
IVF-TQ-b2-nl223-np14-rf10 (query)                        837.25       540.36     1_377.61       0.2771          1.1266            1.1512        22.78
IVF-TQ-b2-nl223-np14-rf20 (query)                        837.25       876.43     1_713.68       0.3770          1.0843            1.0725        22.78
IVF-TQ-b2-nl223-np21-rf10 (query)                        837.25       584.07     1_421.32       0.2771          1.1266            1.1512        22.78
IVF-TQ-b2-nl223-np21-rf20 (query)                        837.25       939.06     1_776.31       0.3769          1.0843            1.0725        22.78
IVF-TQ-b2-nl223 (self)                                   837.25     1_860.52     2_697.77       0.3767          1.0935            1.0803        22.78
IVF-TQ-b2-nl316-np15-rf0 (query)                         923.06       315.24     1_238.29       0.0841          1.5107            1.4226        23.35
IVF-TQ-b2-nl316-np17-rf0 (query)                         923.06       324.88     1_247.93       0.0841          1.5107            1.4226        23.35
IVF-TQ-b2-nl316-np25-rf0 (query)                         923.06       346.33     1_269.39       0.0841          1.5107            1.4226        23.35
IVF-TQ-b2-nl316-np15-rf10 (query)                        923.06       532.11     1_455.17       0.2771          1.1266            1.1512        23.35
IVF-TQ-b2-nl316-np15-rf20 (query)                        923.06       842.00     1_765.06       0.3770          1.0843            1.0724        23.35
IVF-TQ-b2-nl316-np17-rf10 (query)                        923.06       537.65     1_460.71       0.2771          1.1266            1.1512        23.35
IVF-TQ-b2-nl316-np17-rf20 (query)                        923.06       843.85     1_766.90       0.3770          1.0843            1.0724        23.35
IVF-TQ-b2-nl316-np25-rf10 (query)                        923.06       566.19     1_489.24       0.2771          1.1266            1.1512        23.35
IVF-TQ-b2-nl316-np25-rf20 (query)                        923.06       888.26     1_811.31       0.3770          1.0843            1.0725        23.35
IVF-TQ-b2-nl316 (self)                                   923.06     1_910.23     2_833.28       0.3767          1.0935            1.0803        23.35
IVF-TQ-b4-nl158-np7-rf0 (query)                        1_328.21       396.33     1_724.53       0.0985          1.4232            1.4110        41.20
IVF-TQ-b4-nl158-np12-rf0 (query)                       1_328.21       445.99     1_774.20       0.0985          1.4232            1.4110        41.20
IVF-TQ-b4-nl158-np17-rf0 (query)                       1_328.21       499.16     1_827.36       0.0985          1.4232            1.4110        41.20
IVF-TQ-b4-nl158-np7-rf10 (query)                       1_328.21       647.43     1_975.64       0.2692          1.1311            1.1558        41.20
IVF-TQ-b4-nl158-np7-rf20 (query)                       1_328.21       997.82     2_326.03       0.3604          1.0923            1.1071        41.20
IVF-TQ-b4-nl158-np12-rf10 (query)                      1_328.21       698.83     2_027.04       0.2692          1.1311            1.1558        41.20
IVF-TQ-b4-nl158-np12-rf20 (query)                      1_328.21     1_099.71     2_427.92       0.3604          1.0923            1.1071        41.20
IVF-TQ-b4-nl158-np17-rf10 (query)                      1_328.21       759.40     2_087.61       0.2692          1.1311            1.1558        41.20
IVF-TQ-b4-nl158-np17-rf20 (query)                      1_328.21     1_143.74     2_471.95       0.3604          1.0923            1.1071        41.20
IVF-TQ-b4-nl158 (self)                                 1_328.21     2_172.30     3_500.51       0.3608          1.1024            1.1182        41.20
IVF-TQ-b4-nl223-np11-rf0 (query)                         996.72       422.08     1_418.80       0.0985          1.4232            1.4110        41.69
IVF-TQ-b4-nl223-np14-rf0 (query)                         996.72       449.10     1_445.82       0.0985          1.4232            1.4110        41.69
IVF-TQ-b4-nl223-np21-rf0 (query)                         996.72       508.89     1_505.61       0.0985          1.4232            1.4110        41.69
IVF-TQ-b4-nl223-np11-rf10 (query)                        996.72       672.41     1_669.13       0.2692          1.1311            1.1558        41.69
IVF-TQ-b4-nl223-np11-rf20 (query)                        996.72     1_004.51     2_001.23       0.3604          1.0923            1.1071        41.69
IVF-TQ-b4-nl223-np14-rf10 (query)                        996.72       702.11     1_698.83       0.2692          1.1311            1.1558        41.69
IVF-TQ-b4-nl223-np14-rf20 (query)                        996.72     1_053.11     2_049.83       0.3604          1.0923            1.1071        41.69
IVF-TQ-b4-nl223-np21-rf10 (query)                        996.72       758.89     1_755.61       0.2692          1.1311            1.1558        41.69
IVF-TQ-b4-nl223-np21-rf20 (query)                        996.72     1_120.41     2_117.14       0.3604          1.0923            1.1071        41.69
IVF-TQ-b4-nl223 (self)                                   996.72     2_221.48     3_218.21       0.3608          1.1024            1.1182        41.69
IVF-TQ-b4-nl316-np15-rf0 (query)                       1_061.65       457.90     1_519.55       0.0985          1.4232            1.4110        42.56
IVF-TQ-b4-nl316-np17-rf0 (query)                       1_061.65       471.16     1_532.81       0.0985          1.4232            1.4110        42.56
IVF-TQ-b4-nl316-np25-rf0 (query)                       1_061.65       519.28     1_580.93       0.0985          1.4232            1.4110        42.56
IVF-TQ-b4-nl316-np15-rf10 (query)                      1_061.65       670.12     1_731.77       0.2692          1.1311            1.1558        42.56
IVF-TQ-b4-nl316-np15-rf20 (query)                      1_061.65       987.08     2_048.73       0.3604          1.0923            1.1071        42.56
IVF-TQ-b4-nl316-np17-rf10 (query)                      1_061.65       682.65     1_744.30       0.2692          1.1311            1.1558        42.56
IVF-TQ-b4-nl316-np17-rf20 (query)                      1_061.65       991.28     2_052.93       0.3604          1.0923            1.1071        42.56
IVF-TQ-b4-nl316-np25-rf10 (query)                      1_061.65       741.46     1_803.10       0.2692          1.1311            1.1558        42.56
IVF-TQ-b4-nl316-np25-rf20 (query)                      1_061.65     1_064.10     2_125.75       0.3604          1.0923            1.1071        42.56
IVF-TQ-b4-nl316 (self)                                 1_061.65     2_276.50     3_338.15       0.3608          1.1024            1.1182        42.56
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings data

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.23       724.45       756.68       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.23     2_449.28     2_481.50       1.0000          1.0000            1.0000        48.83
ExhaustiveTQ-b2-rf0 (query)                              140.55       366.37       506.93       0.7918          1.0898            1.0632         7.12
ExhaustiveTQ-b2-rf5 (query)                              140.55       447.14       587.69       0.9995          1.0000            1.0000         7.12
ExhaustiveTQ-b2-rf10 (query)                             140.55       571.75       712.30       1.0000          1.0000            1.0000         7.12
ExhaustiveTQ-b2-rf20 (query)                             140.55       950.39     1_090.94       1.0000          1.0000            1.0000         7.12
ExhaustiveTQ-b2 (self)                                   140.55     3_127.33     3_267.88       1.0000          1.0000            1.0000         7.12
ExhaustiveTQ-b4-rf0 (query)                              224.48       589.17       813.65       0.8727          1.0322            1.0183        13.22
ExhaustiveTQ-b4-rf5 (query)                              224.48       668.75       893.23       1.0000          1.0000            1.0000        13.22
ExhaustiveTQ-b4-rf10 (query)                             224.48       796.63     1_021.11       1.0000          1.0000            1.0000        13.22
ExhaustiveTQ-b4-rf20 (query)                             224.48     1_166.14     1_390.62       1.0000          1.0000            1.0000        13.22
ExhaustiveTQ-b4 (self)                                   224.48     3_827.88     4_052.36       1.0000          1.0000            1.0000        13.22
IVF-TQ-b2-nl158-np7-rf0 (query)                          381.62       119.59       501.21       0.7917          1.0896            1.0634         7.61
IVF-TQ-b2-nl158-np12-rf0 (query)                         381.62       157.60       539.22       0.7918          1.0898            1.0632         7.61
IVF-TQ-b2-nl158-np17-rf0 (query)                         381.62       198.21       579.83       0.7918          1.0898            1.0632         7.61
IVF-TQ-b2-nl158-np7-rf10 (query)                         381.62       307.28       688.90       0.9974          1.0005            1.0000         7.61
IVF-TQ-b2-nl158-np7-rf20 (query)                         381.62       574.46       956.08       0.9974          1.0005            1.0000         7.61
IVF-TQ-b2-nl158-np12-rf10 (query)                        381.62       367.24       748.86       0.9999          1.0000            1.0000         7.61
IVF-TQ-b2-nl158-np12-rf20 (query)                        381.62       671.80     1_053.42       0.9999          1.0000            1.0000         7.61
IVF-TQ-b2-nl158-np17-rf10 (query)                        381.62       414.51       796.14       1.0000          1.0000            1.0000         7.61
IVF-TQ-b2-nl158-np17-rf20 (query)                        381.62       748.55     1_130.17       1.0000          1.0000            1.0000         7.61
IVF-TQ-b2-nl158 (self)                                   381.62     1_119.23     1_500.85       1.0000          1.0000            1.0000         7.61
IVF-TQ-b2-nl223-np11-rf0 (query)                         249.47       129.17       378.64       0.7919          1.0895            1.0632         7.75
IVF-TQ-b2-nl223-np14-rf0 (query)                         249.47       143.36       392.83       0.7919          1.0897            1.0632         7.75
IVF-TQ-b2-nl223-np21-rf0 (query)                         249.47       181.29       430.76       0.7918          1.0898            1.0632         7.75
IVF-TQ-b2-nl223-np11-rf10 (query)                        249.47       308.41       557.88       0.9995          1.0001            1.0000         7.75
IVF-TQ-b2-nl223-np11-rf20 (query)                        249.47       571.13       820.60       0.9995          1.0001            1.0000         7.75
IVF-TQ-b2-nl223-np14-rf10 (query)                        249.47       335.94       585.41       0.9999          1.0000            1.0000         7.75
IVF-TQ-b2-nl223-np14-rf20 (query)                        249.47       616.42       865.89       0.9999          1.0000            1.0000         7.75
IVF-TQ-b2-nl223-np21-rf10 (query)                        249.47       389.12       638.59       1.0000          1.0000            1.0000         7.75
IVF-TQ-b2-nl223-np21-rf20 (query)                        249.47       702.49       951.96       1.0000          1.0000            1.0000         7.75
IVF-TQ-b2-nl223 (self)                                   249.47     1_041.68     1_291.15       1.0000          1.0000            1.0000         7.75
IVF-TQ-b2-nl316-np15-rf0 (query)                         280.65       128.24       408.89       0.7918          1.0898            1.0632         7.93
IVF-TQ-b2-nl316-np17-rf0 (query)                         280.65       136.75       417.40       0.7918          1.0898            1.0632         7.93
IVF-TQ-b2-nl316-np25-rf0 (query)                         280.65       168.20       448.85       0.7918          1.0898            1.0632         7.93
IVF-TQ-b2-nl316-np15-rf10 (query)                        280.65       304.10       584.75       0.9996          1.0001            1.0000         7.93
IVF-TQ-b2-nl316-np15-rf20 (query)                        280.65       562.29       842.95       0.9996          1.0001            1.0000         7.93
IVF-TQ-b2-nl316-np17-rf10 (query)                        280.65       316.74       597.39       0.9999          1.0000            1.0000         7.93
IVF-TQ-b2-nl316-np17-rf20 (query)                        280.65       581.90       862.55       0.9999          1.0000            1.0000         7.93
IVF-TQ-b2-nl316-np25-rf10 (query)                        280.65       362.15       642.80       1.0000          1.0000            1.0000         7.93
IVF-TQ-b2-nl316-np25-rf20 (query)                        280.65       654.44       935.09       1.0000          1.0000            1.0000         7.93
IVF-TQ-b2-nl316 (self)                                   280.65       937.27     1_217.92       1.0000          1.0000            1.0000         7.93
IVF-TQ-b4-nl158-np7-rf0 (query)                          461.43       165.06       626.49       0.8718          1.0327            1.0189        13.86
IVF-TQ-b4-nl158-np12-rf0 (query)                         461.43       243.19       704.62       0.8727          1.0322            1.0184        13.86
IVF-TQ-b4-nl158-np17-rf0 (query)                         461.43       291.65       753.08       0.8727          1.0322            1.0183        13.86
IVF-TQ-b4-nl158-np7-rf10 (query)                         461.43       356.56       817.99       0.9974          1.0005            1.0000        13.86
IVF-TQ-b4-nl158-np7-rf20 (query)                         461.43       633.62     1_095.05       0.9974          1.0005            1.0000        13.86
IVF-TQ-b4-nl158-np12-rf10 (query)                        461.43       440.65       902.08       0.9999          1.0000            1.0000        13.86
IVF-TQ-b4-nl158-np12-rf20 (query)                        461.43       755.77     1_217.20       0.9999          1.0000            1.0000        13.86
IVF-TQ-b4-nl158-np17-rf10 (query)                        461.43       511.70       973.13       1.0000          1.0000            1.0000        13.86
IVF-TQ-b4-nl158-np17-rf20 (query)                        461.43       846.61     1_308.05       1.0000          1.0000            1.0000        13.86
IVF-TQ-b4-nl158 (self)                                   461.43     1_191.81     1_653.24       1.0000          1.0000            1.0000        13.86
IVF-TQ-b4-nl223-np11-rf0 (query)                         415.46       182.85       598.31       0.8727          1.0322            1.0184        14.07
IVF-TQ-b4-nl223-np14-rf0 (query)                         415.46       205.99       621.44       0.8727          1.0322            1.0183        14.07
IVF-TQ-b4-nl223-np21-rf0 (query)                         415.46       292.74       708.19       0.8727          1.0322            1.0183        14.07
IVF-TQ-b4-nl223-np11-rf10 (query)                        415.46       362.68       778.13       0.9995          1.0001            1.0000        14.07
IVF-TQ-b4-nl223-np11-rf20 (query)                        415.46       651.92     1_067.38       0.9995          1.0001            1.0000        14.07
IVF-TQ-b4-nl223-np14-rf10 (query)                        415.46       399.48       814.94       0.9999          1.0000            1.0000        14.07
IVF-TQ-b4-nl223-np14-rf20 (query)                        415.46       679.73     1_095.18       0.9999          1.0000            1.0000        14.07
IVF-TQ-b4-nl223-np21-rf10 (query)                        415.46       491.73       907.19       1.0000          1.0000            1.0000        14.07
IVF-TQ-b4-nl223-np21-rf20 (query)                        415.46       789.14     1_204.60       1.0000          1.0000            1.0000        14.07
IVF-TQ-b4-nl223 (self)                                   415.46     1_083.91     1_499.37       1.0000          1.0000            1.0000        14.07
IVF-TQ-b4-nl316-np15-rf0 (query)                         351.51       178.14       529.66       0.8726          1.0322            1.0184        14.35
IVF-TQ-b4-nl316-np17-rf0 (query)                         351.51       198.61       550.13       0.8727          1.0322            1.0184        14.35
IVF-TQ-b4-nl316-np25-rf0 (query)                         351.51       246.96       598.47       0.8727          1.0322            1.0183        14.35
IVF-TQ-b4-nl316-np15-rf10 (query)                        351.51       356.26       707.77       0.9996          1.0001            1.0000        14.35
IVF-TQ-b4-nl316-np15-rf20 (query)                        351.51       652.84     1_004.35       0.9996          1.0001            1.0000        14.35
IVF-TQ-b4-nl316-np17-rf10 (query)                        351.51       396.32       747.84       0.9999          1.0000            1.0000        14.35
IVF-TQ-b4-nl316-np17-rf20 (query)                        351.51       650.74     1_002.25       0.9999          1.0000            1.0000        14.35
IVF-TQ-b4-nl316-np25-rf10 (query)                        351.51       444.42       795.93       1.0000          1.0000            1.0000        14.35
IVF-TQ-b4-nl316-np25-rf20 (query)                        351.51       738.44     1_089.95       1.0000          1.0000            1.0000        14.35
IVF-TQ-b4-nl316 (self)                                   351.51     1_035.23     1_386.74       1.0000          1.0000            1.0000        14.35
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
Benchmark: 50k samples, 512D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.41     1_319.91     1_387.32       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.41     4_454.13     4_521.54       1.0000          1.0000            1.0000        97.66
ExhaustiveTQ-b2-rf0 (query)                              346.66       635.58       982.23       0.8424          1.0447            1.0331        13.97
ExhaustiveTQ-b2-rf5 (query)                              346.66       730.78     1_077.44       1.0000          1.0000            1.0000        13.97
ExhaustiveTQ-b2-rf10 (query)                             346.66       864.09     1_210.74       1.0000          1.0000            1.0000        13.97
ExhaustiveTQ-b2-rf20 (query)                             346.66     1_263.56     1_610.21       1.0000          1.0000            1.0000        13.97
ExhaustiveTQ-b2 (self)                                   346.66     4_115.37     4_462.03       1.0000          1.0000            1.0000        13.97
ExhaustiveTQ-b4-rf0 (query)                              446.76     1_118.87     1_565.64       0.8985          1.0191            1.0110        26.18
ExhaustiveTQ-b4-rf5 (query)                              446.76     1_219.47     1_666.23       1.0000          1.0000            1.0000        26.18
ExhaustiveTQ-b4-rf10 (query)                             446.76     1_355.49     1_802.25       1.0000          1.0000            1.0000        26.18
ExhaustiveTQ-b4-rf20 (query)                             446.76     1_744.95     2_191.71       1.0000          1.0000            1.0000        26.18
ExhaustiveTQ-b4 (self)                                   446.76     5_711.96     6_158.72       1.0000          1.0000            1.0000        26.18
IVF-TQ-b2-nl158-np7-rf0 (query)                          749.42       214.23       963.65       0.8420          1.0449            1.0333        14.73
IVF-TQ-b2-nl158-np12-rf0 (query)                         749.42       282.04     1_031.47       0.8424          1.0447            1.0331        14.73
IVF-TQ-b2-nl158-np17-rf0 (query)                         749.42       335.14     1_084.57       0.8424          1.0447            1.0331        14.73
IVF-TQ-b2-nl158-np7-rf10 (query)                         749.42       451.75     1_201.17       0.9985          1.0003            1.0000        14.73
IVF-TQ-b2-nl158-np7-rf20 (query)                         749.42       764.57     1_514.00       0.9985          1.0003            1.0000        14.73
IVF-TQ-b2-nl158-np12-rf10 (query)                        749.42       528.62     1_278.04       0.9999          1.0000            1.0000        14.73
IVF-TQ-b2-nl158-np12-rf20 (query)                        749.42       858.28     1_607.70       0.9999          1.0000            1.0000        14.73
IVF-TQ-b2-nl158-np17-rf10 (query)                        749.42       579.50     1_328.92       1.0000          1.0000            1.0000        14.73
IVF-TQ-b2-nl158-np17-rf20 (query)                        749.42       930.47     1_679.89       1.0000          1.0000            1.0000        14.73
IVF-TQ-b2-nl158 (self)                                   749.42     1_483.06     2_232.48       1.0000          1.0000            1.0000        14.73
IVF-TQ-b2-nl223-np11-rf0 (query)                         498.91       228.87       727.78       0.8424          1.0447            1.0331        15.03
IVF-TQ-b2-nl223-np14-rf0 (query)                         498.91       258.11       757.01       0.8424          1.0447            1.0331        15.03
IVF-TQ-b2-nl223-np21-rf0 (query)                         498.91       315.55       814.45       0.8424          1.0447            1.0331        15.03
IVF-TQ-b2-nl223-np11-rf10 (query)                        498.91       438.10       937.00       0.9997          1.0001            1.0000        15.03
IVF-TQ-b2-nl223-np11-rf20 (query)                        498.91       728.63     1_227.53       0.9997          1.0001            1.0000        15.03
IVF-TQ-b2-nl223-np14-rf10 (query)                        498.91       476.93       975.84       0.9999          1.0000            1.0000        15.03
IVF-TQ-b2-nl223-np14-rf20 (query)                        498.91       776.84     1_275.75       0.9999          1.0000            1.0000        15.03
IVF-TQ-b2-nl223-np21-rf10 (query)                        498.91       546.67     1_045.58       1.0000          1.0000            1.0000        15.03
IVF-TQ-b2-nl223-np21-rf20 (query)                        498.91       882.92     1_381.83       1.0000          1.0000            1.0000        15.03
IVF-TQ-b2-nl223 (self)                                   498.91     1_432.67     1_931.58       1.0000          1.0000            1.0000        15.03
IVF-TQ-b2-nl316-np15-rf0 (query)                         539.36       234.38       773.74       0.8424          1.0447            1.0331        15.39
IVF-TQ-b2-nl316-np17-rf0 (query)                         539.36       246.94       786.30       0.8424          1.0447            1.0331        15.39
IVF-TQ-b2-nl316-np25-rf0 (query)                         539.36       300.15       839.50       0.8424          1.0447            1.0331        15.39
IVF-TQ-b2-nl316-np15-rf10 (query)                        539.36       451.43       990.79       0.9999          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np15-rf20 (query)                        539.36       736.77     1_276.13       0.9999          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np17-rf10 (query)                        539.36       457.15       996.51       1.0000          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np17-rf20 (query)                        539.36       755.83     1_295.19       1.0000          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np25-rf10 (query)                        539.36       520.19     1_059.55       1.0000          1.0000            1.0000        15.39
IVF-TQ-b2-nl316-np25-rf20 (query)                        539.36       846.10     1_385.45       1.0000          1.0000            1.0000        15.39
IVF-TQ-b2-nl316 (self)                                   539.36     1_418.41     1_957.77       1.0000          1.0000            1.0000        15.39
IVF-TQ-b4-nl158-np7-rf0 (query)                          853.65       319.76     1_173.41       0.8979          1.0193            1.0113        27.20
IVF-TQ-b4-nl158-np12-rf0 (query)                         853.65       428.23     1_281.88       0.8985          1.0191            1.0110        27.20
IVF-TQ-b4-nl158-np17-rf0 (query)                         853.65       527.44     1_381.08       0.8985          1.0191            1.0110        27.20
IVF-TQ-b4-nl158-np7-rf10 (query)                         853.65       527.81     1_381.45       0.9985          1.0003            1.0000        27.20
IVF-TQ-b4-nl158-np7-rf20 (query)                         853.65       820.19     1_673.84       0.9985          1.0003            1.0000        27.20
IVF-TQ-b4-nl158-np12-rf10 (query)                        853.65       663.22     1_516.86       0.9999          1.0000            1.0000        27.20
IVF-TQ-b4-nl158-np12-rf20 (query)                        853.65     1_003.96     1_857.61       0.9999          1.0000            1.0000        27.20
IVF-TQ-b4-nl158-np17-rf10 (query)                        853.65       825.14     1_678.78       1.0000          1.0000            1.0000        27.20
IVF-TQ-b4-nl158-np17-rf20 (query)                        853.65     1_124.02     1_977.67       1.0000          1.0000            1.0000        27.20
IVF-TQ-b4-nl158 (self)                                   853.65     1_740.01     2_593.66       1.0000          1.0000            1.0000        27.20
IVF-TQ-b4-nl223-np11-rf0 (query)                         615.38       335.24       950.62       0.8984          1.0192            1.0111        27.66
IVF-TQ-b4-nl223-np14-rf0 (query)                         615.38       386.64     1_002.02       0.8985          1.0191            1.0110        27.66
IVF-TQ-b4-nl223-np21-rf0 (query)                         615.38       518.02     1_133.40       0.8985          1.0191            1.0110        27.66
IVF-TQ-b4-nl223-np11-rf10 (query)                        615.38       547.62     1_163.00       0.9997          1.0001            1.0000        27.66
IVF-TQ-b4-nl223-np11-rf20 (query)                        615.38       839.08     1_454.46       0.9997          1.0001            1.0000        27.66
IVF-TQ-b4-nl223-np14-rf10 (query)                        615.38       603.01     1_218.39       0.9999          1.0000            1.0000        27.66
IVF-TQ-b4-nl223-np14-rf20 (query)                        615.38       912.12     1_527.50       0.9999          1.0000            1.0000        27.66
IVF-TQ-b4-nl223-np21-rf10 (query)                        615.38       731.89     1_347.27       1.0000          1.0000            1.0000        27.66
IVF-TQ-b4-nl223-np21-rf20 (query)                        615.38     1_058.63     1_674.01       1.0000          1.0000            1.0000        27.66
IVF-TQ-b4-nl223 (self)                                   615.38     1_673.18     2_288.56       1.0000          1.0000            1.0000        27.66
IVF-TQ-b4-nl316-np15-rf0 (query)                         660.52       342.38     1_002.90       0.8985          1.0191            1.0110        28.20
IVF-TQ-b4-nl316-np17-rf0 (query)                         660.52       369.48     1_030.00       0.8985          1.0191            1.0110        28.20
IVF-TQ-b4-nl316-np25-rf0 (query)                         660.52       465.33     1_125.86       0.8985          1.0191            1.0110        28.20
IVF-TQ-b4-nl316-np15-rf10 (query)                        660.52       547.46     1_207.98       0.9999          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np15-rf20 (query)                        660.52       844.06     1_504.59       0.9999          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np17-rf10 (query)                        660.52       576.58     1_237.11       1.0000          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np17-rf20 (query)                        660.52       884.37     1_544.89       1.0000          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np25-rf10 (query)                        660.52       680.15     1_340.68       1.0000          1.0000            1.0000        28.20
IVF-TQ-b4-nl316-np25-rf20 (query)                        660.52     1_010.67     1_671.19       1.0000          1.0000            1.0000        28.20
IVF-TQ-b4-nl316 (self)                                   660.52     1_656.46     2_316.98       1.0000          1.0000            1.0000        28.20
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
Benchmark: 50k samples, 768D - TurboQuant + IVF
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.65     1_946.42     2_046.07       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.65     6_492.34     6_591.99       1.0000          1.0000            1.0000       146.48
ExhaustiveTQ-b2-rf0 (query)                              598.85       955.20     1_554.05       0.8736          1.0271            1.0200        21.33
ExhaustiveTQ-b2-rf5 (query)                              598.85     1_050.83     1_649.68       1.0000          1.0000            1.0000        21.33
ExhaustiveTQ-b2-rf10 (query)                             598.85     1_195.38     1_794.23       1.0000          1.0000            1.0000        21.33
ExhaustiveTQ-b2-rf20 (query)                             598.85     1_601.11     2_199.96       1.0000          1.0000            1.0000        21.33
ExhaustiveTQ-b2 (self)                                   598.85     5_283.84     5_882.69       1.0000          1.0000            1.0000        21.33
ExhaustiveTQ-b4-rf0 (query)                              735.61     1_769.41     2_505.02       0.9097          1.0146            1.0083        39.64
ExhaustiveTQ-b4-rf5 (query)                              735.61     1_854.53     2_590.14       1.0000          1.0000            1.0000        39.64
ExhaustiveTQ-b4-rf10 (query)                             735.61     1_975.83     2_711.44       1.0000          1.0000            1.0000        39.64
ExhaustiveTQ-b4-rf20 (query)                             735.61     2_360.51     3_096.12       1.0000          1.0000            1.0000        39.64
ExhaustiveTQ-b4 (self)                                   735.61     7_783.06     8_518.67       1.0000          1.0000            1.0000        39.64
IVF-TQ-b2-nl158-np7-rf0 (query)                        1_173.81       331.54     1_505.35       0.8734          1.0272            1.0201        22.44
IVF-TQ-b2-nl158-np12-rf0 (query)                       1_173.81       419.09     1_592.90       0.8736          1.0271            1.0200        22.44
IVF-TQ-b2-nl158-np17-rf0 (query)                       1_173.81       495.07     1_668.88       0.8736          1.0271            1.0200        22.44
IVF-TQ-b2-nl158-np7-rf10 (query)                       1_173.81       569.18     1_742.99       0.9994          1.0001            1.0000        22.44
IVF-TQ-b2-nl158-np7-rf20 (query)                       1_173.81       876.91     2_050.73       0.9994          1.0001            1.0000        22.44
IVF-TQ-b2-nl158-np12-rf10 (query)                      1_173.81       671.17     1_844.98       1.0000          1.0000            1.0000        22.44
IVF-TQ-b2-nl158-np12-rf20 (query)                      1_173.81     1_013.75     2_187.56       1.0000          1.0000            1.0000        22.44
IVF-TQ-b2-nl158-np17-rf10 (query)                      1_173.81       756.65     1_930.47       1.0000          1.0000            1.0000        22.44
IVF-TQ-b2-nl158-np17-rf20 (query)                      1_173.81     1_101.72     2_275.54       1.0000          1.0000            1.0000        22.44
IVF-TQ-b2-nl158 (self)                                 1_173.81     1_954.77     3_128.59       1.0000          1.0000            1.0000        22.44
IVF-TQ-b2-nl223-np11-rf0 (query)                         828.65       344.93     1_173.58       0.8736          1.0271            1.0200        22.77
IVF-TQ-b2-nl223-np14-rf0 (query)                         828.65       385.99     1_214.64       0.8736          1.0271            1.0200        22.77
IVF-TQ-b2-nl223-np21-rf0 (query)                         828.65       465.80     1_294.45       0.8736          1.0271            1.0200        22.77
IVF-TQ-b2-nl223-np11-rf10 (query)                        828.65       576.90     1_405.55       0.9999          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np11-rf20 (query)                        828.65       898.51     1_727.16       0.9999          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np14-rf10 (query)                        828.65       626.34     1_454.99       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np14-rf20 (query)                        828.65       958.30     1_786.95       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np21-rf10 (query)                        828.65       721.75     1_550.40       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl223-np21-rf20 (query)                        828.65     1_069.10     1_897.75       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl223 (self)                                   828.65     1_915.61     2_744.26       1.0000          1.0000            1.0000        22.77
IVF-TQ-b2-nl316-np15-rf0 (query)                         892.60       354.82     1_247.42       0.8736          1.0271            1.0200        23.34
IVF-TQ-b2-nl316-np17-rf0 (query)                         892.60       374.14     1_266.74       0.8736          1.0271            1.0200        23.34
IVF-TQ-b2-nl316-np25-rf0 (query)                         892.60       445.52     1_338.12       0.8736          1.0271            1.0200        23.34
IVF-TQ-b2-nl316-np15-rf10 (query)                        892.60       582.05     1_474.66       0.9999          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np15-rf20 (query)                        892.60       909.53     1_802.13       0.9999          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np17-rf10 (query)                        892.60       606.42     1_499.03       1.0000          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np17-rf20 (query)                        892.60       940.73     1_833.33       1.0000          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np25-rf10 (query)                        892.60       689.79     1_582.39       1.0000          1.0000            1.0000        23.34
IVF-TQ-b2-nl316-np25-rf20 (query)                        892.60     1_041.40     1_934.00       1.0000          1.0000            1.0000        23.34
IVF-TQ-b2-nl316 (self)                                   892.60     1_909.44     2_802.04       1.0000          1.0000            1.0000        23.34
IVF-TQ-b4-nl158-np7-rf0 (query)                        1_317.23       485.39     1_802.63       0.9094          1.0147            1.0084        41.22
IVF-TQ-b4-nl158-np12-rf0 (query)                       1_317.23       648.87     1_966.10       0.9097          1.0146            1.0083        41.22
IVF-TQ-b4-nl158-np17-rf0 (query)                       1_317.23       794.09     2_111.33       0.9097          1.0146            1.0083        41.22
IVF-TQ-b4-nl158-np7-rf10 (query)                       1_317.23       737.77     2_055.01       0.9994          1.0001            1.0000        41.22
IVF-TQ-b4-nl158-np7-rf20 (query)                       1_317.23     1_028.78     2_346.01       0.9994          1.0001            1.0000        41.22
IVF-TQ-b4-nl158-np12-rf10 (query)                      1_317.23       904.40     2_221.63       1.0000          1.0000            1.0000        41.22
IVF-TQ-b4-nl158-np12-rf20 (query)                      1_317.23     1_244.42     2_561.66       1.0000          1.0000            1.0000        41.22
IVF-TQ-b4-nl158-np17-rf10 (query)                      1_317.23     1_066.71     2_383.95       1.0000          1.0000            1.0000        41.22
IVF-TQ-b4-nl158-np17-rf20 (query)                      1_317.23     1_404.28     2_721.51       1.0000          1.0000            1.0000        41.22
IVF-TQ-b4-nl158 (self)                                 1_317.23     2_471.02     3_788.26       1.0000          1.0000            1.0000        41.22
IVF-TQ-b4-nl223-np11-rf0 (query)                         989.90       532.21     1_522.11       0.9096          1.0146            1.0084        41.68
IVF-TQ-b4-nl223-np14-rf0 (query)                         989.90       594.66     1_584.57       0.9097          1.0146            1.0083        41.68
IVF-TQ-b4-nl223-np21-rf0 (query)                         989.90       748.52     1_738.42       0.9097          1.0146            1.0083        41.68
IVF-TQ-b4-nl223-np11-rf10 (query)                        989.90       746.60     1_736.51       0.9999          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np11-rf20 (query)                        989.90     1_065.24     2_055.14       0.9999          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np14-rf10 (query)                        989.90       830.14     1_820.05       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np14-rf20 (query)                        989.90     1_162.94     2_152.84       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np21-rf10 (query)                        989.90     1_001.17     1_991.08       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl223-np21-rf20 (query)                        989.90     1_348.38     2_338.28       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl223 (self)                                   989.90     2_437.28     3_427.18       1.0000          1.0000            1.0000        41.68
IVF-TQ-b4-nl316-np15-rf0 (query)                       1_057.71       532.02     1_589.73       0.9097          1.0146            1.0084        42.54
IVF-TQ-b4-nl316-np17-rf0 (query)                       1_057.71       570.81     1_628.51       0.9097          1.0146            1.0083        42.54
IVF-TQ-b4-nl316-np25-rf0 (query)                       1_057.71       721.77     1_779.48       0.9097          1.0146            1.0083        42.54
IVF-TQ-b4-nl316-np15-rf10 (query)                      1_057.71       755.38     1_813.09       0.9999          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np15-rf20 (query)                      1_057.71     1_082.11     2_139.82       0.9999          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np17-rf10 (query)                      1_057.71       804.30     1_862.00       1.0000          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np17-rf20 (query)                      1_057.71     1_121.40     2_179.10       1.0000          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np25-rf10 (query)                      1_057.71       956.34     2_014.04       1.0000          1.0000            1.0000        42.54
IVF-TQ-b4-nl316-np25-rf20 (query)                      1_057.71     1_294.09     2_351.79       1.0000          1.0000            1.0000        42.54
IVF-TQ-b4-nl316 (self)                                 1_057.71     2_392.91     3_450.62       1.0000          1.0000            1.0000        42.54
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

### <u>SAQ (exhaustive, IVF and HNSW-SAQ)</u>

[SAQ](https://arxiv.org/abs/2509.12086) (Li et al., SIGMOD 2026) rotates the
data into its principal components, splits them into contiguous segments and
gives each segment its own code width, planned by a dynamic programme over the
per-dimension variance: more bits for the leading components, fewer or none
for the tail. Each segment is randomly rotated and coded with CAQ, a uniform
scalar grid whose codes are then nudged one level at a time to maximise the
cosine between the vector and its reconstruction. The bit budget is an
*average* per dimension, so `bits = 4` on a 512-dim vector is 256 bytes of
codes however the plan splits them.

All three indices run from one example:

```bash
cargo run -p ann-search-bench --example gridsearch_saq --release --features quantised -- --data embedding --n-samples 50000 --dim 512
```

- **Exhaustive-SAQ** codes every vector against the PCA mean and scans all of
  them, block by block: a variance-only lower bound, then a one-bit fast-scan
  estimate, then the full-width estimate, each stage dropping what cannot beat
  the current `k`-th distance.
- **IVF-SAQ** codes the residual to the nearest k-means centroid and runs the
  same scan over the probed cells only.
- **HNSW-SAQ** links an HNSW graph on exact distances and then drops the float
  vectors, like HNSW-RaBitQ. Each vertex keeps its residual to one of `nlist`
  k-means centroids as a single contiguous row of codes, so a graph step reads
  one row.

The exhaustive and IVF indices keep an optional `VecStore` for re-ranking;
HNSW-SAQ answers from the codes alone. Euclidean and cosine only, no
Manhattan.

**Tunable parameters:**

- *bits (b)*: Average bits per dimension, `(0, 13]`. The grid runs `2`, `4`
  and `8`.
- *rerank_factor (rf)*: Exhaustive and IVF only. Re-rank the best `rf * k`
  estimates on exact distances from the `VecStore`; `rf0` is the estimate
  alone.
- *nlist (nl)* and *nprobe (np)*: IVF only. `nlist` is `sqrt(n)`; `nprobe`
  runs `sqrt(nlist)`, `sqrt(2 * nlist)` and `5%` of `nlist`.
- *m* and *ef_search (ef)*: HNSW-SAQ only, as for HNSW-RaBitQ. `m` runs `16`
  and `32`, `ef_construction` is fixed at `200`, `ef_search` runs `k`, `2k`,
  `4k` and `8k`. The codes are taken against `sqrt(n)` centroids.

Self queries re-rank with `rf = 10` for the exhaustive and IVF indices and run
at `ef_search = 4k` for HNSW-SAQ.

#### Correlated data

<details>
<summary><b>Correlated data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.38       729.49       761.86       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.38     2_423.77     2_456.14       1.0000          1.0000            1.0000        48.83
ExhaustiveSAQ-b2-rf0 (query)                             118.05       355.45       473.51       0.2548          1.4608            1.4085         4.41
ExhaustiveSAQ-b2-rf10 (query)                            118.05       636.38       754.43       0.4535          1.2248            1.1382         4.41
ExhaustiveSAQ-b2-rf20 (query)                            118.05       935.09     1_053.14       0.5332          1.1953            1.0711         4.41
ExhaustiveSAQ-b2 (self)                                  118.05     2_079.23     2_197.28       0.4552          1.2142            1.1385         4.41
ExhaustiveSAQ-b4-rf0 (query)                             132.47       435.02       567.49       0.3182          1.4495            1.4071         7.28
ExhaustiveSAQ-b4-rf10 (query)                            132.47       800.89       933.36       0.4797          1.2245            1.1382         7.28
ExhaustiveSAQ-b4-rf20 (query)                            132.47     1_166.47     1_298.94       0.5404          1.1951            1.0710         7.28
ExhaustiveSAQ-b4 (self)                                  132.47     2_627.56     2_760.03       0.4810          1.2137            1.1385         7.28
ExhaustiveSAQ-b8-rf0 (query)                             125.04       452.60       577.64       0.4161          1.4437            1.4061        13.38
ExhaustiveSAQ-b8-rf10 (query)                            125.04       915.10     1_040.14       0.4804          1.2245            1.1382        13.38
ExhaustiveSAQ-b8-rf20 (query)                            125.04     1_359.91     1_484.95       0.5404          1.1951            1.0710        13.38
ExhaustiveSAQ-b8 (self)                                  125.04     2_981.46     3_106.50       0.4817          1.2137            1.1385        13.38
IVF-SAQ-nl223-b2-np11-rf0 (query)                        231.02       170.80       401.82       0.5539          1.0368            1.0389         5.49
IVF-SAQ-nl223-b2-np11-rf10 (query)                       231.02       255.39       486.40       0.9678          1.0009            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf20 (query)                       231.02       345.11       576.13       0.9948          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf0 (query)                        231.02       178.44       409.46       0.5539          1.0368            1.0389         5.49
IVF-SAQ-nl223-b2-np14-rf10 (query)                       231.02       253.55       484.57       0.9678          1.0009            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf20 (query)                       231.02       348.37       579.38       0.9948          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf0 (query)                        231.02       167.39       398.41       0.5539          1.0368            1.0389         5.49
IVF-SAQ-nl223-b2-np21-rf10 (query)                       231.02       258.82       489.83       0.9678          1.0009            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf20 (query)                       231.02       353.88       584.90       0.9948          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2 (self)                                  231.02       839.43     1_070.45       0.9688          1.0009            1.0000         5.49
IVF-SAQ-nl223-b4-np11-rf0 (query)                        237.96       140.27       378.23       0.6930          1.0163            1.0166         8.82
IVF-SAQ-nl223-b4-np11-rf10 (query)                       237.96       278.73       516.70       0.9984          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np11-rf20 (query)                       237.96       387.49       625.45       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf0 (query)                        237.96       148.11       386.07       0.6930          1.0163            1.0166         8.82
IVF-SAQ-nl223-b4-np14-rf10 (query)                       237.96       284.39       522.35       0.9984          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf20 (query)                       237.96       387.70       625.66       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf0 (query)                        237.96       157.15       395.11       0.6930          1.0163            1.0166         8.82
IVF-SAQ-nl223-b4-np21-rf10 (query)                       237.96       283.97       521.93       0.9984          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf20 (query)                       237.96       386.36       624.33       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4 (self)                                  237.96       930.08     1_168.04       0.9985          1.0000            1.0000         8.82
IVF-SAQ-nl223-b8-np11-rf0 (query)                        242.36       169.17       411.54       0.9797          1.0002            1.0000        14.92
IVF-SAQ-nl223-b8-np11-rf10 (query)                       242.36       320.97       563.33       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np11-rf20 (query)                       242.36       437.50       679.87       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf0 (query)                        242.36       167.49       409.86       0.9797          1.0002            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf10 (query)                       242.36       329.76       572.12       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf20 (query)                       242.36       438.16       680.53       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf0 (query)                        242.36       175.98       418.34       0.9797          1.0002            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf10 (query)                       242.36       350.43       592.79       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf20 (query)                       242.36       441.44       683.80       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8 (self)                                  242.36     1_073.90     1_316.27       0.9999          1.0000            1.0000        14.92
HnswSAQ-m16-b2-ef15 (query)                            1_039.53        50.07     1_089.60       0.5519          1.0912            1.0390        11.15
HnswSAQ-m16-b2-ef30 (query)                            1_039.53        61.10     1_100.62       0.5531          1.0386            1.0390        11.15
HnswSAQ-m16-b2-ef60 (query)                            1_039.53        82.28     1_121.81       0.5533          1.0374            1.0390        11.15
HnswSAQ-m16-b2-ef120 (query)                           1_039.53       117.45     1_156.98       0.5534          1.0373            1.0389        11.15
HnswSAQ-m16-b2 (self)                                  1_039.53     2_283.01     3_322.54       0.5560          1.0376            1.0386        11.15
HnswSAQ-m16-b4-ef15 (query)                            1_084.03        75.19     1_159.22       0.6949          1.8784            1.0158        14.33
HnswSAQ-m16-b4-ef30 (query)                            1_084.03        95.55     1_179.58       0.6953          1.0210            1.0161        14.33
HnswSAQ-m16-b4-ef60 (query)                            1_084.03       133.05     1_217.07       0.6942          1.0169            1.0165        14.33
HnswSAQ-m16-b4-ef120 (query)                           1_084.03       181.66     1_265.69       0.6932          1.0165            1.0166        14.33
HnswSAQ-m16-b4 (self)                                  1_084.03     5_940.37     7_024.39       0.5699          1.0357            1.0365        14.33
HnswSAQ-m16-b8-ef15 (query)                            1_081.23        82.79     1_164.02       0.9439          1.0084            1.0000        20.44
HnswSAQ-m16-b8-ef30 (query)                            1_081.23       107.94     1_189.17       0.9716          1.0023            1.0000        20.44
HnswSAQ-m16-b8-ef60 (query)                            1_081.23       147.34     1_228.57       0.9818          1.0005            1.0000        20.44
HnswSAQ-m16-b8-ef120 (query)                           1_081.23       204.25     1_285.49       0.9842          1.0003            1.0000        20.44
HnswSAQ-m16-b8 (self)                                  1_081.23     8_526.91     9_608.14       0.9770          1.0008            1.0000        20.44
HnswSAQ-m32-b2-ef15 (query)                            1_082.37        55.41     1_137.77       0.5541          1.0443            1.0388        17.25
HnswSAQ-m32-b2-ef30 (query)                            1_082.37        69.01     1_151.38       0.5538          1.0376            1.0389        17.25
HnswSAQ-m32-b2-ef60 (query)                            1_082.37        91.69     1_174.06       0.5537          1.0369            1.0389        17.25
HnswSAQ-m32-b2-ef120 (query)                           1_082.37       127.96     1_210.33       0.5539          1.0369            1.0389        17.25
HnswSAQ-m32-b2 (self)                                  1_082.37     2_848.29     3_930.66       0.5565          1.0368            1.0386        17.25
HnswSAQ-m32-b4-ef15 (query)                            1_115.11        88.09     1_203.20       0.6971          1.0260            1.0158        20.44
HnswSAQ-m32-b4-ef30 (query)                            1_115.11       112.81     1_227.93       0.6951          1.0171            1.0163        20.44
HnswSAQ-m32-b4-ef60 (query)                            1_115.11       148.96     1_264.07       0.6934          1.0164            1.0166        20.44
HnswSAQ-m32-b4-ef120 (query)                           1_115.11       200.98     1_316.10       0.6931          1.0163            1.0166        20.44
HnswSAQ-m32-b4 (self)                                  1_115.11     7_180.50     8_295.61       0.5685          1.0352            1.0368        20.44
HnswSAQ-m32-b8-ef15 (query)                            1_113.88        99.06     1_212.94       0.9655          1.0051            1.0000        26.54
HnswSAQ-m32-b8-ef30 (query)                            1_113.88       130.52     1_244.40       0.9795          1.0018            1.0000        26.54
HnswSAQ-m32-b8-ef60 (query)                            1_113.88       169.63     1_283.51       0.9839          1.0002            1.0000        26.54
HnswSAQ-m32-b8-ef120 (query)                           1_113.88       231.82     1_345.71       0.9846          1.0001            1.0000        26.54
HnswSAQ-m32-b8 (self)                                  1_113.88    10_536.08    11_649.96       0.9789          1.0002            1.0000        26.54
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
Benchmark: 50k samples, 512D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.92     1_340.28     1_408.20       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.92     4_472.45     4_540.37       1.0000          1.0000            1.0000        97.66
ExhaustiveSAQ-b2-rf0 (query)                             322.57       455.48       778.05       0.2165          1.6192            1.3023         8.72
ExhaustiveSAQ-b2-rf10 (query)                            322.57       826.76     1_149.32       0.3522          1.3369            1.1337         8.72
ExhaustiveSAQ-b2-rf20 (query)                            322.57     1_211.20     1_533.77       0.4225          1.3122            1.1041         8.72
ExhaustiveSAQ-b2 (self)                                  322.57     2_651.92     2_974.49       0.3510          1.3580            1.1343         8.72
ExhaustiveSAQ-b4-rf0 (query)                             374.26       554.13       928.40       0.2673          1.6146            1.3020        14.57
ExhaustiveSAQ-b4-rf10 (query)                            374.26     1_075.16     1_449.42       0.3575          1.3368            1.1337        14.57
ExhaustiveSAQ-b4-rf20 (query)                            374.26     1_613.00     1_987.26       0.4233          1.3122            1.1041        14.57
ExhaustiveSAQ-b4 (self)                                  374.26     3_526.21     3_900.48       0.3561          1.3579            1.1343        14.57
ExhaustiveSAQ-b8-rf0 (query)                             391.75       490.96       882.72       0.2871          1.6150            1.3018        26.58
ExhaustiveSAQ-b8-rf10 (query)                            391.75     1_064.82     1_456.57       0.3575          1.3368            1.1337        26.58
ExhaustiveSAQ-b8-rf20 (query)                            391.75     1_620.82     2_012.57       0.4233          1.3123            1.1041        26.58
ExhaustiveSAQ-b8 (self)                                  391.75     3_427.16     3_818.92       0.3560          1.3581            1.1343        26.58
IVF-SAQ-nl223-b2-np11-rf0 (query)                        499.04       314.26       813.30       0.5371          1.0270            1.0291        10.71
IVF-SAQ-nl223-b2-np11-rf10 (query)                       499.04       464.49       963.52       0.9574          1.0007            1.0000        10.71
IVF-SAQ-nl223-b2-np11-rf20 (query)                       499.04       589.35     1_088.39       0.9923          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf0 (query)                        499.04       329.59       828.63       0.5371          1.0270            1.0291        10.71
IVF-SAQ-nl223-b2-np14-rf10 (query)                       499.04       470.85       969.89       0.9574          1.0007            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf20 (query)                       499.04       590.22     1_089.26       0.9923          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf0 (query)                        499.04       326.46       825.50       0.5371          1.0270            1.0291        10.71
IVF-SAQ-nl223-b2-np21-rf10 (query)                       499.04       453.82       952.86       0.9574          1.0007            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf20 (query)                       499.04       580.46     1_079.50       0.9923          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2 (self)                                  499.04     1_456.91     1_955.95       0.9576          1.0007            1.0000        10.71
IVF-SAQ-nl223-b4-np11-rf0 (query)                        557.40       317.67       875.07       0.8460          1.0025            1.0023        17.08
IVF-SAQ-nl223-b4-np11-rf10 (query)                       557.40       558.85     1_116.25       0.9999          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np11-rf20 (query)                       557.40       708.85     1_266.25       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf0 (query)                        557.40       331.94       889.34       0.8460          1.0025            1.0023        17.08
IVF-SAQ-nl223-b4-np14-rf10 (query)                       557.40       546.45     1_103.85       0.9999          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf20 (query)                       557.40       710.02     1_267.42       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf0 (query)                        557.40       321.99       879.39       0.8460          1.0025            1.0023        17.08
IVF-SAQ-nl223-b4-np21-rf10 (query)                       557.40       558.55     1_115.95       0.9999          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf20 (query)                       557.40       717.66     1_275.06       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4 (self)                                  557.40     1_795.86     2_353.26       0.9999          1.0000            1.0000        17.08
IVF-SAQ-nl223-b8-np11-rf0 (query)                        585.55       320.69       906.24       0.9814          1.0002            1.0000        28.70
IVF-SAQ-nl223-b8-np11-rf10 (query)                       585.55       555.41     1_140.96       0.9998          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np11-rf20 (query)                       585.55       728.49     1_314.04       0.9999          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf0 (query)                        585.55       314.12       899.67       0.9814          1.0002            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf10 (query)                       585.55       551.04     1_136.59       0.9998          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf20 (query)                       585.55       730.80     1_316.36       0.9999          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf0 (query)                        585.55       311.64       897.19       0.9814          1.0002            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf10 (query)                       585.55       560.59     1_146.14       0.9998          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf20 (query)                       585.55       743.14     1_328.69       0.9999          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8 (self)                                  585.55     1_802.55     2_388.10       0.9998          1.0001            1.0000        28.70
HnswSAQ-m16-b2-ef15 (query)                            2_030.05       119.84     2_149.89       0.5366          1.1181            1.0286        15.16
HnswSAQ-m16-b2-ef30 (query)                            2_030.05       140.88     2_170.93       0.5362          1.0578            1.0290        15.16
HnswSAQ-m16-b2-ef60 (query)                            2_030.05       179.58     2_209.63       0.5367          1.0286            1.0292        15.16
HnswSAQ-m16-b2-ef120 (query)                           2_030.05       218.93     2_248.98       0.5370          1.0272            1.0292        15.16
HnswSAQ-m16-b2 (self)                                  2_030.05     5_955.13     7_985.18       0.4874          1.0358            1.0376        15.16
HnswSAQ-m16-b4-ef15 (query)                            2_138.71       162.12     2_300.83       0.8226          3.2976            1.0028        21.72
HnswSAQ-m16-b4-ef30 (query)                            2_138.71       195.98     2_334.69       0.8373          2.9114            1.0025        21.72
HnswSAQ-m16-b4-ef60 (query)                            2_138.71       245.97     2_384.68       0.8442          2.0745            1.0023        21.72
HnswSAQ-m16-b4-ef120 (query)                           2_138.71       320.95     2_459.66       0.8464          1.0027            1.0023        21.72
HnswSAQ-m16-b4 (self)                                  2_138.71    12_256.45    14_395.16       0.7843          1.9236            1.0049        21.72
HnswSAQ-m16-b8-ef15 (query)                            2_181.38       187.90     2_369.28       0.9314          3.5189            1.0000        34.11
HnswSAQ-m16-b8-ef30 (query)                            2_181.38       223.10     2_404.48       0.9667          3.5051            1.0000        34.11
HnswSAQ-m16-b8-ef60 (query)                            2_181.38       285.94     2_467.32       0.9829          2.9115            1.0000        34.11
HnswSAQ-m16-b8-ef120 (query)                           2_181.38       366.98     2_548.36       0.9892          1.0002            1.0000        34.11
HnswSAQ-m16-b8 (self)                                  2_181.38    18_018.08    20_199.47       0.9798          2.9241            1.0000        34.11
HnswSAQ-m32-b2-ef15 (query)                            2_129.37       132.63     2_262.00       0.5413          1.0318            1.0284        21.27
HnswSAQ-m32-b2-ef30 (query)                            2_129.37       155.82     2_285.19       0.5382          1.0274            1.0290        21.27
HnswSAQ-m32-b2-ef60 (query)                            2_129.37       190.59     2_319.95       0.5369          1.0271            1.0291        21.27
HnswSAQ-m32-b2-ef120 (query)                           2_129.37       245.90     2_375.26       0.5370          1.0270            1.0291        21.27
HnswSAQ-m32-b2 (self)                                  2_129.37     6_903.83     9_033.19       0.4873          1.0349            1.0376        21.27
HnswSAQ-m32-b4-ef15 (query)                            2_395.36       184.73     2_580.08       0.8361          1.0552            1.0024        27.82
HnswSAQ-m32-b4-ef30 (query)                            2_395.36       225.67     2_621.03       0.8444          1.0064            1.0023        27.82
HnswSAQ-m32-b4-ef60 (query)                            2_395.36       281.93     2_677.29       0.8462          1.0027            1.0023        27.82
HnswSAQ-m32-b4-ef120 (query)                           2_395.36       369.05     2_764.41       0.8467          1.0025            1.0023        27.82
HnswSAQ-m32-b4 (self)                                  2_395.36    15_379.27    17_774.62       0.7859          1.0053            1.0049        27.82
HnswSAQ-m32-b8-ef15 (query)                            2_246.48       218.04     2_464.52       0.9636          1.0092            1.0000        40.21
HnswSAQ-m32-b8-ef30 (query)                            2_246.48       256.55     2_503.03       0.9821          1.0017            1.0000        40.21
HnswSAQ-m32-b8-ef60 (query)                            2_246.48       367.30     2_613.78       0.9886          1.0003            1.0000        40.21
HnswSAQ-m32-b8-ef120 (query)                           2_246.48       396.18     2_642.65       0.9899          1.0001            1.0000        40.21
HnswSAQ-m32-b8 (self)                                  2_246.48    22_691.37    24_937.85       0.9851          1.0005            1.0000        40.21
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
Benchmark: 50k samples, 768D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.57     1_897.73     1_997.30       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.57     6_452.12     6_551.70       1.0000          1.0000            1.0000       146.48
ExhaustiveSAQ-b2-rf0 (query)                             752.95       586.59     1_339.54       0.2006          1.3059            1.2661        14.15
ExhaustiveSAQ-b2-rf10 (query)                            752.95     1_048.03     1_800.99       0.3021          1.1668            1.1248        14.15
ExhaustiveSAQ-b2-rf20 (query)                            752.95     1_523.05     2_276.00       0.3789          1.1451            1.1021        14.15
ExhaustiveSAQ-b2 (self)                                  752.95     3_376.24     4_129.20       0.2999          1.1662            1.1253        14.15
ExhaustiveSAQ-b4-rf0 (query)                             877.25       587.34     1_464.58       0.2242          1.3047            1.2658        22.86
ExhaustiveSAQ-b4-rf10 (query)                            877.25     1_192.28     2_069.52       0.3028          1.1668            1.1248        22.86
ExhaustiveSAQ-b4-rf20 (query)                            877.25     1_794.50     2_671.74       0.3789          1.1451            1.1021        22.86
ExhaustiveSAQ-b4 (self)                                  877.25     3_798.03     4_675.28       0.3006          1.1662            1.1253        22.86
ExhaustiveSAQ-b8-rf0 (query)                             830.14       598.45     1_428.59       0.2327          1.3046            1.2658        39.64
ExhaustiveSAQ-b8-rf10 (query)                            830.14     1_277.82     2_107.96       0.3028          1.1668            1.1248        39.64
ExhaustiveSAQ-b8-rf20 (query)                            830.14     1_943.80     2_773.94       0.3789          1.1451            1.1021        39.64
ExhaustiveSAQ-b8 (self)                                  830.14     4_074.66     4_904.80       0.3006          1.1662            1.1253        39.64
IVF-SAQ-nl223-b2-np11-rf0 (query)                      1_037.51       477.42     1_514.94       0.6248          1.0135            1.0141        16.81
IVF-SAQ-nl223-b2-np11-rf10 (query)                     1_037.51       718.52     1_756.03       0.9897          1.0003            1.0000        16.81
IVF-SAQ-nl223-b2-np11-rf20 (query)                     1_037.51       880.41     1_917.92       0.9991          1.0002            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf0 (query)                      1_037.51       474.74     1_512.26       0.6248          1.0135            1.0141        16.81
IVF-SAQ-nl223-b2-np14-rf10 (query)                     1_037.51       703.43     1_740.95       0.9897          1.0003            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf20 (query)                     1_037.51       870.94     1_908.46       0.9991          1.0002            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf0 (query)                      1_037.51       473.30     1_510.81       0.6248          1.0135            1.0141        16.81
IVF-SAQ-nl223-b2-np21-rf10 (query)                     1_037.51       706.64     1_744.15       0.9897          1.0003            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf20 (query)                     1_037.51       881.71     1_919.23       0.9991          1.0002            1.0000        16.81
IVF-SAQ-nl223-b2 (self)                                1_037.51     2_287.29     3_324.80       0.9899          1.0003            1.0000        16.81
IVF-SAQ-nl223-b4-np11-rf0 (query)                      1_145.91       475.84     1_621.75       0.8846          1.0013            1.0009        25.54
IVF-SAQ-nl223-b4-np11-rf10 (query)                     1_145.91       757.56     1_903.47       0.9995          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np11-rf20 (query)                     1_145.91       952.56     2_098.47       0.9998          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf0 (query)                      1_145.91       472.89     1_618.80       0.8846          1.0013            1.0009        25.54
IVF-SAQ-nl223-b4-np14-rf10 (query)                     1_145.91       760.71     1_906.62       0.9995          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf20 (query)                     1_145.91       971.61     2_117.52       0.9998          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf0 (query)                      1_145.91       478.50     1_624.41       0.8846          1.0013            1.0009        25.54
IVF-SAQ-nl223-b4-np21-rf10 (query)                     1_145.91       762.57     1_908.48       0.9995          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf20 (query)                     1_145.91       961.49     2_107.40       0.9998          1.0002            1.0000        25.54
IVF-SAQ-nl223-b4 (self)                                1_145.91     2_419.47     3_565.38       0.9995          1.0002            1.0000        25.54
IVF-SAQ-nl223-b8-np11-rf0 (query)                      1_112.10       488.84     1_600.94       0.9778          1.0004            1.0000        42.32
IVF-SAQ-nl223-b8-np11-rf10 (query)                     1_112.10       818.88     1_930.97       0.9995          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np11-rf20 (query)                     1_112.10     1_058.43     2_170.53       0.9998          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np14-rf0 (query)                      1_112.10       481.41     1_593.50       0.9778          1.0004            1.0000        42.32
IVF-SAQ-nl223-b8-np14-rf10 (query)                     1_112.10       803.78     1_915.87       0.9995          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np14-rf20 (query)                     1_112.10     1_032.93     2_145.03       0.9998          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np21-rf0 (query)                      1_112.10       484.52     1_596.62       0.9778          1.0004            1.0000        42.32
IVF-SAQ-nl223-b8-np21-rf10 (query)                     1_112.10       808.85     1_920.95       0.9995          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8-np21-rf20 (query)                     1_112.10     1_048.26     2_160.35       0.9998          1.0002            1.0000        42.32
IVF-SAQ-nl223-b8 (self)                                1_112.10     2_591.90     3_703.99       0.9995          1.0002            1.0000        42.32
HnswSAQ-m16-b2-ef15 (query)                            3_208.69       297.31     3_506.00       0.6286          1.4285            1.0132        21.68
HnswSAQ-m16-b2-ef30 (query)                            3_208.69       333.23     3_541.92       0.6273          1.3840            1.0135        21.68
HnswSAQ-m16-b2-ef60 (query)                            3_208.69       396.13     3_604.82       0.6256          1.2356            1.0139        21.68
HnswSAQ-m16-b2-ef120 (query)                           3_208.69       480.07     3_688.76       0.6250          1.0136            1.0140        21.68
HnswSAQ-m16-b2 (self)                                  3_208.69    14_023.05    17_231.74       0.5040          1.2193            1.0273        21.68
HnswSAQ-m16-b4-ef15 (query)                            3_348.37       324.83     3_673.20       0.8544          1.5649            1.0013        30.85
HnswSAQ-m16-b4-ef30 (query)                            3_348.37       361.61     3_709.98       0.8760          1.3633            1.0010        30.85
HnswSAQ-m16-b4-ef60 (query)                            3_348.37       426.94     3_775.31       0.8861          1.0018            1.0009        30.85
HnswSAQ-m16-b4-ef120 (query)                           3_348.37       516.64     3_865.01       0.8884          1.0012            1.0008        30.85
HnswSAQ-m16-b4 (self)                                  3_348.37    19_842.01    23_190.38       0.8448          1.0357            1.0018        30.85
HnswSAQ-m16-b8-ef15 (query)                            3_300.55       341.90     3_642.45       0.9250          1.0487            1.0001        47.63
HnswSAQ-m16-b8-ef30 (query)                            3_300.55       388.59     3_689.13       0.9645          1.0204            1.0000        47.63
HnswSAQ-m16-b8-ef60 (query)                            3_300.55       462.57     3_763.12       0.9827          1.0054            1.0000        47.63
HnswSAQ-m16-b8-ef120 (query)                           3_300.55       564.09     3_864.64       0.9880          1.0011            1.0000        47.63
HnswSAQ-m16-b8 (self)                                  3_300.55    27_163.78    30_464.33       0.9796          1.0030            1.0000        47.63
HnswSAQ-m32-b2-ef15 (query)                            3_270.79       328.05     3_598.84       0.6327          1.0749            1.0132        27.79
HnswSAQ-m32-b2-ef30 (query)                            3_270.79       372.30     3_643.09       0.6286          1.0367            1.0137        27.79
HnswSAQ-m32-b2-ef60 (query)                            3_270.79       453.85     3_724.65       0.6255          1.0137            1.0140        27.79
HnswSAQ-m32-b2-ef120 (query)                           3_270.79       524.62     3_795.42       0.6247          1.0135            1.0140        27.79
HnswSAQ-m32-b2 (self)                                  3_270.79    17_397.06    20_667.85       0.5029          1.0260            1.0277        27.79
HnswSAQ-m32-b4-ef15 (query)                            3_420.75       363.02     3_783.78       0.8746          1.0142            1.0010        36.95
HnswSAQ-m32-b4-ef30 (query)                            3_420.75       410.76     3_831.51       0.8843          1.0044            1.0009        36.95
HnswSAQ-m32-b4-ef60 (query)                            3_420.75       483.19     3_903.95       0.8879          1.0012            1.0008        36.95
HnswSAQ-m32-b4-ef120 (query)                           3_420.75       564.82     3_985.58       0.8887          1.0011            1.0008        36.95
HnswSAQ-m32-b4 (self)                                  3_420.75    24_888.83    28_309.58       0.8464          1.0022            1.0018        36.95
HnswSAQ-m32-b8-ef15 (query)                            3_542.22       381.91     3_924.13       0.9597          1.0399            1.0000        53.74
HnswSAQ-m32-b8-ef30 (query)                            3_542.22       437.66     3_979.87       0.9800          1.0127            1.0000        53.74
HnswSAQ-m32-b8-ef60 (query)                            3_542.22       523.45     4_065.67       0.9871          1.0005            1.0000        53.74
HnswSAQ-m32-b8-ef120 (query)                           3_542.22       622.74     4_164.95       0.9889          1.0002            1.0000        53.74
HnswSAQ-m32-b8 (self)                                  3_542.22    37_105.39    40_647.61       0.9835          1.0004            1.0000        53.74
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Lowrank data

<details>
<summary><b>Lowrank data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.52       721.45       753.97       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.52     2_450.39     2_482.91       1.0000          1.0000            1.0000        48.83
ExhaustiveSAQ-b2-rf0 (query)                             119.24       751.61       870.85       0.8572          1.0068            1.0056         4.41
ExhaustiveSAQ-b2-rf10 (query)                            119.24       958.22     1_077.46       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b2-rf20 (query)                            119.24     1_153.94     1_273.18       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b2 (self)                                  119.24     3_186.86     3_306.10       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b4-rf0 (query)                             115.54       814.27       929.81       0.9818          1.0001            1.0000         6.32
ExhaustiveSAQ-b4-rf10 (query)                            115.54     1_057.38     1_172.92       1.0000          1.0000            1.0000         6.32
ExhaustiveSAQ-b4-rf20 (query)                            115.54     1_287.64     1_403.18       1.0000          1.0000            1.0000         6.32
ExhaustiveSAQ-b4 (self)                                  115.54     3_491.13     3_606.68       1.0000          1.0000            1.0000         6.32
ExhaustiveSAQ-b8-rf0 (query)                             131.88     1_072.44     1_204.32       0.9937          1.0000            1.0000        11.09
ExhaustiveSAQ-b8-rf10 (query)                            131.88     1_466.63     1_598.51       1.0000          1.0000            1.0000        11.09
ExhaustiveSAQ-b8-rf20 (query)                            131.88     1_730.16     1_862.04       1.0000          1.0000            1.0000        11.09
ExhaustiveSAQ-b8 (self)                                  131.88     4_691.88     4_823.76       1.0000          1.0000            1.0000        11.09
IVF-SAQ-nl223-b2-np11-rf0 (query)                        221.99       112.60       334.60       0.9789          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf10 (query)                       221.99       235.54       457.54       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf20 (query)                       221.99       339.31       561.31       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf0 (query)                        221.99       114.98       336.98       0.9789          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf10 (query)                       221.99       240.01       462.00       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf20 (query)                       221.99       340.25       562.25       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf0 (query)                        221.99       112.18       334.17       0.9789          1.0002            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf10 (query)                       221.99       239.17       461.17       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf20 (query)                       221.99       348.14       570.13       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2 (self)                                  221.99       779.81     1_001.80       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b4-np11-rf0 (query)                        220.42       108.32       328.74       0.9797          1.0002            1.0000         7.40
IVF-SAQ-nl223-b4-np11-rf10 (query)                       220.42       238.56       458.98       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np11-rf20 (query)                       220.42       348.84       569.26       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np14-rf0 (query)                        220.42       114.60       335.01       0.9797          1.0002            1.0000         7.40
IVF-SAQ-nl223-b4-np14-rf10 (query)                       220.42       240.16       460.57       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np14-rf20 (query)                       220.42       351.75       572.17       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np21-rf0 (query)                        220.42       117.98       338.40       0.9797          1.0002            1.0000         7.40
IVF-SAQ-nl223-b4-np21-rf10 (query)                       220.42       251.74       472.16       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4-np21-rf20 (query)                       220.42       359.42       579.84       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b4 (self)                                  220.42       814.70     1_035.11       1.0000          1.0000            1.0000         7.40
IVF-SAQ-nl223-b8-np11-rf0 (query)                        239.40       135.62       375.02       0.9933          1.0002            1.0000        12.63
IVF-SAQ-nl223-b8-np11-rf10 (query)                       239.40       311.76       551.16       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np11-rf20 (query)                       239.40       411.62       651.02       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np14-rf0 (query)                        239.40       140.57       379.97       0.9933          1.0002            1.0000        12.63
IVF-SAQ-nl223-b8-np14-rf10 (query)                       239.40       306.53       545.93       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np14-rf20 (query)                       239.40       420.61       660.01       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np21-rf0 (query)                        239.40       151.42       390.82       0.9933          1.0002            1.0000        12.63
IVF-SAQ-nl223-b8-np21-rf10 (query)                       239.40       314.37       553.77       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8-np21-rf20 (query)                       239.40       426.34       665.74       1.0000          1.0000            1.0000        12.63
IVF-SAQ-nl223-b8 (self)                                  239.40     1_018.83     1_258.23       1.0000          1.0000            1.0000        12.63
HnswSAQ-m16-b2-ef15 (query)                            1_097.27        61.97     1_159.24       0.9446          1.0024            1.0002        11.15
HnswSAQ-m16-b2-ef30 (query)                            1_097.27        64.37     1_161.64       0.9725          1.0006            1.0000        11.15
HnswSAQ-m16-b2-ef60 (query)                            1_097.27        89.75     1_187.02       0.9803          1.0002            1.0000        11.15
HnswSAQ-m16-b2-ef120 (query)                           1_097.27       131.75     1_229.02       0.9815          1.0001            1.0000        11.15
HnswSAQ-m16-b2 (self)                                  1_097.27     2_723.67     3_820.94       0.9908          1.0001            1.0000        11.15
HnswSAQ-m16-b4-ef15 (query)                            1_092.46        55.77     1_148.23       0.9445          1.0025            1.0002        13.05
HnswSAQ-m16-b4-ef30 (query)                            1_092.46        75.44     1_167.90       0.9730          1.0007            1.0000        13.05
HnswSAQ-m16-b4-ef60 (query)                            1_092.46       102.88     1_195.34       0.9811          1.0002            1.0000        13.05
HnswSAQ-m16-b4-ef120 (query)                           1_092.46       149.06     1_241.52       0.9823          1.0001            1.0000        13.05
HnswSAQ-m16-b4 (self)                                  1_092.46     3_706.51     4_798.97       0.9947          1.0001            1.0000        13.05
HnswSAQ-m16-b8-ef15 (query)                            1_131.68        77.17     1_208.85       0.9529          1.0024            1.0000        18.15
HnswSAQ-m16-b8-ef30 (query)                            1_131.68       100.76     1_232.44       0.9861          1.0006            1.0000        18.15
HnswSAQ-m16-b8-ef60 (query)                            1_131.68       153.50     1_285.18       0.9961          1.0001            1.0000        18.15
HnswSAQ-m16-b8-ef120 (query)                           1_131.68       199.28     1_330.96       0.9976          1.0001            1.0000        18.15
HnswSAQ-m16-b8 (self)                                  1_131.68     8_953.41    10_085.09       0.9978          1.0001            1.0000        18.15
HnswSAQ-m32-b2-ef15 (query)                            1_131.74        56.91     1_188.65       0.9624          1.0013            1.0000        17.25
HnswSAQ-m32-b2-ef30 (query)                            1_131.74        81.08     1_212.82       0.9780          1.0003            1.0000        17.25
HnswSAQ-m32-b2-ef60 (query)                            1_131.74        97.39     1_229.13       0.9812          1.0001            1.0000        17.25
HnswSAQ-m32-b2-ef120 (query)                           1_131.74       137.10     1_268.83       0.9817          1.0001            1.0000        17.25
HnswSAQ-m32-b2 (self)                                  1_131.74     3_235.62     4_367.36       0.9916          1.0000            1.0000        17.25
HnswSAQ-m32-b4-ef15 (query)                            1_124.18        63.30     1_187.48       0.9636          1.0012            1.0000        19.16
HnswSAQ-m32-b4-ef30 (query)                            1_124.18        83.59     1_207.77       0.9788          1.0003            1.0000        19.16
HnswSAQ-m32-b4-ef60 (query)                            1_124.18       114.72     1_238.90       0.9821          1.0001            1.0000        19.16
HnswSAQ-m32-b4-ef120 (query)                           1_124.18       162.09     1_286.27       0.9825          1.0001            1.0000        19.16
HnswSAQ-m32-b4 (self)                                  1_124.18     4_415.45     5_539.63       0.9957          1.0000            1.0000        19.16
HnswSAQ-m32-b8-ef15 (query)                            1_170.61        92.27     1_262.88       0.9749          1.0011            1.0000        24.25
HnswSAQ-m32-b8-ef30 (query)                            1_170.61       116.65     1_287.26       0.9935          1.0002            1.0000        24.25
HnswSAQ-m32-b8-ef60 (query)                            1_170.61       158.72     1_329.33       0.9973          1.0000            1.0000        24.25
HnswSAQ-m32-b8-ef120 (query)                           1_170.61       217.83     1_388.44       0.9978          1.0000            1.0000        24.25
HnswSAQ-m32-b8 (self)                                  1_170.61    10_620.85    11_791.46       0.9989          1.0000            1.0000        24.25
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
Benchmark: 50k samples, 512D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.77     1_298.41     1_366.18       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.77     4_451.89     4_519.67       1.0000          1.0000            1.0000        97.66
ExhaustiveSAQ-b2-rf0 (query)                             360.11       854.88     1_214.99       0.9801          1.0001            1.0000         7.70
ExhaustiveSAQ-b2-rf10 (query)                            360.11     1_144.36     1_504.47       1.0000          1.0000            1.0000         7.70
ExhaustiveSAQ-b2-rf20 (query)                            360.11     1_411.23     1_771.34       1.0000          1.0000            1.0000         7.70
ExhaustiveSAQ-b2 (self)                                  360.11     3_768.14     4_128.25       1.0000          1.0000            1.0000         7.70
ExhaustiveSAQ-b4-rf0 (query)                             367.81     1_208.10     1_575.91       0.9836          1.0000            1.0000        10.56
ExhaustiveSAQ-b4-rf10 (query)                            367.81     1_583.23     1_951.04       1.0000          1.0000            1.0000        10.56
ExhaustiveSAQ-b4-rf20 (query)                            367.81     1_920.16     2_287.97       1.0000          1.0000            1.0000        10.56
ExhaustiveSAQ-b4 (self)                                  367.81     5_207.12     5_574.93       1.0000          1.0000            1.0000        10.56
ExhaustiveSAQ-b8-rf0 (query)                             429.64     1_215.99     1_645.63       0.9887          1.0000            1.0000        15.90
ExhaustiveSAQ-b8-rf10 (query)                            429.64     1_752.56     2_182.20       1.0000          1.0000            1.0000        15.90
ExhaustiveSAQ-b8-rf20 (query)                            429.64     2_206.95     2_636.59       1.0000          1.0000            1.0000        15.90
ExhaustiveSAQ-b8 (self)                                  429.64     5_755.46     6_185.10       1.0000          1.0000            1.0000        15.90
IVF-SAQ-nl223-b2-np11-rf0 (query)                        537.94       227.78       765.72       0.9725          1.0005            1.0000         9.24
IVF-SAQ-nl223-b2-np11-rf10 (query)                       537.94       396.83       934.77       0.9997          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np11-rf20 (query)                       537.94       515.42     1_053.36       0.9999          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np14-rf0 (query)                        537.94       221.47       759.42       0.9725          1.0005            1.0000         9.24
IVF-SAQ-nl223-b2-np14-rf10 (query)                       537.94       394.93       932.87       0.9997          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np14-rf20 (query)                       537.94       515.77     1_053.71       0.9999          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np21-rf0 (query)                        537.94       225.97       763.91       0.9725          1.0005            1.0000         9.24
IVF-SAQ-nl223-b2-np21-rf10 (query)                       537.94       401.08       939.02       0.9997          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2-np21-rf20 (query)                       537.94       517.97     1_055.91       0.9999          1.0000            1.0000         9.24
IVF-SAQ-nl223-b2 (self)                                  537.94     1_254.29     1_792.23       0.9995          1.0000            1.0000         9.24
IVF-SAQ-nl223-b4-np11-rf0 (query)                        555.16       257.77       812.93       0.9746          1.0005            1.0000        12.67
IVF-SAQ-nl223-b4-np11-rf10 (query)                       555.16       442.14       997.29       0.9996          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np11-rf20 (query)                       555.16       599.55     1_154.71       0.9999          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np14-rf0 (query)                        555.16       258.76       813.92       0.9746          1.0005            1.0000        12.67
IVF-SAQ-nl223-b4-np14-rf10 (query)                       555.16       447.18     1_002.34       0.9996          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np14-rf20 (query)                       555.16       597.44     1_152.59       0.9999          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np21-rf0 (query)                        555.16       263.56       818.72       0.9746          1.0005            1.0000        12.67
IVF-SAQ-nl223-b4-np21-rf10 (query)                       555.16       455.72     1_010.88       0.9996          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4-np21-rf20 (query)                       555.16       601.61     1_156.77       0.9999          1.0000            1.0000        12.67
IVF-SAQ-nl223-b4 (self)                                  555.16     1_446.29     2_001.45       0.9995          1.0000            1.0000        12.67
IVF-SAQ-nl223-b8-np11-rf0 (query)                        617.25       263.88       881.13       0.9821          1.0005            1.0000        18.01
IVF-SAQ-nl223-b8-np11-rf10 (query)                       617.25       486.64     1_103.89       0.9996          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np11-rf20 (query)                       617.25       658.65     1_275.90       0.9999          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np14-rf0 (query)                        617.25       272.95       890.20       0.9821          1.0005            1.0000        18.01
IVF-SAQ-nl223-b8-np14-rf10 (query)                       617.25       487.74     1_104.99       0.9996          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np14-rf20 (query)                       617.25       659.68     1_276.92       0.9999          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np21-rf0 (query)                        617.25       278.75       895.99       0.9821          1.0005            1.0000        18.01
IVF-SAQ-nl223-b8-np21-rf10 (query)                       617.25       488.56     1_105.81       0.9996          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8-np21-rf20 (query)                       617.25       672.12     1_289.36       0.9999          1.0000            1.0000        18.01
IVF-SAQ-nl223-b8 (self)                                  617.25     1_576.80     2_194.05       0.9995          1.0000            1.0000        18.01
HnswSAQ-m16-b2-ef15 (query)                            2_119.56       105.22     2_224.78       0.9230          1.0038            1.0006        14.02
HnswSAQ-m16-b2-ef30 (query)                            2_119.56       128.91     2_248.47       0.9645          1.0011            1.0000        14.02
HnswSAQ-m16-b2-ef60 (query)                            2_119.56       157.34     2_276.90       0.9796          1.0004            1.0000        14.02
HnswSAQ-m16-b2-ef120 (query)                           2_119.56       201.79     2_321.34       0.9826          1.0002            1.0000        14.02
HnswSAQ-m16-b2 (self)                                  2_119.56     4_014.21     6_133.77       0.9923          1.0003            1.0000        14.02
HnswSAQ-m16-b4-ef15 (query)                            2_292.85       175.71     2_468.56       0.9252          1.0033            1.0006        18.09
HnswSAQ-m16-b4-ef30 (query)                            2_292.85       209.26     2_502.11       0.9667          1.0011            1.0000        18.09
HnswSAQ-m16-b4-ef60 (query)                            2_292.85       268.69     2_561.54       0.9832          1.0004            1.0000        18.09
HnswSAQ-m16-b4-ef120 (query)                           2_292.85       352.78     2_645.63       0.9864          1.0002            1.0000        18.09
HnswSAQ-m16-b4 (self)                                  2_292.85    12_272.87    14_565.72       0.9916          1.0003            1.0000        18.09
HnswSAQ-m16-b8-ef15 (query)                            2_306.92       176.22     2_483.14       0.9288          1.0032            1.0005        23.43
HnswSAQ-m16-b8-ef30 (query)                            2_306.92       215.24     2_522.16       0.9738          1.0011            1.0000        23.43
HnswSAQ-m16-b8-ef60 (query)                            2_306.92       276.64     2_583.56       0.9920          1.0003            1.0000        23.43
HnswSAQ-m16-b8-ef120 (query)                           2_306.92       353.58     2_660.50       0.9958          1.0002            1.0000        23.43
HnswSAQ-m16-b8 (self)                                  2_306.92    15_756.89    18_063.82       0.9946          1.0004            1.0000        23.43
HnswSAQ-m32-b2-ef15 (query)                            2_181.93       117.08     2_299.01       0.9548          1.0014            1.0000        20.12
HnswSAQ-m32-b2-ef30 (query)                            2_181.93       137.10     2_319.03       0.9766          1.0004            1.0000        20.12
HnswSAQ-m32-b2-ef60 (query)                            2_181.93       169.08     2_351.01       0.9822          1.0001            1.0000        20.12
HnswSAQ-m32-b2-ef120 (query)                           2_181.93       218.23     2_400.16       0.9830          1.0001            1.0000        20.12
HnswSAQ-m32-b2 (self)                                  2_181.93     4_999.96     7_181.89       0.9955          1.0001            1.0000        20.12
HnswSAQ-m32-b4-ef15 (query)                            2_324.16       204.08     2_528.24       0.9576          1.0014            1.0000        24.19
HnswSAQ-m32-b4-ef30 (query)                            2_324.16       247.17     2_571.33       0.9802          1.0003            1.0000        24.19
HnswSAQ-m32-b4-ef60 (query)                            2_324.16       317.51     2_641.67       0.9861          1.0001            1.0000        24.19
HnswSAQ-m32-b4-ef120 (query)                           2_324.16       387.09     2_711.25       0.9868          1.0001            1.0000        24.19
HnswSAQ-m32-b4 (self)                                  2_324.16    15_214.62    17_538.78       0.9947          1.0001            1.0000        24.19
HnswSAQ-m32-b8-ef15 (query)                            2_368.32       207.29     2_575.60       0.9643          1.0013            1.0000        29.53
HnswSAQ-m32-b8-ef30 (query)                            2_368.32       257.60     2_625.92       0.9892          1.0003            1.0000        29.53
HnswSAQ-m32-b8-ef60 (query)                            2_368.32       316.80     2_685.11       0.9956          1.0001            1.0000        29.53
HnswSAQ-m32-b8-ef120 (query)                           2_368.32       398.17     2_766.49       0.9965          1.0000            1.0000        29.53
HnswSAQ-m32-b8 (self)                                  2_368.32    21_068.28    23_436.60       0.9979          1.0001            1.0000        29.53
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
Benchmark: 50k samples, 768D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.48     1_825.74     1_925.21       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.48     6_206.46     6_305.93       1.0000          1.0000            1.0000       146.48
ExhaustiveSAQ-b2-rf0 (query)                             698.10     1_137.24     1_835.33       0.9792          1.0001            1.0000        13.77
ExhaustiveSAQ-b2-rf10 (query)                            698.10     1_597.25     2_295.35       1.0000          1.0000            1.0000        13.77
ExhaustiveSAQ-b2-rf20 (query)                            698.10     1_924.77     2_622.86       1.0000          1.0000            1.0000        13.77
ExhaustiveSAQ-b2 (self)                                  698.10     5_242.20     5_940.30       1.0000          1.0000            1.0000        13.77
ExhaustiveSAQ-b4-rf0 (query)                             696.85       997.84     1_694.69       0.9794          1.0000            1.0000        14.75
ExhaustiveSAQ-b4-rf10 (query)                            696.85     1_467.91     2_164.75       1.0000          1.0000            1.0000        14.75
ExhaustiveSAQ-b4-rf20 (query)                            696.85     1_807.32     2_504.17       1.0000          1.0000            1.0000        14.75
ExhaustiveSAQ-b4 (self)                                  696.85     4_752.59     5_449.44       1.0000          1.0000            1.0000        14.75
ExhaustiveSAQ-b8-rf0 (query)                             832.55     1_540.56     2_373.11       0.9833          1.0000            1.0000        26.39
ExhaustiveSAQ-b8-rf10 (query)                            832.55     2_228.62     3_061.17       1.0000          1.0000            1.0000        26.39
ExhaustiveSAQ-b8-rf20 (query)                            832.55     2_815.93     3_648.48       1.0000          1.0000            1.0000        26.39
ExhaustiveSAQ-b8 (self)                                  832.55     7_311.52     8_144.07       1.0000          1.0000            1.0000        26.39
IVF-SAQ-nl223-b2-np11-rf0 (query)                        961.42       411.42     1_372.84       0.9783          1.0003            1.0000        16.19
IVF-SAQ-nl223-b2-np11-rf10 (query)                       961.42       610.22     1_571.65       0.9996          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np11-rf20 (query)                       961.42       758.12     1_719.55       1.0000          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np14-rf0 (query)                        961.42       407.97     1_369.40       0.9783          1.0003            1.0000        16.19
IVF-SAQ-nl223-b2-np14-rf10 (query)                       961.42       604.30     1_565.72       0.9996          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np14-rf20 (query)                       961.42       754.97     1_716.40       1.0000          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np21-rf0 (query)                        961.42       411.29     1_372.72       0.9783          1.0003            1.0000        16.19
IVF-SAQ-nl223-b2-np21-rf10 (query)                       961.42       610.27     1_571.70       0.9996          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2-np21-rf20 (query)                       961.42       760.92     1_722.34       1.0000          1.0000            1.0000        16.19
IVF-SAQ-nl223-b2 (self)                                  961.42     1_919.52     2_880.95       0.9996          1.0000            1.0000        16.19
IVF-SAQ-nl223-b4-np11-rf0 (query)                        966.26       378.26     1_344.52       0.9600          1.0009            1.0000        16.79
IVF-SAQ-nl223-b4-np11-rf10 (query)                       966.26       573.43     1_539.69       0.9977          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np11-rf20 (query)                       966.26       721.73     1_687.99       0.9995          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np14-rf0 (query)                        966.26       381.00     1_347.25       0.9600          1.0009            1.0000        16.79
IVF-SAQ-nl223-b4-np14-rf10 (query)                       966.26       571.84     1_538.09       0.9977          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np14-rf20 (query)                       966.26       730.87     1_697.13       0.9995          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np21-rf0 (query)                        966.26       385.13     1_351.39       0.9600          1.0009            1.0000        16.79
IVF-SAQ-nl223-b4-np21-rf10 (query)                       966.26       579.56     1_545.81       0.9977          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4-np21-rf20 (query)                       966.26       733.72     1_699.98       0.9995          1.0000            1.0000        16.79
IVF-SAQ-nl223-b4 (self)                                  966.26     1_825.01     2_791.27       0.9973          1.0001            1.0000        16.79
IVF-SAQ-nl223-b8-np11-rf0 (query)                      1_060.10       435.96     1_496.05       0.9644          1.0009            1.0000        29.08
IVF-SAQ-nl223-b8-np11-rf10 (query)                     1_060.10       720.42     1_780.52       0.9975          1.0001            1.0000        29.08
IVF-SAQ-nl223-b8-np11-rf20 (query)                     1_060.10       939.84     1_999.93       0.9994          1.0000            1.0000        29.08
IVF-SAQ-nl223-b8-np14-rf0 (query)                      1_060.10       436.00     1_496.10       0.9644          1.0009            1.0000        29.08
IVF-SAQ-nl223-b8-np14-rf10 (query)                     1_060.10       720.98     1_781.07       0.9975          1.0001            1.0000        29.08
IVF-SAQ-nl223-b8-np14-rf20 (query)                     1_060.10       954.91     2_015.01       0.9994          1.0000            1.0000        29.08
IVF-SAQ-nl223-b8-np21-rf0 (query)                      1_060.10       443.32     1_503.42       0.9644          1.0009            1.0000        29.08
IVF-SAQ-nl223-b8-np21-rf10 (query)                     1_060.10       731.47     1_791.57       0.9975          1.0001            1.0000        29.08
IVF-SAQ-nl223-b8-np21-rf20 (query)                     1_060.10       952.42     2_012.51       0.9994          1.0000            1.0000        29.08
IVF-SAQ-nl223-b8 (self)                                1_060.10     2_340.00     3_400.10       0.9973          1.0001            1.0000        29.08
HnswSAQ-m16-b2-ef15 (query)                            3_071.46       188.80     3_260.27       0.9036          1.0065            1.0010        19.19
HnswSAQ-m16-b2-ef30 (query)                            3_071.46       209.43     3_280.89       0.9551          1.0023            1.0000        19.19
HnswSAQ-m16-b2-ef60 (query)                            3_071.46       250.10     3_321.56       0.9787          1.0006            1.0000        19.19
HnswSAQ-m16-b2-ef120 (query)                           3_071.46       317.61     3_389.07       0.9849          1.0003            1.0000        19.19
HnswSAQ-m16-b2 (self)                                  3_071.46     7_249.30    10_320.76       0.9879          1.0006            1.0000        19.19
HnswSAQ-m16-b4-ef15 (query)                            3_094.53       188.41     3_282.94       0.9018          1.0078            1.0010        20.56
HnswSAQ-m16-b4-ef30 (query)                            3_094.53       206.66     3_301.19       0.9547          1.0021            1.0000        20.56
HnswSAQ-m16-b4-ef60 (query)                            3_094.53       247.32     3_341.84       0.9786          1.0007            1.0000        20.56
HnswSAQ-m16-b4-ef120 (query)                           3_094.53       305.87     3_400.40       0.9848          1.0003            1.0000        20.56
HnswSAQ-m16-b4 (self)                                  3_094.53     8_178.03    11_272.56       0.9888          1.0006            1.0000        20.56
HnswSAQ-m16-b8-ef15 (query)                            3_423.36       334.83     3_758.20       0.9053          1.0062            1.0010        34.38
HnswSAQ-m16-b8-ef30 (query)                            3_423.36       385.38     3_808.74       0.9611          1.0023            1.0000        34.38
HnswSAQ-m16-b8-ef60 (query)                            3_423.36       481.38     3_904.74       0.9881          1.0007            1.0000        34.38
HnswSAQ-m16-b8-ef120 (query)                           3_423.36       598.39     4_021.76       0.9955          1.0003            1.0000        34.38
HnswSAQ-m16-b8 (self)                                  3_423.36    24_953.20    28_376.56       0.9907          1.0007            1.0000        34.38
HnswSAQ-m32-b2-ef15 (query)                            3_145.59       205.19     3_350.78       0.9466          1.0034            1.0000        25.30
HnswSAQ-m32-b2-ef30 (query)                            3_145.59       231.98     3_377.57       0.9758          1.0008            1.0000        25.30
HnswSAQ-m32-b2-ef60 (query)                            3_145.59       275.85     3_421.44       0.9845          1.0002            1.0000        25.30
HnswSAQ-m32-b2-ef120 (query)                           3_145.59       331.18     3_476.78       0.9860          1.0001            1.0000        25.30
HnswSAQ-m32-b2 (self)                                  3_145.59     9_149.94    12_295.53       0.9937          1.0002            1.0000        25.30
HnswSAQ-m32-b4-ef15 (query)                            3_107.95       205.64     3_313.59       0.9478          1.0022            1.0000        26.66
HnswSAQ-m32-b4-ef30 (query)                            3_107.95       231.60     3_339.55       0.9758          1.0007            1.0000        26.66
HnswSAQ-m32-b4-ef60 (query)                            3_107.95       271.61     3_379.56       0.9846          1.0002            1.0000        26.66
HnswSAQ-m32-b4-ef120 (query)                           3_107.95       325.38     3_433.33       0.9861          1.0001            1.0000        26.66
HnswSAQ-m32-b4 (self)                                  3_107.95    10_336.00    13_443.95       0.9949          1.0002            1.0000        26.66
HnswSAQ-m32-b8-ef15 (query)                            3_475.97       379.69     3_855.65       0.9548          1.0018            1.0000        40.48
HnswSAQ-m32-b8-ef30 (query)                            3_475.97       448.45     3_924.42       0.9851          1.0006            1.0000        40.48
HnswSAQ-m32-b8-ef60 (query)                            3_475.97       544.09     4_020.06       0.9952          1.0002            1.0000        40.48
HnswSAQ-m32-b8-ef120 (query)                           3_475.97       645.38     4_121.35       0.9968          1.0001            1.0000        40.48
HnswSAQ-m32-b8 (self)                                  3_475.97    31_494.80    34_970.77       0.9969          1.0002            1.0000        40.48
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>

#### Cell embeddings data

<details>
<summary><b>Cell embedding data - 256 dimensions</b>:</summary>
</br>
<pre><code>
ann-search-rs 0.16.0 (commit v0.15.1-46-gbf260b4), run on 2026-12-31
=====================================================================================================================================================
Benchmark: 50k samples, 256D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        32.53       723.93       756.46       1.0000          1.0000            1.0000        48.83
Exhaustive (self)                                         32.53     2_396.10     2_428.63       1.0000          1.0000            1.0000        48.83
ExhaustiveSAQ-b2-rf0 (query)                             112.19       512.30       624.49       0.9940          1.0000            1.0000         4.41
ExhaustiveSAQ-b2-rf10 (query)                            112.19       805.91       918.10       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b2-rf20 (query)                            112.19     1_050.99     1_163.18       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b2 (self)                                  112.19     2_687.10     2_799.29       1.0000          1.0000            1.0000         4.41
ExhaustiveSAQ-b4-rf0 (query)                             119.42       704.82       824.24       0.9992          1.0000            1.0000         7.28
ExhaustiveSAQ-b4-rf10 (query)                            119.42     1_117.20     1_236.62       1.0000          1.0000            1.0000         7.28
ExhaustiveSAQ-b4-rf20 (query)                            119.42     1_440.36     1_559.78       1.0000          1.0000            1.0000         7.28
ExhaustiveSAQ-b4 (self)                                  119.42     3_752.07     3_871.49       1.0000          1.0000            1.0000         7.28
ExhaustiveSAQ-b8-rf0 (query)                             129.95       717.21       847.15       0.9998          1.0000            1.0000        13.38
ExhaustiveSAQ-b8-rf10 (query)                            129.95     1_276.62     1_406.57       1.0000          1.0000            1.0000        13.38
ExhaustiveSAQ-b8-rf20 (query)                            129.95     1_671.50     1_801.45       1.0000          1.0000            1.0000        13.38
ExhaustiveSAQ-b8 (self)                                  129.95     4_221.82     4_351.77       1.0000          1.0000            1.0000        13.38
IVF-SAQ-nl223-b2-np11-rf0 (query)                        221.30       109.71       331.02       0.9967          1.0001            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf10 (query)                       221.30       245.67       466.97       0.9995          1.0001            1.0000         5.49
IVF-SAQ-nl223-b2-np11-rf20 (query)                       221.30       350.44       571.74       0.9995          1.0001            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf0 (query)                        221.30       104.63       325.94       0.9970          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf10 (query)                       221.30       242.64       463.95       0.9999          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np14-rf20 (query)                       221.30       348.85       570.15       0.9999          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf0 (query)                        221.30       118.36       339.67       0.9971          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf10 (query)                       221.30       246.31       467.61       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2-np21-rf20 (query)                       221.30       374.74       596.05       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b2 (self)                                  221.30       792.51     1_013.81       1.0000          1.0000            1.0000         5.49
IVF-SAQ-nl223-b4-np11-rf0 (query)                        230.56       117.58       348.14       0.9988          1.0001            1.0000         8.82
IVF-SAQ-nl223-b4-np11-rf10 (query)                       230.56       278.16       508.71       0.9995          1.0001            1.0000         8.82
IVF-SAQ-nl223-b4-np11-rf20 (query)                       230.56       397.68       628.24       0.9995          1.0001            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf0 (query)                        230.56       120.23       350.79       0.9992          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf10 (query)                       230.56       285.34       515.90       0.9999          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np14-rf20 (query)                       230.56       399.85       630.41       0.9999          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf0 (query)                        230.56       137.82       368.38       0.9993          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf10 (query)                       230.56       305.99       536.55       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4-np21-rf20 (query)                       230.56       425.49       656.05       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b4 (self)                                  230.56       993.53     1_224.09       1.0000          1.0000            1.0000         8.82
IVF-SAQ-nl223-b8-np11-rf0 (query)                        241.92       131.22       373.14       0.9994          1.0001            1.0000        14.92
IVF-SAQ-nl223-b8-np11-rf10 (query)                       241.92       325.56       567.47       0.9995          1.0001            1.0000        14.92
IVF-SAQ-nl223-b8-np11-rf20 (query)                       241.92       453.31       695.23       0.9995          1.0001            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf0 (query)                        241.92       139.16       381.08       0.9998          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf10 (query)                       241.92       320.23       562.15       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np14-rf20 (query)                       241.92       472.39       714.31       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf0 (query)                        241.92       157.30       399.21       0.9999          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf10 (query)                       241.92       344.99       586.91       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8-np21-rf20 (query)                       241.92       485.26       727.18       1.0000          1.0000            1.0000        14.92
IVF-SAQ-nl223-b8 (self)                                  241.92     1_143.39     1_385.31       1.0000          1.0000            1.0000        14.92
HnswSAQ-m16-b2-ef15 (query)                            1_110.37        45.72     1_156.08       0.9920          1.0134            1.0000        11.15
HnswSAQ-m16-b2-ef30 (query)                            1_110.37        53.37     1_163.74       0.9950          1.0107            1.0000        11.15
HnswSAQ-m16-b2-ef60 (query)                            1_110.37        70.32     1_180.69       0.9957          1.0070            1.0000        11.15
HnswSAQ-m16-b2-ef120 (query)                           1_110.37       104.17     1_214.53       0.9963          1.0040            1.0000        11.15
HnswSAQ-m16-b2 (self)                                  1_110.37     1_678.35     2_788.71       0.9950          1.0060            1.0000        11.15
HnswSAQ-m16-b4-ef15 (query)                            1_131.68        65.68     1_197.37       0.9949          1.0092            1.0000        14.33
HnswSAQ-m16-b4-ef30 (query)                            1_131.68        79.29     1_210.98       0.9978          1.0071            1.0000        14.33
HnswSAQ-m16-b4-ef60 (query)                            1_131.68       106.06     1_237.75       0.9983          1.0058            1.0000        14.33
HnswSAQ-m16-b4-ef120 (query)                           1_131.68       158.12     1_289.80       0.9988          1.0025            1.0000        14.33
HnswSAQ-m16-b4 (self)                                  1_131.68     4_222.79     5_354.48       0.9980          1.0040            1.0000        14.33
HnswSAQ-m16-b8-ef15 (query)                            1_139.33        68.98     1_208.30       0.9943          1.0193            1.0000        20.44
HnswSAQ-m16-b8-ef30 (query)                            1_139.33        86.65     1_225.98       0.9973          1.0168            1.0000        20.44
HnswSAQ-m16-b8-ef60 (query)                            1_139.33       119.95     1_259.28       0.9983          1.0103            1.0000        20.44
HnswSAQ-m16-b8-ef120 (query)                           1_139.33       179.92     1_319.25       0.9989          1.0064            1.0000        20.44
HnswSAQ-m16-b8 (self)                                  1_139.33     6_176.16     7_315.49       0.9983          1.0101            1.0000        20.44
HnswSAQ-m32-b2-ef15 (query)                            1_167.57        49.95     1_217.52       0.9941          1.0073            1.0000        17.25
HnswSAQ-m32-b2-ef30 (query)                            1_167.57        57.25     1_224.82       0.9960          1.0060            1.0000        17.25
HnswSAQ-m32-b2-ef60 (query)                            1_167.57        76.36     1_243.93       0.9966          1.0038            1.0000        17.25
HnswSAQ-m32-b2-ef120 (query)                           1_167.57       111.09     1_278.66       0.9969          1.0015            1.0000        17.25
HnswSAQ-m32-b2 (self)                                  1_167.57     1_956.24     3_123.81       0.9957          1.0039            1.0000        17.25
HnswSAQ-m32-b4-ef15 (query)                            1_193.37        70.54     1_263.91       0.9964          1.0070            1.0000        20.44
HnswSAQ-m32-b4-ef30 (query)                            1_193.37        85.85     1_279.22       0.9982          1.0052            1.0000        20.44
HnswSAQ-m32-b4-ef60 (query)                            1_193.37       119.04     1_312.41       0.9988          1.0028            1.0000        20.44
HnswSAQ-m32-b4-ef120 (query)                           1_193.37       168.38     1_361.76       0.9989          1.0024            1.0000        20.44
HnswSAQ-m32-b4 (self)                                  1_193.37     4_958.88     6_152.25       0.9983          1.0031            1.0000        20.44
HnswSAQ-m32-b8-ef15 (query)                            1_207.83        80.16     1_287.99       0.9961          1.0103            1.0000        26.54
HnswSAQ-m32-b8-ef30 (query)                            1_207.83        96.21     1_304.04       0.9981          1.0083            1.0000        26.54
HnswSAQ-m32-b8-ef60 (query)                            1_207.83       131.30     1_339.13       0.9991          1.0033            1.0000        26.54
HnswSAQ-m32-b8-ef120 (query)                           1_207.83       191.27     1_399.10       0.9994          1.0022            1.0000        26.54
HnswSAQ-m32-b8 (self)                                  1_207.83     7_184.95     8_392.78       0.9988          1.0057            1.0000        26.54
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
Benchmark: 50k samples, 512D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        67.76     1_299.70     1_367.46       1.0000          1.0000            1.0000        97.66
Exhaustive (self)                                         67.76     4_443.19     4_510.95       1.0000          1.0000            1.0000        97.66
ExhaustiveSAQ-b2-rf0 (query)                             312.95       771.52     1_084.47       0.9992          1.0000            1.0000         8.72
ExhaustiveSAQ-b2-rf10 (query)                            312.95     1_248.48     1_561.43       1.0000          1.0000            1.0000         8.72
ExhaustiveSAQ-b2-rf20 (query)                            312.95     1_574.21     1_887.16       1.0000          1.0000            1.0000         8.72
ExhaustiveSAQ-b2 (self)                                  312.95     4_066.75     4_379.70       1.0000          1.0000            1.0000         8.72
ExhaustiveSAQ-b4-rf0 (query)                             369.58     1_004.50     1_374.08       0.9996          1.0000            1.0000        14.57
ExhaustiveSAQ-b4-rf10 (query)                            369.58     1_781.60     2_151.18       1.0000          1.0000            1.0000        14.57
ExhaustiveSAQ-b4-rf20 (query)                            369.58     2_308.06     2_677.64       1.0000          1.0000            1.0000        14.57
ExhaustiveSAQ-b4 (self)                                  369.58     5_821.68     6_191.26       1.0000          1.0000            1.0000        14.57
ExhaustiveSAQ-b8-rf0 (query)                             400.28       903.42     1_303.70       0.9997          1.0000            1.0000        26.58
ExhaustiveSAQ-b8-rf10 (query)                            400.28     1_685.09     2_085.37       1.0000          1.0000            1.0000        26.58
ExhaustiveSAQ-b8-rf20 (query)                            400.28     2_277.87     2_678.15       1.0000          1.0000            1.0000        26.58
ExhaustiveSAQ-b8 (self)                                  400.28     5_525.63     5_925.91       1.0000          1.0000            1.0000        26.58
IVF-SAQ-nl223-b2-np11-rf0 (query)                        503.20       221.46       724.66       0.9989          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np11-rf10 (query)                       503.20       405.18       908.38       0.9997          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np11-rf20 (query)                       503.20       547.11     1_050.31       0.9997          1.0001            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf0 (query)                        503.20       217.09       720.29       0.9991          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf10 (query)                       503.20       399.21       902.41       0.9999          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np14-rf20 (query)                       503.20       550.30     1_053.50       0.9999          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf0 (query)                        503.20       237.20       740.40       0.9992          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf10 (query)                       503.20       413.88       917.08       1.0000          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2-np21-rf20 (query)                       503.20       573.22     1_076.42       1.0000          1.0000            1.0000        10.71
IVF-SAQ-nl223-b2 (self)                                  503.20     1_355.94     1_859.14       1.0000          1.0000            1.0000        10.71
IVF-SAQ-nl223-b4-np11-rf0 (query)                        557.56       248.74       806.30       0.9994          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np11-rf10 (query)                       557.56       491.67     1_049.23       0.9997          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np11-rf20 (query)                       557.56       656.40     1_213.96       0.9997          1.0001            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf0 (query)                        557.56       259.27       816.83       0.9996          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf10 (query)                       557.56       484.10     1_041.66       0.9999          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np14-rf20 (query)                       557.56       700.47     1_258.03       0.9999          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf0 (query)                        557.56       276.28       833.84       0.9997          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf10 (query)                       557.56       500.35     1_057.91       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4-np21-rf20 (query)                       557.56       730.72     1_288.28       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b4 (self)                                  557.56     1_605.82     2_163.38       1.0000          1.0000            1.0000        17.08
IVF-SAQ-nl223-b8-np11-rf0 (query)                        582.22       253.64       835.85       0.9996          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np11-rf10 (query)                       582.22       489.61     1_071.82       0.9997          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np11-rf20 (query)                       582.22       701.63     1_283.84       0.9997          1.0001            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf0 (query)                        582.22       254.37       836.59       0.9998          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf10 (query)                       582.22       494.69     1_076.91       0.9999          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np14-rf20 (query)                       582.22       720.98     1_303.20       0.9999          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf0 (query)                        582.22       272.28       854.49       0.9999          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf10 (query)                       582.22       516.67     1_098.89       1.0000          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8-np21-rf20 (query)                       582.22       746.54     1_328.76       1.0000          1.0000            1.0000        28.70
IVF-SAQ-nl223-b8 (self)                                  582.22     1_643.36     2_225.58       1.0000          1.0000            1.0000        28.70
HnswSAQ-m16-b2-ef15 (query)                            2_079.57       104.33     2_183.90       0.9935          1.0419            1.0000        15.16
HnswSAQ-m16-b2-ef30 (query)                            2_079.57       115.18     2_194.74       0.9961          1.0349            1.0000        15.16
HnswSAQ-m16-b2-ef60 (query)                            2_079.57       138.11     2_217.68       0.9974          1.0201            1.0000        15.16
HnswSAQ-m16-b2-ef120 (query)                           2_079.57       181.24     2_260.81       0.9980          1.0113            1.0000        15.16
HnswSAQ-m16-b2 (self)                                  2_079.57     3_377.54     5_457.11       0.9970          1.0180            1.0000        15.16
HnswSAQ-m16-b4-ef15 (query)                            2_204.48       145.14     2_349.62       0.9946          1.0222            1.0000        21.72
HnswSAQ-m16-b4-ef30 (query)                            2_204.48       152.24     2_356.72       0.9974          1.0187            1.0000        21.72
HnswSAQ-m16-b4-ef60 (query)                            2_204.48       190.10     2_394.58       0.9980          1.0158            1.0000        21.72
HnswSAQ-m16-b4-ef120 (query)                           2_204.48       252.77     2_457.25       0.9983          1.0121            1.0000        21.72
HnswSAQ-m16-b4 (self)                                  2_204.48     7_372.42     9_576.90       0.9980          1.0129            1.0000        21.72
HnswSAQ-m16-b8-ef15 (query)                            2_225.13       163.20     2_388.33       0.9864          1.1792            1.0000        34.11
HnswSAQ-m16-b8-ef30 (query)                            2_225.13       179.95     2_405.08       0.9916          1.1252            1.0000        34.11
HnswSAQ-m16-b8-ef60 (query)                            2_225.13       216.76     2_441.89       0.9941          1.0711            1.0000        34.11
HnswSAQ-m16-b8-ef120 (query)                           2_225.13       287.64     2_512.77       0.9972          1.0184            1.0000        34.11
HnswSAQ-m16-b8 (self)                                  2_225.13    10_925.13    13_150.26       0.9948          1.0649            1.0000        34.11
HnswSAQ-m32-b2-ef15 (query)                            2_175.16       110.05     2_285.21       0.9975          1.0002            1.0000        21.27
HnswSAQ-m32-b2-ef30 (query)                            2_175.16       121.70     2_296.86       0.9991          1.0000            1.0000        21.27
HnswSAQ-m32-b2-ef60 (query)                            2_175.16       147.39     2_322.55       0.9992          1.0000            1.0000        21.27
HnswSAQ-m32-b2-ef120 (query)                           2_175.16       192.07     2_367.23       0.9992          1.0000            1.0000        21.27
HnswSAQ-m32-b2 (self)                                  2_175.16     3_757.64     5_932.80       0.9988          1.0000            1.0000        21.27
HnswSAQ-m32-b4-ef15 (query)                            2_287.21       145.96     2_433.17       0.9977          1.0006            1.0000        27.82
HnswSAQ-m32-b4-ef30 (query)                            2_287.21       170.53     2_457.74       0.9995          1.0004            1.0000        27.82
HnswSAQ-m32-b4-ef60 (query)                            2_287.21       204.01     2_491.22       0.9996          1.0003            1.0000        27.82
HnswSAQ-m32-b4-ef120 (query)                           2_287.21       272.22     2_559.43       0.9997          1.0000            1.0000        27.82
HnswSAQ-m32-b4 (self)                                  2_287.21     8_498.45    10_785.66       0.9994          1.0004            1.0000        27.82
HnswSAQ-m32-b8-ef15 (query)                            2_321.76       169.65     2_491.41       0.9981          1.0005            1.0000        40.21
HnswSAQ-m32-b8-ef30 (query)                            2_321.76       189.85     2_511.61       0.9998          1.0003            1.0000        40.21
HnswSAQ-m32-b8-ef60 (query)                            2_321.76       230.92     2_552.68       0.9999          1.0000            1.0000        40.21
HnswSAQ-m32-b8-ef120 (query)                           2_321.76       311.98     2_633.73       0.9999          1.0000            1.0000        40.21
HnswSAQ-m32-b8 (self)                                  2_321.76    12_529.99    14_851.74       0.9999          1.0001            1.0000        40.21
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
Benchmark: 50k samples, 768D - SAQ (exhaustive, IVF and HNSW)
=====================================================================================================================================================
Method                                               Build (ms)   Query (ms)   Total (ms)     Recall@k Mean dist ratio Median dist ratio    Size (MB)
-----------------------------------------------------------------------------------------------------------------------------------------------------
Exhaustive (query)                                        99.36     1_890.63     1_989.99       1.0000          1.0000            1.0000       146.48
Exhaustive (self)                                         99.36     6_403.03     6_502.39       1.0000          1.0000            1.0000       146.48
ExhaustiveSAQ-b2-rf0 (query)                             740.00     1_092.97     1_832.96       0.9991          1.0000            1.0000        14.15
ExhaustiveSAQ-b2-rf10 (query)                            740.00     1_708.27     2_448.27       1.0000          1.0000            1.0000        14.15
ExhaustiveSAQ-b2-rf20 (query)                            740.00     2_174.00     2_913.99       1.0000          1.0000            1.0000        14.15
ExhaustiveSAQ-b2 (self)                                  740.00     5_639.21     6_379.21       1.0000          1.0000            1.0000        14.15
ExhaustiveSAQ-b4-rf0 (query)                             865.68     1_144.85     2_010.53       0.9996          1.0000            1.0000        22.86
ExhaustiveSAQ-b4-rf10 (query)                            865.68     1_987.81     2_853.49       1.0000          1.0000            1.0000        22.86
ExhaustiveSAQ-b4-rf20 (query)                            865.68     2_600.74     3_466.42       1.0000          1.0000            1.0000        22.86
ExhaustiveSAQ-b4 (self)                                  865.68     6_470.21     7_335.90       1.0000          1.0000            1.0000        22.86
ExhaustiveSAQ-b8-rf0 (query)                             713.52     1_283.46     1_996.97       0.9998          1.0000            1.0000        40.61
ExhaustiveSAQ-b8-rf10 (query)                            713.52     2_353.09     3_066.61       1.0000          1.0000            1.0000        40.61
ExhaustiveSAQ-b8-rf20 (query)                            713.52     3_099.85     3_813.37       1.0000          1.0000            1.0000        40.61
ExhaustiveSAQ-b8 (self)                                  713.52     7_700.70     8_414.22       1.0000          1.0000            1.0000        40.61
IVF-SAQ-nl223-b2-np11-rf0 (query)                        994.24       379.17     1_373.41       0.9991          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np11-rf10 (query)                       994.24       586.89     1_581.14       0.9999          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np11-rf20 (query)                       994.24       768.98     1_763.22       0.9999          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf0 (query)                        994.24       379.16     1_373.40       0.9992          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf10 (query)                       994.24       591.23     1_585.47       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np14-rf20 (query)                       994.24       781.02     1_775.26       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf0 (query)                        994.24       392.57     1_386.82       0.9992          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf10 (query)                       994.24       603.85     1_598.09       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2-np21-rf20 (query)                       994.24       798.17     1_792.41       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b2 (self)                                  994.24     1_939.91     2_934.15       1.0000          1.0000            1.0000        16.81
IVF-SAQ-nl223-b4-np11-rf0 (query)                      1_131.24       388.95     1_520.19       0.9996          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np11-rf10 (query)                     1_131.24       648.64     1_779.88       0.9999          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np11-rf20 (query)                     1_131.24       869.12     2_000.37       0.9999          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf0 (query)                      1_131.24       392.97     1_524.21       0.9997          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf10 (query)                     1_131.24       650.92     1_782.16       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np14-rf20 (query)                     1_131.24       875.25     2_006.49       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf0 (query)                      1_131.24       402.98     1_534.22       0.9997          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf10 (query)                     1_131.24       665.49     1_796.73       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4-np21-rf20 (query)                     1_131.24       901.47     2_032.71       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b4 (self)                                1_131.24     2_151.85     3_283.10       1.0000          1.0000            1.0000        25.54
IVF-SAQ-nl223-b8-np11-rf0 (query)                        970.32       396.56     1_366.88       0.9998          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np11-rf10 (query)                       970.32       694.14     1_664.47       0.9999          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np11-rf20 (query)                       970.32       944.82     1_915.14       0.9999          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np14-rf0 (query)                        970.32       403.76     1_374.08       0.9998          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np14-rf10 (query)                       970.32       705.58     1_675.90       1.0000          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np14-rf20 (query)                       970.32       951.82     1_922.15       1.0000          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np21-rf0 (query)                        970.32       416.20     1_386.52       0.9999          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np21-rf10 (query)                       970.32       726.64     1_696.97       1.0000          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8-np21-rf20 (query)                       970.32       982.33     1_952.65       1.0000          1.0000            1.0000        43.68
IVF-SAQ-nl223-b8 (self)                                  970.32     2_328.39     3_298.72       1.0000          1.0000            1.0000        43.68
HnswSAQ-m16-b2-ef15 (query)                            3_069.46       253.78     3_323.24       0.9956          1.0117            1.0000        21.68
HnswSAQ-m16-b2-ef30 (query)                            3_069.46       274.18     3_343.64       0.9980          1.0109            1.0000        21.68
HnswSAQ-m16-b2-ef60 (query)                            3_069.46       310.56     3_380.01       0.9983          1.0085            1.0000        21.68
HnswSAQ-m16-b2-ef120 (query)                           3_069.46       376.57     3_446.03       0.9984          1.0078            1.0000        21.68
HnswSAQ-m16-b2 (self)                                  3_069.46     7_967.35    11_036.80       0.9981          1.0061            1.0000        21.68
HnswSAQ-m16-b4-ef15 (query)                            3_186.94       277.75     3_464.69       0.9965          1.0071            1.0000        30.85
HnswSAQ-m16-b4-ef30 (query)                            3_186.94       327.69     3_514.63       0.9989          1.0040            1.0000        30.85
HnswSAQ-m16-b4-ef60 (query)                            3_186.94       337.99     3_524.94       0.9993          1.0027            1.0000        30.85
HnswSAQ-m16-b4-ef120 (query)                           3_186.94       409.25     3_596.19       0.9993          1.0025            1.0000        30.85
HnswSAQ-m16-b4 (self)                                  3_186.94    10_850.97    14_037.91       0.9992          1.0031            1.0000        30.85
HnswSAQ-m16-b8-ef15 (query)                            3_050.64       268.62     3_319.26       0.9942          1.0434            1.0000        48.22
HnswSAQ-m16-b8-ef30 (query)                            3_050.64       286.51     3_337.15       0.9971          1.0313            1.0000        48.22
HnswSAQ-m16-b8-ef60 (query)                            3_050.64       332.41     3_383.05       0.9980          1.0215            1.0000        48.22
HnswSAQ-m16-b8-ef120 (query)                           3_050.64       414.89     3_465.53       0.9986          1.0149            1.0000        48.22
HnswSAQ-m16-b8 (self)                                  3_050.64    14_975.94    18_026.58       0.9982          1.0202            1.0000        48.22
HnswSAQ-m32-b2-ef15 (query)                            3_167.46       271.06     3_438.53       0.9973          1.0002            1.0000        27.79
HnswSAQ-m32-b2-ef30 (query)                            3_167.46       290.58     3_458.05       0.9991          1.0000            1.0000        27.79
HnswSAQ-m32-b2-ef60 (query)                            3_167.46       331.88     3_499.35       0.9992          1.0000            1.0000        27.79
HnswSAQ-m32-b2-ef120 (query)                           3_167.46       399.63     3_567.10       0.9992          1.0000            1.0000        27.79
HnswSAQ-m32-b2 (self)                                  3_167.46     8_806.56    11_974.02       0.9987          1.0001            1.0000        27.79
HnswSAQ-m32-b4-ef15 (query)                            3_328.36       294.60     3_622.95       0.9977          1.0011            1.0000        36.95
HnswSAQ-m32-b4-ef30 (query)                            3_328.36       314.73     3_643.09       0.9994          1.0010            1.0000        36.95
HnswSAQ-m32-b4-ef60 (query)                            3_328.36       363.50     3_691.86       0.9996          1.0009            1.0000        36.95
HnswSAQ-m32-b4-ef120 (query)                           3_328.36       431.62     3_759.98       0.9996          1.0009            1.0000        36.95
HnswSAQ-m32-b4 (self)                                  3_328.36    12_785.80    16_114.16       0.9995          1.0005            1.0000        36.95
HnswSAQ-m32-b8-ef15 (query)                            3_156.33       277.34     3_433.67       0.9979          1.0011            1.0000        54.32
HnswSAQ-m32-b8-ef30 (query)                            3_156.33       299.43     3_455.76       0.9996          1.0009            1.0000        54.32
HnswSAQ-m32-b8-ef60 (query)                            3_156.33       348.79     3_505.12       0.9997          1.0009            1.0000        54.32
HnswSAQ-m32-b8-ef120 (query)                           3_156.33       435.98     3_592.31       0.9997          1.0009            1.0000        54.32
HnswSAQ-m32-b8 (self)                                  3_156.33    17_714.64    20_870.97       0.9998          1.0005            1.0000        54.32
-----------------------------------------------------------------------------------------------------------------------------------------------------
</code></pre>
</details>


### Runtime info

*Each table starts with the ann-search-rs version and commit it was run on.*
*All benchmarks were run on M1 Max MacBook Pro with 64 GB unified memory.*
