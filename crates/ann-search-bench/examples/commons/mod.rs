// Shared by every gridsearch, and each one uses a different subset of it.
#![allow(dead_code)]
#![allow(unused_imports)]

pub mod drivers;
pub mod knn_graph;

use ann_search_rs::prelude::{matrix_to_flat, parse_ann_dist, Dist, SimdDistance, SoarRule};
use ann_search_rs::{
    build_exhaustive_index, query_exhaustive_index, query_exhaustive_self, Verbosity,
};
use clap::Parser;
use faer::{Mat, MatRef};
use num_traits::{Float, ToPrimitive};
use rayon::prelude::*;
use rustc_hash::FxHashSet;
use std::time::Instant;
use thousands::*;

pub use ann_search_rs::synthetic::{
    generate_cell_embeddings, generate_clustered_data, generate_clustered_data_high_dim,
    generate_low_rank_rotated_data, parse_data, subsample_with_noise, SyntheticData,
    DEFAULT_COR_STRENGTH, DEFAULT_INTRINSIC_DIM,
};

////////////
// Consts //
////////////

/// Default number of samples
pub const DEFAULT_N_SAMPLES: usize = 150_000;

/// Default number for the querying
pub const DEFAULT_N_QUERY: usize = DEFAULT_N_SAMPLES / 10;

/// Default dimensionality -> typical for single cell
pub const DEFAULT_DIM: usize = 32;

/// Number of default clusters
pub const DEFAULT_N_CLUSTERS: usize = 25;

/// Default number of neighbours
pub const DEFAULT_K: usize = 15;

/// Default random seed
pub const DEFAULT_SEED: u64 = 42;

/// Default distance metric
pub const DEFAULT_DISTANCE: &str = "euclidean";

/// Default data type
pub const DEFAULT_DATA: &str = "gaussian";

////////////
// Parser //
////////////

/// Parsing structure
///
/// ### Fields
///
/// * `n_samples` - Number of samples/samples
/// * `dim` - Number of dimensions to use
/// * `n_clusters` - Number of clusters in the data
/// * `k` - Number of neighbours to search
/// * `seed` - Random seed for reproducibility
/// * `distance` - The distance to use. One of `"euclidean"` or `"cosine"`.
/// * `data` - The data to use. One of `"gaussian"`, `"correlated"`, `"lowrank"`
///   or `"cell"`.
/// * `intrinsic_dim` - True dimensionality for the `"lowrank"` manifold data.
#[derive(Parser, Clone)]
pub struct Cli {
    #[arg(long, default_value_t = DEFAULT_N_SAMPLES)]
    pub n_samples: usize,

    #[arg(long, default_value_t = DEFAULT_DIM)]
    pub dim: usize,

    #[arg(long, default_value_t = DEFAULT_N_CLUSTERS)]
    pub n_clusters: usize,

    #[arg(long, default_value_t = DEFAULT_K)]
    pub k: usize,

    #[arg(long, default_value_t = DEFAULT_SEED)]
    pub seed: u64,

    #[arg(long, default_value = DEFAULT_DISTANCE)]
    pub distance: String,

    #[arg(long, default_value = DEFAULT_DATA)]
    pub data: String,

    #[arg(long, default_value_t = DEFAULT_INTRINSIC_DIM)]
    pub intrinsic_dim: usize,
}

//////////
// Data //
//////////

////////////////////////////
// Main dispatch function //
////////////////////////////

/// Wrapper function to generate the synthetic data to use
///
/// ### Params
///
/// * `cli` - The Cli structure with the data
///
/// ### Returns
///
/// `(syn data, cluster assignments)`
pub fn generate_data(cli: &Cli) -> (Mat<f32>, Vec<usize>) {
    let data_type = parse_data(&cli.data).unwrap_or_default();
    let res: (Mat<f32>, Vec<usize>) = match data_type {
        SyntheticData::GaussianNoise => {
            println!(">>> Using simple Gaussian cluster data. <<<");
            generate_clustered_data(cli.n_samples, cli.dim, cli.n_clusters, cli.seed)
        }
        SyntheticData::Correlated => {
            println!(">>> Using data with subspace structure and correlated features. <<<");
            generate_clustered_data_high_dim(
                cli.n_samples,
                cli.dim,
                cli.n_clusters,
                DEFAULT_COR_STRENGTH,
                cli.seed,
            )
        }
        SyntheticData::LowRank => {
            println!(">>> Using data that simulating manifold hypothesis. <<<");
            generate_low_rank_rotated_data(
                cli.n_samples,
                cli.dim,
                cli.intrinsic_dim,
                cli.n_clusters,
                cli.seed,
            )
        }
        SyntheticData::CellEmbedding => {
            println!(">>> Using foundation-model cell embedding data. <<<");
            generate_cell_embeddings(cli.n_samples, cli.dim, cli.n_clusters, cli.seed)
        }
    };

    res
}

////////////////
// Benchmarks //
////////////////

/// BenchmarkResult
pub struct BenchmarkResultSize {
    /// Name of the method
    pub method: String,
    /// The build time of the index in ms
    pub build_time_ms: f64,
    /// The query time of the index in ms
    pub query_time_ms: f64,
    ///  Total time the index build & query takes in ms
    pub total_time_ms: f64,
    /// Recall@k neighbours against ground truth. Overlap in top k neighbours
    /// for given k
    pub recall_at_k: f64,
    /// Mean distance ratio. Sensitive to the tail, so it is the channel that
    /// reports a neighbour pulled from a completely different neighbourhood.
    pub mean_dist_rat: f64,
    /// Median distance ratio. Robust to the tail, so it reports whether the
    /// typical query got the neighbourhood it asked for.
    pub median_dist_rat: f64,
    /// Size of the index
    pub index_size_mb: f64,
}

/////////////
// Helpers //
/////////////

/// Calculate Recall@k
///
/// ### Params
///
/// * `true_neighbors` - Slice of true neighbours
/// * `approx_neighbors` - Slice of the approximate neighbours
/// * `k` - Number of selected k
///
/// ### Returns
///
/// The Recall@k
pub fn calculate_recall(
    true_neighbors: &[Vec<usize>],
    approx_neighbors: &[Vec<usize>],
    k: usize,
) -> f64 {
    let mut total_recall = 0.0;

    for (true_nn, approx_nn) in true_neighbors.iter().zip(approx_neighbors.iter()) {
        let true_set: FxHashSet<_> = true_nn.iter().take(k).collect();
        let approx_set: FxHashSet<_> = approx_nn.iter().take(k).collect();

        let matches = approx_set.intersection(&true_set).count();

        total_recall += matches as f64 / k as f64;
    }

    total_recall / true_neighbors.len() as f64
}

/// Recompute exact `f32` distances to the neighbours an index returned
///
/// Quantised indices report the *codec's estimate* of the distance, not the
/// distance itself. Feeding those straight into
/// [`calculate_mean_distance_ratio`] conflates two different errors: the
/// retrieved neighbours being worse than the true ones, and the reported
/// number being a biased estimate of how far away they are. The second can
/// push the ratio below 1.0, which reads as "better than optimal" and is
/// nothing of the sort. This recomputes the distances in full precision from
/// the original vectors, so the ratio measures retrieval quality alone and is
/// directly comparable to an unquantised index's.
///
/// The distance definitions match the exhaustive index exactly: squared
/// Euclidean, `1 - cosine similarity`, or L1.
///
/// ### Params
///
/// * `data` - The indexed vectors, samples x features
/// * `queries` - The query vectors, samples x features. Pass `data` again for
///   a self-query
/// * `neighbours` - Indices returned by the index, one vec per query, holding
///   row numbers into `data`
/// * `distance` - Metric name, as handed to the index builder
///
/// ### Returns
///
/// Exact distances in the same layout as `neighbours`. Any index outside
/// `data`'s row range yields `f32::INFINITY` rather than panicking, so a
/// broken index shows up as a bad ratio instead of a crash.
pub fn exact_distances(
    data: &Mat<f32>,
    queries: &Mat<f32>,
    neighbours: &[Vec<usize>],
    distance: &str,
) -> Vec<Vec<f32>> {
    let metric = parse_ann_dist(distance).unwrap_or_default();

    let (data_flat, n, dim) = matrix_to_flat(data.as_ref());
    let (query_flat, n_queries, query_dim) = matrix_to_flat(queries.as_ref());
    assert_eq!(dim, query_dim, "query and data dimensionality differ");
    assert_eq!(
        n_queries,
        neighbours.len(),
        "one neighbour list per query expected"
    );

    // Only the cosine path needs norms, and it needs them for every candidate.
    let data_norms: Vec<f32> = if metric == Dist::Cosine {
        (0..n)
            .into_par_iter()
            .map(|i| f32::calculate_l2_norm(&data_flat[i * dim..(i + 1) * dim]))
            .collect()
    } else {
        Vec::new()
    };

    neighbours
        .par_iter()
        .enumerate()
        .map(|(q, ids)| {
            let query = &query_flat[q * dim..(q + 1) * dim];
            let query_norm = if metric == Dist::Cosine {
                f32::calculate_l2_norm(query)
            } else {
                1.0
            };

            ids.iter()
                .map(|&id| {
                    if id >= n {
                        return f32::INFINITY;
                    }
                    let vec = &data_flat[id * dim..(id + 1) * dim];
                    match metric {
                        Dist::SquaredEuclidean => f32::euclidean_simd(vec, query),
                        Dist::Manhattan => f32::manhattan_simd(vec, query),
                        Dist::Cosine => {
                            let denom = query_norm * data_norms[id];
                            if denom > 0.0 {
                                1.0 - f32::dot_simd(vec, query) / denom
                            } else {
                                1.0
                            }
                        }
                    }
                })
                .collect()
        })
        .collect()
}

/// Calculate mean distance ratio across queries
///
/// For each query, computes the ratio of the sum of approximate distances
/// to the sum of true distances across the top-k neighbours. A ratio of
/// 1.0 indicates perfect results; values above 1.0 indicate how much
/// worse the approximate distances are on average (e.g. 1.05 means 5%
/// worse than optimal).
///
/// This metric is stable across distance metrics and dimensionalities
/// because summing over k neighbours avoids the division-by-near-zero
/// instability that plagues per-pair relative error, particularly with
/// cosine distance. Queries where the true distance sum is negligible
/// (< 1e-12) are excluded.
///
/// ### Params
///
/// * `true_dist` - Slice of true distances to the neighbours (one vec per
///   query)
/// * `approx_dist` - Slice of approximate distances to the neighbours (one vec
///   per query)
/// * `k` - Number of neighbours to consider per query
///
/// ### Returns
///
/// The mean distance ratio (1.0 = perfect, >1.0 = proportionally worse).
/// Returns `NaN` if no queries have a non-negligible true distance sum.
pub fn calculate_mean_distance_ratio<T>(
    true_dist: &[Vec<T>],
    approx_dist: &[Vec<T>],
    k: usize,
) -> f64
where
    T: Float + ToPrimitive,
{
    let ratios = distance_ratios(true_dist, approx_dist, k);
    ratios.iter().sum::<f64>() / ratios.len() as f64
}

/// Median of the per-query distance ratios.
///
/// The companion to [`calculate_mean_distance_ratio`], and the two are only
/// interesting together. The mean is an unclipped average of unbounded ratios,
/// so it is dominated by the tail: it answers "did anything land in a
/// completely different neighbourhood". The median ignores that tail and
/// answers "is the typical query getting the neighbours it should".
///
/// The pair separates two failures that a single number conflates. Median 1.00
/// with a large mean is a handful of catastrophic misses on an otherwise
/// healthy index, which is the case that matters downstream: one spurious edge
/// between two cell populations is enough to merge them under Leiden or drag
/// them together in a UMAP.
///
/// ### Params
///
/// * `true_dist` - Slice of true distances to the neighbours (one vec per
///   query)
/// * `approx_dist` - Slice of approximate distances to the neighbours (one vec
///   per query)
/// * `k` - Number of neighbours to consider per query
///
/// ### Returns
///
/// The median distance ratio (1.0 = the typical query is perfect).
/// Returns `NaN` if no queries have a non-negligible true distance sum.
pub fn calculate_median_distance_ratio<T>(
    true_dist: &[Vec<T>],
    approx_dist: &[Vec<T>],
    k: usize,
) -> f64
where
    T: Float + ToPrimitive,
{
    let mut ratios = distance_ratios(true_dist, approx_dist, k);
    if ratios.is_empty() {
        return f64::NAN;
    }
    ratios.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = ratios.len() / 2;
    if ratios.len().is_multiple_of(2) {
        (ratios[mid - 1] + ratios[mid]) / 2.0
    } else {
        ratios[mid]
    }
}

/// Per-query distance ratios, the shared basis of the mean and median.
///
/// ### Params
///
/// * `true_dist` - Slice of true distances to the neighbours (one vec per
///   query)
/// * `approx_dist` - Slice of approximate distances to the neighbours (one vec
///   per query)
/// * `k` - Number of neighbours to consider per query
///
/// ### Returns
///
/// One ratio per query, skipping queries whose true distance sum is negligible.
fn distance_ratios<T>(true_dist: &[Vec<T>], approx_dist: &[Vec<T>], k: usize) -> Vec<f64>
where
    T: Float + ToPrimitive,
{
    let mut ratios = Vec::with_capacity(true_dist.len());
    for (td, ad) in true_dist.iter().zip(approx_dist.iter()) {
        let n = k.min(td.len()).min(ad.len());
        let sum_true: f64 = td[..n].iter().map(|v| v.to_f64().unwrap()).sum();
        let sum_approx: f64 = ad[..n].iter().map(|v| v.to_f64().unwrap()).sum();
        if sum_true > 1e-12 {
            ratios.push(sum_approx / sum_true);
        }
    }
    ratios
}

////////////
// Prints //
////////////

fn format_with_underscores(value: f64) -> String {
    let formatted = format!("{:.2}", value);
    let parts: Vec<&str> = formatted.split('.').collect();
    let int_part = parts[0].parse::<i64>().unwrap().separate_with_underscores();
    format!("{}.{}", int_part, parts[1])
}

/// Helper to print results to console
///
/// This version also returns the size of the index
///
/// ### Params
///
/// * `config` - Benchmark configuration
/// * `results` - Benchmark results to print
pub fn print_results_size(config: &str, results: &[BenchmarkResultSize]) {
    println!("\n{:=>149}", "");
    println!("Benchmark: {}", config);
    println!("{:=>149}", "");
    println!(
        "{:<50} {:>12} {:>12} {:>12} {:>12} {:>15} {:>17} {:>12}",
        "Method",
        "Build (ms)",
        "Query (ms)",
        "Total (ms)",
        "Recall@k",
        "Mean dist ratio",
        "Median dist ratio",
        "Size (MB)"
    );
    println!("{:->149}", "");
    for result in results {
        println!(
            "{:<50} {:>12} {:>12} {:>12} {:>12.4} {:>15.4} {:>17.4} {:>12.2}",
            result.method,
            format_with_underscores(result.build_time_ms),
            format_with_underscores(result.query_time_ms),
            format_with_underscores(result.total_time_ms),
            result.recall_at_k,
            result.mean_dist_rat,
            result.median_dist_rat,
            result.index_size_mb
        );
    }
    println!("{:->149}\n", "");
}

/////////////
// Harness //
/////////////

/// Neighbours and optional distances, one row per query
pub type Knn = (Vec<Vec<usize>>, Option<Vec<Vec<f32>>>);

/// Exact neighbours and their distances, one row per query
type Truth = (Vec<Vec<usize>>, Vec<Vec<f32>>);

/// Run `f` once and time it.
///
/// ### Params
///
/// * `f` - The work to time
///
/// ### Returns
///
/// `(result, milliseconds)`
pub fn timed<R>(f: impl FnOnce() -> R) -> (R, f64) {
    let start = Instant::now();
    let out = f();
    (out, start.elapsed().as_secs_f64() * 1000.0)
}

/// Bytes to megabytes.
///
/// ### Params
///
/// * `bytes` - Size in bytes
///
/// ### Returns
///
/// Size in MB
pub fn to_mb(bytes: usize) -> f64 {
    bytes as f64 / (1024.0 * 1024.0)
}

/// The default `nlist` sweep.
///
/// ### Params
///
/// * `cli` - The parsed arguments
///
/// ### Returns
///
/// `sqrt(n / 2)`, `sqrt(n)` and `sqrt(2n)`
pub fn nlist_values(cli: &Cli) -> [usize; 3] {
    [0.5, 1.0, 2.0].map(|m| (cli.n_samples as f32 * m).sqrt() as usize)
}

/// The default `nprobe` sweep for one `nlist`.
///
/// ### Params
///
/// * `nlist` - Number of cells
///
/// ### Returns
///
/// `sqrt(nlist)`, `sqrt(2 * nlist)` and 5% of `nlist`, see [`valid_nprobes`]
pub fn nprobe_values(nlist: usize) -> Vec<usize> {
    let nl = nlist as f32;
    valid_nprobes(
        vec![
            nl.sqrt() as usize,
            (nl * 2.0).sqrt() as usize,
            (0.05 * nl) as usize,
        ],
        nlist,
    )
}

/// Sort `nprobe` candidates and drop repeats and values outside `1..=nlist`.
///
/// ### Params
///
/// * `candidates` - Values to try
/// * `nlist` - Number of cells
///
/// ### Returns
///
/// The usable values, ascending
pub fn valid_nprobes(mut candidates: Vec<usize>, nlist: usize) -> Vec<usize> {
    candidates.retain(|&p| p > 0 && p <= nlist);
    candidates.sort_unstable();
    candidates.dedup();
    candidates
}

/// Short tag for a SOAR rule, for the results table.
///
/// ### Params
///
/// * `rule` - The secondary-assignment rule
///
/// ### Returns
///
/// The tag
pub fn rule_tag(rule: &SoarRule) -> String {
    match rule {
        SoarRule::Nearest => "near".to_string(),
        SoarRule::Shifted { mu } => format!("shift{}", mu),
        SoarRule::Orthogonal { lambda } => format!("orth{}", lambda),
    }
}

/// Print the banner and generate the data.
///
/// ### Params
///
/// * `cli` - The parsed arguments
///
/// ### Returns
///
/// The dataset, samples x features
pub fn banner_and_data(cli: &Cli) -> Mat<f32> {
    println!("-----------------------------");
    println!(
        "Generating synthetic data: {} samples, {} dimensions, {} clusters, {} dist.",
        cli.n_samples.separate_with_underscores(),
        cli.dim,
        cli.n_clusters,
        cli.distance
    );
    println!("-----------------------------");
    generate_data(cli).0
}

/// How a gridsearch sets up its queries and ground truth.
pub struct GridOptions {
    /// Number of held-out queries
    pub n_query: usize,
    /// Put in front of the two exhaustive row labels
    pub label_prefix: &'static str,
    /// Also compute the exhaustive self-query, which is `O(n^2 * dim)`
    pub self_truth: bool,
    /// List the exhaustive rows in the table
    pub baseline_rows: bool,
}

impl Default for GridOptions {
    fn default() -> Self {
        Self {
            n_query: DEFAULT_N_QUERY,
            label_prefix: "",
            self_truth: true,
            baseline_rows: true,
        }
    }
}

/// Data, ground truth and results of one gridsearch.
///
/// Rows are scored against an exhaustive search over the same data. An index
/// that returns no distances has them recomputed exactly, see
/// [`exact_distances`].
pub struct Gridsearch {
    /// The indexed vectors
    pub data: Mat<f32>,
    /// Held-out queries
    pub queries: Mat<f32>,
    /// Table rows collected so far
    results: Vec<BenchmarkResultSize>,
    /// Exhaustive rows at the start of `results`, kept across tables
    n_baseline: usize,
    /// Ground truth of `queries`
    truth: Truth,
    /// Ground truth of `data` against itself, if asked for
    truth_self: Option<Truth>,
    /// The parsed arguments
    cli: Cli,
}

impl Gridsearch {
    /// Generate the data and run the exhaustive baseline.
    ///
    /// ### Params
    ///
    /// * `cli` - The parsed arguments
    ///
    /// ### Returns
    ///
    /// The harness, holding the two exhaustive rows
    pub fn new(cli: &Cli) -> Self {
        Self::with_options(cli, GridOptions::default())
    }

    /// As [`Self::new`], with a different setup.
    ///
    /// ### Params
    ///
    /// * `cli` - The parsed arguments
    /// * `options` - Queries, labels and self-query ground truth
    ///
    /// ### Returns
    ///
    /// The harness, holding the exhaustive rows
    pub fn with_options(cli: &Cli, options: GridOptions) -> Self {
        let data = banner_and_data(cli);
        let queries = subsample_with_noise(&data, options.n_query, cli.seed + 1);
        let mut grid = Self {
            data,
            queries,
            results: Vec::new(),
            n_baseline: 0,
            truth: (Vec::new(), Vec::new()),
            truth_self: None,
            cli: cli.clone(),
        };

        println!("Running the exhaustive baseline...");
        let (idx, build_ms) =
            timed(|| build_exhaustive_index(grid.data.as_ref(), &cli.distance, Verbosity::Quiet));
        let size_mb = to_mb(idx.memory_usage_bytes());

        let ((ids, dists), query_ms) = timed(|| {
            query_exhaustive_index(grid.queries.as_ref(), &idx, cli.k, true, Verbosity::Quiet)
                .unwrap()
        });
        grid.truth = (ids, dists.unwrap());
        grid.push_exact(options.label_prefix, "query", build_ms, query_ms, size_mb);

        if options.self_truth {
            let ((ids, dists), self_ms) =
                timed(|| query_exhaustive_self(&idx, cli.k, true, Verbosity::Quiet).unwrap());
            grid.truth_self = Some((ids, dists.unwrap()));
            grid.push_exact(options.label_prefix, "self", build_ms, self_ms, size_mb);
        }
        if !options.baseline_rows {
            grid.results.clear();
        }
        grid.n_baseline = grid.results.len();
        println!("-----------------------------");
        grid
    }

    /// Add an exhaustive row, which is exact by definition.
    ///
    /// ### Params
    ///
    /// * `prefix` - Label prefix
    /// * `kind` - `query` or `self`
    /// * `build_ms` - Build time in ms
    /// * `query_ms` - Query time in ms
    /// * `size_mb` - Index size in MB
    fn push_exact(&mut self, prefix: &str, kind: &str, build_ms: f64, query_ms: f64, size_mb: f64) {
        self.results.push(BenchmarkResultSize {
            method: format!("{prefix}Exhaustive ({kind})"),
            build_time_ms: build_ms,
            query_time_ms: query_ms,
            total_time_ms: build_ms + query_ms,
            recall_at_k: 1.0,
            mean_dist_rat: 1.0,
            median_dist_rat: 1.0,
            index_size_mb: size_mb,
        });
    }

    /// Time and score one run over the held-out queries.
    ///
    /// ### Params
    ///
    /// * `method` - Row label
    /// * `build_ms` - Build time of the index in ms
    /// * `size_mb` - Index size in MB
    /// * `run` - The search, given the queries. Only this is timed
    pub fn query(
        &mut self,
        method: impl Into<String>,
        build_ms: f64,
        size_mb: f64,
        run: impl FnOnce(MatRef<f32>) -> Knn,
    ) {
        let method = method.into();
        println!("Running {method}...");
        let (found, query_ms) = timed(|| run(self.queries.as_ref()));
        let row = self.score(method, build_ms, query_ms, size_mb, found, false);
        self.results.push(row);
    }

    /// Time and score one run over the indexed vectors themselves.
    ///
    /// ### Params
    ///
    /// * `method` - Row label
    /// * `build_ms` - Build time of the index in ms
    /// * `size_mb` - Index size in MB
    /// * `run` - The self-query. Only this is timed
    pub fn self_query(
        &mut self,
        method: impl Into<String>,
        build_ms: f64,
        size_mb: f64,
        run: impl FnOnce() -> Knn,
    ) {
        let method = method.into();
        println!("Running {method}...");
        let (found, query_ms) = timed(run);
        let row = self.score(method, build_ms, query_ms, size_mb, found, true);
        self.results.push(row);
    }

    /// Score one result set against the exhaustive ground truth.
    ///
    /// ### Params
    ///
    /// * `method` - Row label
    /// * `build_ms` - Build time in ms
    /// * `query_ms` - Query time in ms
    /// * `size_mb` - Index size in MB
    /// * `found` - What the index returned
    /// * `is_self` - Whether `found` comes from a self-query
    ///
    /// ### Returns
    ///
    /// The table row
    fn score(
        &self,
        method: String,
        build_ms: f64,
        query_ms: f64,
        size_mb: f64,
        found: Knn,
        is_self: bool,
    ) -> BenchmarkResultSize {
        let ((true_ids, true_dists), queries) = if is_self {
            let truth = self.truth_self.as_ref();
            (truth.expect("self_truth is off"), &self.data)
        } else {
            (&self.truth, &self.queries)
        };
        let (ids, dists) = found;
        let dists =
            dists.unwrap_or_else(|| exact_distances(&self.data, queries, &ids, &self.cli.distance));
        let k = self.cli.k;
        BenchmarkResultSize {
            method,
            build_time_ms: build_ms,
            query_time_ms: query_ms,
            total_time_ms: build_ms + query_ms,
            recall_at_k: calculate_recall(true_ids, &ids, k),
            mean_dist_rat: calculate_mean_distance_ratio(true_dists, &dists, k),
            median_dist_rat: calculate_median_distance_ratio(true_dists, &dists, k),
            index_size_mb: size_mb,
        }
    }

    /// Print the table under the default title.
    pub fn finish(mut self) {
        let title = format!("{}k samples, {}D", self.cli.n_samples / 1000, self.cli.dim);
        self.print(&title);
    }

    /// Print the table and drop its rows, keeping the exhaustive ones for the
    /// next table.
    ///
    /// ### Params
    ///
    /// * `title` - Benchmark title
    pub fn print(&mut self, title: &str) {
        print_results_size(title, &self.results);
        self.results.truncate(self.n_baseline);
    }
}
