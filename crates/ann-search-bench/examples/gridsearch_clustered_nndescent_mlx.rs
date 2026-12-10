mod commons;

use ann_search_rs::mlx::clustered_nndescent_mlx::ClusteredBuildParamsMlx;
use ann_search_rs::mlx::nndescent_mlx::KnnGraphMlx;
use ann_search_rs::utils::nndescent_utils::SENTINEL_PID;
use ann_search_rs::*;
use clap::Parser;
use commons::*;
use faer::Mat;
use std::time::Instant;
use thousands::*;

// MLX twin of `gridsearch_clustered_nndescent`: the same sweep and table, with
// `build_knn_graph_mlx` / `build_clustered_knn_graph_mlx` in place of the wgpu
// builders.

////////////
// Consts //
////////////

/// Cluster counts swept over the batched build.
const CLUSTER_SWEEP: &[usize] = &[1, 2, 4, 8, 16];

/// Fraction of the dataset used to train the batching centroids.
const SAMPLE_FRAC: f32 = 0.1;

/// Clusters each point joins at most.
const N_ASSIGN: usize = 2;

/// Fill ratio below which the graph is treated as broken rather than merely
/// sparse.
const FILL_WARN_THRESHOLD: f64 = 0.99;

////////////////////
// ClusterResults //
////////////////////

/// One row of the sweep table.
struct ClusterResult {
    /// Human-readable label for the build
    method: String,
    /// Cluster count the build ran at, `None` for the unbatched baseline
    n_clusters: Option<usize>,
    /// Build wall-clock in milliseconds
    build_time_ms: f64,
    /// Recall@k of the self-kNN graph against exhaustive ground truth
    recall_at_k: f64,
    /// Non-sentinel entries in the flat graph
    filled: usize,
    /// Entries the graph would hold if every slot were populated (`n * k`)
    expected: usize,
}

/////////////
// Helpers //
/////////////

/// Strip self-matches from an exhaustive self-query and trim to `k`.
///
/// ### Params
///
/// * `neighbours` - Self-query result, one row per sample
/// * `k` - Neighbours to retain per row
///
/// ### Returns
///
/// The neighbour rows with self removed, truncated to `k`.
fn drop_self_matches(neighbours: &[Vec<usize>], k: usize) -> Vec<Vec<usize>> {
    neighbours
        .iter()
        .enumerate()
        .map(|(i, row)| row.iter().copied().filter(|&j| j != i).take(k).collect())
        .collect()
}

/// Count the filled slots and warn when the graph is mostly empty.
///
/// ### Params
///
/// * `label` - Label of the build being checked
/// * `graph` - The MLX-built kNN graph
///
/// ### Returns
///
/// `(filled, expected)` entry counts.
fn check_graph(label: &str, graph: &KnnGraphMlx) -> (usize, usize) {
    let filled = graph
        .knn_graph
        .iter()
        .filter(|&&(pid, _)| pid as usize != SENTINEL_PID)
        .count();
    let expected = graph.n * graph.k;
    let ratio = filled as f64 / expected as f64;

    println!(
        "  checksum: {} / {} entries filled ({:.2}%), converged={}",
        filled.separate_with_underscores(),
        expected.separate_with_underscores(),
        ratio * 100.0,
        graph.converged
    );
    if ratio < FILL_WARN_THRESHOLD {
        println!(
            "  [WARNING] {}: only {:.2}% of the graph is populated.",
            label,
            ratio * 100.0
        );
    }

    (filled, expected)
}

/// Print the sweep table.
///
/// ### Params
///
/// * `config` - Benchmark configuration
/// * `results` - Rows to print
fn print_cluster_results(config: &str, results: &[ClusterResult]) {
    println!("\n{:=>115}", "");
    println!("Benchmark: {}", config);
    println!("{:=>115}", "");
    println!(
        "{:<32} {:>10} {:>14} {:>12} {:>28} {:>10}",
        "Method", "Clusters", "Build (ms)", "Recall@k", "Filled", "Fill (%)"
    );
    println!("{:->115}", "");
    for result in results {
        let clusters = result
            .n_clusters
            .map(|c| c.to_string())
            .unwrap_or("-".to_string());
        println!(
            "{:<32} {:>10} {:>14.2} {:>12.4} {:>28} {:>10.2}",
            result.method,
            clusters,
            result.build_time_ms,
            result.recall_at_k,
            format!(
                "{} / {}",
                result.filled.separate_with_underscores(),
                result.expected.separate_with_underscores()
            ),
            result.filled as f64 / result.expected as f64 * 100.0
        );
    }
    println!("{:->115}\n", "");
}

///////////
// Bench //
///////////

fn main() {
    let cli = Cli::parse();

    println!("-----------------------------");
    println!(
        "Generating synthetic data: {} samples, {} dimensions, {} clusters, {} dist.",
        cli.n_samples.separate_with_underscores(),
        cli.dim,
        cli.n_clusters,
        cli.distance
    );
    println!("-----------------------------");

    let (data, _): (Mat<f32>, _) = generate_data(&cli);
    let n = data.nrows();
    let mut results: Vec<ClusterResult> = Vec::new();

    println!("Building exhaustive index...");
    let exhaustive_idx = build_exhaustive_index(data.as_ref(), &cli.distance, Verbosity::Quiet);

    println!("Self-querying exhaustive index (ground truth)...");
    let start = Instant::now();
    let (true_neighbors_self, _) =
        query_exhaustive_self(&exhaustive_idx, cli.k + 1, false, Verbosity::Quiet).unwrap();
    println!(
        "Ground truth in {:.2} ms",
        start.elapsed().as_secs_f64() * 1000.0
    );
    let true_neighbors_self = drop_self_matches(&true_neighbors_self, cli.k);

    println!("-----------------------------");

    println!("Building unbatched MLX kNN graph (k={})...", cli.k);
    let start = Instant::now();
    let graph = build_knn_graph_mlx(
        data.as_ref(),
        &cli.distance,
        Some(cli.k),
        None,
        None,
        None,
        None,
        None,
        None,
        cli.seed as usize,
        Verbosity::Normal,
    )
    .unwrap();
    let build_time_ms = start.elapsed().as_secs_f64() * 1000.0;

    let (filled, expected) = check_graph("unbatched", &graph);
    let recall = calculate_recall(
        &true_neighbors_self,
        &graph.extract_knn(None, false, false).0,
        cli.k,
    );
    println!(
        "Built in {:.2} ms, Recall@{} {:.4}",
        build_time_ms, cli.k, recall
    );
    results.push(ClusterResult {
        method: "NNDescent-MLX (unbatched)".to_string(),
        n_clusters: None,
        build_time_ms,
        recall_at_k: recall,
        filled,
        expected,
    });

    println!("-----------------------------");

    for &n_clusters in CLUSTER_SWEEP {
        if n_clusters > n {
            continue;
        }

        println!(
            "Building clustered MLX kNN graph (k={}, n_clusters={}, n_assign={})...",
            cli.k, n_clusters, N_ASSIGN
        );
        let cluster_params =
            ClusteredBuildParamsMlx::new(Some(n_clusters), SAMPLE_FRAC, N_ASSIGN, None);

        let start = Instant::now();
        let graph = build_clustered_knn_graph_mlx(
            data.as_ref(),
            &cli.distance,
            Some(cli.k),
            None,
            None,
            None,
            None,
            None,
            None,
            Some(cluster_params),
            cli.seed as usize,
            Verbosity::Normal,
        )
        .unwrap();
        let build_time_ms = start.elapsed().as_secs_f64() * 1000.0;

        let (filled, expected) = check_graph(&format!("clustered-c{}", n_clusters), &graph);
        let recall = calculate_recall(
            &true_neighbors_self,
            &graph.extract_knn(None, false, false).0,
            cli.k,
        );
        println!(
            "Built in {:.2} ms, Recall@{} {:.4}",
            build_time_ms, cli.k, recall
        );
        results.push(ClusterResult {
            method: format!("NNDescent-MLX (clustered, c={})", n_clusters),
            n_clusters: Some(n_clusters),
            build_time_ms,
            recall_at_k: recall,
            filled,
            expected,
        });
    }

    print_cluster_results(
        &format!(
            "{}k samples, {}D, k={} (clustered vs unbatched MLX NN-Descent)",
            cli.n_samples / 1000,
            cli.dim,
            cli.k
        ),
        &results,
    );
}
