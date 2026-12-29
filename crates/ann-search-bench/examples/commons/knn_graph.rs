//! Checks and tables shared by the kNN graph build examples.

use thousands::*;

/// Fill ratio below which the graph is treated as broken rather than merely
/// sparse.
const FILL_WARN_THRESHOLD: f64 = 0.99;

/// Validate the graph before its timing is allowed to mean anything.
///
/// Every GPU launch is `launch_unchecked`: a dispatch that busts a device limit
/// does no work, returns zeros and reports no error, so a build that silently
/// did nothing looks like a spectacular speed-up.
///
/// ### Params
///
/// * `label` - Label of the build being checked
/// * `filled` - Populated entries of the flat graph
/// * `expected` - Entries of a full graph, `n * k`
pub fn check_fill(label: &str, filled: usize, expected: usize) {
    let percent = filled as f64 / expected as f64 * 100.0;
    println!(
        "  checksum: {} / {} entries filled ({:.2}%)",
        filled.separate_with_underscores(),
        expected.separate_with_underscores(),
        percent
    );
    if percent < FILL_WARN_THRESHOLD * 100.0 {
        println!(
            "  [WARNING] {label}: only {percent:.2}% of the graph is populated. A kernel that \
             busts a device limit does no work and reports no error, so treat the timing below \
             as meaningless until this is near 100%."
        );
    }
}

/// One row of the sweep table.
pub struct ClusterResult {
    /// Human-readable label for the build
    pub method: String,
    /// Cluster count the build ran at, `None` for the unbatched baseline
    pub n_clusters: Option<usize>,
    /// Build wall-clock in milliseconds
    pub build_time_ms: f64,
    /// Recall@k of the self-kNN graph against exhaustive ground truth
    pub recall_at_k: f64,
    /// Non-sentinel entries in the flat graph
    pub filled: usize,
    /// Entries the graph would hold if every slot were populated (`n * k`)
    pub expected: usize,
}

/// Strip self-matches from an exhaustive self-query and trim to `k`.
///
/// The GPU builders drop the `i == j` edge, so the ground truth has to as
/// well. Filtering rather than dropping the first column keeps this correct
/// when ties push the self-match off position zero.
///
/// ### Params
///
/// * `neighbours` - Self-query result, one row per sample
/// * `k` - Neighbours to retain per row
///
/// ### Returns
///
/// The neighbour rows with self removed, truncated to `k`.
pub fn drop_self_matches(neighbours: &[Vec<usize>], k: usize) -> Vec<Vec<usize>> {
    neighbours
        .iter()
        .enumerate()
        .map(|(i, row)| row.iter().copied().filter(|&j| j != i).take(k).collect())
        .collect()
}

/// Print the sweep table.
///
/// ### Params
///
/// * `config` - Benchmark configuration
/// * `results` - Rows to print
pub fn print_cluster_results(config: &str, results: &[ClusterResult]) {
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
