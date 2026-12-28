mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;

/// Wraps the shared `Cli` and adds an optional `--knn-k` override so the
/// standalone NN-Descent build can be run at the same `k` NSG uses
/// internally (default `64`) for like-for-like timing comparisons.
///
/// Each build reports three rows: `(query)` for held-out queries, `(self)` for
/// the full self-kNN via beam search, and `(extract)` for the descent graph
/// handed back as-is. The last one costs one pass and is the honest measure of
/// how good the built graph is before any search refines it, so the gap between
/// `(self)` and `(extract)` is exactly what the beam search buys.
#[derive(Parser, Clone)]
struct Args {
    #[command(flatten)]
    cli: Cli,
    /// Override `k` for the NN-Descent build. Defaults to the library's own
    /// default (currently `30`) when not passed.
    #[arg(long)]
    knn_k: Option<usize>,
}

fn main() {
    let args = Args::parse();
    let cli = args.cli.clone();
    let knn_k = args.knn_k;

    let mut grid = Gridsearch::new(&cli);

    let build_params = [
        (Some(4), 0.0, vec![None]),
        (Some(8), 0.0, vec![None]),
        (None, 0.0, vec![Some(0.1), Some(0.3), None]),
        (None, 0.25, vec![None]),
        (None, 0.5, vec![None]),
        (None, 1.0, vec![None]),
    ];

    for (n_trees, diversify_prob, epsilon_values) in build_params {
        let n_trees_str = n_trees
            .map(|i| i.to_string())
            .unwrap_or_else(|| ":auto".to_string());

        let knn_k_str = knn_k
            .map(|k| k.to_string())
            .unwrap_or_else(|| ":auto".to_string());
        println!(
            "Building NNDescent index (n_trees={}, diversify={}, knn_k={})...",
            n_trees_str, diversify_prob, knn_k_str
        );
        let (nndescent_idx, build_time) = timed(|| {
            build_nndescent_index(
                grid.data.as_ref(),
                &cli.distance,
                0.001,
                diversify_prob,
                knn_k,
                None,
                None,
                n_trees,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(nndescent_idx.memory_usage_bytes());

        // Query benchmarks
        for epsilon in &epsilon_values {
            let epsilon_str = epsilon
                .map(|i| i.to_string())
                .unwrap_or_else(|| ":auto".to_string());

            grid.query(
                format!(
                    "NNDescent-k{}-nt{}-e{}-dp{} (query)",
                    knn_k_str, n_trees_str, epsilon_str, diversify_prob
                ),
                build_time,
                index_size_mb,
                |q| {
                    query_nndescent_index(
                        q,
                        &nndescent_idx,
                        cli.k,
                        *epsilon,
                        true,
                        Verbosity::Quiet,
                    )
                    .unwrap()
                },
            );
        }

        // Self-query benchmark
        grid.self_query(
            format!(
                "NNDescent-k{}-nt{}-dp{} (self)",
                knn_k_str, n_trees_str, diversify_prob
            ),
            build_time,
            index_size_mb,
            || query_nndescent_self(&nndescent_idx, cli.k, None, true, Verbosity::Quiet).unwrap(),
        );

        // Graph extraction: the descent's own output, no beam search. Against
        // the same ground truth as the self-query row, the gap between the two
        // is what the beam search is buying on top of the graph, and the
        // extract row on its own is the graph quality.
        if nndescent_idx.k + 1 < cli.k {
            println!(
                "  note: index built with k={}, so extraction cannot fill k={}",
                nndescent_idx.k, cli.k
            );
        }

        // The self-query rows and the ground truth both count a point as its
        // own nearest neighbour at distance zero. A kNN graph does not store
        // that trivial edge, so `include_self` puts it back rather than letting
        // the extract row lose a fixed 1/k against every other row and every
        // other gridsearch example.
        grid.self_query(
            format!(
                "NNDescent-k{}-nt{}-dp{} (extract)",
                knn_k_str, n_trees_str, diversify_prob
            ),
            build_time,
            index_size_mb,
            || extract_nndescent_knn(&nndescent_idx, Some(cli.k), true, true).unwrap(),
        );
    }

    grid.finish();
}
