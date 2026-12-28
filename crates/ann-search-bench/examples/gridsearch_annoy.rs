mod commons;
use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    let n_trees_values = [5, 10, 15, 25, 50, 75, 100];

    for n_trees in n_trees_values {
        println!("Building Annoy index ({} trees)...", n_trees);
        let (annoy_idx, build_time) = timed(|| {
            build_annoy_index(
                grid.data.as_ref(),
                &cli.distance,
                n_trees,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(annoy_idx.memory_usage_bytes());

        let search_budgets = [
            (None, "auto"),
            (Some(cli.k * n_trees * 10), "10x"),
            (Some(cli.k * n_trees * 5), "5x"),
        ];

        // Query benchmarks
        for (search_budget, budget_label) in search_budgets {
            grid.query(
                format!("Annoy-nt{}-s:{} (query)", n_trees, budget_label),
                build_time,
                index_size_mb,
                |q| {
                    query_annoy_index(q, &annoy_idx, cli.k, search_budget, true, Verbosity::Quiet)
                        .unwrap()
                },
            );
        }

        // Self-query benchmark
        grid.self_query(
            format!("Annoy-nt{} (self)", n_trees),
            build_time,
            index_size_mb,
            || query_annoy_self(&annoy_idx, cli.k, None, true, Verbosity::Quiet).unwrap(),
        );
    }

    grid.finish();
}
