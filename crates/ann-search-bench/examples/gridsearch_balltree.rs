mod commons;
use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    let search_budgets = [
        ("1%", (0.01 * cli.n_samples as f32) as usize),
        ("2%", (0.02 * cli.n_samples as f32) as usize),
        ("5%", (0.05 * cli.n_samples as f32) as usize),
        ("10%", (0.1 * cli.n_samples as f32) as usize),
        ("15%", (0.15 * cli.n_samples as f32) as usize),
        ("20%", (0.2 * cli.n_samples as f32) as usize),
    ];

    println!("Building BallTree index...");
    let (balltree_idx, build_time) = timed(|| {
        build_balltree_index(
            grid.data.as_ref(),
            &cli.distance,
            cli.seed as usize,
            Verbosity::Quiet,
        )
        .unwrap()
    });
    let index_size_mb = to_mb(balltree_idx.memory_usage_bytes());

    for (search_budget_str, search_budget) in search_budgets {
        grid.query(
            format!("BallTree-s:{} (query)", search_budget_str),
            build_time,
            index_size_mb,
            |q| {
                query_balltree_index(
                    q,
                    &balltree_idx,
                    cli.k,
                    Some(search_budget),
                    true,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );
    }

    grid.self_query("BallTree (self)", build_time, index_size_mb, || {
        query_balltree_self(&balltree_idx, cli.k, None, true, Verbosity::Quiet).unwrap()
    });

    grid.finish();
}
