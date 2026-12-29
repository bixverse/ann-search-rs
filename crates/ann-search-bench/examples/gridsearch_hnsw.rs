mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    let build_params = [
        (16, 50),
        (16, 100),
        (16, 200),
        (24, 100),
        (24, 200),
        (24, 300),
        (32, 200),
        (32, 300),
    ];

    for (m, ef_construction) in build_params {
        println!(
            "Building HNSW index (M={}, ef_construction={})...",
            m, ef_construction
        );
        let (hnsw_idx, build_time) = timed(|| {
            build_hnsw_index(
                grid.data.as_ref(),
                m,
                ef_construction,
                &cli.distance,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(hnsw_idx.memory_usage_bytes());

        // Query benchmarks
        let ef_search_values = vec![50, 75, 100];
        for ef_search in ef_search_values {
            grid.query(
                format!("HNSW-M{}-ef{}-s{} (query)", m, ef_construction, ef_search),
                build_time,
                index_size_mb,
                |q| {
                    query_hnsw_index(q, &hnsw_idx, cli.k, ef_search, true, Verbosity::Quiet)
                        .unwrap()
                },
            );
        }

        // Self-query benchmark
        grid.self_query(
            format!("HNSW-M{}-ef{} (self)", m, ef_construction),
            build_time,
            index_size_mb,
            || query_hnsw_self(&hnsw_idx, cli.k, 100, true, Verbosity::Quiet).unwrap(),
        );
    }

    grid.finish();
}
