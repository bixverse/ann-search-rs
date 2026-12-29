mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    // R x L_build grid. `L_build` here is the second pass only; the first runs
    // at the crate default, which is a small constant and deliberately not
    // swept alongside it.
    let build_params: &[(usize, usize)] = &[
        (32, 50),
        (32, 100),
        (32, 150),
        (48, 50),
        (48, 100),
        (48, 150),
        (64, 50),
        (64, 100),
        (64, 150),
    ];

    let ef_search_values: &[Option<usize>] = &[Some(50), None, Some(150)];

    for &(r, l_build) in build_params {
        println!("Building Vamana index (R={}, L_build={})...", r, l_build);

        let (vamana_idx, build_time) = timed(|| {
            build_vamana_index(
                grid.data.as_ref(),
                r,
                l_build,
                None,
                1.0,
                1.2,
                &cli.distance,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(vamana_idx.memory_usage_bytes());

        // External query benchmarks
        for &ef_search in ef_search_values {
            let ef_label = ef_search
                .map(|e| e.to_string())
                .unwrap_or("auto".to_string());
            grid.query(
                format!("Vamana-R{}-L{}-ef{} (query)", r, l_build, ef_label),
                build_time,
                index_size_mb,
                |q| {
                    query_vamana_index(q, &vamana_idx, cli.k, ef_search, true, Verbosity::Quiet)
                        .unwrap()
                },
            );
        }

        // Self-query benchmark (fixed ef_search=100 to match HNSW convention)
        grid.self_query(
            format!("Vamana-R{}-L{} (self)", r, l_build),
            build_time,
            index_size_mb,
            || query_vamana_self(&vamana_idx, cli.k, None, true, Verbosity::Quiet).unwrap(),
        );
    }

    grid.finish();
}
