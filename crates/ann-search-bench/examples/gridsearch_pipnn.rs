mod commons;

use ann_search_rs::prelude::PipnnParams;
use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    // R x leaf_k grid; everything else stays at the crate defaults.
    let build_params: &[(usize, usize)] = &[(32, 2), (32, 3), (32, 4), (48, 2), (48, 3), (48, 4)];

    let ef_search_values: &[Option<usize>] = &[Some(50), None, Some(150)];

    for &(r, leaf_k) in build_params {
        println!("Building PiPNN index (R={}, leaf_k={})...", r, leaf_k);

        let params = PipnnParams {
            r,
            leaf_k,
            ..PipnnParams::default()
        };
        let (pipnn_idx, build_time) = timed(|| {
            build_pipnn_index(
                grid.data.as_ref(),
                Some(params),
                &cli.distance,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(pipnn_idx.memory_usage_bytes());

        // External query benchmarks
        for &ef_search in ef_search_values {
            let ef_label = ef_search
                .map(|e| e.to_string())
                .unwrap_or("auto".to_string());
            grid.query(
                format!("PiPNN-R{}-k{}-ef{} (query)", r, leaf_k, ef_label),
                build_time,
                index_size_mb,
                |q| {
                    query_pipnn_index(q, &pipnn_idx, cli.k, ef_search, true, Verbosity::Quiet)
                        .unwrap()
                },
            );
        }

        grid.self_query(
            format!("PiPNN-R{}-k{} (self)", r, leaf_k),
            build_time,
            index_size_mb,
            || query_pipnn_self(&pipnn_idx, cli.k, None, true, Verbosity::Quiet).unwrap(),
        );
    }

    grid.finish();
}
