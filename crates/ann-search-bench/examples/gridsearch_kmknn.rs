mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    for nlist in nlist_values(&cli) {
        println!("Building kMkNN index (nlist={})...", nlist);
        let (kmknn_idx, build_time) = timed(|| {
            build_kmknn_index(
                grid.data.as_ref(),
                &cli.distance,
                Some(nlist),
                None,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(kmknn_idx.memory_usage_bytes());

        // kMkNN is exact: recall below 1.0 is a regression
        grid.query(
            format!("kMkNN-nl{} (query)", nlist),
            build_time,
            index_size_mb,
            |q| query_kmknn_index(q, &kmknn_idx, cli.k, true, Verbosity::Quiet).unwrap(),
        );

        grid.self_query(
            format!("kMkNN-nl{} (self)", nlist),
            build_time,
            index_size_mb,
            || query_kmknn_self(&kmknn_idx, cli.k, true, Verbosity::Quiet).unwrap(),
        );
    }

    grid.finish();
}
