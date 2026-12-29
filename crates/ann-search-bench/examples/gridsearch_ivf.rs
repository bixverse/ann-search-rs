mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    for nlist in nlist_values(&cli) {
        println!("Building IVF index (nlist={})...", nlist);
        let (ivf_idx, build_time) = timed(|| {
            build_ivf_index(
                grid.data.as_ref(),
                Some(nlist),
                None,
                &cli.distance,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(ivf_idx.memory_usage_bytes());

        // Query benchmarks
        for nprobe in nprobe_values(nlist) {
            grid.query(
                format!("IVF-nl{}-np{} (query)", nlist, nprobe),
                build_time,
                index_size_mb,
                |q| {
                    query_ivf_index(q, &ivf_idx, cli.k, Some(nprobe), true, Verbosity::Quiet)
                        .unwrap()
                },
            );
        }

        // Self-query benchmark
        let nprobe_self = (nlist as f32 * 2.0).sqrt() as usize;
        grid.self_query(
            format!("IVF-nl{} (self)", nlist),
            build_time,
            index_size_mb,
            || query_ivf_self(&ivf_idx, cli.k, Some(nprobe_self), true, Verbosity::Quiet).unwrap(),
        );
    }

    grid.finish();
}
