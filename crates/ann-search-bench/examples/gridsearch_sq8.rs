mod commons;
use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    // Exhaustive SQ8 query benchmark
    println!("Building exhaustive SQ8 index...");
    let (exhaustive_sq8_idx, build_time_sq8) = timed(|| {
        build_exhaustive_sq8_index(grid.data.as_ref(), &cli.distance, None, Verbosity::Quiet)
            .unwrap()
    });

    let index_size_mb_sq8 = to_mb(exhaustive_sq8_idx.memory_usage_bytes());

    grid.query(
        "Exhaustive-SQ8 (query)",
        build_time_sq8,
        index_size_mb_sq8,
        |q| {
            query_exhaustive_sq8_index(q, &exhaustive_sq8_idx, cli.k, false, Verbosity::Quiet)
                .unwrap()
        },
    );

    // Exhaustive SQ8 self-query benchmark
    grid.self_query(
        "Exhaustive-SQ8 (self)",
        build_time_sq8,
        index_size_mb_sq8,
        || query_exhaustive_sq8_self(&exhaustive_sq8_idx, cli.k, false, Verbosity::Quiet).unwrap(),
    );

    println!("-----------------------------------------------------------------------------------------------");

    for nlist in nlist_values(&cli) {
        println!("Building IVF-SQ8 index (nlist={})...", nlist);
        let (ivf_sq8_idx, build_time) = timed(|| {
            build_ivf_sq8_index(
                grid.data.as_ref(),
                Some(nlist),
                None,
                &cli.distance,
                cli.seed as usize,
                None,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(ivf_sq8_idx.memory_usage_bytes());

        // Query benchmarks
        for nprobe in nprobe_values(nlist) {
            grid.query(
                format!("IVF-SQ8-nl{}-np{} (query)", nlist, nprobe),
                build_time,
                index_size_mb,
                |q| {
                    query_ivf_sq8_index(
                        q,
                        &ivf_sq8_idx,
                        cli.k,
                        Some(nprobe),
                        false,
                        Verbosity::Quiet,
                    )
                    .unwrap()
                },
            );
        }

        // Self-query benchmark
        let nprobe_self = (nlist as f32 * 2.0).sqrt() as usize;
        grid.self_query(
            format!("IVF-SQ8-nl{} (self)", nlist),
            build_time,
            index_size_mb,
            || {
                query_ivf_sq8_self(
                    &ivf_sq8_idx,
                    cli.k,
                    Some(nprobe_self),
                    false,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );
    }

    grid.finish();
}
