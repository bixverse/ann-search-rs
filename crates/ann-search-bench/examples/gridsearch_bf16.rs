mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    println!("Building exhaustive index (BF16 quantised)...");
    let (exhaustive_idx_bf16, build_time) = timed(|| {
        build_exhaustive_bf16_index(grid.data.as_ref(), &cli.distance, Verbosity::Quiet).unwrap()
    });

    let index_size_mb = to_mb(exhaustive_idx_bf16.memory_usage_bytes());

    grid.query("Exhaustive-BF16 (query)", build_time, index_size_mb, |q| {
        query_exhaustive_bf16_index(q, &exhaustive_idx_bf16, cli.k, false, Verbosity::Quiet)
            .unwrap()
    });

    // Exhaustive self-query benchmark
    grid.self_query("Exhaustive-BF16 (self)", build_time, index_size_mb, || {
        query_exhaustive_bf16_self(&exhaustive_idx_bf16, cli.k, false, Verbosity::Quiet).unwrap()
    });

    println!("-----------------------------");

    for nlist in nlist_values(&cli) {
        println!("Building IVF-BF16 index (nlist={})...", nlist);
        let (ivf_bf16_idx, build_time) = timed(|| {
            build_ivf_bf16_index(
                grid.data.as_ref(),
                Some(nlist),
                None,
                &cli.distance,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(ivf_bf16_idx.memory_usage_bytes());

        // Query benchmarks
        for nprobe in nprobe_values(nlist) {
            grid.query(
                format!("IVF-BF16-nl{}-np{} (query)", nlist, nprobe),
                build_time,
                index_size_mb,
                |q| {
                    query_ivf_bf16_index(
                        q,
                        &ivf_bf16_idx,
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
            format!("IVF-BF16-nl{} (self)", nlist),
            build_time,
            index_size_mb,
            || {
                query_ivf_bf16_self(
                    &ivf_bf16_idx,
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
