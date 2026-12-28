mod commons;
use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    let m_values: Vec<usize> = if cli.dim > 256 {
        vec![16, 32, 64, 128]
    } else if cli.dim > 128 {
        vec![16, 32, 64]
    } else {
        vec![8, 16]
    };

    // PQ Exhaustive query benchmark
    for m in &m_values {
        if cli.dim % m != 0 {
            continue;
        }
        println!("Building exhaustive OPQ index with m={}...", m);
        let (exhaustive_opq_idx, build_time) = timed(|| {
            build_exhaustive_opq_index(
                grid.data.as_ref(),
                *m,
                None,
                None,
                &cli.distance,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(exhaustive_opq_idx.memory_usage_bytes());

        // query
        grid.query(
            format!("Exhaustive-OPQ-m{} (query)", m),
            build_time,
            index_size_mb,
            |q| {
                query_exhaustive_opq_index(q, &exhaustive_opq_idx, cli.k, false, Verbosity::Quiet)
                    .unwrap()
            },
        );

        // self
        grid.self_query(
            format!("Exhaustive-OPQ-m{} (self)", m),
            build_time,
            index_size_mb,
            || {
                query_exhaustive_opq_index_self(&exhaustive_opq_idx, cli.k, false, Verbosity::Quiet)
                    .unwrap()
            },
        );
    }

    println!("-----------------------------------------------------------------------------------------------");

    for nlist in nlist_values(&cli) {
        for m in &m_values {
            if cli.dim % m != 0 {
                continue;
            }

            println!("Building IVF-OPQ index (nlist={}, m={})...", nlist, m);
            let (ivf_opq_idx, build_time) = timed(|| {
                build_ivf_opq_index(
                    grid.data.as_ref(),
                    Some(nlist),
                    *m,
                    None,
                    None,
                    None,
                    &cli.distance,
                    cli.seed as usize,
                    Verbosity::Quiet,
                )
                .unwrap()
            });

            let index_size_mb = to_mb(ivf_opq_idx.memory_usage_bytes());

            // Query benchmarks
            for nprobe in nprobe_values(nlist) {
                grid.query(
                    format!("IVF-OPQ-nl{}-m{}-np{} (query)", nlist, m, nprobe),
                    build_time,
                    index_size_mb,
                    |q| {
                        query_ivf_opq_index(
                            q,
                            &ivf_opq_idx,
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
                format!("IVF-OPQ-nl{}-m{} (self)", nlist, m),
                build_time,
                index_size_mb,
                || {
                    query_ivf_opq_index_self(
                        &ivf_opq_idx,
                        cli.k,
                        Some(nprobe_self),
                        false,
                        Verbosity::Quiet,
                    )
                    .unwrap()
                },
            );
        }
    }

    grid.finish();
}
