mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;
use tempfile::TempDir;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    let bit_widths = [2usize, 4];
    let rerank_factors = [5usize, 10, 20];

    for bits in bit_widths {
        let temp_dir = TempDir::new().unwrap();


        println!("Building TurboQuant exhaustive index (bits={})...", bits);
        let (tq_idx, build_time) = timed(|| {
            build_exhaustive_index_turboquant(
                grid.data.as_ref(),
                &cli.distance,
                bits,
                cli.seed as usize,
                true,
                Some(temp_dir.path()),
                StoreEncoding::Full,
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let index_size_mb = to_mb(tq_idx.memory_usage_bytes());

        // Approximate query, no reranking.
        grid.query(
            format!("ExhaustiveTQ-b{}-rf0 (query)", bits),
            build_time,
            index_size_mb,
            |q| {
                query_exhaustive_index_turboquant(
                    q,
                    &tq_idx,
                    cli.k,
                    false,
                    None,
                    false,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );

        // Approximate query, with exact reranking.
        for &rerank_factor in &rerank_factors {
            grid.query(
                format!("ExhaustiveTQ-b{}-rf{} (query)", bits, rerank_factor),
                build_time,
                index_size_mb,
                |q| {
                    query_exhaustive_index_turboquant(
                        q,
                        &tq_idx,
                        cli.k,
                        true,
                        Some(rerank_factor),
                        false,
                        Verbosity::Quiet,
                    )
                    .unwrap()
                },
            );
        }

        // Self-query: full kNN graph with reranking.
        grid.self_query(
            format!("ExhaustiveTQ-b{} (self)", bits),
            build_time,
            index_size_mb,
            || {
                query_exhaustive_index_turboquant_self(
                    &tq_idx,
                    cli.k,
                    Some(20),
                    false,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );

        println!("-----------------------------");
    }

    // -------------------------------------------------------------------
    // IVF-TurboQuant: sweep over bits, nlist, and nprobe
    // -------------------------------------------------------------------
    let ivf_bit_widths = [2usize, 4];
    let ivf_rerank_factors = [10usize, 20];

    for bits in ivf_bit_widths {
        for nlist in nlist_values(&cli) {
            let temp_dir = TempDir::new().unwrap();

            println!(
                "Building IVF-TurboQuant index (bits={}, nlist={})...",
                bits, nlist
            );
            let (ivf_tq_idx, build_time) = timed(|| {
                build_ivf_index_turboquant(
                    grid.data.as_ref(),
                    Some(nlist),
                    None,
                    &cli.distance,
                    bits,
                    cli.seed as usize,
                    true,
                    Some(temp_dir.path()),
                    StoreEncoding::Full,
                    Verbosity::Quiet,
                )
                .unwrap()
            });
            let index_size_mb = to_mb(ivf_tq_idx.memory_usage_bytes());

            // Query benchmarks without reranking
            for nprobe in nprobe_values(nlist) {
                grid.query(
                    format!("IVF-TQ-b{}-nl{}-np{}-rf0 (query)", bits, nlist, nprobe),
                    build_time,
                    index_size_mb,
                    |q| {
                        query_ivf_index_turboquant(
                            q,
                            &ivf_tq_idx,
                            cli.k,
                            Some(nprobe),
                            false,
                            None,
                            false,
                            Verbosity::Quiet,
                        )
                        .unwrap()
                    },
                );
            }

            // Query benchmarks with reranking
            for nprobe in nprobe_values(nlist) {
                for &rerank_factor in &ivf_rerank_factors {
                    grid.query(
                        format!(
                            "IVF-TQ-b{}-nl{}-np{}-rf{} (query)",
                            bits, nlist, nprobe, rerank_factor
                        ),
                        build_time,
                        index_size_mb,
                        |q| {
                            query_ivf_index_turboquant(
                                q,
                                &ivf_tq_idx,
                                cli.k,
                                Some(nprobe),
                                true,
                                Some(rerank_factor),
                                false,
                                Verbosity::Quiet,
                            )
                            .unwrap()
                        },
                    );
                }
            }

            // Self-query benchmark with reranking
            let nprobe_self = (nlist as f32 * 2.0).sqrt() as usize;
            grid.self_query(
                format!("IVF-TQ-b{}-nl{} (self)", bits, nlist),
                build_time,
                index_size_mb,
                || {
                    query_ivf_index_turboquant_self(
                        &ivf_tq_idx,
                        cli.k,
                        Some(nprobe_self),
                        None,
                        false,
                        Verbosity::Quiet,
                    )
                    .unwrap()
                },
            );

            println!("-----------------------------");
        }
    }

    grid.print(&format!(
        "{}k samples, {}D - TurboQuant + IVF",
        cli.n_samples / 1000,
        cli.dim
    ));
}
