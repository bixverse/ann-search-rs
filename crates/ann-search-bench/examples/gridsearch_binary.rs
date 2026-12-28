mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;
use tempfile::TempDir;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    // Binary exhaustive benchmarks - increase bits if higher dimensionality
    // is used
    // `sign` always emits `dim` bits and ignores the value passed alongside it,
    // so it is reported next to the projection methods rather than swept
    let n_bits_values = if cli.dim <= 128 {
        vec![
            (256, "random"),
            (256, "pca"),
            (512, "random"),
            (512, "pca"),
            (cli.dim, "sign"),
        ]
    } else {
        vec![
            (256, "random"),
            (256, "pca"),
            (512, "random"),
            (512, "pca"),
            (1024, "random"),
            (1024, "pca"),
            (cli.dim, "sign"),
        ]
    };
    let rerank_factors = [10, 20];

    for (n_bits, init) in &n_bits_values {
        let temp_dir = TempDir::new().unwrap();

        println!(
            "Building binary exhaustive index (n_bits={}, init={})...",
            n_bits, init
        );
        let (binary_idx, build_time) = timed(|| {
            build_exhaustive_index_binary(
                grid.data.as_ref(),
                *n_bits,
                cli.seed as usize,
                init,
                &cli.distance,
                true,
                Some(temp_dir.path()),
                StoreEncoding::Full,
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let index_size_mb = to_mb(binary_idx.memory_usage_bytes());

        // Query without reranking
        grid.query(
            format!("ExhaustiveBinary-{}-{}_no_rr (query)", n_bits, init),
            build_time,
            index_size_mb,
            |q| {
                query_exhaustive_index_binary(
                    q,
                    &binary_idx,
                    cli.k,
                    false,
                    None,
                    false,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );

        // Query with reranking
        for &rerank_factor in &rerank_factors {
            grid.query(
                format!(
                    "ExhaustiveBinary-{}-{}-rf{} (query)",
                    n_bits, init, rerank_factor
                ),
                build_time,
                index_size_mb,
                |q| {
                    query_exhaustive_index_binary(
                        q,
                        &binary_idx,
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

        grid.self_query(
            format!("ExhaustiveBinary-{}-{} (self)", n_bits, init),
            build_time,
            index_size_mb,
            || {
                query_exhaustive_index_binary_self(
                    &binary_idx,
                    cli.k,
                    Some(10),
                    false,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );
    }

    println!("-----------------------------");

    // IVF binary benchmarks
    for (n_bits, init) in n_bits_values {
        for nlist in nlist_values(&cli) {
            let temp_dir = TempDir::new().unwrap();

            println!(
                "Building IVF binary index (n_bits={}, nlist={}, init={})...",
                n_bits, nlist, init
            );
            let (ivf_binary_idx, build_time) = timed(|| {
                build_ivf_index_binary(
                    grid.data.as_ref(),
                    init,
                    n_bits,
                    Some(nlist),
                    None,
                    &cli.distance,
                    cli.seed as usize,
                    true,
                    Some(temp_dir.path()),
                    StoreEncoding::Full,
                    Verbosity::Quiet,
                )
                .unwrap()
            });
            let index_size_mb = to_mb(ivf_binary_idx.memory_usage_bytes());

            // Query without reranking
            for nprobe in nprobe_values(nlist) {
                grid.query(
                    format!(
                        "IVF-Binary-{}-nl{}-np{}-rf0-{} (query)",
                        n_bits, nlist, nprobe, init
                    ),
                    build_time,
                    index_size_mb,
                    |q| {
                        query_ivf_index_binary(
                            q,
                            &ivf_binary_idx,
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

            // Query with reranking
            for nprobe in nprobe_values(nlist) {
                for &rerank_factor in &rerank_factors {
                    grid.query(
                        format!(
                            "IVF-Binary-{}-nl{}-np{}-rf{}-{} (query)",
                            n_bits, nlist, nprobe, rerank_factor, init
                        ),
                        build_time,
                        index_size_mb,
                        |q| {
                            query_ivf_index_binary(
                                q,
                                &ivf_binary_idx,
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

            grid.self_query(
                format!("IVF-Binary-{}-nl{}-{} (self)", n_bits, nlist, init),
                build_time,
                index_size_mb,
                || {
                    query_ivf_index_binary_self(
                        &ivf_binary_idx,
                        cli.k,
                        Some((nlist as f32).sqrt() as usize),
                        Some(10),
                        false,
                        Verbosity::Quiet,
                    )
                    .unwrap()
                },
            );
        }
    }

    grid.print(&format!(
        "{}k samples, {}D - Binary Quantisation",
        cli.n_samples / 1000,
        cli.dim
    ));
}
