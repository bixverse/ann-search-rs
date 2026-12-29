mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;
use tempfile::TempDir;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    // RaBitQ exhaustive benchmark with reranking
    let temp_dir = TempDir::new().unwrap();
    // `None` is the bound-gated rerank: exact distances only where the
    // estimate's error bound cannot rule a candidate out.
    let rerank_factors = [Some(5), Some(10), Some(20), None];

    println!("Building RaBitQ exhaustive index with reranking...");
    let (rabitq_idx, build_time) = timed(|| {
        build_exhaustive_index_rabitq(
            grid.data.as_ref(),
            None,
            0,
            &cli.distance,
            cli.seed as usize,
            true,
            Some(temp_dir.path()),
            StoreEncoding::Full,
            Verbosity::Quiet,
        )
        .unwrap()
    });
    let index_size_mb = to_mb(rabitq_idx.memory_usage_bytes());

    grid.query(
        "ExhaustiveRaBitQ-rf0 (query)",
        build_time,
        index_size_mb,
        |q| {
            query_exhaustive_index_rabitq(
                q,
                &rabitq_idx,
                cli.k,
                None,
                false,
                None,
                false,
                Verbosity::Quiet,
            )
            .unwrap()
        },
    );

    for &rerank_factor in &rerank_factors {
        grid.query(
            format!("ExhaustiveRaBitQ-rf{} (query)", rf_label(rerank_factor)),
            build_time,
            index_size_mb,
            |q| {
                query_exhaustive_index_rabitq(
                    q,
                    &rabitq_idx,
                    cli.k,
                    None,
                    true,
                    rerank_factor,
                    false,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );
    }

    grid.self_query("ExhaustiveRaBitQ (self)", build_time, index_size_mb, || {
        query_exhaustive_index_rabitq_self(
            &rabitq_idx,
            cli.k,
            None,
            Some(10),
            false,
            Verbosity::Quiet,
        )
        .unwrap()
    });

    println!("-----------------------------");

    let rerank_factors = [Some(10), Some(20), None];

    for nlist in nlist_values(&cli) {
        let temp_dir = TempDir::new().unwrap();

        println!("Building IVF-RaBitQ index (nlist={})...", nlist);
        let (ivf_rabitq_idx, build_time) = timed(|| {
            build_ivf_index_rabitq(
                grid.data.as_ref(),
                Some(nlist),
                None,
                0,
                &cli.distance,
                cli.seed as usize,
                true,
                Some(temp_dir.path()),
                StoreEncoding::Full,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(ivf_rabitq_idx.memory_usage_bytes());

        // Query benchmarks without reranking
        for nprobe in nprobe_values(nlist) {
            grid.query(
                format!("IVF-RaBitQ-nl{}-np{}-rf0 (query)", nlist, nprobe),
                build_time,
                index_size_mb,
                |q| {
                    query_ivf_index_rabitq(
                        q,
                        &ivf_rabitq_idx,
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
            for &rerank_factor in &rerank_factors {
                grid.query(
                    format!(
                        "IVF-RaBitQ-nl{}-np{}-rf{} (query)",
                        nlist,
                        nprobe,
                        rf_label(rerank_factor)
                    ),
                    build_time,
                    index_size_mb,
                    |q| {
                        query_ivf_index_rabitq(
                            q,
                            &ivf_rabitq_idx,
                            cli.k,
                            Some(nprobe),
                            true,
                            rerank_factor,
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
            format!("IVF-RaBitQ-nl{} (self)", nlist),
            build_time,
            index_size_mb,
            || {
                query_ivf_index_rabitq_self(
                    &ivf_rabitq_idx,
                    cli.k,
                    Some(nprobe_self),
                    None,
                    false,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );
    }

    // Store-free multi-bit codes: candidates the one-bit bound cannot rule
    // out are re-scored on the wider code instead of read from disk.
    let nlist = (cli.n_samples as f32).sqrt() as usize;
    for ex_bits in [2, 4, 8] {
        println!(
            "Building IVF-RaBitQ index (nlist={}, ex_bits={})...",
            nlist, ex_bits
        );
        let (ivf_rabitq_idx, build_time) = timed(|| {
            build_ivf_index_rabitq(
                grid.data.as_ref(),
                Some(nlist),
                None,
                ex_bits,
                &cli.distance,
                cli.seed as usize,
                false,
                None::<&std::path::Path>,
                StoreEncoding::Full,
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let index_size_mb = to_mb(ivf_rabitq_idx.memory_usage_bytes());

        for nprobe in [
            (nlist as f32).sqrt() as usize,
            (nlist as f32 * 2.0).sqrt() as usize,
        ] {
            if nprobe == 0 {
                continue;
            }
            grid.query(
                format!("IVF-RaBitQ-nl{}-ex{}-np{} (query)", nlist, ex_bits, nprobe),
                build_time,
                index_size_mb,
                |q| {
                    query_ivf_index_rabitq(
                        q,
                        &ivf_rabitq_idx,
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
    }

    grid.print(&format!(
        "{}k samples, {}D - RaBitQ (IVF and exhaustive)",
        cli.n_samples / 1000,
        cli.dim
    ));
}

/// Label for a rerank factor in the results table, `B` for the bound-gated
/// rerank.
fn rf_label(rerank_factor: Option<usize>) -> String {
    rerank_factor.map_or("B".to_string(), |f| f.to_string())
}
