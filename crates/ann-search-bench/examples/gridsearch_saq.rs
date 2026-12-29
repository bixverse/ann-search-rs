//! SAQ across its three indices: exhaustive, IVF and the quantised HNSW.
//!
//! `bits` is the average bits per dimension the segment plan spends. The
//! exhaustive and IVF indices keep a vector store and are shown with and
//! without a rerank; the HNSW drops the vectors and answers from the codes.

mod commons;

use ann_search_rs::prelude::*;
use ann_search_rs::*;
use clap::Parser;
use commons::*;
use tempfile::TempDir;

/// Average bits per dimension swept by every index.
const BITS: [f32; 3] = [2.0, 4.0, 8.0];

/// Rerank factors; `None` returns the SAQ estimates.
const RERANK: [Option<usize>; 3] = [None, Some(10), Some(20)];

/// Label for a rerank factor, `0` for none.
fn rf_label(rf: Option<usize>) -> String {
    rf.map_or("0".to_string(), |f| f.to_string())
}

fn main() {
    let cli = Cli::parse();
    let seed = cli.seed as usize;
    let mut grid = Gridsearch::new(&cli);

    for bits in BITS {
        let temp_dir = TempDir::new().unwrap();
        println!("Building exhaustive SAQ index (bits={bits})...");
        let (idx, build_ms) = timed(|| {
            build_exhaustive_index_saq(
                grid.data.as_ref(),
                Some(SaqParams::new(bits, true)),
                &cli.distance,
                seed,
                true,
                Some(temp_dir.path()),
                StoreEncoding::Full,
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let size_mb = to_mb(idx.memory_usage_bytes());

        for rf in RERANK {
            grid.query(
                format!("ExhaustiveSAQ-b{bits}-rf{} (query)", rf_label(rf)),
                build_ms,
                size_mb,
                |q| {
                    query_exhaustive_index_saq(q, &idx, cli.k, rf, false, Verbosity::Quiet).unwrap()
                },
            );
        }
        grid.self_query(
            format!("ExhaustiveSAQ-b{bits} (self)"),
            build_ms,
            size_mb,
            || {
                query_exhaustive_index_saq_self(&idx, cli.k, Some(10), false, Verbosity::Quiet)
                    .unwrap()
            },
        );
    }

    let nlist = (cli.n_samples as f32).sqrt() as usize;
    for bits in BITS {
        let temp_dir = TempDir::new().unwrap();
        println!("Building IVF-SAQ index (nlist={nlist}, bits={bits})...");
        let (idx, build_ms) = timed(|| {
            build_ivf_index_saq(
                grid.data.as_ref(),
                Some(nlist),
                None,
                Some(SaqParams::new(bits, true)),
                &cli.distance,
                seed,
                true,
                Some(temp_dir.path()),
                StoreEncoding::Full,
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let size_mb = to_mb(idx.memory_usage_bytes());

        for nprobe in nprobe_values(nlist) {
            for rf in RERANK {
                grid.query(
                    format!(
                        "IVF-SAQ-nl{nlist}-b{bits}-np{nprobe}-rf{} (query)",
                        rf_label(rf)
                    ),
                    build_ms,
                    size_mb,
                    |q| {
                        query_ivf_index_saq(
                            q,
                            &idx,
                            cli.k,
                            Some(nprobe),
                            rf,
                            false,
                            Verbosity::Quiet,
                        )
                        .unwrap()
                    },
                );
            }
        }
        let nprobe_self = (nlist as f32 * 2.0).sqrt() as usize;
        grid.self_query(
            format!("IVF-SAQ-nl{nlist}-b{bits} (self)"),
            build_ms,
            size_mb,
            || {
                query_ivf_index_saq_self(
                    &idx,
                    cli.k,
                    Some(nprobe_self),
                    Some(10),
                    false,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );
    }

    // HNSW over SAQ codes. The graph is linked on exact distances and the
    // vectors are then dropped, so `bits` moves accuracy and size together
    // without touching the topology.
    let ef_construction = 200;
    for m in [16usize, 32] {
        for bits in BITS {
            println!("Building HNSW-SAQ index (m={m}, ef_c={ef_construction}, bits={bits})...");
            let (idx, build_ms) = timed(|| {
                build_hnsw_saq_index(
                    grid.data.as_ref(),
                    m,
                    ef_construction,
                    &cli.distance,
                    Some(SaqParams::new(bits, true)),
                    None,
                    None,
                    seed,
                    Verbosity::Quiet,
                )
                .unwrap()
            });
            let size_mb = to_mb(idx.memory_usage_bytes());

            for ef in [1, 2, 4, 8].map(|mult| cli.k * mult) {
                grid.query(
                    format!("HnswSAQ-m{m}-b{bits}-ef{ef} (query)"),
                    build_ms,
                    size_mb,
                    |q| query_hnsw_saq_index(q, &idx, cli.k, ef, false, Verbosity::Quiet).unwrap(),
                );
            }
            grid.self_query(
                format!("HnswSAQ-m{m}-b{bits} (self)"),
                build_ms,
                size_mb,
                || query_hnsw_saq_self(&idx, cli.k, cli.k * 4, false, Verbosity::Quiet).unwrap(),
            );
        }
    }

    grid.print(&format!(
        "{}k samples, {}D - SAQ (exhaustive, IVF and HNSW)",
        cli.n_samples / 1000,
        cli.dim
    ));
}
