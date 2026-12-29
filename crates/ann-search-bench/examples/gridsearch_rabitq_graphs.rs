//! Compares the two RaBitQ graph indices against each other.
//!
//! Both walk a graph, and both estimate with RaBitQ codes, but they spend
//! memory in opposite directions. QG keeps the float vectors and stores every
//! vertex's code once per in-edge, so it computes exact distances for the
//! vertices it pops. The quantised HNSW drops the vectors entirely and holds
//! one multi-bit code per vertex, so it answers from the codes alone and the
//! `ex_bits` width is what buys accuracy back.
//!
//! The column to read across the two is `index_size_mb` at matched recall.

mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    let ef_values = [cli.k, cli.k * 2, cli.k * 4, cli.k * 8];
    let ef_self = cli.k * 4;

    println!("-----------------------------");

    // QG: Vamana carrying its neighbours' one-bit codes, float vectors kept.
    // `l_build` sets the second Vamana pass only; the first runs at the crate
    // default, which is deliberately narrow.
    for degree in [32usize, 64] {
        for l_build in [64usize, 128] {
            println!(
                "Building QG index (degree={}, l_build={})...",
                degree, l_build
            );
            let (qg_idx, build_time) = timed(|| {
                build_qg_index(
                    grid.data.as_ref(),
                    degree,
                    l_build,
                    None,
                    1.2,
                    1.2,
                    &cli.distance,
                    cli.seed as usize,
                    Verbosity::Quiet,
                )
                .unwrap()
            });
            let index_size_mb = to_mb(qg_idx.memory_usage_bytes());

            for &ef in &ef_values {
                grid.query(
                    format!("QG-d{}-l{}-ef{} (query)", degree, l_build, ef),
                    build_time,
                    index_size_mb,
                    |q| query_qg_index(q, &qg_idx, cli.k, ef, false, Verbosity::Quiet).unwrap(),
                );
            }

            grid.self_query(
                format!("QG-d{}-l{} (self)", degree, l_build),
                build_time,
                index_size_mb,
                || query_qg_self(&qg_idx, cli.k, ef_self, false, Verbosity::Quiet).unwrap(),
            );
        }
    }

    println!("-----------------------------");

    // Quantised HNSW over RaBitQ+ codes. The graph is linked on exact
    // distances and the vectors are then dropped, so `ex_bits` moves accuracy
    // and size together without touching the topology.
    let ef_construction = 200;

    for m in [16usize, 32] {
        for ex_bits in [1usize, 3, 5, 8] {
            println!(
                "Building HNSW-RaBitQ index (m={}, ef_c={}, ex_bits={})...",
                m, ef_construction, ex_bits
            );
            let (hnsw_idx, build_time) = timed(|| {
                build_hnsw_rabitq_index(
                    grid.data.as_ref(),
                    m,
                    ef_construction,
                    &cli.distance,
                    ex_bits,
                    None,
                    None,
                    cli.seed as usize,
                    Verbosity::Quiet,
                )
                .unwrap()
            });
            let index_size_mb = to_mb(hnsw_idx.memory_usage_bytes());

            for &ef in &ef_values {
                grid.query(
                    format!("HnswRaBitQ-m{}-ex{}-ef{} (query)", m, ex_bits, ef),
                    build_time,
                    index_size_mb,
                    |q| {
                        query_hnsw_rabitq_index(q, &hnsw_idx, cli.k, ef, false, Verbosity::Quiet)
                            .unwrap()
                    },
                );
            }

            grid.self_query(
                format!("HnswRaBitQ-m{}-ex{} (self)", m, ex_bits),
                build_time,
                index_size_mb,
                || {
                    query_hnsw_rabitq_self(&hnsw_idx, cli.k, ef_self, false, Verbosity::Quiet)
                        .unwrap()
                },
            );
        }
    }

    grid.print(&format!(
        "{}k samples, {}D - RaBitQ graph indices",
        cli.n_samples / 1000,
        cli.dim
    ));
}
