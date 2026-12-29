//! Compares the quantised HNSW against the full-precision one at matched
//! build parameters.
//!
//! Both indices are built and queried over the same data with the same
//! `(M, ef_construction, ef_search)` grid, so the columns differ only by what
//! the graph stores and how it measures distance. Recall is against an
//! exhaustive search. `DistRat` compares the *exact* distance to whatever the
//! index returned against the exact distance to the true neighbours, so the
//! quantised rows measure retrieval quality on the same footing as the float
//! ones rather than the codec's distance bias.

mod commons;

use ann_search_rs::prelude::UniformQuantParams;
use ann_search_rs::*;
use clap::Parser;
use commons::*;

/// Tail-trim fractions to compare. Zero is the pyglass default for 8-bit;
/// the non-zero settings are what the shared scale wants when a handful of
/// points sit far out in one dimension.
const DROP_RATIOS: [f64; 3] = [0.0, 1e-3, 1e-2];

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    // The same codec the graph uses, scanned exhaustively. Recall here is the
    // ceiling the quantised HNSW rows below are working against: anything they
    // lose beyond this is the graph, anything they lose up to it is the codec.
    println!("Building exhaustive SQ8 index...");
    let (sq8_idx, build_time_sq8) = timed(|| {
        build_exhaustive_sq8_index(grid.data.as_ref(), &cli.distance, None, Verbosity::Quiet)
            .unwrap()
    });
    let size_sq8 = to_mb(sq8_idx.memory_usage_bytes());

    grid.query("Exhaustive-SQ8 (query)", build_time_sq8, size_sq8, |q| {
        query_exhaustive_sq8_index(q, &sq8_idx, cli.k, false, Verbosity::Quiet).unwrap()
    });

    println!("-----------------------------");

    let build_params = [(16, 100), (16, 200), (24, 200), (32, 200)];
    let ef_search_values = [50, 100, 200];

    // Full-precision baseline at the same grid
    for (m, ef_construction) in build_params {
        println!("Building HNSW index (M={m}, ef_construction={ef_construction})...");
        let (hnsw_idx, build_time) = timed(|| {
            build_hnsw_index(
                grid.data.as_ref(),
                m,
                ef_construction,
                &cli.distance,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let index_size_mb = to_mb(hnsw_idx.memory_usage_bytes());

        for ef_search in ef_search_values {
            grid.query(
                format!("HNSW-M{m}-ef{ef_construction}-s{ef_search} (query)"),
                build_time,
                index_size_mb,
                |q| {
                    query_hnsw_index(q, &hnsw_idx, cli.k, ef_search, true, Verbosity::Quiet)
                        .unwrap()
                },
            );
        }

        grid.self_query(
            format!("HNSW-M{m}-ef{ef_construction} (self)"),
            build_time,
            index_size_mb,
            || query_hnsw_self(&hnsw_idx, cli.k, 100, true, Verbosity::Quiet).unwrap(),
        );
    }

    println!("-----------------------------");

    // Quantised, same grid
    for (m, ef_construction) in build_params {
        println!("Building HNSW-SQ8U index (M={m}, ef_construction={ef_construction})...");
        let (idx, build_time) = timed(|| {
            build_hnsw_sq8u_index(
                grid.data.as_ref(),
                m,
                ef_construction,
                &cli.distance,
                cli.seed as usize,
                None,
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let index_size_mb = to_mb(idx.memory_usage_bytes());

        for ef_search in ef_search_values {
            grid.query(
                format!("HNSW-SQ8U-M{m}-ef{ef_construction}-s{ef_search} (query)"),
                build_time,
                index_size_mb,
                |q| {
                    query_hnsw_sq8u_index(q, &idx, cli.k, ef_search, false, Verbosity::Quiet)
                        .unwrap()
                },
            );
        }

        grid.self_query(
            format!("HNSW-SQ8U-M{m}-ef{ef_construction} (self)"),
            build_time,
            index_size_mb,
            || query_hnsw_sq8u_self(&idx, cli.k, 100, false, Verbosity::Quiet).unwrap(),
        );
    }

    println!("-----------------------------");

    // What the tail trim buys. One fixed graph setting, calibration varied:
    // a shared scale means the widest dimension sets the resolution for all of
    // them, so this is the knob that decides how much of the code range the
    // bulk of the data actually gets.
    let (m, ef_construction) = (16, 200);
    for drop_ratio in DROP_RATIOS {
        println!("Building HNSW-SQ8U index (drop_ratio={drop_ratio})...");
        let params = UniformQuantParams::new(drop_ratio, None, cli.seed as usize);
        let (idx, build_time) = timed(|| {
            build_hnsw_sq8u_index(
                grid.data.as_ref(),
                m,
                ef_construction,
                &cli.distance,
                cli.seed as usize,
                Some(params),
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let index_size_mb = to_mb(idx.memory_usage_bytes());
        grid.query(
            format!("HNSW-SQ8U-drop{drop_ratio} (query)"),
            build_time,
            index_size_mb,
            |q| query_hnsw_sq8u_index(q, &idx, cli.k, 100, false, Verbosity::Quiet).unwrap(),
        );
    }

    grid.finish();
}
