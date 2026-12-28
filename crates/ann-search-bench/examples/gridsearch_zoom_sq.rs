//! ZoomSQ8 (cell-residual 8-bit codes, one step per cell) against the
//! global-grid 8-bit codecs it is meant to replace: IVF-ZoomSQ8 next to
//! IVF-SQ8 over the same `nprobe` grid, HNSW-ZoomSQ8 (float and `i16` query)
//! next to HNSW-SQ8U over the same `ef_search` grid. `DistRat` is computed
//! from exact distances to whatever each index returned.

mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;
use thousands::*;

fn main() {
    let cli = Cli::parse();
    let (k, seed) = (cli.k, cli.seed as usize);
    let mut grid = Gridsearch::with_options(
        &cli,
        GridOptions {
            baseline_rows: false,
            ..Default::default()
        },
    );

    // IVF: global grid vs cell grid at the same cells and probes
    let nlist = (cli.n_samples as f64).sqrt() as usize;

    println!("Building IVF-SQ8 and IVF-ZoomSQ8 indices (nlist={nlist})...");
    let (sq8, b_sq8) = timed(|| {
        build_ivf_sq8_index(
            grid.data.as_ref(),
            Some(nlist),
            None,
            &cli.distance,
            seed,
            None,
            Verbosity::Quiet,
        )
        .unwrap()
    });
    let s_sq8 = to_mb(sq8.memory_usage_bytes());
    let (zoom, b_zoom) = timed(|| {
        build_ivf_zoom_sq8_index(
            grid.data.as_ref(),
            Some(nlist),
            None,
            &cli.distance,
            seed,
            None,
            Verbosity::Quiet,
        )
        .unwrap()
    });
    let s_zoom = to_mb(zoom.memory_usage_bytes());
    println!(
        "  escapes: {}",
        zoom.n_escapes().separate_with_underscores()
    );

    for nprobe in [5, 10, 20, (nlist as f64).sqrt() as usize * 2] {
        grid.query(
            format!("IVF-SQ8-nl{nlist}-np{nprobe} (query)"),
            b_sq8,
            s_sq8,
            |q| query_ivf_sq8_index(q, &sq8, k, Some(nprobe), false, Verbosity::Quiet).unwrap(),
        );
        grid.query(
            format!("IVF-ZoomSQ8-nl{nlist}-np{nprobe} (query)"),
            b_zoom,
            s_zoom,
            |q| {
                query_ivf_zoom_sq8_index(q, &zoom, k, Some(nprobe), false, Verbosity::Quiet)
                    .unwrap()
            },
        );
    }
    grid.self_query(format!("IVF-SQ8-nl{nlist} (self)"), b_sq8, s_sq8, || {
        query_ivf_sq8_self(&sq8, k, None, false, Verbosity::Quiet).unwrap()
    });
    grid.self_query(
        format!("IVF-ZoomSQ8-nl{nlist} (self)"),
        b_zoom,
        s_zoom,
        || query_ivf_zoom_sq8_self(&zoom, k, None, false, Verbosity::Quiet).unwrap(),
    );

    // HNSW: same graph settings, three codecs
    let (m, ef_construction) = (16, 200);
    let ef_search_values = [50, 100, 200];

    println!("Building HNSW-SQ8U index (M={m}, ef_construction={ef_construction})...");
    let (sq8u, b) = timed(|| {
        build_hnsw_sq8u_index(
            grid.data.as_ref(),
            m,
            ef_construction,
            &cli.distance,
            seed,
            None,
            Verbosity::Quiet,
        )
        .unwrap()
    });
    let s = to_mb(sq8u.memory_usage_bytes());
    for ef in ef_search_values {
        grid.query(format!("HNSW-SQ8U-M{m}-s{ef} (query)"), b, s, |q| {
            query_hnsw_sq8u_index(q, &sq8u, k, ef, false, Verbosity::Quiet).unwrap()
        });
    }
    grid.self_query(format!("HNSW-SQ8U-M{m} (self)"), b, s, || {
        query_hnsw_sq8u_self(&sq8u, k, 100, false, Verbosity::Quiet).unwrap()
    });
    drop(sq8u);

    for int_query in [false, true] {
        let tag = if int_query { "i16" } else { "f32" };
        println!("Building HNSW-ZoomSQ8 index (M={m}, ef_construction={ef_construction}, {tag} query)...");
        let (idx, b) = timed(|| {
            build_hnsw_zoom_sq_index(
                grid.data.as_ref(),
                m,
                ef_construction,
                &cli.distance,
                None,
                None,
                int_query,
                seed,
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let s = to_mb(idx.memory_usage_bytes());
        for ef in ef_search_values {
            grid.query(
                format!("HNSW-ZoomSQ8-{tag}-M{m}-s{ef} (query)"),
                b,
                s,
                |q| query_hnsw_zoom_sq_index(q, &idx, k, ef, false, Verbosity::Quiet).unwrap(),
            );
        }
        grid.self_query(format!("HNSW-ZoomSQ8-{tag}-M{m} (self)"), b, s, || {
            query_hnsw_zoom_sq_self(&idx, k, 100, false, Verbosity::Quiet).unwrap()
        });
    }

    grid.finish();
}
