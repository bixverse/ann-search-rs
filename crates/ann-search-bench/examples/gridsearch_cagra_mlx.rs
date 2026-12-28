mod commons;

use ann_search_rs::prelude::*;
use ann_search_rs::*;
use clap::Parser;
use commons::*;

/// Beam search settings for one width, `None` for the library defaults.
fn search_params(beam_width: Option<usize>) -> Option<CagraMlxSearchParams> {
    beam_width.map(|bw| CagraMlxSearchParams::new(Some(bw), Some(bw * 3), None, None, None))
}

fn main() {
    let cli = Cli::parse();
    let seed = cli.seed as usize;
    let mut grid = Gridsearch::with_options(
        &cli,
        GridOptions {
            n_query: cli.n_samples / 10,
            label_prefix: "CPU-",
            ..Default::default()
        },
    );

    println!("Building MLX exhaustive index...");
    let (ex_idx, build_ms) = timed(|| {
        build_exhaustive_index_mlx(grid.data.as_ref(), &cli.distance, Verbosity::Quiet).unwrap()
    });
    let size_mb = to_mb(ex_idx.memory_usage_bytes());
    grid.query("MLX-Exhaustive (query)", build_ms, size_mb, |q| {
        query_exhaustive_index_mlx(q, &ex_idx, cli.k, true, Verbosity::Quiet).unwrap()
    });
    grid.self_query("MLX-Exhaustive (self)", build_ms, size_mb, || {
        query_exhaustive_index_mlx_self(&ex_idx, cli.k, true, Verbosity::Quiet).unwrap()
    });

    // The first entry is the library default
    let beam_widths = [None, Some(16), Some(30), Some(48), Some(64)];
    let label = |bw: Option<usize>| bw.map_or("auto".to_string(), |b| format!("bw{}", b));

    println!("Building MLX NNDescent/CAGRA index...");
    let (nnd_idx, build_ms) = timed(|| {
        build_nndescent_index_mlx(
            grid.data.as_ref(),
            &cli.distance,
            Some(cli.k),
            None,
            Some(20),
            None,
            Some(0.0005),
            None,
            Some(1),
            seed,
            Verbosity::Quiet,
        )
        .unwrap()
    });
    let size_mb = to_mb(nnd_idx.memory_usage_bytes());
    for bw in beam_widths {
        grid.query(
            format!("CAGRA-{} (query)", label(bw)),
            build_ms,
            size_mb,
            |q| {
                query_nndescent_index_mlx(
                    q,
                    &nnd_idx,
                    cli.k,
                    search_params(bw),
                    true,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );
        grid.self_query(
            format!("CAGRA-{} (self)", label(bw)),
            build_ms,
            size_mb,
            || {
                query_nndescent_index_mlx_self(
                    &nnd_idx,
                    cli.k,
                    search_params(bw),
                    true,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );
    }

    // PiPNN graph (built on the CPU), same beam search on the device
    println!("Building MLX PiPNN index...");
    let (pipnn_idx, build_ms) = timed(|| {
        build_pipnn_index_mlx(
            grid.data.as_ref(),
            None,
            &cli.distance,
            seed,
            Verbosity::Quiet,
        )
        .unwrap()
    });
    let size_mb = to_mb(pipnn_idx.memory_usage_bytes());
    for bw in beam_widths {
        grid.query(
            format!("PiPNN-{} (query)", label(bw)),
            build_ms,
            size_mb,
            |q| {
                query_pipnn_index_mlx(
                    q,
                    &pipnn_idx,
                    cli.k,
                    search_params(bw),
                    true,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );
        grid.self_query(
            format!("PiPNN-{} (self)", label(bw)),
            build_ms,
            size_mb,
            || {
                query_pipnn_index_mlx_self(
                    &pipnn_idx,
                    cli.k,
                    search_params(bw),
                    true,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );
    }

    grid.print(&format!(
        "{}k samples, {}D (Exhaustive vs CAGRA and PiPNN beam search)",
        cli.n_samples / 1000,
        cli.dim
    ));
}
