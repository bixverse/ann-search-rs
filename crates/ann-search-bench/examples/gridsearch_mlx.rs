mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    // MLX Exhaustive
    println!("Building MLX exhaustive index (MLX)...");

    let (mlx_exhaustive_idx, build_time) = timed(|| {
        build_exhaustive_index_mlx(grid.data.as_ref(), &cli.distance, Verbosity::Quiet).unwrap()
    });
    let index_size_mb = to_mb(mlx_exhaustive_idx.memory_usage_bytes());

    grid.query("MLX-Exhaustive (query)", build_time, index_size_mb, |q| {
        query_exhaustive_index_mlx(q, &mlx_exhaustive_idx, cli.k, true, Verbosity::Quiet).unwrap()
    });

    grid.self_query("MLX-Exhaustive (self)", build_time, index_size_mb, || {
        query_exhaustive_index_mlx_self(&mlx_exhaustive_idx, cli.k, true, Verbosity::Quiet).unwrap()
    });

    println!("-----------------------------");

    // IVF GPU with various nlist/nprobe combinations
    for nlist in nlist_values(&cli) {
        println!("Building IVF-MLX index (nlist={})...", nlist);
        let (ivf_mlx_idx, build_time) = timed(|| {
            build_ivf_index_mlx(
                grid.data.as_ref(),
                Some(nlist),
                None,
                &cli.distance,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(ivf_mlx_idx.memory_usage_bytes().0);

        for nprobe in nprobe_values(nlist) {
            // External query
            grid.query(
                format!("IVF-MLX-nl{}-np{} (query)", nlist, nprobe),
                build_time,
                index_size_mb,
                |q| {
                    query_ivf_index_mlx(
                        q,
                        &ivf_mlx_idx,
                        cli.k,
                        Some(nprobe),
                        None,
                        true,
                        Verbosity::Quiet,
                    )
                    .unwrap()
                },
            );
        }

        // Self-query
        let nprobe_self = (nlist as f32 * 2.0).sqrt() as usize;
        grid.self_query(
            format!("IVF-MLX-nl{} (self)", nlist),
            build_time,
            index_size_mb,
            || {
                query_ivf_index_mlx_self(
                    &ivf_mlx_idx,
                    cli.k,
                    Some(nprobe_self),
                    None,
                    true,
                    Verbosity::Quiet,
                )
                .unwrap()
            },
        );
    }

    grid.print(&format!(
        "{}k samples, {}D (CPU vs MLX Exhaustive vs IVF-MLX)",
        cli.n_samples / 1000,
        cli.dim
    ));
}
