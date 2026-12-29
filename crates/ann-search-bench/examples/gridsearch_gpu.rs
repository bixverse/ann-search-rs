mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    // GPU Exhaustive
    println!("Building GPU exhaustive index (WGPU)...");
    let device: cubecl::wgpu::WgpuDevice = Default::default();

    let (gpu_exhaustive_idx, build_time) = timed(|| {
        build_exhaustive_index_gpu::<f32>(
            grid.data.as_ref(),
            &cli.distance,
            device.clone().into(),
            Verbosity::Quiet,
        )
        .unwrap()
    });
    let index_size_mb = to_mb(gpu_exhaustive_idx.memory_usage_bytes());

    grid.query("GPU-Exhaustive (query)", build_time, index_size_mb, |q| {
        query_exhaustive_index_gpu(q, &gpu_exhaustive_idx, cli.k, true, Verbosity::Quiet).unwrap()
    });

    grid.self_query("GPU-Exhaustive (self)", build_time, index_size_mb, || {
        query_exhaustive_index_gpu_self(&gpu_exhaustive_idx, cli.k, true, Verbosity::Quiet).unwrap()
    });

    println!("-----------------------------");

    // IVF GPU with various nlist/nprobe combinations
    for nlist in nlist_values(&cli) {
        println!("Building IVF-GPU index (nlist={})...", nlist);
        let (ivf_gpu_idx, build_time) = timed(|| {
            build_ivf_index_gpu::<f32>(
                grid.data.as_ref(),
                Some(nlist),
                None,
                &cli.distance,
                cli.seed as usize,
                Verbosity::Quiet,
                device.clone().into(),
            )
            .unwrap()
        });

        let index_size_mb = to_mb(ivf_gpu_idx.memory_usage_bytes().0);

        for nprobe in nprobe_values(nlist) {
            // External query
            grid.query(
                format!("IVF-GPU-nl{}-np{} (query)", nlist, nprobe),
                build_time,
                index_size_mb,
                |q| {
                    query_ivf_index_gpu(
                        q,
                        &ivf_gpu_idx,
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
            format!("IVF-GPU-nl{} (self)", nlist),
            build_time,
            index_size_mb,
            || {
                query_ivf_index_gpu_self(
                    &ivf_gpu_idx,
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
        "{}k samples, {}D (CPU vs GPU Exhaustive vs IVF-GPU)",
        cli.n_samples / 1000,
        cli.dim
    ));
}
