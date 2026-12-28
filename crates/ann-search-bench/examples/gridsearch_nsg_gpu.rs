mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    let device: cubecl::wgpu::WgpuDevice = Default::default();

    let knn_k: usize = 32;

    println!("Building GPU kNN graph (k={})...", knn_k);
    let (knn_gpu, knn_build_ms) = timed(|| {
        build_knn_graph_gpu::<f32>(
            grid.data.as_ref(),
            &cli.distance,
            Some(knn_k),
            Some(knn_k),
            None,
            None,
            None,
            None,
            None,
            cli.seed as usize,
            Verbosity::Quiet,
            device.clone().into(),
        )
        .unwrap()
    });
    // println!("GPU kNN graph built in {:.2} ms", knn_build_ms);
    // println!("-----------------------------");

    let build_params: &[(usize, usize)] = &[
        (24, 50),
        (24, 100),
        (24, 150),
        (32, 50),
        (32, 100),
        (32, 150),
        (48, 50),
        (48, 100),
        (48, 150),
    ];
    let c_cap: usize = 500;
    let ef_search_values: &[Option<usize>] = &[Some(50), None, Some(150)];

    for &(r, l_build) in build_params {
        println!(
            "Building NSG index from GPU kNN (R={}, L_build={})...",
            r, l_build
        );

        let (nsg_idx, nsg_build_ms) = timed(|| {
            build_nsg_from_gpu_knn(
                &knn_gpu,
                r,
                l_build,
                c_cap,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let build_time = knn_build_ms + nsg_build_ms;

        let index_size_mb = to_mb(nsg_idx.memory_usage_bytes());

        for &ef_search in ef_search_values {
            let ef_label = ef_search
                .map(|e| e.to_string())
                .unwrap_or("auto".to_string());
            grid.query(
                format!("NSG-GPU-R{}-L{}-ef{} (query)", r, l_build, ef_label),
                build_time,
                index_size_mb,
                |q| query_nsg_index(q, &nsg_idx, cli.k, ef_search, true, Verbosity::Quiet).unwrap(),
            );
        }

        grid.self_query(
            format!("NSG-GPU-R{}-L{} (self)", r, l_build),
            build_time,
            index_size_mb,
            || query_nsg_self(&nsg_idx, cli.k, None, true, Verbosity::Quiet).unwrap(),
        );
    }

    grid.finish();
}
