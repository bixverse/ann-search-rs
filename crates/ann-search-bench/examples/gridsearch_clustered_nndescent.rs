//! Clustered against unbatched GPU NN-Descent builds, scored without the
//! self-match, which the GPU builders drop.

mod commons;

use ann_search_rs::gpu::clustered_nndescent_gpu::ClusteredBuildParams;
use ann_search_rs::gpu::nndescent_gpu::KnnGraphGpu;
use ann_search_rs::utils::nndescent_utils::SENTINEL_PID;
use ann_search_rs::*;
use clap::Parser;
use commons::knn_graph::*;
use commons::*;

/// Cluster counts swept over the batched build.
const CLUSTER_SWEEP: &[usize] = &[1, 2, 4, 8, 16];

/// Fraction of the dataset used to train the batching centroids.
const SAMPLE_FRAC: f32 = 0.1;

/// Clusters each point joins. Overlap is what stitches the batch boundaries
/// back together, so 1 is the pessimistic case rather than the sane one.
const N_ASSIGN: usize = 2;

/// Check and score one build.
///
/// ### Params
///
/// * `n_clusters` - Cluster count, `None` for the unbatched build
/// * `graph` - The GPU-built kNN graph
/// * `build_time_ms` - Build time in ms
/// * `truth` - Exact neighbours, self removed
/// * `k` - Neighbours scored per row
///
/// ### Returns
///
/// The table row
fn score(
    n_clusters: Option<usize>,
    graph: &KnnGraphGpu<f32>,
    build_time_ms: f64,
    truth: &[Vec<usize>],
    k: usize,
) -> ClusterResult {
    let label = n_clusters.map_or("unbatched".to_string(), |c| format!("clustered, c={c}"));
    let filled = graph
        .knn_graph
        .iter()
        .filter(|&&(pid, _)| pid as usize != SENTINEL_PID)
        .count();
    let expected = graph.n * graph.k;
    check_fill(&label, filled, expected);
    let recall_at_k = calculate_recall(truth, &graph.extract_knn(None, false, false).0, k);
    println!(
        "Built in {:.2} ms, converged={}, Recall@{} {:.4}",
        build_time_ms, graph.converged, k, recall_at_k
    );
    ClusterResult {
        method: format!("NNDescent-GPU ({label})"),
        n_clusters,
        build_time_ms,
        recall_at_k,
        filled,
        expected,
    }
}

fn main() {
    let cli = Cli::parse();
    let seed = cli.seed as usize;
    let data = banner_and_data(&cli);

    println!("Self-querying exhaustive index (ground truth)...");
    let exhaustive_idx = build_exhaustive_index(data.as_ref(), &cli.distance, Verbosity::Quiet);
    let (truth, _) =
        query_exhaustive_self(&exhaustive_idx, cli.k + 1, false, Verbosity::Quiet).unwrap();
    let truth = drop_self_matches(&truth, cli.k);
    let device: cubecl::wgpu::WgpuDevice = Default::default();

    println!("Building unbatched GPU kNN graph (k={})...", cli.k);
    let (graph, build_ms) = timed(|| {
        build_knn_graph_gpu::<f32>(
            data.as_ref(),
            &cli.distance,
            Some(cli.k),
            None,
            None,
            None,
            None,
            None,
            None,
            seed,
            Verbosity::Normal,
            device.clone().into(),
        )
        .unwrap()
    });
    let mut results = vec![score(None, &graph, build_ms, &truth, cli.k)];

    for &n_clusters in CLUSTER_SWEEP.iter().filter(|&&c| c <= data.nrows()) {
        println!(
            "Building clustered GPU kNN graph (k={}, n_clusters={}, n_assign={})...",
            cli.k, n_clusters, N_ASSIGN
        );
        let params = ClusteredBuildParams::new(Some(n_clusters), SAMPLE_FRAC, N_ASSIGN, None);
        let (graph, build_ms) = timed(|| {
            build_clustered_knn_graph_gpu::<f32>(
                data.as_ref(),
                &cli.distance,
                Some(cli.k),
                None,
                None,
                None,
                None,
                None,
                None,
                Some(params),
                seed,
                Verbosity::Normal,
                device.clone().into(),
            )
            .unwrap()
        });
        results.push(score(Some(n_clusters), &graph, build_ms, &truth, cli.k));
    }

    print_cluster_results(
        &format!(
            "{}k samples, {}D, k={} (clustered vs unbatched GPU NN-Descent)",
            cli.n_samples / 1000,
            cli.dim,
            cli.k
        ),
        &results,
    );
}
