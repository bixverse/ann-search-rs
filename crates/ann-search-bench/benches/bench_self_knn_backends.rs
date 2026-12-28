//! Build plus self-kNN on a raw f32 file, CPU against wgpu against MLX, for
//! the exhaustive, IVF and NN-Descent paths. Every method is scored on the
//! same evenly spaced rows against an exact CPU search.
//!
//! Exhaustive methods only search `--n-query` evenly spaced rows against the
//! whole database, the full self-kNN is quadratic.
//!
//! Run with:
//! cargo run -p ann-search-bench --example bench_self_knn_backends --release \
//!   --features gpu,mlx -- --file pca30.f32 --dim 30 --n-rows 1000000 \
//!   --methods ivf-wgpu,ivf-mlx,nnd-cpu,nnd-wgpu,nnd-mlx --reps 3

use ann_search_rs::prelude::*;
use ann_search_rs::utils::verbosity::Verbosity;
use ann_search_rs::*;
use clap::Parser;
use cubecl::wgpu::WgpuDevice;
use rayon::prelude::*;
use std::time::Instant;

/// Command line.
#[derive(Parser)]
struct Args {
    /// Raw little-endian f32 file, row-major, `n * dim` values
    #[arg(long)]
    file: String,
    /// Features per row
    #[arg(long)]
    dim: usize,
    /// Evenly spaced rows of the file to keep; all when absent
    #[arg(long)]
    n_rows: Option<usize>,
    /// Neighbours per row, self included
    #[arg(long, default_value_t = 15)]
    k: usize,
    /// Distance metric
    #[arg(long, default_value = "euclidean")]
    distance: String,
    /// Any of `{exh,ivf,nnd}-{cpu,wgpu,mlx}` and `cnnd-{wgpu,mlx}`, the
    /// clustered NN-Descent
    #[arg(long, value_delimiter = ',')]
    methods: Vec<String>,
    /// Probed cells for the IVF methods; the index default when absent
    #[arg(long)]
    nprobe: Option<usize>,
    /// Clusters of the clustered methods; planned from the device when absent
    #[arg(long)]
    clusters: Option<usize>,
    /// Clusters each point joins at most, clustered methods only
    #[arg(long, default_value_t = 2)]
    n_assign: usize,
    /// Working degree of the GPU NN-Descent methods; derived from `k` when
    /// absent
    #[arg(long)]
    build_k: Option<usize>,
    /// Queries of the exhaustive methods
    #[arg(long, default_value_t = 32_768)]
    n_query: usize,
    /// Rows scored for recall
    #[arg(long, default_value_t = 2_000)]
    n_eval: usize,
    /// Timed repetitions
    #[arg(long, default_value_t = 1)]
    reps: usize,
    /// Print the timed stages of every build and query
    #[arg(long)]
    detailed: bool,
}

/// `m` evenly spaced row ids out of `n`.
///
/// ### Params
///
/// * `n` - Rows available
/// * `m` - Rows wanted
///
/// ### Returns
///
/// `min(n, m)` ascending ids
fn spaced(n: usize, m: usize) -> Vec<usize> {
    let m = m.min(n);
    (0..m).map(|i| i * n / m).collect()
}

/// Copy the given rows of a row-major matrix.
///
/// ### Params
///
/// * `data` - Row-major values
/// * `dim` - Features per row
/// * `rows` - Rows to copy
///
/// ### Returns
///
/// The rows, row-major
fn gather(data: &[f32], dim: usize, rows: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(rows.len() * dim);
    for &r in rows {
        out.extend_from_slice(&data[r * dim..(r + 1) * dim]);
    }
    out
}

/// Slice the scored rows out of a flat graph.
///
/// ### Params
///
/// * `graph` - Flat kNN graph
/// * `rows` - Rows to keep
///
/// ### Returns
///
/// Neighbours per kept row
fn graph_rows(graph: &KnnGraph<f32>, rows: &[usize]) -> Vec<Vec<usize>> {
    rows.iter()
        .map(|&i| {
            graph.indices[i * graph.k..(i + 1) * graph.k]
                .iter()
                .map(|&j| j as usize)
                .collect()
        })
        .collect()
}

fn main() {
    let args = Args::parse();
    let (dim, k, metric) = (args.dim, args.k, args.distance.as_str());
    let verbosity = if args.detailed {
        Verbosity::Detailed
    } else {
        Verbosity::Quiet
    };

    let bytes = std::fs::read(&args.file).expect("could not read --file");
    let mut data: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect();
    drop(bytes);
    if let Some(r) = args.n_rows {
        data = gather(&data, dim, &spaced(data.len() / dim, r));
    }
    let n = data.len() / dim;
    let mat = (data.as_slice(), n, dim);
    println!("{n} x {dim}, k = {k}, {metric}");

    let eval_rows = spaced(n, args.n_eval);
    let eval = gather(&data, dim, &eval_rows);
    let exact = build_exhaustive_index(mat, metric, Verbosity::Quiet);
    let truth = query_exhaustive_index(
        (eval.as_slice(), eval_rows.len(), dim),
        &exact,
        k,
        false,
        Verbosity::Quiet,
    )
    .unwrap()
    .0;
    drop(exact);

    // The scored rows lead, so exhaustive results line up with `truth`
    let mut query = eval.clone();
    query.extend(gather(
        &data,
        dim,
        &spaced(n, args.n_query.saturating_sub(eval_rows.len())),
    ));
    let n_query = query.len() / dim;
    let queries = (query.as_slice(), n_query, dim);

    println!(
        "{:<10} {:>4} {:>9} {:>9} {:>9} {:>8} {:>10}",
        "method", "rep", "build s", "query s", "total s", "recall", "queries"
    );
    for method in &args.methods {
        for rep in 0..args.reps.max(1) {
            let device = || WgpuDevice::default().into();
            let t = Instant::now();
            let (build, found, done) = match method.as_str() {
                "exh-wgpu" => {
                    let index = build_exhaustive_index_gpu::<f32>(mat, metric, device(), verbosity)
                        .unwrap();
                    let build = t.elapsed();
                    let res =
                        query_exhaustive_index_gpu(queries, &index, k, false, verbosity).unwrap();
                    (build, res.0, t.elapsed())
                }
                #[cfg(mlx_available)]
                "exh-mlx" => {
                    let index = build_exhaustive_index_mlx(mat, metric, verbosity).unwrap();
                    let build = t.elapsed();
                    let res =
                        query_exhaustive_index_mlx(queries, &index, k, false, verbosity).unwrap();
                    (build, res.0, t.elapsed())
                }
                "exh-cpu" => {
                    let index = build_exhaustive_index(mat, metric, verbosity);
                    let build = t.elapsed();
                    let res = query_exhaustive_index(queries, &index, k, false, verbosity).unwrap();
                    (build, res.0, t.elapsed())
                }
                "ivf-cpu" => {
                    let index = build_ivf_index(mat, None, None, metric, 42, verbosity).unwrap();
                    let build = t.elapsed();
                    let res = query_ivf_self(&index, k, args.nprobe, false, verbosity).unwrap();
                    let done = t.elapsed();
                    (build, pick(res.0, &eval_rows), done)
                }
                "ivf-wgpu" => {
                    let index = build_ivf_index_gpu::<f32>(
                        mat,
                        None,
                        None,
                        metric,
                        42,
                        verbosity,
                        device(),
                    )
                    .unwrap();
                    let build = t.elapsed();
                    let res =
                        query_ivf_index_gpu_self(&index, k, args.nprobe, None, false, verbosity)
                            .unwrap();
                    let done = t.elapsed();
                    (build, pick(res.0, &eval_rows), done)
                }
                #[cfg(mlx_available)]
                "ivf-mlx" => {
                    let index =
                        build_ivf_index_mlx(mat, None, None, metric, 42, verbosity).unwrap();
                    let build = t.elapsed();
                    let res =
                        query_ivf_index_mlx_self(&index, k, args.nprobe, None, false, verbosity)
                            .unwrap();
                    let done = t.elapsed();
                    (build, pick(res.0, &eval_rows), done)
                }
                "nnd-cpu" => {
                    let p = NNDescentKnnParams::new(k - 1, None, None, None, 0.001, true, false);
                    let g = build_knn_graph_nndescent(mat, metric, Some(p), 42, verbosity).unwrap();
                    let done = t.elapsed();
                    (done, graph_rows(&g, &eval_rows), done)
                }
                "nnd-wgpu" => {
                    let p = gpu::nndescent_gpu::NNDescentGpuKnnParams::new(
                        k - 1,
                        args.build_k,
                        None,
                        None,
                        None,
                        None,
                        None,
                        true,
                        false,
                    );
                    let g = build_knn_graph_nndescent_gpu::<f32>(
                        mat,
                        metric,
                        Some(p),
                        None,
                        42,
                        verbosity,
                        device(),
                    )
                    .unwrap();
                    let done = t.elapsed();
                    (done, graph_rows(&g, &eval_rows), done)
                }
                #[cfg(mlx_available)]
                "nnd-mlx" => {
                    let g = build_knn_graph_mlx(
                        mat,
                        metric,
                        Some(k - 1),
                        args.build_k,
                        None,
                        None,
                        None,
                        None,
                        None,
                        42,
                        verbosity,
                    )
                    .unwrap();
                    let done = t.elapsed();
                    let res = g.extract_knn(None, true, false).0;
                    (done, pick(res, &eval_rows), done)
                }
                "cnnd-wgpu" => {
                    let p = gpu::clustered_nndescent_gpu::ClusteredBuildParams {
                        n_clusters: args.clusters,
                        n_assign: args.n_assign,
                        ..Default::default()
                    };
                    let g = build_clustered_knn_graph_gpu::<f32>(
                        mat,
                        metric,
                        Some(k - 1),
                        args.build_k,
                        None,
                        None,
                        None,
                        None,
                        None,
                        Some(p),
                        42,
                        verbosity,
                        device(),
                    )
                    .unwrap();
                    let done = t.elapsed();
                    let res = g.extract_knn(None, true, false).0;
                    (done, pick(res, &eval_rows), done)
                }
                #[cfg(mlx_available)]
                "cnnd-mlx" => {
                    let p = mlx::clustered_nndescent_mlx::ClusteredBuildParamsMlx {
                        n_clusters: args.clusters,
                        n_assign: args.n_assign,
                        ..Default::default()
                    };
                    let g = build_clustered_knn_graph_mlx(
                        mat,
                        metric,
                        Some(k - 1),
                        args.build_k,
                        None,
                        None,
                        None,
                        None,
                        None,
                        Some(p),
                        42,
                        verbosity,
                    )
                    .unwrap();
                    let done = t.elapsed();
                    let res = g.extract_knn(None, true, false).0;
                    (done, pick(res, &eval_rows), done)
                }
                other => {
                    println!("[WARNING] Unknown or unavailable method {other}, skipped");
                    break;
                }
            };
            println!(
                "{:<10} {:>4} {:>9.3} {:>9.3} {:>9.3} {:>8.4} {:>10}",
                method,
                rep,
                build.as_secs_f64(),
                (done - build).as_secs_f64(),
                done.as_secs_f64(),
                recall(&found, &truth, &eval, &data, dim, metric == "cosine", k),
                if method.starts_with("exh") {
                    n_query
                } else {
                    n
                }
            );
        }
    }
}

/// Keep the scored rows of a full self-kNN result.
///
/// ### Params
///
/// * `found` - Neighbours of every row
/// * `rows` - Rows to keep
///
/// ### Returns
///
/// Neighbours per kept row
fn pick(mut found: Vec<Vec<usize>>, rows: &[usize]) -> Vec<Vec<usize>> {
    rows.iter()
        .map(|&i| std::mem::take(&mut found[i]))
        .collect()
}

/// Share of found neighbours at most as far as the exact k-th one.
///
/// Scored on distances rather than ids, so any choice among tied neighbours
/// counts. A repeated id counts once.
///
/// ### Params
///
/// * `found` - Neighbours, the scored rows first
/// * `truth` - Exact neighbours of the scored rows
/// * `eval` - The scored rows, row-major
/// * `data` - The indexed rows, row-major
/// * `dim` - Features per row
/// * `cosine` - Cosine instead of squared Euclidean distances
/// * `k` - Neighbours per row
///
/// ### Returns
///
/// Recall@k
fn recall(
    found: &[Vec<usize>],
    truth: &[Vec<usize>],
    eval: &[f32],
    data: &[f32],
    dim: usize,
    cosine: bool,
    k: usize,
) -> f64 {
    let hits: usize = found
        .par_iter()
        .zip(truth)
        .zip(eval.par_chunks_exact(dim))
        .map(|((f, t), q)| {
            let dist = |i: usize| -> f64 {
                let row = &data[i * dim..(i + 1) * dim];
                let sum = |a: &[f32], b: &[f32], g: fn(f64, f64) -> f64| -> f64 {
                    a.iter().zip(b).map(|(&x, &y)| g(x as f64, y as f64)).sum()
                };
                if cosine {
                    let norms = sum(q, q, |x, y| x * y) * sum(row, row, |x, y| x * y);
                    1.0 - sum(q, row, |x, y| x * y) / norms.sqrt()
                } else {
                    sum(q, row, |x, y| (x - y) * (x - y))
                }
            };
            // Slack for the f32 rounding the indices rank with
            let kth = t.iter().map(|&i| dist(i)).fold(0.0, f64::max) * (1.0 + 1e-6);
            let mut ids = f.clone();
            ids.sort_unstable();
            ids.dedup();
            ids.iter().filter(|&&i| dist(i) <= kth).count().min(k)
        })
        .sum();
    hits as f64 / (truth.len() * k) as f64
}
