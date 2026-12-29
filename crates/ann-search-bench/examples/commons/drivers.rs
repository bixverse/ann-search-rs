//! Helpers for the drivers in `benches/`.

use super::{generate_data, matrix_to_flat, Cli};
use ann_search_rs::{build_exhaustive_index, query_exhaustive_index, Verbosity};
use std::path::Path;
use std::time::Instant;

/// Number of warm runs timed after the cold one.
const WARM_RUNS: usize = 3;

/// Time a cold call then `WARM_RUNS` warm ones, keeping the last result.
///
/// ### Params
///
/// * `f` - The query to time
///
/// ### Returns
///
/// `(cold ms, best warm ms, neighbours)`
pub fn time_cold_warm(mut f: impl FnMut() -> Vec<Vec<usize>>) -> (f64, f64, Vec<Vec<usize>>) {
    let start = Instant::now();
    let mut res = f();
    let cold = start.elapsed().as_secs_f64() * 1e3;
    let mut warm = f64::INFINITY;
    for _ in 0..WARM_RUNS {
        let start = Instant::now();
        res = f();
        warm = warm.min(start.elapsed().as_secs_f64() * 1e3);
    }
    (cold, warm, res)
}

/// Read a `[rows, cols]`-headed binary file.
///
/// ### Params
///
/// * `path` - File to read
///
/// ### Returns
///
/// `(raw little-endian words, rows, cols)`
pub fn read_bin(path: &Path) -> (Vec<u32>, usize, usize) {
    let bytes = std::fs::read(path).expect("readable dataset file");
    let words: Vec<u32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let (rows, cols) = (words[0] as usize, words[1] as usize);
    (words[2..].to_vec(), rows, cols)
}

/// Recall@k against the first k ground-truth ids.
///
/// ### Params
///
/// * `truth` - Ground-truth ids, `cols` per row
/// * `cols` - Width of the ground-truth rows
/// * `found` - Returned neighbours per query
/// * `k` - Neighbours compared
///
/// ### Returns
///
/// Mean recall
pub fn recall_flat(truth: &[u32], cols: usize, found: &[Vec<usize>], k: usize) -> f64 {
    let hits: usize = found
        .iter()
        .enumerate()
        .map(|(i, row)| {
            let t = &truth[i * cols..i * cols + k];
            row.iter()
                .take(k)
                .filter(|&&j| t.contains(&(j as u32)))
                .count()
        })
        .sum();
    hits as f64 / (found.len() * k) as f64
}

/// Generate the synthetic data, or read raw vectors from a file.
///
/// ### Params
///
/// * `cli` - Data options. With a file, `n_samples` caps the rows read and
///   `dim` is their length
/// * `data_file` - Row-major little-endian `f32`, no header
///
/// ### Returns
///
/// `(row-major data, rows, dim)`
pub fn load_flat(cli: &Cli, data_file: Option<&str>) -> (Vec<f32>, usize, usize) {
    let Some(path) = data_file else {
        return matrix_to_flat(generate_data(cli).0.as_ref());
    };
    let bytes = std::fs::read(path).expect("could not read --data-file");
    let mut flat: Vec<f32> = bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    let n = cli.n_samples.min(flat.len() / cli.dim);
    flat.truncate(n * cli.dim);
    (flat, n, cli.dim)
}

/// Pick evenly spaced rows as queries and find their exact neighbours.
///
/// ### Params
///
/// * `data` - `(row-major data, rows, dim)`
/// * `cli` - Supplies `k` and the distance
/// * `n_probes` - Number of queries
///
/// ### Returns
///
/// `(queries, number of queries, exact neighbours)`
pub fn probe_set(
    data: (&[f32], usize, usize),
    cli: &Cli,
    n_probes: usize,
) -> (Vec<f32>, usize, Vec<Vec<usize>>) {
    let (flat, n, dim) = data;
    let queries: Vec<f32> = (0..n)
        .step_by((n / n_probes).max(1))
        .take(n_probes)
        .flat_map(|i| &flat[i * dim..(i + 1) * dim])
        .copied()
        .collect();
    let n_probes = queries.len() / dim;

    let start = Instant::now();
    let exhaustive = build_exhaustive_index(data, &cli.distance, Verbosity::Quiet);
    let (truth, _) = query_exhaustive_index(
        (&queries[..], n_probes, dim),
        &exhaustive,
        cli.k,
        false,
        Verbosity::Quiet,
    )
    .expect("exhaustive query failed");
    println!(
        "Ground truth for {n_probes} probes: {:.2?}",
        start.elapsed()
    );
    (queries, n_probes, truth)
}
