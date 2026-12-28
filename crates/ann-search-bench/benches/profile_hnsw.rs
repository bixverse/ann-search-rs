//! Profile the HNSW build and query paths, and trace the recall-vs-time frontier.
//!
//! Three modes. `build` times the build alone, one config, no recall, which is
//! what you want under `samply`. `query` builds once and then times a probe set
//! at a single `ef_search`. `frontier` builds once and sweeps `ef_search`,
//! emitting `(recall, microseconds per query)` pairs.
//!
//! The frontier is the mode that answers "are we behind FAISS". A config-matched
//! table cannot: FAISS stops on `count_below(d0) >= efSearch` whereas this crate
//! uses the textbook `dist > threshold`, so the same `ef` buys a different amount
//! of work in each. Only recall against wall-clock is comparable.
//!
//! ```bash
//! cargo run --release --example profile_hnsw -- --n-samples 150000 --dim 32
//! cargo run --release --example profile_hnsw -- --mode frontier
//! cargo run --release --example profile_hnsw -- \
//!     --data-file /path/pca_f32.bin --n-samples 2857393 --dim 32 --mode frontier
//! samply record ./target/release/examples/profile_hnsw --mode build --no-recall
//! ```

#[path = "../examples/commons/mod.rs"]
mod commons;

use std::time::Instant;

use ann_search_rs::Verbosity;
use ann_search_rs::{build_hnsw_index, query_hnsw_index};
use clap::Parser;
use commons::drivers::*;
use commons::*;
use thousands::*;

/// Number of held-out rows used to estimate recall against exhaustive truth.
///
/// Exhaustive search is `O(n)` per probe, so this stays modest. 10 000 probes is
/// enough to separate a 0.95 graph from a 0.96 one and, at ~10 threads, long
/// enough that the query timing is not dominated by rayon start-up.
const RECALL_PROBES: usize = 10_000;

/// `ef_search` values swept by `--mode frontier` when none are given.
const DEFAULT_EF_SWEEP: &str = "10,16,24,32,48,64,100,150,200";

/// CLI for the profiler.
#[derive(Parser)]
#[command(about = "HNSW build/query profile and recall-vs-time frontier")]
struct Args {
    /// Synthetic data, metric, `k` and seed
    #[command(flatten)]
    base: Cli,

    /// What to profile: build, query or frontier
    #[arg(long, default_value = "build")]
    mode: String,

    /// Read row-major little-endian f32 from this file instead of generating
    #[arg(long)]
    data_file: Option<String>,

    /// Base connectivity parameter
    #[arg(long, default_value_t = 16)]
    m: usize,

    /// Size of the dynamic candidate list during construction
    #[arg(long, default_value_t = 200)]
    ef_construction: usize,

    /// Search budget for `--mode query` and for the build-mode recall check
    #[arg(long, default_value_t = 100)]
    ef_search: usize,

    /// Comma-separated `ef_search` values for `--mode frontier`
    #[arg(long, value_delimiter = ',', default_value = DEFAULT_EF_SWEEP)]
    ef_search_sweep: Vec<usize>,

    /// Rows probed for recall and for the query timing
    #[arg(long, default_value_t = RECALL_PROBES)]
    n_probes: usize,

    /// Skip the recall check and only report the build time
    #[arg(long, default_value_t = false)]
    no_recall: bool,

    /// Repeat the build this many times and report each timing
    #[arg(long, default_value_t = 1)]
    repeats: usize,

    /// Repeat each timed query sweep point this many times, keeping the best
    #[arg(long, default_value_t = 3)]
    query_repeats: usize,
}

fn main() {
    let cli = Args::parse();

    let (flat, n, dim) = load_flat(&cli.base, cli.data_file.as_deref());

    println!("-----------------------------");
    println!(
        "HNSW {} profile: {} samples, {} dim, {} dist, {} threads",
        cli.mode,
        n.separate_with_underscores(),
        dim,
        cli.base.distance,
        rayon::current_num_threads()
    );
    println!("M = {}, ef_construction = {}", cli.m, cli.ef_construction);
    println!("-----------------------------");

    let mut index = None;
    for run in 0..cli.repeats.max(1) {
        let start = Instant::now();
        let built = build_hnsw_index(
            (&flat[..], n, dim),
            cli.m,
            cli.ef_construction,
            &cli.base.distance,
            cli.base.seed as usize,
            Verbosity::Quiet,
        )
        .unwrap();
        println!("Build {}: {:.2?}", run + 1, start.elapsed());
        index = Some(built);
    }
    let index = index.expect("at least one build");

    if cli.no_recall || cli.mode == "build" {
        println!(
            "Index size: {:.1} MB",
            index.memory_usage_bytes() as f64 / (1024.0 * 1024.0)
        );
        return;
    }

    let (queries, n_probes, truth) = probe_set((&flat, n, dim), &cli.base, cli.n_probes);

    let sweep: Vec<usize> = if cli.mode == "frontier" {
        cli.ef_search_sweep
    } else {
        vec![cli.ef_search]
    };

    println!();
    println!(
        "{:>10}  {:>10}  {:>12}  {:>12}",
        "ef_search", "recall", "query (ms)", "us/query"
    );

    for ef in sweep {
        // One untimed pass so the first sweep point is not charged for cold
        // pages in the graph and vector arrays.
        let _ = query_hnsw_index(
            (&queries[..], n_probes, dim),
            &index,
            cli.base.k,
            ef,
            false,
            Verbosity::Quiet,
        )
        .expect("hnsw query failed");

        let mut best = f64::INFINITY;
        let mut got = Vec::new();
        for _ in 0..cli.query_repeats.max(1) {
            let start = Instant::now();
            let (indices, _) = query_hnsw_index(
                (&queries[..], n_probes, dim),
                &index,
                cli.base.k,
                ef,
                false,
                Verbosity::Quiet,
            )
            .expect("hnsw query failed");
            let elapsed = start.elapsed().as_secs_f64() * 1000.0;
            best = best.min(elapsed);
            got = indices;
        }

        let recall = calculate_recall(&truth, &got, cli.base.k);
        println!(
            "{:>10}  {:>10.4}  {:>12.2}  {:>12.2}",
            ef,
            recall,
            best,
            best * 1000.0 / n_probes as f64
        );
    }

    println!();
    println!(
        "Index size: {:.1} MB",
        index.memory_usage_bytes() as f64 / (1024.0 * 1024.0)
    );
}
