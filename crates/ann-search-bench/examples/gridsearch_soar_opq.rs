//! Gridsearch for SOAR-OPQ against plain IVF-OPQ.
//!
//! Spilling loses on exact full-vector search, because probing one more cell
//! costs nothing fixed there. Product quantisation changes that: codes are
//! residuals against a cell centroid, so every probed cell must rebuild the ADC
//! lookup table at `n_pq_centroids * dim` operations before scoring a single
//! candidate. At 512 dimensions that table build is over an order of magnitude
//! more expensive than scanning the cell it serves, so getting twice the
//! candidates out of *one* cell should beat getting them out of two.
//!
//! Spilling costs `2 * n * m` code bytes instead of `n * m`, so the comparison
//! that matters is against an IVF-OPQ index with **twice the subspaces**, which
//! is the third column here. Beating IVF-OPQ at the same `m` while using twice
//! the memory would prove nothing.
//!
//! OPQ adds a learned rotation on top. Codes are `PQ(R * r)`, so the lookup
//! table is built from the *rotated* query residual; `R` is orthogonal, so
//! distances are preserved only when both sides are rotated.
//!
//! Default target: 50k cell embeddings at 512 dimensions, the
//! foundation-model regime where PQ actually earns its place.
//!
//!   cargo run --example gridsearch_soar_opq --release --features quantised -- \
//!     --data cell --n-samples 50000 --dim 512

mod commons;

use ann_search_rs::prelude::SoarRule;
use ann_search_rs::*;
use clap::Parser;
use commons::*;

/// Subvector width for the base quantiser. `m = dim / SUBVEC_DIM`, and the
/// equal-memory comparison uses `2 * m`, which stays a divisor of `dim` for any
/// `dim` that is a multiple of `SUBVEC_DIM`.
const SUBVEC_DIM: usize = 16;

/// Multipliers on `sqrt(n)` for the `nlist` sweep.
///
/// Skewed lower than the exact-search sweep. Per-query cost here is
/// `nprobe * (LUT + (n/nlist) * m)` with `LUT = n_pq_centroids * dim` fixed, so
/// at a fixed coverage fraction `nprobe/nlist` the candidate term is constant
/// and the table term grows with `nlist`. PQ therefore wants coarser cells than
/// exact search does, and the interesting region sits below `sqrt(n)`.
const NLIST_MULTIPLIERS: [f32; 4] = [0.25, 0.5, 1.0, 2.0];

/// `nlist` multiplier used for the rule comparison.
const RULE_SWEEP_MULTIPLIER: f32 = 0.5;

/// Rules compared in sweep B.
///
/// Under quantisation `||r'||^2` controls error on the spilled copy, not just
/// routing, which suggested the rules would separate here where they do not on
/// exact search. Measured on the PQ equivalent they still do not: all four land
/// within ~0.005 recall and converge to an identical plateau. Kept as a check
/// that the choice still does not matter on your data.
const RULES: [SoarRule; 4] = [
    SoarRule::Nearest,
    SoarRule::Shifted { mu: 0.3 },
    SoarRule::Shifted { mu: 0.7 },
    SoarRule::Orthogonal { lambda: 1.0 },
];

/// Candidate `nprobe` values for a given `nlist`
///
/// `nprobe = 1` is the fairest head-to-head: a spilled index at np1 scans about
/// the same candidate count as a plain one at np2, off half as many lookup
/// tables.
fn soar_nprobes(nlist: usize) -> Vec<usize> {
    let nl = nlist as f32;
    valid_nprobes(
        vec![1, 2, 4, 8, nl.sqrt() as usize, (0.05 * nl) as usize],
        nlist,
    )
}

fn main() {
    let cli = Cli::parse();

    // PQ rejects dim < 32, and the builders unwrap, so guard both here rather
    // than panicking out of a documented CLI flag.
    if !cli.dim.is_multiple_of(SUBVEC_DIM) || cli.dim < 32 {
        println!(
            "[ERROR] --dim must be at least 32 and a multiple of {} for this example.",
            SUBVEC_DIM
        );
        return;
    }
    let m = cli.dim / SUBVEC_DIM;
    let seed = cli.seed as usize;
    let nlist_for = |mult: f32| ((cli.n_samples as f32 * mult).sqrt() as usize).max(1);
    let mut grid = Gridsearch::with_options(
        &cli,
        GridOptions {
            self_truth: false,
            ..Default::default()
        },
    );

    println!(
        "Sweep A: IVF-OPQ(m), IVF-OPQ(2m), SOAR-OPQ(m) across nlist, m={}",
        m
    );
    for nlist in NLIST_MULTIPLIERS.map(nlist_for) {
        println!("Building IVF-OPQ and SOAR-OPQ indices (nlist={})...", nlist);
        let ivf = [m, m * 2].map(|m| {
            let (idx, build_ms) = timed(|| {
                build_ivf_opq_index(
                    grid.data.as_ref(),
                    Some(nlist),
                    m,
                    None,
                    None,
                    None,
                    &cli.distance,
                    seed,
                    Verbosity::Quiet,
                )
                .unwrap()
            });
            let size_mb = to_mb(idx.memory_usage_bytes());
            (m, idx, build_ms, size_mb)
        });
        let (soar_idx, soar_build) = timed(|| {
            build_soar_opq_index(
                grid.data.as_ref(),
                Some(nlist),
                m,
                None,
                None,
                None,
                None,
                &cli.distance,
                seed,
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let soar_size = to_mb(soar_idx.memory_usage_bytes());
        let soar_tag = rule_tag(&soar_idx.rule());

        for nprobe in soar_nprobes(nlist) {
            for (m, idx, build_ms, size_mb) in &ivf {
                grid.query(
                    format!("IVFOPQ-m{}-nl{}-np{}", m, nlist, nprobe),
                    *build_ms,
                    *size_mb,
                    |q| {
                        query_ivf_opq_index(q, idx, cli.k, Some(nprobe), false, Verbosity::Quiet)
                            .unwrap()
                    },
                );
            }
            grid.query(
                format!("SOAROPQ-{}-m{}-nl{}-np{}", soar_tag, m, nlist, nprobe),
                soar_build,
                soar_size,
                |q| {
                    query_soar_opq_index(q, &soar_idx, cli.k, Some(nprobe), false, Verbosity::Quiet)
                        .unwrap()
                },
            );
        }
    }
    grid.print(&format!(
        "Sweep A: SOAR-OPQ vs IVF-OPQ, {}k samples, {}D",
        cli.n_samples / 1000,
        cli.dim
    ));

    let nlist = nlist_for(RULE_SWEEP_MULTIPLIER);
    println!("Sweep B: rule comparison at nlist={}", nlist);
    for rule in RULES {
        let tag = rule_tag(&rule);
        println!("Building SOAR-OPQ (rule={}, nlist={})...", tag, nlist);
        let (idx, build_ms) = timed(|| {
            build_soar_opq_index(
                grid.data.as_ref(),
                Some(nlist),
                m,
                Some(rule),
                None,
                None,
                None,
                &cli.distance,
                seed,
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let size_mb = to_mb(idx.memory_usage_bytes());

        for nprobe in soar_nprobes(nlist) {
            grid.query(
                format!("SOAROPQ-{}-np{}", tag, nprobe),
                build_ms,
                size_mb,
                |q| {
                    query_soar_opq_index(q, &idx, cli.k, Some(nprobe), false, Verbosity::Quiet)
                        .unwrap()
                },
            );
        }
    }
    grid.print(&format!(
        "Sweep B: rules at nlist={}, {}k samples, {}D",
        nlist,
        cli.n_samples / 1000,
        cli.dim
    ));
}
