//! Gridsearch for the SOAR index, run as two separate sweeps.
//!
//! Sweep A holds the rule fixed and varies `nlist` against a plain IVF index at
//! the same `nlist`. That is the question of whether spilling moves the
//! recall/query-time curve at all, and where on the `nlist` axis it does it.
//!
//! Sweep B holds `nlist` fixed and varies the rule. That is the question of
//! which secondary-assignment cost is right for the metric, with
//! `SoarRule::Nearest` in as the plain second-nearest baseline the other two
//! have to beat.
//!
//! Read the tables by recall against *query time*, not against `nprobe`. At a
//! fixed `nprobe` a spilled index scans roughly twice the candidates, so a
//! recall-versus-nprobe reading flatters it and answers nothing.
//!
//! Unlike `gridsearch_ivf`, this one does not benchmark the self-query path.
//! Ground truth for it is an `O(n^2 * dim)` exhaustive self-query, and it does
//! not discriminate between the rules, which is what both sweeps here are for.
//! `query_soar_self` is covered by the unit tests instead.

mod commons;

use ann_search_rs::prelude::SoarRule;
use ann_search_rs::*;
use clap::Parser;
use commons::*;

/// Multipliers on `sqrt(n)` for the `nlist` sweep.
///
/// Wider than the plain IVF gridsearch, which stops at `sqrt(2n)`. Modelling
/// query cost as `nlist*dim + nprobe*(n/nlist)*dim` puts the compute optimum at
/// `nlist* = sqrt(nprobe * n)`, which lands around 4x `sqrt(n)` at the sizes
/// here. Spilling helps in the fine-cell regime, so the interesting region is
/// at and above that optimum, not below it. 8x is where the flat centroid scan
/// should start dominating; add it here if you want to watch that happen.
const NLIST_MULTIPLIERS: [f32; 4] = [0.5, 1.0, 2.0, 4.0];

/// `nlist` multiplier used for the rule comparison in sweep B.
const RULE_SWEEP_MULTIPLIER: f32 = 2.0;

/// Rules compared in sweep B.
///
/// `Nearest` is the control. Under squared Euclidean the shifted rule is the
/// derived one and `Orthogonal` is the published loss applied off its premise;
/// under cosine the published loss is on home ground. Measured so far, the
/// three land within ~0.005 recall of each other on every dataset tried, so
/// treat this sweep as a check that the choice still does not matter on your
/// data rather than as a tuning knob expected to pay.
const RULES: [SoarRule; 4] = [
    SoarRule::Nearest,
    SoarRule::Shifted { mu: 0.3 },
    SoarRule::Shifted { mu: 0.7 },
    SoarRule::Orthogonal { lambda: 1.0 },
];

/// Candidate `nprobe` values for a given `nlist`
///
/// Skewed low relative to the plain IVF gridsearch: spilling raises recall per
/// probed cell, so any win shows up at the aggressive end of the curve.
fn soar_nprobes(nlist: usize) -> Vec<usize> {
    let nl = nlist as f32;
    // nprobe = 1 is the fairest head-to-head: a spilled index at np1 scans
    // about the same candidate count as a plain one at np2, but covers a
    // different set of points. Leaving it out flatters plain IVF.
    let sqrt = nl.sqrt() as usize;
    let sqrt2 = (nl * 2.0).sqrt() as usize;
    valid_nprobes(vec![1, 2, 4, sqrt, sqrt2, (0.05 * nl) as usize], nlist)
}

fn main() {
    let cli = Cli::parse();
    let seed = cli.seed as usize;
    let nlist_for = |mult: f32| ((cli.n_samples as f32 * mult).sqrt() as usize).max(1);
    let mut grid = Gridsearch::with_options(
        &cli,
        GridOptions {
            self_truth: false,
            ..Default::default()
        },
    );

    println!("Sweep A: default rule, IVF vs SOAR across nlist");
    for nlist in NLIST_MULTIPLIERS.map(nlist_for) {
        println!("Building IVF and SOAR indices (nlist={})...", nlist);
        let (ivf_idx, ivf_build) = timed(|| {
            build_ivf_index(
                grid.data.as_ref(),
                Some(nlist),
                None,
                &cli.distance,
                seed,
                Verbosity::Quiet,
            )
            .unwrap()
        });
        let ivf_size = to_mb(ivf_idx.memory_usage_bytes());
        let (soar_idx, soar_build) = timed(|| {
            build_soar_index(
                grid.data.as_ref(),
                Some(nlist),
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
            grid.query(
                format!("IVF-nl{}-np{}", nlist, nprobe),
                ivf_build,
                ivf_size,
                |q| {
                    query_ivf_index(q, &ivf_idx, cli.k, Some(nprobe), true, Verbosity::Quiet)
                        .unwrap()
                },
            );
            grid.query(
                format!("SOAR-{}-nl{}-np{}", soar_tag, nlist, nprobe),
                soar_build,
                soar_size,
                |q| {
                    query_soar_index(q, &soar_idx, cli.k, Some(nprobe), true, Verbosity::Quiet)
                        .unwrap()
                },
            );
        }
    }
    grid.print(&format!(
        "Sweep A: IVF vs SOAR, {}k samples, {}D",
        cli.n_samples / 1000,
        cli.dim
    ));

    let nlist = nlist_for(RULE_SWEEP_MULTIPLIER);
    println!("Sweep B: rule comparison at nlist={}", nlist);
    for rule in RULES {
        let tag = rule_tag(&rule);
        println!("Building SOAR index (rule={}, nlist={})...", tag, nlist);
        let (idx, build_ms) = timed(|| {
            build_soar_index(
                grid.data.as_ref(),
                Some(nlist),
                Some(rule),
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
                format!("SOAR-{}-np{}", tag, nprobe),
                build_ms,
                size_mb,
                |q| query_soar_index(q, &idx, cli.k, Some(nprobe), true, Verbosity::Quiet).unwrap(),
            );
        }
    }
    grid.print(&format!(
        "Sweep B: rules at nlist={}, {}k samples, {}D",
        nlist,
        cli.n_samples / 1000,
        cli.dim
    ));

    println!();
    println!("Note: the Orthogonal rule scans all centroids per point at build");
    println!("time with no GEMM path, so its build_time column is expected to be");
    println!("the worst of the four. That is an implementation gap, not a");
    println!("property of the rule.");
}
