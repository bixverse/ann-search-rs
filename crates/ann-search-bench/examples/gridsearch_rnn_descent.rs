mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    // S x R x T1 x T2 grid.
    //
    // T2 is the paper's 15 rather than the 10 this grid used to run, with T1
    // dropped one round to pay for it. Measured at S20/R96 on 150k x 32D
    // Gaussian: `(T1=3, T2=15)` builds in 933 ms at 0.9316 recall against
    // `(T1=4, T2=10)` at 967 ms and 0.9311, so the swap is both faster and
    // slightly more accurate. AddReverseEdges re-arms every surviving edge as
    // new, so the pass straight after it does the most distance work in a
    // round, whereas the tail passes a lower T2 removes are the cheapest ones
    // (over half of their nodes hold no new edge at all and are skipped).
    // The R64 and R128 rows follow the same swap by analogy; only the R96 row
    // was measured.
    let build_params: &[(usize, usize, usize, usize)] =
        &[(20, 64, 2, 15), (20, 96, 3, 15), (40, 128, 2, 15)];

    // Query-time K sweep (paper Section 4.4). None uses the default min(32, R).
    // Include Some(r) as a "walk all neighbours" baseline for comparison.
    let k_search_values: &[Option<usize>] = &[Some(16), None, Some(64), Some(usize::MAX)];
    let ef_search: Option<usize> = None; // 100 by default, matching the paper

    for &(s, r, t1, t2) in build_params {
        println!(
            "Building RNN-Descent (S={}, R={}, T1={}, T2={})...",
            s, r, t1, t2
        );

        let (rnn_idx, build_time) = timed(|| {
            build_rnn_descent_index(
                grid.data.as_ref(),
                s,
                r,
                t1,
                t2,
                &cli.distance,
                None,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(rnn_idx.memory_usage_bytes());

        for &k_search in k_search_values {
            let k_label = match k_search {
                None => "auto".to_string(),
                Some(v) if v == usize::MAX => format!("R={}", r),
                Some(v) => v.to_string(),
            };
            grid.query(
                format!("RNN-S{}-R{}-T1{}-K{} (query)", s, r, t1, k_label),
                build_time,
                index_size_mb,
                |q| {
                    query_rnn_descent_index(
                        q,
                        &rnn_idx,
                        cli.k,
                        ef_search,
                        k_search,
                        true,
                        Verbosity::Quiet,
                    )
                    .unwrap()
                },
            );
        }

        grid.self_query(
            format!("RNN-S{}-R{}-T1{} (self)", s, r, t1),
            build_time,
            index_size_mb,
            || query_rnn_descent_self(&rnn_idx, cli.k, None, None, true, Verbosity::Quiet).unwrap(),
        );
    }

    grid.finish();
}
