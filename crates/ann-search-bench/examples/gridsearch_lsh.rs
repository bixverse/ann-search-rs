mod commons;

use ann_search_rs::*;
use clap::Parser;
use commons::*;

fn main() {
    let cli = Cli::parse();

    let mut grid = Gridsearch::new(&cli);

    // (num_tables, bits_per_hash, slot_bits). `None` lets the index pick:
    // 1 bit per projection for cosine, 2 for squared Euclidean.
    let build_params = [
        (2, 8, None),
        (4, 8, None),
        (8, 8, None),
        (2, 12, None),
        (4, 12, None),
        (8, 12, None),
        (12, 12, None),
        (2, 16, None),
        (4, 16, None),
        (8, 16, None),
        (12, 16, None),
    ];

    for (num_tables, bits_per_hash, slot_bits) in build_params {
        println!(
            "Building LSH index (num_tab={}, bits={}, slot_bits={:?})...",
            num_tables, bits_per_hash, slot_bits
        );
        let (lsh_index, build_time) = timed(|| {
            build_lsh_index(
                grid.data.as_ref(),
                &cli.distance,
                num_tables,
                bits_per_hash,
                slot_bits,
                cli.seed as usize,
                Verbosity::Quiet,
            )
            .unwrap()
        });

        let index_size_mb = to_mb(lsh_index.memory_usage_bytes());
        let n_proj = lsh_index.num_projections();
        let q_label = lsh_index.slot_bits();

        let search_budgets = [
            (None, "auto", 0),
            (None, "auto", 1),
            (None, "auto", 2),
            (Some(5000), "5k", 1),
            (Some(2000), "2k", 1),
            (Some(5000), "5k", 2),
            (Some(2000), "2k", 2),
        ];
        for (max_cand, cand_label, probe_mult) in search_budgets {
            let n_probe = n_proj * probe_mult;

            grid.query(
                format!(
                    "LSH-nt{}-nb{}-q{}-s:{}-n{} (query)",
                    num_tables, bits_per_hash, q_label, cand_label, n_probe
                ),
                build_time,
                index_size_mb,
                |q| {
                    query_lsh_index(
                        q,
                        &lsh_index,
                        cli.k,
                        n_probe,
                        max_cand,
                        true,
                        Verbosity::Quiet,
                    )
                    .unwrap()
                },
            );
        }

        // Self-query benchmark
        grid.self_query(
            format!(
                "LSH-nt{}-nb{}-q{} (self)",
                num_tables, bits_per_hash, q_label
            ),
            build_time,
            index_size_mb,
            || query_lsh_self(&lsh_index, cli.k, None, None, true, Verbosity::Quiet).unwrap(),
        );
    }

    grid.finish();
}
