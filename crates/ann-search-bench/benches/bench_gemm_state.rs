//! Prices the dirty upper vector state faer's x86 GEMM kernels leave behind,
//! see `utils::gemm::clear_upper_vector_state`.
//!
//! Uses only API that 0.15.0 already has, so the same file builds against a
//! release without the fix. To compare, build it in both checkouts and
//! alternate the two binaries on one machine:
//!
//! ```bash
//! # in the 0.15.0 checkout, after copying this file to
//! # crates/ann-search-bench/examples/, and in the newer checkout
//! cargo build -p ann-search-bench --example bench_gemm_state --release --features quantised
//! ```
//!
//! The `loop` lines time one scoring loop right after a raw faer product, with
//! and without a `vzeroupper` in between. They do not depend on the library
//! version and say how much the CPU itself minds. The other lines are whole
//! index operations; their checksum has to match between the two versions.

use std::hint::black_box;
use std::time::Instant;

use ann_search_rs::prelude::*;
use ann_search_rs::synthetic::generate_clustered_data;
use ann_search_rs::utils::heap_structs::{push_l2_from_dots, BoundedMaxHeap};
use ann_search_rs::*;
use faer::linalg::matmul::matmul;
use faer::{Accum, Mat, Par};

/// Timed runs per case, after one warm-up.
const REPS: usize = 5;

/// Vectors per index.
const N: usize = 50_000;

/// Neighbours per query.
const K: usize = 15;

/// Time a case and print its best and median run.
///
/// ### Params
///
/// * `name` - Case label
/// * `run` - One run, returning a checksum of its result
fn case(name: &str, mut run: impl FnMut() -> u64) {
    let sum = run();
    let mut ms: Vec<f64> = (0..REPS)
        .map(|_| {
            let t = Instant::now();
            black_box(run());
            t.elapsed().as_secs_f64() * 1e3
        })
        .collect();
    ms.sort_unstable_by(f64::total_cmp);
    println!("{name},{:.2},{:.2},{sum:016x}", ms[0], ms[REPS / 2]);
}

/// Order-dependent hash of a kNN result.
///
/// ### Params
///
/// * `ids` - Neighbours per query
///
/// ### Returns
///
/// The hash
fn checksum(ids: &[Vec<usize>]) -> u64 {
    ids.iter().flatten().fold(0xcbf2_9ce4_8422_2325, |h, &i| {
        (h ^ i as u64).wrapping_mul(0x0100_0000_01b3)
    })
}

/// Clear the upper vector state of the calling thread; no-op off x86-64.
fn clear_state() {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx") {
        // SAFETY: AVX is present
        unsafe { std::arch::x86_64::_mm256_zeroupper() }
    }
}

/// Time the row scorer straight after a faer product.
///
/// ### Params
///
/// * `clear` - Clear the vector state between product and scorer
///
/// ### Returns
///
/// Nanoseconds per scored element, best round
fn scorer_ns(clear: bool) -> f64 {
    let (g, rows, dim) = (64, 1024, 32);
    let q = Mat::<f32>::from_fn(g, dim, |i, j| ((i * 31 + j * 17) as f32 * 0.37).sin());
    let x = Mat::<f32>::from_fn(dim, rows, |i, j| ((i * 13 + j * 29) as f32 * 0.21).cos());
    let x_sq = vec![dim as f32; rows];
    let mut dots = Mat::<f32>::zeros(rows, g);
    let mut best = f64::MAX;
    for _ in 0..2_000 {
        matmul(
            dots.as_mut(),
            Accum::Replace,
            x.transpose(),
            q.transpose(),
            1.0,
            Par::Seq,
        );
        if clear {
            clear_state();
        }
        let t = Instant::now();
        for i in 0..g {
            let mut heap = BoundedMaxHeap::new(K);
            push_l2_from_dots(dots.col_as_slice(i), &x_sq, 1.0, 1.0, 0, &mut heap);
            black_box(&heap);
        }
        best = best.min(t.elapsed().as_secs_f64() * 1e9 / (g * rows) as f64);
    }
    best
}

fn main() {
    let quiet = Verbosity::Quiet;
    println!("loop,dirty,{:.4} ns/element", scorer_ns(false));
    println!("loop,cleared,{:.4} ns/element", scorer_ns(true));
    println!("case,best_ms,median_ms,checksum");

    for dim in [32usize, 128] {
        let (data, _) = generate_clustered_data::<f32>(N, dim, 25, 42);

        let build = || build_ivf_index(&data, None, None, "euclidean", 42, quiet).unwrap();
        let ivf = build();
        let ivf_sum = |i: &_| checksum(&query_ivf_self(i, K, None, false, quiet).unwrap().0);
        case(&format!("ivf_build_d{dim}"), || {
            black_box(build());
            0
        });
        case(&format!("ivf_self_d{dim}"), || ivf_sum(&ivf));

        let kmknn = build_kmknn_index(&data, "euclidean", None, None, 42, quiet).unwrap();
        case(&format!("kmknn_self_d{dim}"), || {
            checksum(&query_kmknn_self(&kmknn, K, false, quiet).unwrap().0)
        });

        let flat = build_exhaustive_index(&data, "euclidean", quiet);
        let q = data.subrows(0, 5_000);
        case(&format!("exhaustive_d{dim}"), || {
            checksum(&query_exhaustive_index(q, &flat, K, false, quiet).unwrap().0)
        });

        case(&format!("pipnn_build_d{dim}"), || {
            black_box(build_pipnn_index(&data, None, "euclidean", 42, quiet).unwrap());
            0
        });
        case(&format!("lsh_build_d{dim}"), || {
            black_box(build_lsh_index(&data, "euclidean", 16, 8, None, 42, quiet).unwrap());
            0
        });
    }

    let (data, _) = generate_clustered_data::<f32>(N, 32, 25, 42);
    let build =
        || build_ivf_opq_index(&data, None, 16, None, None, None, "euclidean", 42, quiet).unwrap();
    let opq = build();
    case("ivf_opq_build_d32", || {
        black_box(build());
        0
    });
    case("ivf_opq_self_d32", || {
        checksum(
            &query_ivf_opq_index_self(&opq, K, None, false, quiet)
                .unwrap()
                .0,
        )
    });
}
