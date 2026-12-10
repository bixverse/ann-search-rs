//! The same data through any accepted input type builds the same index and
//! returns the same neighbours.

use ann_search_rs::{build_hnsw_index, query_hnsw_index, Verbosity};
use faer::Mat;
#[cfg(feature = "ndarray")]
use ndarray::Array2;

/// The property the public API actually leans on: the same data through
/// any accepted input type builds the same index and returns the same
/// neighbours.
///
/// `n` is deliberately below `PARALLEL_BUCKET_THRESHOLD` (100) so the
/// level-0 bucket builds sequentially. The parallel build reads the
/// construction graph unsynchronised, so two builds of identical data can
/// disagree on the order of tied neighbours; that is a property of the
/// build, not of the input conversion this test is about. Raising `n` puts
/// the assertion at the mercy of thread scheduling.
#[test]
fn public_api_agrees_across_input_types() {
    let (n, dim) = (100usize, 16usize);
    let flat: Vec<f32> = (0..n * dim)
        .map(|i| ((i * 7919) % 1000) as f32 / 1000.0)
        .collect();
    let mat = Mat::from_fn(n, dim, |i, j| flat[i * dim + j]);

    let faer_index =
        build_hnsw_index(mat.as_ref(), 16, 100, "euclidean", 42, Verbosity::Quiet).unwrap();
    let (faer_idx, faer_dist) =
        query_hnsw_index(mat.as_ref(), &faer_index, 5, 50, true, Verbosity::Quiet).unwrap();
    let faer_dist = faer_dist.unwrap();

    // Same data as a flat row-major buffer: same index, same neighbours.
    let flat_index = build_hnsw_index(
        (flat.as_slice(), n, dim),
        16,
        100,
        "euclidean",
        42,
        Verbosity::Quiet,
    )
    .unwrap();
    let (flat_idx, flat_dist) = query_hnsw_index(
        (flat.as_slice(), n, dim),
        &flat_index,
        5,
        50,
        true,
        Verbosity::Quiet,
    )
    .unwrap();

    assert_eq!(faer_idx, flat_idx);
    assert_eq!(faer_dist, flat_dist.unwrap());

    #[cfg(feature = "ndarray")]
    {
        let arr = Array2::from_shape_fn((n, dim), |(i, j)| flat[i * dim + j]);

        let nd_index =
            build_hnsw_index(arr.view(), 16, 100, "euclidean", 42, Verbosity::Quiet).unwrap();
        let (nd_idx, nd_dist) =
            query_hnsw_index(arr.view(), &nd_index, 5, 50, true, Verbosity::Quiet).unwrap();
        assert_eq!(faer_idx, nd_idx);
        assert_eq!(faer_dist, nd_dist.unwrap());

        // A transposed view describes the same matrix but reaches the
        // strided fallback, so it must land in the same place.
        let arr_t = Array2::from_shape_fn((dim, n), |(j, i)| flat[i * dim + j]);
        let (t_idx, _) =
            query_hnsw_index(arr_t.t(), &nd_index, 5, 50, true, Verbosity::Quiet).unwrap();
        assert_eq!(faer_idx, t_idx);
    }
}
