use ann_search_core::serialise::*;

use faer::{Mat, MatRef};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use tempfile::TempDir;

use crate::prelude::*;
use crate::*;
use ann_search_cpu::{
    annoy::*, ball_tree::*, exhaustive::*, hnsw::*, ivf::*, kd_forest::*, kmknn::*, lsh::*,
    nndescent::*, nsg::*, pipnn::*, rnn_descent::*, soar::*, vamana::*,
};

/// Samples in the test fixtures. Enough for k-means over eight cells
/// without degenerate empty clusters.
const N_DATA: usize = 256;

/// Query rows in the test fixtures.
const N_QUERY: usize = 16;

/// Fixture dimensionality. 32 is the minimum product quantisation accepts,
/// is divisible by every `m` used below, and is a multiple of 8 for
/// TurboQuant.
const DIM: usize = 32;

/// Voronoi cells for every IVF-flavoured fixture.
const NLIST: usize = 8;

/// Neighbours requested in every round trip.
const K: usize = 5;

/// Deterministic random matrix
///
/// ### Params
///
/// * `n` - Rows
/// * `dim` - Columns
/// * `seed` - Seed for reproducibility
///
/// ### Returns
///
/// An `n` x `dim` matrix of uniform values in `[0, 1)`.
fn random_matrix(n: usize, dim: usize, seed: u64) -> Mat<f32> {
    let mut rng = StdRng::seed_from_u64(seed);

    Mat::from_fn(n, dim, |_, _| rng.random::<f32>())
}

/// Unwrap a query result, requiring that distances were returned
///
/// ### Params
///
/// * `res` - The result of a `query_*` call made with `return_dist = true`
///
/// ### Returns
///
/// Tuple of `(indices, distances)`
fn unwrap_knn(res: KnnOptionResult<f32>) -> (Vec<Vec<usize>>, Vec<Vec<f32>>) {
    let (indices, distances) = res.expect("query failed");

    (indices, distances.expect("distances were requested"))
}

/// Assert two query results are identical
///
/// Bit-exact, not approximate: floats go through bincode losslessly, so
/// that is the guarantee the round trip actually makes. Approximate
/// equality would wave a future lossy path through.
///
/// ### Params
///
/// * `before` - Result from the index as built
/// * `after` - Result from the index after a save/load round trip
fn assert_same_knn(
    before: &(Vec<Vec<usize>>, Vec<Vec<f32>>),
    after: &(Vec<Vec<usize>>, Vec<Vec<f32>>),
) {
    assert_eq!(
        before.0, after.0,
        "neighbour ids changed across a round trip"
    );
    assert_eq!(before.1, after.1, "distances changed across a round trip");
}

/// Build, query, save, load, query again, and assert nothing moved.
///
/// `$build` and `$query` are coerced to `fn` pointers, so they must not
/// capture. That is deliberate: it keeps each fixture self-contained.
macro_rules! round_trip {
    ($name:ident, $ty:ty, $build:expr, $query:expr) => {
        #[test]
        fn $name() {
            let build: fn(MatRef<f32>) -> $ty = $build;
            let query: fn(&$ty, MatRef<f32>) -> (Vec<Vec<usize>>, Vec<Vec<f32>>) = $query;

            let data = random_matrix(N_DATA, DIM, 7);
            let queries = random_matrix(N_QUERY, DIM, 11);

            let index = build(data.as_ref());
            let before = query(&index, queries.as_ref());

            let dir = TempDir::new().unwrap();
            index.save_index(dir.path()).unwrap();

            let loaded = <$ty>::load_index(dir.path()).unwrap();
            let after = query(&loaded, queries.as_ref());

            assert_same_knn(&before, &after);
        }
    };
}

// -- cpu --

round_trip!(
    test_round_trip_exhaustive,
    ExhaustiveIndex<f32>,
    |m| build_exhaustive_index(m, "euclidean", Verbosity::Quiet),
    |i, q| unwrap_knn(query_exhaustive_index(q, i, K, true, Verbosity::Quiet))
);

round_trip!(
    test_round_trip_kmknn,
    KmknnIndex<f32>,
    |m| build_kmknn_index(m, "euclidean", Some(NLIST), None, 1, Verbosity::Quiet).unwrap(),
    |i, q| unwrap_knn(query_kmknn_index(q, i, K, true, Verbosity::Quiet))
);

round_trip!(
    test_round_trip_annoy,
    AnnoyIndex<f32>,
    |m| build_annoy_index(m, "euclidean", 4, 1, Verbosity::Quiet).unwrap(),
    |i, q| unwrap_knn(query_annoy_index(q, i, K, None, true, Verbosity::Quiet))
);

round_trip!(
    test_round_trip_ball_tree,
    BallTreeIndex<f32>,
    |m| build_balltree_index(m, "euclidean", 1, Verbosity::Quiet).unwrap(),
    |i, q| unwrap_knn(query_balltree_index(q, i, K, None, true, Verbosity::Quiet))
);

round_trip!(
    test_round_trip_hnsw,
    HnswIndex<f32>,
    |m| build_hnsw_index(m, 8, 32, "euclidean", 1, Verbosity::Quiet).unwrap(),
    |i, q| unwrap_knn(query_hnsw_index(q, i, K, 32, true, Verbosity::Quiet))
);

round_trip!(
    test_round_trip_ivf,
    IvfIndex<f32>,
    |m| build_ivf_index(m, Some(NLIST), None, "euclidean", 1, Verbosity::Quiet).unwrap(),
    |i, q| unwrap_knn(query_ivf_index(
        q,
        i,
        K,
        Some(NLIST),
        true,
        Verbosity::Quiet
    ))
);

round_trip!(
    test_round_trip_soar,
    SoarIndex<f32>,
    |m| build_soar_index(m, Some(NLIST), None, None, "euclidean", 1, Verbosity::Quiet).unwrap(),
    |i, q| unwrap_knn(query_soar_index(
        q,
        i,
        K,
        Some(NLIST),
        true,
        Verbosity::Quiet
    ))
);

round_trip!(
    test_round_trip_kd_forest,
    KdTreeIndex<f32>,
    |m| build_kd_tree_index(m, "euclidean", 4, 1, Verbosity::Quiet).unwrap(),
    |i, q| unwrap_knn(query_kd_tree_index(q, i, K, None, true, Verbosity::Quiet))
);

round_trip!(
    test_round_trip_lsh,
    LSHIndex<f32>,
    |m| build_lsh_index(m, "euclidean", 4, 8, None, 1, Verbosity::Quiet).unwrap(),
    |i, q| unwrap_knn(query_lsh_index(q, i, K, 2, None, true, Verbosity::Quiet))
);

round_trip!(
    test_round_trip_nndescent,
    NNDescent<f32>,
    |m| build_nndescent_index(
        m,
        "euclidean",
        0.001,
        1.0,
        Some(10),
        None,
        None,
        None,
        1,
        Verbosity::Quiet
    )
    .unwrap(),
    |i, q| unwrap_knn(query_nndescent_index(q, i, K, None, true, Verbosity::Quiet))
);

round_trip!(
    test_round_trip_vamana,
    VamanaIndex<f32>,
    |m| build_vamana_index(m, 16, 32, None, 1.2, 1.2, "euclidean", 1, Verbosity::Quiet).unwrap(),
    |i, q| unwrap_knn(query_vamana_index(q, i, K, None, true, Verbosity::Quiet))
);

round_trip!(
    test_round_trip_nsg,
    NsgIndex<f32>,
    |m| build_nsg_index(m, 16, 32, 64, 10, "euclidean", 1, Verbosity::Quiet).unwrap(),
    |i, q| unwrap_knn(query_nsg_index(q, i, K, None, true, Verbosity::Quiet))
);

round_trip!(
    test_round_trip_pipnn,
    PipnnIndex<f32>,
    |m| build_pipnn_index(m, None, "euclidean", 1, Verbosity::Quiet).unwrap(),
    |i, q| unwrap_knn(query_pipnn_index(q, i, K, None, true, Verbosity::Quiet))
);

round_trip!(
    test_round_trip_rnn_descent,
    RnnDescentIndex<f32>,
    |m| build_rnn_descent_index(m, 8, 16, 2, 4, "euclidean", None, 1, Verbosity::Quiet).unwrap(),
    |i, q| unwrap_knn(query_rnn_descent_index(
        q,
        i,
        K,
        None,
        None,
        true,
        Verbosity::Quiet
    ))
);

// -- quantised --

#[cfg(feature = "quantised")]
mod quantised_round_trips {
    use super::*;

    use ann_search_quantised::hnsw_quantised::index::HnswSq8uIndex;
    use ann_search_quantised::{
        exhaustive_bf16::*, exhaustive_opq::*, exhaustive_pq::*, exhaustive_sq8::*, ivf_bf16::*,
        ivf_opq::*, ivf_pq::*, ivf_sq8::*, ivf_zoom_sq8::*, soar_opq::*, soar_pq::*,
        zoom_sq_codec::*,
    };

    /// Subspaces for the product-quantised fixtures. `DIM` must be
    /// divisible by it.
    const M: usize = 4;

    /// Sub-codebook size. The default of 256 would exceed `N_DATA`.
    const N_CENTROIDS: usize = 16;

    round_trip!(
        test_round_trip_exhaustive_bf16,
        ExhaustiveIndexBf16<f32>,
        |m| build_exhaustive_bf16_index(m, "euclidean", Verbosity::Quiet).unwrap(),
        |i, q| unwrap_knn(query_exhaustive_bf16_index(q, i, K, true, Verbosity::Quiet))
    );

    round_trip!(
        test_round_trip_ivf_bf16,
        IvfIndexBf16<f32>,
        |m| build_ivf_bf16_index(m, Some(NLIST), None, "euclidean", 1, Verbosity::Quiet).unwrap(),
        |i, q| unwrap_knn(query_ivf_bf16_index(
            q,
            i,
            K,
            Some(NLIST),
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_exhaustive_sq8,
        ExhaustiveSq8Index<f32>,
        |m| build_exhaustive_sq8_index(m, "euclidean", None, Verbosity::Quiet).unwrap(),
        |i, q| unwrap_knn(query_exhaustive_sq8_index(q, i, K, true, Verbosity::Quiet))
    );

    round_trip!(
        test_round_trip_ivf_sq8,
        IvfSq8Index<f32>,
        |m| build_ivf_sq8_index(m, Some(NLIST), None, "euclidean", 1, None, Verbosity::Quiet)
            .unwrap(),
        |i, q| unwrap_knn(query_ivf_sq8_index(
            q,
            i,
            K,
            Some(NLIST),
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_exhaustive_pq,
        ExhaustivePqIndex<f32>,
        |m| build_exhaustive_pq_index(
            m,
            M,
            None,
            Some(N_CENTROIDS),
            "euclidean",
            1,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_exhaustive_pq_index(q, i, K, true, Verbosity::Quiet))
    );

    round_trip!(
        test_round_trip_ivf_pq,
        IvfPqIndex<f32>,
        |m| build_ivf_pq_index(
            m,
            Some(NLIST),
            M,
            None,
            Some(N_CENTROIDS),
            "euclidean",
            1,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_ivf_pq_index(
            q,
            i,
            K,
            Some(NLIST),
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_soar_pq,
        SoarPqIndex<f32>,
        |m| build_soar_pq_index(
            m,
            Some(NLIST),
            M,
            None,
            None,
            Some(N_CENTROIDS),
            "euclidean",
            1,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_soar_pq_index(
            q,
            i,
            K,
            Some(NLIST),
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_soar_opq,
        SoarOpqIndex<f32>,
        |m| build_soar_opq_index(
            m,
            Some(NLIST),
            M,
            None,
            None,
            Some(N_CENTROIDS),
            None,
            "euclidean",
            1,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_soar_opq_index(
            q,
            i,
            K,
            Some(NLIST),
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_exhaustive_opq,
        ExhaustiveOpqIndex<f32>,
        |m| build_exhaustive_opq_index(
            m,
            M,
            None,
            Some(N_CENTROIDS),
            "euclidean",
            1,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_exhaustive_opq_index(q, i, K, true, Verbosity::Quiet))
    );

    round_trip!(
        test_round_trip_ivf_opq,
        IvfOpqIndex<f32>,
        |m| build_ivf_opq_index(
            m,
            Some(NLIST),
            M,
            None,
            Some(N_CENTROIDS),
            Some(2),
            "euclidean",
            1,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_ivf_opq_index(
            q,
            i,
            K,
            Some(NLIST),
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_hnsw_sq8u,
        HnswSq8uIndex<f32>,
        |m| build_hnsw_sq8u_index(m, 8, 32, "euclidean", 1, None, Verbosity::Quiet).unwrap(),
        |i, q| unwrap_knn(query_hnsw_sq8u_index(q, i, K, 32, true, Verbosity::Quiet))
    );

    round_trip!(
        test_round_trip_ivf_zoom_sq8,
        IvfZoomSq8Index<f32>,
        |m| build_ivf_zoom_sq8_index(m, Some(NLIST), None, "euclidean", 1, None, Verbosity::Quiet)
            .unwrap(),
        |i, q| unwrap_knn(query_ivf_zoom_sq8_index(
            q,
            i,
            K,
            Some(NLIST),
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_hnsw_zoom_sq8,
        HnswZoomSqIndex<f32>,
        |m| build_hnsw_zoom_sq_index(
            m,
            8,
            32,
            "euclidean",
            Some(NLIST),
            None,
            false,
            1,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_hnsw_zoom_sq_index(
            q,
            i,
            K,
            32,
            true,
            Verbosity::Quiet
        ))
    );
}

// -- binary --

#[cfg(feature = "quantised")]
mod binary_round_trips {
    use super::*;

    use std::path::{Path, PathBuf};

    use ann_search_quantised::binary::exhaustive_binary::*;
    use ann_search_quantised::binary::exhaustive_rabitq::*;
    use ann_search_quantised::binary::exhaustive_saq::*;
    use ann_search_quantised::binary::exhaustive_tq::*;
    use ann_search_quantised::binary::ivf_binary::*;
    use ann_search_quantised::binary::ivf_rabitq::*;
    use ann_search_quantised::binary::ivf_saq::*;
    use ann_search_quantised::binary::ivf_tq::*;
    use ann_search_quantised::binary::qg::*;
    use ann_search_quantised::binary::vec_store::{VectorStore, VECTORS_FILE};

    /// Bits per binary code. Must be a multiple of 8.
    const N_BITS: usize = 64;

    /// Bits per coordinate for the TurboQuant fixtures.
    const TQ_BITS: usize = 4;

    /// Over-fetch factor for the re-ranking fixtures.
    const RERANK_FACTOR: usize = 4;

    /// Stands in for the absent `save_path` when no store is wanted.
    const NO_PATH: Option<PathBuf> = None;

    round_trip!(
        test_round_trip_exhaustive_binary,
        ExhaustiveIndexBinary<f32>,
        |m| build_exhaustive_index_binary(
            m,
            N_BITS,
            1,
            "random",
            "cosine",
            false,
            NO_PATH,
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_exhaustive_index_binary(
            q,
            i,
            K,
            false,
            None,
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_ivf_binary,
        IvfIndexBinary<f32>,
        |m| build_ivf_index_binary(
            m,
            "random",
            N_BITS,
            Some(NLIST),
            None,
            "cosine",
            1,
            false,
            NO_PATH,
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_ivf_index_binary(
            q,
            i,
            K,
            Some(NLIST),
            false,
            None,
            true,
            Verbosity::Quiet
        ))
    );

    // Sign-based IVF stores codes relative to each cell's centroid, so the
    // `residual_codes` flag and the centroids have to survive the payload
    // or the loaded index answers in a different frame than it was built
    // in. `random_matrix` is all-positive, which makes raw sign codes
    // degenerate and the residual codes meaningful.
    round_trip!(
        test_round_trip_ivf_binary_sign,
        IvfIndexBinary<f32>,
        |m| build_ivf_index_binary(
            m,
            "sign",
            N_BITS,
            Some(NLIST),
            None,
            "cosine",
            1,
            false,
            NO_PATH,
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_ivf_index_binary(
            q,
            i,
            K,
            Some(NLIST),
            false,
            None,
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_exhaustive_rabitq,
        ExhaustiveIndexRaBitQ<f32>,
        |m| build_exhaustive_index_rabitq(
            m,
            Some(NLIST),
            0,
            "euclidean",
            1,
            false,
            NO_PATH,
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_exhaustive_index_rabitq(
            q,
            i,
            K,
            Some(NLIST),
            false,
            None,
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_qg,
        QgIndex<f32>,
        |m| build_qg_index(m, 32, 64, None, 1.2, 1.2, "euclidean", 1, Verbosity::Quiet).unwrap(),
        |i, q| unwrap_knn(query_qg_index(q, i, K, 64, true, Verbosity::Quiet))
    );

    round_trip!(
        test_round_trip_exhaustive_saq,
        ExhaustiveIndexSaq<f32>,
        |m| build_exhaustive_index_saq(
            m,
            None,
            "euclidean",
            1,
            false,
            NO_PATH,
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_exhaustive_index_saq(
            q,
            i,
            K,
            None,
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_ivf_saq,
        IvfIndexSaq<f32>,
        |m| build_ivf_index_saq(
            m,
            Some(NLIST),
            None,
            None,
            "euclidean",
            1,
            false,
            NO_PATH,
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_ivf_index_saq(
            q,
            i,
            K,
            Some(NLIST),
            None,
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_ivf_rabitq,
        IvfIndexRaBitQ<f32>,
        |m| build_ivf_index_rabitq(
            m,
            Some(NLIST),
            None,
            0,
            "euclidean",
            1,
            false,
            NO_PATH,
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_ivf_index_rabitq(
            q,
            i,
            K,
            Some(NLIST),
            false,
            None,
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_exhaustive_tq,
        TurboQuantExhaustive<f32>,
        |m| build_exhaustive_index_turboquant(
            m,
            "euclidean",
            TQ_BITS,
            1,
            false,
            NO_PATH,
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_exhaustive_index_turboquant(
            q,
            i,
            K,
            false,
            None,
            true,
            Verbosity::Quiet
        ))
    );

    round_trip!(
        test_round_trip_ivf_tq,
        IvfTurboQuant<f32>,
        |m| build_ivf_index_turboquant(
            m,
            Some(NLIST),
            None,
            "euclidean",
            TQ_BITS,
            1,
            false,
            NO_PATH,
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_ivf_index_turboquant(
            q,
            i,
            K,
            Some(NLIST),
            false,
            None,
            true,
            Verbosity::Quiet
        ))
    );

    /// The re-ranking store must survive a save into a *different*
    /// directory, which is what makes a saved index relocatable.
    ///
    /// This also pins the ordering invariant: the store is written in
    /// original data order and every consumer maps back through
    /// `original_ids` before touching it. `save_aux` copies the files
    /// verbatim; rewriting them in the index's internal order would break
    /// re-ranking silently.
    #[test]
    fn test_ivf_binary_rerank_survives_relocation() {
        let data = random_matrix(N_DATA, DIM, 7);
        let queries = random_matrix(N_QUERY, DIM, 11);

        let store_dir = TempDir::new().unwrap();
        let index_dir = TempDir::new().unwrap();

        let index = build_ivf_index_binary(
            data.as_ref(),
            "random",
            N_BITS,
            Some(NLIST),
            None,
            "cosine",
            1,
            true,
            Some(store_dir.path()),
            StoreEncoding::Full,
            Verbosity::Quiet,
        )
        .unwrap();

        let before = unwrap_knn(query_ivf_index_binary(
            queries.as_ref(),
            &index,
            K,
            Some(NLIST),
            true,
            Some(RERANK_FACTOR),
            true,
            Verbosity::Quiet,
        ));

        index.save_index(index_dir.path()).unwrap();
        assert!(index_dir.path().join(VECTORS_FILE).exists());

        // Drop the originals: the saved directory must stand on its own
        store_dir.close().unwrap();

        let loaded = IvfIndexBinary::<f32>::load_index(index_dir.path()).unwrap();
        let after = unwrap_knn(query_ivf_index_binary(
            queries.as_ref(),
            &loaded,
            K,
            Some(NLIST),
            true,
            Some(RERANK_FACTOR),
            true,
            Verbosity::Quiet,
        ));

        assert_same_knn(&before, &after);
    }

    /// Sign-based binarisation is the only path that reads `old_to_new`,
    /// which `optimise_memory_layout` fills in after the store is written.
    /// Nothing else exercises that field across a round trip.
    #[test]
    fn test_ivf_binary_asymmetric_query_survives_round_trip() {
        let data = random_matrix(N_DATA, DIM, 7);
        let queries = random_matrix(N_QUERY, DIM, 11);

        let index = build_ivf_index_binary(
            data.as_ref(),
            "sign",
            N_BITS,
            Some(NLIST),
            None,
            "cosine",
            1,
            false,
            NO_PATH,
            StoreEncoding::Full,
            Verbosity::Quiet,
        )
        .unwrap();

        let before = unwrap_knn(query_ivf_index_binary(
            queries.as_ref(),
            &index,
            K,
            Some(NLIST),
            false,
            None,
            true,
            Verbosity::Quiet,
        ));

        let dir = TempDir::new().unwrap();
        index.save_index(dir.path()).unwrap();

        let loaded = IvfIndexBinary::<f32>::load_index(dir.path()).unwrap();
        let after = unwrap_knn(query_ivf_index_binary(
            queries.as_ref(),
            &loaded,
            K,
            Some(NLIST),
            false,
            None,
            true,
            Verbosity::Quiet,
        ));

        assert_same_knn(&before, &after);
    }

    /// Build with a store, save into a *fresh* directory, re-rank after the
    /// reload.
    ///
    /// The `round_trip!` fixtures all pass `NO_PATH`, so none of them puts
    /// a store on disk at all. This is the path that actually exercises
    /// `stage_aux` / `load_aux` and, for the indices that permute
    /// internally, the mapping back through `original_ids` /
    /// `vector_indices` before the store is indexed.
    macro_rules! store_round_trip {
        ($name:ident, $ty:ty, $build:expr, $query:expr) => {
            #[test]
            fn $name() {
                let build: fn(MatRef<f32>, &Path) -> $ty = $build;
                let query: fn(&$ty, MatRef<f32>) -> (Vec<Vec<usize>>, Vec<Vec<f32>>) = $query;

                let data = random_matrix(N_DATA, DIM, 7);
                let queries = random_matrix(N_QUERY, DIM, 11);

                let store_dir = TempDir::new().unwrap();
                let index_dir = TempDir::new().unwrap();

                let index = build(data.as_ref(), store_dir.path());
                let before = query(&index, queries.as_ref());

                index.save_index(index_dir.path()).unwrap();
                assert!(index_dir.path().join(VECTORS_FILE).exists());

                // Drop the originals: the saved directory must stand alone
                drop(index);
                store_dir.close().unwrap();

                let loaded = <$ty>::load_index(index_dir.path()).unwrap();
                let after = query(&loaded, queries.as_ref());

                assert_same_knn(&before, &after);
            }
        };
    }

    store_round_trip!(
        test_store_round_trip_exhaustive_binary,
        ExhaustiveIndexBinary<f32>,
        |m, p| build_exhaustive_index_binary(
            m,
            N_BITS,
            1,
            "random",
            "cosine",
            true,
            Some(p),
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_exhaustive_index_binary(
            q,
            i,
            K,
            true,
            Some(RERANK_FACTOR),
            true,
            Verbosity::Quiet
        ))
    );

    store_round_trip!(
        test_store_round_trip_ivf_binary,
        IvfIndexBinary<f32>,
        |m, p| build_ivf_index_binary(
            m,
            "random",
            N_BITS,
            Some(NLIST),
            None,
            "cosine",
            1,
            true,
            Some(p),
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_ivf_index_binary(
            q,
            i,
            K,
            Some(NLIST),
            true,
            Some(RERANK_FACTOR),
            true,
            Verbosity::Quiet
        ))
    );

    store_round_trip!(
        test_store_round_trip_exhaustive_rabitq,
        ExhaustiveIndexRaBitQ<f32>,
        |m, p| build_exhaustive_index_rabitq(
            m,
            Some(NLIST),
            0,
            "euclidean",
            1,
            true,
            Some(p),
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_exhaustive_index_rabitq(
            q,
            i,
            K,
            Some(NLIST),
            true,
            Some(RERANK_FACTOR),
            true,
            Verbosity::Quiet
        ))
    );

    store_round_trip!(
        test_store_round_trip_exhaustive_saq,
        ExhaustiveIndexSaq<f32>,
        |m, p| build_exhaustive_index_saq(
            m,
            None,
            "euclidean",
            1,
            true,
            Some(p),
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_exhaustive_index_saq(
            q,
            i,
            K,
            Some(RERANK_FACTOR),
            true,
            Verbosity::Quiet
        ))
    );

    store_round_trip!(
        test_store_round_trip_ivf_saq,
        IvfIndexSaq<f32>,
        |m, p| build_ivf_index_saq(
            m,
            Some(NLIST),
            None,
            None,
            "euclidean",
            1,
            true,
            Some(p),
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_ivf_index_saq(
            q,
            i,
            K,
            Some(NLIST),
            Some(RERANK_FACTOR),
            true,
            Verbosity::Quiet
        ))
    );

    store_round_trip!(
        test_store_round_trip_ivf_rabitq,
        IvfIndexRaBitQ<f32>,
        |m, p| build_ivf_index_rabitq(
            m,
            Some(NLIST),
            None,
            0,
            "euclidean",
            1,
            true,
            Some(p),
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_ivf_index_rabitq(
            q,
            i,
            K,
            Some(NLIST),
            true,
            Some(RERANK_FACTOR),
            true,
            Verbosity::Quiet
        ))
    );

    store_round_trip!(
        test_store_round_trip_exhaustive_tq,
        TurboQuantExhaustive<f32>,
        |m, p| build_exhaustive_index_turboquant(
            m,
            "euclidean",
            TQ_BITS,
            1,
            true,
            Some(p),
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_exhaustive_index_turboquant(
            q,
            i,
            K,
            true,
            Some(RERANK_FACTOR),
            true,
            Verbosity::Quiet
        ))
    );

    store_round_trip!(
        test_store_round_trip_ivf_tq,
        IvfTurboQuant<f32>,
        |m, p| build_ivf_index_turboquant(
            m,
            Some(NLIST),
            None,
            "euclidean",
            TQ_BITS,
            1,
            true,
            Some(p),
            StoreEncoding::Full,
            Verbosity::Quiet
        )
        .unwrap(),
        |i, q| unwrap_knn(query_ivf_index_turboquant(
            q,
            i,
            K,
            Some(NLIST),
            true,
            Some(RERANK_FACTOR),
            true,
            Verbosity::Quiet
        ))
    );

    /// A store-backed `f64` index. Every other store fixture is `f32`, and
    /// the store's byte-length check is the only thing keying on the width.
    #[test]
    fn test_store_round_trip_f64() {
        let mut rng = StdRng::seed_from_u64(7);
        let data = Mat::<f64>::from_fn(N_DATA, DIM, |_, _| rng.random::<f64>());

        let store_dir = TempDir::new().unwrap();
        let index_dir = TempDir::new().unwrap();

        let index = build_exhaustive_index_binary(
            data.as_ref(),
            N_BITS,
            1,
            "random",
            "cosine",
            true,
            Some(store_dir.path()),
            StoreEncoding::Full,
            Verbosity::Quiet,
        )
        .unwrap();

        let (before, _) = query_exhaustive_index_binary_self(
            &index,
            K,
            Some(RERANK_FACTOR),
            false,
            Verbosity::Quiet,
        )
        .unwrap();

        index.save_index(index_dir.path()).unwrap();
        drop(index);
        store_dir.close().unwrap();

        let loaded = ExhaustiveIndexBinary::<f64>::load_index(index_dir.path()).unwrap();
        let (after, _) = query_exhaustive_index_binary_self(
            &loaded,
            K,
            Some(RERANK_FACTOR),
            false,
            Verbosity::Quiet,
        )
        .unwrap();

        assert_eq!(before, after);
    }

    /// Saving a loaded index again must produce a working bundle. The
    /// second save copies the store out of the first save's directory,
    /// which is a different code path to copying it out of a build.
    #[test]
    fn test_saving_a_loaded_index_again() {
        let data = random_matrix(N_DATA, DIM, 7);
        let queries = random_matrix(N_QUERY, DIM, 11);

        let store_dir = TempDir::new().unwrap();
        let first = TempDir::new().unwrap();
        let second = TempDir::new().unwrap();

        let index = build_ivf_index_binary(
            data.as_ref(),
            "random",
            N_BITS,
            Some(NLIST),
            None,
            "cosine",
            1,
            true,
            Some(store_dir.path()),
            StoreEncoding::Full,
            Verbosity::Quiet,
        )
        .unwrap();

        let rerank = |i: &IvfIndexBinary<f32>| {
            unwrap_knn(query_ivf_index_binary(
                queries.as_ref(),
                i,
                K,
                Some(NLIST),
                true,
                Some(RERANK_FACTOR),
                true,
                Verbosity::Quiet,
            ))
        };

        let before = rerank(&index);
        index.save_index(first.path()).unwrap();
        drop(index);
        store_dir.close().unwrap();

        let loaded = IvfIndexBinary::<f32>::load_index(first.path()).unwrap();
        loaded.save_index(second.path()).unwrap();
        drop(loaded);
        first.close().unwrap();

        let again = IvfIndexBinary::<f32>::load_index(second.path()).unwrap();
        assert_same_knn(&before, &rerank(&again));
    }

    /// A store file that went missing must name itself.
    #[test]
    fn test_missing_store_file_names_the_file() {
        let data = random_matrix(N_DATA, DIM, 7);
        let dir = TempDir::new().unwrap();

        let index = build_exhaustive_index_turboquant(
            data.as_ref(),
            "euclidean",
            TQ_BITS,
            1,
            true,
            Some(dir.path()),
            StoreEncoding::Full,
            Verbosity::Quiet,
        )
        .unwrap();

        let saved = TempDir::new().unwrap();
        index.save_index(saved.path()).unwrap();
        std::fs::remove_file(saved.path().join(VECTORS_FILE)).unwrap();

        let err = expect_err(TurboQuantExhaustive::<f32>::load_index(saved.path()));
        match err {
            AnnSearchErrors::StoreFileUnavailable { path, .. } => {
                assert!(path.ends_with(VECTORS_FILE), "wrong file named: {path}")
            }
            other => panic!("unexpected error: {other}"),
        }
    }

    /// A store swapped in from elsewhere must be rejected rather than
    /// re-ranked against: by shape when it differs, by fingerprint when a
    /// different dataset happens to share the shape.
    #[test]
    fn test_foreign_store_is_rejected() {
        let data = random_matrix(N_DATA, DIM, 7);
        let store_dir = TempDir::new().unwrap();
        let saved = TempDir::new().unwrap();

        let index = build_exhaustive_index_turboquant(
            data.as_ref(),
            "euclidean",
            TQ_BITS,
            1,
            true,
            Some(store_dir.path()),
            StoreEncoding::Full,
            Verbosity::Quiet,
        )
        .unwrap();
        index.save_index(saved.path()).unwrap();

        let overwrite = |n: usize, seed: u64| {
            let other = random_matrix(n, DIM, seed);
            let flat: Vec<f32> = (0..n).flat_map(|i| other.row(i).iter().copied()).collect();
            let norms: Vec<f32> = flat
                .as_chunks::<DIM>()
                .0
                .iter()
                .map(|r| r.iter().map(|x| x * x).sum::<f32>().sqrt())
                .collect();
            VectorStore::create(saved.path(), &flat, &norms, n, DIM, StoreEncoding::Full).unwrap();
        };

        overwrite(N_DATA / 2, 3);
        let err = expect_err(TurboQuantExhaustive::<f32>::load_index(saved.path()));
        assert!(matches!(err, AnnSearchErrors::StoreShapeMismatch { .. }));

        overwrite(N_DATA, 3);
        let err = expect_err(TurboQuantExhaustive::<f32>::load_index(saved.path()));
        assert!(matches!(err, AnnSearchErrors::StoreInvalid { .. }));
    }

    /// Saving into the directory the store already occupies must not
    /// rewrite the store files.
    ///
    /// The inode check pins the *optimisation*: copying a file onto itself
    /// would be harmless anyway, since the copy goes to a temporary name
    /// and the rename leaves the mapped inode alive. What it saves is
    /// duplicating the whole dataset. The reload afterwards is the part
    /// that would catch a clobbered mapping.
    #[cfg(unix)]
    #[test]
    fn test_save_into_store_directory_skips_the_copy() {
        use std::os::unix::fs::MetadataExt;

        let data = random_matrix(N_DATA, DIM, 7);
        let queries = random_matrix(N_QUERY, DIM, 11);
        let dir = TempDir::new().unwrap();

        let index = build_exhaustive_index_turboquant(
            data.as_ref(),
            "euclidean",
            TQ_BITS,
            1,
            true,
            Some(dir.path()),
            StoreEncoding::Full,
            Verbosity::Quiet,
        )
        .unwrap();

        let inode = |name: &str| std::fs::metadata(dir.path().join(name)).unwrap().ino();
        let vectors_before = inode(VECTORS_FILE);

        let rerank = |i: &TurboQuantExhaustive<f32>| {
            unwrap_knn(query_exhaustive_index_turboquant(
                queries.as_ref(),
                i,
                K,
                true,
                Some(RERANK_FACTOR),
                true,
                Verbosity::Quiet,
            ))
        };

        let before = rerank(&index);
        index.save_index(dir.path()).unwrap();

        assert_eq!(vectors_before, inode(VECTORS_FILE));

        // The live index still re-ranks the same, and so does a reload
        assert_same_knn(&before, &rerank(&index));

        let loaded = TurboQuantExhaustive::<f32>::load_index(dir.path()).unwrap();
        assert_same_knn(&before, &rerank(&loaded));
    }

    /// Building a second index into a directory a live index is mapped to
    /// must not pull the first index's vectors out from under it.
    ///
    /// Writing the store with a plain `File::create` truncates it, and
    /// index A silently starts answering with B's vectors.
    #[test]
    fn test_building_into_a_live_store_directory_leaves_the_first_index_alone() {
        let data_a = random_matrix(N_DATA, DIM, 7);
        let data_b = random_matrix(N_DATA, DIM, 23);
        let queries = random_matrix(N_QUERY, DIM, 11);

        let dir = TempDir::new().unwrap();

        let build = |m: MatRef<f32>| {
            build_exhaustive_index_turboquant(
                m,
                "euclidean",
                TQ_BITS,
                1,
                true,
                Some(dir.path()),
                StoreEncoding::Full,
                Verbosity::Quiet,
            )
            .unwrap()
        };
        let rerank = |i: &TurboQuantExhaustive<f32>| {
            unwrap_knn(query_exhaustive_index_turboquant(
                queries.as_ref(),
                i,
                K,
                true,
                Some(RERANK_FACTOR),
                true,
                Verbosity::Quiet,
            ))
        };

        let index_a = build(data_a.as_ref());
        let before = rerank(&index_a);

        let index_b = build(data_b.as_ref());
        let after_b = rerank(&index_b);

        assert_same_knn(&before, &rerank(&index_a));
        assert_ne!(
            before.0, after_b.0,
            "the two datasets should not agree; the fixture is not testing anything"
        );
    }

    /// A save that fails must leave the previous bundle loadable.
    ///
    /// A read-only directory makes the store copy fail before anything is
    /// renamed. Running as root defeats the setup, so the test bails out
    /// rather than reporting a false failure.
    #[cfg(unix)]
    #[test]
    fn test_a_failed_save_leaves_the_previous_bundle_intact() {
        use std::os::unix::fs::PermissionsExt;

        let data = random_matrix(N_DATA, DIM, 7);
        let other = random_matrix(N_DATA, DIM, 23);
        let queries = random_matrix(N_QUERY, DIM, 11);

        let store_a = TempDir::new().unwrap();
        let store_b = TempDir::new().unwrap();
        let saved = TempDir::new().unwrap();

        let build = |m: MatRef<f32>, p: &Path| {
            build_exhaustive_index_turboquant(
                m,
                "euclidean",
                TQ_BITS,
                1,
                true,
                Some(p),
                StoreEncoding::Full,
                Verbosity::Quiet,
            )
            .unwrap()
        };
        let rerank = |i: &TurboQuantExhaustive<f32>| {
            unwrap_knn(query_exhaustive_index_turboquant(
                queries.as_ref(),
                i,
                K,
                true,
                Some(RERANK_FACTOR),
                true,
                Verbosity::Quiet,
            ))
        };

        let good = build(data.as_ref(), store_a.path());
        let before = rerank(&good);
        good.save_index(saved.path()).unwrap();

        let replacement = build(other.as_ref(), store_b.path());
        let readonly = std::fs::Permissions::from_mode(0o555);
        let writable = std::fs::Permissions::from_mode(0o755);
        std::fs::set_permissions(saved.path(), readonly).unwrap();

        let failed = replacement.save_index(saved.path());
        std::fs::set_permissions(saved.path(), writable).unwrap();

        if failed.is_ok() {
            // Running as root; the setup cannot fail the save
            return;
        }

        let loaded = TurboQuantExhaustive::<f32>::load_index(saved.path()).unwrap();
        assert_same_knn(&before, &rerank(&loaded));

        // And nothing was left lying around
        let leftovers: Vec<_> = std::fs::read_dir(saved.path())
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
            .filter(|name| name.ends_with(".tmp"))
            .collect();
        assert!(leftovers.is_empty(), "temporary files left: {leftovers:?}");
    }
}

// -- header --

/// Take the error out of a failed load.
///
/// `Result::unwrap_err` needs the `Ok` type to be `Debug`, and no index in
/// the crate derives it.
///
/// ### Params
///
/// * `res` - Result of a load that is expected to have failed
///
/// ### Returns
///
/// The error. Panics if the load succeeded.
fn expect_err<T>(res: Result<T, AnnSearchErrors>) -> AnnSearchErrors {
    match res {
        Ok(_) => panic!("load succeeded but should have been rejected"),
        Err(e) => e,
    }
}

/// Save a small exhaustive index and hand back the directory holding it.
///
/// ### Returns
///
/// The temporary directory. Kept alive by the caller.
fn saved_exhaustive() -> TempDir {
    let data = random_matrix(64, DIM, 7);
    let index = build_exhaustive_index(data.as_ref(), "euclidean", Verbosity::Quiet);

    let dir = TempDir::new().unwrap();
    index.save_index(dir.path()).unwrap();

    dir
}

#[test]
fn test_rejects_a_file_that_is_not_an_index() {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join(INDEX_FILE), b"definitely not an index").unwrap();

    let err = expect_err(ExhaustiveIndex::<f32>::load_index(dir.path()));
    assert!(matches!(err, AnnSearchErrors::NotAnIndexFile { .. }));
}

/// One header byte holds the tag length. A downstream `KIND` past 255 bytes
/// would wrap it, and the reader would compare a prefix, pass the kind
/// check and then decode from the wrong offset.
#[test]
fn test_rejects_an_oversized_kind_tag() {
    let mut sink = Vec::new();

    assert!(write_header(&mut sink, &"a".repeat(255), 4).is_ok());

    let err = write_header(&mut sink, &"a".repeat(256), 4);
    assert!(matches!(err, Err(AnnSearchErrors::EncodeError(_))));
}

/// Cut short *inside* the magic, so there is no evidence the file is ours.
#[test]
fn test_rejects_a_file_truncated_inside_the_magic() {
    let dir = TempDir::new().unwrap();
    std::fs::write(dir.path().join(INDEX_FILE), &MAGIC[..4]).unwrap();

    let err = expect_err(ExhaustiveIndex::<f32>::load_index(dir.path()));
    assert!(matches!(err, AnnSearchErrors::NotAnIndexFile { .. }));
}

/// Cut short *after* the magic. The file is demonstrably ours, so calling
/// it a foreign file misdirects whoever half-copied it.
#[test]
fn test_reports_a_truncated_header_as_truncated() {
    let dir = saved_exhaustive();
    let path = dir.path().join(INDEX_FILE);

    let bytes = std::fs::read(&path).unwrap();
    for cut in [MAGIC.len(), MAGIC.len() + 4, MAGIC.len() + 6] {
        std::fs::write(&path, &bytes[..cut]).unwrap();

        let err = expect_err(ExhaustiveIndex::<f32>::load_index(dir.path()));
        assert!(
            matches!(err, AnnSearchErrors::TruncatedIndexFile { .. }),
            "cut at {cut} gave {err}"
        );
    }
}

/// A header that survives but a payload that does not. This is what a
/// partial write actually looks like.
#[test]
fn test_rejects_a_truncated_payload() {
    let dir = saved_exhaustive();
    let path = dir.path().join(INDEX_FILE);

    let bytes = std::fs::read(&path).unwrap();
    std::fs::write(&path, &bytes[..bytes.len() / 2]).unwrap();

    let err = expect_err(ExhaustiveIndex::<f32>::load_index(dir.path()));
    assert!(matches!(err, AnnSearchErrors::DecodeError(_)), "{err}");
}

/// bincode stops at the end of the payload, so without an explicit check a
/// file with anything appended reads as intact.
#[test]
fn test_rejects_trailing_bytes() {
    let dir = saved_exhaustive();
    let path = dir.path().join(INDEX_FILE);

    let mut bytes = std::fs::read(&path).unwrap();
    bytes.extend_from_slice(&[0u8; 28]);
    std::fs::write(&path, &bytes).unwrap();

    let err = expect_err(ExhaustiveIndex::<f32>::load_index(dir.path()));
    assert!(
        matches!(err, AnnSearchErrors::TrailingBytes { .. }),
        "{err}"
    );
}

#[test]
fn test_rejects_an_unknown_format_version() {
    let dir = saved_exhaustive();
    let path = dir.path().join(INDEX_FILE);

    let mut bytes = std::fs::read(&path).unwrap();
    bytes[8..12].copy_from_slice(&(FORMAT_VERSION + 1).to_le_bytes());
    std::fs::write(&path, &bytes).unwrap();

    let err = expect_err(ExhaustiveIndex::<f32>::load_index(dir.path()));
    assert!(matches!(
        err,
        AnnSearchErrors::UnsupportedFormatVersion {
            found,
            supported: FORMAT_VERSION,
        } if found == FORMAT_VERSION + 1
    ));
}

#[test]
fn test_rejects_the_wrong_index_kind() {
    let dir = saved_exhaustive();

    let err = expect_err(IvfIndex::<f32>::load_index(dir.path()));
    assert!(matches!(
        err,
        AnnSearchErrors::IndexKindMismatch { expected: "ivf", ref found } if found == "exhaustive"
    ));
}

#[test]
fn test_rejects_the_wrong_float_width() {
    let dir = saved_exhaustive();

    let err = expect_err(ExhaustiveIndex::<f64>::load_index(dir.path()));
    assert!(matches!(
        err,
        AnnSearchErrors::FloatWidthMismatch {
            expected: 8,
            found: 4
        }
    ));
}

#[test]
fn test_missing_directory_is_an_io_error() {
    let err = expect_err(ExhaustiveIndex::<f32>::load_index(
        "/nonexistent/ann-search-rs",
    ));
    assert!(matches!(err, AnnSearchErrors::IoError(_)));
}

#[test]
fn test_f64_indices_round_trip() {
    let mut rng = StdRng::seed_from_u64(7);
    let data = Mat::<f64>::from_fn(64, DIM, |_, _| rng.random::<f64>());

    let index = build_exhaustive_index(data.as_ref(), "cosine", Verbosity::Quiet);
    let (before, _) = query_exhaustive_self(&index, K, false, Verbosity::Quiet).unwrap();

    let dir = TempDir::new().unwrap();
    index.save_index(dir.path()).unwrap();

    let loaded = ExhaustiveIndex::<f64>::load_index(dir.path()).unwrap();
    let (after, _) = query_exhaustive_self(&loaded, K, false, Verbosity::Quiet).unwrap();

    assert_eq!(before, after);
}

/// The free functions in the crate root are what the README documents, so
/// they need to infer without a turbofish on the value being saved.
#[test]
fn test_free_function_wrappers_round_trip() {
    let data = random_matrix(64, DIM, 7);
    let index = build_exhaustive_index(data.as_ref(), "euclidean", Verbosity::Quiet);

    let dir = TempDir::new().unwrap();
    crate::save_index(&index, dir.path()).unwrap();

    let loaded: ExhaustiveIndex<f32> = crate::load_index(dir.path()).unwrap();

    let (before, _) = query_exhaustive_self(&index, K, false, Verbosity::Quiet).unwrap();
    let (after, _) = query_exhaustive_self(&loaded, K, false, Verbosity::Quiet).unwrap();

    assert_eq!(before, after);
}

/// The self-kNN path is distinct code over distinct fields, and for the
/// graph indices it walks the persisted adjacency rather than re-entering
/// from the top. Only `ExhaustiveIndex` covered it after a load.
macro_rules! self_round_trip {
    ($name:ident, $ty:ty, $build:expr, $query:expr) => {
        #[test]
        fn $name() {
            let build: fn(MatRef<f32>) -> $ty = $build;
            let query: fn(&$ty) -> Vec<Vec<usize>> = $query;

            let data = random_matrix(N_DATA, DIM, 7);

            let index = build(data.as_ref());
            let before = query(&index);

            let dir = TempDir::new().unwrap();
            index.save_index(dir.path()).unwrap();

            let loaded = <$ty>::load_index(dir.path()).unwrap();

            assert_eq!(before, query(&loaded));
        }
    };
}

self_round_trip!(
    test_self_round_trip_nndescent,
    NNDescent<f32>,
    |m| build_nndescent_index(
        m,
        "euclidean",
        0.001,
        1.0,
        Some(10),
        None,
        None,
        None,
        1,
        Verbosity::Quiet
    )
    .unwrap(),
    |i| query_nndescent_self(i, K, None, false, Verbosity::Quiet)
        .unwrap()
        .0
);

self_round_trip!(
    test_self_round_trip_vamana,
    VamanaIndex<f32>,
    |m| build_vamana_index(m, 16, 32, None, 1.2, 1.2, "euclidean", 1, Verbosity::Quiet).unwrap(),
    |i| query_vamana_self(i, K, None, false, Verbosity::Quiet)
        .unwrap()
        .0
);

self_round_trip!(
    test_self_round_trip_nsg,
    NsgIndex<f32>,
    |m| build_nsg_index(m, 16, 32, 64, 10, "euclidean", 1, Verbosity::Quiet).unwrap(),
    |i| query_nsg_self(i, K, None, false, Verbosity::Quiet)
        .unwrap()
        .0
);

self_round_trip!(
    test_self_round_trip_pipnn,
    PipnnIndex<f32>,
    |m| build_pipnn_index(m, None, "euclidean", 1, Verbosity::Quiet).unwrap(),
    |i| query_pipnn_self(i, K, None, false, Verbosity::Quiet)
        .unwrap()
        .0
);

self_round_trip!(
    test_self_round_trip_rnn_descent,
    RnnDescentIndex<f32>,
    |m| build_rnn_descent_index(m, 8, 16, 2, 4, "euclidean", None, 1, Verbosity::Quiet).unwrap(),
    |i| query_rnn_descent_self(i, K, None, None, false, Verbosity::Quiet)
        .unwrap()
        .0
);

self_round_trip!(
    test_self_round_trip_hnsw,
    HnswIndex<f32>,
    |m| build_hnsw_index(m, 8, 32, "euclidean", 1, Verbosity::Quiet).unwrap(),
    |i| query_hnsw_self(i, K, 32, false, Verbosity::Quiet)
        .unwrap()
        .0
);

#[cfg(feature = "quantised")]
self_round_trip!(
    test_self_round_trip_hnsw_sq8u,
    ann_search_quantised::hnsw_quantised::index::HnswSq8uIndex<f32>,
    |m| build_hnsw_sq8u_index(m, 8, 32, "euclidean", 1, None, Verbosity::Quiet).unwrap(),
    |i| query_hnsw_sq8u_self(i, K, 32, false, Verbosity::Quiet)
        .unwrap()
        .0
);

#[cfg(feature = "quantised")]
self_round_trip!(
    test_self_round_trip_hnsw_zoom_sq8,
    ann_search_quantised::zoom_sq_codec::HnswZoomSqIndex<f32>,
    |m| build_hnsw_zoom_sq_index(
        m,
        8,
        32,
        "euclidean",
        None,
        None,
        false,
        1,
        Verbosity::Quiet
    )
    .unwrap(),
    |i| query_hnsw_zoom_sq_self(i, K, 32, false, Verbosity::Quiet)
        .unwrap()
        .0
);

/// Two indices sharing a `KIND` would cross-load straight past the header
/// check, so the tags have to stay distinct.
#[test]
fn test_index_kinds_are_unique() {
    let mut kinds = vec![
        <ExhaustiveIndex<f32> as IndexIo>::KIND,
        <KmknnIndex<f32> as IndexIo>::KIND,
        <AnnoyIndex<f32> as IndexIo>::KIND,
        <BallTreeIndex<f32> as IndexIo>::KIND,
        <HnswIndex<f32> as IndexIo>::KIND,
        <IvfIndex<f32> as IndexIo>::KIND,
        <SoarIndex<f32> as IndexIo>::KIND,
        <KdTreeIndex<f32> as IndexIo>::KIND,
        <LSHIndex<f32> as IndexIo>::KIND,
        <NNDescent<f32> as IndexIo>::KIND,
        <NsgIndex<f32> as IndexIo>::KIND,
        <RnnDescentIndex<f32> as IndexIo>::KIND,
        <VamanaIndex<f32> as IndexIo>::KIND,
        <PipnnIndex<f32> as IndexIo>::KIND,
    ];

    #[cfg(feature = "quantised")]
    {
        use ann_search_quantised::hnsw_quantised::index::HnswSq8uIndex;
        use ann_search_quantised::{
            exhaustive_bf16::*, exhaustive_opq::*, exhaustive_pq::*, exhaustive_sq8::*,
            ivf_bf16::*, ivf_opq::*, ivf_pq::*, ivf_sq8::*, ivf_zoom_sq8::*, soar_opq::*,
            soar_pq::*, zoom_sq_codec::*,
        };

        kinds.extend([
            <HnswSq8uIndex<f32> as IndexIo>::KIND,
            <HnswZoomSqIndex<f32> as IndexIo>::KIND,
            <IvfZoomSq8Index<f32> as IndexIo>::KIND,
            <SoarPqIndex<f32> as IndexIo>::KIND,
            <SoarOpqIndex<f32> as IndexIo>::KIND,
            <ExhaustiveIndexBf16<f32> as IndexIo>::KIND,
            <IvfIndexBf16<f32> as IndexIo>::KIND,
            <ExhaustiveSq8Index<f32> as IndexIo>::KIND,
            <IvfSq8Index<f32> as IndexIo>::KIND,
            <ExhaustivePqIndex<f32> as IndexIo>::KIND,
            <IvfPqIndex<f32> as IndexIo>::KIND,
            <ExhaustiveOpqIndex<f32> as IndexIo>::KIND,
            <IvfOpqIndex<f32> as IndexIo>::KIND,
        ]);
    }

    #[cfg(feature = "quantised")]
    {
        use ann_search_quantised::binary::{
            exhaustive_binary::*, exhaustive_rabitq::*, exhaustive_saq::*, exhaustive_tq::*,
            ivf_binary::*, ivf_rabitq::*, ivf_saq::*, ivf_tq::*, qg::*,
        };

        kinds.extend([
            <QgIndex<f32> as IndexIo>::KIND,
            <ExhaustiveIndexBinary<f32> as IndexIo>::KIND,
            <IvfIndexBinary<f32> as IndexIo>::KIND,
            <ExhaustiveIndexRaBitQ<f32> as IndexIo>::KIND,
            <IvfIndexRaBitQ<f32> as IndexIo>::KIND,
            <IvfIndexSaq<f32> as IndexIo>::KIND,
            <ExhaustiveIndexSaq<f32> as IndexIo>::KIND,
            <TurboQuantExhaustive<f32> as IndexIo>::KIND,
            <IvfTurboQuant<f32> as IndexIo>::KIND,
        ]);
    }

    #[cfg(all(feature = "quantised", feature = "quantised"))]
    kinds.extend([
        <ann_search_quantised::binary::rabitq::codec::HnswRaBitQIndex<f32> as IndexIo>::KIND,
        <ann_search_quantised::binary::saq::codec::HnswSaqIndex<f32> as IndexIo>::KIND,
    ]);

    let total = kinds.len();
    kinds.sort_unstable();
    kinds.dedup();

    assert_eq!(total, kinds.len(), "duplicate KIND tag across indices");
}
