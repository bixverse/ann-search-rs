//! Fixtures shared by the unit tests.

use ann_search_core::utils::SEED_MIX;
use faer::Mat;
use faer_traits::ComplexField;
use num_traits::{Float, FromPrimitive};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rand_distr::StandardNormal;

use crate::prelude::*;

/// `0.1 * (i * dim + j)`, a deterministic ramp
pub(crate) fn create_test_data<T: Float + FromPrimitive + ComplexField>(
    n: usize,
    dim: usize,
) -> Mat<T> {
    let mut data = Mat::zeros(n, dim);
    for i in 0..n {
        for j in 0..dim {
            data[(i, j)] = T::from_f64((i * dim + j) as f64 * 0.1).unwrap();
        }
    }
    data
}

/// Ten k-means iterations, everything else at its default
pub(crate) fn get_default_k_means() -> Option<KMeansTrainingParams> {
    Some(KMeansTrainingParams::new(10, None, None))
}

/// Six 32-dimensional rows: three near the origin, three far away
pub(crate) fn create_simple_dataset() -> Mat<f32> {
    let mut data = Vec::new();
    // Create 6 vectors of 32 dimensions
    // First 3 near origin
    for i in 0..3 {
        for j in 0..32 {
            data.push(i as f32 * 0.1 + j as f32 * 0.01);
        }
    }
    // Next 3 far from origin
    for i in 0..3 {
        for j in 0..32 {
            data.push(10.0 + i as f32 * 0.1 + j as f32 * 0.01);
        }
    }
    Mat::from_fn(6, 32, |i, j| data[i * 32 + j])
}

/// Hashed uniform values in `[-1, 1)`
pub(crate) fn test_data(n: usize, dim: usize) -> Mat<f32> {
    Mat::from_fn(n, dim, |i, j| {
        let mut x = (i as u64).wrapping_mul(SEED_MIX)
            ^ (j as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
            ^ 0x1234_5678_9ABC_DEF0;
        x ^= x >> 33;
        x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
        x ^= x >> 33;
        (x as f32 / u64::MAX as f32) * 2.0 - 1.0
    })
}

/// Exact `k` nearest rows by index
pub(crate) fn brute_force(data: &Mat<f32>, query: &[f32], k: usize, metric: Dist) -> Vec<usize> {
    let mut scored: Vec<(f32, usize)> = (0..data.nrows())
        .map(|i| {
            let row: Vec<f32> = (0..data.ncols()).map(|j| data[(i, j)]).collect();
            let d = match metric {
                Dist::Cosine => {
                    let dot: f32 = row.iter().zip(query).map(|(a, b)| a * b).sum();
                    let na = row.iter().map(|x| x * x).sum::<f32>().sqrt();
                    let nb = query.iter().map(|x| x * x).sum::<f32>().sqrt();
                    1.0 - dot / (na * nb)
                }
                _ => row.iter().zip(query).map(|(a, b)| (a - b) * (a - b)).sum(),
            };
            (d, i)
        })
        .collect();
    scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    scored.into_iter().take(k).map(|(_, i)| i).collect()
}

/// Exact `k` nearest rows of a flat matrix under squared Euclidean
pub(crate) fn exact_knn(data: &[f32], dim: usize, q: &[f32], k: usize) -> Vec<usize> {
    let mut d: Vec<(f32, usize)> = data
        .chunks_exact(dim)
        .enumerate()
        .map(|(i, r)| (f32::euclidean_simd(r, q), i))
        .collect();
    d.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    d.into_iter().take(k).map(|(_, i)| i).collect()
}

/// Flat, well separated clusters; row `i` belongs to cluster `i % n_clusters`
pub(crate) fn clustered_data(n: usize, dim: usize, n_clusters: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    let centres: Vec<Vec<f32>> = (0..n_clusters)
        .map(|_| (0..dim).map(|_| rng.random_range(-20.0..20.0)).collect())
        .collect();
    (0..n)
        .flat_map(|i| {
            let c = &centres[i % n_clusters];
            (0..dim)
                .map(|d| c[d] + rng.random_range(-1.0..1.0))
                .collect::<Vec<f32>>()
        })
        .collect()
}

/// Flat row-major data as a matrix
pub(crate) fn as_mat(data: &[f32], n: usize, dim: usize) -> Mat<f32> {
    Mat::from_fn(n, dim, |i, j| data[i * dim + j])
}

/// Gaussian rows whose spread falls with the column index
pub(crate) fn decaying_data(n: usize, dim: usize, seed: u64) -> Vec<f32> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n * dim)
        .map(|i| {
            let z: f64 = rng.sample(StandardNormal);
            (z / (1.0 + (i % dim) as f64 / 8.0)) as f32
        })
        .collect()
}

/// Xorshift generator over `[-0.5, 0.5)`
pub(crate) fn rng(seed: u64) -> impl FnMut() -> f32 {
    let mut state = seed.wrapping_mul(SEED_MIX) | 1;
    move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f32 / (1u64 << 53) as f32 - 0.5
    }
}

/// Overlapping clusters; row `i` belongs to cluster `i % n_clusters`
pub(crate) fn clustered(n: usize, dim: usize, n_clusters: usize, seed: u64) -> Mat<f32> {
    let mut next = rng(seed);
    let centres: Vec<Vec<f32>> = (0..n_clusters)
        .map(|_| (0..dim).map(|_| next() * 0.3).collect())
        .collect();
    Mat::from_fn(n, dim, |i, j| centres[i % n_clusters][j] + next())
}

/// Uniform noise in `[-0.5, 0.5)`
pub(crate) fn noisy_matrix(n: usize, dim: usize, seed: u64) -> Mat<f32> {
    let mut state = seed;
    Mat::from_fn(n, dim, |_, _| {
        state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((state >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    })
}

/// Matrix as flat row-major data
pub(crate) fn flat(mat: &Mat<f32>) -> Vec<f32> {
    (0..mat.nrows())
        .flat_map(|i| (0..mat.ncols()).map(move |j| mat[(i, j)]))
        .collect()
}

/// Uniform values in `[-1, 1)`
pub(crate) fn create_signed_test_data(n: usize, dim: usize, seed: u64) -> Mat<f32> {
    let mut rng = StdRng::seed_from_u64(seed);

    Mat::from_fn(n, dim, |_, _| rng.random::<f32>() * 2.0 - 1.0)
}

/// One row as a vector
pub(crate) fn row(data: &Mat<f32>, i: usize) -> Vec<f32> {
    (0..data.ncols()).map(|j| data[(i, j)]).collect()
}
