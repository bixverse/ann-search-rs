//! Turns on `cfg(mlx_available)` when `ann-search-rs` reports the MLX backend
//! as compiled in (`DEP_MLXC_AVAILABLE=1`).

fn main() {
    println!("cargo:rerun-if-env-changed=DEP_MLXC_AVAILABLE");
    println!("cargo::rustc-check-cfg=cfg(mlx_available)");
    if std::env::var_os("DEP_MLXC_AVAILABLE").is_some() {
        println!("cargo:rustc-cfg=mlx_available");
    }
}
