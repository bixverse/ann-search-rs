#!/usr/bin/env bash
set -euo pipefail

TEMPLATE_DIR="docs/templates"
OUTPUT_DIR="docs"
RESULTS_DIR="docs/results"

usage() {
    echo "Usage: $0 --kind <standard|gpu|mlx|binary|quantised|knn_graph|all> [--only <tag glob>] [--render-only] [--dry-run]" >&2
    echo "  --only <glob>   rerun only tags matching <glob> or <glob>:*, e.g. kmknn or 'kmknn:*:cell:*'" >&2
    echo "  --render-only   rebuild the doc from the template and cached results, run nothing" >&2
    exit 1
}

KIND=""
ONLY=""
RENDER_ONLY=false
DRY_RUN=false

while [ $# -gt 0 ]; do
    case "$1" in
        --kind)        KIND="$2"; shift 2 ;;
        --only)        ONLY="$2"; shift 2 ;;
        --render-only) RENDER_ONLY=true; shift ;;
        --dry-run)     DRY_RUN=true; shift ;;
        *)             usage ;;
    esac
done

[ -z "$KIND" ] && usage

if [ "$KIND" = "all" ]; then
    passthrough=()
    [ -n "$ONLY" ] && passthrough+=(--only "$ONLY")
    $RENDER_ONLY && passthrough+=(--render-only)
    $DRY_RUN && passthrough+=(--dry-run)
    for k in standard gpu binary quantised knn_graph; do
        echo "===== Kind: $k =====" >&2
        "$0" --kind "$k" ${passthrough[@]+"${passthrough[@]}"}
    done
    exit 0
fi

TEMPLATE="${TEMPLATE_DIR}/benchmarks_${KIND}.md.tmpl"
OUTPUT="${OUTPUT_DIR}/benchmarks_${KIND}.md"
CACHE_DIR="${RESULTS_DIR}/${KIND}"

if [ ! -f "$TEMPLATE" ]; then
    echo "Template not found: $TEMPLATE" >&2
    exit 1
fi

# Each cached table starts with this line, so a doc assembled from runs at
# different commits says so per table.
VERSION=$(grep -m1 '^version' Cargo.toml | cut -d'"' -f2)
# Dirty only when code differs; regenerated docs and results don't count.
COMMIT=$(git describe --always)
if [ -n "$(git status --porcelain -- crates Cargo.toml Cargo.lock)" ]; then
    COMMIT="${COMMIT}-dirty"
fi
STAMP="ann-search-rs ${VERSION} (commit ${COMMIT}), run on $(date +%Y-%m-%d)"

# Tags contain `:`, which is awkward in file names; store them with `.`.
cache_file() {
    echo "${CACHE_DIR}/${1//:/.}.txt"
}

run_and_cache() {
    local tag="$1"
    shift
    local cmd=("$@")

    if $DRY_RUN; then
        echo "[dry-run] Would run [${tag}]: ${cmd[*]}" >&2
        return
    fi

    echo "Running [${tag}]: ${cmd[*]}" >&2
    local result_file
    result_file=$(mktemp)
    local err_file
    err_file=$(mktemp)

    # `<details>` is a CommonMark HTML block, which ends at the first blank
    # line. A blank line inside the captured table would therefore close the
    # block early and hand the rest of the output to the Markdown parser, where
    # a line of `-----` under text becomes a setext heading. Strip them: the
    # `=====` and `-----` rulers already separate the tables.
    "${cmd[@]}" 2>"$err_file" \
        | sed -n '/^=\{10,\}/,$p' \
        | sed '/^[[:space:]]*$/d' > "$result_file" || true

    # A failed run keeps the previous cached table rather than blanking it.
    if [ ! -s "$result_file" ]; then
        echo "WARNING: no table output for ${tag}, cache left as is" >&2
        if [ -s "$err_file" ]; then
            echo "--- stderr ---" >&2
            tail -5 "$err_file" >&2
            echo "--- end ---" >&2
        fi
        rm -f "$result_file" "$err_file"
        return
    fi

    rm -f "$err_file"
    mkdir -p "$CACHE_DIR"
    { echo "$STAMP"; cat "$result_file"; } > "$(cache_file "$tag")"
    rm -f "$result_file"
}

render() {
    CACHE_DIR="$CACHE_DIR" perl -pe '
        if (/<!-- BENCH:(.+?) -->/) {
            my $tag = $1;
            (my $name = $tag) =~ tr/:/./;
            if (open my $fh, "<", "$ENV{CACHE_DIR}/$name.txt") {
                local $/;
                $_ = <$fh>;
                close $fh;
            } else {
                warn "WARNING: no cached result for $tag\n";
            }
        }
        s/<!-- RUNINFO -->/*Each table starts with the ann-search-rs version and commit it was run on.*/;
    ' "$TEMPLATE" > "$OUTPUT"
}

# Each entry is "name example features cases...". A case is
# distance:data:dim[:n_samples][/intrinsic_dim]; its table is tagged name:case,
# without the intrinsic dimension.
CORE_L1="
    euclidean:gaussian:32 cosine:gaussian:32 manhattan:gaussian:32 euclidean:correlated:32
    euclidean:lowrank:32 euclidean:cell:128
"
CORE_LARGE="
    euclidean:gaussian:32 cosine:gaussian:32 euclidean:correlated:32 euclidean:lowrank:32
    euclidean:cell:128 euclidean:cell:64:250000 euclidean:cell:128:250000 euclidean:cell:64:500000
    euclidean:cell:128:500000
"
CORE_COSINE_CELL="
    euclidean:gaussian:32 cosine:gaussian:32 euclidean:correlated:32 euclidean:lowrank:32
    euclidean:cell:128 cosine:cell:128
"
CORE_LOWRANK128="
    euclidean:gaussian:32 cosine:gaussian:32 euclidean:correlated:32 euclidean:lowrank:32
    euclidean:lowrank:128
"
NSG_LARGE="
    euclidean:cell:128:250000 euclidean:cell:128:500000
"
CLUSTERED="
    euclidean:lowrank:32:250000 euclidean:lowrank:64:250000 euclidean:lowrank:32:500000
"
HIGH_DIM_64="
    euclidean:correlated:256:50000 euclidean:lowrank:256:50000/32 euclidean:embedding:256:50000
    euclidean:correlated:512:50000 euclidean:lowrank:512:50000/64 euclidean:embedding:512:50000
    euclidean:correlated:768:50000 euclidean:lowrank:768:50000/64 euclidean:embedding:768:50000
"
HIGH_DIM="
    euclidean:correlated:256:50000 euclidean:lowrank:256:50000/32 euclidean:embedding:256:50000
    euclidean:correlated:512:50000 euclidean:lowrank:512:50000/64 euclidean:embedding:512:50000
    euclidean:correlated:768:50000 euclidean:lowrank:768:50000/128 euclidean:embedding:768:50000
"
DIM_512="
    euclidean:correlated:512:50000 euclidean:lowrank:512:50000/64 euclidean:embedding:512:50000
    cosine:embedding:512:50000
"
CORE="
    euclidean:gaussian:32 cosine:gaussian:32 euclidean:correlated:32 euclidean:lowrank:32
    euclidean:cell:128
"

case "$KIND" in
    standard)
        BENCHMARKS=(
            "annoy gridsearch_annoy - $CORE"
            "balltree gridsearch_balltree - $CORE"
            "hnsw gridsearch_hnsw - $CORE_L1"
            "ivf gridsearch_ivf - $CORE"
            "kd_forest gridsearch_kd_forest - $CORE_L1"
            "kmknn gridsearch_kmknn - $CORE"
            "lsh gridsearch_lsh - $CORE"
            "nndescent gridsearch_nndescent - $CORE_L1"
            "soar gridsearch_soar - $CORE_COSINE_CELL"
            "nsg gridsearch_nsg - $CORE_L1"
            "pipnn gridsearch_pipnn - $CORE"
            "rnn_descent gridsearch_rnn_descent - $CORE_L1"
            "vamana gridsearch_vamana - $CORE_L1"
        )
        ;;
    gpu)
        BENCHMARKS=(
            "gpu gridsearch_gpu gpu $CORE_LARGE"
            # CPU baselines at larger sizes
            "ivf gridsearch_ivf -
                euclidean:cell:64:250000 euclidean:cell:128:250000 euclidean:cell:64:500000
                euclidean:cell:128:500000"
            "cagra gridsearch_cagra gpu $CORE_LARGE"
            "nsg_cpu gridsearch_nsg - $NSG_LARGE"
            "nsg_gpu gridsearch_nsg_gpu gpu $NSG_LARGE"
        )
        ;;
    mlx)
        # Needs mlx-c installed; not part of --kind all.
        BENCHMARKS=(
            "mlx gridsearch_mlx mlx $CORE_LARGE"
            "cagra_mlx gridsearch_cagra_mlx mlx $CORE_LARGE"
            "mlx_knn bench_mlx_nndescent gpu,mlx,synthetic
                euclidean:lowrank:32:250000 euclidean:lowrank:64:250000 euclidean:lowrank:32:500000
                euclidean:lowrank:64:500000 euclidean:lowrank:32:1000000
                euclidean:lowrank:64:1000000"
            "clustered_nnd_mlx gridsearch_clustered_nndescent_mlx mlx $CLUSTERED"
        )
        ;;
    binary)
        BENCHMARKS=(
            "binary gridsearch_binary binary $HIGH_DIM"
            "rabitq gridsearch_rabitq binary $HIGH_DIM"
            "rabitq_graphs gridsearch_rabitq_graphs binary,quantised $HIGH_DIM"
            "turboquant gridsearch_tq binary $HIGH_DIM"
            "saq gridsearch_saq binary,quantised $HIGH_DIM"
        )
        ;;
    quantised)
        BENCHMARKS=(
            "bf16 gridsearch_bf16 quantised $CORE_LOWRANK128"
            "sq8 gridsearch_sq8 quantised $CORE_LOWRANK128"
            "hnsw_sq8u gridsearch_hnsw_quantised quantised $CORE_COSINE_CELL"
            "zoom_sq gridsearch_zoom_sq quantised
                euclidean:gaussian:32 cosine:gaussian:32 euclidean:correlated:32
                euclidean:lowrank:32 euclidean:cell:32 euclidean:correlated:64 euclidean:cell:64"
            "pq gridsearch_pq quantised $HIGH_DIM_64"
            "opq gridsearch_opq quantised $HIGH_DIM_64"
            "soar_pq gridsearch_soar_pq quantised $DIM_512"
            "soar_opq gridsearch_soar_opq quantised $DIM_512"
        )
        ;;
    knn_graph)
        BENCHMARKS=(
            # CPU NN-Descent: (query), (self) and (extract) rows in one table
            "nndescent gridsearch_nndescent -
                euclidean:gaussian:32 euclidean:lowrank:32 euclidean:cell:128"
            "gpu_knn knn_comparison_gpu gpu
                euclidean:lowrank:32:250000 euclidean:lowrank:64:250000 euclidean:lowrank:32:500000
                euclidean:lowrank:64:500000 euclidean:lowrank:32:1000000
                euclidean:lowrank:64:1000000 euclidean:lowrank:32:2500000"
            # Clustered GPU NN-Descent. Ground truth is a CPU exhaustive
            # self-query here, so these stop lower than the CAGRA runs above.
            "clustered_nnd gridsearch_clustered_nndescent gpu $CLUSTERED"
        )
        ;;
    *)
        echo "Unknown kind: $KIND" >&2
        usage
        ;;
esac

if ! $RENDER_ONLY; then
    matched=0
    for entry in "${BENCHMARKS[@]}"; do
        # shellcheck disable=SC2086
        set -- $entry
        name="$1" example="$2" features="$3"
        shift 3
        for case in "$@"; do
            tag="${name}:${case%%/*}"
            # shellcheck disable=SC2053
            if [ -n "$ONLY" ] && [[ $tag != $ONLY && $tag != $ONLY:* ]]; then
                continue
            fi
            matched=$((matched + 1))
            IFS=: read -r distance data dim n_samples <<< "${case%%/*}"
            # Published tables run on faer, which is what non-macOS builds get.
            # The default `accelerate` feature only changes macOS and would
            # flatter the GEMM-heavy rows there.
            cmd=(cargo run --no-default-features -p ann-search-bench --example "$example" --release)
            [ "$features" != "-" ] && cmd+=(--features "$features")
            cmd+=(-- --distance "$distance" --data "$data" --dim "$dim")
            [ -n "$n_samples" ] && cmd+=(--n-samples "$n_samples")
            [[ $case == */* ]] && cmd+=(--intrinsic-dim "${case#*/}")
            run_and_cache "$tag" "${cmd[@]}"
        done
    done
    [ "$matched" -eq 0 ] && echo "No ${KIND} tags match '${ONLY}'" >&2
fi

if $DRY_RUN; then
    echo "Dry run complete, $OUTPUT untouched"
else
    render
    echo "Generated: $OUTPUT"
fi
