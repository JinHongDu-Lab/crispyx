#!/bin/bash
#SBATCH --partition=amd
#SBATCH --exclusive
#SBATCH --cpus-per-task=32
#SBATCH --mem=140G
#
# Re-time the crispyx methods of one dataset, or its reference methods
# (Scanpy, PyDESeq2, edgeR), on an exclusive node.
#
# Shared-node contention changed runtimes by up to ~4x (Feng-gwsf NB-GLM:
# 19,274 s shared vs ~4,500 s exclusive), so the runtime figures use these
# timings. Results go to benchmarking/results_timing/<dataset>; the real
# results directory is not touched. The standardized inputs (and NB-GLM's
# sorted copy, made by slurm_presort.sh) are symlinked in, so nothing large
# is recomputed outside the timed methods. Large outputs are deleted at the
# end; results.csv and .benchmark_cache are kept.
#
# Usage:
#   CRISPYX_SRC=$PROJECT_ROOT/crispyx-0.1.8/src \
#     sbatch --export=ALL,DATASET=VCC --job-name=retime-slot1 \
#            --dependency=singleton slurm_retime_crispyx.sh
# METHODS=<space-separated list> re-times a subset (default: all crispyx steps)
# or reference methods. These read crispyx's outputs from the results, and
# one that times out or runs out of memory is a result, not an error.
# STAGE_LOCAL=1 runs on the node-local SSD where the dataset fits (see below);
# STAGE_LOCAL=steps runs the steps there one at a time.
# KEEP_OUTPUTS=1 keeps the method outputs in results_timing/<dataset>.

set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/lustre1/g/ids_du/Streamlining-CRISPR-Screen-Analysis}"
BENCH="$PROJECT_ROOT/benchmarking"
D="${DATASET:?set DATASET}"
SRC_DIR="$(readlink -f "$BENCH/results/$D")"
T="$BENCH/results_timing/$D"
METHODS="${METHODS:-crispyx_qc_filtered crispyx_preprocess crispyx_pb_avg_log crispyx_pb_pseudobulk crispyx_de_t_test crispyx_de_wilcoxon crispyx_de_nb_glm}"

echo "Re-timing $METHODS on $D (job $SLURM_JOB_ID on $SLURMD_NODENAME, exclusive)"
lscpu | grep -E "Model name|^CPU\(s\)"

mkdir -p "$T/.cache" "$T/preprocessing" "$BENCH/config/timing"
# Relative links: the container mounts the project at /workspace, so
# absolute targets on the cluster's file system would dangle in there.
link() { ln -sfnr "$1" "$T/${1#"$SRC_DIR"/}"; }
has() { case " $METHODS " in *" $1 "*) return 0 ;; esac; return 1; }
# The standardized file and its CSR copy are linked so the runner reuses them.
STD="$SRC_DIR/.cache/standardized_$D.h5ad"
CSR="$SRC_DIR/preprocessing/standardized_csr_$D.h5ad"
for f in "$STD" "$CSR"; do [ -e "$f" ] && link "$f"; done
# QC and the pseudo-bulk steps read the CSR copy when there is one, else the
# standardized file, and preprocessing names its output after that file.
# crispyx >= 0.2 standardized files link the raw matrix (a repo-relative
# config dataset_path, e.g. Huang) instead of copying it, which is then read
# too. Absolute /data/origin paths are older full-copy standardizations.
if [ -e "$CSR" ]; then
    DATA=("$(readlink -f "$CSR")"); NAME="standardized_csr_$D.h5ad"
else
    DATA=("$(readlink -f "$STD")"); NAME="standardized_$D.h5ad"
    RAW="$(sed -n 's/^dataset_path: *"\{0,1\}\([^"# ]*\).*/\1/p' "$BENCH/config/$D.yaml")"
    case "$RAW" in /*) ;; *) DATA+=("$(readlink -f "$PROJECT_ROOT/$RAW")") ;; esac
fi
QC=preprocessing/crispyx_qc_filtered.h5ad
SORTED=preprocessing/crispyx_qc_filtered_sorted.h5ad
PRE=preprocessing/preprocessed_$NAME
# When QC itself is not re-timed, its output and the sorted copy NB-GLM reads
# (made by NBGLM_INPUT=qc slurm_presort.sh) are linked in from the results;
# crispyx_qc_filtered would otherwise write through the link into results/.
if ! has crispyx_qc_filtered; then
    for f in "$SRC_DIR/$QC" "$SRC_DIR/$SORTED"; do [ -e "$f" ] && link "$f"; done
fi
# The Scanpy tests read crispyx's preprocessed file (PyDESeq2 reads the
# QC-filtered counts linked above).
if ! has crispyx_preprocess && { has scanpy_de_t_test || has scanpy_de_wilcoxon; }; then
    if [ -e "$SRC_DIR/$PRE" ]; then link "$SRC_DIR/$PRE"; fi
fi
# The runner reruns a dependency that has no record and whose output it does
# not look for (crispyx_preprocess, which the Scanpy tests depend on), so the
# timing directory gets the results' records of QC and preprocessing when
# they are not re-timed and it has none.
mkdir -p "$T/.benchmark_cache"
for m in crispyx_qc_filtered crispyx_preprocess; do
    if ! has "$m" && [ ! -e "$T/.benchmark_cache/$m.json" ] && [ -e "$SRC_DIR/.benchmark_cache/$m.json" ]; then
        cp -p "$SRC_DIR/.benchmark_cache/$m.json" "$T/.benchmark_cache/"
        echo "Record of $m copied from the results"
    fi
done
# reads <step>: the files the step reads in full, as real paths (inputs from
# the results) or as ./<path> (an earlier step's output in this run, under the
# timing directory). From the QC-filtered counts NB-GLM reads only the labels
# and a small sample; the rest comes from their sorted copy. The reference
# methods read what crispyx's steps read: Scanpy's QC and edgeR the data,
# Scanpy's tests the preprocessed file, PyDESeq2 the QC-filtered counts.
reads() {
    case "$1" in
        crispyx_qc_filtered|crispyx_pb_avg_log|crispyx_pb_pseudobulk|scanpy_qc_filtered|edger_de_glm)
            printf '%s\n' "${DATA[@]}" ;;
        crispyx_preprocess|pertpy_de_pydeseq2)
            if has crispyx_qc_filtered; then echo "./$QC"
            elif [ -e "$SRC_DIR/$QC" ]; then readlink -f "$SRC_DIR/$QC"; fi ;;
        crispyx_de_t_test|crispyx_de_wilcoxon) if has crispyx_preprocess; then echo "./$PRE"; fi ;;
        scanpy_de_t_test|scanpy_de_wilcoxon)
            if has crispyx_preprocess; then echo "./$PRE"
            elif [ -e "$SRC_DIR/$PRE" ]; then readlink -f "$SRC_DIR/$PRE"; fi ;;
        crispyx_de_nb_glm)
            if ! has crispyx_qc_filtered && [ -e "$SRC_DIR/$SORTED" ]; then readlink -f "$SRC_DIR/$SORTED"; fi ;;
    esac
}
# writes <step>: what the step writes on the local disk, sized by counterparts
# in the results: its outputs and its large scratch files. QC caches the kept
# cells' counts under $TMPDIR while it filters them, and the Wilcoxon step
# writes a CSC copy of the preprocessed counts; both are about the size of the
# QC-filtered counts.
writes() {
    case "$1" in
        crispyx_qc_filtered)   echo "$QC"; echo "$QC" ;;
        crispyx_preprocess)    echo "$PRE" ;;
        crispyx_pb_avg_log)    echo preprocessing/pb_avg_log_cx_normalized_effects.h5ad ;;
        crispyx_pb_pseudobulk) echo preprocessing/pb_pseudobulk_cx_normalized_effects.h5ad ;;
        crispyx_de_t_test)     echo de/de_cx_t_test.h5ad ;;
        crispyx_de_wilcoxon)   echo de/de_cx_wilcoxon.h5ad; echo "$QC" ;;
        crispyx_de_nb_glm)     echo de/crispyx_de_nb_glm.h5ad ;;
        scanpy_qc_filtered)    echo preprocessing/scanpy_qc_filtered.h5ad ;;
        # Both tests' tables: a test that failed before has none to size by.
        scanpy_de_t_test|scanpy_de_wilcoxon) echo de/scanpy_de_t_test.csv; echo de/scanpy_de_wilcoxon.csv ;;
        pertpy_de_pydeseq2)    echo de/pertpy_de_pydeseq2.csv ;;
        edger_de_glm)          echo de/edger_de_glm.csv ;;
    esac
}
# Same config, results redirected to the timing directory.
sed "s#^output_dir: .*#output_dir: \"benchmarking/results_timing/$D\"#" \
    "$BENCH/config/$D.yaml" > "$BENCH/config/timing/$D.yaml"

# STAGE_LOCAL=1: run with inputs and outputs on the node-local SSD ($TMPDIR),
# so I/O-bound steps are timed against a local disk rather than shared
# Lustre. Inputs are copied with direct I/O (no page cache charged to the
# job), keep size and mtime, and are bind-mounted at their real paths, so
# provenance checks (e.g. NB-GLM's sorted copy) still match. The timing
# directory itself is a local directory bind-mounted over $T; only the small
# files are copied back. Datasets that do not fit run on Lustre as before.
# STAGE_LOCAL=steps: the same, one step at a time, for datasets whose steps
# fit only one by one. Each step has on the disk only the files it reads and
# writes; an output goes back to $T once the next step does not read it, and
# is copied in again for a later step that does.
LAYOUT=lustre
declare -A STAGED=()  # staged input -> its local copy
copy() {  # copy $1 to $2 with direct I/O, keeping size and mtime
    rm -f "$2"
    mkdir -p "$(dirname "$2")"
    dd if="$1" of="$2" bs=64M iflag=direct oflag=direct status=none
    touch -r "$1" "$2"
    if [ "$(stat -L -c '%s %Y' "$1")" != "$(stat -L -c '%s %Y' "$2")" ]; then
        echo "ERROR: the copy of $1 differs in size or mtime"; exit 1
    fi
}
stage() { STAGED[$1]="$L/in/$(basename "$1")"; copy "$1" "${STAGED[$1]}"; }
binds() {  # each staged input at its real path, read-only; the local timing directory over $T
    local f b=""
    for f in "${!STAGED[@]}"; do b="$b --bind ${STAGED[$f]}:/workspace/${f#"$PROJECT_ROOT"/}:ro"; done
    echo "$b --bind $L/out:/workspace/benchmarking/results_timing/$D"
}
gb() { echo $(( $1 / 1024**3 )); }
bytes() {  # the total size of files given as real paths, or as paths in the results
    local s=0 f
    for f in "$@"; do
        case "$f" in /*) ;; *) f="$SRC_DIR/${f#./}" ;; esac
        s=$(( s + $(stat -L -c %s "$f" 2>/dev/null || echo 0) ))
    done
    echo "$s"
}
if [ "${STAGE_LOCAL:-0}" != 0 ]; then
    AVAIL=$(df --output=avail -B1 "${TMPDIR:-/tmp}" | tail -1)
    # Outputs may differ a little from their counterparts in the results.
    need() { echo $(( $1 + $2 * 105 / 100 + 10 * 1024**3 )); }
    if [ "$STAGE_LOCAL" = steps ]; then
        NEED=0
        for m in $METHODS; do
            mapfile -t R < <(reads "$m")
            IN_BYTES=$(bytes "${R[@]}")
            OUT_BYTES=$(bytes $(writes "$m"))
            n=$(need "$IN_BYTES" "$OUT_BYTES")
            echo "Local staging of $m: inputs $(gb "$IN_BYTES") GB + outputs ~$(gb "$OUT_BYTES") GB; need $(gb "$n") GB"
            if [ "$n" -gt "$NEED" ]; then NEED=$n; fi
        done
        echo "Local staging one step at a time: need $(gb "$NEED") GB, $(gb "$AVAIL") GB free"
    else
        INPUTS=()
        for m in $METHODS; do
            while read -r f; do
                case "$f" in ""|./*) continue ;; esac
                case " ${INPUTS[*]:-} " in *" $f "*) ;; *) INPUTS+=("$f") ;; esac
            done < <(reads "$m")
        done
        IN_BYTES=$(bytes "${INPUTS[@]}")
        OUT_BYTES=$(bytes $(for m in $METHODS; do writes "$m"; done))
        NEED=$(need "$IN_BYTES" "$OUT_BYTES")
        echo "Local staging: inputs $(gb "$IN_BYTES") GB + outputs ~$(gb "$OUT_BYTES") GB; need $(gb "$NEED") GB, $(gb "$AVAIL") GB free"
    fi
    if [ "$NEED" -le "$AVAIL" ]; then
        LAYOUT=local
        if [ "$STAGE_LOCAL" = steps ]; then LAYOUT=local-steps; fi
        L="${TMPDIR:-/tmp}/retime_$D"
        trap 'rm -rf "$L"' EXIT
        mkdir -p "$L/in" "$L/out"
        # The same links, in the local timing directory.
        (cd "$T" && find . -type l) | while read -r rel; do
            mkdir -p "$L/out/$(dirname "$rel")"
            ln -sfn "$(readlink "$T/$rel")" "$L/out/$rel"
        done
        # And the records of the crispyx steps not re-timed here, so the runner
        # takes them as done.
        mkdir -p "$L/out/.benchmark_cache"
        for f in "$T"/.benchmark_cache/crispyx_*.json; do
            if [ -e "$f" ] && ! has "$(basename "$f" .json)"; then cp -p "$f" "$L/out/.benchmark_cache/"; fi
        done
        if [ "$LAYOUT" = local ]; then
            T0=$(date +%s)
            for f in "${INPUTS[@]}"; do stage "$f"; done
            echo "Staged ${#INPUTS[@]} input(s) in $(( $(date +%s) - T0 )) s"
        fi
    else
        echo "Does not fit on local disk; running on Lustre"
    fi
fi
echo "layout=$LAYOUT" > "$T/staging.txt"

# No report: the timing directory has records, not the outputs a report compares.
run() { bash "$BENCH/singularity/slurm_benchmark.sh" "timing/$D.yaml" 128 "--methods $1 --no-report"; }
if [ "$LAYOUT" = local-steps ]; then
    for m in $METHODS; do
        mapfile -t R < <(reads "$m")
        T0=$(date +%s)
        # Free the disk. This run's outputs that the step does not read go to
        # $T, leaving a link to their counterpart in the results, so the runner
        # still finds a later step's dependency done; staged inputs it does not
        # read are dropped. Copies use direct I/O both ways, as staging does.
        for f in $(cd "$L/out" && find . \( -name '*.h5ad' -o -path './de/*.csv' \) -type f); do
            case " ${R[*]:-} " in *" $f "*) continue ;; esac
            copy "$L/out/${f#./}" "$T/${f#./}"
            rm "$L/out/${f#./}"
            if [ -e "$SRC_DIR/${f#./}" ]; then
                ln -s "/workspace/${SRC_DIR#"$PROJECT_ROOT"/}/${f#./}" "$L/out/${f#./}"
            fi
        done
        for f in "${!STAGED[@]}"; do
            case " ${R[*]:-} " in *" $f "*) continue ;; esac
            rm "${STAGED[$f]}"
            unset "STAGED[$f]"
        done
        # Stage what it reads: inputs from the results, earlier outputs from $T.
        for f in "${R[@]}"; do
            case "$f" in
                ./*) if [ -f "$L/out/${f#./}" ] && [ ! -L "$L/out/${f#./}" ]; then continue; fi
                     copy "$T/${f#./}" "$L/out/${f#./}" ;;
                *)   if [ -n "${STAGED[$f]:-}" ]; then continue; fi
                     stage "$f" ;;
            esac
        done
        echo "Staged for $m in $(( $(date +%s) - T0 )) s:" \
            "$(cd "$L" && find . -name '*.h5ad' -type f | sort | tr '\n' ' ')($(gb "$(df --output=avail -B1 "$L" | tail -1)") GB free)"
        export EXTRA_BINDS="$(binds)"
        run "$m"
        # The records first, so a failed step's record (and its error) is kept.
        rsync -rt --exclude '*.h5ad' --exclude 'de/*.csv' "$L/out/" "$T/"
        status=$(sed -n 's/.*"status": "\([a-z_]*\)".*/\1/p' "$L/out/.benchmark_cache/$m.json" 2>/dev/null || true)
        echo "$m: ${status:-no record}"
        case "$m:$status" in
            *:success|scanpy_*:?*|pertpy_*:?*|edger_*:?*) ;;
            *) echo "ERROR: $m did not succeed"; exit 1 ;;
        esac
    done
else
    if [ "$LAYOUT" = local ]; then export EXTRA_BINDS="$(binds)"; fi
    run "$METHODS"
fi

if [ "${KEEP_OUTPUTS:-0}" = 1 ]; then
    # Keep the outputs too (to check them against earlier results); the
    # input links are kept as well.
    if [ "$LAYOUT" != lustre ]; then rsync -rt "$L/out/" "$T/"; fi
else
    if [ "$LAYOUT" != lustre ]; then
        # Bring back the timings (regular files only; outputs stay behind).
        rsync -rt --exclude '*.h5ad' --exclude 'de/*.csv' "$L/out/" "$T/"
    fi
    # Keep the timings, drop the large outputs (real files only; links go too).
    find "$T" -name "*.h5ad" \( -type f -o -type l \) -delete
    find "$T" -name "*.csv" -path "*/de/*" -delete
fi
rm -f "$BENCH/config/timing/$D.yaml"
echo "Kept: $(ls -A "$T")"
