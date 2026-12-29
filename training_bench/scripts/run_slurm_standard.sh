#!/usr/bin/env bash
#SBATCH --job-name=mnist_std_train
#SBATCH --nodes=3
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    printf 'This script is intended for Slurm. Submit with:\n  sbatch scripts/run_slurm_standard.sh\n' >&2
    printf '(Or run inside an interactive salloc session.)\n' >&2
    exit 1
fi

# Resolve project root reliably even when sbatch executes a spooled copy of this script.
if [[ -n "${BENCH_ROOT:-}" && -f "$BENCH_ROOT/CMakeLists.txt" ]]; then
    ROOT="$(cd "$BENCH_ROOT" && pwd)"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/CMakeLists.txt" ]]; then
    ROOT="$(cd "$SLURM_SUBMIT_DIR" && pwd)"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/training_bench/CMakeLists.txt" ]]; then
    ROOT="$(cd "$SLURM_SUBMIT_DIR/training_bench" && pwd)"
elif [[ -n "${SLURM_SUBMIT_DIR:-}" && -f "$SLURM_SUBMIT_DIR/../CMakeLists.txt" && -d "$SLURM_SUBMIT_DIR/../src" ]]; then
    ROOT="$(cd "$SLURM_SUBMIT_DIR/.." && pwd)"
else
    ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
fi

BUILD_DIR="${BUILD_DIR:-$ROOT/build}"
BIN_DIR="$BUILD_DIR"
RUN_DIR="${RUN_DIR:-$ROOT/run/slurm_standard_${SLURM_JOB_ID}}"
mkdir -p "$RUN_DIR"
RUN_DIR="$(cd "$RUN_DIR" && pwd)"

if [[ "${SKIP_CMAKE_BUILD:-0}" != "1" ]]; then
    cmake -S "$ROOT" -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=Release >/dev/null
    cmake --build "$BUILD_DIR" --parallel 4 >/dev/null
fi

if command -v scontrol >/dev/null 2>&1 && [[ -n "${SLURM_JOB_NODELIST:-}" ]]; then
    mapfile -t NODES < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
else
    NODES=("$(hostname)")
fi
NUM_NODES="${#NODES[@]}"
PREP_NODE="${NODES[0]}"
TRAIN_NODE="${NODES[$((1 % NUM_NODES))]}"
VAL_NODE="${NODES[$((2 % NUM_NODES))]}"

DATA_DIR="${DATA_DIR:-$ROOT/data/mnist}"
TRAIN_SAMPLES="${TRAIN_SAMPLES:-60000}"
VAL_SAMPLES="${VAL_SAMPLES:-10000}"
FEATURES="${FEATURES:-784}"
CLASSES="${CLASSES:-10}"
HIDDEN="${HIDDEN:-128}"
EPOCHS="${EPOCHS:-5}"
BATCH_SIZE="${BATCH_SIZE:-128}"
IO_CHUNK="${IO_CHUNK:-256}"
ASYNC_PREFETCH="${ASYNC_PREFETCH:-1}"
AUGMENT="${AUGMENT:-0}"
SHUFFLE="${SHUFFLE:-1}"
LR="${LR:-0.05}"
LR_DECAY="${LR_DECAY:-0.95}"
MOMENTUM="${MOMENTUM:-0.9}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0001}"
CHECKPOINT_EVERY_EPOCH="${CHECKPOINT_EVERY_EPOCH:-1}"
MIN_ACCURACY="${MIN_ACCURACY:-0.0}"
SEED="${SEED:-42}"
DEFAULT_THREADS="${SLURM_CPUS_PER_TASK:-1}"
PREPROCESS_THREADS="${PREPROCESS_THREADS:-$DEFAULT_THREADS}"
TRAIN_THREADS="${TRAIN_THREADS:-$DEFAULT_THREADS}"
VALIDATE_THREADS="${VALIDATE_THREADS:-$DEFAULT_THREADS}"
# Default FSYNC=1 on shared HPC filesystems for cross-node close-to-open consistency.
FSYNC="${FSYNC:-1}"
VALIDATE="${VALIDATE:-1}"

TRAIN_IMAGES="$DATA_DIR/train-images-idx3-ubyte"
TRAIN_LABELS="$DATA_DIR/train-labels-idx1-ubyte"
VAL_IMAGES="$DATA_DIR/t10k-images-idx3-ubyte"
VAL_LABELS="$DATA_DIR/t10k-labels-idx1-ubyte"

if [[ ! -f "$TRAIN_IMAGES" || ! -f "$TRAIN_LABELS" || ! -f "$VAL_IMAGES" || ! -f "$VAL_LABELS" ]]; then
    printf 'MNIST files not found in %s; run scripts/download_dataset.sh on a login node first\n' "$DATA_DIR" >&2
    exit 1
fi

CHECKPOINTS=$([[ "$CHECKPOINT_EVERY_EPOCH" == "1" ]] && echo "$EPOCHS" || echo 1)

if [[ -t 1 && -z "${NO_COLOR:-}" ]]; then
    C_BOLD=$'\033[1m'; C_DIM=$'\033[2m'; C_CYAN=$'\033[1;36m'; C_GREEN=$'\033[1;32m'; C_RESET=$'\033[0m'
else
    C_BOLD=""; C_DIM=""; C_CYAN=""; C_GREEN=""; C_RESET=""
fi

printf '\n%s==============================================================================%s\n' "$C_CYAN" "$C_RESET"
printf '  %sMNIST C++ Training I/O Benchmark%s  |  %sSlurm Standard (Job %s, %d node(s))%s\n' "$C_BOLD" "$C_RESET" "$C_GREEN" "$SLURM_JOB_ID" "$NUM_NODES" "$C_RESET"
printf '%s==============================================================================%s\n' "$C_CYAN" "$C_RESET"
printf '  %-16s : %s (%d train / %d val samples)\n' "Dataset" "$DATA_DIR" "$TRAIN_SAMPLES" "$([[ "$VALIDATE" == "1" ]] && echo "$VAL_SAMPLES" || echo 0)"
printf '  %-16s : MLP %d -> %d -> %d  |  Epochs: %d  |  Batch: %d  |  LR: %s\n' "Model & Optim" "$FEATURES" "$HIDDEN" "$CLASSES" "$EPOCHS" "$BATCH_SIZE" "$LR"
printf '  %-16s : preprocess=%s (%dt), train=%s (%dt), validate=%s (%dt)\n' \
    "Slurm Placement" "$PREP_NODE" "$PREPROCESS_THREADS" "$TRAIN_NODE" "$TRAIN_THREADS" "$VAL_NODE" "$VALIDATE_THREADS"
printf '  %-16s : Shared FS dir=%s  |  fsync=%s\n' "Staging Storage" "$RUN_DIR" "$([[ "$FSYNC" == "1" ]] && echo ON || echo OFF)"
printf '%s------------------------------------------------------------------------------%s\n' "$C_DIM" "$C_RESET"
printf '  Running sequential srun stages across shared storage ...\n'

rm -f "$RUN_DIR/train_stream.f32" "$RUN_DIR/model_stream.f32" \
      "$RUN_DIR/preprocess.log" "$RUN_DIR/train.log" "$RUN_DIR/validate.log"

run_srun_stage() {
    local stage_name="$1"
    local node="$2"
    local cpus="$3"
    shift 3
    if ! srun --overlap -N 1 -n 1 -c "$cpus" -w "$node" "$@" >"$RUN_DIR/$stage_name.log" 2>&1; then
        printf '\nError in Slurm stage %s (node %s):\n' "$stage_name" "$node" >&2
        cat "$RUN_DIR/$stage_name.log" >&2
        exit 1
    fi
}

t_start_ns="$(date +%s%N)"

run_srun_stage preprocess "$PREP_NODE" "$PREPROCESS_THREADS" \
    "$BIN_DIR/preprocess" \
    --images "$TRAIN_IMAGES" \
    --labels "$TRAIN_LABELS" \
    --output "$RUN_DIR/train_stream.f32" \
    --samples "$TRAIN_SAMPLES" \
    --features "$FEATURES" \
    --classes "$CLASSES" \
    --io-chunk "$IO_CHUNK" \
    --augment "$AUGMENT" \
    --seed "$SEED" \
    --threads "$PREPROCESS_THREADS" \
    --fsync "$FSYNC"

run_srun_stage train "$TRAIN_NODE" "$TRAIN_THREADS" \
    "$BIN_DIR/train" \
    --input "$RUN_DIR/train_stream.f32" \
    --model-output "$RUN_DIR/model_stream.f32" \
    --samples "$TRAIN_SAMPLES" \
    --features "$FEATURES" \
    --hidden "$HIDDEN" \
    --classes "$CLASSES" \
    --epochs "$EPOCHS" \
    --batch-size "$BATCH_SIZE" \
    --io-chunk "$IO_CHUNK" \
    --async-prefetch "$ASYNC_PREFETCH" \
    --shuffle "$SHUFFLE" \
    --lr "$LR" \
    --lr-decay "$LR_DECAY" \
    --momentum "$MOMENTUM" \
    --weight-decay "$WEIGHT_DECAY" \
    --checkpoint-every-epoch "$CHECKPOINT_EVERY_EPOCH" \
    --seed "$SEED" \
    --threads "$TRAIN_THREADS" \
    --fsync "$FSYNC"

if [[ "$VALIDATE" == "1" ]]; then
    run_srun_stage validate "$VAL_NODE" "$VALIDATE_THREADS" \
        "$BIN_DIR/validate" \
        --model-input "$RUN_DIR/model_stream.f32" \
        --images "$VAL_IMAGES" \
        --labels "$VAL_LABELS" \
        --samples "$VAL_SAMPLES" \
        --features "$FEATURES" \
        --hidden "$HIDDEN" \
        --classes "$CLASSES" \
        --checkpoints "$CHECKPOINTS" \
        --min-accuracy "$MIN_ACCURACY" \
        --threads "$VALIDATE_THREADS"
fi

t_end_ns="$(date +%s%N)"
wall_ms="$(LC_ALL=C awk -v s="$t_start_ns" -v e="$t_end_ns" 'BEGIN { printf "%.3f", (e - s) / 1000000.0 }')"
stream_bytes="$(wc -c <"$RUN_DIR/train_stream.f32" | tr -d ' ')"
model_bytes="$(wc -c <"$RUN_DIR/model_stream.f32" | tr -d ' ')"
staged_bytes=$((stream_bytes + model_bytes))

if [[ "${RAW_LOGS:-0}" == "1" ]]; then
    for app in preprocess train validate; do
        [[ -f "$RUN_DIR/$app.log" ]] && cat "$RUN_DIR/$app.log"
    done
fi

LC_ALL=C awk \
    -v wall_ms="$wall_ms" -v staged_bytes="$staged_bytes" -v run_dir="$RUN_DIR" \
    -v bold="$C_BOLD" -v dim="$C_DIM" -v cyan="$C_CYAN" -v green="$C_GREEN" -v reset="$C_RESET" '
function kv(line, key,    pat, s) {
    pat = key "=[^ ]+"
    if (match(line, pat)) { s = substr(line, RSTART, RLENGTH); sub("^" key "=", "", s); return s }
    return ""
}
function fmt_ms(ms) { return (ms == "" || ms + 0 < 0) ? sprintf("%10s", "-") : sprintf("%7.1f ms", ms + 0) }
function fmt_mb(b)  { return (b == "") ? sprintf("%9s", "-") : sprintf("%6.1f MB", (b + 0) / 1048576.0) }
/^TRAIN / {
    ep_str = kv($0, "epoch"); split(ep_str, p, "/"); ep = p[1] + 0
    if (ep > max_ep) max_ep = ep
    ep_label[ep] = ep_str; ep_lr[ep] = kv($0, "lr") + 0
    ep_tloss[ep] = kv($0, "loss") + 0; ep_tacc[ep] = (kv($0, "accuracy") + 0) * 100.0
}
/^VALIDATE / {
    ep = kv($0, "epoch") + 0; has_val_ep[ep] = 1
    ep_vloss[ep] = kv($0, "val_loss") + 0; ep_vacc[ep] = (kv($0, "val_accuracy") + 0) * 100.0
}
/^VALIDATION / {
    has_final_val = 1; final_samples = kv($0, "samples") + 0
    final_loss = kv($0, "final_loss") + 0; final_acc = (kv($0, "final_accuracy") + 0) * 100.0
}
/^BUFFER / {
    has_buf = 1; buf_samples = kv($0, "samples") + 0; buf_ram_mb = kv($0, "ram_mb") + 0
    buf_async = kv($0, "async_prefetch") + 0; buf_reader_ms = kv($0, "reader_io_ms") + 0
    buf_wait_ms = kv($0, "train_wait_ms") + 0; buf_first_ms = kv($0, "first_batch_ready_ms") + 0
}
/^METRICS / {
    st = kv($0, "stage"); seen[st] = 1
    el[st] = kv($0, "elapsed_ms") + 0; io[st] = kv($0, "io_ms") + 0; cp[st] = kv($0, "compute_ms") + 0
    rd[st] = kv($0, "bytes_read") + 0; wr[st] = kv($0, "bytes_written") + 0
    fr[st] = kv($0, "first_read_ms") + 0; fw[st] = kv($0, "first_write_ms") + 0
}
END {
    printf "\n  %sTraining & Validation Progress%s\n", bold, reset
    printf "  %s--------------------------------------------------------------------------%s\n", dim, reset
    printf "   %s%-7s  %8s   %11s   %10s   %11s   %10s%s\n", bold, "Epoch", "LR", "Train Loss", "Train Acc", "Val Loss", "Val Acc", reset
    printf "  %s--------------------------------------------------------------------------%s\n", dim, reset
    for (e = 1; e <= max_ep; e++) {
        vl = has_val_ep[e] ? sprintf("%11.4f", ep_vloss[e]) : sprintf("%11s", "-")
        va = has_val_ep[e] ? sprintf("%9.2f%%", ep_vacc[e])  : sprintf("%10s", "-")
        printf "   %-7s  %8.4f   %11.4f   %9.2f%%   %s   %s\n", ep_label[e], ep_lr[e], ep_tloss[e], ep_tacc[e], vl, va
    }
    printf "  %s--------------------------------------------------------------------------%s\n", dim, reset
    printf "\n  %sStage Timing & I/O Breakdown%s\n", bold, reset
    printf "  %s--------------------------------------------------------------------------%s\n", dim, reset
    printf "   %s%-11s %10s %10s %10s %9s %9s  %-15s%s\n", bold, "Stage", "Wall Time", "Compute", "I/O Wait", "Read", "Written", "1st R/W (ms)", reset
    printf "  %s--------------------------------------------------------------------------%s\n", dim, reset
    ord[1] = "preprocess"; ord[2] = "train"; ord[3] = "validate"; sum_ms = 0
    for (i = 1; i <= 3; i++) {
        st = ord[i]; if (!seen[st]) continue; sum_ms += el[st]
        frs = (fr[st] >= 0) ? sprintf("%.1f", fr[st]) : "-"
        fws = (fw[st] >= 0) ? sprintf("%.1f", fw[st]) : "-"
        printf "   %-11s %s %s %s %s %s  %-15s\n", st, fmt_ms(el[st]), fmt_ms(cp[st]), fmt_ms(io[st]), fmt_mb(rd[st]), fmt_mb(wr[st]), frs " -> " fws
    }
    printf "  %s--------------------------------------------------------------------------%s\n", dim, reset
    printf "\n  %sPipeline & RAM Buffer Summary%s\n", bold, reset
    printf "  %s--------------------------------------------------------------------------%s\n", dim, reset
    printf "   %-25s : %s%.1f ms%s (%.2f s)\n", "Total Pipeline Wall Time", green, wall_ms + 0, reset, (wall_ms + 0) / 1000.0
    printf "   %-25s : %.1f ms (sequential execution)\n", "Sum of Stage Wall Times", sum_ms
    printf "   %-25s : %.1f MB\n", "Staged Shared FS Data", (staged_bytes + 0) / 1048576.0
    if (has_buf) {
        if (buf_async == 1) {
            hid = (buf_reader_ms > 0) ? ((1.0 - (buf_wait_ms / buf_reader_ms)) * 100.0) : 100.0
            if (hid < 0) hid = 0.0
            printf "   %-25s : %.1f MB (%d samples, async prefetch ON)\n", "Train RAM Buffer", buf_ram_mb, buf_samples
            printf "   %-25s : %.2f ms  |  SGD stalled on read: %s%.2f ms%s / %.1f ms (%.1f%% I/O hidden)\n", "1st Batch Ready Latency", buf_first_ms, green, buf_wait_ms, reset, buf_reader_ms, hid
        } else {
            printf "   %-25s : %.1f MB (%d samples, synchronous read: %.1f ms)\n", "Train RAM Buffer", buf_ram_mb, buf_samples, buf_reader_ms
        }
    }
    if (has_final_val) {
        printf "   %-25s : %s%.2f%% accuracy%s (loss %.4f on %d samples)\n", "Final Validation Result", green, final_acc, reset, final_loss, final_samples
    }
    printf "   %-25s : %s/*.log\n", "Raw Machine Logs", run_dir
    printf "%s==============================================================================%s\n\n", cyan, reset
}' "$RUN_DIR"/preprocess.log "$RUN_DIR"/train.log $([[ -f "$RUN_DIR/validate.log" ]] && echo "$RUN_DIR/validate.log")
