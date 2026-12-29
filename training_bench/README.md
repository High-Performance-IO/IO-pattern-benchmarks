# Capio C++ AI Training & Streaming I/O Benchmark (MNIST)

A pure C++17 neural network training I/O benchmark designed for **Capio 2.x**
(`LD_PRELOAD=libcapio_posix.so` / `libcapio_posix_fs.so`). All compute stages
(`preprocess`, `train`, `validate`) are standalone compiled C++17 binaries; for
local convenience, a zero-dependency Python 3 `curses` Terminal UI
(`scripts/run_local.py`) configures and runs both **Sequential (Standard)** and
**Capio 2.x Streaming** experiments back-to-back and prints a side-by-side
comparison report.

The original parent directory (`../`) remains untouched so you can switch back
to the previous forward-only (`project -> convolve`) example at any time.

## Pipeline Overview

```text
[MNIST IDX Raw Files (uint8)]
        │
        ▼
   preprocess  ──(Capio stream: train_stream.f32)──▶  train [Async RAM Buffer]  ──(Capio stream: model_stream.f32)──▶  validate
 (stream chunks:                                  (Epoch 1: trains immediately on                                   (evaluates per-epoch
  decode uint8,                                    arriving batches while buffering                                  loss & accuracy on
  standardize to                                   in RAM; Epochs 2..E: shuffled                                     MNIST t10k live)
  float32)                                         in-RAM replay + SGD)
```

### How Streaming + Async RAM Buffering Improves Training I/O

1. **Immediate Chunk-by-Chunk Preprocessing (`preprocess`)**:
   Reads raw MNIST `uint8` images (`47 MB`) in small `--io-chunk` slices,
   standardizes pixels (`(px / 255 - 0.1307) / 0.3081`) into `float32` records
   (`180 MB`), and writes each chunk immediately (`first_write_ms < 2 ms`)
   without loading the whole dataset first.

2. **Asynchronous RAM Stream Buffer in `train` (`AsyncRamStreamBuffer`)**:
   - **Epoch 1 (Live Overlapped Streaming)**: A background reader thread buffers
     incoming stream chunks from Capio into pre-allocated RAM (`180 MB` for full
     MNIST) and immediately wakes the training thread as soon as the next
     mini-batch arrives (`first_batch_ready_ms`). Epoch 1 starts training within
     milliseconds of `preprocess` starting, hiding preprocessing and I/O latency
     behind SGD compute and avoiding any `180 MB` intermediate disk write/read.
   - **Epochs `2..E` (In-RAM Shuffled Replay)**: Once Epoch 1 finishes, all
     60,000 preprocessed samples reside in `train`'s RAM buffer, so subsequent
     epochs shuffle indices and train directly at memory speed with zero
     repeated disk or stream reads.

3. **Overlapped Live Checkpoint Validation (`validate`)**:
   While `train` runs Epoch 1, `validate` preloads the 10,000 MNIST `t10k` test
   samples. At the end of each epoch, `train` writes the model weights to
   `model_stream.f32` (`commit: on_termination`), allowing `validate` to
   compute Epoch `k`'s validation loss and accuracy concurrently while `train`
   is already running Epoch `k + 1`.

4. **Direct Linux Syscall Layer (`src/linux_io.hpp`)**:
   All file operations (`openat`, `read`, `write`, `fsync`, `close`) use
   `syscall(2)` directly so Capio's `LD_PRELOAD` POSIX interceptor captures
   every stream call reliably across `glibc` versions.

## Scripts Included

`scripts/` contains strictly four self-contained files:

| Script | Purpose |
| --- | --- |
| `scripts/download_dataset.sh` | Downloads and verifies **MNIST** (default) or `DATASET=fashion-mnist` |
| `scripts/run_local.py` | Zero-dependency Python 3 `curses` TUI & CLI runner for Sequential + Capio comparison |
| `scripts/run_slurm_standard.sh` | Slurm batch script (`sbatch`) for standard shared-filesystem execution across nodes |
| `scripts/run_slurm_capio.sh` | Slurm batch script (`sbatch`) launching `capio_server` per node + concurrent `srun` stages |

## Build, Download & Quick Test

Requires CMake (`>= 3.16`), pthreads, a C++17 compiler (OpenMP is auto-detected
if available), and standard Python 3 (`curses`, no pip packages needed).

```bash
# 1. Download MNIST into data/mnist/
scripts/download_dataset.sh

# 2. Build C++17 binaries (preprocess, train, validate) and run CTest check
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure -V
```

## Running Locally (Interactive TUI & Side-by-Side Comparison)

Launch the interactive Terminal UI directly:

```bash
scripts/run_local.py
```

Inside the TUI:
- Choose **Experiment Mode**: `< both (Sequential + Capio) >` (default), `< standard >`, or `< capio >`.
- Configure **Capio Build / Install Dir** (auto-detected if global; prompts automatically with `Tab` directory completion if missing), **Capio Storage Backend** (`memory` vs. `fs`), **Sequential Disk `fsync()`**, MLP hidden units, epochs, batch/chunk sizes, learning rate, and OpenMP threads.
- Press `d` to download MNIST if missing, or press `Enter` / `r` to run and inspect the scrollable **Side-by-Side Comparison Report** (which is also printed permanently to your terminal on exit).

You can also run `scripts/run_local.py` non-interactively via CLI flags:

```bash
# Side-by-side Sequential vs. Capio comparison without TUI:
scripts/run_local.py --no-tui --mode both --capio-build-dir /path/to/capio/build --hidden 64 --epochs 5

# Sequential baseline only:
scripts/run_local.py --no-tui --mode standard --fsync 1 --hidden 64 --epochs 5
```

## Running on Slurm (`sbatch`)

Both Slurm scripts default to `#SBATCH --nodes=3` (placing `preprocess` on node 0,
`train` on node 1, and `validate` on node 2, adapting automatically if you pass
`--nodes=1` or `--nodes=2` to `sbatch`) and are fully self-contained under
Slurm's job spool directory:

```bash
# 1. Slurm Standard (stages train_stream.f32 and model_stream.f32 via shared cluster FS with FSYNC=1)
sbatch scripts/run_slurm_standard.sh

# 2. Slurm Capio (spawns capio_server on each allocated node and streams concurrently across nodes)
CAPIO_BUILD_DIR=/shared/path/to/capio/build \
BACKEND=memory \
sbatch scripts/run_slurm_capio.sh
```
