#!/usr/bin/env python3
"""
Zero-dependency Terminal UI (curses)runner for configuring, running, and
visually comparing Sequential (Standard POSIX disk-staged) vs. Capio 2.x
Streaming on the C++17 MNIST training workflow (preprocess -> train -> validate).
"""

from __future__ import annotations

import argparse
import curses
import glob
import locale
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass
class ExperimentConfig:
    mode: str = "both"  # "both", "standard", "capio"
    capio_build_dir: str = os.environ.get("CAPIO_BUILD_DIR", "")
    capio_backend: str = os.environ.get("BACKEND", "memory")  # "memory" or "fs"
    capio_start_delay: float = float(os.environ.get("CAPIO_START_DELAY", "1.0"))
    fsync: bool = os.environ.get("FSYNC", "1") != "0"

    data_dir: str = os.environ.get("DATA_DIR", str(ROOT / "data" / "mnist"))
    train_samples: int = int(os.environ.get("TRAIN_SAMPLES", "60000"))
    val_samples: int = int(os.environ.get("VAL_SAMPLES", "10000"))
    features: int = int(os.environ.get("FEATURES", "784"))
    classes: int = int(os.environ.get("CLASSES", "10"))
    hidden: int = int(os.environ.get("HIDDEN", "128"))
    epochs: int = int(os.environ.get("EPOCHS", "5"))
    batch_size: int = int(os.environ.get("BATCH_SIZE", "128"))
    io_chunk: int = int(os.environ.get("IO_CHUNK", "256"))
    lr: float = float(os.environ.get("LR", "0.05"))
    lr_decay: float = float(os.environ.get("LR_DECAY", "0.95"))
    momentum: float = float(os.environ.get("MOMENTUM", "0.9"))
    weight_decay: float = float(os.environ.get("WEIGHT_DECAY", "0.0001"))

    async_prefetch: bool = os.environ.get("ASYNC_PREFETCH", "1") != "0"
    augment: bool = os.environ.get("AUGMENT", "0") != "0"
    shuffle: bool = os.environ.get("SHUFFLE", "1") != "0"
    checkpoint_every_epoch: bool = os.environ.get("CHECKPOINT_EVERY_EPOCH", "1") != "0"
    validate: bool = os.environ.get("VALIDATE", "1") != "0"
    min_accuracy: float = float(os.environ.get("MIN_ACCURACY", "0.0"))
    seed: int = int(os.environ.get("SEED", "42"))

    preprocess_threads: int = int(os.environ.get("PREPROCESS_THREADS", "2"))
    train_threads: int = int(os.environ.get("TRAIN_THREADS", "4"))
    validate_threads: int = int(os.environ.get("VALIDATE_THREADS", "2"))
    omp_wait_policy: str = os.environ.get("OMP_WAIT_POLICY", "PASSIVE").upper()

    build_dir: str = os.environ.get("BUILD_DIR", str(ROOT / "build"))
    skip_build: bool = os.environ.get("SKIP_CMAKE_BUILD", "0") == "1"


@dataclass
class StageMetrics:
    stage: str
    elapsed_ms: float = 0.0
    io_ms: float = 0.0
    compute_ms: float = 0.0
    bytes_read: int = 0
    bytes_written: int = 0
    io_mb_s: float = 0.0
    first_read_ms: float = -1.0
    first_write_ms: float = -1.0
    # Wall-clock offsets relative to end-to-end workflow t=0:
    wall_start_ms: float = 0.0
    wall_end_ms: float = 0.0


@dataclass
class EpochRow:
    epoch: int
    total_epochs: int
    lr: float = 0.0
    train_loss: float = 0.0
    train_acc: float = 0.0
    val_loss: Optional[float] = None
    val_acc: Optional[float] = None


@dataclass
class BufferInfo:
    samples: int = 0
    ram_mb: float = 0.0
    async_prefetch: bool = True
    reader_io_ms: float = 0.0
    train_wait_ms: float = 0.0
    first_batch_ready_ms: float = 0.0


@dataclass
class RunResult:
    label: str
    mode_key: str  # "standard" or "capio"
    backend_detail: str
    workflow_wall_ms: float  # True end-to-end workflow time (first stage start -> last stage end)
    staged_bytes: int
    run_dir: Path
    epochs: Dict[int, EpochRow] = field(default_factory=dict)
    stages: Dict[str, StageMetrics] = field(default_factory=dict)
    buffer: Optional[BufferInfo] = None
    final_val_loss: Optional[float] = None
    final_val_acc: Optional[float] = None
    final_val_samples: int = 0


# ---------------------------------------------------------------------------
# Dataset & Capio Discovery
# ---------------------------------------------------------------------------

def dataset_present(data_dir: str) -> bool:
    base = Path(os.path.expanduser(data_dir))
    needed = (
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
    )
    return all((base / name).is_file() for name in needed)


def required_preload_name(backend: str) -> str:
    return "libcapio_posix.so" if backend == "memory" else "libcapio_posix_fs.so"


def find_global_preload(lib_name: str, server_bin: Optional[str]) -> Optional[str]:
    env_preload = os.environ.get("CAPIO_PRELOAD", "")
    if env_preload and Path(env_preload).is_file():
        return str(Path(env_preload).resolve())

    search_dirs: List[Path] = []
    if server_bin:
        prefix = Path(server_bin).resolve().parent.parent
        search_dirs.extend([prefix / "lib", prefix / "lib64"])

    ld_path = os.environ.get("LD_LIBRARY_PATH", "")
    if ld_path:
        search_dirs.extend(Path(p) for p in ld_path.split(":") if p)

    search_dirs.extend(
        Path(p)
        for p in ("/usr/local/lib", "/usr/local/lib64", "/usr/lib", "/usr/lib64", "/lib", "/lib64")
    )

    for d in search_dirs:
        candidate = d / lib_name
        if candidate.is_file():
            return str(candidate.resolve())

    ldconfig = shutil.which("ldconfig")
    if ldconfig:
        try:
            proc = subprocess.run(
                [ldconfig, "-p"], capture_output=True, text=True, check=False
            )
            for line in proc.stdout.splitlines():
                tokens = line.strip().split()
                if tokens and tokens[0] == lib_name and "=>" in tokens:
                    cand = Path(tokens[-1])
                    if cand.is_file():
                        return str(cand.resolve())
        except OSError:
            pass
    return None


def resolve_capio(
    capio_build_dir: str, backend: str
) -> Tuple[Optional[str], Optional[str], List[str], str]:
    lib_name = required_preload_name(backend)
    raw_dir = capio_build_dir.strip()

    if not raw_dir:
        global_srv = shutil.which("capio_server")
        if global_srv:
            global_lib = find_global_preload(lib_name, global_srv)
            if global_lib:
                return global_srv, global_lib, [], f"Global ({global_srv})"
        return None, None, [], f"Not found globally (need {lib_name} & capio_server)"

    root = Path(os.path.expanduser(raw_dir))
    if not root.is_dir():
        return None, None, [], f"Directory not found: {root}"
    root = root.resolve()

    server_bin: Optional[str] = None
    for rel in ("bin/capio_server", "src/server/capio_server", "capio_server"):
        cand = root / rel
        if cand.is_file() and os.access(cand, os.X_OK):
            server_bin = str(cand)
            break
    if not server_bin:
        for path in root.rglob("capio_server"):
            if path.is_file() and os.access(path, os.X_OK):
                server_bin = str(path)
                break
    if not server_bin:
        return None, None, [], f"capio_server not found inside {root}"

    preload_so: Optional[str] = None
    env_preload = os.environ.get("CAPIO_PRELOAD", "")
    if env_preload and Path(env_preload).is_file():
        preload_so = str(Path(env_preload).resolve())
    else:
        for rel in (f"lib/{lib_name}", f"lib64/{lib_name}", f"src/posix/{lib_name}"):
            cand = root / rel
            if cand.exists():
                preload_so = str(cand.resolve())
                break
        if not preload_so:
            for path in root.rglob(lib_name):
                if path.is_file() or path.is_symlink():
                    preload_so = str(path.resolve())
                    break

    if not preload_so:
        return None, None, [], f"{lib_name} not found inside {root}"

    so_dirs: List[str] = []
    seen = set()
    for so_file in root.rglob("*.so*"):
        parent = str(so_file.parent)
        if parent not in seen:
            seen.add(parent)
            so_dirs.append(parent)

    return server_bin, preload_so, so_dirs, f"Ready ({Path(server_bin).parent.name}/capio_server)"


# ---------------------------------------------------------------------------
# Execution & Timing Engine
# ---------------------------------------------------------------------------

KV_RE = re.compile(r"([a-zA-Z0-9_]+)=([^\s]+)")


def parse_kv(line: str) -> Dict[str, str]:
    return dict(KV_RE.findall(line))


def parse_run_logs(
    label: str,
    mode_key: str,
    backend_detail: str,
    workflow_wall_ms: float,
    staged_bytes: int,
    run_dir: Path,
    stage_windows: Dict[str, Tuple[float, float]],
) -> RunResult:
    res = RunResult(
        label=label,
        mode_key=mode_key,
        backend_detail=backend_detail,
        workflow_wall_ms=workflow_wall_ms,
        staged_bytes=staged_bytes,
        run_dir=run_dir,
    )

    for stage_name in ("preprocess", "train", "validate"):
        log_file = run_dir / f"{stage_name}.log"
        if not log_file.is_file():
            continue
        for raw in log_file.read_text(errors="replace").splitlines():
            line = raw.strip()
            if not line:
                continue
            kv = parse_kv(line)
            if line.startswith("TRAIN ") and "epoch" in kv:
                ep_s, tot_s = kv["epoch"].split("/")
                ep = int(ep_s)
                row = res.epochs.setdefault(ep, EpochRow(epoch=ep, total_epochs=int(tot_s)))
                row.lr = float(kv.get("lr", 0.0))
                row.train_loss = float(kv.get("loss", 0.0))
                row.train_acc = float(kv.get("accuracy", 0.0)) * 100.0
            elif line.startswith("VALIDATE ") and "epoch" in kv:
                ep = int(kv["epoch"])
                ck_tot = int(kv.get("checkpoint", "1/1").split("/")[-1])
                row = res.epochs.setdefault(ep, EpochRow(epoch=ep, total_epochs=ck_tot))
                row.val_loss = float(kv.get("val_loss", 0.0))
                row.val_acc = float(kv.get("val_accuracy", 0.0)) * 100.0
            elif line.startswith("VALIDATION "):
                res.final_val_samples = int(kv.get("samples", 0))
                res.final_val_loss = float(kv.get("final_loss", 0.0))
                res.final_val_acc = float(kv.get("final_accuracy", 0.0)) * 100.0
            elif line.startswith("BUFFER "):
                res.buffer = BufferInfo(
                    samples=int(kv.get("samples", 0)),
                    ram_mb=float(kv.get("ram_mb", 0.0)),
                    async_prefetch=int(kv.get("async_prefetch", 1)) != 0,
                    reader_io_ms=float(kv.get("reader_io_ms", 0.0)),
                    train_wait_ms=float(kv.get("train_wait_ms", 0.0)),
                    first_batch_ready_ms=float(kv.get("first_batch_ready_ms", 0.0)),
                )
            elif line.startswith("METRICS ") and "stage" in kv:
                st = kv["stage"]
                w_start, w_end = stage_windows.get(st, (0.0, float(kv.get("elapsed_ms", 0.0))))
                res.stages[st] = StageMetrics(
                    stage=st,
                    elapsed_ms=float(kv.get("elapsed_ms", 0.0)),
                    io_ms=float(kv.get("io_ms", 0.0)),
                    compute_ms=float(kv.get("compute_ms", 0.0)),
                    bytes_read=int(kv.get("bytes_read", 0)),
                    bytes_written=int(kv.get("bytes_written", 0)),
                    io_mb_s=float(kv.get("io_mb_s", 0.0)),
                    first_read_ms=float(kv.get("first_read_ms", -1.0)),
                    first_write_ms=float(kv.get("first_write_ms", -1.0)),
                    wall_start_ms=w_start,
                    wall_end_ms=w_end,
                )
    return res


def inspect_live_logs(run_dir: Path, total_epochs: int) -> Tuple[int, str, str]:
    """Returns (completed_epochs, train_summary, val_summary)."""
    train_log = run_dir / "train.log"
    val_log = run_dir / "validate.log"
    done_ep = 0
    train_txt = "waiting for stream..."
    val_txt = "waiting for checkpoint..."
    if train_log.is_file():
        for line in train_log.read_text(errors="replace").splitlines():
            if line.startswith("TRAIN "):
                kv = parse_kv(line)
                ep_s = kv.get("epoch", "0/1").split("/")[0]
                done_ep = int(ep_s)
                train_txt = (
                    f"Epoch {kv.get('epoch', '?')} | "
                    f"loss {float(kv.get('loss', 0.0)):.4f} | "
                    f"acc {float(kv.get('accuracy', 0.0)) * 100:.2f}%"
                )
    if val_log.is_file():
        for line in val_log.read_text(errors="replace").splitlines():
            if line.startswith("VALIDATE "):
                kv = parse_kv(line)
                val_txt = (
                    f"Epoch {kv.get('epoch', '?')} | "
                    f"val acc {float(kv.get('val_accuracy', 0.0)) * 100:.2f}%"
                )
    return min(done_ep, max(1, total_epochs)), train_txt, val_txt


def ensure_built(cfg: ExperimentConfig, on_progress=None) -> Path:
    build_dir = Path(os.path.expanduser(cfg.build_dir)).resolve()
    bins_exist = all((build_dir / b).is_file() for b in ("preprocess", "train", "validate"))
    if cfg.skip_build and bins_exist:
        return build_dir

    if on_progress:
        on_progress("Building C++17 Binaries", 0.0, 0, cfg.epochs, "Running CMake Release build...", "", "")
    subprocess.run(
        ["cmake", "-S", str(ROOT), "-B", str(build_dir), "-DCMAKE_BUILD_TYPE=Release"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    subprocess.run(
        ["cmake", "--build", str(build_dir), "--parallel", "4"],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )
    return build_dir


def terminate_proc(proc: Optional[subprocess.Popen]) -> None:
    if proc is None or proc.poll() is not None:
        return
    try:
        proc.terminate()
        proc.wait(timeout=1.5)
    except Exception:
        try:
            proc.kill()
            proc.wait(timeout=1.0)
        except Exception:
            pass


def build_stage_commands(
    cfg: ExperimentConfig,
    bin_dir: Path,
    train_stream_path: Path,
    model_stream_path: Path,
    use_fsync: bool,
) -> Dict[str, List[str]]:
    data_dir = Path(os.path.expanduser(cfg.data_dir)).resolve()
    train_images = data_dir / "train-images-idx3-ubyte"
    train_labels = data_dir / "train-labels-idx1-ubyte"
    val_images = data_dir / "t10k-images-idx3-ubyte"
    val_labels = data_dir / "t10k-labels-idx1-ubyte"

    for p in (train_images, train_labels):
        if not p.is_file():
            raise RuntimeError(f"Dataset file missing: {p}\nRun scripts/download_dataset.sh first.")
    if cfg.validate:
        for p in (val_images, val_labels):
            if not p.is_file():
                raise RuntimeError(
                    f"Validation file missing: {p}\nRun scripts/download_dataset.sh first."
                )

    checkpoints = cfg.epochs if cfg.checkpoint_every_epoch else 1
    fsync_flag = "1" if use_fsync else "0"

    cmds: Dict[str, List[str]] = {
        "preprocess": [
            str(bin_dir / "preprocess"),
            "--images", str(train_images),
            "--labels", str(train_labels),
            "--output", str(train_stream_path),
            "--samples", str(cfg.train_samples),
            "--features", str(cfg.features),
            "--classes", str(cfg.classes),
            "--io-chunk", str(cfg.io_chunk),
            "--augment", "1" if cfg.augment else "0",
            "--seed", str(cfg.seed),
            "--threads", str(cfg.preprocess_threads),
            "--fsync", fsync_flag,
        ],
        "train": [
            str(bin_dir / "train"),
            "--input", str(train_stream_path),
            "--model-output", str(model_stream_path),
            "--samples", str(cfg.train_samples),
            "--features", str(cfg.features),
            "--hidden", str(cfg.hidden),
            "--classes", str(cfg.classes),
            "--epochs", str(cfg.epochs),
            "--batch-size", str(cfg.batch_size),
            "--io-chunk", str(cfg.io_chunk),
            "--async-prefetch", "1" if cfg.async_prefetch else "0",
            "--shuffle", "1" if cfg.shuffle else "0",
            "--lr", str(cfg.lr),
            "--lr-decay", str(cfg.lr_decay),
            "--momentum", str(cfg.momentum),
            "--weight-decay", str(cfg.weight_decay),
            "--checkpoint-every-epoch", "1" if cfg.checkpoint_every_epoch else "0",
            "--seed", str(cfg.seed),
            "--threads", str(cfg.train_threads),
            "--fsync", fsync_flag,
        ],
    }
    if cfg.validate:
        cmds["validate"] = [
            str(bin_dir / "validate"),
            "--model-input", str(model_stream_path),
            "--images", str(val_images),
            "--labels", str(val_labels),
            "--samples", str(cfg.val_samples),
            "--features", str(cfg.features),
            "--hidden", str(cfg.hidden),
            "--classes", str(cfg.classes),
            "--checkpoints", str(checkpoints),
            "--min-accuracy", str(cfg.min_accuracy),
            "--threads", str(cfg.validate_threads),
        ]
    return cmds


def run_standard_experiment(
    cfg: ExperimentConfig, bin_dir: Path, on_progress=None, check_abort=None
) -> RunResult:
    run_dir = (ROOT / "run" / "local_standard").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    train_stream = run_dir / "train_stream.f32"
    model_stream = run_dir / "model_stream.f32"

    for f in (
        train_stream,
        model_stream,
        run_dir / "preprocess.log",
        run_dir / "train.log",
        run_dir / "validate.log",
    ):
        if f.exists():
            f.unlink()

    cmds = build_stage_commands(cfg, bin_dir, train_stream, model_stream, cfg.fsync)
    stage_order = ["preprocess", "train"] + (["validate"] if cfg.validate else [])
    stage_windows: Dict[str, Tuple[float, float]] = {}
    stage_env = os.environ.copy()
    stage_env["OMP_WAIT_POLICY"] = cfg.omp_wait_policy

    # True end-to-end workflow clock: preprocess start -> final stage completion
    workflow_t0 = time.perf_counter()
    for stage in stage_order:
        st_start_ms = (time.perf_counter() - workflow_t0) * 1000.0
        log_path = run_dir / f"{stage}.log"
        with log_path.open("w") as log_fp:
            proc = subprocess.Popen(
                cmds[stage], stdout=log_fp, stderr=subprocess.STDOUT, env=stage_env
            )
            try:
                while proc.poll() is None:
                    if check_abort and check_abort():
                        terminate_proc(proc)
                        raise KeyboardInterrupt("Experiment cancelled by user.")
                    if on_progress:
                        elapsed_ms = (time.perf_counter() - workflow_t0) * 1000.0
                        done_ep, tr_txt, vl_txt = inspect_live_logs(run_dir, cfg.epochs)
                        prep_txt = "running..." if stage == "preprocess" else "done"
                        if stage == "preprocess":
                            tr_txt = "waiting for preprocess to finish..."
                            vl_txt = "waiting for train to finish..."
                        elif stage == "train":
                            vl_txt = "waiting for train to finish..."
                        on_progress(
                            "Sequential (Standard Disk-Staged)",
                            elapsed_ms,
                            done_ep,
                            cfg.epochs,
                            prep_txt,
                            tr_txt,
                            vl_txt,
                        )
                    time.sleep(0.03)
            finally:
                terminate_proc(proc)

        st_end_ms = (time.perf_counter() - workflow_t0) * 1000.0
        stage_windows[stage] = (st_start_ms, st_end_ms)

        if proc.returncode != 0:
            err_tail = log_path.read_text(errors="replace")
            raise RuntimeError(f"Sequential stage '{stage}' failed:\n{err_tail}")

    workflow_wall_ms = (time.perf_counter() - workflow_t0) * 1000.0
    staged_bytes = sum(f.stat().st_size for f in (train_stream, model_stream) if f.is_file())
    fsync_desc = "fsync=ON" if cfg.fsync else "fsync=OFF"

    return parse_run_logs(
        label="Sequential (Std)",
        mode_key="standard",
        backend_detail=f"POSIX disk-staged ({fsync_desc})",
        workflow_wall_ms=workflow_wall_ms,
        staged_bytes=staged_bytes,
        run_dir=run_dir,
        stage_windows=stage_windows,
    )


def run_capio_experiment(
    cfg: ExperimentConfig,
    bin_dir: Path,
    server_bin: str,
    preload_so: str,
    extra_ld_dirs: List[str],
    on_progress=None,
    check_abort=None,
) -> RunResult:
    run_dir = (ROOT / "run" / "local_capio").resolve()
    capio_dir = (run_dir / "capio").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    capio_dir.mkdir(parents=True, exist_ok=True)

    train_stream = capio_dir / "train_stream.f32"
    model_stream = capio_dir / "model_stream.f32"
    for f in (
        train_stream,
        model_stream,
        run_dir / "server.log",
        run_dir / "preprocess.log",
        run_dir / "train.log",
        run_dir / "validate.log",
    ):
        if f.exists():
            f.unlink()

    cmds = build_stage_commands(cfg, bin_dir, train_stream, model_stream, use_fsync=False)
    workflow_cfg = ROOT / "config" / f"workflow_{cfg.capio_backend}.yaml"

    base_env = os.environ.copy()
    base_env["OMP_WAIT_POLICY"] = cfg.omp_wait_policy
    if extra_ld_dirs:
        existing_ld = base_env.get("LD_LIBRARY_PATH", "")
        joined = ":".join(extra_ld_dirs)
        base_env["LD_LIBRARY_PATH"] = f"{joined}:{existing_ld}" if existing_ld else joined

    server_cmd = [server_bin, "-o", f"capiocl.config_path={workflow_cfg}"]
    if cfg.capio_backend == "fs":
        server_cmd.extend(["-o", f"capio.root={capio_dir}"])

    server_log = run_dir / "server.log"
    server_proc: Optional[subprocess.Popen] = None
    stage_procs: List[Tuple[str, subprocess.Popen]] = []
    stage_windows: Dict[str, Tuple[float, float]] = {}

    workflow_wall_ms = 0.0

    try:
        with server_log.open("w") as srv_fp:
            server_proc = subprocess.Popen(
                server_cmd, stdout=srv_fp, stderr=subprocess.STDOUT, env=base_env
            )

            waited = 0.0
            while waited < cfg.capio_start_delay:
                if check_abort and check_abort():
                    raise KeyboardInterrupt("Experiment cancelled by user.")
                if server_proc.poll() is not None:
                    raise RuntimeError(
                        f"capio_server exited early:\n{server_log.read_text(errors='replace')}"
                    )
                if on_progress:
                    on_progress(
                        f"Capio 2.x ({cfg.capio_backend}) — Starting Server",
                        0.0,
                        0,
                        cfg.epochs,
                        f"capio_server initializing ({waited:.1f}s)...",
                        "ready to launch",
                        "ready to launch",
                    )
                time.sleep(0.05)
                waited += 0.05

            if server_proc.poll() is not None:
                raise RuntimeError(
                    f"capio_server failed to start:\n{server_log.read_text(errors='replace')}"
                )

            launch_order = (["validate"] if cfg.validate else []) + ["train", "preprocess"]
            open_logs = []
            launch_offsets: Dict[str, float] = {}
            finish_offsets: Dict[str, float] = {}

            # True end-to-end workflow clock: first stage launch -> all stages complete
            workflow_t0 = time.perf_counter()
            try:
                for app in launch_order:
                    app_env = base_env.copy()
                    app_env["CAPIO_DIR"] = str(capio_dir)
                    app_env["CAPIO_WORKFLOW_NAME"] = "ai_train_bench"
                    app_env["CAPIO_APP_NAME"] = app
                    app_env["LD_PRELOAD"] = preload_so
                    fp = (run_dir / f"{app}.log").open("w")
                    open_logs.append(fp)
                    launch_offsets[app] = (time.perf_counter() - workflow_t0) * 1000.0
                    p = subprocess.Popen(
                        cmds[app], stdout=fp, stderr=subprocess.STDOUT, env=app_env
                    )
                    stage_procs.append((app, p))

                while True:
                    now_ms = (time.perf_counter() - workflow_t0) * 1000.0
                    still_running = False
                    for name, p in stage_procs:
                        if p.poll() is None:
                            still_running = True
                        elif name not in finish_offsets:
                            finish_offsets[name] = now_ms

                    if not still_running:
                        workflow_wall_ms = now_ms
                        break

                    if check_abort and check_abort():
                        raise KeyboardInterrupt("Experiment cancelled by user.")
                    if on_progress:
                        done_ep, tr_txt, vl_txt = inspect_live_logs(run_dir, cfg.epochs)
                        prep_done = "preprocess" in finish_offsets
                        prep_txt = (
                            f"done ({finish_offsets['preprocess']:.0f} ms)"
                            if prep_done
                            else "streaming chunks live..."
                        )
                        on_progress(
                            f"Capio 2.x Streaming ({cfg.capio_backend})",
                            now_ms,
                            done_ep,
                            cfg.epochs,
                            prep_txt,
                            tr_txt,
                            vl_txt if cfg.validate else "disabled",
                        )
                    time.sleep(0.02)
            finally:
                for fp in open_logs:
                    fp.close()

            for name, _ in stage_procs:
                stage_windows[name] = (
                    launch_offsets.get(name, 0.0),
                    finish_offsets.get(name, workflow_wall_ms),
                )

            failed = [(name, p.returncode) for name, p in stage_procs if p.returncode != 0]
            if failed:
                details = []
                for name, code in failed:
                    log_txt = (run_dir / f"{name}.log").read_text(errors="replace")
                    details.append(f"--- {name}.log (exit {code}) ---\n{log_txt}")
                details.append(f"--- server.log ---\n{server_log.read_text(errors='replace')}")
                raise RuntimeError("Capio workflow failed:\n" + "\n".join(details))
    finally:
        for _, p in stage_procs:
            terminate_proc(p)
        terminate_proc(server_proc)

    staged_bytes = 0
    if cfg.capio_backend == "fs":
        staged_bytes = sum(f.stat().st_size for f in (train_stream, model_stream) if f.is_file())

    return parse_run_logs(
        label=f"Capio ({cfg.capio_backend})",
        mode_key="capio",
        backend_detail=f"Capio 2.x ({cfg.capio_backend}, {Path(preload_so).name})",
        workflow_wall_ms=workflow_wall_ms,
        staged_bytes=staged_bytes,
        run_dir=run_dir,
        stage_windows=stage_windows,
    )


def execute_suite(
    cfg: ExperimentConfig, on_progress=None, on_phase_done=None, check_abort=None
) -> List[RunResult]:
    server_bin: Optional[str] = None
    preload_so: Optional[str] = None
    extra_ld: List[str] = []

    if cfg.mode in ("both", "capio"):
        server_bin, preload_so, extra_ld, status = resolve_capio(
            cfg.capio_build_dir, cfg.capio_backend
        )
        if not server_bin or not preload_so:
            raise RuntimeError(f"Capio resolution failed: {status}")

    bin_dir = ensure_built(cfg, on_progress=on_progress)
    results: List[RunResult] = []

    if cfg.mode in ("both", "standard"):
        std_res = run_standard_experiment(
            cfg, bin_dir, on_progress=on_progress, check_abort=check_abort
        )
        results.append(std_res)
        if on_phase_done:
            on_phase_done(std_res)

    if cfg.mode in ("both", "capio"):
        assert server_bin and preload_so
        cap_res = run_capio_experiment(
            cfg,
            bin_dir,
            server_bin,
            preload_so,
            extra_ld,
            on_progress=on_progress,
            check_abort=check_abort,
        )
        results.append(cap_res)
        if on_phase_done:
            on_phase_done(cap_res)

    return results


# ---------------------------------------------------------------------------
# TUI Drawing Primitives & Glyphs
# ---------------------------------------------------------------------------

class Glyphs:
    def __init__(self) -> None:
        enc = (sys.stdout.encoding or "").upper()
        utf8 = "UTF" in enc
        self.tl = "┌" if utf8 else "+"
        self.tr = "┐" if utf8 else "+"
        self.bl = "└" if utf8 else "+"
        self.br = "┘" if utf8 else "+"
        self.h = "─" if utf8 else "-"
        self.v = "│" if utf8 else "|"
        self.bar_full = "█" if utf8 else "#"
        self.bar_med = "▒" if utf8 else "="
        self.bar_light = "░" if utf8 else "."
        self.bullet = "●" if utf8 else "*"
        self.check = "✓" if utf8 else "OK"


G = Glyphs()


@dataclass
class Theme:
    header: int = 0
    tab_active: int = 0
    tab_idle: int = 0
    ok: int = 0
    warn: int = 0
    err: int = 0
    cyan: int = 0
    blue: int = 0
    magenta: int = 0


def init_theme() -> Theme:
    t = Theme(
        header=curses.A_REVERSE | curses.A_BOLD,
        tab_active=curses.A_REVERSE | curses.A_BOLD,
        tab_idle=curses.A_DIM,
        ok=curses.A_BOLD,
        warn=curses.A_BOLD,
        err=curses.A_BOLD,
        cyan=curses.A_BOLD,
        blue=curses.A_NORMAL,
        magenta=curses.A_BOLD,
    )
    if curses.has_colors():
        curses.start_color()
        try:
            curses.use_default_colors()
            bg = -1
        except curses.error:
            bg = curses.COLOR_BLACK
        curses.init_pair(1, curses.COLOR_BLACK, curses.COLOR_CYAN)
        curses.init_pair(2, curses.COLOR_GREEN, bg)
        curses.init_pair(3, curses.COLOR_YELLOW, bg)
        curses.init_pair(4, curses.COLOR_RED, bg)
        curses.init_pair(5, curses.COLOR_CYAN, bg)
        curses.init_pair(6, curses.COLOR_BLACK, curses.COLOR_GREEN)
        curses.init_pair(7, curses.COLOR_MAGENTA, bg)
        t.header = curses.color_pair(1) | curses.A_BOLD
        t.tab_active = curses.color_pair(6) | curses.A_BOLD
        t.ok = curses.color_pair(2)
        t.warn = curses.color_pair(3)
        t.err = curses.color_pair(4)
        t.cyan = curses.color_pair(5)
        t.magenta = curses.color_pair(7)
    return t


def safe_addstr(win, y: int, x: int, text: str, attr: int = 0) -> None:
    max_y, max_x = win.getmaxyx()
    if y < 0 or y >= max_y or x >= max_x:
        return
    if x < 0:
        text = text[-x:]
        x = 0
    avail = max_x - x - 1
    if avail <= 0:
        return
    try:
        win.addstr(y, x, text[:avail], attr)
    except curses.error:
        pass


def draw_box(win, y: int, x: int, h: int, w: int, title: str = "", border_attr: int = 0, title_attr: int = 0) -> None:
    if h < 2 or w < 4:
        return
    top = G.tl + (G.h * (w - 2)) + G.tr
    bot = G.bl + (G.h * (w - 2)) + G.br
    safe_addstr(win, y, x, top, border_attr)
    for dy in range(1, h - 1):
        safe_addstr(win, y + dy, x, G.v, border_attr)
        safe_addstr(win, y + dy, x + w - 1, G.v, border_attr)
    safe_addstr(win, y + h - 1, x, bot, border_attr)
    if title:
        label = f" {title} "
        safe_addstr(win, y, x + 2, label[: max(0, w - 4)], title_attr or (border_attr | curses.A_BOLD))


def draw_hbar(
    win, y: int, x: int, width: int, value: float, max_value: float, fill_attr: int, bg_attr: int = curses.A_DIM
) -> None:
    if width <= 0:
        return
    ratio = 0.0 if max_value <= 0 else max(0.0, min(1.0, value / max_value))
    filled = int(round(ratio * width))
    if value > 0 and filled == 0:
        filled = 1
    safe_addstr(win, y, x, G.bar_full * filled, fill_attr)
    if filled < width:
        safe_addstr(win, y, x + filled, G.bar_light * (width - filled), bg_attr)


def draw_timeline_bar(
    win,
    y: int,
    x: int,
    width: int,
    start_ms: float,
    end_ms: float,
    scale_ms: float,
    fill_attr: int,
) -> None:
    if width <= 2 or scale_ms <= 0:
        return
    safe_addstr(win, y, x, G.bar_light * width, curses.A_DIM)
    c0 = int(round(max(0.0, min(1.0, start_ms / scale_ms)) * (width - 1)))
    c1 = int(round(max(0.0, min(1.0, end_ms / scale_ms)) * width))
    if c1 <= c0:
        c1 = min(width, c0 + 1)
    safe_addstr(win, y, x + c0, G.bar_full * (c1 - c0), fill_attr)


def fmt_mb(num_bytes: int) -> str:
    return f"{num_bytes / (1024.0 * 1024.0):.1f} MB"


def fmt_ms_dual(ms: float) -> str:
    return f"{ms:.1f} ms ({ms / 1000.0:.2f} s)"


def hidden_io_pct(buf: Optional[BufferInfo]) -> float:
    if not buf or not buf.async_prefetch or buf.reader_io_ms <= 0.0:
        return 0.0
    return max(0.0, min(100.0, (1.0 - buf.train_wait_ms / buf.reader_io_ms) * 100.0))


# ---------------------------------------------------------------------------
# Interactive Multi-Tab Results Dashboard TUI
# ---------------------------------------------------------------------------

def show_results_dashboard(
    stdscr, cfg: ExperimentConfig, results: List[RunResult], theme: Theme
) -> str:
    """
    Interactive multi-tab curses dashboard comparing End-to-End workflow timing,
    Gantt stage overlap, Compute vs. I/O bars, Epoch convergence, and Stage logs.
    Returns 'config' (back to setup screen) or 'quit'.
    """
    is_compare = len(results) == 2 and results[0].mode_key == "standard" and results[1].mode_key == "capio"
    std_res = results[0] if is_compare else (results[0] if results[0].mode_key == "standard" else None)
    cap_res = results[1] if is_compare else (results[0] if results[0].mode_key == "capio" else None)

    tabs = [
        "1: End-to-End Workflow",
        "2: Stage Compute vs I/O",
        "3: Epoch Convergence",
        "4: Logs Inspector",
    ]
    active_tab = 0
    scroll = 0

    # Build inspectable log list for Tab 4
    log_sources: List[Tuple[str, List[str]]] = []
    for r in results:
        for st in ("preprocess", "train", "validate", "server"):
            lf = r.run_dir / f"{st}.log"
            if lf.is_file():
                log_sources.append((f"{r.label} — {st}.log", lf.read_text(errors="replace").splitlines()))
    active_log_idx = 0

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()
        w = max(40, max_x - 2)

        # Top Header Bar
        safe_addstr(stdscr, 0, 0, " " * (max_x - 1), theme.header)
        title = (
            "MNIST C++ Training Benchmark — Sequential vs. Capio End-to-End Dashboard"
            if is_compare
            else f"MNIST C++ Training Benchmark — {results[0].label} Dashboard"
        )
        safe_addstr(stdscr, 0, 2, title, theme.header)

        # Tab Bar (Row 1)
        tx = 2
        for idx, tname in enumerate(tabs):
            pill = f" [{tname}] "
            attr = theme.tab_active if idx == active_tab else (curses.A_BOLD if idx != active_tab else 0)
            safe_addstr(stdscr, 1, tx, pill, attr)
            tx += len(pill) + 1
        safe_addstr(stdscr, 2, 0, G.h * (max_x - 1), curses.A_DIM)

        # ---------------- TAB 0: END-TO-END WORKFLOW & GANTT TIMELINE ----------------
        if active_tab == 0:
            y = 3
            if is_compare and std_res and cap_res:
                # 3 KPI Cards side by side
                card_w = max(24, (w - 4) // 3)
                diff_ms = cap_res.workflow_wall_ms - std_res.workflow_wall_ms
                speedup = (
                    std_res.workflow_wall_ms / cap_res.workflow_wall_ms
                    if cap_res.workflow_wall_ms > 0
                    else 1.0
                )
                pct_delta = (
                    (diff_ms / std_res.workflow_wall_ms) * 100.0
                    if std_res.workflow_wall_ms > 0
                    else 0.0
                )

                draw_box(stdscr, y, 1, 6, card_w, "End-to-End Workflow", theme.cyan)
                safe_addstr(stdscr, y + 1, 3, f"Seq  : {fmt_ms_dual(std_res.workflow_wall_ms)}")
                safe_addstr(stdscr, y + 2, 3, f"Capio: {fmt_ms_dual(cap_res.workflow_wall_ms)}", theme.ok | curses.A_BOLD)
                gain_attr = (theme.ok if speedup >= 1.0 else theme.warn) | curses.A_BOLD
                safe_addstr(stdscr, y + 3, 3, f"Speed: {speedup:.2f}x ({pct_delta:+.1f}%)", gain_attr)

                c2_x = 1 + card_w + 1
                draw_box(stdscr, y, c2_x, 6, card_w, "Disk & Overlap", theme.cyan)
                safe_addstr(stdscr, y + 1, c2_x + 2, f"Seq Disk  : {fmt_mb(std_res.staged_bytes)}")
                safe_addstr(stdscr, y + 2, c2_x + 2, f"Capio Disk: {fmt_mb(cap_res.staged_bytes)}", theme.ok | curses.A_BOLD)
                cap_sum = sum(s.elapsed_ms for s in cap_res.stages.values())
                cap_ov = cap_sum / cap_res.workflow_wall_ms if cap_res.workflow_wall_ms > 0 else 1.0
                safe_addstr(stdscr, y + 3, c2_x + 2, f"Overlap   : {cap_ov:.2f}x concurrent", theme.cyan | curses.A_BOLD)
                if cap_res.buffer:
                    safe_addstr(
                        stdscr,
                        y + 4,
                        c2_x + 2,
                        f"I/O Hidden: {hidden_io_pct(cap_res.buffer):.1f}% in RAM",
                        curses.A_DIM,
                    )

                c3_x = c2_x + card_w + 1
                c3_w = max(20, w - c3_x + 1)
                draw_box(stdscr, y, c3_x, 6, c3_w, "Validation Quality", theme.cyan)
                s_acc = f"{std_res.final_val_acc:.2f}%" if std_res.final_val_acc is not None else "N/A"
                c_acc = f"{cap_res.final_val_acc:.2f}%" if cap_res.final_val_acc is not None else "N/A"
                safe_addstr(stdscr, y + 1, c3_x + 2, f"Seq Acc   : {s_acc}")
                safe_addstr(stdscr, y + 2, c3_x + 2, f"Capio Acc : {c_acc}", theme.ok | curses.A_BOLD)
                match = (
                    std_res.final_val_acc is not None
                    and cap_res.final_val_acc is not None
                    and abs(std_res.final_val_acc - cap_res.final_val_acc) < 1e-4
                )
                safe_addstr(
                    stdscr,
                    y + 3,
                    c3_x + 2,
                    f"{G.check} Exact Match" if match else "Converged",
                    theme.ok | curses.A_BOLD,
                )
                safe_addstr(
                    stdscr,
                    y + 4,
                    c3_x + 2,
                    f"MLP {cfg.features}->{cfg.hidden}->{cfg.classes} ({cfg.epochs} ep)",
                    curses.A_DIM,
                )
                y += 7

                # End-to-End Workflow Bar Comparison Box
                max_e2e = max(std_res.workflow_wall_ms, cap_res.workflow_wall_ms, 1.0)
                draw_box(
                    stdscr,
                    y,
                    1,
                    5,
                    w,
                    "End-to-End Workflow Duration (preprocess start -> validate finish)",
                    theme.cyan,
                )
                bar_w = max(12, w - 42)
                safe_addstr(stdscr, y + 1, 3, f"{'Sequential':<14}")
                draw_hbar(stdscr, y + 1, 18, bar_w, std_res.workflow_wall_ms, max_e2e, theme.warn | curses.A_BOLD)
                safe_addstr(stdscr, y + 1, 19 + bar_w, f"{fmt_ms_dual(std_res.workflow_wall_ms)}", curses.A_BOLD)

                safe_addstr(stdscr, y + 2, 3, f"{cap_res.label:<14}")
                draw_hbar(stdscr, y + 2, 18, bar_w, cap_res.workflow_wall_ms, max_e2e, theme.ok | curses.A_BOLD)
                safe_addstr(stdscr, y + 2, 19 + bar_w, f"{fmt_ms_dual(cap_res.workflow_wall_ms)}", theme.ok | curses.A_BOLD)

                delta_txt = f"End-to-End Delta: {diff_ms:+.1f} ms"
                safe_addstr(stdscr, y + 3, 3, delta_txt, curses.A_DIM)
                y += 6

                # Visual End-to-End Gantt Timeline Box
                gantt_h = 11
                if y + gantt_h <= max_y - 1:
                    draw_box(
                        stdscr,
                        y,
                        1,
                        gantt_h,
                        w,
                        f"End-to-End Stage Execution Timeline (0 ms .. {max_e2e:.0f} ms scale)",
                        theme.cyan,
                    )
                    tl_w = max(12, w - 42)
                    safe_addstr(
                        stdscr,
                        y + 1,
                        3,
                        f"Sequential Workflow (End-to-End: {std_res.workflow_wall_ms:.1f} ms — stages run one after another)",
                        curses.A_BOLD,
                    )
                    ry = y + 2
                    for st_name, col in (("preprocess", theme.warn), ("train", theme.cyan), ("validate", theme.magenta)):
                        sm = std_res.stages.get(st_name)
                        if not sm:
                            continue
                        safe_addstr(stdscr, ry, 5, f"{st_name:<11}")
                        draw_timeline_bar(
                            stdscr, ry, 18, tl_w, sm.wall_start_ms, sm.wall_end_ms, max_e2e, col | curses.A_BOLD
                        )
                        safe_addstr(
                            stdscr, ry, 19 + tl_w, f"{sm.wall_start_ms:5.0f} -> {sm.wall_end_ms:5.0f} ms"
                        )
                        ry += 1

                    ry = y + 6
                    safe_addstr(
                        stdscr,
                        ry,
                        3,
                        f"{cap_res.label} Workflow (End-to-End: {cap_res.workflow_wall_ms:.1f} ms — stages stream & overlap!)",
                        theme.ok | curses.A_BOLD,
                    )
                    ry += 1
                    for st_name, col in (("preprocess", theme.ok), ("train", theme.cyan), ("validate", theme.magenta)):
                        cm = cap_res.stages.get(st_name)
                        if not cm:
                            continue
                        safe_addstr(stdscr, ry, 5, f"{st_name:<11}")
                        draw_timeline_bar(
                            stdscr, ry, 18, tl_w, cm.wall_start_ms, cm.wall_end_ms, max_e2e, col | curses.A_BOLD
                        )
                        safe_addstr(
                            stdscr, ry, 19 + tl_w, f"{cm.wall_start_ms:5.0f} -> {cm.wall_end_ms:5.0f} ms"
                        )
                        ry += 1

            else:
                # Single-mode visual Overview & End-to-End Timeline
                r = results[0]
                sum_st = sum(s.elapsed_ms for s in r.stages.values())
                ov = sum_st / r.workflow_wall_ms if r.workflow_wall_ms > 0 else 1.0
                draw_box(stdscr, y, 1, 7, w, f"{r.label} — End-to-End Workflow Summary", theme.cyan)
                safe_addstr(
                    stdscr,
                    y + 1,
                    3,
                    f"End-to-End Workflow Time : {fmt_ms_dual(r.workflow_wall_ms)}",
                    theme.ok | curses.A_BOLD,
                )
                if r.mode_key == "capio":
                    safe_addstr(
                        stdscr,
                        y + 2,
                        3,
                        f"Concurrency Overlap       : {ov:.2f}x",
                    )
                else:
                    safe_addstr(
                        stdscr,
                        y + 2,
                        3,
                        f"Sum of Stage Wall Times  : {sum_st:.1f} ms (sequential execution)",
                    )
                safe_addstr(stdscr, y + 3, 3, f"Staged Intermediate Disk : {fmt_mb(r.staged_bytes)}")
                if r.final_val_acc is not None:
                    safe_addstr(
                        stdscr,
                        y + 4,
                        3,
                        f"Final Validation Quality : {r.final_val_acc:.2f}% accuracy (loss {r.final_val_loss or 0.0:.4f})",
                        theme.ok | curses.A_BOLD,
                    )
                if r.buffer:
                    safe_addstr(
                        stdscr,
                        y + 5,
                        3,
                        f"Train Async RAM Buffer   : {r.buffer.ram_mb:.1f} MB | 1st Batch Ready: {r.buffer.first_batch_ready_ms:.2f} ms | "
                        f"{hidden_io_pct(r.buffer):.1f}% Stream I/O Hidden",
                    )
                y += 8

                draw_box(
                    stdscr,
                    y,
                    1,
                    7,
                    w,
                    f"End-to-End Stage Timeline (0 ms .. {r.workflow_wall_ms:.0f} ms)",
                    theme.cyan,
                )
                tl_w = max(12, w - 42)
                ry = y + 2
                for st_name, col in (("preprocess", theme.ok), ("train", theme.cyan), ("validate", theme.magenta)):
                    sm = r.stages.get(st_name)
                    if not sm:
                        continue
                    safe_addstr(stdscr, ry, 4, f"{st_name:<11}")
                    draw_timeline_bar(
                        stdscr, ry, 18, tl_w, sm.wall_start_ms, sm.wall_end_ms, max(r.workflow_wall_ms, 1.0), col | curses.A_BOLD
                    )
                    safe_addstr(stdscr, ry, 19 + tl_w, f"{sm.wall_start_ms:5.0f} -> {sm.wall_end_ms:5.0f} ms")
                    ry += 1

        # ---------------- TAB 1: STAGE COMPUTE VS I/O BREAKDOWN ----------------
        elif active_tab == 1:
            y = 3
            draw_box(
                stdscr,
                y,
                1,
                max(10, max_y - 5),
                w,
                "End-to-End & Per-Stage Compute vs. I/O Wait Breakdown",
                theme.cyan,
            )
            legend = f"Legend: [{G.bar_full * 3} Pure C++ Compute]   [{G.bar_med * 3} I/O & Stream Wait]"
            safe_addstr(stdscr, y + 1, 3, legend, curses.A_BOLD)

            max_stage_ms = max(
                [r.workflow_wall_ms for r in results]
                + [s.elapsed_ms for r in results for s in r.stages.values()]
                + [1.0]
            )
            bar_w = max(12, w - 52)
            ry = y + 3

            for r in results:
                safe_addstr(
                    stdscr,
                    ry,
                    3,
                    f"{G.bullet} {r.label}  —  End-to-End Workflow: {fmt_ms_dual(r.workflow_wall_ms)}  |  Disk Staged: {fmt_mb(r.staged_bytes)}",
                    theme.ok | curses.A_BOLD if r.mode_key == "capio" else curses.A_BOLD,
                )
                ry += 1
                # Overall E2E bar
                safe_addstr(stdscr, ry, 5, f"{'END-TO-END':<11}")
                draw_hbar(stdscr, ry, 18, bar_w, r.workflow_wall_ms, max_stage_ms, theme.ok if r.mode_key == "capio" else theme.warn)
                safe_addstr(
                    stdscr,
                    ry,
                    19 + bar_w,
                    f"Wall {r.workflow_wall_ms:7.1f} ms",
                    curses.A_BOLD,
                )
                ry += 1

                for st_name in ("preprocess", "train", "validate"):
                    st = r.stages.get(st_name)
                    if not st or ry >= max_y - 3:
                        continue
                    safe_addstr(stdscr, ry, 5, f"{st_name:<11}")
                    # Stacked Compute (cyan) + I/O wait (yellow) bar
                    safe_addstr(stdscr, ry, 18, G.bar_light * bar_w, curses.A_DIM)
                    comp_cells = int(round(min(1.0, st.compute_ms / max_stage_ms) * bar_w))
                    io_cells = int(round(min(1.0 - comp_cells / bar_w, st.io_ms / max_stage_ms) * bar_w))
                    if st.compute_ms > 0 and comp_cells == 0:
                        comp_cells = 1
                    safe_addstr(stdscr, ry, 18, G.bar_full * comp_cells, theme.cyan | curses.A_BOLD)
                    if io_cells > 0:
                        safe_addstr(stdscr, ry, 18 + comp_cells, G.bar_med * io_cells, theme.warn)

                    safe_addstr(
                        stdscr,
                        ry,
                        19 + bar_w,
                        f"Wall {st.elapsed_ms:6.1f} | Comp {st.compute_ms:6.1f} | IO {st.io_ms:6.1f} ms",
                    )
                    ry += 1

                if r.buffer and ry < max_y - 3:
                    b = r.buffer
                    safe_addstr(
                        stdscr,
                        ry,
                        5,
                        f"RAM Buffer : {b.ram_mb:.1f} MB | 1st Batch: {b.first_batch_ready_ms:.2f} ms | "
                        f"Reader IO: {b.reader_io_ms:.1f} ms | SGD Stalled: {b.train_wait_ms:.2f} ms ({hidden_io_pct(b):.1f}% hidden)",
                        curses.A_DIM,
                    )
                    ry += 2

        # ---------------- TAB 2: EPOCH CONVERGENCE & DETERMINISM ----------------
        elif active_tab == 2:
            y = 3
            draw_box(
                stdscr,
                y,
                1,
                max(10, max_y - 5),
                w,
                "Epoch-by-Epoch Validation & Training Convergence",
                theme.cyan,
            )
            ry = y + 2
            if is_compare and std_res and cap_res:
                all_eps = sorted(set(std_res.epochs) | set(cap_res.epochs))
                bar_w = max(10, w - 62)
                safe_addstr(
                    stdscr,
                    ry,
                    3,
                    f"{'Epoch':<7} {'LR':>7}  {'Seq Val Acc':>11} {'Capio Val Acc':>13}  "
                    f"{'Accuracy Bar (0..100%)':<{bar_w}}  {'Check'}",
                    curses.A_BOLD,
                )
                ry += 1
                safe_addstr(stdscr, ry, 3, G.h * (w - 6), curses.A_DIM)
                ry += 1
                for ep in all_eps[scroll:]:
                    if ry >= max_y - 3:
                        break
                    sr = std_res.epochs.get(ep)
                    cr = cap_res.epochs.get(ep)
                    tot = (sr or cr).total_epochs
                    lr_v = (sr or cr).lr
                    sv = sr.val_acc if (sr and sr.val_acc is not None) else (sr.train_acc if sr else 0.0)
                    cv = cr.val_acc if (cr and cr.val_acc is not None) else (cr.train_acc if cr else 0.0)
                    same = abs(sv - cv) < 1e-4
                    safe_addstr(
                        stdscr,
                        ry,
                        3,
                        f"{f'{ep}/{tot}':<7} {lr_v:7.4f}  {sv:10.2f}% {cv:12.2f}%  ",
                    )
                    draw_hbar(stdscr, ry, 44, bar_w, cv, 100.0, theme.ok | curses.A_BOLD)
                    safe_addstr(
                        stdscr,
                        ry,
                        46 + bar_w,
                        f"{G.check} identical" if same else f"{cv - sv:+.2f}%",
                        theme.ok if same else theme.warn,
                    )
                    ry += 1
            else:
                r = results[0]
                bar_w = max(10, w - 56)
                safe_addstr(
                    stdscr,
                    ry,
                    3,
                    f"{'Epoch':<7} {'LR':>7}  {'Train Acc':>10} {'Val Acc':>10} {'Val Loss':>10}  {'Validation Accuracy Bar'}",
                    curses.A_BOLD,
                )
                ry += 1
                safe_addstr(stdscr, ry, 3, G.h * (w - 6), curses.A_DIM)
                ry += 1
                for ep in sorted(r.epochs)[scroll:]:
                    if ry >= max_y - 3:
                        break
                    er = r.epochs[ep]
                    va = er.val_acc if er.val_acc is not None else er.train_acc
                    vl_s = f"{er.val_loss:10.4f}" if er.val_loss is not None else f"{'-':>10}"
                    va_s = f"{er.val_acc:9.2f}%" if er.val_acc is not None else f"{'-':>10}"
                    safe_addstr(
                        stdscr,
                        ry,
                        3,
                        f"{f'{er.epoch}/{er.total_epochs}':<7} {er.lr:7.4f}  {er.train_acc:9.2f}% {va_s} {vl_s}  ",
                    )
                    draw_hbar(stdscr, ry, 53, bar_w, va, 100.0, theme.ok | curses.A_BOLD)
                    ry += 1

        # ---------------- TAB 3: INTERACTIVE LOGS INSPECTOR ----------------
        elif active_tab == 3:
            y = 3
            if not log_sources:
                draw_box(stdscr, y, 1, 6, w, "Stage Logs", theme.cyan)
                safe_addstr(stdscr, y + 2, 3, "No log files captured.")
            else:
                active_log_idx %= len(log_sources)
                log_title, log_lines = log_sources[active_log_idx]
                box_h = max(6, max_y - 5)
                draw_box(
                    stdscr,
                    y,
                    1,
                    box_h,
                    w,
                    f"Log [{active_log_idx + 1}/{len(log_sources)}]: {log_title}  (Press Space/'n' for next log)",
                    theme.cyan,
                )
                inner_h = box_h - 2
                max_sc = max(0, len(log_lines) - inner_h)
                scroll = max(0, min(scroll, max_sc))
                for i in range(inner_h):
                    idx = scroll + i
                    if idx >= len(log_lines):
                        break
                    safe_addstr(stdscr, y + 1 + i, 3, log_lines[idx][: max(0, w - 5)])

        # Footer Navigation Bar
        footer = (
            " 1-4 / Left / Right / Tab: Switch View | Up/Down: Scroll | Space: Cycle Log | b: Back to Setup | q: Quit "
        )
        safe_addstr(stdscr, max_y - 1, 0, footer.ljust(max(0, max_x - 1)), curses.A_REVERSE)
        stdscr.refresh()

        ch = stdscr.getch()
        if ch in (ord("q"), ord("Q")):
            return "quit"
        if ch in (ord("b"), ord("B"), ord("c"), ord("C"), ord("r"), ord("R")):
            return "config"
        if ch in (ord("1"), ord("2"), ord("3"), ord("4")):
            active_tab = ch - ord("1")
            scroll = 0
        elif ch in (curses.KEY_RIGHT, 9):  # Right or Tab
            active_tab = (active_tab + 1) % len(tabs)
            scroll = 0
        elif ch in (curses.KEY_LEFT, curses.KEY_BTAB):
            active_tab = (active_tab - 1) % len(tabs)
            scroll = 0
        elif ch in (ord(" "), ord("n"), ord("N")) and active_tab == 3 and log_sources:
            active_log_idx = (active_log_idx + 1) % len(log_sources)
            scroll = 0
        elif ch in (curses.KEY_UP, ord("k")):
            scroll = max(0, scroll - 1)
        elif ch in (curses.KEY_DOWN, ord("j")):
            scroll += 1
        elif ch == curses.KEY_PPAGE:
            scroll = max(0, scroll - 10)
        elif ch == curses.KEY_NPAGE:
            scroll += 10


# ---------------------------------------------------------------------------
# Configuration & Live Execution TUI
# ---------------------------------------------------------------------------

@dataclass
class FieldSpec:
    attr: str
    label: str
    kind: str  # "choice", "bool", "int", "float", "path"
    choices: Tuple[str, ...] = ()
    min_val: float = 0.0
    max_val: float = 1e9
    hint: str = ""


FIELDS: List[FieldSpec] = [
    FieldSpec(
        "mode",
        "Experiment Mode",
        "choice",
        choices=("both", "standard", "capio"),
        hint="both = run Sequential + Capio back-to-back & open Side-by-Side TUI Dashboard",
    ),
    FieldSpec(
        "capio_build_dir",
        "Capio Build / Install Dir",
        "path",
        hint="Leave empty if global; or press Enter to set path (Tab completes directories)",
    ),
    FieldSpec(
        "capio_backend",
        "Capio Storage Backend",
        "choice",
        choices=("memory", "fs"),
        hint="memory = libcapio_posix.so (in-RAM streams) | fs = libcapio_posix_fs.so",
    ),
    FieldSpec(
        "fsync",
        "Sequential Disk fsync()",
        "bool",
        hint="ON = flush staged files to physical disk on close; OFF = OS page cache",
    ),
    FieldSpec(
        "data_dir",
        "MNIST Dataset Directory",
        "path",
        hint="Path to IDX dataset files (press 'd' to download MNIST automatically)",
    ),
    FieldSpec("train_samples", "Training Samples", "int", min_val=1, max_val=60000, hint="1 .. 60000 for MNIST"),
    FieldSpec("val_samples", "Validation Samples", "int", min_val=1, max_val=10000, hint="1 .. 10000 for MNIST"),
    FieldSpec("hidden", "MLP Hidden Layer Size", "int", min_val=4, max_val=2048, hint="Architecture: 784 -> H -> 10"),
    FieldSpec("epochs", "Training Epochs", "int", min_val=1, max_val=100, hint="Epoch 1 streams live; 2..E replay from RAM"),
    FieldSpec("batch_size", "Mini-Batch Size", "int", min_val=1, max_val=4096, hint="SGD mini-batch size"),
    FieldSpec("io_chunk", "Streaming I/O Chunk", "int", min_val=1, max_val=8192, hint="Samples per read/write syscall chunk"),
    FieldSpec("lr", "Initial Learning Rate", "float", min_val=1e-5, max_val=10.0, hint="SGD + momentum initial learning rate"),
    FieldSpec(
        "async_prefetch",
        "Train Async RAM Prefetch",
        "bool",
        hint="Background reader buffers stream in RAM & feeds batches as they arrive",
    ),
    FieldSpec("augment", "Preprocess 2D Jitter Aug", "bool", hint="Optional +-1px shift & pixel jitter in preprocess"),
    FieldSpec("checkpoint_every_epoch", "Validate Every Epoch", "bool", hint="ON = stream checkpoint every epoch; OFF = final only"),
    FieldSpec("validate", "Enable Validation Stage", "bool", hint="Run concurrent/final validation on MNIST t10k"),
    FieldSpec("preprocess_threads", "Preprocess OpenMP Threads", "int", min_val=1, max_val=128, hint="Compute threads for preprocess"),
    FieldSpec("train_threads", "Train OpenMP Threads", "int", min_val=1, max_val=128, hint="Compute threads for train"),
    FieldSpec("validate_threads", "Validate OpenMP Threads", "int", min_val=1, max_val=128, hint="Compute threads for validate"),
    FieldSpec(
        "omp_wait_policy",
        "OpenMP Wait Policy",
        "choice",
        choices=("PASSIVE", "ACTIVE"),
        hint="PASSIVE sleeps while waiting; ACTIVE spins while waiting",
    ),
]


def complete_path(text: str) -> str:
    expanded = os.path.expanduser(text)
    matches = glob.glob(expanded + "*")
    if not matches:
        return text
    if len(matches) == 1:
        m = matches[0]
        if os.path.isdir(m) and not m.endswith("/"):
            m += "/"
        if text.startswith("~"):
            home = os.path.expanduser("~")
            if m.startswith(home):
                m = "~" + m[len(home):]
        return m
    common = os.path.commonprefix(matches)
    if len(common) > len(expanded):
        if text.startswith("~"):
            home = os.path.expanduser("~")
            if common.startswith(home):
                common = "~" + common[len(home):]
        return common
    return text


def prompt_inline(
    stdscr, prompt_title: str, initial: str, theme: Theme, is_path: bool = False
) -> Optional[str]:
    buf = list(initial)
    pos = len(buf)
    try:
        curses.curs_set(1)
    except curses.error:
        pass

    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()
        box_w = min(max(54, len(prompt_title) + 8), max_x - 4)
        box_y = max(1, max_y // 2 - 3)
        box_x = max(1, (max_x - box_w) // 2)

        draw_box(stdscr, box_y, box_x, 6, box_w, prompt_title, theme.cyan)
        cur_str = "".join(buf)
        field_w = max(10, box_w - 6)
        start_idx = max(0, pos - field_w + 1)
        visible = cur_str[start_idx : start_idx + field_w]
        safe_addstr(stdscr, box_y + 2, box_x + 2, visible.ljust(field_w), curses.A_REVERSE)
        help_txt = "Enter: Confirm | Esc: Cancel" + (" | Tab: Complete Path" if is_path else "")
        safe_addstr(stdscr, box_y + 4, box_x + 2, help_txt, curses.A_DIM)

        cur_y = box_y + 2
        cur_x = min(max_x - 2, box_x + 2 + (pos - start_idx))
        try:
            stdscr.move(cur_y, cur_x)
        except curses.error:
            pass
        stdscr.refresh()

        ch = stdscr.getch()
        if ch in (10, 13, curses.KEY_ENTER):
            try:
                curses.curs_set(0)
            except curses.error:
                pass
            return "".join(buf).strip()
        if ch == 27:
            try:
                curses.curs_set(0)
            except curses.error:
                pass
            return None
        if ch in (curses.KEY_BACKSPACE, 127, 8):
            if pos > 0:
                buf.pop(pos - 1)
                pos -= 1
        elif ch == curses.KEY_DC:
            if pos < len(buf):
                buf.pop(pos)
        elif ch == curses.KEY_LEFT:
            pos = max(0, pos - 1)
        elif ch == curses.KEY_RIGHT:
            pos = min(len(buf), pos + 1)
        elif ch in (curses.KEY_HOME, 1):
            pos = 0
        elif ch in (curses.KEY_END, 5):
            pos = len(buf)
        elif ch == 21:
            buf.clear()
            pos = 0
        elif ch == 9 and is_path:
            completed = complete_path("".join(buf))
            buf = list(completed)
            pos = len(buf)
        elif 32 <= ch <= 126:
            buf.insert(pos, chr(ch))
            pos += 1


def show_error_dialog(stdscr, title: str, err_text: str, theme: Theme) -> None:
    lines = err_text.splitlines() or ["Unknown error"]
    scroll = 0
    while True:
        stdscr.erase()
        max_y, max_x = stdscr.getmaxyx()
        w = max(30, max_x - 2)
        h = max(6, max_y - 3)
        draw_box(stdscr, 1, 1, h, w, title, theme.err)
        inner_h = h - 2
        scroll = max(0, min(scroll, max(0, len(lines) - inner_h)))
        for i in range(inner_h):
            if scroll + i < len(lines):
                safe_addstr(stdscr, 2 + i, 3, lines[scroll + i][: max(0, w - 5)])
        safe_addstr(
            stdscr,
            max_y - 1,
            0,
            " Up/Down: Scroll | Enter / Esc / q: Back to Setup ".ljust(max(0, max_x - 1)),
            curses.A_REVERSE,
        )
        stdscr.refresh()
        ch = stdscr.getch()
        if ch in (10, 13, 27, ord("q"), ord("Q"), curses.KEY_ENTER):
            return
        if ch in (curses.KEY_UP, ord("k")):
            scroll -= 1
        elif ch in (curses.KEY_DOWN, ord("j")):
            scroll += 1


def format_field_value(cfg: ExperimentConfig, spec: FieldSpec) -> str:
    val = getattr(cfg, spec.attr)
    if spec.kind == "bool":
        return "[ ON ]" if val else "[ OFF ]"
    if spec.kind == "choice":
        if spec.attr == "mode":
            return {
                "both": "< both (Sequential + Capio) >",
                "standard": "< standard (Sequential only) >",
                "capio": "< capio (Capio only) >",
            }.get(val, f"< {val} >")
        return f"< {val} >"
    if spec.attr == "capio_build_dir":
        return val if val else "(auto: search global PATH)"
    return str(val)


def run_tui(cfg: ExperimentConfig) -> None:
    try:
        locale.setlocale(locale.LC_ALL, "")
    except locale.Error:
        pass

    def _curses_main(stdscr) -> None:
        try:
            curses.curs_set(0)
        except curses.error:
            pass
        stdscr.keypad(True)
        theme = init_theme()

        selected = 0
        scroll = 0
        status_msg = "Configure experiment parameters and press Enter on [ RUN ] (or press 'r')."
        status_attr = 0

        def trigger_download() -> None:
            nonlocal status_msg, status_attr
            dl_script = ROOT / "scripts" / "download_dataset.sh"
            stdscr.erase()
            max_y, max_x = stdscr.getmaxyx()
            draw_box(stdscr, 2, 2, 5, max(30, max_x - 4), "Dataset Download", theme.cyan)
            safe_addstr(stdscr, 4, 4, "Downloading MNIST dataset via scripts/download_dataset.sh ...", curses.A_BOLD)
            stdscr.refresh()
            env = os.environ.copy()
            env["OUT_DIR"] = os.path.expanduser(cfg.data_dir)
            proc = subprocess.run([str(dl_script)], env=env, capture_output=True, text=True)
            if proc.returncode == 0:
                status_msg = f"{G.check} MNIST dataset ready in {cfg.data_dir}"
                status_attr = theme.ok
            else:
                first_err = (proc.stderr or proc.stdout or "download failed").strip().splitlines()[-1]
                status_msg = f"Download failed: {first_err}"
                status_attr = theme.err

        def trigger_run() -> Optional[str]:
            nonlocal status_msg, status_attr, selected

            if cfg.mode in ("both", "capio"):
                srv, pre, _, cap_status = resolve_capio(cfg.capio_build_dir, cfg.capio_backend)
                if not srv or not pre:
                    entered = prompt_inline(
                        stdscr,
                        f"Capio ({required_preload_name(cfg.capio_backend)}) not global — enter Capio build/install dir",
                        cfg.capio_build_dir,
                        theme,
                        is_path=True,
                    )
                    if entered is None:
                        status_msg = "Run cancelled (set Capio build directory or switch mode to standard)."
                        status_attr = theme.warn
                        selected = 2
                        return None
                    cfg.capio_build_dir = entered
                    srv, pre, _, cap_status = resolve_capio(cfg.capio_build_dir, cfg.capio_backend)
                    if not srv or not pre:
                        status_msg = f"Invalid Capio path: {cap_status}"
                        status_attr = theme.err
                        selected = 2
                        return None

            if not dataset_present(cfg.data_dir):
                status_msg = f"MNIST files missing in {cfg.data_dir} — press 'd' to download first."
                status_attr = theme.err
                return None

            completed_phases: List[RunResult] = []
            aborted = False
            stdscr.nodelay(True)

            def on_phase_done(res: RunResult) -> None:
                completed_phases.append(res)

            def on_live_progress(
                phase_title: str,
                elapsed_ms: float,
                done_ep: int,
                tot_ep: int,
                prep_txt: str,
                tr_txt: str,
                vl_txt: str,
            ) -> None:
                stdscr.erase()
                max_y, max_x = stdscr.getmaxyx()
                w = max(40, max_x - 2)
                safe_addstr(stdscr, 0, 0, " " * (max_x - 1), theme.header)
                safe_addstr(
                    stdscr,
                    0,
                    2,
                    "MNIST C++17 Training Benchmark — Live Execution Monitor",
                    theme.header,
                )

                y = 2
                if completed_phases:
                    prev = completed_phases[-1]
                    draw_box(stdscr, y, 1, 4, w, f"Completed Phase: {prev.label}", theme.ok)
                    v_str = f"{prev.final_val_acc:.2f}%" if prev.final_val_acc is not None else "N/A"
                    safe_addstr(
                        stdscr,
                        y + 1,
                        3,
                        f"{G.check} End-to-End Workflow Time: {fmt_ms_dual(prev.workflow_wall_ms)}  |  "
                        f"Disk Staged: {fmt_mb(prev.staged_bytes)}  |  Val Acc: {v_str}",
                        theme.ok | curses.A_BOLD,
                    )
                    y += 5

                draw_box(stdscr, y, 1, 10, w, f"Active Workflow: {phase_title}", theme.cyan)
                safe_addstr(
                    stdscr,
                    y + 1,
                    3,
                    f"Live End-to-End Timer : {fmt_ms_dual(elapsed_ms)}",
                    theme.cyan | curses.A_BOLD,
                )
                bar_w = max(12, w - 34)
                safe_addstr(stdscr, y + 3, 3, f"Epoch Progress ({done_ep}/{tot_ep}) :")
                draw_hbar(stdscr, y + 3, 27, bar_w, float(done_ep), float(max(1, tot_ep)), theme.ok | curses.A_BOLD)

                safe_addstr(stdscr, y + 5, 3, f"  1. preprocess : {prep_txt}")
                safe_addstr(stdscr, y + 6, 3, f"  2. train      : {tr_txt}", curses.A_BOLD)
                safe_addstr(stdscr, y + 7, 3, f"  3. validate   : {vl_txt}")

                safe_addstr(
                    stdscr,
                    max_y - 1,
                    0,
                    " Press 'q' or Esc to abort run ".ljust(max(0, max_x - 1)),
                    curses.A_REVERSE,
                )
                stdscr.refresh()

            def check_abort() -> bool:
                nonlocal aborted
                ch = stdscr.getch()
                if ch in (ord("q"), ord("Q"), 27):
                    aborted = True
                return aborted

            try:
                results = execute_suite(
                    cfg,
                    on_progress=on_live_progress,
                    on_phase_done=on_phase_done,
                    check_abort=check_abort,
                )
            except KeyboardInterrupt:
                stdscr.nodelay(False)
                status_msg = "Experiment aborted by user."
                status_attr = theme.warn
                return None
            except Exception as exc:
                stdscr.nodelay(False)
                show_error_dialog(stdscr, "Experiment Failed", str(exc), theme)
                status_msg = "Experiment failed — see error details."
                status_attr = theme.err
                return None

            stdscr.nodelay(False)
            next_action = show_results_dashboard(stdscr, cfg, results, theme)
            status_msg = "Returned from results dashboard — adjust parameters or press 'r' to re-run."
            status_attr = theme.ok
            return next_action

        total_items = 1 + len(FIELDS)

        while True:
            stdscr.erase()
            max_y, max_x = stdscr.getmaxyx()
            w = max(40, max_x - 2)

            safe_addstr(stdscr, 0, 0, " " * (max_x - 1), theme.header)
            safe_addstr(
                stdscr,
                0,
                2,
                "MNIST C++17 Training I/O Benchmark  |  Sequential vs. Capio 2.x Setup",
                theme.header,
            )

            ds_ok = dataset_present(cfg.data_dir)
            ds_badge = f"{G.check} MNIST: READY" if ds_ok else "! MNIST: MISSING (press 'd')"
            srv, pre, _, cap_status = resolve_capio(cfg.capio_build_dir, cfg.capio_backend)
            cap_ok = bool(srv and pre)
            cap_badge = f"Capio ({cfg.capio_backend}): {cap_status}"

            safe_addstr(stdscr, 1, 2, ds_badge, (theme.ok if ds_ok else theme.warn) | curses.A_BOLD)
            safe_addstr(
                stdscr,
                1,
                2 + len(ds_badge) + 4,
                cap_badge,
                (theme.ok if cap_ok else (theme.warn if cfg.mode != "standard" else curses.A_DIM)),
            )

            box_top = 2
            box_h = max(5, max_y - 6)
            draw_box(stdscr, box_top, 1, box_h, w, "Experiment Configuration", theme.cyan)

            list_top = box_top + 1
            list_h = max(2, box_h - 2)
            if selected < scroll:
                scroll = selected
            elif selected >= scroll + list_h:
                scroll = selected - list_h + 1

            for row_offset in range(list_h):
                item_idx = scroll + row_offset
                if item_idx >= total_items:
                    break
                y = list_top + row_offset
                is_sel = item_idx == selected

                if item_idx == 0:
                    run_label = {
                        "both": "  [ >>> RUN SEQUENTIAL + CAPIO & OPEN COMPARISON DASHBOARD <<< ]  ",
                        "standard": "  [ >>> RUN SEQUENTIAL (STANDARD) & OPEN DASHBOARD <<< ]  ",
                        "capio": "  [ >>> RUN CAPIO 2.x STREAMING & OPEN DASHBOARD <<< ]  ",
                    }[cfg.mode]
                    attr = theme.tab_active if is_sel else (theme.ok | curses.A_BOLD)
                    safe_addstr(stdscr, y, 3, run_label[: max(0, w - 4)], attr)
                else:
                    spec = FIELDS[item_idx - 1]
                    val_str = format_field_value(cfg, spec)
                    dimmed = (
                        (spec.attr in ("capio_build_dir", "capio_backend") and cfg.mode == "standard")
                        or (spec.attr == "fsync" and cfg.mode == "capio")
                    )
                    line_txt = f" {spec.label:<28} : {val_str}"
                    if is_sel:
                        attr = curses.A_REVERSE | curses.A_BOLD
                    elif dimmed:
                        attr = curses.A_DIM
                    else:
                        attr = 0
                    safe_addstr(stdscr, y, 3, line_txt.ljust(max(10, w - 4))[: max(0, w - 4)], attr)

            hint = (
                "Press Enter (or 'r') to run and inspect the End-to-End TUI Comparison Dashboard."
                if selected == 0
                else FIELDS[selected - 1].hint
            )
            safe_addstr(stdscr, max_y - 3, 2, f"Tip: {hint}", curses.A_DIM)
            safe_addstr(stdscr, max_y - 2, 2, status_msg, status_attr)

            footer = " Up/Down: Navigate | Left/Right/Enter: Edit/Toggle | r: Run | d: Download MNIST | q: Quit "
            safe_addstr(stdscr, max_y - 1, 0, footer.ljust(max(0, max_x - 1)), curses.A_REVERSE)
            stdscr.refresh()

            ch = stdscr.getch()
            if ch in (ord("q"), ord("Q")):
                return
            if ch in (curses.KEY_UP, ord("k")):
                selected = (selected - 1) % total_items
            elif ch in (curses.KEY_DOWN, ord("j")):
                selected = (selected + 1) % total_items
            elif ch in (ord("d"), ord("D")):
                trigger_download()
            elif ch in (ord("r"), ord("R"), curses.KEY_F5):
                if trigger_run() == "quit":
                    return
            elif selected == 0 and ch in (10, 13, curses.KEY_ENTER, ord(" ")):
                if trigger_run() == "quit":
                    return
            elif selected > 0:
                spec = FIELDS[selected - 1]
                cur_val = getattr(cfg, spec.attr)
                if spec.kind == "bool" and ch in (
                    curses.KEY_LEFT,
                    curses.KEY_RIGHT,
                    ord(" "),
                    10,
                    13,
                    curses.KEY_ENTER,
                ):
                    setattr(cfg, spec.attr, not cur_val)
                elif spec.kind == "choice" and ch in (
                    curses.KEY_LEFT,
                    curses.KEY_RIGHT,
                    ord(" "),
                    10,
                    13,
                    curses.KEY_ENTER,
                ):
                    idx = spec.choices.index(cur_val)
                    step = -1 if ch == curses.KEY_LEFT else 1
                    setattr(cfg, spec.attr, spec.choices[(idx + step) % len(spec.choices)])
                elif spec.kind in ("int", "float", "path") and ch in (10, 13, curses.KEY_ENTER):
                    edited = prompt_inline(
                        stdscr,
                        f"Edit {spec.label}",
                        str(cur_val),
                        theme,
                        is_path=(spec.kind == "path"),
                    )
                    if edited is not None:
                        try:
                            if spec.kind == "path":
                                setattr(cfg, spec.attr, edited)
                            elif spec.kind == "int":
                                iv = int(edited)
                                if not (spec.min_val <= iv <= spec.max_val):
                                    raise ValueError(
                                        f"must be between {int(spec.min_val)} and {int(spec.max_val)}"
                                    )
                                setattr(cfg, spec.attr, iv)
                            elif spec.kind == "float":
                                fv = float(edited)
                                if not (spec.min_val <= fv <= spec.max_val):
                                    raise ValueError(
                                        f"must be between {spec.min_val} and {spec.max_val}"
                                    )
                                setattr(cfg, spec.attr, fv)
                            status_msg = f"Updated {spec.label} = {getattr(cfg, spec.attr)}"
                            status_attr = theme.ok
                        except ValueError as exc:
                            status_msg = f"Invalid value for {spec.label}: {exc}"
                            status_attr = theme.err

    curses.wrapper(_curses_main)


# ---------------------------------------------------------------------------
# Headless / CTest Summary (--no-tui)
# ---------------------------------------------------------------------------

def print_headless_summary(results: List[RunResult]) -> None:
    for r in results:
        val_s = f"{r.final_val_acc:.2f}%" if r.final_val_acc is not None else "N/A"
        print(
            f"[{r.label}] end_to_end_workflow_ms={r.workflow_wall_ms:.2f} "
            f"staged_disk={fmt_mb(r.staged_bytes)} val_acc={val_s}"
        )
    if len(results) == 2 and results[1].workflow_wall_ms > 0:
        sp = results[0].workflow_wall_ms / results[1].workflow_wall_ms
        print(
            f"[Comparison] end_to_end_speedup={sp:.2f}x "
            f"delta_ms={results[1].workflow_wall_ms - results[0].workflow_wall_ms:+.2f}"
        )


def parse_args() -> Tuple[ExperimentConfig, bool]:
    cfg = ExperimentConfig()
    parser = argparse.ArgumentParser(
        description="Interactive TUI runner comparing Sequential vs. Capio C++ MNIST training."
    )
    parser.add_argument(
        "--no-tui",
        action="store_true",
        help="Run headless without launching the interactive curses TUI (for CTest / CI).",
    )
    parser.add_argument(
        "--mode",
        choices=("both", "standard", "capio"),
        default=cfg.mode,
        help="Which experiment(s) to run (default: both).",
    )
    parser.add_argument("--capio-build-dir", default=cfg.capio_build_dir)
    parser.add_argument("--backend", choices=("memory", "fs"), default=cfg.capio_backend)
    parser.add_argument("--data-dir", default=cfg.data_dir)
    parser.add_argument("--train-samples", type=int, default=cfg.train_samples)
    parser.add_argument("--val-samples", type=int, default=cfg.val_samples)
    parser.add_argument("--hidden", type=int, default=cfg.hidden)
    parser.add_argument("--epochs", type=int, default=cfg.epochs)
    parser.add_argument("--batch-size", type=int, default=cfg.batch_size)
    parser.add_argument("--io-chunk", type=int, default=cfg.io_chunk)
    parser.add_argument("--lr", type=float, default=cfg.lr)
    parser.add_argument("--min-accuracy", type=float, default=cfg.min_accuracy)
    parser.add_argument("--fsync", type=int, choices=(0, 1), default=1 if cfg.fsync else 0)
    parser.add_argument(
        "--async-prefetch", type=int, choices=(0, 1), default=1 if cfg.async_prefetch else 0
    )
    parser.add_argument("--preprocess-threads", type=int, default=cfg.preprocess_threads)
    parser.add_argument("--train-threads", type=int, default=cfg.train_threads)
    parser.add_argument("--validate-threads", type=int, default=cfg.validate_threads)
    parser.add_argument(
        "--omp-wait-policy",
        type=str.upper,
        choices=("PASSIVE", "ACTIVE"),
        default=cfg.omp_wait_policy,
    )
    parser.add_argument("--skip-build", action="store_true", default=cfg.skip_build)

    args = parser.parse_args()
    cfg.mode = args.mode
    cfg.capio_build_dir = args.capio_build_dir
    cfg.capio_backend = args.backend
    cfg.data_dir = args.data_dir
    cfg.train_samples = args.train_samples
    cfg.val_samples = args.val_samples
    cfg.hidden = args.hidden
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.io_chunk = args.io_chunk
    cfg.lr = args.lr
    cfg.min_accuracy = args.min_accuracy
    cfg.fsync = args.fsync == 1
    cfg.async_prefetch = args.async_prefetch == 1
    cfg.preprocess_threads = args.preprocess_threads
    cfg.train_threads = args.train_threads
    cfg.validate_threads = args.validate_threads
    cfg.omp_wait_policy = args.omp_wait_policy
    cfg.skip_build = args.skip_build

    use_tui = not args.no_tui and sys.stdin.isatty() and sys.stdout.isatty()
    return cfg, use_tui


def main() -> int:
    signal.signal(signal.SIGINT, signal.default_int_handler)
    cfg, use_tui = parse_args()

    if use_tui:
        try:
            run_tui(cfg)
        except KeyboardInterrupt:
            return 130
        return 0

    if cfg.mode in ("both", "capio"):
        srv, pre, _, _ = resolve_capio(cfg.capio_build_dir, cfg.capio_backend)
        if (not srv or not pre) and sys.stdin.isatty():
            print(
                f"Capio ({required_preload_name(cfg.capio_backend)}) was not found globally.",
                file=sys.stderr,
            )
            try:
                cfg.capio_build_dir = input(
                    "Enter path to Capio build (or install) directory: "
                ).strip()
            except EOFError:
                return 1

    try:
        results = execute_suite(cfg)
    except KeyboardInterrupt:
        print("\nAborted.", file=sys.stderr)
        return 130
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print_headless_summary(results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
