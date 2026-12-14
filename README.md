# IO File Access Patterns

A collection of C++ programs that exercise different file-I/O access patterns. They are driven as a pipeline by the `launch.sh` and `launch_capio.sh` scripts.

## Build

```sh
cmake -S . -B build
cmake --build build
```

## The binaries

Three executables are built under `build/`:

- **`producer`** — writes files. Supports two write patterns: `streaming` and `backward-seeks`.
- **`consumer`** — reads files. With `--modules N` it reads a two-index file format `(module,file)`.
- **`prodcons`** — reads files and writes output files. Takes `--window`, `--count`, `--size`, `--input`, `--output`, `--pattern`.

All three accept `--compute <N>` (where `N >= 0`): the djb2 hash is computed `N` times on every chunk read or written. A value of `0` (the default) skips hashing entirely.

Every file is exactly `--size` bytes, and every stage must be given the same `--size`. No binary ever takes a file's size from `stat()`: under CAPIO, a file that is still being streamed reports only the bytes written so far. A read that ends before `--size` bytes is an error (exit 1). Before exiting, each binary prints its total traffic as `IO bytes: read=<n> written=<n>`, so a driver can check that the run moved all its data.

## Producer write patterns

Streaming is the default and writes each file sequentially without backward seeks:

```sh
./build/producer --pattern streaming --size 1048576 --window 4096
```

Backward seeks write the same number of bytes by seeking from the file end toward offset zero before every write:

```sh
./build/producer --pattern backward-seeks --size 1048576 --window 4096
```

## Launch scripts

`launch.sh` runs native binaries with CLIP interception. `launch_capio.sh` runs them on CAPIO. Both are driven by the same environment variables and both support the same topologies. The active topology defaults to `chain`.

### Environment contract

| Variable | Default | Description |
|----------|---------|-------------|
| `TOPOLOGY` | `chain` | Data-flow shape: `chain`, `pipeline`, `broadcast`, or `fanin`. |
| `N` | `2` | Fan-out count for `broadcast` and `fanin`. |
| `EXTRA_PRELOAD` | *(empty)* | Colon-separated libraries prepended to each binary's `LD_PRELOAD`. |
| `PATTERN` | `streaming` | Write pattern: `streaming` or `backward-seeks`. |
| `WINDOW_SIZE` | `1024` | I/O window size in bytes. |
| `FILE_SIZE` | `1073741824` | Size of each file in bytes. |
| `FILE_COUNT` | `1` | Number of files produced and consumed. |
| `OUTPUT_FILE_FORMAT` | `file_%d.dat` | printf-style file-name template for the shared stream (`chain`, `broadcast`). |
| `COMPUTE` | `0` | Number of times the djb2 hash is computed on each chunk read/written. `0` disables hashing. |

Topologies that pin stream names ignore `OUTPUT_FILE_FORMAT`:
`pipeline` and `fanin` use `p0_%d.dat` / `p1_%d.dat`, and `fanin` uses `mid_%d_%d.dat`.

## Topologies

### chain

`producer` writes, one `consumer` reads the same files (`OUTPUT_FILE_FORMAT`).

![chain topology](docs/topology-chain.svg)

```sh
./launch.sh
```

```sh
./launch_capio.sh
```

### pipeline

`producer `→ `prodcons` → one `consumer`. Files go `p0_%d.dat` → `p1_%d.dat`.

![pipeline topology](docs/topology-pipeline.svg)

```sh
TOPOLOGY=pipeline ./launch.sh
```

```sh
TOPOLOGY=pipeline ./launch_capio.sh
```

### broadcast

`producer` writes once; `N` parallel `consumer` processes all read the same files.

![broadcast topology](docs/topology-broadcast.svg)

```sh
TOPOLOGY=broadcast N=4 ./launch.sh
```

```sh
TOPOLOGY=broadcast N=4 ./launch_capio.sh
```

### fanin

`producer` → `p0_%d.dat`. `N` parallel `prodcons` each read `p0_%d.dat` and write `mid_<k>_%d.dat`. A final `consumer` reads the union via `--modules N` with the format `mid_%d_%d.dat`.

![fanin topology](docs/topology-fanin.svg)

```sh
TOPOLOGY=fanin N=4 ./launch.sh
```

```sh
TOPOLOGY=fanin N=4 ./launch_capio.sh
```

## Injecting libraries

Set `EXTRA_PRELOAD` to prepend libraries to each binary's `LD_PRELOAD`, before the script's own interceptor. Use colons to separate more than one library.

```sh
EXTRA_PRELOAD=/path/libfoo.so ./launch.sh
```

```sh
EXTRA_PRELOAD=a.so:b.so ./launch.sh
```
## io_uring binaries

When liburing is installed, two more executables are built:

- **`producer_uring`** — `producer`, with the writes done through io_uring.
- **`consumer_uring`** — `consumer`, with the reads done through io_uring.

They take the same options and print the same lines as `producer` and `consumer`, so either one can replace its counterpart in a run. Each I/O is one io_uring request of `--window` bytes with an explicit offset, submitted and waited for before the next one (`src/uring_io.h`).

The launch scripts do not use them yet. A chain by hand:

```sh
./build/producer_uring --size 1048576 --window 4096
./build/consumer_uring --size 1048576 --window 4096
```

Under CAPIO they need `INTERCEPT_ALL_OBJS=1` next to `LD_PRELOAD`: liburing makes the io_uring system calls itself, not through libc, and without this setting CAPIO does not see them.

## ADIOS2 binaries

When ADIOS2 is installed (`-DCMAKE_PREFIX_PATH=ADIOS2_INSTALL`), three more executables are built: **`producer_adios`**, **`consumer_adios`** and **`prodcons_adios`**. Each file of the originals is an SST stream of the same name, sent from the writer's memory to its readers over the network; nothing is written to disk. They take the same options, do the same compute on every `--window` bytes and print the same `IO bytes` line, plus:

| Option | Default | Description |
|--------|---------|-------------|
| `--step` | `1048576` | Bytes per ADIOS2 step. A step per 1 KiB window would spend the run on per-step metadata. |
| `--readers` | `1` | Readers of each output stream. The writer waits for all of them to join. |

A writer queues any number of steps, so a slow reader never blocks it. Only `--pattern streaming` exists. The environment variable `ADIOS_DATA_TRANSPORT` picks SST's data plane (`WAN`, TCP, by default; `UCX` or `RDMA` on InfiniBand) and `ADIOS_INTERFACE` the network of its control messages (for example `ib0`). The writer and the readers of a stream must share a working directory, where SST leaves `<name>.sst` while the stream is open: remove one left by a killed run before the next.

`ADIOS_ENGINE=BP5` sends the streams through the file system instead: the writer adds each step to a directory of the stream's name, which the readers follow while it grows. Remove that directory before the next run.

The launch scripts do not use them. A chain by hand:

```sh
./build/consumer_adios --size 1048576 --window 4096 &
./build/producer_adios --size 1048576 --window 4096
wait
```

`scripts/build_adios_leonardo.sh` builds ADIOS2 2.10.2 with SST's UCX data plane, and these programs, on CINECA Leonardo.

