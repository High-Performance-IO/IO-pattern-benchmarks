#!/usr/bin/env bash
set -euo pipefail

# Pure bash + curl + gzip downloader for MNIST (default) or Fashion-MNIST.
# Both datasets use the standard binary IDX format (60,000 train + 10,000 test, 28x28 uint8).

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATASET="${DATASET:-mnist}"
OUT_DIR="${OUT_DIR:-$ROOT/data/$DATASET}"

case "$DATASET" in
    mnist)
        URLS=(
            "https://storage.googleapis.com/cvdf-datasets/mnist"
            "https://ossci-datasets.s3.amazonaws.com/mnist"
        )
        ;;
    fashion-mnist)
        URLS=(
            "https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion"
            "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com"
        )
        ;;
    *)
        printf 'Unsupported DATASET=%s (choose mnist or fashion-mnist)\n' "$DATASET" >&2
        exit 2
        ;;
esac

mkdir -p "$OUT_DIR"

FILES=(
    "train-images-idx3-ubyte:47040016"
    "train-labels-idx1-ubyte:60008"
    "t10k-images-idx3-ubyte:7840016"
    "t10k-labels-idx1-ubyte:10008"
)

download_one() {
    local name="$1"
    local expected_bytes="$2"
    local target="$OUT_DIR/$name"

    if [[ -f "$target" ]]; then
        local existing_bytes
        existing_bytes="$(wc -c <"$target" | tr -d ' ')"
        if [[ "$existing_bytes" == "$expected_bytes" ]]; then
            printf 'already present: %s (%s bytes)\n' "$target" "$existing_bytes"
            return 0
        fi
    fi

    local gz_tmp="$target.gz.part"
    for base_url in "${URLS[@]}"; do
        printf 'downloading %s/%s.gz ...\n' "$base_url" "$name"
        if curl -fsSL --retry 2 "$base_url/$name.gz" -o "$gz_tmp"; then
            gzip -dc "$gz_tmp" >"$target.part"
            rm -f "$gz_tmp"
            local actual_bytes
            actual_bytes="$(wc -c <"$target.part" | tr -d ' ')"
            if [[ "$actual_bytes" == "$expected_bytes" ]]; then
                mv "$target.part" "$target"
                printf 'saved %s (%s bytes)\n' "$target" "$actual_bytes"
                return 0
            fi
            rm -f "$target.part"
            printf 'size mismatch for %s (got %s, expected %s)\n' \
                "$name" "$actual_bytes" "$expected_bytes" >&2
        fi
    done

    rm -f "$gz_tmp" "$target.part"
    printf 'failed to download %s\n' "$name" >&2
    return 1
}

for entry in "${FILES[@]}"; do
    name="${entry%%:*}"
    expected="${entry##*:}"
    download_one "$name" "$expected"
done

printf '\nDataset %s ready in %s\n' "$DATASET" "$OUT_DIR"
printf 'Local TUI (Standard + Capio comparison) : scripts/run_local.py\n'
printf 'Slurm standard                          : sbatch scripts/run_slurm_standard.sh\n'
printf 'Slurm Capio                             : sbatch scripts/run_slurm_capio.sh\n'
