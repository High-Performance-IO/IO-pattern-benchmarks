#include "common.hpp"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using namespace train_bench;

void run_preprocess(int argc, char** argv) {
    const auto start = Clock::now();
    Options options(argc, argv);
    const std::string images_path = options.get("images");
    const std::string labels_path = options.get("labels");
    const std::string output_path = options.get("output");
    const int samples = options.positive("samples");
    const int expected_features = options.positive("features");
    const int classes = options.positive_or("classes", 10);
    const int io_chunk = options.positive_or("io-chunk", 256);
    const int augment = options.nonnegative_or("augment", 0);
    const auto norm_mean = static_cast<float>(options.real_or("norm-mean", 0.1307));
    const auto norm_std = static_cast<float>(options.real_or("norm-std", 0.3081));
    const auto seed = static_cast<std::uint32_t>(options.nonnegative_or("seed", 42));
    const int threads = options.positive_or("threads", 1);
    const bool do_fsync = options.nonnegative_or("fsync", 0) != 0;
    const int timeout_ms = options.nonnegative_or("io-timeout-ms", 120000);
    if (norm_std <= 0.0f) {
        throw std::runtime_error("--norm-std must be positive");
    }
    const float inv_std = 1.0f / norm_std;
    const float bg_norm = (0.0f - norm_mean) * inv_std;

    Stats stats;
    int img_fd = -1;
    int lbl_fd = -1;
    int out_fd = -1;

    try {
        // Open raw IDX inputs and immediately open Capio output stream so downstream
        // train -> validate stages register and start overlapping right away.
        img_fd = open_read(images_path);
        lbl_fd = open_read(labels_path);
        out_fd = open_write(output_path);

        const IdxImageHeader img_hdr =
            read_idx_image_header(img_fd, stats, false, timeout_ms, images_path);
        const std::uint32_t lbl_count =
            read_idx_label_header(lbl_fd, stats, false, timeout_ms, labels_path);

        if (static_cast<int>(img_hdr.features()) != expected_features) {
            throw std::runtime_error("IDX image feature count (" +
                                     std::to_string(img_hdr.features()) +
                                     ") does not match --features " +
                                     std::to_string(expected_features));
        }
        if (static_cast<int>(img_hdr.count) < samples || static_cast<int>(lbl_count) < samples) {
            throw std::runtime_error("IDX dataset contains fewer samples (" +
                                     std::to_string(std::min(img_hdr.count, lbl_count)) +
                                     ") than requested --samples " + std::to_string(samples));
        }

        const int rows = static_cast<int>(img_hdr.rows);
        const int cols = static_cast<int>(img_hdr.cols);
        const int features = expected_features;
        const std::size_t stride = static_cast<std::size_t>(features) + 1U;

        std::vector<std::uint8_t> raw_images(product(static_cast<std::size_t>(io_chunk), features));
        std::vector<std::uint8_t> raw_labels(static_cast<std::size_t>(io_chunk));
        std::vector<float> out_buffer(product(static_cast<std::size_t>(io_chunk), stride));

        // Stream chunk-by-chunk immediately: read raw uint8 chunk -> normalize/augment -> write float32 chunk.
        for (int base = 0; base < samples; base += io_chunk) {
            const int count = std::min(io_chunk, samples - base);
            read_exact_or_throw(img_fd,
                                raw_images.data(),
                                product(static_cast<std::size_t>(count), features),
                                stats,
                                false,
                                timeout_ms,
                                images_path);
            read_exact_or_throw(lbl_fd,
                                raw_labels.data(),
                                static_cast<std::size_t>(count),
                                stats,
                                false,
                                timeout_ms,
                                labels_path);

            for (int i = 0; i < count; ++i) {
                if (static_cast<int>(raw_labels[i]) >= classes) {
                    throw std::runtime_error("label value " + std::to_string(raw_labels[i]) +
                                             " exceeds --classes " + std::to_string(classes));
                }
            }

            const auto compute_start = Clock::now();
#ifdef _OPENMP
#pragma omp parallel for if (threads > 1) num_threads(threads)
#endif
            for (int i = 0; i < count; ++i) {
                const std::uint8_t* src_img =
                    raw_images.data() + static_cast<std::size_t>(i) * features;
                float* dst_record = out_buffer.data() + static_cast<std::size_t>(i) * stride;
                const std::uint32_t aug_seed =
                    seed ^ static_cast<std::uint32_t>((base + i + 1) * 0x27d4eb2dU);

                if (augment != 0 && rows > 2 && cols > 2) {
                    const int shift_r = static_cast<int>(mix32(aug_seed) % 3U) - 1;
                    const int shift_c = static_cast<int>(mix32(aug_seed ^ 0x13579bdfU) % 3U) - 1;
                    for (int r = 0; r < rows; ++r) {
                        const int sr = r - shift_r;
                        for (int c = 0; c < cols; ++c) {
                            const int sc = c - shift_c;
                            float val = bg_norm;
                            if (sr >= 0 && sr < rows && sc >= 0 && sc < cols) {
                                val = normalize_pixel(src_img[sr * cols + sc], norm_mean, inv_std);
                            }
                            const float jitter =
                                (uniform01(aug_seed ^ static_cast<std::uint32_t>(r * cols + c)) -
                                 0.5f) *
                                0.05f;
                            dst_record[r * cols + c] = val + jitter;
                        }
                    }
                } else {
                    for (int f = 0; f < features; ++f) {
                        float val = normalize_pixel(src_img[f], norm_mean, inv_std);
                        if (augment != 0) {
                            const float jitter =
                                (uniform01(aug_seed ^ static_cast<std::uint32_t>(f)) - 0.5f) *
                                0.05f;
                            val += jitter;
                        }
                        dst_record[f] = val;
                    }
                }
                dst_record[features] = static_cast<float>(raw_labels[i]);
            }
            stats.compute_ms +=
                std::chrono::duration<double, std::milli>(Clock::now() - compute_start).count();

            write_all(out_fd,
                      out_buffer.data(),
                      product(static_cast<std::size_t>(count), stride) * sizeof(float),
                      stats);
        }

        close_fd(img_fd);
        img_fd = -1;
        close_fd(lbl_fd);
        lbl_fd = -1;

        if (do_fsync) {
            sync_fd(out_fd, stats);
        }
        close_fd(out_fd);
        out_fd = -1;
    } catch (...) {
        close_noexcept(img_fd);
        close_noexcept(lbl_fd);
        close_noexcept(out_fd);
        throw;
    }

    print_metrics("preprocess", start, stats);
}

void usage() {
    std::cout << "usage: preprocess --images PATH --labels PATH --output PATH "
                 "--samples N --features D [--classes C] [--io-chunk V] "
                 "[--augment 0|1] [--norm-mean M] [--norm-std S] [--seed S] "
                 "[--threads T] [--fsync 0|1] [--io-timeout-ms MS]\n";
}

} // namespace

int main(int argc, char** argv) {
    return train_bench::run_main(argc, argv, run_preprocess, usage);
}
