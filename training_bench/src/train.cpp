#include "common.hpp"
#include "mlp.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <numeric>
#include <thread>
#include <vector>

namespace {

using namespace train_bench;

void permute_indices(std::vector<int>& indices, std::uint32_t seed) {
    for (std::size_t i = indices.size(); i > 1; --i) {
        const std::uint32_t r = mix32(seed ^ static_cast<std::uint32_t>(i * 0x9e3779b9U));
        const std::size_t j = static_cast<std::size_t>(r % static_cast<std::uint32_t>(i));
        std::swap(indices[i - 1], indices[j]);
    }
}

// Asynchronous producer-consumer RAM buffer for incoming stream data:
// - Background reader thread buffers incoming chunks from Capio/FD into RAM.
// - Immediately notifies the training thread as soon as enough samples arrive for the next batch
//   (no waiting for the full dataset to finish arriving before Epoch 1 starts!).
// - Retains all buffered samples in RAM so Epochs 2..E train directly from RAM with shuffling.
class AsyncRamStreamBuffer {
public:
    AsyncRamStreamBuffer(int total_samples, std::size_t stride)
        : total_samples_(total_samples),
          stride_(stride),
          total_floats_(product(static_cast<std::size_t>(total_samples), stride)),
          data_(new float[total_floats_]) {}

    void start_async_reader(int fd,
                            int read_chunk,
                            int timeout_ms,
                            const std::string& path) {
        reader_thread_ = std::thread([this, fd, read_chunk, timeout_ms, path]() {
            try {
                for (int base = 0; base < total_samples_; base += read_chunk) {
                    const int count = std::min(read_chunk, total_samples_ - base);
                    const std::size_t floats = product(static_cast<std::size_t>(count), stride_);
                    read_exact_or_throw(fd,
                                        data_.get() +
                                            product(static_cast<std::size_t>(base), stride_),
                                        floats * sizeof(float),
                                        reader_stats_,
                                        true,
                                        timeout_ms,
                                        path);
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        ready_samples_ = base + count;
                    }
                    cv_.notify_all();
                }
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    finished_ = true;
                }
                cv_.notify_all();
            } catch (...) {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    error_ = std::current_exception();
                    finished_ = true;
                }
                cv_.notify_all();
            }
        });
    }

    // Waits only until [base, base + count) have arrived in RAM, then returns pointer immediately.
    const float* wait_for_range(int base, int count, double& wait_ms) {
        const auto wait_start = Clock::now();
        const int target = base + count;
        std::unique_lock<std::mutex> lock(mutex_);
        cv_.wait(lock, [this, target]() {
            return ready_samples_ >= target || error_ != nullptr || finished_;
        });
        wait_ms += std::chrono::duration<double, std::milli>(Clock::now() - wait_start).count();
        if (error_ != nullptr) {
            std::rethrow_exception(error_);
        }
        if (ready_samples_ < target) {
            throw std::runtime_error("stream ended before all expected training samples arrived");
        }
        return data_.get() + product(static_cast<std::size_t>(base), stride_);
    }

    // Synchronous fallback (when --async-prefetch 0): reads batch directly into RAM buffer slot.
    const float* read_range_sync(int fd,
                                 int base,
                                 int count,
                                 int timeout_ms,
                                 const std::string& path,
                                 Stats& stats) {
        float* dst = data_.get() + product(static_cast<std::size_t>(base), stride_);
        const std::size_t bytes =
            product(static_cast<std::size_t>(count), stride_) * sizeof(float);
        read_exact_or_throw(fd, dst, bytes, stats, true, timeout_ms, path);
        ready_samples_ = base + count;
        return dst;
    }

    void join() {
        if (reader_thread_.joinable()) {
            reader_thread_.join();
        }
        if (error_ != nullptr) {
            std::rethrow_exception(error_);
        }
    }

    void gather_batch(const std::vector<int>& indices,
                      int base,
                      int count,
                      float* dst) const {
        const std::size_t row_bytes = stride_ * sizeof(float);
        for (int i = 0; i < count; ++i) {
            const int src_idx = indices[static_cast<std::size_t>(base + i)];
            const float* src =
                data_.get() + product(static_cast<std::size_t>(src_idx), stride_);
            std::memcpy(dst + product(static_cast<std::size_t>(i), stride_), src, row_bytes);
        }
    }

    const Stats& reader_stats() const { return reader_stats_; }
    double ram_megabytes() const {
        return static_cast<double>(total_floats_ * sizeof(float)) / (1024.0 * 1024.0);
    }

private:
    int total_samples_ = 0;
    std::size_t stride_ = 0;
    std::size_t total_floats_ = 0;
    std::unique_ptr<float[]> data_;

    std::mutex mutex_;
    std::condition_variable cv_;
    int ready_samples_ = 0;
    bool finished_ = false;
    std::exception_ptr error_;
    std::thread reader_thread_;
    Stats reader_stats_;
};

void run_train(int argc, char** argv) {
    const auto start = Clock::now();
    Options options(argc, argv);
    const std::string input_path = options.get("input");
    const std::string model_output_path = options.get("model-output");
    const int samples = options.positive("samples");
    const int features = options.positive("features");
    const int hidden = options.positive_or("hidden", 128);
    const int classes = options.positive_or("classes", 10);
    const int epochs = options.positive_or("epochs", 5);
    const int batch_size = options.positive_or("batch-size", 128);
    const int io_chunk = options.positive_or("io-chunk", std::max(batch_size, 256));
    const bool async_prefetch = options.nonnegative_or("async-prefetch", 1) != 0;
    const bool shuffle = options.nonnegative_or("shuffle", 1) != 0;
    const auto base_lr = static_cast<float>(options.real_or("lr", 0.05));
    const auto lr_decay = static_cast<float>(options.real_or("lr-decay", 0.95));
    const auto momentum = static_cast<float>(options.real_or("momentum", 0.9));
    const auto weight_decay = static_cast<float>(options.real_or("weight-decay", 1.0e-4));
    const bool checkpoint_every_epoch = options.nonnegative_or("checkpoint-every-epoch", 1) != 0;
    const auto seed = static_cast<std::uint32_t>(options.nonnegative_or("seed", 42));
    const int threads = options.positive_or("threads", 1);
    const bool do_fsync = options.nonnegative_or("fsync", 0) != 0;
    const int timeout_ms = options.nonnegative_or("io-timeout-ms", 120000);

    Stats stats;
    int input_fd = open_read(input_path);
    int model_fd = -1;
    const std::size_t stride = static_cast<std::size_t>(features) + 1U;
    AsyncRamStreamBuffer ram_buffer(samples, stride);

    try {
        model_fd = open_write(model_output_path);

        const auto init_start = Clock::now();
        MlpModel model(features, hidden, classes);
        model.init_weights(seed);
        model.init_momentum();
        stats.compute_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - init_start).count();

        if (async_prefetch) {
            ram_buffer.start_async_reader(input_fd, io_chunk, timeout_ms, input_path);
        }

        std::vector<int> indices(static_cast<std::size_t>(samples));
        std::iota(indices.begin(), indices.end(), 0);
        std::vector<float> gathered_batch(product(static_cast<std::size_t>(batch_size), stride));

        double stream_wait_ms = 0.0;
        double first_batch_ready_ms = -1.0;
        float lr = base_lr;

        for (int epoch = 1; epoch <= epochs; ++epoch) {
            double epoch_loss = 0.0;
            std::size_t epoch_correct = 0;

            if (epoch == 1) {
                // Epoch 1: train immediately on each batch as soon as it arrives into RAM!
                for (int base = 0; base < samples; base += batch_size) {
                    const int count = std::min(batch_size, samples - base);
                    const float* batch_ptr = nullptr;
                    if (async_prefetch) {
                        batch_ptr = ram_buffer.wait_for_range(base, count, stream_wait_ms);
                    } else {
                        batch_ptr = ram_buffer.read_range_sync(
                            input_fd, base, count, timeout_ms, input_path, stats);
                    }
                    if (first_batch_ready_ms < 0.0) {
                        first_batch_ready_ms =
                            std::chrono::duration<double, std::milli>(Clock::now() - start)
                                .count();
                    }

                    const auto compute_start = Clock::now();
                    const BatchMetrics bm =
                        model.train_batch(batch_ptr, count, lr, momentum, weight_decay, threads);
                    stats.compute_ms +=
                        std::chrono::duration<double, std::milli>(Clock::now() - compute_start)
                            .count();

                    epoch_loss += bm.loss_sum;
                    epoch_correct += bm.correct;
                }

                if (async_prefetch) {
                    ram_buffer.join();
                    const Stats& rs = ram_buffer.reader_stats();
                    stats.bytes_read += rs.bytes_read;
                    if (rs.has_read && !stats.has_read) {
                        stats.has_read = true;
                        stats.first_read = rs.first_read;
                    }
                    stats.io_ms += stream_wait_ms;
                }
                close_fd(input_fd);
                input_fd = -1;
            } else {
                // Epochs 2..E: dataset is now buffered in RAM; shuffle indices & replay at RAM speed.
                const auto compute_start = Clock::now();
                if (shuffle) {
                    permute_indices(
                        indices, seed ^ static_cast<std::uint32_t>(epoch * 0x45d9f3bU));
                }
                for (int base = 0; base < samples; base += batch_size) {
                    const int count = std::min(batch_size, samples - base);
                    const float* batch_ptr = nullptr;
                    if (shuffle) {
                        ram_buffer.gather_batch(indices, base, count, gathered_batch.data());
                        batch_ptr = gathered_batch.data();
                    } else {
                        double dummy_wait = 0.0;
                        batch_ptr = ram_buffer.wait_for_range(base, count, dummy_wait);
                    }
                    const BatchMetrics bm =
                        model.train_batch(batch_ptr, count, lr, momentum, weight_decay, threads);
                    epoch_loss += bm.loss_sum;
                    epoch_correct += bm.correct;
                }
                stats.compute_ms +=
                    std::chrono::duration<double, std::milli>(Clock::now() - compute_start)
                        .count();
            }

            const auto mean_loss = static_cast<float>(epoch_loss / static_cast<double>(samples));
            const auto accuracy =
                static_cast<float>(static_cast<double>(epoch_correct) / static_cast<double>(samples));

            std::cout << std::fixed << std::setprecision(4)
                      << "TRAIN epoch=" << epoch << "/" << epochs
                      << " lr=" << lr
                      << " loss=" << mean_loss
                      << " accuracy=" << accuracy << '\n';

            if (checkpoint_every_epoch || epoch == epochs) {
                model.write_checkpoint(model_fd,
                                       static_cast<std::uint32_t>(epoch),
                                       static_cast<std::uint32_t>(samples),
                                       mean_loss,
                                       accuracy,
                                       stats);
            }
            lr *= lr_decay;
        }

        if (do_fsync) {
            sync_fd(model_fd, stats);
        }
        close_fd(model_fd);
        model_fd = -1;

        std::cout << std::fixed << std::setprecision(3)
                  << "BUFFER samples=" << samples
                  << " ram_mb=" << ram_buffer.ram_megabytes()
                  << " async_prefetch=" << (async_prefetch ? 1 : 0)
                  << " reader_io_ms="
                  << (async_prefetch ? ram_buffer.reader_stats().io_ms : stats.io_ms)
                  << " train_wait_ms=" << stream_wait_ms
                  << " first_batch_ready_ms=" << first_batch_ready_ms << '\n';
    } catch (...) {
        try {
            ram_buffer.join();
        } catch (...) {
        }
        close_noexcept(input_fd);
        close_noexcept(model_fd);
        throw;
    }

    print_metrics("train", start, stats);
}

void usage() {
    std::cout << "usage: train --input PATH --model-output PATH --samples N --features D "
                 "[--hidden H] [--classes C] [--epochs E] [--batch-size B] [--io-chunk V] "
                 "[--async-prefetch 0|1] [--shuffle 0|1] [--lr LR] [--lr-decay D] "
                 "[--momentum M] [--weight-decay WD] [--checkpoint-every-epoch 0|1] "
                 "[--seed S] [--threads T] [--fsync 0|1] [--io-timeout-ms MS]\n";
}

} // namespace

int main(int argc, char** argv) {
    return train_bench::run_main(argc, argv, run_train, usage);
}
