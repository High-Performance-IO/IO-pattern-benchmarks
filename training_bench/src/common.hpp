#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace train_bench {

using Clock = std::chrono::steady_clock;

// Tracks byte volume, first-I/O overlap timestamps, and cumulative I/O vs compute time.
struct Stats {
    std::uint64_t bytes_read = 0;
    std::uint64_t bytes_written = 0;
    double io_ms = 0.0;
    double compute_ms = 0.0;
    bool has_read = false;
    bool has_write = false;
    Clock::time_point first_read;
    Clock::time_point first_write;

    void note_read(std::size_t bytes);
    void note_write(std::size_t bytes);
};

class Options {
public:
    Options(int argc, char** argv);

    bool has(const std::string& key) const;
    std::string get(const std::string& key) const;
    std::string get_or(const std::string& key, const std::string& fallback) const;
    int integer(const std::string& key) const;
    int integer_or(const std::string& key, int fallback) const;
    int positive(const std::string& key) const;
    int positive_or(const std::string& key, int fallback) const;
    int nonnegative_or(const std::string& key, int fallback) const;
    double real_or(const std::string& key, double fallback) const;

private:
    std::unordered_map<std::string, std::string> values_;
};

int open_read(const std::string& path);
int open_write(const std::string& path);
void sync_fd(int fd, Stats& stats);
void close_fd(int fd);
void close_noexcept(int fd);

void read_exact(int fd,
                void* buffer,
                std::size_t bytes,
                Stats& stats,
                bool retry_eof = true,
                int timeout_ms = 120000);

void read_exact_or_throw(int fd,
                         void* buffer,
                         std::size_t bytes,
                         Stats& stats,
                         bool retry_eof,
                         int timeout_ms,
                         const std::string& description);

void write_all(int fd, const void* buffer, std::size_t bytes, Stats& stats);

// Endian helpers for standard IDX dataset headers (MNIST).
std::uint32_t from_big_endian(std::uint32_t value);

struct IdxImageHeader {
    std::uint32_t count = 0;
    std::uint32_t rows = 0;
    std::uint32_t cols = 0;
    std::uint32_t features() const { return rows * cols; }
};

IdxImageHeader read_idx_image_header(int fd,
                                     Stats& stats,
                                     bool retry_eof,
                                     int timeout_ms,
                                     const std::string& path);

std::uint32_t read_idx_label_header(int fd,
                                    Stats& stats,
                                    bool retry_eof,
                                    int timeout_ms,
                                    const std::string& path);

// Standardizes uint8 [0, 255] pixel using dataset mean and std (MNIST default: 0.1307, 0.3081).
inline float normalize_pixel(std::uint8_t value,
                             float mean = 0.1307f,
                             float inv_std = 1.0f / 0.3081f) {
    return (static_cast<float>(value) * (1.0f / 255.0f) - mean) * inv_std;
}

// Deterministic hash PRNG so runs are reproducible across batch and Capio streaming.
std::uint32_t mix32(std::uint32_t value);
float uniform01(std::uint32_t seed);

std::size_t product(std::size_t a, std::size_t b);

void print_metrics(const std::string& stage, Clock::time_point start, const Stats& stats);

using StageFn = void (*)(int, char**);
using UsageFn = void (*)();
int run_main(int argc, char** argv, StageFn stage, UsageFn usage);

} // namespace train_bench
