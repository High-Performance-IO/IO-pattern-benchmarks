#include "common.hpp"
#include "linux_io.hpp"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <thread>

namespace train_bench {
namespace {

[[noreturn]] void throw_errno(const std::string& action) {
    throw std::runtime_error(action + ": " + std::strerror(errno));
}

double elapsed_ms(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

} // namespace

void Stats::note_read(std::size_t bytes) {
    if (!has_read) {
        has_read = true;
        first_read = Clock::now();
    }
    bytes_read += bytes;
}

void Stats::note_write(std::size_t bytes) {
    if (!has_write) {
        has_write = true;
        first_write = Clock::now();
    }
    bytes_written += bytes;
}

Options::Options(int argc, char** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string argument = argv[i];
        if (argument.rfind("--", 0) != 0) {
            throw std::runtime_error("expected an option starting with --, got: " + argument);
        }
        std::string key = argument.substr(2);
        std::string value;
        const auto equals = key.find('=');
        if (equals != std::string::npos) {
            value = key.substr(equals + 1);
            key.resize(equals);
        } else {
            if (i + 1 >= argc) {
                throw std::runtime_error("missing value for --" + key);
            }
            value = argv[++i];
        }
        values_[key] = value;
    }
}

bool Options::has(const std::string& key) const {
    return values_.count(key) > 0;
}

std::string Options::get(const std::string& key) const {
    const auto found = values_.find(key);
    if (found == values_.end()) {
        throw std::runtime_error("missing option --" + key);
    }
    return found->second;
}

std::string Options::get_or(const std::string& key, const std::string& fallback) const {
    const auto found = values_.find(key);
    return found == values_.end() ? fallback : found->second;
}

int Options::integer(const std::string& key) const {
    const std::string value = get(key);
    std::size_t used = 0;
    const int result = std::stoi(value, &used);
    if (used != value.size()) {
        throw std::runtime_error("invalid integer for --" + key + ": " + value);
    }
    return result;
}

int Options::integer_or(const std::string& key, int fallback) const {
    return has(key) ? integer(key) : fallback;
}

int Options::positive(const std::string& key) const {
    const int result = integer(key);
    if (result <= 0) {
        throw std::runtime_error("--" + key + " must be positive");
    }
    return result;
}

int Options::positive_or(const std::string& key, int fallback) const {
    const int result = integer_or(key, fallback);
    if (result <= 0) {
        throw std::runtime_error("--" + key + " must be positive");
    }
    return result;
}

int Options::nonnegative_or(const std::string& key, int fallback) const {
    const int result = integer_or(key, fallback);
    if (result < 0) {
        throw std::runtime_error("--" + key + " must be non-negative");
    }
    return result;
}

double Options::real_or(const std::string& key, double fallback) const {
    if (!has(key)) {
        return fallback;
    }
    const std::string value = get(key);
    std::size_t used = 0;
    const double result = std::stod(value, &used);
    if (used != value.size() || result < 0.0) {
        throw std::runtime_error("invalid non-negative number for --" + key + ": " + value);
    }
    return result;
}

int open_read(const std::string& path) {
    const int fd = linux_io::open(path.c_str(), O_RDONLY, 0);
    if (fd < 0) {
        throw_errno("open input " + path);
    }
    return fd;
}

int open_write(const std::string& path) {
    const int fd = linux_io::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        throw_errno("open output " + path);
    }
    return fd;
}

void sync_fd(int fd, Stats& stats) {
    const auto io_start = Clock::now();
    if (linux_io::fsync(fd) != 0) {
        stats.io_ms += elapsed_ms(io_start, Clock::now());
        throw_errno("fsync failed");
    }
    stats.io_ms += elapsed_ms(io_start, Clock::now());
}

void close_fd(int fd) {
    if (linux_io::close(fd) != 0) {
        throw_errno("close failed");
    }
}

void close_noexcept(int fd) {
    if (fd >= 0) {
        linux_io::close(fd);
    }
}

void read_exact(int fd,
                void* buffer,
                std::size_t bytes,
                Stats& stats,
                bool retry_eof,
                int timeout_ms) {
    const auto io_start = Clock::now();
    char* destination = static_cast<char*>(buffer);
    std::size_t done = 0;
    std::size_t empty_polls = 0;
    auto last_progress = io_start;

    while (done < bytes) {
        const ssize_t result = linux_io::read(fd, destination + done, bytes - done);
        if (result > 0) {
            const auto amount = static_cast<std::size_t>(result);
            done += amount;
            empty_polls = 0;
            stats.note_read(amount);
            last_progress = Clock::now();
            continue;
        }
        if (result == 0) {
            if (!retry_eof) {
                break;
            }
            const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(
                                    Clock::now() - last_progress)
                                    .count();
            if (timeout_ms >= 0 && waited >= timeout_ms) {
                break;
            }
            if (++empty_polls <= 16) {
                std::this_thread::yield();
            } else {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
            continue;
        }
        if (errno == EINTR) {
            continue;
        }
        stats.io_ms += elapsed_ms(io_start, Clock::now());
        throw_errno("read failed");
    }
    stats.io_ms += elapsed_ms(io_start, Clock::now());
}

void read_exact_or_throw(int fd,
                         void* buffer,
                         std::size_t bytes,
                         Stats& stats,
                         bool retry_eof,
                         int timeout_ms,
                         const std::string& description) {
    const auto before = stats.bytes_read;
    read_exact(fd, buffer, bytes, stats, retry_eof, timeout_ms);
    if (stats.bytes_read - before != bytes) {
        throw std::runtime_error("unexpected end of stream while reading " + description);
    }
}

void write_all(int fd, const void* buffer, std::size_t bytes, Stats& stats) {
    const auto io_start = Clock::now();
    const char* source = static_cast<const char*>(buffer);
    std::size_t done = 0;
    while (done < bytes) {
        const ssize_t result = linux_io::write(fd, source + done, bytes - done);
        if (result > 0) {
            const auto amount = static_cast<std::size_t>(result);
            done += amount;
            stats.note_write(amount);
            continue;
        }
        if (result < 0 && errno == EINTR) {
            continue;
        }
        stats.io_ms += elapsed_ms(io_start, Clock::now());
        if (result == 0) {
            throw std::runtime_error("write returned zero");
        }
        throw_errno("write failed");
    }
    stats.io_ms += elapsed_ms(io_start, Clock::now());
}

std::uint32_t from_big_endian(std::uint32_t value) {
    return ((value & 0x000000FFU) << 24) |
           ((value & 0x0000FF00U) << 8) |
           ((value & 0x00FF0000U) >> 8) |
           ((value & 0xFF000000U) >> 24);
}

IdxImageHeader read_idx_image_header(int fd,
                                     Stats& stats,
                                     bool retry_eof,
                                     int timeout_ms,
                                     const std::string& path) {
    std::uint32_t raw[4] = {0, 0, 0, 0};
    read_exact_or_throw(fd, raw, 2 * sizeof(std::uint32_t), stats, retry_eof, timeout_ms, path);
    const std::uint32_t magic = from_big_endian(raw[0]);
    const std::uint32_t count = from_big_endian(raw[1]);

    IdxImageHeader header;
    header.count = count;
    if (magic == 0x00000803U) {
        read_exact_or_throw(
            fd, &raw[2], 2 * sizeof(std::uint32_t), stats, retry_eof, timeout_ms, path);
        header.rows = from_big_endian(raw[2]);
        header.cols = from_big_endian(raw[3]);
    } else if (magic == 0x00000802U) {
        read_exact_or_throw(
            fd, &raw[2], sizeof(std::uint32_t), stats, retry_eof, timeout_ms, path);
        header.rows = 1;
        header.cols = from_big_endian(raw[2]);
    } else {
        throw std::runtime_error("unsupported IDX image magic in " + path +
                                 " (expected 0x00000803 or 0x00000802)");
    }
    return header;
}

std::uint32_t read_idx_label_header(int fd,
                                    Stats& stats,
                                    bool retry_eof,
                                    int timeout_ms,
                                    const std::string& path) {
    std::uint32_t raw[2] = {0, 0};
    read_exact_or_throw(fd, raw, sizeof(raw), stats, retry_eof, timeout_ms, path);
    const std::uint32_t magic = from_big_endian(raw[0]);
    if (magic != 0x00000801U) {
        throw std::runtime_error("unsupported IDX label magic in " + path +
                                 " (expected 0x00000801)");
    }
    return from_big_endian(raw[1]);
}

std::uint32_t mix32(std::uint32_t value) {
    value ^= value >> 16;
    value *= 0x7feb352dU;
    value ^= value >> 15;
    value *= 0x846ca68bU;
    value ^= value >> 16;
    return value;
}

float uniform01(std::uint32_t seed) {
    return static_cast<float>(mix32(seed) >> 8) / 16777216.0f;
}

std::size_t product(std::size_t a, std::size_t b) {
    return a * b;
}

void print_metrics(const std::string& stage, Clock::time_point start, const Stats& stats) {
    const auto now = Clock::now();
    const double total_ms = elapsed_ms(start, now);
    const double first_read = stats.has_read ? elapsed_ms(start, stats.first_read) : -1.0;
    const double first_write = stats.has_write ? elapsed_ms(start, stats.first_write) : -1.0;
    const double total_mb =
        static_cast<double>(stats.bytes_read + stats.bytes_written) / (1024.0 * 1024.0);
    const double io_throughput_mbs =
        stats.io_ms > 0.0 ? (total_mb / (stats.io_ms / 1000.0)) : 0.0;

    std::cout << std::fixed << std::setprecision(3)
              << "METRICS stage=" << stage
              << " elapsed_ms=" << total_ms
              << " io_ms=" << stats.io_ms
              << " compute_ms=" << stats.compute_ms
              << " bytes_read=" << stats.bytes_read
              << " bytes_written=" << stats.bytes_written
              << " io_mb_s=" << io_throughput_mbs
              << " first_read_ms=" << first_read
              << " first_write_ms=" << first_write << '\n';
}

int run_main(int argc, char** argv, StageFn stage, UsageFn usage) {
    if (argc < 2) {
        usage();
        return 2;
    }
    const std::string first = argv[1];
    if (first == "help" || first == "--help" || first == "-h") {
        usage();
        return 0;
    }
    try {
        stage(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 1;
    }
    return 0;
}

} // namespace train_bench
