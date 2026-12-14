// What the ADIOS2 versions of producer, prodcons and consumer share: each file of the originals is
// one SST stream of the same name, sent in steps of --step bytes.
#pragma once

#include <adios2.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include "argparse.h"
#include "djb2.h"

namespace stream {

struct Options {
    std::int64_t window = 1024, size = 1024LL * 1024 * 1024, step = 1024 * 1024;
    int count = 1, compute = 0, readers = 1, modules = 1;
    std::string input, output;
};

inline std::int64_t micros_since(std::chrono::steady_clock::time_point begin) {
    return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() -
                                                                 begin)
        .count();
}

// The originals' flags, plus --step and --readers. --input is for prodcons only, as there.
inline Options parse(int argc, char **argv, const std::string &program, bool has_input) {
    Options o;
    cli::Parser parser(program);
    parser.add('w', "window", std::to_string(o.window), "Window size for compute [bytes]");
    parser.add('c', "count", std::to_string(o.count), "Number of streams");
    parser.add('s', "size", std::to_string(o.size), "Size of each stream [bytes]");
    parser.add('i', "input", "in_%d.dat", "Input stream name (prodcons)");
    parser.add('o', "output", "file_%d.dat", "Stream name; the consumer's input");
    parser.add('m', "modules", "1", "Module sub-streams of the consumer (fanin)");
    parser.add('\0', "pattern", "streaming", "Only streaming: SST has no backward seeks");
    parser.add('\0', "compute", "0", "Times to compute djb2 hash on each window");
    parser.add('\0', "step", std::to_string(o.step), "Bytes per ADIOS2 step");
    parser.add('\0', "readers", "1", "Readers of each output stream; the writer waits for them");
    if (!parser.parse(argc, argv)) {
        std::cout << parser.help() << std::endl;
        std::exit(EXIT_FAILURE);
    }
    o.window  = parser["window"].get<std::int64_t>();
    o.count   = parser["count"].get<int>();
    o.size    = parser["size"].get<std::int64_t>();
    o.step    = parser["step"].get<std::int64_t>();
    o.compute = parser["compute"].get<int>();
    o.readers = parser["readers"].get<int>();
    o.modules = std::max(parser["modules"].get<int>(), 1);
    o.output  = parser["output"].get<std::string>();
    if (has_input) {
        o.input = parser["input"].get<std::string>();
    }
    if (parser["pattern"].get<std::string>() != "streaming" || o.window <= 0 || o.size <= 0 ||
        o.step <= 0 || o.compute < 0 || o.readers < 1) {
        std::cout << "ERROR: invalid arguments\n" << parser.help() << std::endl;
        std::exit(EXIT_FAILURE);
    }
    return o;
}

// "a_%d_%d" filled with (module, file); "a_%d" with the file alone, when module < 0.
inline std::string name_of(std::string format, int module, int file) {
    for (const int value : {module, file}) {
        const auto at = format.find("%d");
        if (value >= 0 && at != std::string::npos) {
            format.replace(at, 2, std::to_string(value));
        }
    }
    return format;
}

inline std::string from_env(const char *name, const char *fallback) {
    const char *value = std::getenv(name);
    return value && *value ? value : fallback;
}

// ADIOS_ENGINE picks how a stream travels. SST (default) goes from the writer's memory to the readers
// over the network: ADIOS_DATA_TRANSPORT picks its data plane (UCX or RDMA on InfiniBand, WAN for
// TCP) and ADIOS_INTERFACE the control network. BP5 goes through the file system: the writer adds
// each step to a directory of the stream's name, which the readers follow while it grows.
inline bool is_sst() { return from_env("ADIOS_ENGINE", "SST") == "SST"; }

inline adios2::IO declare_stream(adios2::ADIOS &adios, const std::string &name) {
    adios2::IO io = adios.DeclareIO(name);
    io.SetEngine(from_env("ADIOS_ENGINE", "SST"));
    if (is_sst()) {
        io.SetParameter("DataTransport", from_env("ADIOS_DATA_TRANSPORT", "WAN"));
        if (const auto interface = from_env("ADIOS_INTERFACE", ""); !interface.empty()) {
            io.SetParameter("NetworkInterface", interface);
        }
    }
    io.SetParameter("OpenTimeoutSecs", "300");
    return io;
}

class Writer {
  public:
    Writer(adios2::ADIOS &adios, const std::string &name, const Options &o)
        : chunk_(static_cast<std::size_t>(std::min(o.step, o.size))) {
        adios2::IO io = declare_stream(adios, "write " + name);
        if (is_sst()) {
            // Keep every step until the readers take it, as CAPIO keeps a file in memory: a slow
            // reader never blocks the writer.
            io.SetParameter("QueueLimit", "0");
            io.SetParameter("RendezvousReaderCount", std::to_string(o.readers));
        }
        variable_ = io.DefineVariable<char>("data", {chunk_.size()}, {0}, {chunk_.size()});
        engine_   = io.Open(name, adios2::Mode::Write);
    }

    // Sends a step each time --step bytes have come in.
    void write(const char *data, std::size_t len) {
        while (len > 0) {
            const std::size_t n = std::min(len, chunk_.size() - used_);
            std::memcpy(chunk_.data() + used_, data, n);
            used_ += n;
            data += n;
            len -= n;
            if (used_ == chunk_.size()) {
                send();
            }
        }
    }

    void close() {
        if (used_ > 0) {
            send();
        }
        engine_.Close();
    }

  private:
    void send() {
        variable_.SetShape({used_});
        variable_.SetSelection({{0}, {used_}});
        engine_.BeginStep();
        engine_.Put(variable_, chunk_.data(), adios2::Mode::Sync);
        engine_.EndStep();
        used_ = 0;
    }

    std::vector<char> chunk_;
    std::size_t used_ = 0;
    adios2::Variable<char> variable_;
    adios2::Engine engine_;
};

class Reader {
  public:
    Reader(adios2::ADIOS &adios, const std::string &name)
        : name_(name), io_(declare_stream(adios, "read " + name)),
          engine_(io_.Open(name, adios2::Mode::Read)) {}

    // Calls take(data, len) on the stream in --window pieces and returns the bytes read.
    template <typename Take> std::int64_t drain(std::int64_t window, Take take) {
        std::int64_t total = 0, pending = 0;
        std::vector<char> data, piece(static_cast<std::size_t>(window));
        while (engine_.BeginStep() == adios2::StepStatus::OK) {
            auto variable         = io_.InquireVariable<char>("data");
            const std::size_t len = variable.Shape()[0];
            variable.SetSelection({{0}, {len}});
            data.resize(len);
            engine_.Get(variable, data.data(), adios2::Mode::Sync);
            engine_.EndStep();
            total += static_cast<std::int64_t>(len);
            // windows may cross steps
            for (std::size_t at = 0; at < len;) {
                const auto n = std::min<std::size_t>(len - at, window - pending);
                if (pending == 0 && n == static_cast<std::size_t>(window)) {
                    take(data.data() + at, n);
                } else {
                    std::memcpy(piece.data() + pending, data.data() + at, n);
                    pending += static_cast<std::int64_t>(n);
                    if (pending == window) {
                        take(piece.data(), static_cast<std::size_t>(window));
                        pending = 0;
                    }
                }
                at += n;
            }
        }
        if (pending > 0) {
            take(piece.data(), static_cast<std::size_t>(pending));
        }
        engine_.Close();
        return total;
    }

    void check(std::int64_t got, std::int64_t expected) const {
        if (got != expected) {
            std::cout << "ERROR: short read on " << name_ << ": " << got << " of " << expected
                      << " bytes" << std::endl;
            std::exit(EXIT_FAILURE);
        }
    }

  private:
    std::string name_;
    adios2::IO io_;
    adios2::Engine engine_;
};

inline void report(std::int64_t read, std::int64_t written,
                   std::chrono::steady_clock::time_point begin) {
    std::cout << "IO bytes: read=" << read << " written=" << written << std::endl
              << "Execution elapsed time: " << micros_since(begin) << "[µs]" << std::endl;
}

} // namespace stream
