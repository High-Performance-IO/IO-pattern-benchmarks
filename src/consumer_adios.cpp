// consumer of IO-pattern-benchmarks, reading its files as ADIOS2 SST streams.
#include <memory>

#include "adios_stream.h"

int main(int argc, char **argv) {
    const auto begin = std::chrono::steady_clock::now();
    const auto o     = stream::parse(argc, argv, "consumer_adios", false);

    adios2::ADIOS adios;
    // Join every stream before reading the first: a fan-in writer starts only once its reader is
    // there, so opening them one at a time would run the middle stages one after another.
    std::vector<std::unique_ptr<stream::Reader>> readers;
    for (int module = 0; module < o.modules; module++) {
        for (int i = 0; i < o.count; i++) {
            const auto name = stream::name_of(o.output, o.output.find("%d") != o.output.rfind("%d") ? module : -1, i);
            readers.push_back(std::make_unique<stream::Reader>(adios, name));
        }
    }

    std::int64_t read = 0;
    for (auto &reader : readers) {
        const auto got = reader->drain(o.window, [&](const char *data, std::size_t len) {
            djb2::hash_chunks(data, len, o.compute);
        });
        reader->check(got, o.size);
        read += got;
    }
    stream::report(read, 0, begin);
}
