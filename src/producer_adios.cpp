// producer of IO-pattern-benchmarks, streaming its files through ADIOS2 SST.
#include <cstdio>

#include "adios_stream.h"

int main(int argc, char **argv) {
    const auto begin = std::chrono::steady_clock::now();
    const auto o     = stream::parse(argc, argv, "producer_adios", false);

    std::vector<char> buffer(o.window);
    auto input = std::fopen("/dev/urandom", "r");
    if (!input || std::fread(buffer.data(), o.window, 1, input) != 1) {
        std::cout << "ERROR: cannot read /dev/urandom" << std::endl;
        return EXIT_FAILURE;
    }
    std::fclose(input);

    adios2::ADIOS adios;
    std::int64_t written = 0;
    for (int i = 0; i < o.count; i++) {
        stream::Writer writer(adios, stream::name_of(o.output, -1, i), o);
        for (std::int64_t left = o.size; left > 0;) {
            const auto n = std::min(left, o.window);
            djb2::hash_chunks(buffer.data(), n, o.compute);
            writer.write(buffer.data(), n);
            left -= n;
        }
        writer.close();
        written += o.size;
    }
    stream::report(0, written, begin);
}
