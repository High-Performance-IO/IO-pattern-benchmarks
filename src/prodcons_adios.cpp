// prodcons of IO-pattern-benchmarks, streaming its files through ADIOS2 SST.
#include "adios_stream.h"

int main(int argc, char **argv) {
    const auto begin = std::chrono::steady_clock::now();
    const auto o     = stream::parse(argc, argv, "prodcons_adios", true);

    adios2::ADIOS adios;
    std::int64_t read = 0, written = 0;
    for (int i = 0; i < o.count; i++) {
        // input first: the writer upstream waits for this reader before anything can flow
        stream::Reader reader(adios, stream::name_of(o.input, -1, i));
        stream::Writer writer(adios, stream::name_of(o.output, -1, i), o);
        const auto got = reader.drain(o.window, [&](const char *data, std::size_t len) {
            djb2::hash_chunks(data, len, o.compute);
            writer.write(data, len);
        });
        reader.check(got, o.size);
        writer.close();
        read += got;
        written += o.size;
    }
    stream::report(read, written, begin);
}
