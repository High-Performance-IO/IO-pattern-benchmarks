#pragma once

#include "common.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace train_bench {

// Fixed-size binary header preceding each streamed model checkpoint.
struct CheckpointHeader {
    std::uint32_t magic = 0x4D4C5031U; // "MLP1"
    std::uint32_t epoch = 0;
    std::uint32_t features = 0;
    std::uint32_t hidden = 0;
    std::uint32_t classes = 0;
    std::uint32_t train_samples = 0;
    float train_loss = 0.0f;
    float train_accuracy = 0.0f;
};

struct BatchMetrics {
    double loss_sum = 0.0;
    std::size_t correct = 0;
};

// Two-layer MLP classifier:
//   Input (D) -> Linear(D, H) + ReLU -> Linear(H, C) + Softmax -> Cross-Entropy
// Weights are stored in row-major [fan_in, fan_out] order so inner loops over
// fan_out vectorize cleanly under -O3 (AVX2 FMA).
struct MlpModel {
    int features = 0;
    int hidden = 0;
    int classes = 0;

    std::vector<float> w1; // [features * hidden]
    std::vector<float> b1; // [hidden]
    std::vector<float> w2; // [hidden * classes]
    std::vector<float> b2; // [classes]

    // Momentum velocity buffers (only allocated during training).
    std::vector<float> vw1;
    std::vector<float> vb1;
    std::vector<float> vw2;
    std::vector<float> vb2;

    MlpModel(int d, int h, int c);

    void init_weights(std::uint32_t seed);
    void init_momentum();

    // Trains on one mini-batch packed as [count * (features + 1)] floats,
    // where each row is [x_0, ..., x_{D-1}, float(label)].
    BatchMetrics train_batch(const float* records,
                             int count,
                             float lr,
                             float momentum,
                             float weight_decay,
                             int threads = 1);

    // Evaluates forward pass on contiguous features [count * features] and uint8 labels [count].
    BatchMetrics evaluate_batch(const float* inputs,
                                const std::uint8_t* labels,
                                int count,
                                int threads = 1) const;

    void write_checkpoint(int fd,
                          std::uint32_t epoch,
                          std::uint32_t train_samples,
                          float train_loss,
                          float train_accuracy,
                          Stats& stats) const;

    CheckpointHeader read_checkpoint(int fd,
                                     Stats& stats,
                                     bool retry_eof,
                                     int timeout_ms,
                                     const std::string& path);
};

} // namespace train_bench
