#include "mlp.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace train_bench {

MlpModel::MlpModel(int d, int h, int c)
    : features(d),
      hidden(h),
      classes(c),
      w1(product(d, h), 0.0f),
      b1(h, 0.0f),
      w2(product(h, c), 0.0f),
      b2(c, 0.0f) {}

void MlpModel::init_weights(std::uint32_t seed) {
    // Kaiming-like uniform scale: sqrt(6 / fan_in) for ReLU hidden layer,
    // Xavier-like uniform scale: sqrt(6 / (fan_in + fan_out)) for logits layer.
    const float scale1 = std::sqrt(6.0f / static_cast<float>(features));
    const float scale2 = std::sqrt(6.0f / static_cast<float>(hidden + classes));

    for (std::size_t i = 0; i < w1.size(); ++i) {
        const auto s = seed ^ static_cast<std::uint32_t>((i + 1U) * 0x45d9f3bU);
        w1[i] = (uniform01(s) * 2.0f - 1.0f) * scale1;
    }
    std::fill(b1.begin(), b1.end(), 0.0f);

    for (std::size_t i = 0; i < w2.size(); ++i) {
        const auto s = (seed ^ 0x9e3779b9U) ^ static_cast<std::uint32_t>((i + 1U) * 0x27d4eb2dU);
        w2[i] = (uniform01(s) * 2.0f - 1.0f) * scale2;
    }
    std::fill(b2.begin(), b2.end(), 0.0f);
}

void MlpModel::init_momentum() {
    vw1.assign(w1.size(), 0.0f);
    vb1.assign(b1.size(), 0.0f);
    vw2.assign(w2.size(), 0.0f);
    vb2.assign(b2.size(), 0.0f);
}

BatchMetrics MlpModel::train_batch(const float* records,
                                   int count,
                                   float lr,
                                   float momentum,
                                   float weight_decay,
                                   int threads) {
    const int D = features;
    const int H = hidden;
    const int C = classes;
    const std::size_t stride = static_cast<std::size_t>(D) + 1U;

    std::vector<float> a1(product(count, H));
    std::vector<float> dz2(product(count, C));
    std::vector<float> dz1(product(count, H));

    double loss_sum = 0.0;
    std::size_t correct = 0;
    const float inv_batch = 1.0f / static_cast<float>(count);

    // 1. Forward pass + Softmax + Cross-Entropy gradient dZ2
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : loss_sum, correct) if (threads > 1) num_threads(threads)
#endif
    for (int n = 0; n < count; ++n) {
        const float* x = records + static_cast<std::size_t>(n) * stride;
        const int label = static_cast<int>(x[D] + 0.5f);
        if (label < 0 || label >= C) {
            continue;
        }

        float* h_out = a1.data() + static_cast<std::size_t>(n) * H;
        for (int h = 0; h < H; ++h) {
            h_out[h] = b1[h];
        }
        for (int d = 0; d < D; ++d) {
            const float xd = x[d];
            const float* w1_row = w1.data() + static_cast<std::size_t>(d) * H;
            for (int h = 0; h < H; ++h) {
                h_out[h] += xd * w1_row[h];
            }
        }
        for (int h = 0; h < H; ++h) {
            h_out[h] = h_out[h] > 0.0f ? h_out[h] : 0.0f;
        }

        float* logits = dz2.data() + static_cast<std::size_t>(n) * C;
        float max_logit = b2[0];
        for (int c = 0; c < C; ++c) {
            logits[c] = b2[c];
        }
        for (int h = 0; h < H; ++h) {
            const float ah = h_out[h];
            if (ah == 0.0f) {
                continue;
            }
            const float* w2_row = w2.data() + static_cast<std::size_t>(h) * C;
            for (int c = 0; c < C; ++c) {
                logits[c] += ah * w2_row[c];
            }
        }

        int best_class = 0;
        max_logit = logits[0];
        for (int c = 1; c < C; ++c) {
            if (logits[c] > max_logit) {
                max_logit = logits[c];
                best_class = c;
            }
        }
        if (best_class == label) {
            ++correct;
        }

        float exp_sum = 0.0f;
        for (int c = 0; c < C; ++c) {
            logits[c] = std::exp(logits[c] - max_logit);
            exp_sum += logits[c];
        }
        const float inv_sum = 1.0f / exp_sum;
        const float prob_true = std::max(1.0e-12f, logits[label] * inv_sum);
        loss_sum += -std::log(static_cast<double>(prob_true));

        for (int c = 0; c < C; ++c) {
            const float prob = logits[c] * inv_sum;
            const float target = (c == label) ? 1.0f : 0.0f;
            logits[c] = (prob - target) * inv_batch;
        }

        // Backpropagate through ReLU into dZ1[n, :] using current W2
        float* dz1_row = dz1.data() + static_cast<std::size_t>(n) * H;
        for (int h = 0; h < H; ++h) {
            if (h_out[h] <= 0.0f) {
                dz1_row[h] = 0.0f;
                continue;
            }
            const float* w2_row = w2.data() + static_cast<std::size_t>(h) * C;
            float grad = 0.0f;
            for (int c = 0; c < C; ++c) {
                grad += logits[c] * w2_row[c];
            }
            dz1_row[h] = grad;
        }
    }

    // 2. Accumulate parameter gradients (deterministic order regardless of thread count)
    std::vector<float> dw2(w2.size(), 0.0f);
    std::vector<float> db2(C, 0.0f);
    for (int n = 0; n < count; ++n) {
        const float* h_out = a1.data() + static_cast<std::size_t>(n) * H;
        const float* dz2_row = dz2.data() + static_cast<std::size_t>(n) * C;
        for (int c = 0; c < C; ++c) {
            db2[c] += dz2_row[c];
        }
        for (int h = 0; h < H; ++h) {
            const float ah = h_out[h];
            if (ah == 0.0f) {
                continue;
            }
            float* dw2_row = dw2.data() + static_cast<std::size_t>(h) * C;
            for (int c = 0; c < C; ++c) {
                dw2_row[c] += ah * dz2_row[c];
            }
        }
    }

    std::vector<float> dw1(w1.size(), 0.0f);
    std::vector<float> db1(H, 0.0f);
    for (int n = 0; n < count; ++n) {
        const float* dz1_row = dz1.data() + static_cast<std::size_t>(n) * H;
        for (int h = 0; h < H; ++h) {
            db1[h] += dz1_row[h];
        }
    }

    // Parallelize dW1 accumulation across feature rows d (conflict-free, deterministic!)
#ifdef _OPENMP
#pragma omp parallel for if (threads > 1) num_threads(threads)
#endif
    for (int d = 0; d < D; ++d) {
        float* dw1_row = dw1.data() + static_cast<std::size_t>(d) * H;
        for (int n = 0; n < count; ++n) {
            const float xd = records[static_cast<std::size_t>(n) * stride + d];
            if (xd == 0.0f) {
                continue;
            }
            const float* dz1_row = dz1.data() + static_cast<std::size_t>(n) * H;
            for (int h = 0; h < H; ++h) {
                dw1_row[h] += xd * dz1_row[h];
            }
        }
    }

    // 3. SGD + Momentum + L2 weight decay update
    if (vw1.size() != w1.size()) {
        init_momentum();
    }
    for (std::size_t i = 0; i < w1.size(); ++i) {
        const float g = dw1[i] + weight_decay * w1[i];
        vw1[i] = momentum * vw1[i] - lr * g;
        w1[i] += vw1[i];
    }
    for (int h = 0; h < H; ++h) {
        vb1[h] = momentum * vb1[h] - lr * db1[h];
        b1[h] += vb1[h];
    }
    for (std::size_t i = 0; i < w2.size(); ++i) {
        const float g = dw2[i] + weight_decay * w2[i];
        vw2[i] = momentum * vw2[i] - lr * g;
        w2[i] += vw2[i];
    }
    for (int c = 0; c < C; ++c) {
        vb2[c] = momentum * vb2[c] - lr * db2[c];
        b2[c] += vb2[c];
    }

    return BatchMetrics{loss_sum, correct};
}

BatchMetrics MlpModel::evaluate_batch(const float* inputs,
                                      const std::uint8_t* labels,
                                      int count,
                                      int threads) const {
    const int D = features;
    const int H = hidden;
    const int C = classes;

    double loss_sum = 0.0;
    std::size_t correct = 0;

#ifdef _OPENMP
#pragma omp parallel for reduction(+ : loss_sum, correct) if (threads > 1) num_threads(threads)
#endif
    for (int n = 0; n < count; ++n) {
        const float* x = inputs + static_cast<std::size_t>(n) * D;
        const int label = static_cast<int>(labels[n]);

        std::vector<float> h_out(b1.begin(), b1.end());
        for (int d = 0; d < D; ++d) {
            const float xd = x[d];
            const float* w1_row = w1.data() + static_cast<std::size_t>(d) * H;
            for (int h = 0; h < H; ++h) {
                h_out[h] += xd * w1_row[h];
            }
        }
        for (int h = 0; h < H; ++h) {
            h_out[h] = h_out[h] > 0.0f ? h_out[h] : 0.0f;
        }

        std::vector<float> logits(b2.begin(), b2.end());
        for (int h = 0; h < H; ++h) {
            const float ah = h_out[h];
            if (ah == 0.0f) {
                continue;
            }
            const float* w2_row = w2.data() + static_cast<std::size_t>(h) * C;
            for (int c = 0; c < C; ++c) {
                logits[c] += ah * w2_row[c];
            }
        }

        int best_class = 0;
        float max_logit = logits[0];
        for (int c = 1; c < C; ++c) {
            if (logits[c] > max_logit) {
                max_logit = logits[c];
                best_class = c;
            }
        }
        if (best_class == label) {
            ++correct;
        }

        float exp_sum = 0.0f;
        for (int c = 0; c < C; ++c) {
            logits[c] = std::exp(logits[c] - max_logit);
            exp_sum += logits[c];
        }
        if (label >= 0 && label < C) {
            const float prob_true = std::max(1.0e-12f, logits[label] / exp_sum);
            loss_sum += -std::log(static_cast<double>(prob_true));
        }
    }

    return BatchMetrics{loss_sum, correct};
}

void MlpModel::write_checkpoint(int fd,
                                std::uint32_t epoch,
                                std::uint32_t train_samples,
                                float train_loss,
                                float train_accuracy,
                                Stats& stats) const {
    CheckpointHeader header;
    header.magic = 0x4D4C5031U;
    header.epoch = epoch;
    header.features = static_cast<std::uint32_t>(features);
    header.hidden = static_cast<std::uint32_t>(hidden);
    header.classes = static_cast<std::uint32_t>(classes);
    header.train_samples = train_samples;
    header.train_loss = train_loss;
    header.train_accuracy = train_accuracy;

    write_all(fd, &header, sizeof(header), stats);
    write_all(fd, w1.data(), w1.size() * sizeof(float), stats);
    write_all(fd, b1.data(), b1.size() * sizeof(float), stats);
    write_all(fd, w2.data(), w2.size() * sizeof(float), stats);
    write_all(fd, b2.data(), b2.size() * sizeof(float), stats);
}

CheckpointHeader MlpModel::read_checkpoint(int fd,
                                           Stats& stats,
                                           bool retry_eof,
                                           int timeout_ms,
                                           const std::string& path) {
    CheckpointHeader header;
    read_exact_or_throw(fd, &header, sizeof(header), stats, retry_eof, timeout_ms, path);
    if (header.magic != 0x4D4C5031U) {
        throw std::runtime_error("invalid model checkpoint magic in " + path);
    }
    if (static_cast<int>(header.features) != features ||
        static_cast<int>(header.hidden) != hidden ||
        static_cast<int>(header.classes) != classes) {
        throw std::runtime_error(
            "checkpoint dimensions (" + std::to_string(header.features) + "x" +
            std::to_string(header.hidden) + "x" + std::to_string(header.classes) +
            ") do not match expected (" + std::to_string(features) + "x" +
            std::to_string(hidden) + "x" + std::to_string(classes) + ")");
    }
    read_exact_or_throw(
        fd, w1.data(), w1.size() * sizeof(float), stats, retry_eof, timeout_ms, path);
    read_exact_or_throw(
        fd, b1.data(), b1.size() * sizeof(float), stats, retry_eof, timeout_ms, path);
    read_exact_or_throw(
        fd, w2.data(), w2.size() * sizeof(float), stats, retry_eof, timeout_ms, path);
    read_exact_or_throw(
        fd, b2.data(), b2.size() * sizeof(float), stats, retry_eof, timeout_ms, path);
    return header;
}

} // namespace train_bench
