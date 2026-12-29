#include "common.hpp"
#include "mlp.hpp"

#include <algorithm>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace train_bench;

void run_validate(int argc, char** argv) {
    const auto start = Clock::now();
    Options options(argc, argv);
    const std::string model_input_path = options.get("model-input");
    const std::string images_path = options.get("images");
    const std::string labels_path = options.get("labels");
    const int samples = options.positive("samples");
    const int features = options.positive("features");
    const int hidden = options.positive_or("hidden", 128);
    const int classes = options.positive_or("classes", 10);
    const int checkpoints = options.positive_or("checkpoints", 5);
    const int batch_size = options.positive_or("batch-size", 256);
    const auto norm_mean = static_cast<float>(options.real_or("norm-mean", 0.1307));
    const auto norm_std = static_cast<float>(options.real_or("norm-std", 0.3081));
    const double min_accuracy = options.real_or("min-accuracy", 0.0);
    const int threads = options.positive_or("threads", 1);
    const int timeout_ms = options.nonnegative_or("io-timeout-ms", 120000);
    if (norm_std <= 0.0f) {
        throw std::runtime_error("--norm-std must be positive");
    }
    const float inv_std = 1.0f / norm_std;

    Stats stats;
    // Open model stream first so Capio registers validate as consumer immediately.
    int model_fd = open_read(model_input_path);
    int img_fd = -1;
    int lbl_fd = -1;

    try {
        // Load and normalize the validation set while train is computing Epoch 1.
        img_fd = open_read(images_path);
        lbl_fd = open_read(labels_path);

        const IdxImageHeader img_hdr =
            read_idx_image_header(img_fd, stats, false, timeout_ms, images_path);
        const std::uint32_t lbl_count =
            read_idx_label_header(lbl_fd, stats, false, timeout_ms, labels_path);

        if (static_cast<int>(img_hdr.features()) != features) {
            throw std::runtime_error("validation IDX feature count (" +
                                     std::to_string(img_hdr.features()) +
                                     ") does not match --features " + std::to_string(features));
        }
        if (static_cast<int>(img_hdr.count) < samples || static_cast<int>(lbl_count) < samples) {
            throw std::runtime_error("validation IDX dataset has fewer samples than --samples " +
                                     std::to_string(samples));
        }

        std::vector<std::uint8_t> raw_images(product(static_cast<std::size_t>(samples), features));
        std::vector<std::uint8_t> val_labels(static_cast<std::size_t>(samples));

        read_exact_or_throw(
            img_fd, raw_images.data(), raw_images.size(), stats, false, timeout_ms, images_path);
        read_exact_or_throw(
            lbl_fd, val_labels.data(), val_labels.size(), stats, false, timeout_ms, labels_path);
        close_fd(img_fd);
        img_fd = -1;
        close_fd(lbl_fd);
        lbl_fd = -1;

        const auto norm_start = Clock::now();
        std::vector<float> val_features(raw_images.size());
        for (std::size_t i = 0; i < raw_images.size(); ++i) {
            val_features[i] = normalize_pixel(raw_images[i], norm_mean, inv_std);
        }
        raw_images.clear();
        raw_images.shrink_to_fit();
        stats.compute_ms +=
            std::chrono::duration<double, std::milli>(Clock::now() - norm_start).count();

        MlpModel model(features, hidden, classes);
        double final_loss = 0.0;
        double final_accuracy = 0.0;

        for (int ckpt = 1; ckpt <= checkpoints; ++ckpt) {
            const CheckpointHeader hdr =
                model.read_checkpoint(model_fd, stats, true, timeout_ms, model_input_path);

            const auto eval_start = Clock::now();
            double total_loss = 0.0;
            std::size_t total_correct = 0;
            for (int base = 0; base < samples; base += batch_size) {
                const int count = std::min(batch_size, samples - base);
                const BatchMetrics bm = model.evaluate_batch(
                    val_features.data() + static_cast<std::size_t>(base) * features,
                    val_labels.data() + base,
                    count,
                    threads);
                total_loss += bm.loss_sum;
                total_correct += bm.correct;
            }
            stats.compute_ms +=
                std::chrono::duration<double, std::milli>(Clock::now() - eval_start).count();

            final_loss = total_loss / static_cast<double>(samples);
            final_accuracy = static_cast<double>(total_correct) / static_cast<double>(samples);

            std::cout << std::fixed << std::setprecision(4)
                      << "VALIDATE checkpoint=" << ckpt << "/" << checkpoints
                      << " epoch=" << hdr.epoch
                      << " val_loss=" << final_loss
                      << " val_accuracy=" << final_accuracy
                      << " train_loss=" << hdr.train_loss
                      << " train_accuracy=" << hdr.train_accuracy << '\n';
        }

        close_fd(model_fd);
        model_fd = -1;

        std::cout << std::fixed << std::setprecision(4)
                  << "VALIDATION checkpoints=" << checkpoints
                  << " samples=" << samples
                  << " final_loss=" << final_loss
                  << " final_accuracy=" << final_accuracy << '\n';

        if (final_accuracy < min_accuracy) {
            throw std::runtime_error("final validation accuracy " +
                                     std::to_string(final_accuracy) +
                                     " is below required --min-accuracy " +
                                     std::to_string(min_accuracy));
        }
    } catch (...) {
        close_noexcept(model_fd);
        close_noexcept(img_fd);
        close_noexcept(lbl_fd);
        throw;
    }

    print_metrics("validate", start, stats);
}

void usage() {
    std::cout << "usage: validate --model-input PATH --images PATH --labels PATH "
                 "--samples N --features D [--hidden H] [--classes C] "
                 "[--checkpoints K] [--batch-size B] [--norm-mean M] [--norm-std S] "
                 "[--min-accuracy A] [--threads T] [--io-timeout-ms MS]\n";
}

} // namespace

int main(int argc, char** argv) {
    return train_bench::run_main(argc, argv, run_validate, usage);
}
