/*
 * Sparse KV Cache - Hardware Benchmark
 *
 * Compare conventional prefix caching against sparse
 * KV retention using identical persistent cache budgets.
 *
 * Hypothesis:
 * Later tokens are more expensive to recompute because
 * they attend to a longer history. Preserving their KV
 * states may reduce overall inference latency.
 *
 * We use llama.cpp's existing sequence management API
 * to reconstruct missing KV states without modifying
 * the inference engine or writing custom GPU kernels.
 */

#include "llama.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

constexpr int BATCH = 512;

// Configurable benchmark parameters.
int PAST = 4096;
int KEEP = 2048;
int ANCHOR = 512;


// --------------------------------------------------
// Actual LLM inference
//
// Process selected tokens at their original positions.
// Preserving positions is essential for positional
// embeddings and causal attention.
// --------------------------------------------------

void evaluate(
    llama_context* ctx,
    const std::vector<llama_token>& tokens,
    int begin,
    int end,
    bool output_last = false
) {
    llama_batch batch = llama_batch_init(BATCH, 0, 1);

    for (int start = begin; start < end; start += BATCH) {
        int count = std::min(BATCH, end - start);

        batch.n_tokens = count;

        for (int i = 0; i < count; ++i) {
            int pos = start + i;

            batch.token[i] = tokens[pos];
            batch.pos[i] = pos;

            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;

            batch.logits[i] =
                output_last && pos == end - 1;
        }

        int status = llama_decode(ctx, batch);

        if (status != 0) {
            llama_batch_free(batch);

            throw std::runtime_error(
                "Decode failed: " + std::to_string(status)
            );
        }
    }

    // GPU computation may be asynchronous.
    // Wait for completion before measuring latency.
    llama_synchronize(ctx);

    llama_batch_free(batch);
}


struct Result {
    double milliseconds;
    std::vector<float> logits;
};


// --------------------------------------------------
// Cache retention experiment
//
// Sequence 0: active inference sequence.
// Sequence 1: temporary ownership of preserved tail KV.
//
// Both sequences share a unified KV buffer, allowing
// us to preserve cached states through logical ownership
// changes rather than explicitly copying their tensors.
// --------------------------------------------------

Result run(
    llama_context* ctx,
    const std::vector<llama_token>& tokens,
    int vocab_size,
    const std::string& mode
) {
    auto mem = llama_get_memory(ctx);

    // Reset cache metadata between experiments.
    llama_memory_clear(mem, false);

    // Populate the original cache.
    // This represents an earlier completed request
    // and is excluded from measured repair latency.
    if (mode != "cold") {
        evaluate(ctx, tokens, 0, PAST);
    }

    auto start = Clock::now();

    if (mode == "head") {

        // Conventional prefix caching:
        // Retain positions [0, KEEP).
        if (!llama_memory_seq_rm(mem, 0, KEEP, -1)) {
            throw std::runtime_error(
                "Head eviction failed"
            );
        }

        // Verify the retained prefix.
        if (
            llama_memory_seq_pos_min(mem, 0) != 0 ||
            llama_memory_seq_pos_max(mem, 0) != KEEP - 1
        ) {
            throw std::runtime_error(
                "Unexpected retained prefix positions"
            );
        }

        // Recompute the missing suffix.
        evaluate(ctx, tokens, KEEP, PAST);

    } else if (mode == "sparse") {

        int tail_length = KEEP - ANCHOR;
        int tail_start = PAST - tail_length;

        // Give the expensive tail an additional
        // sequence ID so it survives eviction.
        llama_memory_seq_cp(
            mem, 0, 1, tail_start, PAST
        );

        // Remove everything after the retained head
        // from the active sequence.
        //
        // Tail KV states remain resident because
        // sequence 1 still owns them.
        if (!llama_memory_seq_rm(mem, 0, ANCHOR, -1)) {
            throw std::runtime_error(
                "Sparse eviction failed"
            );
        }

        // Verify that the intended regions survived.
        if (
            llama_memory_seq_pos_min(mem, 0) != 0 ||
            llama_memory_seq_pos_max(mem, 0) != ANCHOR - 1 ||
            llama_memory_seq_pos_min(mem, 1) != tail_start ||
            llama_memory_seq_pos_max(mem, 1) != PAST - 1
        ) {
            throw std::runtime_error(
                "Unexpected retained KV positions"
            );
        }

        // Reconstruct only the missing middle.
        // Sequence 1 remains isolated during this step.
        evaluate(ctx, tokens, ANCHOR, tail_start);

        // Restore the preserved tail to sequence 0
        // without changing its original positions.
        llama_memory_seq_cp(
            mem, 1, 0, tail_start, PAST
        );

        // Remove temporary sequence ownership.
        if (!llama_memory_seq_rm(mem, 1, -1, -1)) {
            throw std::runtime_error(
                "Temporary sequence cleanup failed"
            );
        }

        // Verify that the full context was restored.
        if (
            llama_memory_seq_pos_min(mem, 0) != 0 ||
            llama_memory_seq_pos_max(mem, 0) != PAST - 1 ||
            llama_memory_seq_pos_max(mem, 1) != -1
        ) {
            throw std::runtime_error(
                "Unexpected restored KV positions"
            );
        }

    } else if (mode == "cold") {

        // Reference: no cached computations.
        evaluate(ctx, tokens, 0, PAST);

    } else {
        throw std::runtime_error("Unknown mode");
    }

    // Evaluate one additional token to obtain model
    // predictions using the reconstructed KV cache.
    evaluate(ctx, tokens, PAST, PAST + 1, true);

    const float* logits = llama_get_logits_ith(ctx, -1);

    if (!logits) {
        throw std::runtime_error("Missing output logits");
    }

    auto end = Clock::now();

    double ms =
        std::chrono::duration<double, std::milli>(
            end - start
        ).count();

    return {
        ms,
        std::vector<float>(logits, logits + vocab_size)
    };
}


// --------------------------------------------------
// Numerical correctness validation
//
// Compare every output logit, not just the predicted
// token. This detects silent cache corruption that
// could otherwise make an invalid optimization appear
// successful.
// --------------------------------------------------

struct Accuracy {
    bool top1_match;
    double max_error;
    double rmse;
};


Accuracy compare(
    const Result& reference,
    const Result& trial
) {
    if (
        reference.logits.empty() ||
        reference.logits.size() != trial.logits.size()
    ) {
        throw std::runtime_error("Invalid logit dimensions");
    }

    double max_error = 0;
    double squared_error = 0;

    for (size_t i = 0; i < reference.logits.size(); ++i) {

        double error =
            double(reference.logits[i]) - trial.logits[i];

        if (!std::isfinite(error)) {
            throw std::runtime_error(
                "Non-finite logit error"
            );
        }

        max_error = std::max(max_error, std::abs(error));
        squared_error += error * error;
    }

    auto argmax = [](const std::vector<float>& values) {
        return std::max_element(
            values.begin(), values.end()
        ) - values.begin();
    };

    bool top1_match =
        argmax(reference.logits) == argmax(trial.logits);

    double rmse = std::sqrt(
        squared_error / reference.logits.size()
    );

    std::cout
        << " | top-1 match: "
        << (top1_match ? "YES" : "NO")
        << " | max error: " << max_error
        << " | RMSE: " << rmse;

    return {top1_match, max_error, rmse};
}


// --------------------------------------------------
// Statistical helpers
//
// Multiple repetitions help distinguish a real
// performance improvement from ordinary timing noise.
// --------------------------------------------------

double mean(const std::vector<double>& values) {
    double sum = 0;

    for (double value : values) {
        sum += value;
    }

    return sum / values.size();
}


double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());

    size_t middle = values.size() / 2;

    if (values.size() % 2 == 0) {
        return (values[middle - 1] + values[middle]) / 2;
    }

    return values[middle];
}


double stddev(const std::vector<double>& values) {
    double average = mean(values);
    double squared_sum = 0;

    for (double value : values) {
        double difference = value - average;
        squared_sum += difference * difference;
    }

    return std::sqrt(
        squared_sum / (values.size() - 1)
    );
}


// --------------------------------------------------
// Benchmark entry point
// --------------------------------------------------

int main(int argc, char** argv) {

    // Accept configurable context length and repetitions.
    if (argc < 2 || argc > 4) {
        std::cerr
            << "Usage: sparse_kv_bench MODEL.gguf "
            << "[context_tokens] [repetitions]\n";

        return 1;
    }

    if (argc >= 3) {
        PAST = std::stoi(argv[2]);
    }

    const int repetitions =
        argc >= 4 ? std::stoi(argv[3]) : 4;

    // Keep recomputation ranges batch-aligned so both
    // policies receive equally sized inference batches.
    if (
        PAST < 4096 ||
        PAST > 32768 ||
        PAST % (8 * BATCH) != 0 ||
        repetitions < 2
    ) {
        std::cerr << "Invalid benchmark parameters\n";
        return 1;
    }

    // Preserve identical cache ratios across experiments.
    KEEP = PAST / 2;
    ANCHOR = PAST / 8;

    ggml_backend_load_all();
    llama_backend_init();

    auto mp = llama_model_default_params();

    // Request GPU acceleration for all supported layers.
    mp.n_gpu_layers = 999;

    llama_model* model =
        llama_model_load_from_file(argv[1], mp);

    if (!model) {
        llama_backend_free();
        return 1;
    }

    auto cp = llama_context_default_params();

    // Allocate sufficient working space for reconstruction
    // and both logical sequences.
    //
    // Both strategies receive identical allocations.
    cp.n_ctx = 2 * PAST;
    cp.n_batch = BATCH;
    cp.n_ubatch = BATCH;
    cp.n_seq_max = 2;

    // Both logical sequences share one KV buffer.
    cp.kv_unified = true;

    llama_context* ctx = llama_init_from_model(model, cp);

    if (!ctx) {
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const llama_vocab* vocab =
        llama_model_get_vocab(model);

    int vocab_size = llama_vocab_n_tokens(vocab);

    // Generate reproducible source-code-like input.
    // This approximates coding-agent prompt contents.
    std::string text;

    for (int i = 0; i < PAST; ++i) {
        text += "record_" + std::to_string(i)
             + " = calculate_value("
             + std::to_string(i * 7) + ");\n";
    }

    int required = llama_tokenize(
        vocab, text.c_str(), text.size(),
        nullptr, 0, true, false
    );

    if (required >= 0) {
        throw std::runtime_error(
            "Unexpected tokenizer size result"
        );
    }

    std::vector<llama_token> tokens(-required);

    int actual = llama_tokenize(
        vocab, text.c_str(), text.size(),
        tokens.data(), tokens.size(), true, false
    );

    if (actual < PAST + 1) {
        throw std::runtime_error("Insufficient tokens");
    }

    tokens.resize(PAST + 1);

    // Higher precision helps reveal small logit differences.
    std::cout << std::fixed << std::setprecision(10);

    // Warm up GPU computation before benchmarking.
    std::cout << "\nWarming up GPU..." << std::endl;

    evaluate(ctx, tokens, 0, BATCH, true);

    std::cout
        << "\n========== BENCHMARK CONFIGURATION =========="
        << "\nPrompt tokens: " << tokens.size()
        << "\nRetained tokens: " << KEEP
        << "\nRecomputed tokens: " << PAST - KEEP + 1
        << "\nSparse head tokens: " << ANCHOR
        << "\nSparse tail tokens: " << KEEP - ANCHOR
        << "\nAllocated context: " << cp.n_ctx
        << "\nBatch size: " << BATCH
        << "\nRepetitions: " << repetitions
        << "\n=============================================\n"
        << std::endl;

    // Obtain reference logits without any cache reuse.
    Result cold = run(ctx, tokens, vocab_size, "cold");

    std::cout
        << "Cold: " << cold.milliseconds
        << " ms\n" << std::endl;

    // Warm both reconstruction strategies.
    // Exclude these runs from reported timings.
    std::cout
        << "Warming both strategies..."
        << std::endl;

    run(ctx, tokens, vocab_size, "head");
    run(ctx, tokens, vocab_size, "sparse");

    std::vector<double> head_times;
    std::vector<double> sparse_times;

    double head_max_error = 0;
    double sparse_max_error = 0;

    double head_max_rmse = 0;
    double sparse_max_rmse = 0;

    int head_matches = 0;
    int sparse_matches = 0;

    // Alternate execution order to reduce systematic
    // timing bias caused by temperature and GPU state.
    for (int repeat = 0; repeat < repetitions; ++repeat) {

        std::cout
            << "\nTrial " << repeat + 1
            << "/" << repetitions
            << std::endl;

        std::vector<std::string> modes =
            repeat % 2 == 0
            ? std::vector<std::string>{"head", "sparse"}
            : std::vector<std::string>{"sparse", "head"};

        for (const auto& mode : modes) {

            Result result =
                run(ctx, tokens, vocab_size, mode);

            std::cout
                << mode << ": "
                << result.milliseconds << " ms";

            Accuracy accuracy = compare(cold, result);

            std::cout << std::endl;

            if (mode == "head") {

                head_times.push_back(result.milliseconds);

                head_max_error = std::max(
                    head_max_error,
                    accuracy.max_error
                );

                head_max_rmse = std::max(
                    head_max_rmse,
                    accuracy.rmse
                );

                head_matches += accuracy.top1_match;

            } else {

                sparse_times.push_back(result.milliseconds);

                sparse_max_error = std::max(
                    sparse_max_error,
                    accuracy.max_error
                );

                sparse_max_rmse = std::max(
                    sparse_max_rmse,
                    accuracy.rmse
                );

                sparse_matches += accuracy.top1_match;
            }
        }

        double head = head_times.back();
        double sparse = sparse_times.back();

        std::cout
            << "Trial latency reduction: "
            << 100 * (1 - sparse / head)
            << "%"
            << std::endl;
    }


    // --------------------------------------------------
    // Aggregate performance results
    // --------------------------------------------------

    double head_avg = mean(head_times);
    double sparse_avg = mean(sparse_times);

    double head_median = median(head_times);
    double sparse_median = median(sparse_times);

    int sparse_wins = 0;

    for (size_t i = 0; i < head_times.size(); ++i) {
        if (sparse_times[i] < head_times[i]) {
            sparse_wins++;
        }
    }

    std::cout
        << "\n================ FINAL RESULTS ================"

        << "\n\nMean head latency: "
        << head_avg << " ms"

        << "\nMean sparse latency: "
        << sparse_avg << " ms"

        << "\nMedian head latency: "
        << head_median << " ms"

        << "\nMedian sparse latency: "
        << sparse_median << " ms"

        << "\nHead latency standard deviation: "
        << stddev(head_times) << " ms"

        << "\nSparse latency standard deviation: "
        << stddev(sparse_times) << " ms"

        << "\n\nMean latency reduction: "
        << 100 * (1 - sparse_avg / head_avg) << "%"

        << "\nMedian latency reduction: "
        << 100 * (1 - sparse_median / head_median) << "%"

        << "\nMean speedup: "
        << head_avg / sparse_avg << "x"

        << "\nSparse wins: "
        << sparse_wins << "/" << repetitions

        << "\n\n=============== CORRECTNESS ==================="

        << "\nHead top-1 matches: "
        << head_matches << "/" << repetitions

        << "\nSparse top-1 matches: "
        << sparse_matches << "/" << repetitions

        << "\nHead maximum logit error: "
        << head_max_error

        << "\nSparse maximum logit error: "
        << sparse_max_error

        << "\nHead maximum RMSE: "
        << head_max_rmse

        << "\nSparse maximum RMSE: "
        << sparse_max_rmse

        << "\n==============================================="
        << std::endl;

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    // A top-1 mismatch fails this preliminary check.
    // Full logit errors must also be examined before
    // claiming numerical equivalence.
    return (
        head_matches == repetitions &&
        sparse_matches == repetitions
    ) ? 0 : 2;
}