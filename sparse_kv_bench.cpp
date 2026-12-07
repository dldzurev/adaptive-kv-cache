
/*
 * Sparse KV cache: real inference proof of concept.
 *
 * Hypothesis:
 * Later tokens are more expensive to recompute because
 * they attend to a longer history. Retaining those KV
 * states may be more valuable than retaining early ones.
 *
 * Compare conventional prefix caching against sparse
 * retention using identical persistent cache budgets.
 *
 * All computation runs through llama.cpp on Apple Silicon.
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

// Number of previously processed tokens.
constexpr int PAST = 4096;

// Both policies retain exactly this many tokens.
constexpr int KEEP = 2048;

// Sparse policy retains a small head and a large tail.
constexpr int ANCHOR = 512;


// --------------------------------------------------
// Actual LLM inference
//
// Process selected tokens at their original positions.
// Keeping the original positions is essential for
// positional embeddings and causal attention.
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

    // GPU computation can be asynchronous.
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
// Sequence 1: temporary storage for preserved tail KV.
//
// By using a shared KV buffer, we attempt to preserve
// the tail through logical ownership changes rather
// than physically copying its tensor data.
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
        // Keep positions [0, KEEP).
        if (!llama_memory_seq_rm(mem, 0, KEEP, -1)) {
            throw std::runtime_error(
                "Head eviction failed"
            );
        }

        // Recompute the missing suffix.
        evaluate(ctx, tokens, KEEP, PAST);

    } else if (mode == "sparse") {

        int tail_length = KEEP - ANCHOR;
        int tail_start = PAST - tail_length;

        // Preserve the expensive tail under sequence 1.
        llama_memory_seq_cp(
            mem, 0, 1, tail_start, PAST
        );

        // Remove everything after the retained head
        // from the active sequence.
        if (!llama_memory_seq_rm(mem, 0, ANCHOR, -1)) {
            throw std::runtime_error(
                "Sparse eviction failed"
            );
        }

        // Verify that the expected ranges survived.
        if (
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

        // Restore the preserved tail to sequence 0.
        llama_memory_seq_cp(
            mem, 1, 0, tail_start, PAST
        );

        // Remove the temporary sequence ownership.
        if (!llama_memory_seq_rm(mem, 1, -1, -1)) {
            throw std::runtime_error(
                "Temporary sequence cleanup failed"
            );
        }

        if (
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

    // Compute one additional token to obtain predictions
    // using the reconstructed KV cache.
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
// Compare every output logit, not just the generated
// token. This detects silent errors that could otherwise
// make a faster implementation appear successful.
// --------------------------------------------------

void compare(
    const Result& reference,
    const Result& trial
) {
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

    double rmse = std::sqrt(
        squared_error / reference.logits.size()
    );

    std::cout
        << " | top-1 match: "
        << (argmax(reference.logits) ==
            argmax(trial.logits) ? "YES" : "NO")
        << " | max error: " << max_error
        << " | RMSE: " << rmse;
}


// --------------------------------------------------
// Benchmark entry point
// --------------------------------------------------

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr
            << "Usage: sparse_kv_bench MODEL.gguf\n";
        return 1;
    }

    ggml_backend_load_all();
    llama_backend_init();

    auto mp = llama_model_default_params();

    // Request GPU acceleration for all supported layers.
    mp.n_gpu_layers = 999;

    llama_model* model =
        llama_model_load_from_file(argv[1], mp);

    if (!model) {
        return 1;
    }

    auto cp = llama_context_default_params();

    cp.n_ctx = 8192;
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

    // Reproducible source-code-like input.
    std::string text;

    for (int i = 0; i < 2000; ++i) {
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

    std::cout << std::fixed << std::setprecision(5);

    // Warm up GPU computation before timing.
    std::cout << "\nWarming up..." << std::endl;
    evaluate(ctx, tokens, 0, BATCH, true);

    std::cout
        << "\nPrompt tokens: " << tokens.size()
        << "\nRetained tokens: " << KEEP
        << "\nBatch size: " << BATCH
        << "\n" << std::endl;

    // Obtain the correct result without cache reuse.
    Result cold = run(ctx, tokens, vocab_size, "cold");

    std::cout
        << "Cold: " << cold.milliseconds
        << " ms\n" << std::endl;

    std::vector<double> head_times;
    std::vector<double> sparse_times;

    // Alternate execution order to reduce timing bias.
    for (int repeat = 0; repeat < 2; ++repeat) {

        std::vector<std::string> modes =
            repeat == 0
            ? std::vector<std::string>{"head", "sparse"}
            : std::vector<std::string>{"sparse", "head"};

        for (const auto& mode : modes) {

            Result result =
                run(ctx, tokens, vocab_size, mode);

            std::cout
                << mode << ": "
                << result.milliseconds << " ms";

            compare(cold, result);

            std::cout << std::endl;

            if (mode == "head") {
                head_times.push_back(result.milliseconds);
            } else {
                sparse_times.push_back(result.milliseconds);
            }
        }
    }

    double head_avg =
        (head_times[0] + head_times[1]) / 2;

    double sparse_avg =
        (sparse_times[0] + sparse_times[1]) / 2;

    std::cout
        << "\nMean head latency: " << head_avg << " ms"
        << "\nMean sparse latency: " << sparse_avg << " ms"
        << "\nLatency reduction: "
        << 100 * (1 - sparse_avg / head_avg) << "%"
        << "\nSpeedup: " << head_avg / sparse_avg << "x"
        << std::endl;

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    return 0;
}
