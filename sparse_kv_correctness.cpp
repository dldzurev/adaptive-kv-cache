/*
 * Sparse KV Cache - Correctness Validation
 *
 * Positive controls:
 *   Valid sparse reconstruction must preserve logits.
 *
 * Negative control:
 *   Deliberately retain stale suffix KV states after
 *   modifying earlier tokens. This must produce
 *   measurably different logits.
 *
 * Tests multiple prompt contents and four consecutive
 * output positions.
 */

// Reuse the existing benchmark implementation without
// executing its benchmarking entry point.
#define main sparse_benchmark_main
#include "sparse_kv_bench.cpp"
#undef main

constexpr int PROBES = 4;

// Preliminary FP16 numerical correctness thresholds.
// These are fixed before observing the test results.
constexpr double MAX_ERROR_LIMIT = 0.01;
constexpr double RMSE_LIMIT = 0.001;

// The negative control must produce a clear difference.
constexpr double NEGATIVE_RMSE_MIN = 0.01;

using Outputs = std::vector<Result>;


// --------------------------------------------------
// Generate deterministic test prompts.
// --------------------------------------------------

std::vector<llama_token> make_prompt(
    const llama_vocab* vocab,
    bool natural_language
) {
    std::string text;

    for (int i = 0; i < PAST; ++i) {

        if (natural_language) {
            text +=
                "Observation " + std::to_string(i) +
                ": The spacecraft crossed a distant "
                "planet while collecting atmospheric "
                "measurements. The scientists compared "
                "the results with earlier observations.\n";
        } else {
            text +=
                "record_" + std::to_string(i) +
                " = calculate_value(" +
                std::to_string(i * 7) + ");\n";
        }
    }

    int required = llama_tokenize(
        vocab,
        text.c_str(),
        text.size(),
        nullptr,
        0,
        true,
        false
    );

    if (required >= 0) {
        throw std::runtime_error(
            "Unexpected tokenizer size result"
        );
    }

    std::vector<llama_token> tokens(-required);

    int actual = llama_tokenize(
        vocab,
        text.c_str(),
        text.size(),
        tokens.data(),
        tokens.size(),
        true,
        false
    );

    if (actual < PAST + PROBES) {
        throw std::runtime_error(
            "Insufficient prompt tokens"
        );
    }

    tokens.resize(PAST + PROBES);

    return tokens;
}


// --------------------------------------------------
// Capture logits from the current inference state.
// Copy immediately because the engine may reuse its
// internal output buffer on the next evaluation.
// --------------------------------------------------

Result capture_logits(
    llama_context* ctx,
    int vocab_size
) {
    const float* logits = llama_get_logits_ith(ctx, -1);

    if (!logits) {
        throw std::runtime_error("Missing logits");
    }

    return {
        0.0,
        std::vector<float>(logits, logits + vocab_size)
    };
}


// --------------------------------------------------
// Check several consecutive prediction positions.
//
// The first prediction comes from our original
// reconstruction function. Subsequent predictions
// test whether the repaired cache remains usable.
// --------------------------------------------------

Outputs collect_probes(
    llama_context* ctx,
    const std::vector<llama_token>& tokens,
    int vocab_size,
    Result first
) {
    Outputs outputs;

    outputs.push_back(std::move(first));

    for (int i = 1; i < PROBES; ++i) {

        int pos = PAST + i;

        evaluate(
            ctx, tokens, pos, pos + 1, true
        );

        outputs.push_back(
            capture_logits(ctx, vocab_size)
        );
    }

    return outputs;
}


Outputs valid_run(
    llama_context* ctx,
    const std::vector<llama_token>& tokens,
    int vocab_size,
    const std::string& mode
) {
    // Execute the exact implementation used in our
    // previous performance benchmarks.
    Result first = run(
        ctx, tokens, vocab_size, mode
    );

    return collect_probes(
        ctx, tokens, vocab_size, std::move(first)
    );
}


// --------------------------------------------------
// Negative control: intentionally INVALID KV reuse.
//
// Populate the cache using the original prompt.
//
// Recompute the middle using a modified prompt, but
// incorrectly restore the original cached suffix.
//
// Because the suffix depended on the original middle,
// those cached KV states are now stale.
//
// This is deliberately incorrect and must never be
// used as a production cache-reconstruction path.
// --------------------------------------------------

Outputs stale_sparse_run(
    llama_context* ctx,
    const std::vector<llama_token>& original,
    const std::vector<llama_token>& modified,
    int vocab_size
) {
    auto mem = llama_get_memory(ctx);

    llama_memory_clear(mem, false);

    // Populate using the OLD token history.
    evaluate(ctx, original, 0, PAST);

    int tail_length = KEEP - ANCHOR;
    int tail_start = PAST - tail_length;

    // Preserve the OLD suffix.
    llama_memory_seq_cp(
        mem, 0, 1, tail_start, PAST
    );

    if (!llama_memory_seq_rm(mem, 0, ANCHOR, -1)) {
        throw std::runtime_error(
            "Negative-control eviction failed"
        );
    }

    if (
        llama_memory_seq_pos_max(mem, 0) != ANCHOR - 1 ||
        llama_memory_seq_pos_min(mem, 1) != tail_start ||
        llama_memory_seq_pos_max(mem, 1) != PAST - 1
    ) {
        throw std::runtime_error(
            "Negative-control cache layout incorrect"
        );
    }

    // Reconstruct the missing middle using NEW tokens.
    evaluate(
        ctx, modified, ANCHOR, tail_start
    );

    // Intentionally restore the stale suffix.
    llama_memory_seq_cp(
        mem, 1, 0, tail_start, PAST
    );

    if (!llama_memory_seq_rm(mem, 1, -1, -1)) {
        throw std::runtime_error(
            "Negative-control cleanup failed"
        );
    }

    if (
        llama_memory_seq_pos_max(mem, 0) != PAST - 1 ||
        llama_memory_seq_pos_max(mem, 1) != -1
    ) {
        throw std::runtime_error(
            "Negative-control restoration failed"
        );
    }

    // Obtain predictions from the deliberately
    // corrupted cache.
    evaluate(
        ctx, modified, PAST, PAST + 1, true
    );

    return collect_probes(
        ctx,
        modified,
        vocab_size,
        capture_logits(ctx, vocab_size)
    );
}


// --------------------------------------------------
// Independent numerical validation.
//
// Do not reuse the benchmark's comparison function.
// This helps detect bugs in the original measurement.
// --------------------------------------------------

struct Validation {
    double max_error = 0;
    double max_rmse = 0;
    int top1_matches = 0;
};


Validation validate(
    const Outputs& reference,
    const Outputs& candidate
) {
    if (
        reference.size() != PROBES ||
        candidate.size() != PROBES
    ) {
        throw std::runtime_error(
            "Invalid number of prediction probes"
        );
    }

    Validation result;

    for (int p = 0; p < PROBES; ++p) {

        const auto& a = reference[p].logits;
        const auto& b = candidate[p].logits;

        if (a.empty() || a.size() != b.size()) {
            throw std::runtime_error(
                "Invalid logit dimensions"
            );
        }

        double squared_error = 0;

        // Confirm that neither output is constant.
        auto a_range =
            std::minmax_element(a.begin(), a.end());

        auto b_range =
            std::minmax_element(b.begin(), b.end());

        if (
            *a_range.second == *a_range.first ||
            *b_range.second == *b_range.first
        ) {
            throw std::runtime_error(
                "Constant logits detected"
            );
        }

        for (size_t i = 0; i < a.size(); ++i) {

            if (
                !std::isfinite(a[i]) ||
                !std::isfinite(b[i])
            ) {
                throw std::runtime_error(
                    "Non-finite logits detected"
                );
            }

            double difference =
                double(a[i]) - double(b[i]);

            result.max_error = std::max(
                result.max_error,
                std::abs(difference)
            );

            squared_error += difference * difference;
        }

        double rmse = std::sqrt(
            squared_error / a.size()
        );

        result.max_rmse = std::max(
            result.max_rmse, rmse
        );

        auto top_a =
            std::max_element(a.begin(), a.end())
            - a.begin();

        auto top_b =
            std::max_element(b.begin(), b.end())
            - b.begin();

        result.top1_matches += (top_a == top_b);

        std::cout
            << "  Probe " << p + 1
            << " | reference token: " << top_a
            << " | candidate token: " << top_b
            << " | RMSE: " << rmse
            << std::endl;
    }

    return result;
}


bool check(
    const std::string& name,
    const Outputs& reference,
    const Outputs& candidate,
    bool expect_match
) {
    std::cout
        << "\n" << name << std::endl;

    Validation result = validate(
        reference, candidate
    );

    bool passed;

    if (expect_match) {

        passed =
            result.top1_matches == PROBES &&
            result.max_error <= MAX_ERROR_LIMIT &&
            result.max_rmse <= RMSE_LIMIT;

    } else {

        // Incorrect logits can still produce the same
        // top-1 token. Require a measurable difference,
        // not necessarily a different predicted token.
        passed =
            result.max_rmse >= NEGATIVE_RMSE_MIN;
    }

    std::cout
        << "  Maximum logit error: "
        << result.max_error

        << "\n  Maximum RMSE: "
        << result.max_rmse

        << "\n  Top-1 matches: "
        << result.top1_matches << "/" << PROBES

        << "\n  Expected: "
        << (expect_match ? "MATCH" : "DIFFERENCE")

        << "\n  Result: "
        << (passed ? "PASS" : "FAIL")

        << std::endl;

    return passed;
}


// --------------------------------------------------
// Main correctness experiment.
// --------------------------------------------------

int main(int argc, char** argv) {

    if (argc != 2) {
        std::cerr
            << "Usage: sparse_kv_correctness MODEL.gguf\n";
        return 1;
    }

    PAST = 4096;
    KEEP = 2048;
    ANCHOR = 512;

    ggml_backend_load_all();
    llama_backend_init();

    auto mp = llama_model_default_params();

    mp.n_gpu_layers = 999;

    llama_model* model =
        llama_model_load_from_file(argv[1], mp);

    if (!model) {
        llama_backend_free();
        return 1;
    }

    auto cp = llama_context_default_params();

    cp.n_ctx = 8192;
    cp.n_batch = BATCH;
    cp.n_ubatch = BATCH;
    cp.n_seq_max = 2;
    cp.kv_unified = true;

    llama_context* ctx =
        llama_init_from_model(model, cp);

    if (!ctx) {
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    int exit_code = 1;

    try {

        const llama_vocab* vocab =
            llama_model_get_vocab(model);

        int vocab_size =
            llama_vocab_n_tokens(vocab);

        auto code = make_prompt(vocab, false);
        auto natural = make_prompt(vocab, true);

        // Create an edited version of the programming
        // prompt by replacing 512 tokens in the middle.
        //
        // The retained head, retained suffix and probe
        // tokens remain unchanged.
        auto modified = code;

        int edit_start = ANCHOR + 128;
        int edit_end = edit_start + 512;

        int tail_start =
            PAST - (KEEP - ANCHOR);

        if (edit_end > tail_start) {
            throw std::runtime_error(
                "Edit overlaps retained suffix"
            );
        }

        int changed_tokens = 0;

        for (int i = edit_start; i < edit_end; ++i) {

            if (modified[i] != natural[i]) {
                changed_tokens++;
            }

            modified[i] = natural[i];
        }

        if (changed_tokens == 0) {
            throw std::runtime_error(
                "Negative control changed no tokens"
            );
        }

        std::cout
            << std::scientific
            << std::setprecision(9);

        std::cout
            << "\n====== CORRECTNESS CONFIGURATION ======"
            << "\nCached history: " << PAST
            << "\nRetained tokens: " << KEEP
            << "\nRetained head: " << ANCHOR
            << "\nRetained suffix: " << KEEP - ANCHOR
            << "\nVocabulary size: " << vocab_size
            << "\nPrediction probes: " << PROBES
            << "\nChanged tokens: " << changed_tokens
            << "\nEdit starts at: " << edit_start
            << "\nEdit ends at: " << edit_end
            << "\n=======================================\n"
            << std::endl;

        std::cout
            << "Warming GPU..." << std::endl;

        evaluate(ctx, code, 0, BATCH, true);

        int passed = 0;
        int total = 0;

        auto record = [&](bool success) {
            total++;
            passed += success;
        };


        // ------------------------------------------
        // Test 1: programming prompt.
        // ------------------------------------------

        std::cout
            << "\nTesting programming prompt..."
            << std::endl;

        Outputs code_cold = valid_run(
            ctx, code, vocab_size, "cold"
        );

        Outputs code_head = valid_run(
            ctx, code, vocab_size, "head"
        );

        Outputs code_sparse = valid_run(
            ctx, code, vocab_size, "sparse"
        );

        record(check(
            "Programming: prefix vs cold",
            code_cold, code_head, true
        ));

        record(check(
            "Programming: sparse vs cold",
            code_cold, code_sparse, true
        ));


        // ------------------------------------------
        // Test 2: natural-language prompt.
        // ------------------------------------------

        std::cout
            << "\nTesting natural-language prompt..."
            << std::endl;

        Outputs natural_cold = valid_run(
            ctx, natural, vocab_size, "cold"
        );

        Outputs natural_sparse = valid_run(
            ctx, natural, vocab_size, "sparse"
        );

        record(check(
            "Natural language: sparse vs cold",
            natural_cold, natural_sparse, true
        ));


        // ------------------------------------------
        // Test 3: edited prompt, correctly cached.
        // ------------------------------------------

        std::cout
            << "\nTesting modified prompt..."
            << std::endl;

        Outputs modified_cold = valid_run(
            ctx, modified, vocab_size, "cold"
        );

        Outputs modified_sparse = valid_run(
            ctx, modified, vocab_size, "sparse"
        );

        record(check(
            "Modified prompt: sparse vs cold",
            modified_cold, modified_sparse, true
        ));


        // ------------------------------------------
        // Test 4: measurement sensitivity.
        //
        // Verify that changing the earlier tokens
        // genuinely changes the model's predictions.
        // ------------------------------------------

        record(check(
            "Sensitivity: original vs modified cold",
            modified_cold, code_cold, false
        ));


        // ------------------------------------------
        // Test 5: deliberately stale suffix KV.
        // ------------------------------------------

        std::cout
            << "\nTesting deliberate stale KV reuse..."
            << std::endl;

        Outputs stale = stale_sparse_run(
            ctx, code, modified, vocab_size
        );

        record(check(
            "NEGATIVE CONTROL: stale sparse vs cold",
            modified_cold, stale, false
        ));


        // ------------------------------------------
        // Final summary.
        // ------------------------------------------

        std::cout
            << "\n========== FINAL CORRECTNESS =========="
            << "\nPassed checks: " << passed << "/" << total
            << "\nPrediction positions per check: "
            << PROBES
            << "\nOverall result: "
            << (passed == total ? "PASS" : "FAIL")
            << "\n======================================="
            << std::endl;

        exit_code = passed == total ? 0 : 2;

    } catch (const std::exception& e) {

        std::cerr
            << "Correctness test failed: "
            << e.what()
            << std::endl;
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    return exit_code;
}