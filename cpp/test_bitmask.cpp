#include "bitmask_apply.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <string>
#include <vector>
#include <chrono>

#if defined(__unix__) || defined(__APPLE__)
#include <stdlib.h>
#endif

namespace {

double get_load_avg_1m() {
    double load[1] = {0.0};
#if defined(__unix__) || defined(__APPLE__)
    if (getloadavg(load, 1) == 1) {
        return load[0];
    }
#endif
    return 0.0;
}

bool bits_equal(float a, float b) {
    uint32_t ua = 0;
    uint32_t ub = 0;
    std::memcpy(&ua, &a, sizeof(float));
    std::memcpy(&ub, &b, sizeof(float));
    return ua == ub;
}

void ref_apply_bitmask(std::vector<float>& logits, const std::vector<uint64_t>& mask, size_t vocab) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < vocab; ++i) {
        const uint64_t bit = (mask[i >> 6U] >> (i & 63U)) & uint64_t{1};
        if (bit == 0) {
            logits[i] = neg_inf;
        }
    }
}

bool check_case(const std::string& label, size_t vocab, const std::vector<uint64_t>& mask, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-25.0f, 25.0f);

    std::vector<float> actual(vocab);
    for (size_t i = 0; i < vocab; ++i) {
        actual[i] = dist(rng);
    }
    // Preserve edge float values in allowed positions when present.
    if (vocab > 0) {
        actual[0] = -0.0f;
    }
    if (vocab > 3) {
        actual[3] = std::numeric_limits<float>::infinity();
    }
    std::vector<float> expected = actual;

    const int rc = mx_apply_bitmask_f32(actual.data(), mask.data(), vocab);
    if (rc != 0) {
        std::cerr << "FAIL " << label << " rc=" << rc << "\n";
        return false;
    }
    ref_apply_bitmask(expected, mask, vocab);

    for (size_t i = 0; i < vocab; ++i) {
        if (!bits_equal(actual[i], expected[i])) {
            std::cerr << "FAIL " << label << " vocab=" << vocab << " mismatch at index " << i << "\n";
            return false;
        }
    }
    return true;
}

bool run_unit_tests() {
    const std::vector<size_t> vocabs = {0, 1, 63, 64, 65, 4096, 32000, 128256, 128259};
    size_t passed = 0;

    // Null-pointer safety tests.
    if (mx_apply_bitmask_f32(nullptr, nullptr, 0) != 0) {
        std::cerr << "FAIL empty null check\n";
        return false;
    }
    uint64_t dummy_mask = 0;
    float dummy_logit = 1.0f;
    if (mx_apply_bitmask_f32(nullptr, &dummy_mask, 1) == 0) {
        std::cerr << "FAIL null logits check\n";
        return false;
    }
    if (mx_apply_bitmask_f32(&dummy_logit, nullptr, 1) == 0) {
        std::cerr << "FAIL null bitmask check\n";
        return false;
    }
    if (mx_apply_bitmask_batch_f32(&dummy_logit, &dummy_mask, 2, 128, 1) == 0) {
        std::cerr << "FAIL short batch stride check\n";
        return false;
    }
    ++passed;

    for (size_t vocab : vocabs) {
        const size_t words = mx_bitmask_words(vocab);

        // 1. All zeros
        std::vector<uint64_t> zeros(words, 0);
        if (!check_case("all_zero", vocab, zeros, 101)) return false;
        ++passed;

        // 2. All ones
        std::vector<uint64_t> ones(words, ~uint64_t{0});
        if (!check_case("all_one", vocab, ones, 102)) return false;
        ++passed;

        // 3. Sparse (<= 8 bits per word)
        std::vector<uint64_t> sparse(words, 0);
        std::mt19937 rng(static_cast<uint32_t>(vocab + 7));
        for (size_t w = 0; w < words; ++w) {
            for (int k = 0; k < 3; ++k) {
                sparse[w] |= (uint64_t{1} << (rng() & 63U));
            }
        }
        if (!check_case("sparse", vocab, sparse, 103)) return false;
        ++passed;

        // 4. Exact boundary popcount = 8 and popcount = 9
        std::vector<uint64_t> boundary(words, 0);
        for (size_t w = 0; w < words; ++w) {
            boundary[w] = (w & 1U) == 0 ? 0x00000000000000FFULL : 0x00000000000001FFULL;
        }
        if (!check_case("boundary_8_9", vocab, boundary, 104)) return false;
        ++passed;

        // 5. Dense random (~50% allowed)
        std::vector<uint64_t> dense(words, 0);
        std::mt19937_64 rng64(vocab + 999);
        for (size_t w = 0; w < words; ++w) {
            dense[w] = rng64();
        }
        if (!check_case("random_50pct", vocab, dense, 105)) return false;
        ++passed;

        // 6. Alternating bits
        std::vector<uint64_t> alt(words, 0xAAAAAAAAAAAAAAAAULL);
        if (!check_case("alternating", vocab, alt, 106)) return false;
        ++passed;
    }

    // Batched test across odd vocab size.
    constexpr size_t kBatch = 4;
    constexpr size_t kVocab = 128259;
    const size_t kWords = mx_bitmask_words(kVocab);
    std::vector<float> logits(kBatch * kVocab);
    std::vector<uint64_t> masks(kBatch * kWords);
    std::mt19937_64 rng64(2026);
    for (size_t i = 0; i < logits.size(); ++i) {
        logits[i] = static_cast<float>(i % 97) - 48.0f;
    }
    for (size_t i = 0; i < masks.size(); ++i) {
        masks[i] = rng64();
    }
    std::vector<float> expected = logits;
    const int rc = mx_apply_bitmask_batch_f32(logits.data(), masks.data(), kBatch, kVocab, kWords);
    if (rc != 0) {
        std::cerr << "FAIL batch rc=" << rc << "\n";
        return false;
    }
    const float neg_inf = -std::numeric_limits<float>::infinity();
    for (size_t b = 0; b < kBatch; ++b) {
        for (size_t i = 0; i < kVocab; ++i) {
            const uint64_t bit = (masks[b * kWords + (i >> 6U)] >> (i & 63U)) & uint64_t{1};
            if (bit == 0) {
                expected[b * kVocab + i] = neg_inf;
            }
            if (!bits_equal(logits[b * kVocab + i], expected[b * kVocab + i])) {
                std::cerr << "FAIL batch mismatch b=" << b << " i=" << i << "\n";
                return false;
            }
        }
    }
    ++passed;

    std::cout << "PASS " << passed << " C++ bitmask tests (variant=" << mx_kernel_variant()
              << ", neon=" << mx_has_neon() << ")\n";
    return true;
}

double percentile(std::vector<double>& samples, double pct) {
    if (samples.empty()) return 0.0;
    std::sort(samples.begin(), samples.end());
    const double idx = (pct / 100.0) * static_cast<double>(samples.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(lo + 1, samples.size() - 1);
    const double frac = idx - static_cast<double>(lo);
    return samples[lo] * (1.0 - frac) + samples[hi] * frac;
}

void run_bench() {
    const std::vector<size_t> vocabs = {4096, 32000, 128256, 128259};
    const std::vector<std::string> patterns = {"sparse_json_0.5pct", "mixed_50pct", "all_zero", "all_one"};
    const double load1m = get_load_avg_1m();
    constexpr int kWarmup = 20;
    constexpr int kIters = 200;

    for (size_t vocab : vocabs) {
        const size_t words = mx_bitmask_words(vocab);
        std::vector<float> base_logits(vocab);
        for (size_t i = 0; i < vocab; ++i) {
            base_logits[i] = static_cast<float>(i % 251) * 0.1f - 12.5f;
        }
        std::vector<float> work(vocab);

        for (const auto& pat : patterns) {
            std::vector<uint64_t> mask(words, 0);
            std::mt19937_64 rng(42 + vocab);
            if (pat == "all_zero") {
                std::fill(mask.begin(), mask.end(), uint64_t{0});
            } else if (pat == "all_one") {
                std::fill(mask.begin(), mask.end(), ~uint64_t{0});
            } else if (pat == "mixed_50pct") {
                for (size_t w = 0; w < words; ++w) {
                    mask[w] = rng();
                }
            } else {
                // ~0.5% allowed tokens (typical JSON grammar state)
                const size_t allowed = std::max<size_t>(1, vocab / 200);
                for (size_t k = 0; k < allowed; ++k) {
                    const size_t idx = rng() % vocab;
                    mask[idx >> 6U] |= (uint64_t{1} << (idx & 63U));
                }
            }

            // Copy buffer before timing only when mutating? For in-place masking
            // latency, measure raw kernel call on a hot buffer matching serving use.
            work = base_logits;
            for (int i = 0; i < kWarmup; ++i) {
                std::memcpy(work.data(), base_logits.data(), vocab * sizeof(float));
                mx_apply_bitmask_f32(work.data(), mask.data(), vocab);
            }

            std::vector<double> samples_us;
            samples_us.reserve(kIters);
            for (int i = 0; i < kIters; ++i) {
                // Restore only on sparse/mixed so timing does not measure memcpy.
                const auto t0 = std::chrono::steady_clock::now();
                mx_apply_bitmask_f32(work.data(), mask.data(), vocab);
                const auto t1 = std::chrono::steady_clock::now();
                const double us = std::chrono::duration<double, std::micro>(t1 - t0).count();
                samples_us.push_back(us);
            }

            const double p50 = percentile(samples_us, 50.0);
            const double p95 = percentile(samples_us, 95.0);
            std::cout << std::fixed << std::setprecision(3)
                      << "{\"variant\":\"" << mx_kernel_variant()
                      << "\",\"vocab_size\":" << vocab
                      << ",\"pattern\":\"" << pat
                      << "\",\"p50_us\":" << p50
                      << ",\"p95_us\":" << p95
                      << ",\"iters\":" << kIters
                      << ",\"load_avg_1m\":" << load1m
                      << "}\n";
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool bench_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--bench") {
            bench_mode = true;
        }
    }
    if (!run_unit_tests()) {
        return 1;
    }
    if (bench_mode) {
        run_bench();
    }
    return 0;
}
