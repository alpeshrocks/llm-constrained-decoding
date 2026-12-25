#include "bitmask_apply.hpp"

#include <bit>
#include <cmath>
#include <limits>

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace {

inline void fill_neg_inf_64(float* dst, float neg_inf) noexcept {
#if defined(__aarch64__)
    const float32x4_t vneg = vdupq_n_f32(neg_inf);
    vst1q_f32(dst + 0, vneg);
    vst1q_f32(dst + 4, vneg);
    vst1q_f32(dst + 8, vneg);
    vst1q_f32(dst + 12, vneg);
    vst1q_f32(dst + 16, vneg);
    vst1q_f32(dst + 20, vneg);
    vst1q_f32(dst + 24, vneg);
    vst1q_f32(dst + 28, vneg);
    vst1q_f32(dst + 32, vneg);
    vst1q_f32(dst + 36, vneg);
    vst1q_f32(dst + 40, vneg);
    vst1q_f32(dst + 44, vneg);
    vst1q_f32(dst + 48, vneg);
    vst1q_f32(dst + 52, vneg);
    vst1q_f32(dst + 56, vneg);
    vst1q_f32(dst + 60, vneg);
#else
    for (size_t i = 0; i < 64; i += 8) {
        dst[i + 0] = neg_inf;
        dst[i + 1] = neg_inf;
        dst[i + 2] = neg_inf;
        dst[i + 3] = neg_inf;
        dst[i + 4] = neg_inf;
        dst[i + 5] = neg_inf;
        dst[i + 6] = neg_inf;
        dst[i + 7] = neg_inf;
    }
#endif
}

}  // namespace

extern "C" {

size_t mx_bitmask_words(size_t vocab_size) {
    return (vocab_size + 63U) >> 6U;
}

int mx_has_neon(void) {
#if defined(__aarch64__)
    return 1;
#else
    return 0;
#endif
}

const char* mx_kernel_variant(void) {
#if defined(__aarch64__)
    return "neon-aarch64";
#else
    return "scalar-portable";
#endif
}

int mx_apply_bitmask_f32(float* logits, const uint64_t* bitmask, size_t vocab_size) {
    if (vocab_size == 0) {
        return 0;
    }
    if (logits == nullptr || bitmask == nullptr) {
        return -1;
    }

    constexpr float kNegInf = -std::numeric_limits<float>::infinity();
    constexpr uint64_t kAllOnes = ~uint64_t{0};

    const size_t full_words = vocab_size >> 6U;
    for (size_t w = 0; w < full_words; ++w) {
        const uint64_t word = bitmask[w];
        if (word == kAllOnes) {
            continue;
        }
        float* base = logits + (w << 6U);
        if (word == 0) {
            fill_neg_inf_64(base, kNegInf);
            continue;
        }

        const int ones = std::popcount(word);
        if (ones <= 8) {
            // Very sparse word (common in JSON grammar states): save allowed
            // logits bit-for-bit, bulk-fill 64 -inf floats, then restore.
            float saved[8];
            int idxs[8];
            uint64_t active = word;
            int k = 0;
            while (active != 0) {
                const int bit = std::countr_zero(active);
                idxs[k] = bit;
                saved[k] = base[bit];
                ++k;
                active &= active - 1U;
            }
            fill_neg_inf_64(base, kNegInf);
            for (int j = 0; j < k; ++j) {
                base[idxs[j]] = saved[j];
            }
        } else {
            // Dense or mixed word: overwrite only cleared bits.
            uint64_t disallowed = ~word;
            while (disallowed != 0) {
                const int bit = std::countr_zero(disallowed);
                base[bit] = kNegInf;
                disallowed &= disallowed - 1U;
            }
        }
    }

    const size_t tail = vocab_size & 63U;
    if (tail != 0) {
        const uint64_t tail_valid_mask = (uint64_t{1} << tail) - 1U;
        uint64_t disallowed = (~bitmask[full_words]) & tail_valid_mask;
        float* base = logits + (full_words << 6U);
        while (disallowed != 0) {
            const int bit = std::countr_zero(disallowed);
            base[bit] = kNegInf;
            disallowed &= disallowed - 1U;
        }
    }

    return 0;
}

int mx_apply_bitmask_batch_f32(
    float* logits,
    const uint64_t* bitmask,
    size_t batch_size,
    size_t vocab_size,
    size_t bitmask_words
) {
    if (batch_size == 0 || vocab_size == 0) {
        return 0;
    }
    if (logits == nullptr || bitmask == nullptr) {
        return -1;
    }
    const size_t required_words = mx_bitmask_words(vocab_size);
    if (bitmask_words < required_words) {
        return -2;
    }
    for (size_t b = 0; b < batch_size; ++b) {
        const int rc = mx_apply_bitmask_f32(
            logits + b * vocab_size,
            bitmask + b * bitmask_words,
            vocab_size
        );
        if (rc != 0) {
            return rc;
        }
    }
    return 0;
}

}  // extern "C"
