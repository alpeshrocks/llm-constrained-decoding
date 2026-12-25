#ifndef LLM_CONSTRAINED_BITMASK_APPLY_HPP
#define LLM_CONSTRAINED_BITMASK_APPLY_HPP

#include <stddef.h>
#include <stdint.h>

#if defined(__cplusplus)
extern "C" {
#endif

/*
 * Return the number of uint64_t words needed to represent vocab_size bits.
 */
size_t mx_bitmask_words(size_t vocab_size);

/*
 * Return 1 if compiled with ARM64 NEON intrinsics, 0 otherwise.
 */
int mx_has_neon(void);

/*
 * Return static kernel identifier ("neon-aarch64" or "scalar-portable").
 */
const char* mx_kernel_variant(void);

/*
 * Apply a packed uint64_t bitmask (LSB first: bit i & 63 of word i >> 6)
 * in-place to a float32 logit array of length vocab_size.
 *
 * Positions with bit == 0 are overwritten with -INFINITY.
 * Positions with bit == 1 are preserved bit-for-bit.
 *
 * Returns 0 on success, non-zero if a non-empty range has a null pointer.
 */
int mx_apply_bitmask_f32(float* logits, const uint64_t* bitmask, size_t vocab_size);

/*
 * Batched version applying row b's bitmask (stride bitmask_words) to row b's
 * logits (stride vocab_size) for b in [0, batch_size).
 *
 * Returns 0 on success, non-zero on invalid arguments.
 */
int mx_apply_bitmask_batch_f32(
    float* logits,
    const uint64_t* bitmask,
    size_t batch_size,
    size_t vocab_size,
    size_t bitmask_words
);

#if defined(__cplusplus)
}
#endif

#endif /* LLM_CONSTRAINED_BITMASK_APPLY_HPP */
