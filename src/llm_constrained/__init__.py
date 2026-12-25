"""Zero-overhead JSON Schema constrained decoding with C++20 bitmask kernels."""

from llm_constrained.bitmask_native import (
    apply_bitmask_f32,
    apply_bitmask_numpy,
    apply_bitmask_python,
    bitmask_words,
    has_native_kernel,
    kernel_variant,
    pack_allowed_ids,
)
from llm_constrained.engines import (
    FSMCachedBitmaskEngine,
    MaskEngine,
    NaiveScanEngine,
    XGrammarSplitJumpEngine,
)
from llm_constrained.schema import (
    BENCHMARK_SCHEMAS,
    CompiledGrammar,
    compile_json_schema,
    validate_instance,
)
from llm_constrained.tokenizer_vocab import (
    ByteVocab,
    HuggingFaceVocabAdapter,
    build_synthetic_bpe_vocab,
)

__all__ = [
    "BENCHMARK_SCHEMAS",
    "ByteVocab",
    "CompiledGrammar",
    "FSMCachedBitmaskEngine",
    "HuggingFaceVocabAdapter",
    "MaskEngine",
    "NaiveScanEngine",
    "XGrammarSplitJumpEngine",
    "apply_bitmask_f32",
    "apply_bitmask_numpy",
    "apply_bitmask_python",
    "bitmask_words",
    "build_synthetic_bpe_vocab",
    "compile_json_schema",
    "has_native_kernel",
    "kernel_variant",
    "pack_allowed_ids",
    "validate_instance",
]
