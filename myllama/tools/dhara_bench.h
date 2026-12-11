#pragma once

#include "engine/model_runner.h"
#include "tokenizer/vocab.h"

namespace myllama {

// DHARA metadata autofill workload: Mode A (one structured request) and Mode B
// (eight field requests with shared-prefix KV). Compares sequential, fused duplicate
// prefix, shared-prefix+segmented+batched-decode, and chunked-prefill variants.
int run_dhara_bench(ModelRunner & runner, const Vocab & vocab);

} // namespace myllama
