#pragma once

#include "engine/model_runner.h"
#include "tokenizer/vocab.h"

namespace myllama {

// Greedy-generate n_tokens from a fixed short prompt and report ms/token.
int run_generate_bench(ModelRunner & runner, const Vocab & vocab, int n_tokens);

// Classify a fixed set of items with and without the shared-prefix KV reuse; report timings and agreement.
int run_prefix_bench(ModelRunner & runner, const Vocab & vocab);

// Five harmonization-style requests; sequential prefix cache vs auto-concurrency batch API.
int run_requests_bench(ModelRunner & runner, const Vocab & vocab);

int run_bench_matrix(ModelRunner & runner, const Vocab & vocab);
int run_bench_validate(ModelRunner & runner, const Vocab & vocab);

} // namespace myllama
