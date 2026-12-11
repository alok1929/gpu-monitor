#pragma once

#include "config.h"
#include "engine/model_runner.h"
#include "models/gemma3.h"
#include "tokenizer/vocab.h"

namespace myllama {

struct DharaBenchOptions {
    int  max_new = 32;
    int  n_seq = 0;          // 0: use 8 for pipeline; >0: compare N sequences
    int  stagger_ms = 0;
    bool seq_sweep = false;  // run N in {1,2,4,8,16,32,41}
    bool pipeline_only = false;
    int  kv_initial_dynamic = 16;
    int  kv_grow_dynamic = 32;
    bool prefix_cache_compare = false; // baseline A (off) vs B (on)
};

int run_dhara_bench(ModelRunner & runner, const Vocab & vocab, const gemma3_model & model,
                    DharaBenchOptions options = {});

} // namespace myllama