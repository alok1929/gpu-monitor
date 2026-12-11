#pragma once

#include "config.h"
#include "engine/model_runner.h"
#include "engine/services/prefix_cache/reusable_prefix_cache.h"
#include "models/gemma3.h"
#include "tokenizer/vocab.h"

#include <string>

namespace myllama {

struct OpenAiServerConfig {
    std::string host = "127.0.0.1";
    int         port = 8080;
    std::string model_alias = "gemma3:1b";
    int         max_new_default = 400;
    int         max_active = 8;
    int         prefill_chunk = 1024;
    bool        prefix_cache = false;
    int         prefix_cache_max_entries = 64;
};

// Blocking HTTP server: POST /v1/chat/completions, GET /v1/models, GET /health, GET /metrics.
// Concurrent requests queue into ContinuousScheduler (FIFO batch manager + optional prefix cache).
int run_openai_server(ModelRunner & runner, const Vocab & vocab, const gemma3_model & model,
                      const OpenAiServerConfig & cfg);

} // namespace myllama
