#pragma once

#include <cstdio>

namespace myllama {

struct GenerateOptions {
    int   max_new_tokens     = 64;
    bool  verbose            = true;  // tokenization, layer trace on step 0, per-token top-k
    int   log_top_k          = 8;
    int   trace_detail_layer = 0;     // extra slices on this layer during stack trace
    bool  trace_all_layers   = false; // if false: layer trace_detail_layer + first/last only
    FILE *log_file           = nullptr; // optional trace dump (see --log); flushed each line
};

} // namespace myllama