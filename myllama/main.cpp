#include "config.h"
#include "inspect.h"
#include "models/gemma3.h"
#include "models/model.h"
#include "engine/model_runner.h"
#include "engine/generate_options.h"
#include "tokenizer/vocab.h"
#include "utils/gguf.h"
#include "engine/services/kv_cache/continuous_batch.h"
#include "tools/bench.h"
#include "common.h"

using namespace myllama;

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <iostream>
#include <memory>
#include <string>

static void print_usage(const char * argv0) {
    fprintf(stderr,
            "Usage:\n"
            "  %s [model.gguf]              Interactive greedy generation (default model path below)\n"
            "  %s --trace [model.gguf]       RoPE-only layer trace (legacy debug)\n"
            "  %s --inspect [model.gguf]    Dump GGUF metadata/tensor catalog only\n"
            "  %s --quiet                   Chat only on terminal (no trace on screen)\n"
            "  %s --trace-all-layers         Log all 26 blocks on first decode step\n"
            "  %s --log [file.txt]          Dump trace to file (default: myllama-trace.txt)\n"
            "  %s --no-log-file             Do not write a trace file\n"
            "  %s --bench N                 Time greedy generation of N tokens\n"
            "  %s --bench-prefix            Compare prefix-cached vs full re-prefill classification\n"
            "  %s --bench-batch             Paged KV + continuous batching vs sequential forwards\n"
            "  %s --bench-requests          Five-column harmonization API vs sequential (auto concurrency)\n"
            "\nDefault model: models/gemma-3-1b-it-Q4_K_M.gguf\n",
            argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0);
}

int main(int argc, char ** argv) {
    const char * default_path = "models/gemma-3-1b-it-Q4_K_M.gguf";
    bool inspect = false;
    bool trace   = false;
    bool quiet   = false;
    bool trace_all_layers = false;
    bool no_log_file = false;
    int bench_new_tokens = 0;
    bool bench_prefix = false;
    bool bench_batch     = false;
    bool bench_requests  = false;
    std::string log_path = "myllama-trace.txt";
    const char * path = default_path;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--inspect") {
            inspect = true;
        } else if (a == "--trace") {
            trace = true;
        } else if (a == "--quiet") {
            quiet = true;
        } else if (a == "--trace-all-layers") {
            trace_all_layers = true;
        } else if (a == "--no-log-file") {
            no_log_file = true;
        } else if (a == "--log") {
            if (i + 1 < argc && argv[i + 1][0] != '-') {
                log_path = argv[++i];
            }
        } else if (a == "--bench") {
            if (i + 1 < argc) {
                bench_new_tokens = std::atoi(argv[++i]);
            }
        } else if (a == "--bench-prefix") {
            bench_prefix = true;
        } else if (a == "--bench-batch") {
            bench_batch = true;
        } else if (a == "--bench-requests") {
            bench_requests = true;
        } else if (a == "-h" || a == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            path = argv[i];
        }
    }

    if (inspect) {
        return inspect_gguf(path);
    }

    MYLLAMA_LOG("loading weights from %s ...", path);
    ModelParams mp;
    mp.path = path;
    std::unique_ptr<Model> model(load_model(mp));
    auto * gemma = dynamic_cast<gemma3_model *>(model.get());
    if (!gemma) {
        fprintf(stderr, "expected gemma3 model\n");
        return 1;
    }

    Vocab vocab;
    { GgufFile gf(mp.path); vocab.load(gf); }

    ContextParams cp;
    ModelRunner runner;
    runner.init(*gemma, cp);

    if (bench_prefix) {
        return run_prefix_bench(runner, vocab);
    }

    if (bench_batch) {
        return run_continuous_batch_bench(runner, vocab);
    }

    if (bench_requests) {
        return run_requests_bench(runner, vocab);
    }

    if (bench_new_tokens > 0) {
        return run_generate_bench(runner, vocab, bench_new_tokens);
    }

    if (trace) {
        printf("Gemma3 RoPE trace mode.\n");
    } else {
        printf("Gemma 3 chat (greedy decode). Say something and press Enter.\n");
    }
    printf("Empty line to quit.\n\n");

    std::string line;
    while (true) {
        printf("you> ");
        fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) break;
        if (trace) {
            runner.trace_rope_for_prompt(vocab, line);
        } else {
            GenerateOptions go;
            go.verbose = !quiet;
            go.trace_all_layers = trace_all_layers;
            go.max_new_tokens = 64;

            FILE * log_fp = nullptr;
            if (!no_log_file) {
                log_fp = fopen(log_path.c_str(), "w");
                if (!log_fp) {
                    fprintf(stderr, "warning: could not open log %s\n", log_path.c_str());
                } else {
                    go.log_file = log_fp;
                    std::time_t now = std::time(nullptr);
                    fprintf(log_fp, "myllama trace log\nprompt (user): %s\ntime: %s", line.c_str(),
                            std::ctime(&now));
                    fflush(log_fp);
                }
            }

            const std::string prompt = vocab.wrap_user_prompt(line);
            const std::string pieces = runner.generate_greedy(vocab, prompt, go);
            const std::string reply  = vocab.pieces_to_text(pieces);
            printf("\nmodel> %s\n\n", reply.c_str());

            if (log_fp) {
                fprintf(log_fp, "\n========== Model reply (decoded) ==========\n%s\n", reply.c_str());
                fclose(log_fp);
                printf("(trace saved to %s)\n\n", log_path.c_str());
            }
        }
    }

    return 0;
}