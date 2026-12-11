#include "config.h"
#include "inspect.h"
#include "models/gemma3.h"
#include "models/model.h"
#include "engine/model_runner.h"
#include "engine/generate_options.h"
#include "tokenizer/vocab.h"
#include "utils/gguf.h"
#include "engine/services/kv_cache/continuous_batch.h"
#include "engine/prompt_build.h"
#include "tools/bench.h"
#include "tools/dhara_bench.h"
#include "common.h"

using namespace myllama;

#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>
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
            "  %s --bench-matrix            Full strategy/concurrency/thread benchmark matrix\n"
            "  %s --bench-validate          Logit agreement: serial vs fused batch paths\n"
            "  %s --bench-dhara             DHARA metadata autofill shared-prefix workload\n"
            "  %s --context FILE            Attach FILE as context; each chat line is the question\n"
            "  %s --threads N               Override CPU threads (default from config.h)\n"
            "  %s --ctx N                   Override context length (default from config.h)\n"
            "  %s --chunk N                 Prefill chunk size (0=unchunked, default 1024)\n"
            "  %s --kv-initial-blocks N     Physical KV blocks at startup (0=legacy reserve)\n"
            "  %s --kv-grow-blocks N        Blocks added per pool growth (default 32)\n"
            "  %s --kv-max-blocks N         Cap on physical KV blocks (0=none)\n"
            "\nDefault model: models/gemma-3-1b-it-Q4_K_M.gguf\n",
            argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0,
            argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0);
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
    bool bench_matrix    = false;
    bool bench_validate  = false;
    bool bench_dhara     = false;
    int  override_threads = 0;
    int  override_ctx = 0;
    int  override_chunk = -1;
    int  kv_initial = 0;
    int  kv_grow = 0;
    int  kv_max = 0;
    std::string log_path = "myllama-trace.txt";
    std::string context_path;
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
        } else if (a == "--bench-matrix") {
            bench_matrix = true;
        } else if (a == "--bench-validate") {
            bench_validate = true;
        } else if (a == "--bench-dhara") {
            bench_dhara = true;
        } else if (a == "--context") {
            if (i + 1 < argc) context_path = argv[++i];
        } else if (a == "--threads") {
            if (i + 1 < argc) override_threads = std::atoi(argv[++i]);
        } else if (a == "--ctx") {
            if (i + 1 < argc) override_ctx = std::atoi(argv[++i]);
        } else if (a == "--chunk") {
            if (i + 1 < argc) override_chunk = std::atoi(argv[++i]);
        } else if (a == "--kv-initial-blocks") {
            if (i + 1 < argc) kv_initial = std::atoi(argv[++i]);
        } else if (a == "--kv-grow-blocks") {
            if (i + 1 < argc) kv_grow = std::atoi(argv[++i]);
        } else if (a == "--kv-max-blocks") {
            if (i + 1 < argc) kv_max = std::atoi(argv[++i]);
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
    if (override_threads > 0) cp.n_threads = override_threads;
    if (override_ctx > 0) cp.n_ctx = override_ctx;
    if (override_chunk >= 0) cp.prefill_chunk_size = override_chunk;
    if (kv_initial > 0) cp.kv_initial_blocks = kv_initial;
    if (kv_grow > 0) cp.kv_grow_blocks = kv_grow;
    if (kv_max > 0) cp.kv_max_blocks = kv_max;
    ModelRunner runner;
    runner.init(*gemma, cp);

    if (bench_dhara) {
        return run_dhara_bench(runner, vocab);
    }

    if (bench_validate) {
        return run_bench_validate(runner, vocab);
    }

    if (bench_matrix) {
        return run_bench_matrix(runner, vocab);
    }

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

    std::string context_text;
    if (!context_path.empty()) {
        std::ifstream in(context_path);
        if (!in) {
            fprintf(stderr, "could not open --context %s\n", context_path.c_str());
            return 1;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        context_text = ss.str();
        MYLLAMA_LOG("context: loaded %zu chars from %s", context_text.size(), context_path.c_str());
    }

    if (trace) {
        printf("Gemma3 RoPE trace mode.\n");
    } else {
        printf("Gemma 3 chat (greedy decode). Say something and press Enter.\n");
        if (!context_text.empty()) {
            printf("Context file attached (%zu chars). Each line is the QUESTION only.\n",
                   context_text.size());
        }
    }
    printf("Empty line to quit.\n\n");

    std::string line;
    while (true) {
        printf("you> ");
        fflush(stdout);
        if (!std::getline(std::cin, line)) break;
        if (line.empty()) break;

        // Guard: a lone CSV data row is almost never an intentional question.
        if (context_text.empty() && line.find(",ALL,") != std::string::npos &&
            line.find("MALE") == std::string::npos && line.size() < 200) {
            fprintf(stderr,
                    "warning: input looks like a CSV data row, not a question.\n"
                    "  Use: ./build/myllama --context <table.csv>\n"
                    "  then type your question at you>\n");
        }

        if (trace) {
            const std::string body = build_user_message(line, context_text);
            runner.trace_rope_for_prompt(vocab, vocab.wrap_user_prompt(body));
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
                    fprintf(log_fp, "myllama trace log\ntime: %s", std::ctime(&now));
                    fflush(log_fp);
                }
            }

            const PromptStageLog stages =
                build_and_trace_prompt(vocab, line, context_text, log_fp);
            if (!prompt_contains_question(stages, line)) {
                fprintf(stderr, "fatal: question lost during prompt construction\n");
                if (log_fp) fclose(log_fp);
                return 1;
            }

            const std::string pieces =
                runner.generate_greedy(vocab, stages.serialized_chat_prompt, go);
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