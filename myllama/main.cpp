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
#include "tools/dhara_autofill_bench.h"
#include "server/openai_server.h"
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
            "  %s --bench-dhara-autofill    Multi-group DHARA autofill harness (A-E scenarios)\n"
            "  %s --dhara-scenario X        Autofill scenario A|B|C|D|E|all (default B)\n"
            "  %s --context FILE            Attach FILE as context; each chat line is the question\n"
            "  %s --threads N               Override CPU threads (default from config.h)\n"
            "  %s --ctx N                   Override context length (default from config.h)\n"
            "  %s --chunk N                 Prefill chunk size (0=unchunked, default 1024)\n"
            "  %s --kv-initial-blocks N     Physical KV blocks at startup (0=legacy reserve)\n"
            "  %s --kv-grow-blocks N        Blocks added per pool growth (default 32)\n"
            "  %s --kv-max-blocks N         Cap on physical KV blocks (0=none)\n"
            "  %s --dhara-seq N             Pipeline compare with N Mode-B sequences\n"
            "  %s --dhara-stagger-ms N      Delay between staggered scheduler admits\n"
            "  %s --dhara-sweep             Pipeline compare for N=1,2,4,8,16,32,41\n"
            "  %s --dhara-pipeline-only      Skip legacy Mode A/B; run pipeline compares only\n"
            "  %s --dhara-max-new N         Max new tokens per field (default 32)\n"
            "  %s --prefix-cache            Enable cross-request reusable prefix cache\n"
            "  %s --prefix-cache-max N      Max prefix-cache entries (default 64)\n"
            "  %s --profile-layers          Per-layer prefill/decode timing\n"
            "  %s --dump-tokens FILE        Tokenize FILE (BOS) and print ids; exit\n"
            "  %s --serve                   OpenAI-compatible HTTP server (/v1/chat/completions)\n"
            "  %s --port N                  Server port (default 8080)\n"
            "  %s --host ADDR               Server bind address (default 127.0.0.1)\n"
            "  %s --model-alias NAME        Chat model id for DHARA (default gemma3:1b)\n"
            "\nDefault model: models/gemma-3-1b-it-Q4_K_M.gguf\n",
            argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0,
            argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0,
            argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0, argv0);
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
    bool bench_dhara_autofill = false;
    char dhara_autofill_scenario = 'B';
    int  override_threads = 0;
    int  override_ctx = 0;
    int  override_chunk = -1;
    int  kv_initial = 0;
    int  kv_grow = 0;
    int  kv_max = 0;
    int  dhara_seq = 0;
    int  dhara_stagger = 0;
    bool dhara_sweep = false;
    bool dhara_pipeline_only = false;
    int  dhara_max_new = 0;
    bool enable_prefix_cache = false;
    int  prefix_cache_max = 64;
    bool profile_layers = false;
    bool serve = false;
    int  serve_port = 8080;
    std::string serve_host = "127.0.0.1";
    std::string model_alias = "gemma3:1b";
    std::string dump_tokens_path;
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
        } else if (a == "--bench-dhara-autofill") {
            bench_dhara_autofill = true;
        } else if (a == "--dhara-scenario") {
            if (i + 1 < argc) {
                std::string s = argv[++i];
                if (!s.empty()) {
                    if (s == "all") dhara_autofill_scenario = '*';
                    else dhara_autofill_scenario = s[0];
                }
            }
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
        } else if (a == "--dhara-seq") {
            if (i + 1 < argc) dhara_seq = std::atoi(argv[++i]);
        } else if (a == "--dhara-stagger-ms") {
            if (i + 1 < argc) dhara_stagger = std::atoi(argv[++i]);
        } else if (a == "--dhara-sweep") {
            dhara_sweep = true;
        } else if (a == "--dhara-pipeline-only") {
            dhara_pipeline_only = true;
        } else if (a == "--dhara-max-new") {
            if (i + 1 < argc) dhara_max_new = std::atoi(argv[++i]);
        } else if (a == "--prefix-cache") {
            enable_prefix_cache = true;
        } else if (a == "--prefix-cache-max") {
            if (i + 1 < argc) prefix_cache_max = std::atoi(argv[++i]);
        } else if (a == "--profile-layers") {
            profile_layers = true;
        } else if (a == "--dump-tokens") {
            if (i + 1 < argc) dump_tokens_path = argv[++i];
        } else if (a == "--serve") {
            serve = true;
        } else if (a == "--port") {
            if (i + 1 < argc) serve_port = std::atoi(argv[++i]);
        } else if (a == "--host") {
            if (i + 1 < argc) serve_host = argv[++i];
        } else if (a == "--model-alias") {
            if (i + 1 < argc) model_alias = argv[++i];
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
    cp.prefix_cache = enable_prefix_cache;
    cp.prefix_cache_max_entries = prefix_cache_max > 0 ? prefix_cache_max : 64;
    cp.profile_layers = profile_layers;

    if (!dump_tokens_path.empty()) {
        std::ifstream in(dump_tokens_path);
        if (!in) {
            fprintf(stderr, "cannot open --dump-tokens file: %s\n", dump_tokens_path.c_str());
            return 1;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        const std::vector<int32_t> ids = vocab.tokenize(ss.str(), /*add_bos=*/true);
        printf("n_tokens=%zu\n", ids.size());
        for (size_t i = 0; i < ids.size(); i++) {
            if (i) putchar(' ');
            printf("%d", ids[i]);
        }
        putchar('\n');
        return 0;
    }

    ModelRunner runner;
    runner.init(*gemma, cp);

    if (serve) {
        OpenAiServerConfig scfg;
        scfg.host = serve_host;
        scfg.port = serve_port > 0 ? serve_port : 8080;
        scfg.model_alias = model_alias.empty() ? "gemma3:1b" : model_alias;
        scfg.prefix_cache = enable_prefix_cache;
        scfg.prefix_cache_max_entries = cp.prefix_cache_max_entries;
        scfg.prefill_chunk = cp.prefill_chunk_size > 0 ? cp.prefill_chunk_size : 1024;
        scfg.max_active = std::min(cp.max_slots, 8);
        scfg.max_new_default = dhara_max_new > 0 ? dhara_max_new : 400;
        return run_openai_server(runner, vocab, *gemma, scfg);
    }

    if (bench_dhara_autofill) {
        DharaAutofillOptions aopt;
        aopt.scenario = dhara_autofill_scenario;
        aopt.max_new = dhara_max_new > 0 ? dhara_max_new : 32;
        aopt.stagger_ms = dhara_stagger;
        aopt.kv_initial = kv_initial > 0 ? kv_initial : 16;
        aopt.kv_grow = kv_grow > 0 ? kv_grow : 32;
        return run_dhara_autofill_bench(runner, vocab, *gemma, aopt);
    }

    if (bench_dhara) {
        DharaBenchOptions dopt;
        dopt.n_seq = dhara_seq;
        dopt.stagger_ms = dhara_stagger;
        dopt.seq_sweep = dhara_sweep;
        dopt.pipeline_only = dhara_pipeline_only;
        dopt.prefix_cache_compare = enable_prefix_cache;
        if (dhara_max_new > 0) dopt.max_new = dhara_max_new;
        if (kv_initial > 0) dopt.kv_initial_dynamic = kv_initial;
        if (kv_grow > 0) dopt.kv_grow_dynamic = kv_grow;
        return run_dhara_bench(runner, vocab, *gemma, dopt);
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