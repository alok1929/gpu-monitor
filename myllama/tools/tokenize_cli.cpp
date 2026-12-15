#include "tokenizer/vocab.h"
#include "utils/gguf.h"
#include "common.h"

#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

using namespace myllama;

static void print_ids(const std::vector<int32_t> & ids) {
    printf("[");
    for (size_t i = 0; i < ids.size(); i++) {
        if (i) printf(", ");
        printf("%d", ids[i]);
    }
    printf("]\n");
}

int main(int argc, char ** argv) {
    const char * model = "models/gemma-3-1b-it-Q4_K_M.gguf";
    std::string file;
    std::string prompt;
    bool wrap = false;
    bool no_bos = false;
    bool no_parse_special = false;
    bool show_count = false;
    bool bench = false;
    int bench_iters = 20;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        if (a == "-m" && i + 1 < argc) model = argv[++i];
        else if (a == "-f" && i + 1 < argc) file = argv[++i];
        else if (a == "-p" && i + 1 < argc) prompt = argv[++i];
        else if (a == "--wrap") wrap = true;
        else if (a == "--no-bos") no_bos = true;
        else if (a == "--no-parse-special") no_parse_special = true;
        else if (a == "--show-count") show_count = true;
        else if (a == "--bench") {
            bench = true;
            if (i + 1 < argc && argv[i + 1][0] != '-') bench_iters = std::atoi(argv[++i]);
        } else if (a == "-h" || a == "--help") {
            fprintf(stderr,
                    "Usage: %s -m model.gguf [-p text | -f file | --stdin] [--wrap] [--no-bos] "
                    "[--no-parse-special] [--show-count] [--bench [N]]\n",
                    argv[0]);
            return 0;
        } else if (a == "--stdin") {
            std::ostringstream ss;
            ss << std::cin.rdbuf();
            prompt = ss.str();
        } else {
            model = argv[i];
        }
    }

    if (!file.empty()) {
        std::ifstream in(file);
        if (!in) {
            fprintf(stderr, "cannot open %s\n", file.c_str());
            return 1;
        }
        std::ostringstream ss;
        ss << in.rdbuf();
        prompt = ss.str();
    }

    Vocab vocab;
    { GgufFile gf(model); vocab.load(gf); }
    if (wrap) prompt = vocab.wrap_user_prompt(prompt);

    auto run_once = [&]() {
        return vocab.tokenize(prompt, /*add_special=*/!no_bos, /*parse_special=*/!no_parse_special);
    };

    if (bench) {
        // warmup
        auto warm = run_once();
        (void) warm;
        const auto t0 = std::chrono::steady_clock::now();
        size_t n = 0;
        for (int i = 0; i < bench_iters; i++) {
            auto ids = run_once();
            n = ids.size();
        }
        const auto t1 = std::chrono::steady_clock::now();
        const double ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count() / bench_iters;
        printf("bench_iters=%d n_tokens=%zu avg_ms=%.3f\n", bench_iters, n, ms);
        return 0;
    }

    const std::vector<int32_t> ids = run_once();
    if (show_count) printf("n_tokens=%zu\n", ids.size());
    print_ids(ids);
    return 0;
}
