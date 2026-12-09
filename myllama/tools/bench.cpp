#include "tools/bench.h"
#include "engine/generate_options.h"
#include "engine/services/batch_inference/batch_inference.h"
#include "engine/services/prefix_cache/prefix_cache.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace myllama {

using bench_clock = std::chrono::steady_clock;

static double ms_since(bench_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(bench_clock::now() - t0).count();
}

static int32_t argmax(const std::vector<float> & v) {
    return (int32_t) (std::max_element(v.begin(), v.end()) - v.begin());
}

// Decodes exactly n_tokens (end-of-sequence is ignored) so tokens/s is not skewed by early stops.
int run_generate_bench(ModelRunner & runner, const Vocab & vocab, int n_tokens) {
    const std::vector<int32_t> prompt =
        vocab.tokenize(vocab.wrap_user_prompt("Write a short story about a lighthouse keeper."), true);

    runner.kv_clear();
    const auto t_prefill = bench_clock::now();
    int32_t next = argmax(runner.append_tokens(prompt));
    const double prefill_ms = ms_since(t_prefill);

    std::string out = vocab.token_to_piece(next);
    const auto t_decode = bench_clock::now();
    for (int i = 1; i < n_tokens; i++) {
        next = argmax(runner.append_tokens({next}));
        out += vocab.token_to_piece(next);
    }
    const double decode_ms = ms_since(t_decode);
    const int n_decoded = n_tokens - 1;

    printf("prompt  : %zu tokens\n", prompt.size());
    printf("prefill : %8.1f ms  %7.1f tokens/s\n", prefill_ms, prompt.size() * 1000.0 / prefill_ms);
    if (n_decoded > 0) {
        printf("decode  : %8.1f ms  %7.1f tokens/s  (%d tokens, %.2f ms/token)\n",
               decode_ms, n_decoded * 1000.0 / decode_ms, n_decoded, decode_ms / n_decoded);
    }
    printf("output  : %s\n", vocab.pieces_to_text(out).c_str());
    return 0;
}

// Stand-in for prompts the harmonization tool would send: one shared prefix, many short items.
static const char * k_bench_prefix =
    "<start_of_turn>user\n"
    "You are a data quality reviewer for a data harmonization tool. A CSV file is being prepared for "
    "merging into a standard dataset. You will be shown one column at a time and must decide whether a "
    "human needs to review it.\n\n"
    "A column NEEDS REVIEW if any of these hold:\n"
    "- The header is ambiguous, abbreviated, misspelled, or does not describe the values.\n"
    "- Values mix formats (for example dates written as 2024-01-31 and 31/01/2024 in the same column).\n"
    "- Values mix units, currencies, or scales.\n"
    "- Values have the wrong type for the header (text in a numeric column, numbers in a name column).\n"
    "- Many values are empty, or placeholders like N/A, null, -, unknown.\n"
    "- Values look invalid for their meaning (malformed emails, impossible ages, bad country codes).\n\n"
    "A column does NOT need review if the header is clear and every value follows one consistent, valid "
    "format.\n\n"
    "File: customers_2024_q3.csv\nRows: 48\n"
    "Columns: customer_id, full_name, email, dob, signup_date, country, phone, amt, status, notes, age, zip\n\n"
    "First rows:\n"
    "C001,Anna Schmidt,anna.schmidt@example.com,1990-04-12,2024-07-01,DE,+49 30 1234567,120.50,active,,34,10115\n"
    "C002,Rahul Mehta,rahul.m@example,12/05/1988,2024-07-03,India,98450 12345,$99,Active,vip,36,560001\n"
    "C003,Li Wei,li.wei@example.cn,1979-11-30,07/04/2024,CN,+86 10 5555 0101,EUR 80,inactive,N/A,45,100000\n\n";

static const char * k_bench_items[] = {
    "Column: \"customer_id\"\nSample values: \"C001\", \"C002\", \"C003\", \"C004\", \"C005\", \"C006\"\nEmpty values: 0 of 48\nDistinct values: 48\n",
    "Column: \"full_name\"\nSample values: \"Anna Schmidt\", \"Rahul Mehta\", \"Li Wei\", \"Maria Garcia\", \"John Smith\"\nEmpty values: 0 of 48\nDistinct values: 48\n",
    "Column: \"email\"\nSample values: \"anna.schmidt@example.com\", \"rahul.m@example\", \"li.wei@example.cn\", \"maria@@example.com\", \"john.smith@example.com\"\nEmpty values: 3 of 48\nDistinct values: 45\n",
    "Column: \"dob\"\nSample values: \"1990-04-12\", \"12/05/1988\", \"1979-11-30\", \"03.02.1995\", \"1985-07-19\"\nEmpty values: 1 of 48\nDistinct values: 47\n",
    "Column: \"signup_date\"\nSample values: \"2024-07-01\", \"2024-07-03\", \"07/04/2024\", \"2024-07-09\", \"2024-07-12\"\nEmpty values: 0 of 48\nDistinct values: 30\n",
    "Column: \"country\"\nSample values: \"DE\", \"India\", \"CN\", \"ES\", \"US\", \"United Kingdom\", \"FR\"\nEmpty values: 2 of 48\nDistinct values: 11\n",
    "Column: \"phone\"\nSample values: \"+49 30 1234567\", \"98450 12345\", \"+86 10 5555 0101\", \"+34 91 123 4567\", \"555-0100\"\nEmpty values: 4 of 48\nDistinct values: 44\n",
    "Column: \"amt\"\nSample values: \"120.50\", \"$99\", \"EUR 80\", \"45.00\", \"1,200\", \"-\"\nEmpty values: 2 of 48\nDistinct values: 40\n",
    "Column: \"status\"\nSample values: \"active\", \"Active\", \"inactive\", \"ACTIVE\", \"pending\"\nEmpty values: 0 of 48\nDistinct values: 5\n",
    "Column: \"notes\"\nSample values: \"vip\", \"N/A\", \"call back\", \"null\", \"-\"\nEmpty values: 31 of 48\nDistinct values: 9\n",
    "Column: \"age\"\nSample values: \"34\", \"36\", \"45\", \"29\", \"212\", \"41\"\nEmpty values: 0 of 48\nDistinct values: 33\n",
    "Column: \"zip\"\nSample values: \"10115\", \"560001\", \"100000\", \"28001\", \"94105\", \"SW1A 1AA\"\nEmpty values: 1 of 48\nDistinct values: 46\n",
};

static const char * k_bench_question =
    "Does this column need human review? Answer Yes or No.<end_of_turn>\n<start_of_turn>model\n";

int run_prefix_bench(ModelRunner & runner, const Vocab & vocab) {
    PrefixClassifier clf(runner, vocab, {"Yes", "No"});
    const size_t n_items = sizeof(k_bench_items) / sizeof(k_bench_items[0]);
    std::vector<std::string> suffixes;
    for (size_t i = 0; i < n_items; i++) suffixes.push_back(std::string(k_bench_items[i]) + k_bench_question);

    clf.prefix_tokens = vocab.tokenize(k_bench_prefix, true);
    const int n_prefix = (int) clf.prefix_tokens.size();

    std::vector<float> p_full(n_items), p_cached(n_items);
    std::vector<int>   n_suffix(n_items);

    const auto t_full = bench_clock::now();
    for (size_t i = 0; i < n_items; i++) {
        p_full[i]   = clf.classify_uncached(suffixes[i])[0];
        n_suffix[i] = clf.last_suffix_tokens;
    }
    const double full_ms = ms_since(t_full);

    const auto t_cached = bench_clock::now();
    clf.set_prefix(k_bench_prefix);
    const double prefix_ms = ms_since(t_cached);
    for (size_t i = 0; i < n_items; i++) {
        p_cached[i] = clf.classify(suffixes[i])[0];
    }
    const double cached_ms = ms_since(t_cached);

    printf("\n%-14s %8s %10s %10s %8s  %s\n", "item", "tokens", "p(Yes) full", "p(Yes) pfx", "|diff|", "bucket");
    double max_diff = 0.0;
    int n_review = 0;
    for (size_t i = 0; i < n_items; i++) {
        const double d = std::abs((double) p_full[i] - (double) p_cached[i]);
        max_diff = std::max(max_diff, d);
        const bool review = p_cached[i] >= 0.5f;
        n_review += review;
        std::string name(k_bench_items[i] + 9);
        name = name.substr(0, name.find('"'));
        printf("%-14s %8d %10.4f %10.4f %8.5f  %s\n", name.c_str(), n_suffix[i], p_full[i], p_cached[i], d,
               review ? "review needed" : "no review needed");
    }

    double avg_suffix = 0;
    for (int n : n_suffix) avg_suffix += n;
    avg_suffix /= (double) n_items;

    printf("\nprefix tokens: %d | avg item tokens: %.1f | items: %zu | review needed: %d\n",
           n_prefix, avg_suffix, n_items, n_review);
    printf("full re-prefill : %8.1f ms total  (%7.1f ms/item)\n", full_ms, full_ms / n_items);
    printf("prefix cache    : %8.1f ms total  (%7.1f ms/item, incl. one-time prefix %.1f ms)\n",
           cached_ms, cached_ms / n_items, prefix_ms);
    printf("  per item after prefix: %.1f ms\n", (cached_ms - prefix_ms) / n_items);
    printf("speedup: %.2fx | max |p_full - p_cached| = %.5f\n", full_ms / cached_ms, max_diff);
    return 0;
}

int run_requests_bench(ModelRunner & runner, const Vocab & vocab) {
    const size_t n_items = 5;
    std::vector<InferenceRequest> requests;
    for (size_t i = 0; i < n_items; i++) {
        requests.push_back({std::string(k_bench_items[i]) + k_bench_question});
    }

    PrefixClassifier sequential(runner, vocab, {"Yes", "No"});
    const auto t_seq = bench_clock::now();
    sequential.set_prefix(k_bench_prefix);
    std::vector<float> p_seq(n_items);
    for (size_t i = 0; i < n_items; i++) p_seq[i] = sequential.classify(requests[i].suffix)[0];
    const double seq_ms = ms_since(t_seq);

    BatchInference parallel(runner, vocab, {"Yes", "No"});
    parallel.set_shared_prefix(k_bench_prefix);
    const int conc = parallel.choose_concurrency((int) n_items, 0);

    const auto t_par = bench_clock::now();
    const auto results = parallel.run(requests, 0);
    const double par_ms = ms_since(t_par);

    const auto t_force = bench_clock::now();
    parallel.run(requests, 5);
    const double force5_ms = ms_since(t_force);

    double max_diff = 0;
    for (size_t i = 0; i < n_items; i++) {
        max_diff = std::max(max_diff, std::abs((double) p_seq[i] - (double) results[i].label_probs[0]));
    }

    printf("\n5 harmonization requests | auto concurrency = %d (max_slots=%d)\n", conc,
           parallel.max_slots());
    printf("  PrefixClassifier loop (reference)      : %8.1f ms  (%6.1f ms/request)\n", seq_ms,
           seq_ms / n_items);
    printf("  BatchInference::run(auto=0)            : %8.1f ms  (%6.1f ms/request)\n", par_ms,
           par_ms / n_items);
    printf("  BatchInference::run(max_concurrency=5) : %8.1f ms  (parallel slots)\n", force5_ms);
    printf("  |p_ref - p_auto| max = %.5f\n", max_diff);
    return 0;
}

} // namespace myllama
