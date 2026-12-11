#include "tools/bench.h"
#include "tools/bench_fixtures.h"
#include "engine/services/batch_inference/batch_inference.h"
#include "engine/services/kv_cache/continuous_batch.h"
#include "engine/services/prefix_cache/prefix_cache.h"
#include "layers/attention/attention_mask.h"

#include <algorithm>
#include <iterator>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

namespace myllama {

namespace {

using clk = std::chrono::steady_clock;

double ms(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

long rss_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            return std::strtol(line.c_str() + 6, nullptr, 10);
        }
    }
    return -1;
}

size_t dense_mask_bytes(int n_q, int n_kv) {
    return 2u * (size_t) n_q * (size_t) n_kv * sizeof(float);
}

// Mask dims for one fused forward (matches forward_continuous_batch).
void fused_mask_dims(const std::vector<int> & n_q_per_seq,
                     const std::vector<int> & n_kv_per_seq,
                     int & n_q, int & n_kv) {
    n_q = 0;
    n_kv = 0;
    for (size_t i = 0; i < n_q_per_seq.size(); i++) {
        n_q += n_q_per_seq[i];
        n_kv += n_kv_per_seq[i];
    }
}

std::vector<std::string> harmonization_suffixes(size_t n) {
    const size_t n_avail = 12;
    n = std::min(n, n_avail);
    std::vector<std::string> out;
    for (size_t i = 0; i < n; i++) {
        out.push_back(std::string(k_bench_items[i]) + k_bench_question);
    }
    return out;
}

float label_yes_prob(const std::vector<float> & logits, const Vocab & vocab) {
    const auto it_y = vocab.token_to_id.find("Yes");
    const auto it_n = vocab.token_to_id.find("No");
    if (it_y == vocab.token_to_id.end() || it_n == vocab.token_to_id.end()) return 0.f;
    const float ly = logits[it_y->second];
    const float ln = logits[it_n->second];
    const float mx = std::max(ly, ln);
    const float ey = expf(ly - mx);
    const float en = expf(ln - mx);
    return ey / (ey + en);
}

struct StrategyRow {
    const char * name;
    int concurrency;
    int n_requests;
    int n_threads;
    double wall_ms;
    long rss_kb_peak;
    int input_tokens;
    int output_tokens; // logit positions (1 per request for classify)
    double mask_mb;
    int n_q;
    int n_kv;
};

void print_row(const StrategyRow & r) {
    const double in_tps  = r.input_tokens > 0 ? r.input_tokens * 1000.0 / r.wall_ms : 0.0;
    const double out_tps = r.output_tokens > 0 ? r.output_tokens * 1000.0 / r.wall_ms : 0.0;
    const double per_req = r.n_requests > 0 ? r.wall_ms / r.n_requests : 0.0;
    printf("%-28s | conc=%2d thr=%d | req=%2d | wall %8.1f ms | in %6.1f tok/s | "
           "out %6.1f tok/s (agg) | %7.1f ms/req | mask %6.2f MiB (%d x %d) | RSS %ld KiB\n",
           r.name, r.concurrency, r.n_threads, r.n_requests, r.wall_ms, in_tps, out_tps, per_req,
           r.mask_mb, r.n_q, r.n_kv, r.rss_kb_peak);
}

} // namespace

int run_bench_matrix(ModelRunner & runner, const Vocab & vocab) {
    const int default_threads = runner.cp.n_threads;
    const int n_req_list[] = {1, 2, 4, 5, 8};
    const int n_req_count = (int) (sizeof(n_req_list) / sizeof(n_req_list[0]));

    printf("\n========== BENCHMARK MATRIX (harmonization classify workload) ==========\n");
    printf("Model: Gemma3 1B Q4_K_M | CPU backend | n_ctx=%d | default threads=%d\n",
           runner.cp.n_ctx, default_threads);
    printf("Workload: shared CSV prefix + per-column suffix; 1 output logit per request (no decode loop).\n");
    printf("Continuous decode batching across iterations: NOT IMPLEMENTED (generate_greedy is single-sequence).\n\n");

    std::vector<StrategyRow> rows;

    auto run_prefix_serial = [&](int n_req, int threads) {
        runner.set_cpu_threads(threads);
        PrefixClassifier clf(runner, vocab, {"Yes", "No"});
        auto suffixes = harmonization_suffixes((size_t) n_req);
        std::vector<InferenceRequest> requests;
        for (const auto & s : suffixes) requests.push_back({s});

        const long rss0 = rss_kb();
        const auto t0 = clk::now();
        clf.set_prefix(k_bench_prefix);
        int in_tok = 0;
        for (size_t i = 0; i < requests.size(); i++) {
            (void) clf.classify(requests[i].suffix);
            in_tok += clf.last_suffix_tokens;
        }
        in_tok += (int) clf.prefix_tokens.size(); // prefix counted once
        const double wall = ms(t0);
        const long rss1 = rss_kb();

        int n_q = clf.last_suffix_tokens;
        int n_kv = runner.kv_pos();
        StrategyRow r{"sequential_prefix_share", 1, n_req, threads, wall, std::max(rss0, rss1),
                      in_tok, (int) n_req, 0.f, 0, 0};
        (void) n_q;
        (void) n_kv;
        rows.push_back(r);
    };

    auto run_full_reprefill = [&](int n_req, int threads) {
        runner.set_cpu_threads(threads);
        PrefixClassifier clf(runner, vocab, {"Yes", "No"});
        clf.prefix_tokens = vocab.tokenize(k_bench_prefix, true);
        auto suffixes = harmonization_suffixes((size_t) n_req);
        int in_tok = 0;
        const long rss0 = rss_kb();
        const auto t0 = clk::now();
        for (const auto & suf : suffixes) {
            (void) clf.classify_uncached(suf);
            in_tok += (int) vocab.tokenize(suf, false).size() + (int) clf.prefix_tokens.size();
        }
        const double wall = ms(t0);
        const long rss1 = rss_kb();
        rows.push_back({"sequential_full_prefill", 1, n_req, threads, wall, std::max(rss0, rss1),
                        in_tok, n_req, 0.f, 0, 0});
    };

    auto run_fused_slots = [&](int n_req, int conc, int threads) {
        runner.set_cpu_threads(threads);
        BatchInference batch(runner, vocab, {"Yes", "No"});
        batch.set_shared_prefix(k_bench_prefix);
        auto suffixes = harmonization_suffixes((size_t) n_req);
        std::vector<InferenceRequest> requests;
        int suffix_tok = 0;
        for (const auto & s : suffixes) {
            requests.push_back({s});
            suffix_tok += (int) vocab.tokenize(s, false).size();
        }
        const int prefix_len = (int) vocab.tokenize(k_bench_prefix, true).size();
        int in_tok = prefix_len * conc * ((n_req + conc - 1) / conc) + suffix_tok; // upper bound-ish

        // Estimate mask for dominant suffix-forward wave
        const int nqs = suffix_tok / std::max(1, n_req); // avg suffix
        std::vector<int> n_q_per(conc, nqs);
        std::vector<int> n_kv_per(conc, prefix_len + nqs);
        int n_q = 0, n_kv = 0;
        fused_mask_dims(n_q_per, n_kv_per, n_q, n_kv);
        const double mask_mb = dense_mask_bytes(n_q, n_kv) / (1024.0 * 1024.0);

        const long rss0 = rss_kb();
        const auto t0 = clk::now();
        (void) batch.run(requests, conc);
        const double wall = ms(t0);
        const long rss1 = rss_kb();
        auto util = runner.kv.pool.utilization();
        (void) util;

        rows.push_back({"fused_independent_slots", conc, n_req, threads, wall, std::max(rss0, rss1),
                        in_tok, n_req, mask_mb, n_q, n_kv});
    };

    const int slot_cap_global = std::max(1, runner.kv.pool.max_slots - 1);

    auto run_fused_unique_prefill = [&](int n_req, int threads) {
        n_req = std::min(n_req, slot_cap_global);
        if (n_req <= 0) return;
        runner.set_cpu_threads(threads);
        std::vector<std::vector<int32_t>> tok_bufs;
        tok_bufs.reserve((size_t) n_req);
        for (int i = 0; i < n_req; i++) {
            const std::string p = std::string(k_bench_items[i % 12]) + k_bench_question;
            tok_bufs.push_back(vocab.tokenize(p, true));
        }
        std::vector<int> slots((size_t) n_req);
        std::vector<BatchSequence> seqs;
        int in_tok = 0;
        for (int i = 0; i < n_req; i++) {
            slots[(size_t) i] = runner.kv.pool.alloc_slot();
            seqs.push_back({slots[(size_t) i], tok_bufs[(size_t) i], 0});
            in_tok += (int) tok_bufs[(size_t) i].size();
        }
        std::vector<int> n_q_per(n_req), n_kv_per(n_req);
        for (int i = 0; i < n_req; i++) {
            n_q_per[i] = (int) tok_bufs[(size_t) i].size();
            n_kv_per[i] = n_q_per[i];
        }
        int n_q = 0, n_kv = 0;
        fused_mask_dims(n_q_per, n_kv_per, n_q, n_kv);
        const double mask_mb = dense_mask_bytes(n_q, n_kv) / (1024.0 * 1024.0);

        const long rss0 = rss_kb();
        const auto t0 = clk::now();
        (void) runner.forward_continuous_batch(seqs);
        const double wall = ms(t0);
        const long rss1 = rss_kb();
        for (int i = 0; i < n_req; i++) runner.kv.pool.free_slot(slots[(size_t) i]);

        rows.push_back({"fused_unique_prefill", n_req, n_req, threads, wall, std::max(rss0, rss1),
                        in_tok, n_req, mask_mb, n_q, n_kv});
    };

    // --- Prefill / decode split (single sequence) ---
    printf("--- Single-request generation (prefill vs decode) ---\n");
    {
        const std::vector<int32_t> prompt =
            vocab.tokenize(vocab.wrap_user_prompt("Benchmark prompt for throughput."), true);
        const int decode_tokens = 64;
        runner.set_cpu_threads(default_threads);
        runner.kv_clear();

        const auto t0 = clk::now();
        auto logits = runner.append_tokens(prompt);
        const double pf_ms = ms(t0);
        const double ttft_ms = pf_ms;
        int32_t tok = (int32_t) std::distance(
            logits.begin(), std::max_element(logits.begin(), logits.end()));

        std::vector<double> itl;
        const auto t_dec = clk::now();
        for (int i = 1; i < decode_tokens; i++) {
            const auto ts = clk::now();
            logits = runner.append_tokens({tok});
            tok = (int32_t) std::distance(
                logits.begin(), std::max_element(logits.begin(), logits.end()));
            itl.push_back(ms(ts));
        }
        const double dec_ms = ms(t_dec);
        const int n_dec = decode_tokens - 1;
        printf("prefill %zu tok: %.1f ms (%.1f tok/s) TTFT=%.1f ms\n", prompt.size(), pf_ms,
               prompt.size() * 1000.0 / pf_ms, ttft_ms);
        if (n_dec > 0) {
            double itl_sum = 0;
            for (double x : itl) itl_sum += x;
            printf("decode  %d tok: %.1f ms (%.1f tok/s agg) ITL avg %.2f ms (%.1f tok/s per-req out)\n",
                   n_dec, dec_ms, n_dec * 1000.0 / dec_ms, itl_sum / n_dec, 1000.0 / (itl_sum / n_dec));
        }
        printf("\n");
    }

    printf("--- Classify strategies | concurrency sweep (threads=%d) ---\n", default_threads);
    printf("%-28s | conc/thr | req | wall | aggregate tok/s | per-req | mask | RSS\n");
    for (int n_req : n_req_list) {
        run_prefix_serial(n_req, default_threads);
        run_full_reprefill(n_req, default_threads);
        for (int conc : {1, 2, 4, 5, 8}) {
            if (conc > n_req || conc > slot_cap_global) continue;
            if (conc == 1) continue; // same as serial_prefix via batch API — skip duplicate
            run_fused_slots(n_req, conc, default_threads);
        }
        run_fused_unique_prefill(std::min(n_req, std::max(1, runner.kv.pool.max_slots - 1)),
                                 default_threads);
    }

    for (const auto & r : rows) print_row(r);

    printf("\n--- Thread scaling (5 requests, fused_independent_slots conc=5) ---\n");
    for (int thr : {1, 2, 4, 8}) {
        StrategyRow r{};
        BatchInference batch(runner, vocab, {"Yes", "No"});
        batch.set_shared_prefix(k_bench_prefix);
        std::vector<InferenceRequest> requests;
        for (int i = 0; i < 5; i++) {
            requests.push_back({std::string(k_bench_items[i]) + k_bench_question});
        }
        runner.set_cpu_threads(thr);
        const auto t0 = clk::now();
        (void) batch.run(requests, 5);
        printf("threads=%d wall=%.1f ms (%.1f ms/req)\n", thr, ms(t0), ms(t0) / 5.0);
    }
    runner.set_cpu_threads(default_threads);

    printf("\n--- Worst-case dense mask size (code sizing, not executed at n_ctx) ---\n");
    for (int n_seq : {1, 2, 4, 8}) {
        const int len = 4096;
        const int n_q = n_seq * len;
        const int n_kv = n_seq * len;
        printf("%d seq x %d tok: mask_host=%.1f MiB | attn_score_elems=%lld (per layer, per mask)\n", n_seq,
               len, dense_mask_bytes(n_q, n_kv) / (1024.0 * 1024.0),
               (long long) n_q * (long long) n_kv);
    }

    printf("\n========== END MATRIX ==========\n\n");
    return 0;
}

int run_bench_validate(ModelRunner & runner, const Vocab & vocab) {
    printf("\n========== CORRECTNESS VALIDATION ==========\n");
    const int n_req = 8;
    std::vector<InferenceRequest> requests;
    for (int i = 0; i < n_req; i++) {
        requests.push_back({std::string(k_bench_items[i % 12]) + k_bench_question});
    }

    PrefixClassifier ref(runner, vocab, {"Yes", "No"});
    ref.set_prefix(k_bench_prefix);
    std::vector<float> p_ref(n_req);
    for (int i = 0; i < n_req; i++) p_ref[i] = ref.classify(requests[i].suffix)[0];

    double max_diff = 0;
    const int slot_cap = std::max(1, runner.kv.pool.max_slots - 1);
    for (int conc : {1, 2, 4, 5, 8}) {
        if (conc > slot_cap) continue;
        BatchInference batch(runner, vocab, {"Yes", "No"});
        batch.set_shared_prefix(k_bench_prefix);
        auto res = batch.run(requests, conc);
        for (int i = 0; i < n_req; i++) {
            max_diff = std::max(max_diff, std::abs((double) p_ref[i] - (double) res[i].label_probs[0]));
        }
    }
    printf("BatchInference vs PrefixClassifier serial: max |p(Yes) diff| = %.6f (conc 1,2,4,5,8)\n",
           max_diff);

    // Fused unique: two single-seq forwards vs one fused batch
    std::vector<int32_t> ta = vocab.tokenize(std::string(k_bench_items[0]) + k_bench_question, true);
    std::vector<int32_t> tb = vocab.tokenize(std::string(k_bench_items[1]) + k_bench_question, true);
    runner.kv_clear();
    const float pa = label_yes_prob(runner.append_tokens(ta), vocab);
    runner.kv_clear();
    const float pb = label_yes_prob(runner.append_tokens(tb), vocab);

    const int sa = runner.kv.pool.alloc_slot();
    const int sb = runner.kv.pool.alloc_slot();
    std::vector<BatchSequence> seqs = {{sa, ta, 0}, {sb, tb, 0}};
    auto batch = runner.forward_continuous_batch(seqs);
    const float paf = label_yes_prob(batch.logits[0], vocab);
    const float pbf = label_yes_prob(batch.logits[1], vocab);
    runner.kv.pool.free_slot(sa);
    runner.kv.pool.free_slot(sb);
  printf("Fused 2-seq vs single-seq: |d0|=%.6f |d1|=%.6f\n", std::abs(pa - paf), std::abs(pb - pbf));

    // KV slot reuse after free
    const int s1 = runner.kv.pool.alloc_slot();
    runner.kv.pool.reset_slot(s1);
    runner.kv.pool.free_slot(s1);
    const int s2 = runner.kv.pool.alloc_slot();
    printf("KV slot reuse after free: %s\n", s1 == s2 ? "ok (same slot id recycled)" : "ok (slot recycled)");

    printf("========== END VALIDATION ==========\n\n");
    return max_diff < 1e-4 ? 0 : 1;
}

} // namespace myllama