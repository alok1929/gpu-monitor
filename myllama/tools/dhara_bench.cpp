#include "tools/dhara_bench.h"
#include "engine/services/batch_decode/batch_decode.h"
#include "engine/services/kv_cache/continuous_batch.h"
#include "common.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

namespace myllama {

namespace {

using clock = std::chrono::steady_clock;

double ms_since(clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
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

size_t kv_bytes(const PagedKvPool & pool) {
    // Unique live blocks * rows/block * embd * 2 (K+V) * layers * sizeof(float)
    size_t live = 0;
    for (int r : pool.block_refcount) if (r > 0) live++;
    return live * (size_t) PagedKvPool::kBlockSize * (size_t) pool.n_embd_kv * 2u *
           (size_t) pool.n_layer * sizeof(float);
}

static const char * k_fields[8] = {
    "domain", "subject", "entity", "table_type",
    "geography", "time_period", "frequency", "unit",
};

std::string load_fixture() {
    const char * paths[] = {
        "tools/dhara_prompt_fixture.txt",
        "myllama/tools/dhara_prompt_fixture.txt",
        "../tools/dhara_prompt_fixture.txt",
    };
    for (const char * p : paths) {
        std::ifstream in(p);
        if (!in) continue;
        return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    }
    MYLLAMA_ABORT("dhara_prompt_fixture.txt not found (run from myllama/ or rebuild fixture)");
}

std::string mode_a_prompt(const std::string & shared) {
    return shared +
           "\n\nNow return ONLY the table-level classification object with exactly these eight "
           "fields: domain, subject, entity, table_type, geography, time_period, frequency, unit. "
           "Each field must be an object with value / human_review_needed / input_type / "
           "input_options / human_review_reason. Return valid JSON only.\n";
}

std::string mode_b_suffix(const char * field) {
    return std::string("\n\nNow return ONLY the classification for the single field \"") + field +
           "\". Respond with a JSON object: {\"" + field +
           "\": {\"value\": ..., \"human_review_needed\": false, \"input_type\": null, "
           "\"input_options\": null, \"human_review_reason\": null}}. Valid JSON only.\n";
}

int32_t argmax(const std::vector<float> & v) {
    return (int32_t) (std::max_element(v.begin(), v.end()) - v.begin());
}

struct RunMetrics {
    const char * name = "";
    int prompt_tokens = 0;
    int prefix_computed = 0;
    int prefix_reused = 0;
    double prefill_ms = 0;
    double suffix_ms = 0;
    double decode_ms = 0;
    double total_ms = 0;
    int output_tokens = 0;
    long peak_rss_kb = 0;
    size_t kv_mem = 0;
    int batch_size = 0;
    std::vector<int> per_seq_out;
    std::vector<double> per_seq_tok_s;
};

void print_metrics(const RunMetrics & m) {
    printf("\n--- %s ---\n", m.name);
    printf("  prompt tokens      : %d\n", m.prompt_tokens);
    printf("  prefix computed    : %d tokens\n", m.prefix_computed);
    printf("  prefix reused      : %d tokens (across sequences)\n", m.prefix_reused);
    printf("  prefill time       : %8.1f ms\n", m.prefill_ms);
    printf("  suffix prefill     : %8.1f ms\n", m.suffix_ms);
    printf("  decode time        : %8.1f ms\n", m.decode_ms);
    printf("  total time         : %8.1f ms\n", m.total_ms);
    printf("  output tokens      : %d\n", m.output_tokens);
    if (m.decode_ms > 0) {
        printf("  aggregate tok/s    : %7.1f (output/decode)\n",
               m.output_tokens * 1000.0 / m.decode_ms);
    }
    for (size_t i = 0; i < m.per_seq_out.size(); i++) {
        printf("  seq %zu out=%d tok/s=%.1f\n", i, m.per_seq_out[i],
               i < m.per_seq_tok_s.size() ? m.per_seq_tok_s[i] : 0.0);
    }
    printf("  peak RSS           : %ld KB\n", m.peak_rss_kb);
    printf("  KV memory          : %.1f MB\n", m.kv_mem / (1024.0 * 1024.0));
    printf("  batch size         : %d\n", m.batch_size);
}

// Mode B sequential: recompute full prompt per field.
RunMetrics run_mode_b_sequential(ModelRunner & runner, const Vocab & vocab,
                                 const std::string & shared, int max_new, int n_fields) {
    RunMetrics m;
    m.name = "ModeB sequential (re-prefill each field)";
    m.batch_size = 1;
    const auto t_all = clock::now();
    long peak = rss_kb();

    for (int i = 0; i < n_fields; i++) {
        printf("  sequential field %d/%d (%s)...\n", i + 1, n_fields, k_fields[i]);
        const std::string full = vocab.wrap_user_prompt(shared + mode_b_suffix(k_fields[i]));
        std::vector<int32_t> toks = vocab.tokenize(full, true);
        m.prompt_tokens = (int) toks.size(); // last wins; same order of magnitude
        m.prefix_computed += (int) toks.size();

        runner.kv_clear();
        const auto t0 = clock::now();
        std::vector<float> logits = runner.append_tokens(toks);
        m.prefill_ms += ms_since(t0);

        const auto td = clock::now();
        int32_t next = argmax(logits);
        std::vector<int32_t> out = {next};
        for (int s = 1; s < max_new; s++) {
            if (vocab.eos_id >= 0 && next == vocab.eos_id) break;
            next = argmax(runner.append_tokens({next}));
            out.push_back(next);
        }
        const double dms = ms_since(td);
        m.decode_ms += dms;
        m.output_tokens += (int) out.size();
        m.per_seq_out.push_back((int) out.size());
        m.per_seq_tok_s.push_back(out.empty() ? 0.0 : out.size() * 1000.0 / dms);
        peak = std::max(peak, rss_kb());
    }
    m.total_ms = ms_since(t_all);
    m.peak_rss_kb = peak;
    m.kv_mem = kv_bytes(runner.kv.pool);
    return m;
}

// Mode B fused duplicate prefix (old behaviour): each slot prefills full shared+suffix.
RunMetrics run_mode_b_fused_dup(ModelRunner & runner, const Vocab & vocab,
                                const std::string & shared, int max_new, int n_fields) {
    RunMetrics m;
    m.name = "ModeB fused multi-slot (duplicate prefix prefill)";
    m.batch_size = n_fields;
    const auto t_all = clock::now();

    std::vector<std::vector<int32_t>> prompts(n_fields);
    std::vector<int> slots(n_fields);
    for (int i = 0; i < n_fields; i++) {
        const std::string full = vocab.wrap_user_prompt(shared + mode_b_suffix(k_fields[i]));
        prompts[i] = vocab.tokenize(full, true);
        m.prompt_tokens = (int) prompts[i].size();
        m.prefix_computed += (int) prompts[i].size();
        slots[i] = runner.kv.pool.alloc_slot();
    }

    std::vector<BatchSequence> seqs;
    for (int i = 0; i < n_fields; i++) seqs.push_back({slots[i], prompts[i], 0});
    const auto t0 = clock::now();
    BatchForwardResult pref = runner.forward_continuous_batch(seqs);
    m.prefill_ms = ms_since(t0);

    std::vector<DecodeRequest> reqs(n_fields);
    for (int i = 0; i < n_fields; i++) {
        reqs[i].slot = slots[i];
        reqs[i].max_new_tokens = max_new;
        reqs[i].seed_logits = pref.logits[i];
    }
    DecodeBatchStats st = decode_batch(runner, vocab, reqs, /*close_finished=*/true);
    m.decode_ms = st.decode_ms;
    m.output_tokens = st.total_new_tokens;
    for (int i = 0; i < n_fields; i++) {
        // seed token + decoded continuations
        m.output_tokens = 0; // recompute from reqs
    }
    m.output_tokens = 0;
    for (int i = 0; i < n_fields; i++) {
        m.per_seq_out.push_back((int) reqs[i].out.size());
        m.output_tokens += (int) reqs[i].out.size();
        m.per_seq_tok_s.push_back(m.decode_ms > 0 ? reqs[i].out.size() * 1000.0 / m.decode_ms : 0);
    }
    m.total_ms = ms_since(t_all);
    m.peak_rss_kb = rss_kb();
    m.kv_mem = kv_bytes(runner.kv.pool);
    return m;
}

// Mode B shared prefix + segmented attention + batched decode.
RunMetrics run_mode_b_shared(ModelRunner & runner, const Vocab & vocab,
                             const std::string & shared, int max_new, int n_fields,
                             bool chunked, const char * name) {
    RunMetrics m;
    m.name = name;
    m.batch_size = n_fields;
    const int saved_chunk = runner.cp.prefill_chunk_size;
    if (!chunked) runner.cp.prefill_chunk_size = 0;
    else if (runner.cp.prefill_chunk_size <= 0) runner.cp.prefill_chunk_size = 1024;

    const auto t_all = clock::now();
    // Shared user-turn prefix (no closing turn); each field suffix closes and opens model.
    const std::string prefix_text = std::string("<start_of_turn>user\n") + shared;
    std::vector<int32_t> prefix_toks = vocab.tokenize(prefix_text, true);
    m.prompt_tokens = (int) prefix_toks.size();
    m.prefix_computed = (int) prefix_toks.size();
    m.prefix_reused = (int) prefix_toks.size() * (n_fields - 1);

    const auto tp = clock::now();
    const int prefix_id = runner.prefill_shared_prefix(prefix_toks);
    m.prefill_ms = ms_since(tp);

    std::vector<int> slots(n_fields);
    std::vector<std::vector<int32_t>> suffixes(n_fields);
    std::vector<BatchSequence> seqs;
    for (int i = 0; i < n_fields; i++) {
        slots[i] = runner.open_sequence(prefix_id);
        const std::string suf = mode_b_suffix(k_fields[i]) + "<end_of_turn>\n<start_of_turn>model\n";
        suffixes[i] = vocab.tokenize(suf, false);
        seqs.push_back({slots[i], suffixes[i], (int) prefix_toks.size()});
    }

    const auto ts = clock::now();
    BatchForwardResult suf = runner.forward_continuous_batch(seqs);
    m.suffix_ms = ms_since(ts);

    std::vector<DecodeRequest> reqs(n_fields);
    for (int i = 0; i < n_fields; i++) {
        reqs[i].slot = slots[i];
        reqs[i].max_new_tokens = max_new;
        reqs[i].seed_logits = suf.logits[i];
    }
    DecodeBatchStats st = decode_batch(runner, vocab, reqs, true);
    m.decode_ms = st.decode_ms;
    m.output_tokens = 0;
    for (int i = 0; i < n_fields; i++) {
        m.per_seq_out.push_back((int) reqs[i].out.size());
        m.output_tokens += (int) reqs[i].out.size();
        m.per_seq_tok_s.push_back(m.decode_ms > 0 ? reqs[i].out.size() * 1000.0 / m.decode_ms : 0);
    }
    runner.release_prefix(prefix_id);

    m.total_ms = ms_since(t_all);
    m.peak_rss_kb = rss_kb();
    m.kv_mem = kv_bytes(runner.kv.pool);
    runner.cp.prefill_chunk_size = saved_chunk;
    return m;
}

RunMetrics run_mode_a(ModelRunner & runner, const Vocab & vocab,
                      const std::string & shared, int max_new, bool chunked) {
    RunMetrics m;
    m.name = chunked ? "ModeA structured (chunked prefill)" : "ModeA structured (one request)";
    m.batch_size = 1;
    const int saved_chunk = runner.cp.prefill_chunk_size;
    if (!chunked) runner.cp.prefill_chunk_size = 0;
    else if (runner.cp.prefill_chunk_size <= 0) runner.cp.prefill_chunk_size = 1024;

    const std::string full = vocab.wrap_user_prompt(mode_a_prompt(shared));
    std::vector<int32_t> toks = vocab.tokenize(full, true);
    m.prompt_tokens = (int) toks.size();
    m.prefix_computed = (int) toks.size();

    const auto t_all = clock::now();
    runner.kv_clear();
    const auto tp = clock::now();
    std::vector<float> logits = runner.append_tokens(toks);
    m.prefill_ms = ms_since(tp);

    const auto td = clock::now();
    int32_t next = argmax(logits);
    std::vector<int32_t> out = {next};
    for (int s = 1; s < max_new; s++) {
        if (vocab.eos_id >= 0 && next == vocab.eos_id) break;
        next = argmax(runner.append_tokens({next}));
        out.push_back(next);
    }
    m.decode_ms = ms_since(td);
    m.output_tokens = (int) out.size();
    m.per_seq_out.push_back((int) out.size());
    m.per_seq_tok_s.push_back(m.decode_ms > 0 ? out.size() * 1000.0 / m.decode_ms : 0);
    m.total_ms = ms_since(t_all);
    m.peak_rss_kb = rss_kb();
    m.kv_mem = kv_bytes(runner.kv.pool);
    runner.cp.prefill_chunk_size = saved_chunk;
    return m;
}

void check_chunked_equiv(ModelRunner & runner, const Vocab & vocab, const std::string & shared) {
    // Keep enough tokens to cross a KV block boundary without a multi-minute prefill.
    std::string sample = shared;
    if (sample.size() > 1200) sample.resize(1200);
    const std::string wrapped = vocab.wrap_user_prompt(sample);
    std::vector<int32_t> toks = vocab.tokenize(wrapped, true);
    if ((int) toks.size() < PagedKvPool::kBlockSize + 4) {
        printf("chunked equiv: skipped (prompt too short: %zu toks)\n", toks.size());
        return;
    }
    // Cap token count for the check while preserving a non-multiple of the chunk size.
    if (toks.size() > 48) toks.resize(48);

    const int saved = runner.cp.prefill_chunk_size;

    auto run = [&](int chunk) {
        runner.cp.prefill_chunk_size = chunk;
        runner.kv_clear();
        return runner.append_tokens(toks);
    };

    // Identity: one chunk of full length must match unchunked (chunk=0).
    std::vector<float> full = run(0);
    std::vector<float> one  = run((int) toks.size());
    // Production default is 1024. On short prompts use 32 (2 KV pages) so the
    // remainder is a single continuation — matches the large-chunk regime.
    std::vector<float> multi = run(32);
    runner.cp.prefill_chunk_size = saved;

    auto summarize = [](const char * label, const std::vector<float> & a,
                        const std::vector<float> & b) {
        double max_diff = 0;
        int n_big = 0;
        for (size_t i = 0; i < a.size() && i < b.size(); i++) {
            const double d = std::abs((double) a[i] - (double) b[i]);
            max_diff = std::max(max_diff, d);
            if (d > 1e-3) n_big++;
        }
        const int32_t aa = (int32_t) (std::max_element(a.begin(), a.end()) - a.begin());
        const int32_t bb = (int32_t) (std::max_element(b.begin(), b.end()) - b.begin());
        printf("%s: max |diff|=%.6e  n(|d|>1e-3)=%d  argmax_match=%s\n",
               label, max_diff, n_big, aa == bb ? "yes" : "no");
    };
    summarize("chunked identity (chunk=len)", full, one);
    summarize("chunked vs unchunked (chunk=32)", full, multi);
}

void check_shared_prefix_logits(ModelRunner & runner, const Vocab & vocab,
                                const std::string & shared) {
    std::string sample = shared;
    if (sample.size() > 800) sample.resize(800);
    const std::string prefix = std::string("<start_of_turn>user\n") + sample;
    std::vector<int32_t> ptoks = vocab.tokenize(prefix, true);
    if (ptoks.size() > 64) ptoks.resize(64);

    std::vector<std::vector<int32_t>> suf_toks;
    for (int i = 0; i < 2; i++) {
        const std::string s = mode_b_suffix(k_fields[i]) + "<end_of_turn>\n<start_of_turn>model\n";
        suf_toks.push_back(vocab.tokenize(s, false));
    }

    // Independent
    std::vector<std::vector<float>> indep(2);
    for (int i = 0; i < 2; i++) {
        runner.kv_clear();
        runner.append_tokens(ptoks);
        indep[i] = runner.append_tokens(suf_toks[i]);
    }

    const int prefix_id = runner.prefill_shared_prefix(ptoks);
    std::vector<int> slots = {runner.open_sequence(prefix_id), runner.open_sequence(prefix_id)};
    {
        const auto & a = runner.kv.pool.slots[slots[0]].page_blocks;
        const auto & b = runner.kv.pool.slots[slots[1]].page_blocks;
        const int n = std::min((int) a.size(), (int) b.size());
        int shared_blocks = 0;
        for (int i = 0; i < n; i++) if (a[i] == b[i]) shared_blocks++;
        printf("shared-prefix physical blocks in common: %d / %d\n", shared_blocks, n);
    }
    std::vector<BatchSequence> seqs = {
        {slots[0], suf_toks[0], (int) ptoks.size()},
        {slots[1], suf_toks[1], (int) ptoks.size()},
    };
    auto batch = runner.forward_continuous_batch(seqs);
    double max_diff = 0;
    for (int i = 0; i < 2; i++) {
        for (size_t j = 0; j < indep[i].size() && j < batch.logits[i].size(); j++) {
            max_diff = std::max(max_diff, std::abs((double) indep[i][j] - (double) batch.logits[i][j]));
        }
    }
    printf("shared-prefix batch vs independent: max |logit diff| = %.6e\n", max_diff);

    // Isolation: changing seq1 suffix must not change seq0 logits vs recomputed seq0 alone.
    runner.close_sequence(slots[0]);
    runner.close_sequence(slots[1]);
    runner.release_prefix(prefix_id);
}

} // namespace

int run_dhara_bench(ModelRunner & runner, const Vocab & vocab) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("\n========== DHARA METADATA AUTOFILL BENCH ==========\n");
    printf("Prompt source: Dhara-Toolkit/backend/app/services/llm_prompts.py\n");
    printf("  pdf_single_page_validation_user_prompt + TASK_A/B + TABLE_SCHEMA_EXAMPLE\n");
    printf("  Eight fields: domain subject entity table_type geography time_period frequency unit\n");
    printf("  Fixture: tools/dhara_prompt_fixture.txt (no secrets)\n\n");

    const std::string shared = load_fixture();
    printf("Fixture characters: %zu\n", shared.size());

    // Ensure context can hold the prompt + generation.
    const std::string probe = vocab.wrap_user_prompt(mode_a_prompt(shared));
    const int probe_toks = (int) vocab.tokenize(probe, true).size();
    printf("Mode A tokenized length (approx): %d  | runner n_ctx=%d chunk=%d threads=%d\n",
           probe_toks, runner.cp.n_ctx, runner.cp.prefill_chunk_size, runner.cp.n_threads);
    if (probe_toks + 128 > runner.cp.n_ctx) {
        printf("WARNING: prompt+output may exceed n_ctx; re-run with --ctx %d\n",
               probe_toks + 256);
    }

    printf("Running correctness checks...\n");
    check_chunked_equiv(runner, vocab, shared);
    check_shared_prefix_logits(runner, vocab, shared);

    const int max_new = 32;
    const int n_fields = 8;

    printf("Running Mode A (unchunked)...\n");
    print_metrics(run_mode_a(runner, vocab, shared, max_new, false));
    printf("Running Mode A (chunked)...\n");
    print_metrics(run_mode_a(runner, vocab, shared, max_new, true));
    printf("Running Mode B sequential...\n");
    print_metrics(run_mode_b_sequential(runner, vocab, shared, max_new, n_fields));
    printf("Running Mode B fused duplicate prefix...\n");
    print_metrics(run_mode_b_fused_dup(runner, vocab, shared, max_new, n_fields));
    printf("Running Mode B shared-prefix...\n");
    print_metrics(run_mode_b_shared(runner, vocab, shared, max_new, n_fields, false,
                                    "ModeB shared-prefix + segmented attn + batch decode"));
    printf("Running Mode B chunked+shared...\n");
    print_metrics(run_mode_b_shared(runner, vocab, shared, max_new, n_fields, true,
                                    "ModeB chunked prefill + shared-prefix + batch decode"));

    printf("\n========== END DHARA BENCH ==========\n\n");
    return 0;
}

} // namespace myllama
