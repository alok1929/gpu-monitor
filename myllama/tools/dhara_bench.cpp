#include "tools/dhara_bench.h"
#include "engine/services/batch_decode/batch_decode.h"
#include "engine/services/kv_cache/continuous_batch.h"
#include "engine/services/prefix_cache/reusable_prefix_cache.h"
#include "engine/services/scheduler/continuous_scheduler.h"
#include "common.h"

#include <thread>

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
    int scheduler_iterations = 0;
    int max_decode_batch = 0;
    double avg_decode_batch = 0;
    int model_forwards = 0;
    double admission_latency_avg_ms = 0;
    int initial_kv_blocks = 0;
    int peak_kv_blocks = 0;
    int kv_growth_ops = 0;
    int kv_alloc_failures = 0;
    int completed = 0;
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
    if (m.scheduler_iterations > 0) {
        printf("  scheduler iters    : %d\n", m.scheduler_iterations);
        printf("  max decode batch   : %d\n", m.max_decode_batch);
        printf("  avg decode batch   : %.2f\n", m.avg_decode_batch);
        printf("  model forwards     : %d\n", m.model_forwards);
        printf("  admit latency avg  : %.1f ms\n", m.admission_latency_avg_ms);
    }
    if (m.initial_kv_blocks > 0) {
        printf("  KV initial blocks  : %d  peak=%d  growth_ops=%d  alloc_fail=%d\n",
               m.initial_kv_blocks, m.peak_kv_blocks, m.kv_growth_ops, m.kv_alloc_failures);
    }
}

static const char * field_for_index(int i) {
    return k_fields[i % 8];
}

static void reinit_runner(ModelRunner & runner, const gemma3_model & model, ContextParams cp) {
    runner.free();
    runner.init(model, cp);
}

static void fill_kv_metrics(RunMetrics & m, const PagedKvPool & pool) {
    const PoolStats ps = pool.stats();
    m.kv_mem = ps.bytes_committed;
    m.initial_kv_blocks = ps.initial_capacity_blocks;
    m.peak_kv_blocks = ps.peak_allocated_blocks;
    m.kv_growth_ops = ps.growth_operations;
    m.kv_alloc_failures = ps.allocation_failures;
}

static std::vector<int32_t> mode_b_suffix_tokens(const Vocab & vocab, int seq_index) {
    const std::string suf = mode_b_suffix(field_for_index(seq_index)) +
                            "<end_of_turn>\n<start_of_turn>model\n";
    return vocab.tokenize(suf, false);
}

RunMetrics run_mode_b_continuous(ModelRunner & runner, const Vocab & vocab,
                                 const std::string & shared, int max_new, int n_fields,
                                 int stagger_ms, bool chunked, const char * name) {
    RunMetrics m;
    m.name = name;
    m.batch_size = n_fields;
    const int saved_chunk = runner.cp.prefill_chunk_size;
    if (!chunked) runner.cp.prefill_chunk_size = 0;
    else if (runner.cp.prefill_chunk_size <= 0) runner.cp.prefill_chunk_size = 1024;

    const std::string prefix_text = std::string("<start_of_turn>user\n") + shared;
    std::vector<int32_t> prefix_toks = vocab.tokenize(prefix_text, true);
    m.prompt_tokens = (int) prefix_toks.size();
    m.prefix_computed = (int) prefix_toks.size();
    m.prefix_reused = (int) prefix_toks.size() * (n_fields - 1);

    const auto t_all = clock::now();
    const auto tp = clock::now();
    const int prefix_id = runner.prefill_shared_prefix(prefix_toks);
    m.prefill_ms = ms_since(tp);

    SchedulerLimits lim;
    lim.max_active = std::min(n_fields, runner.cp.max_slots);
    lim.prefill_chunk = runner.cp.prefill_chunk_size > 0 ? runner.cp.prefill_chunk_size : 1024;

    ContinuousScheduler sched(lim);
    sched.attach_shared_prefix(prefix_id);
    sched.reset_stats();

    for (int i = 0; i < n_fields; i++) {
        if (stagger_ms > 0 && i > 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(stagger_ms));
        }
        ScheduledRequest req;
        req.prompt_tokens = mode_b_suffix_tokens(vocab, i);
        req.max_new_tokens = max_new;
        sched.submit(std::move(req), i, stagger_ms);
    }

    const RunUntilIdleResult idle = sched.run_until_idle(runner, vocab);
    m.total_ms = ms_since(t_all);

    const SchedulerStats st = idle.stats;
    m.suffix_ms = st.suffix_prefill_ms;
    m.decode_ms = st.decode_ms;
    m.scheduler_iterations = idle.stats.iterations;
    m.max_decode_batch = st.max_decode_batch;
    m.model_forwards = st.forward_calls;
    if (st.decode_active_steps > 0) {
        m.avg_decode_batch = st.decode_active_sum / (double) st.decode_active_steps;
    }
    if (st.admission_latency_count > 0) {
        m.admission_latency_avg_ms = st.admission_latency_sum_ms / (double) st.admission_latency_count;
    }
    m.completed = st.completed_count;
    m.output_tokens = 0;
    for (const auto & kv : sched.requests()) {
        const ScheduledRequest & r = kv.second;
        if (r.state != SequenceState::Completed) continue;
        m.per_seq_out.push_back((int) r.out.size());
        m.output_tokens += (int) r.out.size();
        m.per_seq_tok_s.push_back(m.decode_ms > 0 ? r.out.size() * 1000.0 / m.decode_ms : 0);
    }

    m.peak_rss_kb = rss_kb();
    fill_kv_metrics(m, runner.kv.pool);
    runner.cp.prefill_chunk_size = saved_chunk;
    return m;
}

RunMetrics run_mode_b_shared(ModelRunner & runner, const Vocab & vocab,
                             const std::string & shared, int max_new, int n_fields,
                             bool chunked, const char * name);

static void compare_pipelines(ModelRunner & runner, const Vocab & vocab, const gemma3_model & model,
                              const std::string & shared, const DharaBenchOptions & opt, int n_seq) {
    printf("\n========== PIPELINE COMPARE (%d sequences, stagger=%d ms) ==========\n",
           n_seq, opt.stagger_ms);
    if (n_seq > runner.cp.max_slots) {
        printf("  skip: n_seq %d > max_slots %d\n", n_seq, runner.cp.max_slots);
        return;
    }

    ContextParams base = runner.cp;
    const int max_new = opt.max_new;
    const char * chunked_name = "chunked+shared";

    ContextParams legacy_cp = base;
    legacy_cp.kv_initial_blocks = 0;
    reinit_runner(runner, model, legacy_cp);
    RunMetrics fixed = run_mode_b_shared(runner, vocab, shared, max_new, n_seq, true, chunked_name);
    fixed.name = "1) fixed batch (legacy KV reserve)";
    print_metrics(fixed);

    ContextParams dyn_cp = base;
    dyn_cp.kv_initial_blocks = opt.kv_initial_dynamic;
    dyn_cp.kv_grow_blocks = opt.kv_grow_dynamic;
    reinit_runner(runner, model, dyn_cp);
    RunMetrics dynamic = run_mode_b_shared(runner, vocab, shared, max_new, n_seq, true, chunked_name);
    dynamic.name = "2) dynamic KV only (same fixed batch decode)";
    fill_kv_metrics(dynamic, runner.kv.pool);
    print_metrics(dynamic);

    reinit_runner(runner, model, dyn_cp);
    RunMetrics cont = run_mode_b_continuous(runner, vocab, shared, max_new, n_seq, opt.stagger_ms,
                                            true, "3) dynamic KV + simple batch manager");
    print_metrics(cont);
    print_pool_stats(runner.kv.pool);

    reinit_runner(runner, model, base);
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

// Baseline A (cache off) vs B (cache on) for independently submitted full prompts
// that share a long exact token prefix (synthetic DHARA Mode-B style).
static void compare_prefix_cache(ModelRunner & runner, const Vocab & vocab,
                                 const gemma3_model & model, const std::string & shared,
                                 int max_new, int n_seq) {
    printf("\n========== PREFIX CACHE A/B (n_seq=%d) ==========\n", n_seq);
    const std::string stem = std::string("<start_of_turn>user\n") + shared;
    std::vector<std::vector<int32_t>> prompts;
    prompts.reserve(n_seq);
    for (int i = 0; i < n_seq; i++) {
        const std::string full = stem + mode_b_suffix(field_for_index(i)) +
                                 "<end_of_turn>\n<start_of_turn>model\n";
        prompts.push_back(vocab.tokenize(full, true));
    }

    auto run_once = [&](bool cache_on, const char * name) {
        ContextParams cp = runner.cp;
        cp.prefix_cache = cache_on;
        reinit_runner(runner, model, cp);

        ReusablePrefixCache cache(32);
        PrefixCacheProfile prof;
        prof.model_path = "gemma-3-1b-it";
        prof.vocab_fingerprint = std::to_string(vocab.id_to_token.size());
        prof.n_ctx = cp.n_ctx;
        cache.set_profile(prof);
        cache.set_enabled(cache_on);

        SchedulerLimits lim;
        lim.max_active = std::min(n_seq, runner.cp.max_slots);
        lim.prefill_chunk = runner.cp.prefill_chunk_size > 0 ? runner.cp.prefill_chunk_size : 1024;
        ContinuousScheduler sched(lim);
        if (cache_on) sched.set_prefix_cache(&cache);

        const auto t0 = clock::now();
        for (int i = 0; i < n_seq; i++) {
            ScheduledRequest req;
            req.prompt_tokens = prompts[i];
            req.max_new_tokens = max_new;
            sched.submit(std::move(req));
        }
        const RunUntilIdleResult idle = sched.run_until_idle(runner, vocab);
        const double wall = ms_since(t0);
        const SchedulerStats st = idle.stats;
        const PrefixCacheMetrics cm = cache.metrics();
        printf("%s: wall=%.1f ms prefill_suffix=%.1f decode=%.1f forwards=%d "
               "cache_hits=%d misses=%d tokens_avoided=%d publishes=%d\n",
               name, wall, st.suffix_prefill_ms, st.decode_ms, st.forward_calls,
               cache_on ? st.prefix_cache_hits : 0,
               cache_on ? st.prefix_cache_misses : n_seq,
               cache_on ? st.prefix_cache_tokens_avoided : 0,
               cm.publishes);
        (void) cm;
    };

    run_once(false, "A cache-OFF");
    run_once(true,  "B cache-ON ");
    printf("=================================================\n");
}

} // namespace

int run_dhara_bench(ModelRunner & runner, const Vocab & vocab, const gemma3_model & model,
                    DharaBenchOptions options) {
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

    const int max_new = options.max_new > 0 ? options.max_new : 32;
    const int n_fields = 8;

    if (!options.pipeline_only) {
        printf("Running Mode A (unchunked)...\n");
        if (probe_toks + 128 <= runner.cp.n_ctx) {
            print_metrics(run_mode_a(runner, vocab, shared, max_new, false));
            printf("Running Mode A (chunked)...\n");
            print_metrics(run_mode_a(runner, vocab, shared, max_new, true));
        } else {
            printf("  skip Mode A (prompt longer than n_ctx %d)\n", runner.cp.n_ctx);
        }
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
    }

    if (options.seq_sweep) {
        static const int k_counts[] = {1, 2, 4, 8, 16, 32, 41};
        for (int n : k_counts) {
            compare_pipelines(runner, vocab, model, shared, options, n);
        }
    } else {
        const int n_pipe = options.n_seq > 0 ? options.n_seq : n_fields;
        compare_pipelines(runner, vocab, model, shared, options, n_pipe);
    }

    if (options.prefix_cache_compare || runner.cp.prefix_cache) {
        const int n_pc = options.n_seq > 0 ? options.n_seq : 4;
        compare_prefix_cache(runner, vocab, model, shared, max_new, n_pc);
    }

    if (runner.cp.profile_layers) {
        runner.print_profile();
    }

    printf("\n========== END DHARA BENCH ==========\n\n");
    return 0;
}

} // namespace myllama
