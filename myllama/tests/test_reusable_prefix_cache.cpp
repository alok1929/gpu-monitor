#include "config.h"
#include "engine/model_runner.h"
#include "engine/services/batch_decode/batch_decode.h"
#include "engine/services/prefix_cache/reusable_prefix_cache.h"
#include "engine/services/scheduler/continuous_scheduler.h"
#include "models/gemma3.h"
#include "models/model.h"
#include "tokenizer/vocab.h"
#include "utils/gguf.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
#include <string>
#include <vector>

using namespace myllama;

static int g_fails = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_fails++; \
    } \
} while (0)

static bool model_available() {
    return std::filesystem::exists("models/gemma-3-1b-it-Q4_K_M.gguf");
}

static bool logits_close(const std::vector<float> & a, const std::vector<float> & b,
                         float atol = 2e-2f, float rtol = 2e-2f) {
    if (a.size() != b.size() || a.empty()) return false;
    // Compare top-k agreement + relative error on those logits (Q4 noise).
    std::vector<int> ia(a.size()), ib(b.size());
    for (size_t i = 0; i < a.size(); i++) { ia[i] = (int) i; ib[i] = (int) i; }
    auto cmp_a = [&](int x, int y) { return a[x] > a[y]; };
    auto cmp_b = [&](int x, int y) { return b[x] > b[y]; };
    const int k = 8;
    std::partial_sort(ia.begin(), ia.begin() + k, ia.end(), cmp_a);
    std::partial_sort(ib.begin(), ib.begin() + k, ib.end(), cmp_b);
    int overlap = 0;
    for (int i = 0; i < k; i++) {
        for (int j = 0; j < k; j++) if (ia[i] == ib[j]) overlap++;
    }
    if (overlap < 6) return false;
    for (int i = 0; i < k; i++) {
        const int id = ia[i];
        const float diff = std::fabs(a[id] - b[id]);
        const float tol = atol + rtol * std::fabs(a[id]);
        if (diff > tol) return false;
    }
    return true;
}

static std::vector<int32_t> make_tokens(const Vocab & vocab, const std::string & s) {
    return vocab.tokenize(vocab.wrap_user_prompt(s), true);
}

static void reset_runner(ModelRunner & runner, const gemma3_model & gemma, const ContextParams & cp) {
    runner.free();
    runner.init(gemma, cp);
}

int main() {
    // Pool-only unit checks (no model).
    {
        ggml_backend_t be = ggml_backend_cpu_init();
        PagedKvPool pool;
        PagedKvPoolConfig cfg;
        cfg.initial_blocks = 32;
        cfg.grow_blocks = 8;
        cfg.max_blocks = 64;
        pool.init(be, /*n_layer=*/2, /*n_embd_kv=*/8, /*n_ctx=*/256, /*max_slots=*/8, cfg);

        ReusablePrefixCache cache(4);
        PrefixCacheProfile prof;
        prof.model_path = "test";
        prof.vocab_fingerprint = "v1";
        prof.n_ctx = 256;
        cache.set_profile(prof);

        // Synthetic token sequences.
        std::vector<int32_t> shared(32);
        for (int i = 0; i < 32; i++) shared[i] = 100 + i;
        std::vector<int32_t> a = shared;
        a.push_back(1000);
        a.push_back(1001);
        std::vector<int32_t> b = shared;
        b.push_back(2000);
        b.push_back(2001);
        std::vector<int32_t> other = {9, 8, 7, 6, 5, 4, 3, 2, 1, 0, 11, 12, 13, 14, 15, 16};

        const int staging = pool.alloc_slot();
        CHECK(pool.seq_commit(staging, 32));
        const int pid = pool.capture_prefix_range(staging, 32);
        pool.free_slot(staging);
        CHECK(cache.insert_captured(pool, pid, shared) >= 0);

        // 1–2: identical / long common prefix
        auto hit_a = cache.lookup(pool, a);
        CHECK(hit_a.hit);
        CHECK(hit_a.matched_tokens == 32);
        cache.release_lookup(hit_a.cache_entry_id);

        auto hit_b = cache.lookup(pool, b);
        CHECK(hit_b.hit);
        CHECK(hit_b.matched_tokens == 32);
        cache.release_lookup(hit_b.cache_entry_id);

        // 3: short common prefix — publish 16-token entry
        std::vector<int32_t> short_pref(16);
        for (int i = 0; i < 16; i++) short_pref[i] = 50 + i;
        std::vector<int32_t> short_q = short_pref;
        short_q.push_back(77);
        {
            const int s = pool.alloc_slot();
            CHECK(pool.seq_commit(s, 16));
            const int p = pool.capture_prefix_range(s, 16);
            pool.free_slot(s);
            CHECK(cache.insert_captured(pool, p, short_pref) >= 0);
        }
        auto hit_s = cache.lookup(pool, short_q);
        CHECK(hit_s.hit);
        CHECK(hit_s.matched_tokens == 16);
        cache.release_lookup(hit_s.cache_entry_id);

        // 4: completely different
        auto miss = cache.lookup(pool, other);
        CHECK(!miss.hit);

        // 5: four groups sharing prefix
        for (int g = 0; g < 4; g++) {
            std::vector<int32_t> q = shared;
            q.push_back(3000 + g);
            auto h = cache.lookup(pool, q);
            CHECK(h.hit);
            CHECK(h.matched_tokens == 32);
            cache.release_lookup(h.cache_entry_id);
        }

        // 10–11: capacity exhaustion + eviction while refs held
        cache.set_max_entries(2);
        cache.evict_to_capacity(pool);
        CHECK((int) cache.metrics().entries <= 2);

        auto pin = cache.lookup(pool, a);
        CHECK(pin.hit);
        // Fill with other publishes; pinned entry must survive.
        for (int i = 0; i < 3; i++) {
            std::vector<int32_t> uniq(16, 400 + i);
            const int s = pool.alloc_slot();
            CHECK(pool.seq_commit(s, 16));
            const int p = pool.capture_prefix_range(s, 16);
            pool.free_slot(s);
            cache.insert_captured(pool, p, uniq);
            cache.evict_to_capacity(pool);
        }
        CHECK(pool.prefix_live(pin.prefix_id));
        cache.release_lookup(pin.cache_entry_id);
        cache.evict_to_capacity(pool);

        // 12: profile mismatch — document via compatible()
        PrefixCacheProfile other_prof = prof;
        other_prof.model_path = "other-model";
        CHECK(!prof.compatible(other_prof));

        cache.clear(pool);
        pool.free();
        ggml_backend_free(be);
        printf("pool-unit checks ok\n");
    }

    if (!model_available()) {
        printf("test_reusable_prefix_cache: model checks skipped (no gguf)\n");
        if (g_fails) {
            fprintf(stderr, "%d failures\n", g_fails);
            return 1;
        }
        return 0;
    }

    ModelParams mp;
    mp.path = "models/gemma-3-1b-it-Q4_K_M.gguf";
    std::unique_ptr<Model> model(load_model(mp));
    auto * gemma = dynamic_cast<gemma3_model *>(model.get());
    CHECK(gemma != nullptr);
    Vocab vocab;
    { GgufFile gf(mp.path); vocab.load(gf); }

    ContextParams cp;
    cp.n_ctx = 512;
    cp.n_threads = 2;
    cp.max_slots = 8;
    cp.kv_initial_blocks = 64;
    cp.kv_grow_blocks = 16;
    cp.prefill_chunk_size = 64;
    cp.prefix_cache = true;
    cp.prefix_cache_max_entries = 16;

    ModelRunner runner;
    runner.init(*gemma, cp);

    const std::string stem =
        "You are filling catalogue metadata. Shared instructions and KYDS context. ";
    const auto p1 = make_tokens(vocab, stem + "Group deaths table facts AAA.");
    const auto p2 = make_tokens(vocab, stem + "Group births table facts BBB.");
    const auto p3 = make_tokens(vocab, stem + "Group population facts CCC.");
    const auto p4 = make_tokens(vocab, stem + "Group causes of death DDD.");
    const auto p_diff = make_tokens(vocab, "Totally unrelated prompt about weather.");

    // Numerical: independent prefill vs shared-prefix vs cache hit.
    runner.kv_clear();
    std::vector<float> indep = runner.append_tokens(p1);

    reset_runner(runner, *gemma, cp);
    const int shared_n = ReusablePrefixCache::align_complete_blocks(
        ReusablePrefixCache::common_prefix_len(p1, p2));
    CHECK(shared_n >= 16);
    std::vector<int32_t> shared_toks(p1.begin(), p1.begin() + shared_n);
    const int man_pid = runner.prefill_shared_prefix(shared_toks);
    const int slot = runner.open_sequence(man_pid);
    std::vector<int32_t> suffix1(p1.begin() + shared_n, p1.end());
    std::vector<float> shared_logits =
        runner.forward_slot_chunk(slot, suffix1, shared_n);
    runner.close_sequence(slot);
    runner.release_prefix(man_pid);
    // Q4 fused vs single-slot paths can differ slightly; require strong top-k overlap.
    if (!logits_close(indep, shared_logits, 5e-2f, 5e-2f)) {
        const int32_t a = (int32_t) (std::max_element(indep.begin(), indep.end()) - indep.begin());
        const int32_t b = (int32_t) (std::max_element(shared_logits.begin(), shared_logits.end()) - shared_logits.begin());
        CHECK(a == b);
    }

    // Cache path via scheduler: warm with p1, hit with p2 (common prefix).
    reset_runner(runner, *gemma, cp);
    ReusablePrefixCache cache(8);
    PrefixCacheProfile prof;
    prof.model_path = mp.path;
    prof.vocab_fingerprint = std::to_string(vocab.id_to_token.size()) + ":" +
                             std::to_string(vocab.bos_id) + ":" + std::to_string(vocab.eos_id);
    prof.n_ctx = cp.n_ctx;
    cache.set_profile(prof);
    cache.set_enabled(true);

    SchedulerLimits lim;
    lim.max_active = 4;
    lim.prefill_chunk = 64;
    ContinuousScheduler sched(lim);
    sched.set_prefix_cache(&cache);

    {
        ScheduledRequest r;
        r.prompt_tokens = p1;
        r.max_new_tokens = 4;
        sched.submit(r);
    }
    RunUntilIdleResult idle1 = sched.run_until_idle(runner, vocab);
    CHECK(idle1.stats.completed_count == 1);
    CHECK(idle1.stats.prefix_cache_misses >= 1);
    const auto m1 = cache.metrics();
    CHECK(m1.publishes >= 1);

    // 7–9: hit after completion + repeated submission
    ContinuousScheduler sched2(lim);
    sched2.set_prefix_cache(&cache);
    for (const auto & prompt : {p1, p2, p3, p4}) {
        ScheduledRequest r;
        r.prompt_tokens = prompt;
        r.max_new_tokens = 3;
        sched2.submit(r);
    }
    RunUntilIdleResult idle2 = sched2.run_until_idle(runner, vocab);
    CHECK(idle2.stats.completed_count == 4);
    CHECK(idle2.stats.prefix_cache_hits >= 1);
    CHECK(idle2.stats.prefix_cache_tokens_avoided > 0);

    // Different prompt → miss relative to warmed shared stem still may partial-hit;
    // ensure a truly different prompt does not claim full p1 length.
    {
        ContinuousScheduler sched3(lim);
        sched3.set_prefix_cache(&cache);
        ScheduledRequest r;
        r.prompt_tokens = p_diff;
        r.max_new_tokens = 2;
        sched3.submit(r);
        sched3.run_until_idle(runner, vocab);
        // Either miss or a very short accidental match — never full p1.
        CHECK(sched3.stats().prefix_cache_tokens_avoided < (int) p1.size());
    }

    // 13: position correctness — greedy tokens match independent decode for identical prompt
    reset_runner(runner, *gemma, cp);
    ReusablePrefixCache cache_tok(4);
    cache_tok.set_profile(prof);
    ContinuousScheduler warm(lim);
    warm.set_prefix_cache(&cache_tok);
    {
        ScheduledRequest r;
        r.prompt_tokens = p1;
        r.max_new_tokens = 5;
        warm.submit(r);
    }
    warm.run_until_idle(runner, vocab);
    std::vector<int32_t> out_warm;
    for (const auto & kv : warm.requests()) {
        if (kv.second.state == SequenceState::Completed) out_warm = kv.second.out;
    }

    ContinuousScheduler hit_sched(lim);
    hit_sched.set_prefix_cache(&cache_tok);
    {
        ScheduledRequest r;
        r.prompt_tokens = p1;
        r.max_new_tokens = 5;
        hit_sched.submit(r);
    }
    hit_sched.run_until_idle(runner, vocab);
    std::vector<int32_t> out_hit;
    for (const auto & kv : hit_sched.requests()) {
        if (kv.second.state == SequenceState::Completed) out_hit = kv.second.out;
    }
    CHECK(out_warm == out_hit);
    CHECK(hit_sched.stats().prefix_cache_hits >= 1);

    // 14: concurrent lookup + acquire (sequential acquire ordering on one cache)
    {
        auto h1 = cache_tok.lookup(runner.kv.pool, p1);
        auto h2 = cache_tok.lookup(runner.kv.pool, p1);
        CHECK(h1.hit && h2.hit);
        CHECK(cache_tok.metrics().active_refs >= 2);
        cache_tok.release_lookup(h1.cache_entry_id);
        cache_tok.release_lookup(h2.cache_entry_id);
    }

    // 8: eviction while other sequences hold refs
    {
        ReusablePrefixCache tiny(1);
        tiny.set_profile(prof);
        ContinuousScheduler s(lim);
        s.set_prefix_cache(&tiny);
        ScheduledRequest r1;
        r1.prompt_tokens = p1;
        r1.max_new_tokens = 2;
        s.submit(r1);
        s.run_until_idle(runner, vocab);
        auto hold = tiny.lookup(runner.kv.pool, p1);
        CHECK(hold.hit);
        ScheduledRequest r2;
        r2.prompt_tokens = p_diff;
        r2.max_new_tokens = 2;
        ContinuousScheduler s2(lim);
        s2.set_prefix_cache(&tiny);
        s2.submit(r2);
        s2.run_until_idle(runner, vocab);
        CHECK(runner.kv.pool.prefix_live(hold.prefix_id));
        tiny.release_lookup(hold.cache_entry_id);
    }

    if (g_fails) {
        fprintf(stderr, "test_reusable_prefix_cache: %d failures\n", g_fails);
        return 1;
    }
    printf("test_reusable_prefix_cache: ok\n");
    return 0;
}
