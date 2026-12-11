#include "config.h"
#include "engine/model_runner.h"
#include "engine/services/batch_decode/batch_decode.h"
#include "engine/services/scheduler/continuous_scheduler.h"
#include "models/gemma3.h"
#include "models/model.h"
#include "tokenizer/vocab.h"
#include "utils/gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <memory>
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

static int32_t argmax(const std::vector<float> & v) {
    return (int32_t) (std::max_element(v.begin(), v.end()) - v.begin());
}

int main() {
    if (!model_available()) {
        printf("test_continuous_scheduler: skipped (no model gguf)\n");
        return 0;
    }

    ModelParams mp;
    mp.path = "models/gemma-3-1b-it-Q4_K_M.gguf";
    std::unique_ptr<Model> model(load_model(mp));
    auto * gemma = dynamic_cast<gemma3_model *>(model.get());
    if (!gemma) {
        fprintf(stderr, "expected gemma3\n");
        return 1;
    }
    Vocab vocab;
    { GgufFile gf(mp.path); vocab.load(gf); }

    ContextParams cp;
    cp.n_ctx = 512;
    cp.n_threads = 2;
    cp.max_slots = 8;
    cp.kv_initial_blocks = 8;
    cp.kv_grow_blocks = 8;
    cp.prefill_chunk_size = 32;

    ModelRunner runner;
    runner.init(*gemma, cp);

    const std::vector<int32_t> prompt =
        vocab.tokenize(vocab.wrap_user_prompt("Say hello in one short sentence."), true);

    // Independent baseline
    runner.kv_clear();
    std::vector<float> base_logits = runner.append_tokens(prompt);
    int base_slot = runner.kv.slot;
    DecodeRequest d0;
    d0.slot = base_slot;
    d0.max_new_tokens = 6;
    d0.seed_logits = base_logits;
    std::vector<DecodeRequest> batch = {d0};
    decode_batch(runner, vocab, batch, true);
    const std::vector<int32_t> base_out = batch[0].out;

    runner.free();
    runner.init(*gemma, cp);

    SchedulerLimits lim;
    lim.max_active = 4;
    lim.prefill_chunk = 32;
    ContinuousScheduler sched(lim);

    ScheduledRequest req;
    req.prompt_tokens = prompt;
    req.max_new_tokens = 6;
    sched.submit(req);

    RunUntilIdleResult idle = sched.run_until_idle(runner, vocab);
    CHECK(idle.stats.completed_count == 1);
    CHECK(idle.stats.decode_ms > 0);
    CHECK(idle.stats.suffix_prefill_ms >= 0);
    const ScheduledRequest * done = nullptr;
    for (const auto & kv : sched.requests()) {
        if (kv.second.state == SequenceState::Completed) done = &kv.second;
    }
    CHECK(done != nullptr);
    CHECK((int) done->out.size() == (int) base_out.size());
    for (size_t i = 0; i < base_out.size(); i++) {
        CHECK(done->out[i] == base_out[i]);
    }
    printf("scheduler single parity: ok (%zu tokens, %.1f ms)\n", base_out.size(), idle.wall_ms);

    // Staggered two-sequence: second joins while first decodes (max_active=1 forces overlap in time)
    runner.free();
    runner.init(*gemma, cp);
    SchedulerLimits lim2;
    lim2.max_active = 1;
    lim2.prefill_chunk = 32;
    ContinuousScheduler sched2(lim2);

    ScheduledRequest a;
    a.prompt_tokens = prompt;
    a.max_new_tokens = 12;
    ScheduledRequest b = a;
    sched2.submit(a);
    sched2.submit(b);

    RunUntilIdleResult idle2 = sched2.run_until_idle(runner, vocab);
    const int steps = idle2.stats.iterations;
    CHECK(idle2.stats.completed_count == 2);

    printf("staggered two-seq: steps=%d completed=%d max_batch=%d\n",
           steps, sched2.stats().completed_count, sched2.stats().max_decode_batch);

    if (g_fails) {
        fprintf(stderr, "%d checks failed\n", g_fails);
        return 1;
    }
    printf("test_continuous_scheduler: ok\n");
    return 0;
}