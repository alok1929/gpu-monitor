#include "engine/services/kv_cache/continuous_batch.h"
#include "engine/model_runner.h"
#include "tokenizer/vocab.h"

#include <chrono>
#include <cstdio>

namespace myllama {

BatchForwardResult run_continuous_batch(ModelRunner & runner, const std::vector<BatchSequence> & seqs) {
    return runner.forward_continuous_batch(seqs);
}

int run_continuous_batch_bench(ModelRunner & runner, const Vocab & vocab) {
    using clock = std::chrono::steady_clock;
    auto ms = [](clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    };

    auto tok = [&](const char * text) { return vocab.tokenize(text, true); };

    const std::vector<int32_t> t_a = tok("Column A has values 1,2,3.\n");
    const std::vector<int32_t> t_b = tok("Column B mixes USD and EUR amounts.\n");
    const std::vector<int32_t> t_c = tok("Column C is empty.\n");

    const int slot_a = runner.kv.pool.alloc_slot();
    const int slot_b = runner.kv.pool.alloc_slot();
    const int slot_c = runner.kv.pool.alloc_slot();

    std::vector<BatchSequence> solo;
    const auto t_solo = clock::now();
    solo.push_back({slot_a, t_a, 0});
    run_continuous_batch(runner, solo);
    solo.clear();
    solo.push_back({slot_b, t_b, 0});
    run_continuous_batch(runner, solo);
    solo.clear();
    solo.push_back({slot_c, t_c, 0});
    run_continuous_batch(runner, solo);
    const double sequential_ms = ms(t_solo);

    runner.kv.pool.reset_slot(slot_a);
    runner.kv.pool.reset_slot(slot_b);
    runner.kv.pool.reset_slot(slot_c);

    std::vector<BatchSequence> batch = {
        {slot_a, t_a, 0},
        {slot_b, t_b, 0},
        {slot_c, t_c, 0},
    };
    const auto t_batch = clock::now();
    run_continuous_batch(runner, batch);
    const double fused_ms = ms(t_batch);

    printf("continuous batching (3 x prefill, %zu + %zu + %zu tokens):\n",
           t_a.size(), t_b.size(), t_c.size());
    printf("  sequential forwards : %8.1f ms\n", sequential_ms);
    printf("  one fused batch     : %8.1f ms  (%.2fx)\n", fused_ms, sequential_ms / fused_ms);

    runner.kv.pool.free_slot(slot_a);
    runner.kv.pool.free_slot(slot_b);
    runner.kv.pool.free_slot(slot_c);
    return 0;
}

} // namespace myllama