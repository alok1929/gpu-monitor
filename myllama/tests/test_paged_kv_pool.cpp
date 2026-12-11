#include "engine/services/kv_cache/paged_kv_pool.h"
#include "common.h"

#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace myllama;

static int g_fails = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_fails++; \
    } \
} while (0)

static void fill_block_pattern(PagedKvPool & pool, int block, float base) {
    const size_t row_bytes = (size_t) pool.n_embd_kv * sizeof(float);
    const size_t block_bytes = row_bytes * (size_t) PagedKvPool::kBlockSize;
    std::vector<float> tmp(pool.n_embd_kv * PagedKvPool::kBlockSize);
    for (size_t i = 0; i < tmp.size(); i++) tmp[i] = base + (float) i * 0.001f;
    for (int il = 0; il < pool.n_layer; il++) {
        const size_t off = (size_t) block * (size_t) PagedKvPool::kBlockSize * row_bytes;
        ggml_backend_tensor_set(pool.k[il], tmp.data(), off, block_bytes);
        for (size_t i = 0; i < tmp.size(); i++) tmp[i] = base + 100.0f + (float) i * 0.001f;
        ggml_backend_tensor_set(pool.v[il], tmp.data(), off, block_bytes);
        for (size_t i = 0; i < tmp.size(); i++) tmp[i] = base + (float) i * 0.001f;
    }
}

static bool block_data_equal(PagedKvPool & pool, int a, int b) {
    const size_t row_bytes = (size_t) pool.n_embd_kv * sizeof(float);
    const size_t block_bytes = row_bytes * (size_t) PagedKvPool::kBlockSize;
    std::vector<char> ta(block_bytes), tb(block_bytes);
    for (int il = 0; il < pool.n_layer; il++) {
        const size_t off_a = (size_t) a * (size_t) PagedKvPool::kBlockSize * row_bytes;
        const size_t off_b = (size_t) b * (size_t) PagedKvPool::kBlockSize * row_bytes;
        ggml_backend_tensor_get(pool.k[il], ta.data(), off_a, block_bytes);
        ggml_backend_tensor_get(pool.k[il], tb.data(), off_b, block_bytes);
        if (memcmp(ta.data(), tb.data(), block_bytes) != 0) return false;
        ggml_backend_tensor_get(pool.v[il], ta.data(), off_a, block_bytes);
        ggml_backend_tensor_get(pool.v[il], tb.data(), off_b, block_bytes);
        if (memcmp(ta.data(), tb.data(), block_bytes) != 0) return false;
    }
    return true;
}

static void test_two_and_eight_share() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    PagedKvPool pool;
    pool.init(backend, /*n_layer=*/2, /*n_embd_kv=*/8, /*n_ctx=*/64, /*max_slots=*/8);

    const int staging = pool.alloc_slot();
    pool.seq_commit(staging, 40); // 3 blocks (16+16+8)
    for (int b : pool.slots[staging].page_blocks) fill_block_pattern(pool, b, 1.0f);
    const int prefix_id = pool.capture_prefix(staging);
    const std::vector<int> prefix_blocks = pool.slots[staging].page_blocks;
    pool.free_slot(staging);

    std::vector<int> slots;
    for (int i = 0; i < 8; i++) {
        const int s = pool.alloc_slot();
        pool.attach_prefix(s, prefix_id);
        slots.push_back(s);
        CHECK(pool.slots[s].seq_len == 40);
        CHECK(pool.slots[s].page_blocks == prefix_blocks);
    }
    // Each prefix block: registry(1) + 8 slots = 9
    for (int b : prefix_blocks) CHECK(pool.block_ref(b) == 9);

    // Different suffix lengths; private trailing pages.
    pool.seq_commit(slots[0], 45);
    pool.seq_commit(slots[1], 50);
    CHECK(pool.slots[slots[0]].page_blocks[0] == prefix_blocks[0]);
    CHECK(pool.slots[slots[0]].page_blocks.size() == 3); // still 3 (45 fits in 3*16)
    CHECK(pool.slots[slots[1]].page_blocks.size() == 4);

    // Release one sequence; prefix blocks remain (registry + 7 slots).
    pool.free_slot(slots[0]);
    for (int b : prefix_blocks) CHECK(pool.block_ref(b) == 8);

    // Reuse freed slot with a fresh attach.
    const int reused = pool.alloc_slot();
    pool.attach_prefix(reused, prefix_id);
    CHECK(pool.slots[reused].page_blocks == prefix_blocks);
    for (int b : prefix_blocks) CHECK(pool.block_ref(b) == 9);

    for (int s : slots) {
        if (pool.slots[s].used) pool.free_slot(s);
    }
    pool.free_slot(reused);
    for (int b : prefix_blocks) CHECK(pool.block_ref(b) == 1); // registry only
    pool.release_prefix(prefix_id);
    for (int b : prefix_blocks) CHECK(pool.block_ref(b) == 0);

    pool.free();
    ggml_backend_free(backend);
}

static void test_cow_partial_block() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    PagedKvPool pool;
    pool.init(backend, /*n_layer=*/2, /*n_embd_kv=*/4, /*n_ctx=*/64, /*max_slots=*/4);

    const int staging = pool.alloc_slot();
    pool.seq_commit(staging, 20); // 2 blocks, last only 4 tokens used
    for (int b : pool.slots[staging].page_blocks) fill_block_pattern(pool, b, 3.0f);
    const int prefix_id = pool.capture_prefix(staging);
    const int shared_last = pool.slots[staging].page_blocks.back();
    pool.free_slot(staging);

    const int s0 = pool.alloc_slot();
    const int s1 = pool.alloc_slot();
    pool.attach_prefix(s0, prefix_id);
    pool.attach_prefix(s1, prefix_id);
    CHECK(pool.slots[s0].page_blocks.back() == shared_last);
    CHECK(pool.slots[s1].page_blocks.back() == shared_last);
    CHECK(pool.block_ref(shared_last) == 3); // registry + 2

    // Sequence 0 appends into the partial last block -> COW.
    pool.seq_commit(s0, 24);
    pool.ensure_private(s0, 20, 4);
    const int cow = pool.slots[s0].page_blocks.back();
    CHECK(cow != shared_last);
    CHECK(pool.slots[s1].page_blocks.back() == shared_last);
    CHECK(block_data_equal(pool, cow, shared_last));
    CHECK(pool.block_ref(shared_last) == 2); // registry + s1
    CHECK(pool.block_ref(cow) == 1);

    // Mutate the COW'd block; shared_last must stay unchanged.
    fill_block_pattern(pool, cow, 99.0f);
    CHECK(!block_data_equal(pool, cow, shared_last));

    pool.free_slot(s0);
    pool.free_slot(s1);
    pool.release_prefix(prefix_id);
    CHECK(pool.block_ref(shared_last) == 0);
    CHECK(pool.block_ref(cow) == 0);

    pool.free();
    ggml_backend_free(backend);
}

static void test_utilization_unique() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    PagedKvPool pool;
    pool.init(backend, 1, 4, 32, 4);
    const int staging = pool.alloc_slot();
    pool.seq_commit(staging, 16);
    const int pid = pool.capture_prefix(staging);
    pool.free_slot(staging);
    const int a = pool.alloc_slot();
    const int b = pool.alloc_slot();
    pool.attach_prefix(a, pid);
    pool.attach_prefix(b, pid);
    // One physical block shared by two slots + registry.
    CHECK(pool.utilization().blocks_in_use == 1);
    pool.free_slot(a);
    pool.free_slot(b);
    pool.release_prefix(pid);
    CHECK(pool.utilization().blocks_in_use == 0);
    pool.free();
    ggml_backend_free(backend);
}

static void test_dynamic_grow_and_reuse() {
    ggml_backend_t backend = ggml_backend_cpu_init();
    PagedKvPool pool;
    PagedKvPoolConfig cfg;
    cfg.initial_blocks = 2;
    cfg.grow_blocks = 2;
    cfg.max_blocks = 8;
    pool.init(backend, 2, 4, 64, 4, cfg);
    CHECK(pool.stats().initial_capacity_blocks == 2);
    CHECK(pool.stats().current_capacity_blocks == 2);

    const int s = pool.alloc_slot();
    CHECK(pool.seq_commit(s, 16));
    CHECK(pool.stats().current_capacity_blocks >= 2);
    CHECK(pool.seq_commit(s, 40));
    CHECK(pool.stats().growth_operations >= 1);
    CHECK(pool.stats().current_capacity_blocks >= 3);
    pool.free_slot(s);
    const int s2 = pool.alloc_slot();
    CHECK(pool.seq_commit(s2, 16));
    CHECK(pool.stats().blocks_reused >= 1);

    PagedKvPoolConfig tight;
    tight.initial_blocks = 1;
    tight.max_blocks = 1;
    PagedKvPool tight_pool;
    tight_pool.init(backend, 1, 4, 16, 2, tight);
    const int ts = tight_pool.alloc_slot();
    CHECK(tight_pool.seq_commit(ts, 16));
    CHECK(!tight_pool.seq_commit(ts, 32));
    CHECK(tight_pool.stats().allocation_failures >= 1);
    CHECK(tight_pool.slots[ts].seq_len == 16);

    PagedKvPool grow_check;
    grow_check.init(backend, 1, 4, 32, 2, cfg);
    const int gs = grow_check.alloc_slot();
    CHECK(grow_check.seq_commit(gs, 16));
    fill_block_pattern(grow_check, 0, 42.0f);
    const int b0 = grow_check.slots[gs].page_blocks[0];
    CHECK(grow_check.seq_commit(gs, 48));
    CHECK(grow_check.slots[gs].page_blocks[0] == b0);
    CHECK(block_data_equal(grow_check, b0, b0));

    pool.free();
    tight_pool.free();
    grow_check.free();
    ggml_backend_free(backend);
}

int main() {
    test_two_and_eight_share();
    test_cow_partial_block();
    test_utilization_unique();
    test_dynamic_grow_and_reuse();
    if (g_fails) {
        fprintf(stderr, "%d checks failed\n", g_fails);
        return 1;
    }
    printf("test_paged_kv_pool: ok\n");
    return 0;
}
