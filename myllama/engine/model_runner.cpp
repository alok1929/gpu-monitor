#include "engine/model_runner.h"
#include "engine/tensor_debug.h"
#include "engine/services/kv_cache/paged_kv_pool.h"
#include "engine/services/log_sink/log_sink.h"
#include "engine/services/kv_cache/continuous_batch.h"
#include "layers/attention/attention.h"
#include "layers/attention/attention_mask.h"
#include "layers/lm_head.h"
#include "common.h"

#include "ggml-cpu.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace myllama {

static bool trace_enabled(const GenerateOptions & opt) {
    return opt.verbose || opt.log_file;
}

static int graph_nodes_budget() { return 128; }
// Segmented attention adds nodes per sequence per layer; 8 seq * 26 layers needs headroom.
static int forward_graph_nodes_budget() { return 24576; }
static int layer_graph_nodes_budget() { return 512; }

static size_t layer_graph_mem_size() {
    const int n = layer_graph_nodes_budget();
    return ggml_tensor_overhead() * n + ggml_graph_overhead_custom(n, false);
}

static size_t graph_mem_size() {
    const int n = graph_nodes_budget();
    return ggml_tensor_overhead() * n + ggml_graph_overhead_custom(n, false);
}

static size_t forward_graph_mem_size() {
    const int n = forward_graph_nodes_budget();
    return ggml_tensor_overhead() * n + ggml_graph_overhead_custom(n, false);
}

void ModelRunner::init(const gemma3_model & m, const ContextParams & cp_) {
    model = &m;
    cp    = cp_;
    backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, cp.n_threads);
    galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    graph_mem.resize(graph_mem_size());
    forward_graph_mem.resize(forward_graph_mem_size());
    const auto & hp = model->hparams;
    const int n_embd_kv = hp.head_dim * hp.n_head_kv;
    PagedKvPoolConfig pc;
    pc.initial_blocks = cp.kv_initial_blocks;
    pc.grow_blocks    = cp.kv_grow_blocks;
    pc.max_blocks     = cp.kv_max_blocks;
    pc.max_bytes      = cp.kv_max_bytes;
    kv.init(backend, hp.n_layer, cp.n_ctx, n_embd_kv, cp.max_slots, pc);
    const PoolStats ps = kv.pool.stats();
    MYLLAMA_LOG("runner: CPU backend, threads=%d | paged KV slots=%d block=%d layers=%d ctx=%d chunk=%d | kv_blocks=%d (initial cap)",
                cp.n_threads, cp.max_slots, PagedKvPool::kBlockSize, hp.n_layer, cp.n_ctx,
                cp.prefill_chunk_size, ps.current_capacity_blocks);
}

void ModelRunner::free() {
    kv.free();
    if (galloc) { ggml_gallocr_free(galloc); galloc = nullptr; }
    if (backend) { ggml_backend_free(backend); backend = nullptr; }
    model = nullptr;
}

void ModelRunner::reset_profile() {
    profile = ForwardProfileStats{};
}

void ModelRunner::print_profile(FILE * out) const {
    if (profile.calls <= 0) {
        fprintf(out, "forward profile: no samples\n");
        return;
    }
    const double inv = 1.0 / profile.calls;
    fprintf(out, "========== Forward profile (%d calls) ==========\n", profile.calls);
    fprintf(out, "  total:       %.3f ms  (avg %.3f)\n", profile.total_ms, profile.total_ms * inv);
    fprintf(out, "  embed:       %.3f ms  (avg %.3f)\n", profile.embed_ms, profile.embed_ms * inv);
    fprintf(out, "  kv_alloc:    %.3f ms  (avg %.3f)\n", profile.kv_alloc_ms, profile.kv_alloc_ms * inv);
    fprintf(out, "  mask:        %.3f ms  (avg %.3f)\n", profile.mask_ms, profile.mask_ms * inv);
    fprintf(out, "  graph_setup: %.3f ms  (avg %.3f)\n", profile.graph_setup_ms, profile.graph_setup_ms * inv);
    fprintf(out, "  compute:     %.3f ms  (avg %.3f)\n", profile.compute_ms, profile.compute_ms * inv);
    if (!profile.layer_total_ms.empty()) {
        double sum = 0;
        for (double x : profile.layer_total_ms) sum += x;
        fprintf(out, "  per-layer diagnostic (one pass, %zu layers), total %.3f ms:\n",
                profile.layer_total_ms.size(), sum);
        for (size_t i = 0; i < profile.layer_total_ms.size(); i++) {
            fprintf(out, "    layer %2zu: %.3f ms\n", i, profile.layer_total_ms[i]);
        }
        fprintf(out, "    final_norm: %.3f ms  lm_head: %.3f ms\n",
                profile.final_norm_ms, profile.lm_head_ms);
        fprintf(out, "    avg per layer: %.3f ms\n",
                sum / (double) profile.layer_total_ms.size());
    }
    fprintf(out, "================================================\n");
}

void ModelRunner::profile_decoder_layers(const std::vector<int32_t> & tokens) {
    if (!model || tokens.empty()) return;
    using clock = std::chrono::steady_clock;
    const auto & hp = model->hparams;
    // Cap diagnostic length — this path rebuilds a graph per layer.
    const int n_tokens = std::min((int) tokens.size(), 64);

    std::vector<float> embd((size_t) hp.n_embd * n_tokens);
    model->embed_tokens(tokens.data(), n_tokens, embd.data());
    std::vector<int32_t> positions(n_tokens);
    for (int i = 0; i < n_tokens; i++) positions[i] = i;

    std::vector<float> mask_global, mask_sliding;
    build_attn_masks_kv(n_tokens, n_tokens, 0, hp.sliding_window, mask_global, mask_sliding);

    profile.layer_total_ms.assign(hp.n_layer, 0.0);

    // No KV writes in the diagnostic path (avoids gallocr conflicts with the live pool).
    // Relative per-layer cost is still informative for CPU prefill tuning.
    std::vector<float> hidden = embd;
    for (int il = 0; il < hp.n_layer; il++) {
        const auto t0 = clock::now();
        ggml_init_params ip = { graph_mem.size(), graph_mem.data(), true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, layer_graph_nodes_budget(), false);

        ggml_tensor * inp = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
        ggml_set_input(inp);
        ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp_pos);
        ggml_tensor * in_ms = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
        ggml_set_input(in_ms);
        ggml_tensor * in_mg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
        ggml_set_input(in_mg);

        ggml_tensor * out = model->build_decoder_layer_graph(
            ctx, gf, inp, inp_pos, in_ms, in_mg, il, nullptr,
            /*kv=*/nullptr, /*n_kv=*/0, nullptr, nullptr);
        if (!out || !ggml_gallocr_alloc_graph(galloc, gf)) {
            ggml_free(ctx);
            profile.layer_total_ms[il] = -1.0;
            break;
        }
        ggml_backend_tensor_set(inp, hidden.data(), 0, hidden.size() * sizeof(float));
        ggml_backend_tensor_set(inp_pos, positions.data(), 0, positions.size() * sizeof(int32_t));
        ggml_backend_tensor_set(in_ms, mask_sliding.data(), 0, mask_sliding.size() * sizeof(float));
        ggml_backend_tensor_set(in_mg, mask_global.data(), 0, mask_global.size() * sizeof(float));
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            ggml_free(ctx);
            profile.layer_total_ms[il] = -1.0;
            break;
        }
        hidden.resize((size_t) hp.n_embd * n_tokens);
        ggml_backend_tensor_get(out, hidden.data(), 0, hidden.size() * sizeof(float));
        ggml_free(ctx);
        profile.layer_total_ms[il] = std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    }
    profile.final_norm_ms = 0;
    profile.lm_head_ms = 0;
}

void ModelRunner::trace_rope_for_prompt(const Vocab & vocab, const std::string & prompt) {
    const auto & hp = model->hparams;

    std::vector<int32_t> tokens = vocab.tokenize(prompt);
    printf("\n========== Prompt trace ==========\n");
    printf("text: %s\n", prompt.c_str());
    printf("tokens (%zu):", tokens.size());
    for (int32_t t : tokens) printf(" %d", t);
    printf("\npieces:");
    for (int32_t t : tokens) printf(" [%s]", vocab.token_to_piece(t).c_str());
    printf("\n\n");

    const int n_tokens = (int) tokens.size();
    if (n_tokens <= 0) return;

    std::vector<float> embd((size_t) hp.n_embd * n_tokens);
    model->embed_tokens(tokens.data(), n_tokens, embd.data());

    printf("--- Token embeddings (host dequant) ---\n");
    for (int i = 0; i < n_tokens; i++) {
        const float * row = embd.data() + (size_t) i * hp.n_embd;
        double s = 0;
        for (int j = 0; j < hp.n_embd; j++) s += row[j];
        printf("  tok[%d] id=%d mean=%.6g first5:", i, tokens[i], s / hp.n_embd);
        for (int j = 0; j < 5 && j < hp.n_embd; j++) printf(" %.5f", row[j]);
        printf("\n");
    }

    std::vector<int32_t> positions(n_tokens);
    for (int i = 0; i < n_tokens; i++) positions[i] = i;

    printf("\n--- Per-layer path to RoPE (Q/K) ---\n");
    printf("Note: each layer below applies its own weights to the same embedded prompt\n");
    printf("      (true depth needs attention+FFN between layers — not built yet).\n");
    printf("      Layer 0 is the real first-block path up to RoPE.\n\n");

    for (int il = 0; il < hp.n_layer; il++) {
        const bool global = is_gemma3_global_layer(il);
        const float freq = model->rope_freq_for_layer(il);

        ggml_init_params ip = { graph_mem_size(), graph_mem.data(), /*no_alloc=*/true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, graph_nodes_budget(), false);

        ggml_tensor * inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
        ggml_set_input(inp_embd);
        ggml_tensor * inp_pos  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp_pos);

        ggml_tensor * Q_rope = nullptr;
        ggml_tensor * K_rope = nullptr;
        model->build_rope_trace_graph(ctx, gf, inp_embd, inp_pos, il, &Q_rope, &K_rope);

        if (!ggml_gallocr_alloc_graph(galloc, gf)) {
            MYLLAMA_ABORT("graph alloc failed layer %d", il);
        }

        ggml_backend_tensor_set(inp_embd, embd.data(), 0, embd.size() * sizeof(float));
        ggml_backend_tensor_set(inp_pos, positions.data(), 0, positions.size() * sizeof(int32_t));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            MYLLAMA_ABORT("graph compute failed layer %d", il);
        }

        printf(">> layer %2d | %s attn | rope freq_base=%.0f | sliding_window=%d (local layers only)\n",
               il, global ? "GLOBAL" : "local ", freq, hp.sliding_window);

        tensor_print_stats(stdout, "Q after RoPE", backend, Q_rope);
        tensor_print_stats(stdout, "K after RoPE", backend, K_rope);

        if (il == 0 || global) {
            tensor_print_slice(stdout, "Q_rope", backend, Q_rope, 12);
            tensor_print_slice(stdout, "K_rope", backend, K_rope, 12);
            printf("  positions:");
            for (int p : positions) printf(" %d", p);
            printf("\n");
        }

        ggml_free(ctx);
    }

    printf("\n========== End trace ==========\n\n");
}

void ModelRunner::log_tokenization(const Vocab & vocab, const std::vector<int32_t> & tokens,
                                   const GenerateOptions & opt) const {
    trace_printf(opt, "========== Tokenization ==========\n");
    trace_printf(opt, "count=%zu\nids:", tokens.size());
    for (int32_t t : tokens) trace_printf(opt, " %d", t);
    trace_printf(opt, "\npieces:");
    for (int32_t t : tokens) trace_printf(opt, " [%s]", vocab.token_to_piece(t).c_str());
    std::string display;
    for (int32_t t : tokens) display += vocab.token_to_piece(t);
    trace_printf(opt, "\n(display) %s\n\n", vocab.pieces_to_text(display).c_str());
}

void ModelRunner::trace_forward_stack(const std::vector<int32_t> & tokens,
                                      const std::vector<float> & mask_global,
                                      const std::vector<float> & mask_sliding,
                                      const GenerateOptions & opt,
                                      std::vector<float> * final_hidden) const {
    const auto & hp = model->hparams;
    const int n_tokens = (int) tokens.size();

    trace_printf(opt, "========== Forward stack (sequential layers, real hidden carry) ==========\n");
    trace_printf(opt, "embed -> x sqrt(%d) -> %d blocks (RMSNorm, Q/K/V, Q/K norm, RoPE, softmax attn, FFN) -> LM head\n\n",
                 hp.n_embd, hp.n_layer);

    std::vector<float> hidden((size_t) hp.n_embd * n_tokens);
    model->embed_tokens(tokens.data(), n_tokens, hidden.data());
    const float embd_scale = sqrtf((float) hp.n_embd);
    for (float & v : hidden) v *= embd_scale;

    trace_printf(opt, "  after embed x sqrt(n_embd): token0 first8:");
    for (int j = 0; j < 8 && j < hp.n_embd; j++) trace_printf(opt, " %.5f", hidden[j]);
    trace_printf(opt, "\n\n");

    std::vector<int32_t> positions(n_tokens);
    for (int i = 0; i < n_tokens; i++) positions[i] = i;

    std::vector<char> lmem(layer_graph_mem_size());

    for (int il = 0; il < hp.n_layer; il++) {
        const bool global = is_gemma3_global_layer(il);
        const bool show = opt.trace_all_layers || il == opt.trace_detail_layer
                          || il == 0 || il == hp.n_layer - 1;

        ggml_init_params ip = { layer_graph_mem_size(), lmem.data(), /*no_alloc=*/true };
        ggml_context * ctx = ggml_init(ip);
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, layer_graph_nodes_budget(), false);

        ggml_tensor * inp_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
        ggml_set_input(inp_h);
        ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
        ggml_set_input(inp_pos);
        ggml_tensor * in_mask_sliding = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
        ggml_set_input(in_mask_sliding);
        ggml_tensor * in_mask_global  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
        ggml_set_input(in_mask_global);

        DecoderLayerDebug dbg{};
        ggml_tensor * out_h = model->build_decoder_layer_graph(ctx, gf, inp_h, inp_pos,
                                                               in_mask_sliding, in_mask_global, il,
                                                               show ? &dbg : nullptr);
        ggml_build_forward_expand(gf, inp_h);
        ggml_build_forward_expand(gf, inp_pos);
        ggml_build_forward_expand(gf, in_mask_sliding);
        ggml_build_forward_expand(gf, in_mask_global);
        ggml_build_forward_expand(gf, out_h);

        if (!ggml_gallocr_alloc_graph(galloc, gf)) {
            MYLLAMA_ABORT("layer %d alloc failed", il);
        }

        ggml_backend_tensor_set(inp_h, hidden.data(), 0, hidden.size() * sizeof(float));
        ggml_backend_tensor_set(inp_pos, positions.data(), 0, positions.size() * sizeof(int32_t));
        ggml_backend_tensor_set(in_mask_sliding, mask_sliding.data(), 0, mask_sliding.size() * sizeof(float));
        ggml_backend_tensor_set(in_mask_global, mask_global.data(), 0, mask_global.size() * sizeof(float));

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            MYLLAMA_ABORT("layer %d compute failed", il);
        }

        ggml_backend_tensor_get(out_h, hidden.data(), 0, hidden.size() * sizeof(float));

        if (show) {
            trace_printf(opt, "--- LAYER %2d | %s attention | rope_base=%.0f ---\n",
                         il, global ? "GLOBAL" : "local ", model->rope_freq_for_layer(il));
            FILE * primary = opt.verbose ? stdout : opt.log_file;
            FILE * dup     = (opt.verbose && opt.log_file) ? opt.log_file : nullptr;
            if (show && dbg.attn_norm_out) {
                tensor_print_stats_tee(primary, dup, "  attn_norm (RMSNorm)", backend, dbg.attn_norm_out);
                tensor_print_stats_tee(primary, dup, "  Q_rope", backend, dbg.Q_rope);
                tensor_print_stats_tee(primary, dup, "  K_rope", backend, dbg.K_rope);
                tensor_print_stats_tee(primary, dup, "  attn_probs (softmax)", backend, dbg.attn_probs);
                tensor_print_stats_tee(primary, dup, "  attn_out (wo)", backend, dbg.attn_out);
                tensor_print_stats_tee(primary, dup, "  block_out (residual)", backend, dbg.block_out);
                if (il == opt.trace_detail_layer || opt.trace_all_layers) {
                    tensor_print_slice_tee(primary, dup, "  Q_rope", backend, dbg.Q_rope, 12);
                    tensor_print_slice_tee(primary, dup, "  attn_probs", backend, dbg.attn_probs, 12);
                }
            } else {
                tensor_print_stats_tee(primary, dup, "  block_out", backend, out_h);
            }
            trace_printf(opt, "\n");
        } else if (il == 1 && !opt.trace_all_layers) {
            trace_printf(opt, "  ... layers 1..%d omitted (pass --trace-all-layers for every block) ...\n",
                         hp.n_layer - 2);
        }

        ggml_free(ctx);
    }

    trace_printf(opt, "========== End forward stack ==========\n\n");

    if (final_hidden) {
        *final_hidden = std::move(hidden);
    }
}

static int32_t run_forward_kv(ModelRunner & runner,
                              const std::vector<int32_t> & chunk_tokens,
                              int pos_start, int n_past, int n_kv,
                              int decode_step, const GenerateOptions & opt,
                              const Vocab * vocab,
                              std::vector<float> * out_logits = nullptr) {
    using clock = std::chrono::steady_clock;
    const bool prof = runner.cp.profile_layers;
    const auto t_all = clock::now();

    const gemma3_model * model = runner.model;
    const auto & hp = model->hparams;
    const int n_chunk = (int) chunk_tokens.size();

    auto t0 = clock::now();
    std::vector<float> embd((size_t) hp.n_embd * n_chunk);
    model->embed_tokens(chunk_tokens.data(), n_chunk, embd.data());
    if (prof) {
        runner.profile.embed_ms +=
            std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    }

    std::vector<int32_t> positions(n_chunk);
    for (int i = 0; i < n_chunk; i++) positions[i] = pos_start + i;

    t0 = clock::now();
    if (!runner.kv.pool.seq_commit(runner.kv.slot, n_kv)) {
        MYLLAMA_ABORT("run_forward_kv: KV allocation failed (seq_len=%d)", n_kv);
    }
    if (!runner.kv.pool.ensure_private(runner.kv.slot, pos_start, n_chunk)) {
        MYLLAMA_ABORT("run_forward_kv: KV COW allocation failed");
    }

    std::vector<int64_t> kv_write(n_chunk);
    std::vector<int32_t> kv_gather((size_t) n_kv);
    std::vector<int64_t> kv_gather_i64((size_t) n_kv);
    runner.kv.pool.fill_write_row_indices(runner.kv.slot, pos_start, n_chunk, kv_write.data());
    runner.kv.pool.fill_gather_row_indices(runner.kv.slot, n_kv, kv_gather_i64.data());
    for (int i = 0; i < n_kv; i++) kv_gather[i] = (int32_t) kv_gather_i64[i];
    if (prof) {
        runner.profile.kv_alloc_ms +=
            std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    }

    t0 = clock::now();
    std::vector<float> mask_global;
    std::vector<float> mask_sliding;
    build_attn_masks_kv(n_chunk, n_kv, pos_start, hp.sliding_window, mask_global, mask_sliding);
    if (prof) {
        runner.profile.mask_ms +=
            std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    }

    t0 = clock::now();
    ggml_init_params ip = { runner.forward_graph_mem.size(), runner.forward_graph_mem.data(),
                            /*no_alloc=*/true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, forward_graph_nodes_budget(), false);

    ggml_tensor * inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_chunk);
    ggml_set_input(inp_embd);
    ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_chunk);
    ggml_set_input(inp_pos);
    ggml_tensor * in_mask_sliding = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n_chunk);
    ggml_set_input(in_mask_sliding);
    ggml_tensor * in_mask_global  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv, n_chunk);
    ggml_set_input(in_mask_global);
    ggml_tensor * inp_kv_write = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_chunk);
    ggml_set_input(inp_kv_write);
    ggml_tensor * inp_kv_gather = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv);
    ggml_set_input(inp_kv_gather);

    ggml_tensor * logits = model->build_forward_graph(ctx, gf, inp_embd, inp_pos,
                                                      in_mask_sliding, in_mask_global,
                                                      &runner.kv, n_kv, inp_kv_write, inp_kv_gather);

    if (!ggml_gallocr_alloc_graph(runner.galloc, gf)) {
        MYLLAMA_ABORT("forward graph alloc failed (chunk=%d n_kv=%d)", n_chunk, n_kv);
    }

    ggml_backend_tensor_set(inp_embd, embd.data(), 0, embd.size() * sizeof(float));
    ggml_backend_tensor_set(inp_pos, positions.data(), 0, positions.size() * sizeof(int32_t));
    ggml_backend_tensor_set(in_mask_sliding, mask_sliding.data(), 0, mask_sliding.size() * sizeof(float));
    ggml_backend_tensor_set(in_mask_global, mask_global.data(), 0, mask_global.size() * sizeof(float));
    ggml_backend_tensor_set(inp_kv_write, kv_write.data(), 0, kv_write.size() * sizeof(int64_t));
    ggml_backend_tensor_set(inp_kv_gather, kv_gather.data(), 0, kv_gather.size() * sizeof(int32_t));
    if (prof) {
        runner.profile.graph_setup_ms +=
            std::chrono::duration<double, std::milli>(clock::now() - t0).count();
    }

    t0 = clock::now();
    if (ggml_backend_graph_compute(runner.backend, gf) != GGML_STATUS_SUCCESS) {
        MYLLAMA_ABORT("forward graph compute failed");
    }
    if (prof) {
        runner.profile.compute_ms +=
            std::chrono::duration<double, std::milli>(clock::now() - t0).count();
        runner.profile.total_ms +=
            std::chrono::duration<double, std::milli>(clock::now() - t_all).count();
        runner.profile.calls++;
    }

    if (vocab && trace_enabled(opt)) {
        FILE * log_dup = (opt.verbose && opt.log_file) ? opt.log_file : nullptr;
        FILE * primary = opt.verbose ? stdout : opt.log_file;
        lm_head_log_decode_step(primary, runner.backend, logits, *vocab, opt.log_top_k, decode_step,
                                pos_start + n_chunk, log_dup);
    }

    if (out_logits) {
        out_logits->resize((size_t) logits->ne[0]);
        ggml_backend_tensor_get(logits, out_logits->data(), 0, out_logits->size() * sizeof(float));
    }

    const int32_t next = lm_head_greedy_last(runner.backend, logits);
    ggml_free(ctx);
    return next;
}

std::vector<float> ModelRunner::append_tokens(const std::vector<int32_t> & tokens) {
    if (tokens.empty()) MYLLAMA_ABORT("append_tokens: empty chunk");
    const int n_total = kv.n_past + (int) tokens.size();
    if (n_total > cp.n_ctx) MYLLAMA_ABORT("append_tokens: %d tokens exceed n_ctx %d", n_total, cp.n_ctx);

    GenerateOptions quiet;
    quiet.verbose = false;
    std::vector<float> logits;

    // Some ggml CPU attention shapes with tiny n_q after a mid-page split diverge
    // numerically (argmax usually still matches). Keep chunks reasonably wide.
    int chunk_lim = cp.prefill_chunk_size > 0 ? cp.prefill_chunk_size : (int) tokens.size();
    if (cp.prefill_chunk_size > 0 && chunk_lim < 8) chunk_lim = 8;
    int offset = 0;
    while (offset < (int) tokens.size()) {
        const int n_chunk = std::min(chunk_lim, (int) tokens.size() - offset);
        std::vector<int32_t> chunk(tokens.begin() + offset, tokens.begin() + offset + n_chunk);
        const int pos_start = kv.n_past;
        const int n_kv = pos_start + n_chunk;
        run_forward_kv(*this, chunk, pos_start, pos_start, n_kv, 0, quiet, nullptr, &logits);
        kv.n_past = n_kv;
        offset += n_chunk;
    }
    return logits;
}

int ModelRunner::prefill_shared_prefix(const std::vector<int32_t> & tokens) {
    if (tokens.empty()) MYLLAMA_ABORT("prefill_shared_prefix: empty");
    // Use a dedicated slot so the default chat slot stays independent.
    const int slot = kv.pool.alloc_slot();
    const int saved = kv.slot;
    const int saved_past = kv.n_past;
    kv.slot = slot;
    kv.n_past = 0;
    append_tokens(tokens);
    const int prefix_id = kv.pool.capture_prefix(slot);
    // Drop the staging slot's page-table retains; registry keeps the prefix alive.
    kv.pool.free_slot(slot);
    kv.slot = saved;
    kv.n_past = saved_past;
    return prefix_id;
}

int ModelRunner::open_sequence(int prefix_id) {
    const int slot = kv.pool.alloc_slot();
    kv.pool.attach_prefix(slot, prefix_id);
    return slot;
}

void ModelRunner::close_sequence(int slot) {
    if (slot == kv.slot) {
        kv.clear();
        return;
    }
    kv.pool.free_slot(slot);
}

void ModelRunner::release_prefix(int prefix_id) {
    kv.pool.release_prefix(prefix_id);
}

int ModelRunner::prefix_len(int prefix_id) const {
    return kv.pool.prefix_token_len(prefix_id);
}

void ModelRunner::set_cpu_threads(int n_threads) {
    if (n_threads < 1) n_threads = 1;
    cp.n_threads = n_threads;
    if (backend) {
        ggml_backend_cpu_set_n_threads(backend, n_threads);
    }
}

void ModelRunner::kv_rollback(int n_past) {
    if (n_past < 0 || n_past > kv.n_past) {
        MYLLAMA_ABORT("kv_rollback: %d outside [0, %d]", n_past, kv.n_past);
    }
    kv.pool.rollback_slot(kv.slot, n_past);
    kv.n_past = n_past;
}

BatchForwardResult ModelRunner::forward_continuous_batch(const std::vector<BatchSequence> & seqs) {
    BatchForwardResult out;
    if (seqs.empty()) return out;

    const auto & hp = model->hparams;
    int n_tokens = 0;
    int n_kv_total = 0;
    std::vector<int> n_q_per_seq, n_kv_per_seq, q_pos_start;
    std::vector<int> prior_seq_len;
    prior_seq_len.reserve(seqs.size());
    for (const auto & s : seqs) {
        prior_seq_len.push_back(kv.pool.slots[s.slot].seq_len);
        const int nq = (int) s.tokens.size();
        const int nkv = s.pos_start + nq;
        n_q_per_seq.push_back(nq);
        n_kv_per_seq.push_back(nkv);
        q_pos_start.push_back(s.pos_start);
        n_tokens += nq;
        n_kv_total += nkv;
    }
    for (size_t si = 0; si < seqs.size(); si++) {
        if (!kv.pool.seq_commit(seqs[si].slot, n_kv_per_seq[si])) {
            for (size_t rj = 0; rj < si; rj++) {
                kv.pool.rollback_slot(seqs[rj].slot, prior_seq_len[rj]);
            }
            out.ok = false;
            return out;
        }
    }
    for (size_t si = 0; si < seqs.size(); si++) {
        if (!kv.pool.ensure_private(seqs[si].slot, seqs[si].pos_start, n_q_per_seq[si])) {
            for (size_t rj = 0; rj < seqs.size(); rj++) {
                kv.pool.rollback_slot(seqs[rj].slot, prior_seq_len[rj]);
            }
            out.ok = false;
            return out;
        }
    }

    std::vector<int32_t> tokens((size_t) n_tokens);
    std::vector<int32_t> positions((size_t) n_tokens);
    std::vector<int64_t> kv_write((size_t) n_tokens);
    std::vector<int32_t> kv_gather((size_t) n_kv_total);
    std::vector<int64_t> kv_gather_i64((size_t) n_kv_total);
    std::vector<int32_t> logits_cols((size_t) seqs.size());

    int t_off = 0;
    int kv_off = 0;
    for (size_t si = 0; si < seqs.size(); si++) {
        const auto & s = seqs[si];
        const int nq = (int) s.tokens.size();
        for (int i = 0; i < nq; i++) {
            tokens[(size_t) t_off + i]     = s.tokens[i];
            positions[(size_t) t_off + i]  = s.pos_start + i;
        }
        kv.pool.fill_write_row_indices(s.slot, s.pos_start, nq, kv_write.data() + t_off);
        kv.pool.fill_gather_row_indices(s.slot, n_kv_per_seq[si], kv_gather_i64.data() + kv_off);
        for (int j = 0; j < n_kv_per_seq[si]; j++) {
            kv_gather[(size_t) kv_off + j] = (int32_t) kv_gather_i64[(size_t) kv_off + j];
        }
        logits_cols[si] = (int32_t) (t_off + nq - 1);
        t_off += nq;
        kv_off += n_kv_per_seq[si];
    }

    std::vector<AttnSegment> segs(seqs.size());
    std::vector<std::vector<float>> mask_global_host(seqs.size());
    std::vector<std::vector<float>> mask_sliding_host(seqs.size());
    t_off = 0;
    kv_off = 0;
    for (size_t si = 0; si < seqs.size(); si++) {
        segs[si] = {t_off, n_q_per_seq[si], kv_off, n_kv_per_seq[si], q_pos_start[si]};
        build_attn_masks_kv(n_q_per_seq[si], n_kv_per_seq[si], q_pos_start[si], hp.sliding_window,
                            mask_global_host[si], mask_sliding_host[si]);
        t_off += n_q_per_seq[si];
        kv_off += n_kv_per_seq[si];
    }

    std::vector<float> embd((size_t) hp.n_embd * n_tokens);
    model->embed_tokens(tokens.data(), n_tokens, embd.data());

    ggml_init_params ip = { forward_graph_mem.size(), forward_graph_mem.data(), true };
    ggml_context * ctx = ggml_init(ip);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx, forward_graph_nodes_budget(), false);

    ggml_tensor * inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
    ggml_set_input(inp_embd);
    ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp_pos);
    ggml_tensor * inp_kv_write  = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    ggml_set_input(inp_kv_write);
    ggml_tensor * inp_kv_gather = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_kv_total);
    ggml_set_input(inp_kv_gather);
    ggml_tensor * inp_logits_cols = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int) seqs.size());
    ggml_set_input(inp_logits_cols);

    std::vector<ggml_tensor *> seg_masks_sliding(seqs.size());
    std::vector<ggml_tensor *> seg_masks_global(seqs.size());
    for (size_t si = 0; si < seqs.size(); si++) {
        seg_masks_sliding[si] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv_per_seq[si], n_q_per_seq[si]);
        ggml_set_input(seg_masks_sliding[si]);
        seg_masks_global[si] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_kv_per_seq[si], n_q_per_seq[si]);
        ggml_set_input(seg_masks_global[si]);
    }

    // Segmented path ignores the legacy single-mask arguments (pass nullptr).
    ggml_tensor * logits = model->build_forward_graph(ctx, gf, inp_embd, inp_pos,
                                                      /*mask_sliding=*/nullptr,
                                                      /*mask_global=*/nullptr,
                                                      &kv, n_kv_total, inp_kv_write,
                                                      inp_kv_gather, inp_logits_cols,
                                                      &segs, &seg_masks_sliding, &seg_masks_global);

    if (!ggml_gallocr_alloc_graph(galloc, gf)) MYLLAMA_ABORT("continuous batch alloc failed");

    ggml_backend_tensor_set(inp_embd, embd.data(), 0, embd.size() * sizeof(float));
    ggml_backend_tensor_set(inp_pos, positions.data(), 0, positions.size() * sizeof(int32_t));
    ggml_backend_tensor_set(inp_kv_write, kv_write.data(), 0, kv_write.size() * sizeof(int64_t));
    ggml_backend_tensor_set(inp_kv_gather, kv_gather.data(), 0, kv_gather.size() * sizeof(int32_t));
    ggml_backend_tensor_set(inp_logits_cols, logits_cols.data(), 0, logits_cols.size() * sizeof(int32_t));
    for (size_t si = 0; si < seqs.size(); si++) {
        ggml_backend_tensor_set(seg_masks_sliding[si], mask_sliding_host[si].data(), 0,
                                mask_sliding_host[si].size() * sizeof(float));
        ggml_backend_tensor_set(seg_masks_global[si], mask_global_host[si].data(), 0,
                                mask_global_host[si].size() * sizeof(float));
    }

    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
        MYLLAMA_ABORT("continuous batch compute failed");
    }

    const int64_t n_vocab = logits->ne[0];
    const int64_t n_cols  = logits->ne[1];
    out.logits.resize(seqs.size());
    for (int64_t c = 0; c < n_cols; c++) {
        out.logits[(size_t) c].resize((size_t) n_vocab);
        ggml_backend_tensor_get(logits, out.logits[(size_t) c].data(), (size_t) c * logits->nb[1],
                                (size_t) n_vocab * sizeof(float));
    }

    for (size_t si = 0; si < seqs.size(); si++) {
        kv.pool.seq_commit(seqs[si].slot, n_kv_per_seq[si]);
        if ((int) seqs[si].slot == kv.slot) kv.n_past = n_kv_per_seq[si];
    }

    ggml_free(ctx);
    return out;
}

std::vector<float> ModelRunner::forward_slot_chunk(int slot, const std::vector<int32_t> & tokens,
                                                   int pos_start) {
    std::vector<float> logits;
    if (!try_forward_slot_chunk(slot, tokens, pos_start, logits)) {
        MYLLAMA_ABORT("forward_slot_chunk: KV forward failed");
    }
    return logits;
}

bool ModelRunner::try_forward_slot_chunk(int slot, const std::vector<int32_t> & tokens,
                                         int pos_start, std::vector<float> & out_logits) {
    if (tokens.empty()) return false;
    BatchForwardResult r = forward_continuous_batch({{slot, tokens, pos_start}});
    if (!r.ok || r.logits.empty()) return false;
    out_logits = std::move(r.logits[0]);
    return true;
}

std::string ModelRunner::generate_greedy(const Vocab & vocab, const std::string & prompt,
                                        const GenerateOptions & opt) {
    const auto & hp = model->hparams;
    std::vector<int32_t> tokens = vocab.tokenize(prompt);
    if (tokens.empty()) return {};
    const size_t n_prompt_tokens = tokens.size();
    const int max_new_tokens = opt.max_new_tokens < 1 ? 1 : opt.max_new_tokens;

    if (trace_enabled(opt)) {
        log_tokenization(vocab, tokens, opt);
    }

    kv.clear();
    if ((int) n_prompt_tokens >= cp.n_ctx) {
        MYLLAMA_ABORT("prompt length %zu >= n_ctx %d", n_prompt_tokens, cp.n_ctx);
    }

    if (trace_enabled(opt) && max_new_tokens > 0) {
        const int n_prompt = (int) n_prompt_tokens;
        std::vector<float> mask_global;
        std::vector<float> mask_sliding;
        build_attn_masks_kv(n_prompt, n_prompt, 0, hp.sliding_window, mask_global, mask_sliding);
        trace_printf(opt, ">>> KV cache: prefill prompt (%d tokens), then decode with 1-token forwards\n",
                     n_prompt);
        if (opt.verbose || opt.log_file) {
            trace_forward_stack(tokens, mask_global, mask_sliding, opt, nullptr);
        }
    }

    for (int step = 0; step < max_new_tokens; step++) {
        const bool is_prefill = (step == 0);
        const int n_chunk = is_prefill ? (int) n_prompt_tokens : 1;
        const int n_past = kv.n_past;
        const int pos_start = n_past;
        const int n_kv = n_past + n_chunk;

        if (n_kv > cp.n_ctx) break;

        if (trace_enabled(opt)) {
            trace_printf(opt, ">>> %s (chunk=%d n_past=%d n_kv=%d) step %d / %d ...\n",
                         is_prefill ? "prefill" : "decode", n_chunk, n_past, n_kv, step, max_new_tokens);
        }

        std::vector<int32_t> chunk;
        if (is_prefill) {
            chunk = tokens;
        } else {
            chunk.push_back(tokens.back());
        }

        const int32_t next = run_forward_kv(*this, chunk, pos_start, n_past, n_kv, step, opt, &vocab);
        kv.n_past = n_kv;

        if (vocab.eos_id >= 0 && next == vocab.eos_id) {
            if (trace_enabled(opt)) {
                trace_printf(opt, "(eos token %d — stopping decode)\n\n", vocab.eos_id);
            }
            break;
        }
        tokens.push_back(next);
    }

    std::string continuation;
    for (size_t i = n_prompt_tokens; i < tokens.size(); i++) {
        continuation += vocab.token_to_piece(tokens[i]);
    }
    return continuation;
}

} // namespace myllama