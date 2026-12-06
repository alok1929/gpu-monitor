#include "engine/model_runner.h"
#include "engine/tensor_debug.h"
#include "engine/log_sink.h"
#include "layers/lm_head.h"
#include "common.h"

#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

namespace myllama {

static bool trace_enabled(const GenerateOptions & opt) {
    return opt.verbose || opt.log_file;
}

static int graph_nodes_budget() { return 128; }
static int forward_graph_nodes_budget() { return 8192; }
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

static void build_attn_masks(int n_tokens, int sliding_window,
                             std::vector<float> & mask_global,
                             std::vector<float> & mask_sliding) {
    const size_t n = (size_t) n_tokens * n_tokens;
    mask_global.assign(n, 0.0f);
    mask_sliding.assign(n, 0.0f);
    for (int i = 0; i < n_tokens; i++) {
        for (int j = 0; j < n_tokens; j++) {
            const size_t ij = (size_t) i * n_tokens + j;
            if (j > i) {
                mask_global[ij] = -INFINITY;
                mask_sliding[ij] = -INFINITY;
            } else if (i - j >= sliding_window) {
                mask_sliding[ij] = -INFINITY;
            }
        }
    }
}

void ModelRunner::init(const gemma3_model & m, const ContextParams & cp_) {
    model = &m;
    cp    = cp_;
    backend = ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(backend, cp.n_threads);
    galloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    graph_mem.resize(graph_mem_size());
    MYLLAMA_LOG("runner: CPU backend, threads=%d", cp.n_threads);
}

void ModelRunner::free() {
    if (galloc) { ggml_gallocr_free(galloc); galloc = nullptr; }
    if (backend) { ggml_backend_free(backend); backend = nullptr; }
    model = nullptr;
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

    std::vector<char> fgraph_mem(forward_graph_mem_size());

    for (int step = 0; step < max_new_tokens; step++) {
        const int n_tokens = (int) tokens.size();
        if (n_tokens >= cp.n_ctx) break;

        if (trace_enabled(opt)) {
            trace_printf(opt, ">>> running forward pass for decode step %d / up to %d new tokens (seq_len=%d) ...\n",
                         step, max_new_tokens, n_tokens);
        }

        std::vector<float> embd((size_t) hp.n_embd * n_tokens);
        model->embed_tokens(tokens.data(), n_tokens, embd.data());

        std::vector<int32_t> positions(n_tokens);
        for (int i = 0; i < n_tokens; i++) positions[i] = i;

        std::vector<float> mask_global;
        std::vector<float> mask_sliding;
        build_attn_masks(n_tokens, hp.sliding_window, mask_global, mask_sliding);

        std::vector<float> stacked_hidden;
        const bool use_stacked = trace_enabled(opt) && step == 0;
        if (use_stacked) {
            trace_forward_stack(tokens, mask_global, mask_sliding, opt, &stacked_hidden);
        }

        ggml_init_params ip = { forward_graph_mem_size(), fgraph_mem.data(), /*no_alloc=*/true };
        ggml_context * ctx = ggml_init(ip);
        const int node_budget = use_stacked ? 256 : forward_graph_nodes_budget();
        ggml_cgraph * gf = ggml_new_graph_custom(ctx, node_budget, false);

        ggml_tensor * logits = nullptr;
        if (use_stacked && stacked_hidden.size() == embd.size()) {
            trace_printf(opt, ">>> LM head on final hidden from stack trace (same as fused forward) ...\n");
            ggml_tensor * inp_h = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
            ggml_set_input(inp_h);
            logits = lm_head_logits(ctx, gf, inp_h, model->output_norm, model->output, hp.rms_eps);
            if (!ggml_gallocr_alloc_graph(galloc, gf)) {
                MYLLAMA_ABORT("lm_head alloc failed");
            }
            ggml_backend_tensor_set(inp_h, stacked_hidden.data(), 0, stacked_hidden.size() * sizeof(float));
        } else {
            ggml_tensor * inp_embd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hp.n_embd, n_tokens);
            ggml_set_input(inp_embd);
            ggml_tensor * inp_pos = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_tokens);
            ggml_set_input(inp_pos);
            ggml_tensor * in_mask_sliding = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
            ggml_set_input(in_mask_sliding);
            ggml_tensor * in_mask_global  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_tokens, n_tokens);
            ggml_set_input(in_mask_global);

            logits = model->build_forward_graph(ctx, gf, inp_embd, inp_pos,
                                                in_mask_sliding, in_mask_global);

            if (!ggml_gallocr_alloc_graph(galloc, gf)) {
                MYLLAMA_ABORT("forward graph alloc failed (n_tokens=%d)", n_tokens);
            }

            ggml_backend_tensor_set(inp_embd, embd.data(), 0, embd.size() * sizeof(float));
            ggml_backend_tensor_set(inp_pos, positions.data(), 0, positions.size() * sizeof(int32_t));
            ggml_backend_tensor_set(in_mask_sliding, mask_sliding.data(), 0,
                                    mask_sliding.size() * sizeof(float));
            ggml_backend_tensor_set(in_mask_global, mask_global.data(), 0,
                                    mask_global.size() * sizeof(float));
        }

        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            MYLLAMA_ABORT("forward graph compute failed");
        }

        if (trace_enabled(opt)) {
            FILE * log_dup = (opt.verbose && opt.log_file) ? opt.log_file : nullptr;
            FILE * primary = opt.verbose ? stdout : opt.log_file;
            lm_head_log_decode_step(primary, backend, logits, vocab, opt.log_top_k, step, n_tokens,
                                    log_dup);
        }

        const int32_t next = lm_head_greedy_last(backend, logits);
        ggml_free(ctx);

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