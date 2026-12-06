#include "inspect.h"

#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <string>

static void print_kv_value(const gguf_context * ctx, int64_t id) {
    const gguf_type type = gguf_get_kv_type(ctx, id);
    switch (type) {
        case GGUF_TYPE_UINT8:   printf("%u", gguf_get_val_u8(ctx, id)); break;
        case GGUF_TYPE_INT8:    printf("%d", gguf_get_val_i8(ctx, id)); break;
        case GGUF_TYPE_UINT16:  printf("%u", gguf_get_val_u16(ctx, id)); break;
        case GGUF_TYPE_INT16:   printf("%d", gguf_get_val_i16(ctx, id)); break;
        case GGUF_TYPE_UINT32:  printf("%u", gguf_get_val_u32(ctx, id)); break;
        case GGUF_TYPE_INT32:   printf("%d", gguf_get_val_i32(ctx, id)); break;
        case GGUF_TYPE_FLOAT32: printf("%g", (double)gguf_get_val_f32(ctx, id)); break;
        case GGUF_TYPE_UINT64:  printf("%llu", (unsigned long long)gguf_get_val_u64(ctx, id)); break;
        case GGUF_TYPE_INT64:   printf("%lld", (long long)gguf_get_val_i64(ctx, id)); break;
        case GGUF_TYPE_FLOAT64: printf("%g", gguf_get_val_f64(ctx, id)); break;
        case GGUF_TYPE_BOOL:    printf("%s", gguf_get_val_bool(ctx, id) ? "true" : "false"); break;
        case GGUF_TYPE_STRING:  printf("\"%s\"", gguf_get_val_str(ctx, id)); break;
        case GGUF_TYPE_ARRAY: {
            const gguf_type arr_type = gguf_get_arr_type(ctx, id);
            const size_t n = gguf_get_arr_n(ctx, id);
            printf("[%s, len=%zu] ", gguf_type_name(arr_type), n);
            if (arr_type == GGUF_TYPE_STRING) {
                const size_t show = n < 8 ? n : 8;
                printf("[");
                for (size_t i = 0; i < show; ++i) {
                    if (i) printf(", ");
                    printf("\"%s\"", gguf_get_arr_str(ctx, id, i));
                }
                if (n > show) printf(", ...");
                printf("]");
            } else if (arr_type == GGUF_TYPE_INT32 && n > 0) {
                const int32_t * data = (const int32_t *) gguf_get_arr_data(ctx, id);
                const size_t show = n < 16 ? n : 16;
                printf("[");
                for (size_t i = 0; i < show; ++i) {
                    if (i) printf(", ");
                    printf("%d", data[i]);
                }
                if (n > show) printf(", ...");
                printf("]");
            } else if (arr_type == GGUF_TYPE_FLOAT32 && n > 0) {
                const float * data = (const float *) gguf_get_arr_data(ctx, id);
                const size_t show = n < 8 ? n : 8;
                printf("[");
                for (size_t i = 0; i < show; ++i) {
                    if (i) printf(", ");
                    printf("%g", (double)data[i]);
                }
                if (n > show) printf(", ...");
                printf("]");
            } else {
                printf("(binary array, not expanded)");
            }
            break;
        }
        default:
            printf("(unsupported type %d)", (int)type);
            break;
    }
}

static std::string shape_str(const ggml_tensor * t) {
    char buf[128];
    int n = snprintf(buf, sizeof(buf), "%lld", (long long)t->ne[0]);
    for (int d = 1; d < GGML_MAX_DIMS && t->ne[d] > 1; ++d) {
        n += snprintf(buf + n, sizeof(buf) - (size_t)n, "x%lld", (long long)t->ne[d]);
    }
    return buf;
}

int inspect_gguf(const char * path) {
    printf("=== GGUF loader ===\n");
    printf("file: %s\n\n", path);

    ggml_context * meta = nullptr;
    gguf_init_params params = {
        /*no_alloc =*/ true,
        /*ctx      =*/ &meta,
    };

    gguf_context * gguf = gguf_init_from_file(path, params);
    if (!gguf) {
        fprintf(stderr, "failed to open GGUF: %s\n", path);
        return 1;
    }

    printf("--- File header ---\n");
    printf("magic: GGUF\n");
    printf("version: %u\n", gguf_get_version(gguf));
    printf("alignment: %zu bytes\n", gguf_get_alignment(gguf));
    printf("tensor data starts at offset: %zu\n", gguf_get_data_offset(gguf));
    printf("metadata keys: %lld\n", (long long)gguf_get_n_kv(gguf));
    printf("tensors: %lld\n\n", (long long)gguf_get_n_tensors(gguf));

    printf("--- Metadata (key-value) ---\n");
    printf("These describe the architecture, tokenizer, and how to run inference.\n\n");
    for (int64_t i = 0; i < gguf_get_n_kv(gguf); ++i) {
        printf("  %s = ", gguf_get_key(gguf, i));
        print_kv_value(gguf, i);
        printf("\n");
    }

    printf("\n--- Tensors (weights + embeddings) ---\n");
    printf("Each row is one weight tensor; types like Q4_K_M are 4-bit quantized weights.\n\n");

    size_t total_bytes = 0;
    const int64_t n_tensors = gguf_get_n_tensors(gguf);
    for (int64_t i = 0; i < n_tensors; ++i) {
        const char * name = gguf_get_tensor_name(gguf, i);
        const enum ggml_type type = gguf_get_tensor_type(gguf, i);
        const size_t nbytes = gguf_get_tensor_size(gguf, i);
        total_bytes += nbytes;

        ggml_tensor * t = ggml_get_tensor(meta, name);
        printf("  %-48s %-8s shape %-20s %8.2f MiB\n",
               name,
               ggml_type_name(type),
               shape_str(t).c_str(),
               nbytes / (1024.0 * 1024.0));

        if (i == 19 && n_tensors > 25) {
            printf("  ... (%lld more tensors)\n", (long long)(n_tensors - 20));
            for (int64_t j = 20; j < n_tensors; ++j) {
                total_bytes += gguf_get_tensor_size(gguf, j);
            }
            break;
        }
    }
    printf("\nTotal tensor payload (from headers): %.2f MiB\n", total_bytes / (1024.0 * 1024.0));

    printf("\n--- Loading tensor bytes into memory ---\n");
    gguf_free(gguf);
    ggml_free(meta);
    meta = nullptr;

    gguf_init_params load_params = {
        /*no_alloc =*/ false,
        /*ctx      =*/ &meta,
    };
    gguf = gguf_init_from_file(path, load_params);
    if (!gguf) {
        fprintf(stderr, "failed to load tensor data\n");
        return 1;
    }

    ggml_tensor * embd = ggml_get_tensor(meta, "token_embd.weight");
    printf("Load OK. Example tensor token_embd.weight: type %s, shape %s, data @ %p\n",
           ggml_type_name(embd->type),
           shape_str(embd).c_str(),
           (void *) embd->data);

    gguf_free(gguf);
    ggml_free(meta);
    return 0;
}