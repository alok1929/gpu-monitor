#include "engine/tensor_debug.h"

#include <cmath>
#include <vector>

namespace myllama {

static size_t nelements(const ggml_tensor * t) {
    size_t n = 1;
    for (int i = 0; i < GGML_MAX_DIMS; i++) n *= (size_t) t->ne[i];
    return n;
}

void tensor_print_stats(FILE * out, const char * label, ggml_backend_t backend, ggml_tensor * t) {
    if (!t) {
        fprintf(out, "  %s: (null)\n", label);
        return;
    }
    const size_t n = nelements(t);
    std::vector<float> buf(n);
    ggml_backend_tensor_get(t, buf.data(), 0, n * sizeof(float));

    double sum = 0, sum2 = 0;
    float mn = buf[0], mx = buf[0];
    for (size_t i = 0; i < n; i++) {
        float v = buf[i];
        sum += v;
        sum2 += (double) v * v;
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }
    const double mean = n ? sum / (double) n : 0.0;
    const double var  = n ? sum2 / (double) n - mean * mean : 0.0;
    fprintf(out, "  %s: shape[%lld,%lld,%lld,%lld] n=%zu mean=%.6g std=%.6g min=%.6g max=%.6g\n",
            label,
            (long long) t->ne[0], (long long) t->ne[1],
            (long long) t->ne[2], (long long) t->ne[3],
            n, mean, sqrt(fmax(0.0, var)), mn, mx);
}

void tensor_print_stats_tee(FILE * out, FILE * log_dup, const char * label,
                            ggml_backend_t backend, ggml_tensor * t) {
    tensor_print_stats(out, label, backend, t);
    if (log_dup && log_dup != out) {
        tensor_print_stats(log_dup, label, backend, t);
    }
}

void tensor_print_slice_tee(FILE * out, FILE * log_dup, const char * label,
                            ggml_backend_t backend, ggml_tensor * t, int max_elems) {
    tensor_print_slice(out, label, backend, t, max_elems);
    if (log_dup && log_dup != out) {
        tensor_print_slice(log_dup, label, backend, t, max_elems);
    }
}

void tensor_print_slice(FILE * out, const char * label, ggml_backend_t backend, ggml_tensor * t,
                        int max_elems) {
    if (!t) return;
    const size_t n = nelements(t);
    std::vector<float> buf(n);
    ggml_backend_tensor_get(t, buf.data(), 0, n * sizeof(float));
    const int show = (int) (n < (size_t) max_elems ? n : (size_t) max_elems);
    fprintf(out, "  %s first %d:", label, show);
    for (int i = 0; i < show; i++) fprintf(out, " % .5f", buf[i]);
    fprintf(out, "\n");
}

} // namespace myllama