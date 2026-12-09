#include "engine/services/log_sink/log_sink.h"
#include "engine/generate_options.h"

#include <cstdarg>

namespace myllama {

void trace_printf(const GenerateOptions & opt, const char * fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    if (opt.verbose) {
        va_list a2;
        va_copy(a2, ap);
        vfprintf(stdout, fmt, a2);
        va_end(a2);
        fflush(stdout);
    }
    if (opt.log_file) {
        va_list a3;
        va_copy(a3, ap);
        vfprintf(opt.log_file, fmt, a3);
        va_end(a3);
        fflush(opt.log_file);
    }
    va_end(ap);
}

} // namespace myllama