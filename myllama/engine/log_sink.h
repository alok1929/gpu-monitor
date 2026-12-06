#pragma once

#include <cstdio>
#include <cstdarg>

namespace myllama {

struct GenerateOptions;

// Write formatted trace lines to stdout (if opt.verbose) and/or opt.log_file.
void trace_printf(const GenerateOptions & opt, const char * fmt, ...)
    __attribute__((format(printf, 2, 3)));

} // namespace myllama