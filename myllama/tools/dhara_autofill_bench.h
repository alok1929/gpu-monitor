#pragma once

#include "config.h"
#include "engine/model_runner.h"
#include "models/gemma3.h"
#include "tokenizer/vocab.h"

namespace myllama {

struct DharaAutofillTask {
    const char * group_id;
    const char * field_id;
    const char * type;
    const char * user_blob;
    const char * suffix_or_instructions;
};

struct DharaAutofillGroup {
    const char * id;
    const char * title;
};

extern const char kSharedPdfContext[];
extern const int kSharedPdfContextLen;
extern const DharaAutofillTask kAutofillTasks[];
extern const int kNumAutofillTasks;
extern const DharaAutofillGroup kAutofillGroups[];
extern const int kNumAutofillGroups;

struct DharaAutofillOptions {
    char scenario = 'A'; // A|B|C|D|E|all
    int  max_new = 32;
    int  stagger_ms = 0;
    int  kv_initial = 16;
    int  kv_grow = 32;
    bool pipeline_compare = false;
};

int run_dhara_autofill_bench(ModelRunner & runner, const Vocab & vocab,
                             const gemma3_model & model, DharaAutofillOptions opt);

} // namespace myllama