#include "config.h"
#include "engine/model_runner.h"
#include "models/gemma3.h"
#include "models/model.h"
#include "tokenizer/vocab.h"
#include "utils/gguf.h"
#include <cmath>
#include <cstdio>
#include <memory>
#include <vector>
using namespace myllama;
static double maxdiff(const std::vector<float>&a,const std::vector<float>&b){
    double m=0; for(size_t i=0;i<a.size();i++) m=std::max(m,(double)std::fabs(a[i]-b[i])); return m;}
int main() {
    ModelParams mp; mp.path="models/gemma-3-1b-it-Q4_K_M.gguf";
    std::unique_ptr<Model> model(load_model(mp));
    auto*gemma=dynamic_cast<gemma3_model*>(model.get());
    Vocab vocab; {GgufFile gf(mp.path); vocab.load(gf);} 
    ContextParams cp; cp.n_ctx=256; cp.n_threads=1; cp.max_slots=2; cp.prefill_chunk_size=0;
    ModelRunner runner; runner.init(*gemma,cp);
    auto toks=vocab.tokenize(vocab.wrap_user_prompt("Hello world, this is a short prompt for testing."),true);
    printf("hello_len=%zu\n", toks.size());
    // exact earlier passing cases
    {
        auto t=toks; // 25
        runner.kv_clear(); auto full=runner.append_tokens(t);
        runner.cp.prefill_chunk_size=8; runner.kv_clear(); auto m=runner.append_tokens(t);
        printf("hello chunk8 d=%.6e\n", maxdiff(full,m));
    }
    {
        auto t=toks; t.resize(16);
        runner.cp.prefill_chunk_size=0; runner.kv_clear(); auto full=runner.append_tokens(t);
        runner.kv_clear();
        runner.append_tokens(std::vector<int32_t>(t.begin(),t.begin()+8));
        auto m=runner.append_tokens(std::vector<int32_t>(t.begin()+8,t.end()));
        printf("hello 8+8 on 16 d=%.6e\n", maxdiff(full,m));
    }
    {
        auto t=toks; t.resize(32); while(t.size()<32) t.push_back(t.back());
        runner.cp.prefill_chunk_size=0; runner.kv_clear(); auto full=runner.append_tokens(t);
        runner.cp.prefill_chunk_size=8; runner.kv_clear(); auto m=runner.append_tokens(t);
        printf("hello32 chunk8 d=%.6e\n", maxdiff(full,m));
    }
    return 0;
}
