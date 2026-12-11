#include "tools/dhara_autofill_bench.h"
#include "engine/services/scheduler/continuous_scheduler.h"
#include "common.h"

#include <unordered_map>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace myllama {

namespace {

using clock = std::chrono::steady_clock;

double ms_since(clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(clock::now() - t0).count();
}

long rss_kb() {
    std::ifstream f("/proc/self/status");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("VmRSS:", 0) == 0) {
            return std::strtol(line.c_str() + 6, nullptr, 10);
        }
    }
    return -1;
}

struct FieldResult {
    const char * group_id = "";
    const char * field_id = "";
    const char * type = "";
    int prompt_tokens = 0;
    int output_tokens = 0;
    double prefill_ms = 0;
    double decode_ms = 0;
    double total_ms = 0;
    bool parse_ok = false;
    bool exec_ok = false;
};

bool validate_task_b_text(const std::string & text, const char * field_id) {
    if (text.find(field_id) == std::string::npos) return false;
    const size_t b = text.find('{');
    const size_t e = text.rfind('}');
    return b != std::string::npos && e > b;
}

bool validate_catalogue_text(const std::string & text) {
    const size_t b = text.find('{');
    const size_t e = text.rfind('}');
    return b != std::string::npos && e > b;
}

std::string build_shared_prefix(const std::string & group_title) {
    std::string s = "<start_of_turn>user\n";
    if (kSharedPdfContextLen > 0) {
        s.append(kSharedPdfContext, (size_t) kSharedPdfContextLen);
        s.push_back('\n');
    }
    s += "\nTable group: ";
    s += group_title;
    s += "\n";
    return s;
}

std::vector<int32_t> tokens_for_task(const Vocab & vocab, const DharaAutofillTask & task,
                                     const std::string & shared_prefix) {
    if (std::string(task.type) == "task_b_field") {
        return vocab.tokenize(task.suffix_or_instructions, false);
    }
    std::string user = task.user_blob;
    user += "\n\n";
    user += task.suffix_or_instructions;
    user += "\n<end_of_turn>\n<start_of_turn>model\n";
    return vocab.tokenize(shared_prefix + user, true);
}

struct ScenarioPlan {
    std::vector<int> task_indices;
    std::string label;
    int stagger_ms = 0;
    bool shared_system_prefix = true;
};

ScenarioPlan plan_for(char scenario) {
    ScenarioPlan p;
    p.label = "unknown";
    for (int i = 0; i < kNumAutofillTasks; i++) p.task_indices.push_back(i);

    if (scenario == 'A') {
        p.label = "A_single_group";
        p.task_indices.clear();
        for (int i = 0; i < kNumAutofillTasks; i++) {
            if (std::string(kAutofillTasks[i].group_id) == "g1") p.task_indices.push_back(i);
        }
    } else if (scenario == 'B') {
        p.label = "B_multi_group";
    } else if (scenario == 'C') {
        p.label = "C_shared_system_prefix";
        p.shared_system_prefix = true;
    } else if (scenario == 'D') {
        p.label = "D_staggered";
        p.stagger_ms = 5;
    } else if (scenario == 'E') {
        p.label = "E_memory_pressure";
    } else if (scenario == 'a' || scenario == '*') {
        p.label = "all_tasks";
    }
    return p;
}

void run_scenario(ModelRunner & runner, const Vocab & vocab, const ScenarioPlan & plan,
                  int max_new, int kv_initial, int kv_grow, std::vector<FieldResult> & results) {
    ContextParams cp = runner.cp;
    cp.kv_initial_blocks = kv_initial;
    cp.kv_grow_blocks = kv_grow;
    // Scenario E: tight initial pool to force growth across many tasks.
    if (plan.label.find("memory_pressure") != std::string::npos) {
        cp.kv_initial_blocks = std::max(8, kv_initial / 2);
        cp.kv_max_blocks = 0;
    }

    // Group title lookup
    auto title_for = [](const char * gid) -> std::string {
        for (int g = 0; g < kNumAutofillGroups; g++) {
            if (std::string(kAutofillGroups[g].id) == gid) return kAutofillGroups[g].title;
        }
        return gid;
    };

    // Per-group shared prefix (scenario C still shares the PDF instructions block).
    std::unordered_map<std::string, int> prefix_by_group;
    std::unordered_map<std::string, std::vector<int32_t>> prefix_toks_by_group;

    for (int ti : plan.task_indices) {
        const DharaAutofillTask & task = kAutofillTasks[ti];
        const std::string gid = task.group_id;
        if (prefix_by_group.count(gid)) continue;
        const std::string ptext = build_shared_prefix(title_for(gid.c_str()));
        prefix_toks_by_group[gid] = vocab.tokenize(ptext, true);
        const auto tp = clock::now();
        const int pid = runner.prefill_shared_prefix(prefix_toks_by_group[gid]);
        prefix_by_group[gid] = pid;
        const double pre_ms = ms_since(tp);
        for (int other : plan.task_indices) {
            if (std::string(kAutofillTasks[other].group_id) != gid) continue;
            // attribute once per group on first task result line
        }
        (void) pre_ms;
    }

    SchedulerLimits lim;
    lim.max_active = runner.cp.max_slots;
    lim.prefill_chunk = runner.cp.prefill_chunk_size > 0 ? runner.cp.prefill_chunk_size : 1024;
    ContinuousScheduler sched(lim);
    std::vector<int> req_ids;
    int submit_ix = 0;

    for (int ti : plan.task_indices) {
        const DharaAutofillTask & task = kAutofillTasks[ti];
        const std::string gid = task.group_id;
        ScheduledRequest req;
        req.prefix_id = prefix_by_group[gid];
        if (std::string(task.type) == "task_b_field") {
            req.prompt_tokens = vocab.tokenize(task.suffix_or_instructions, false);
        } else {
            std::string tail = task.user_blob;
            tail += "\n\n";
            tail += task.suffix_or_instructions;
            tail += "\n<end_of_turn>\n<start_of_turn>model\n";
            req.prompt_tokens = vocab.tokenize(tail, false);
        }
        req.max_new_tokens = max_new;
        req_ids.push_back(sched.submit(std::move(req), submit_ix++, plan.stagger_ms));
    }

    const auto t0 = clock::now();
    const RunUntilIdleResult idle = sched.run_until_idle(runner, vocab);
    const double wall = ms_since(t0);

    const double per_task_decode = plan.task_indices.empty() ? 0
        : idle.stats.decode_ms / (double) plan.task_indices.size();
    const double per_task_suffix = plan.task_indices.empty() ? 0
        : idle.stats.suffix_prefill_ms / (double) plan.task_indices.size();

    for (size_t j = 0; j < plan.task_indices.size(); j++) {
        const int ti = plan.task_indices[j];
        const int rid = req_ids[j];
        const DharaAutofillTask & task = kAutofillTasks[ti];
        FieldResult fr;
        fr.group_id = task.group_id;
        fr.field_id = task.field_id;
        fr.type = task.type;
        fr.prefill_ms = per_task_suffix;
        fr.decode_ms = per_task_decode;
        fr.total_ms = wall / (double) std::max(1, (int) plan.task_indices.size());
        const auto it = sched.requests().find(rid);
        if (it != sched.requests().end()) {
            const ScheduledRequest & r = it->second;
            fr.output_tokens = (int) r.out.size();
            fr.exec_ok = (r.state == SequenceState::Completed);
            if (std::string(task.type) == "task_b_field") {
                fr.parse_ok = validate_task_b_text(r.text, task.field_id);
            } else {
                fr.parse_ok = validate_catalogue_text(r.text);
            }
        }
        results.push_back(fr);
    }

    printf("\n--- Scenario %s ---\n", plan.label.c_str());
    printf("  tasks=%zu wall=%.1f ms decode=%.1f suffix=%.1f forwards=%d max_batch=%d\n",
           plan.task_indices.size(), wall, idle.stats.decode_ms, idle.stats.suffix_prefill_ms,
           idle.stats.forward_calls, idle.stats.max_decode_batch);
    print_pool_stats(runner.kv.pool);

    for (const auto & gid_kv : prefix_by_group) {
        runner.release_prefix(gid_kv.second);
    }
}

} // namespace

int run_dhara_autofill_bench(ModelRunner & runner, const Vocab & vocab,
                             const gemma3_model & model, DharaAutofillOptions opt) {
    (void) model;
    setvbuf(stdout, nullptr, _IONBF, 0);
    printf("\n========== DHARA AUTOFILL HARNESS ==========\n");
    printf("Fixture: tools/dhara_autofill/dataset_fixture.json (%d tasks, %d groups)\n",
           kNumAutofillTasks, kNumAutofillGroups);
    printf("Shared PDF context chars: %d\n\n", kSharedPdfContextLen);

    std::vector<FieldResult> all;
    auto run_one = [&](char sc) {
        ScenarioPlan plan = plan_for(sc);
        if (opt.stagger_ms > 0 && sc == 'D') plan.stagger_ms = opt.stagger_ms;
        runner.kv_clear();
        run_scenario(runner, vocab, plan, opt.max_new, opt.kv_initial, opt.kv_grow, all);
    };
    if (opt.scenario == 'a' || opt.scenario == '*') {
        for (char sc : {'A', 'B', 'C', 'D', 'E'}) run_one(sc);
    } else {
        run_one(opt.scenario);
    }

    int ok = 0, fail = 0;
    std::vector<double> latencies;
    for (const FieldResult & fr : all) {
        latencies.push_back(fr.total_ms);
        if (fr.exec_ok && fr.parse_ok) ok++;
        else fail++;
        printf("  [%s/%s] type=%s out_tok=%d exec=%s parse=%s\n",
               fr.group_id, fr.field_id, fr.type, fr.output_tokens,
               fr.exec_ok ? "ok" : "FAIL", fr.parse_ok ? "ok" : "FAIL");
    }
    std::sort(latencies.begin(), latencies.end());
    const double p50 = latencies.empty() ? 0 : latencies[latencies.size() / 2];
    const double p95 = latencies.empty() ? 0 : latencies[(size_t) (latencies.size() * 95 / 100)];
    printf("\nAggregate: fields=%zu success=%d failed=%d  p50=%.1f ms p95=%.1f ms  peak_rss=%ld KB\n",
           all.size(), ok, fail, p50, p95, rss_kb());
    printf("========== END DHARA AUTOFILL ==========\n\n");
    return fail > 0 ? 1 : 0;
}

} // namespace myllama