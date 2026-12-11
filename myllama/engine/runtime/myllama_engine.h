#pragma once

#include "config.h"
#include "engine/model_runner.h"
#include "engine/services/prefix_cache/reusable_prefix_cache.h"
#include "engine/services/scheduler/continuous_scheduler.h"
#include "models/gemma3.h"
#include "models/model.h"
#include "tokenizer/vocab.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace myllama {

struct EngineConfig {
    std::string model_path = "models/gemma-3-1b-it-Q4_K_M.gguf";
    std::string model_alias = "gemma3:1b";
    int n_ctx = 4096;
    int n_threads = 8;
    int prefill_chunk = 1024;
    int max_slots = 16;
    int max_active = 8;
    int kv_initial_blocks = 0;
    int kv_grow_blocks = 32;
    int kv_max_blocks = 0;
    bool prefix_cache = false;
    int prefix_cache_max_entries = 64;
    int max_new_default = 400;
};

struct ChatMessage {
    std::string role;
    std::string content;
};

struct EngineSubmitOptions {
    std::string model; // must match alias if non-empty
    int max_tokens = 0; // 0 → default
    float temperature = 0.0f;
    float top_p = 1.0f;
    std::vector<std::string> stop;
    bool stream = false;
};

enum class RequestStatus {
    Queued,
    Running,
    Streaming,
    Completed,
    Failed,
    Cancelled,
};

struct StreamChunk {
    std::string text;
    bool done = false;
    std::string finish_reason; // stop | length | error | cancelled
};

struct CompletionResult {
    int request_id = -1;
    bool ok = false;
    std::string text;
    std::string error;
    std::string finish_reason = "stop";
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int cached_tokens = 0;
    double queue_wait_ms = 0;
    double infer_ms = 0;
    RequestStatus status = RequestStatus::Failed;
};

struct EngineMetrics {
    int total_requests = 0;
    int active_requests = 0;
    int queued_requests = 0;
    int completed_requests = 0;
    int failed_requests = 0;
    int cancelled_requests = 0;
    int peak_batch_size = 0;
    int last_batch_size = 0;
    int prefix_hits = 0;
    int prefix_misses = 0;
    int prefix_tokens_reused = 0;
    int prefix_publishes = 0;
    int prefix_evictions = 0;
    double prefill_ms = 0;
    double decode_ms = 0;
    int kv_blocks_allocated = 0;
    int kv_blocks_free = 0;
    size_t kv_bytes = 0;
    int kv_alloc_failures = 0;
    bool model_loaded = false;
    bool prefix_cache_enabled = false;
    std::string model_alias;
};

// Single shared engine: owns model + dedicated scheduler worker thread.
class MyLlamaEngine {
public:
    explicit MyLlamaEngine(EngineConfig cfg = {});
    ~MyLlamaEngine();

    MyLlamaEngine(const MyLlamaEngine &) = delete;
    MyLlamaEngine & operator=(const MyLlamaEngine &) = delete;

    void load_model();
    bool is_loaded() const { return loaded_.load(); }
    std::string model_alias() const { return cfg_.model_alias; }

    int submit(const std::vector<ChatMessage> & messages, const EngineSubmitOptions & opt);
    int submit_prompt(const std::string & user_prompt, const EngineSubmitOptions & opt);

    CompletionResult wait(int request_id, int timeout_ms = -1);
    std::optional<StreamChunk> poll_stream(int request_id, int timeout_ms = 0);
    bool cancel(int request_id);
    RequestStatus status(int request_id);

    EngineMetrics metrics() const;
    void shutdown();

private:
    struct Job {
        int id = 0;
        std::string prompt;
        int max_tokens = 64;
        bool stream = false;
        bool cancel_requested = false;
        RequestStatus status = RequestStatus::Queued;
        CompletionResult result;
        std::deque<StreamChunk> stream_q;
        bool stream_closed = false;
        using clock = std::chrono::steady_clock;
        clock::time_point enqueued{};
        int scheduler_req_id = -1;
        std::string last_emitted_text;
    };

    EngineConfig cfg_;
    std::unique_ptr<Model> model_owner_;
    gemma3_model * gemma_ = nullptr;
    Vocab vocab_;
    std::unique_ptr<ModelRunner> runner_;
    ReusablePrefixCache cache_{64};

    mutable std::mutex mu_;
    std::condition_variable cv_submit_;
    std::condition_variable cv_progress_;
    std::deque<int> submit_q_;
    std::unordered_map<int, std::shared_ptr<Job>> jobs_;
    std::atomic<int> next_id_{1};
    std::atomic<bool> loaded_{false};
    std::atomic<bool> stop_{false};
    std::thread worker_;

    // Metrics (updated under mu_ or atomics)
    std::atomic<int> total_requests_{0};
    std::atomic<int> completed_requests_{0};
    std::atomic<int> failed_requests_{0};
    std::atomic<int> cancelled_requests_{0};
    std::atomic<int> peak_batch_{0};
    std::atomic<int> last_batch_{0};
    std::atomic<double> prefill_ms_{0};
    std::atomic<double> decode_ms_{0};

    void worker_loop();
    static std::string messages_to_prompt(const std::vector<ChatMessage> & messages);
    static std::string strip_special(std::string text);
    void finalize_job(Job & job, ContinuousScheduler & sched, const ScheduledRequest * r,
                      double infer_ms, bool ok, const std::string & err);
};

} // namespace myllama
