#include "engine/runtime/myllama_engine.h"
#include "common.h"
#include "utils/gguf.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace myllama {

MyLlamaEngine::MyLlamaEngine(EngineConfig cfg) : cfg_(std::move(cfg)) {}

MyLlamaEngine::~MyLlamaEngine() { shutdown(); }

void MyLlamaEngine::load_model() {
    if (loaded_.load()) return;
    if (cfg_.model_path.empty()) throw std::runtime_error("model_path empty");

    ModelParams mp;
    mp.path = cfg_.model_path;
    model_owner_.reset(::myllama::load_model(mp));
    gemma_ = dynamic_cast<gemma3_model *>(model_owner_.get());
    if (!gemma_) throw std::runtime_error("expected gemma3 GGUF model");

    {
        GgufFile gf(mp.path);
        vocab_.load(gf);
    }

    ContextParams cp;
    cp.n_ctx = cfg_.n_ctx;
    cp.n_threads = cfg_.n_threads;
    cp.prefill_chunk_size = cfg_.prefill_chunk;
    cp.max_slots = cfg_.max_slots;
    cp.kv_initial_blocks = cfg_.kv_initial_blocks;
    cp.kv_grow_blocks = cfg_.kv_grow_blocks;
    cp.kv_max_blocks = cfg_.kv_max_blocks;
    cp.prefix_cache = cfg_.prefix_cache;
    cp.prefix_cache_max_entries = cfg_.prefix_cache_max_entries;

    runner_ = std::make_unique<ModelRunner>();
    runner_->init(*gemma_, cp);

    PrefixCacheProfile prof;
    prof.model_path = cfg_.model_path;
    prof.vocab_fingerprint = std::to_string(vocab_.id_to_token.size()) + ":" +
                             std::to_string(vocab_.bos_id);
    prof.n_ctx = cfg_.n_ctx;
    cache_.set_profile(prof);
    cache_.set_max_entries(cfg_.prefix_cache_max_entries);
    cache_.set_enabled(cfg_.prefix_cache);

    stop_ = false;
    worker_ = std::thread([this] { worker_loop(); });
    loaded_ = true;
}

void MyLlamaEngine::shutdown() {
    if (!worker_.joinable() && !loaded_.load()) return;
    loaded_ = false;
    stop_ = true;
    cv_submit_.notify_all();
    cv_progress_.notify_all();
    if (worker_.joinable()) worker_.join();
    {
        std::lock_guard<std::mutex> lk(mu_);
        jobs_.clear();
        submit_q_.clear();
    }
    if (runner_) {
        runner_->free();
        runner_.reset();
    }
    model_owner_.reset();
    gemma_ = nullptr;
}

std::string MyLlamaEngine::messages_to_prompt(const std::vector<ChatMessage> & messages) {
    std::string user_blob;
    for (const auto & m : messages) {
        if (m.role == "system" || m.role == "user") {
            if (!user_blob.empty()) user_blob += "\n\n";
            user_blob += m.content;
        } else if (m.role == "assistant") {
            if (!user_blob.empty()) user_blob += "\n\nAssistant previously said:\n";
            user_blob += m.content;
        }
    }
    return user_blob;
}

std::string MyLlamaEngine::strip_special(std::string text) {
    const char * eot = "<end_of_turn>";
    for (;;) {
        size_t p = text.find(eot);
        if (p == std::string::npos) break;
        text.erase(p, std::strlen(eot));
    }
    while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
    return text;
}

int MyLlamaEngine::submit(const std::vector<ChatMessage> & messages,
                          const EngineSubmitOptions & opt) {
    return submit_prompt(messages_to_prompt(messages), opt);
}

int MyLlamaEngine::submit_prompt(const std::string & user_prompt,
                                const EngineSubmitOptions & opt) {
    if (!loaded_.load()) throw std::runtime_error("model not loaded");
    if (!opt.model.empty() && opt.model != cfg_.model_alias) {
        throw std::runtime_error("unknown model alias: " + opt.model);
    }
    if (user_prompt.empty()) throw std::runtime_error("empty prompt");

    auto job = std::make_shared<Job>();
    job->id = next_id_.fetch_add(1);
    job->prompt = user_prompt;
    job->max_tokens = opt.max_tokens > 0 ? opt.max_tokens : cfg_.max_new_default;
    if (job->max_tokens < 1) job->max_tokens = 1;
    if (job->max_tokens > 4096) job->max_tokens = 4096;
    job->stream = opt.stream;
    job->enqueued = Job::clock::now();
    job->status = RequestStatus::Queued;
    job->result.request_id = job->id;

    {
        std::lock_guard<std::mutex> lk(mu_);
        jobs_[job->id] = job;
        submit_q_.push_back(job->id);
    }
    total_requests_.fetch_add(1);
    cv_submit_.notify_one();
    return job->id;
}

CompletionResult MyLlamaEngine::wait(int request_id, int timeout_ms) {
    std::unique_lock<std::mutex> lk(mu_);
    auto pred = [&] {
        auto it = jobs_.find(request_id);
        if (it == jobs_.end()) return true;
        const auto st = it->second->status;
        return st == RequestStatus::Completed || st == RequestStatus::Failed ||
               st == RequestStatus::Cancelled;
    };
    if (timeout_ms < 0) {
        cv_progress_.wait(lk, pred);
    } else {
        cv_progress_.wait_for(lk, std::chrono::milliseconds(timeout_ms), pred);
    }
    auto it = jobs_.find(request_id);
    if (it == jobs_.end()) {
        CompletionResult r;
        r.request_id = request_id;
        r.ok = false;
        r.error = "unknown request_id";
        r.status = RequestStatus::Failed;
        return r;
    }
    CompletionResult out = it->second->result;
    out.status = it->second->status;
    return out;
}

std::optional<StreamChunk> MyLlamaEngine::poll_stream(int request_id, int timeout_ms) {
    std::unique_lock<std::mutex> lk(mu_);
    auto it = jobs_.find(request_id);
    if (it == jobs_.end()) return std::nullopt;
    auto & job = *it->second;
    auto take = [&]() -> std::optional<StreamChunk> {
        if (!job.stream_q.empty()) {
            StreamChunk c = std::move(job.stream_q.front());
            job.stream_q.pop_front();
            return c;
        }
        if (job.stream_closed) {
            return StreamChunk{"", true, job.result.finish_reason};
        }
        return std::nullopt;
    };
    if (auto c = take()) return c;
    if (timeout_ms > 0) {
        cv_progress_.wait_for(lk, std::chrono::milliseconds(timeout_ms), [&] {
            return !job.stream_q.empty() || job.stream_closed || stop_.load();
        });
        return take();
    }
    return std::nullopt;
}

bool MyLlamaEngine::cancel(int request_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = jobs_.find(request_id);
    if (it == jobs_.end()) return false;
    auto & job = *it->second;
    if (job.status == RequestStatus::Completed || job.status == RequestStatus::Failed ||
        job.status == RequestStatus::Cancelled) {
        return false;
    }
    job.cancel_requested = true;
    return true;
}

RequestStatus MyLlamaEngine::status(int request_id) {
    std::lock_guard<std::mutex> lk(mu_);
    auto it = jobs_.find(request_id);
    if (it == jobs_.end()) return RequestStatus::Failed;
    return it->second->status;
}

EngineMetrics MyLlamaEngine::metrics() const {
    EngineMetrics m;
    m.model_loaded = loaded_.load();
    m.model_alias = cfg_.model_alias;
    m.prefix_cache_enabled = cfg_.prefix_cache;
    m.total_requests = total_requests_.load();
    m.completed_requests = completed_requests_.load();
    m.failed_requests = failed_requests_.load();
    m.cancelled_requests = cancelled_requests_.load();
    m.peak_batch_size = peak_batch_.load();
    m.last_batch_size = last_batch_.load();
    m.prefill_ms = prefill_ms_.load();
    m.decode_ms = decode_ms_.load();

    std::lock_guard<std::mutex> lk(mu_);
    int queued = 0, active = 0;
    for (const auto & kv : jobs_) {
        const auto st = kv.second->status;
        if (st == RequestStatus::Queued) queued++;
        if (st == RequestStatus::Running || st == RequestStatus::Streaming) active++;
    }
    m.queued_requests = queued;
    m.active_requests = active;
    auto cm = cache_.metrics();
    m.prefix_hits = cm.hits;
    m.prefix_misses = cm.misses;
    m.prefix_tokens_reused = cm.tokens_prefill_avoided;
    m.prefix_publishes = cm.publishes;
    m.prefix_evictions = cm.evictions;
    if (runner_) {
        const PoolStats ps = runner_->kv.pool.stats();
        m.kv_blocks_allocated = ps.allocated_blocks;
        m.kv_blocks_free = ps.free_blocks;
        m.kv_bytes = ps.bytes_committed;
        m.kv_alloc_failures = ps.allocation_failures;
    }
    return m;
}

void MyLlamaEngine::finalize_job(Job & job, ContinuousScheduler & /*sched*/,
                                 const ScheduledRequest * r, double infer_ms, bool ok,
                                 const std::string & err) {
    job.result.request_id = job.id;
    job.result.infer_ms = infer_ms;
    job.result.queue_wait_ms = std::chrono::duration<double, std::milli>(
        Job::clock::now() - job.enqueued).count();
    if (r) {
        job.result.prompt_tokens = (int) r->full_prompt_tokens.size();
        job.result.completion_tokens = (int) r->out.size();
        job.result.cached_tokens = r->cached_prefix_tokens;
        job.result.text = strip_special(vocab_.pieces_to_text(r->text));
    }
    if (!ok) {
        job.result.ok = false;
        job.result.error = err.empty() ? "inference failed" : err;
        job.result.finish_reason = job.cancel_requested ? "cancelled" : "error";
        job.status = job.cancel_requested ? RequestStatus::Cancelled : RequestStatus::Failed;
        if (job.cancel_requested) cancelled_requests_.fetch_add(1);
        else failed_requests_.fetch_add(1);
    } else {
        job.result.ok = true;
        job.result.finish_reason = "stop";
        job.status = RequestStatus::Completed;
        completed_requests_.fetch_add(1);
    }
    if (job.stream) {
        if (!job.result.text.empty() && job.last_emitted_text.size() < job.result.text.size()) {
            StreamChunk c;
            c.text = job.result.text.substr(job.last_emitted_text.size());
            job.stream_q.push_back(c);
            job.last_emitted_text = job.result.text;
        }
        StreamChunk done;
        done.done = true;
        done.finish_reason = job.result.finish_reason;
        job.stream_q.push_back(done);
        job.stream_closed = true;
    }
}

void MyLlamaEngine::worker_loop() {
    while (!stop_.load()) {
        std::vector<std::shared_ptr<Job>> batch;
        {
            std::unique_lock<std::mutex> lk(mu_);
            cv_submit_.wait_for(lk, std::chrono::milliseconds(20), [&] {
                return stop_.load() || !submit_q_.empty();
            });
            if (stop_.load() && submit_q_.empty()) break;
            const int cap = std::max(1, cfg_.max_active);
            while (!submit_q_.empty() && (int) batch.size() < cap) {
                const int id = submit_q_.front();
                submit_q_.pop_front();
                auto it = jobs_.find(id);
                if (it == jobs_.end()) continue;
                if (it->second->cancel_requested) {
                    it->second->status = RequestStatus::Cancelled;
                    it->second->result.ok = false;
                    it->second->result.error = "cancelled";
                    it->second->result.finish_reason = "cancelled";
                    it->second->stream_closed = true;
                    cancelled_requests_.fetch_add(1);
                    continue;
                }
                it->second->status = it->second->stream ? RequestStatus::Streaming
                                                        : RequestStatus::Running;
                batch.push_back(it->second);
            }
        }
        if (batch.empty() || !runner_) continue;

        last_batch_.store((int) batch.size());
        peak_batch_.store(std::max(peak_batch_.load(), (int) batch.size()));

        const auto t0 = Job::clock::now();
        ContinuousScheduler sched(SchedulerLimits{
            cfg_.max_active,
            cfg_.prefill_chunk > 0 ? cfg_.prefill_chunk : 1024,
        });
        if (cfg_.prefix_cache) {
            cache_.set_enabled(true);
            sched.set_prefix_cache(&cache_);
        } else {
            cache_.set_enabled(false);
            sched.set_prefix_cache(nullptr);
        }
        sched.reset_stats();

        for (auto & job : batch) {
            const std::string wrapped = vocab_.wrap_user_prompt(job->prompt);
            ScheduledRequest req;
            req.prompt_tokens = vocab_.tokenize(wrapped, true);
            req.full_prompt_tokens = req.prompt_tokens;
            req.max_new_tokens = job->max_tokens;
            req.eos_id = vocab_.eos_id;
            job->scheduler_req_id = sched.submit(std::move(req));
        }

        const bool any_stream = std::any_of(
            batch.begin(), batch.end(), [](const auto & j) { return j->stream; });

        if (!any_stream) {
            const RunUntilIdleResult idle = sched.run_until_idle(*runner_, vocab_);
            prefill_ms_.store(idle.stats.suffix_prefill_ms);
            decode_ms_.store(idle.stats.decode_ms);
        } else {
            int guard = 0;
            while (!sched.all_idle() && guard++ < (1 << 24) && !stop_.load()) {
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    for (auto & job : batch) {
                        if (job->cancel_requested && job->scheduler_req_id >= 0) {
                            sched.cancel(job->scheduler_req_id);
                        }
                    }
                }
                sched.run_stream_step(*runner_, vocab_);
                {
                    std::lock_guard<std::mutex> lk(mu_);
                    for (auto & job : batch) {
                        if (!job->stream) continue;
                        auto it = sched.requests().find(job->scheduler_req_id);
                        if (it == sched.requests().end()) continue;
                        const std::string cur =
                            strip_special(vocab_.pieces_to_text(it->second.text));
                        if (cur.size() > job->last_emitted_text.size()) {
                            StreamChunk c;
                            c.text = cur.substr(job->last_emitted_text.size());
                            job->stream_q.push_back(std::move(c));
                            job->last_emitted_text = cur;
                        }
                    }
                }
                cv_progress_.notify_all();
            }
            prefill_ms_.store(sched.stats().suffix_prefill_ms);
            decode_ms_.store(sched.stats().decode_ms);
        }

        const double infer_ms =
            std::chrono::duration<double, std::milli>(Job::clock::now() - t0).count();

        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto & job : batch) {
                const ScheduledRequest * r = nullptr;
                auto it = sched.requests().find(job->scheduler_req_id);
                if (it != sched.requests().end()) r = &it->second;
                const bool cancelled =
                    job->cancel_requested ||
                    (r && r->state == SequenceState::Cancelled);
                const bool ok =
                    r && r->state == SequenceState::Completed && !cancelled;
                finalize_job(*job, sched, r, infer_ms, ok,
                             cancelled ? "cancelled"
                                       : (ok ? "" : "sequence incomplete"));
            }
        }
        cv_progress_.notify_all();
    }
}

} // namespace myllama
