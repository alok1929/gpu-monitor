#include "server/openai_server.h"
#include "engine/services/scheduler/continuous_scheduler.h"
#include "common.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <memory>
#include <mutex>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace myllama {
namespace {

struct Job {
    int id = 0;
    std::string prompt;
    int max_tokens = 400;
    float temperature = 0.0f;
    std::string result_text;
    bool done = false;
    bool ok = true;
    std::string error;
    double queue_wait_ms = 0;
    double infer_ms = 0;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int cached_tokens = 0;
    using clock = std::chrono::steady_clock;
    clock::time_point enqueued{};
};

struct ServerState {
    ModelRunner * runner = nullptr;
    const Vocab * vocab = nullptr;
    OpenAiServerConfig cfg;
    ReusablePrefixCache cache{64};
    ContinuousScheduler sched;
    std::mutex mu;
    std::condition_variable cv_jobs;
    std::condition_variable cv_done;
    std::queue<std::shared_ptr<Job>> pending;
    std::atomic<bool> stop{false};
    std::atomic<int> next_job_id{1};
    std::atomic<int> active_forwards_peak{0};
    std::atomic<int> total_completions{0};
    PrefixCacheMetrics last_cache{};
};

static std::string json_escape(const std::string & s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
        case '"':  o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                char buf[8];
                snprintf(buf, sizeof(buf), "\\u%04x", c);
                o += buf;
            } else {
                o.push_back((char) c);
            }
        }
    }
    return o;
}

static bool extract_json_string_field(const std::string & body, const char * key, std::string & out) {
    // Minimal extractor: "key" ... "value" (handles escaped quotes loosely).
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = body.find(needle);
    if (p == std::string::npos) return false;
    p = body.find(':', p + needle.size());
    if (p == std::string::npos) return false;
    p = body.find('"', p + 1);
    if (p == std::string::npos) return false;
    ++p;
    std::string val;
    while (p < body.size()) {
        char c = body[p++];
        if (c == '\\' && p < body.size()) {
            char e = body[p++];
            if (e == 'n') val.push_back('\n');
            else if (e == 'r') val.push_back('\r');
            else if (e == 't') val.push_back('\t');
            else val.push_back(e);
            continue;
        }
        if (c == '"') break;
        val.push_back(c);
    }
    out = std::move(val);
    return true;
}

static int extract_json_int_field(const std::string & body, const char * key, int fallback) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = body.find(needle);
    if (p == std::string::npos) return fallback;
    p = body.find(':', p + needle.size());
    if (p == std::string::npos) return fallback;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    return std::atoi(body.c_str() + p);
}

static float extract_json_float_field(const std::string & body, const char * key, float fallback) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = body.find(needle);
    if (p == std::string::npos) return fallback;
    p = body.find(':', p + needle.size());
    if (p == std::string::npos) return fallback;
    ++p;
    while (p < body.size() && (body[p] == ' ' || body[p] == '\t')) ++p;
    return (float) std::atof(body.c_str() + p);
}

// Prefer last user message content in messages[]; else top-level "prompt".
static bool extract_prompt(const std::string & body, std::string & prompt) {
    size_t messages = body.find("\"messages\"");
    if (messages != std::string::npos) {
        // Find last "content" after messages.
        size_t last = std::string::npos;
        size_t search = messages;
        while (true) {
            size_t c = body.find("\"content\"", search);
            if (c == std::string::npos) break;
            last = c;
            search = c + 9;
        }
        if (last != std::string::npos) {
            std::string tmp;
            // Reuse extractor from a suffix starting at last content key.
            if (extract_json_string_field(body.substr(last), "content", tmp) && !tmp.empty()) {
                prompt = tmp;
                return true;
            }
        }
    }
    return extract_json_string_field(body, "prompt", prompt) && !prompt.empty();
}

static std::string http_response(int code, const char * status, const std::string & body,
                                 const char * content_type = "application/json") {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << ' ' << status << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n"
        << "Access-Control-Allow-Origin: *\r\n"
        << "\r\n"
        << body;
    return oss.str();
}

static void send_all(int fd, const std::string & data) {
    size_t off = 0;
    while (off < data.size()) {
        ssize_t n = ::send(fd, data.data() + off, data.size() - off, 0);
        if (n <= 0) break;
        off += (size_t) n;
    }
}

static std::string read_http_request(int fd) {
    std::string buf;
    char tmp[4096];
    size_t header_end = std::string::npos;
    int content_length = -1;
    while (true) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        if (n <= 0) break;
        buf.append(tmp, tmp + n);
        if (header_end == std::string::npos) {
            header_end = buf.find("\r\n\r\n");
            if (header_end != std::string::npos) {
                size_t cl = buf.find("Content-Length:");
                if (cl == std::string::npos) cl = buf.find("content-length:");
                if (cl != std::string::npos && cl < header_end) {
                    content_length = std::atoi(buf.c_str() + cl + 15);
                } else {
                    content_length = 0;
                }
            }
        }
        if (header_end != std::string::npos && content_length >= 0) {
            const size_t body_start = header_end + 4;
            if (buf.size() >= body_start + (size_t) content_length) break;
        }
        if (buf.size() > 16 * 1024 * 1024) break;
    }
    return buf;
}

static void worker_loop(ServerState * st) {
    while (!st->stop.load()) {
        std::vector<std::shared_ptr<Job>> batch;
        {
            std::unique_lock<std::mutex> lk(st->mu);
            st->cv_jobs.wait_for(lk, std::chrono::milliseconds(50), [&] {
                return st->stop.load() || !st->pending.empty();
            });
            if (st->stop.load() && st->pending.empty()) break;
            while (!st->pending.empty() && (int) batch.size() < st->cfg.max_active) {
                batch.push_back(st->pending.front());
                st->pending.pop();
            }
        }
        if (batch.empty()) continue;

        st->active_forwards_peak = std::max(
            st->active_forwards_peak.load(), (int) batch.size());

        const auto t0 = Job::clock::now();
        {
            std::lock_guard<std::mutex> lk(st->mu);
            st->sched = ContinuousScheduler(SchedulerLimits{
                st->cfg.max_active,
                st->cfg.prefill_chunk > 0 ? st->cfg.prefill_chunk : 1024,
            });
            if (st->cfg.prefix_cache) {
                st->cache.set_enabled(true);
                st->sched.set_prefix_cache(&st->cache);
            } else {
                st->cache.set_enabled(false);
                st->sched.set_prefix_cache(nullptr);
            }
            st->sched.reset_stats();

            for (auto & job : batch) {
                job->queue_wait_ms = std::chrono::duration<double, std::milli>(
                    Job::clock::now() - job->enqueued).count();
                const std::string wrapped = st->vocab->wrap_user_prompt(job->prompt);
                ScheduledRequest req;
                req.prompt_tokens = st->vocab->tokenize(wrapped, true);
                req.full_prompt_tokens = req.prompt_tokens;
                req.max_new_tokens = job->max_tokens;
                req.eos_id = st->vocab->eos_id;
                job->prompt_tokens = (int) req.prompt_tokens.size();
                st->sched.submit(std::move(req));
            }
            st->sched.run_until_idle(*st->runner, *st->vocab);
            st->last_cache = st->cache.metrics();

            std::vector<std::pair<int, const ScheduledRequest *>> ordered;
            for (const auto & kv : st->sched.requests()) {
                ordered.push_back({kv.first, &kv.second});
            }
            std::sort(ordered.begin(), ordered.end(),
                      [](const auto & a, const auto & b) { return a.first < b.first; });
            for (size_t i = 0; i < batch.size() && i < ordered.size(); i++) {
                auto & job = batch[i];
                const ScheduledRequest & r = *ordered[i].second;
                std::string text = st->vocab->pieces_to_text(r.text);
                // Strip chat-template end markers that Gemma may emit.
                const char * eot = "<end_of_turn>";
                for (;;) {
                    size_t p = text.find(eot);
                    if (p == std::string::npos) break;
                    text.erase(p, std::strlen(eot));
                }
                while (!text.empty() && (text.back() == '\n' || text.back() == ' ')) text.pop_back();
                job->result_text = std::move(text);
                job->completion_tokens = (int) r.out.size();
                job->cached_tokens = r.cached_prefix_tokens;
                job->ok = (r.state == SequenceState::Completed);
                if (!job->ok) job->error = "sequence did not complete";
                job->infer_ms = std::chrono::duration<double, std::milli>(
                    Job::clock::now() - t0).count();
                job->done = true;
            }
            st->total_completions += (int) batch.size();
        }
        st->cv_done.notify_all();
    }
}

static std::string handle_chat_completions(ServerState * st, const std::string & body) {
    std::string prompt;
    if (!extract_prompt(body, prompt)) {
        return http_response(400, "Bad Request",
                             "{\"error\":{\"message\":\"missing messages/content or prompt\"}}");
    }
    int max_tokens = extract_json_int_field(body, "max_tokens", st->cfg.max_new_default);
    if (max_tokens < 1) max_tokens = st->cfg.max_new_default;
    if (max_tokens > 4096) max_tokens = 4096;
    (void) extract_json_float_field(body, "temperature", 0.0f); // greedy path for now

    auto job = std::make_shared<Job>();
    job->id = st->next_job_id.fetch_add(1);
    job->prompt = std::move(prompt);
    job->max_tokens = max_tokens;
    job->enqueued = Job::clock::now();

    {
        std::lock_guard<std::mutex> lk(st->mu);
        st->pending.push(job);
    }
    st->cv_jobs.notify_one();

    {
        std::unique_lock<std::mutex> lk(st->mu);
        st->cv_done.wait(lk, [&] { return job->done || st->stop.load(); });
    }

    if (!job->ok) {
        return http_response(500, "Internal Server Error",
                             std::string("{\"error\":{\"message\":\"") +
                                 json_escape(job->error) + "\"}}");
    }

    const std::string model = st->cfg.model_alias;
    std::ostringstream oss;
    oss << "{"
        << "\"id\":\"chatcmpl-myllama-" << job->id << "\","
        << "\"object\":\"chat.completion\","
        << "\"created\":" << (long) time(nullptr) << ","
        << "\"model\":\"" << json_escape(model) << "\","
        << "\"choices\":[{"
        << "\"index\":0,"
        << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(job->result_text) << "\"},"
        << "\"finish_reason\":\"stop\""
        << "}],"
        << "\"usage\":{"
        << "\"prompt_tokens\":" << job->prompt_tokens << ","
        << "\"completion_tokens\":" << job->completion_tokens << ","
        << "\"total_tokens\":" << (job->prompt_tokens + job->completion_tokens) << ","
        << "\"cached_tokens\":" << job->cached_tokens
        << "},"
        << "\"myllama\":{"
        << "\"queue_wait_ms\":" << job->queue_wait_ms << ","
        << "\"infer_ms\":" << job->infer_ms << ","
        << "\"batch_peak\":" << st->active_forwards_peak.load()
        << "}"
        << "}";
    return http_response(200, "OK", oss.str());
}

static std::string handle_models(ServerState * st) {
    std::ostringstream oss;
    oss << "{\"object\":\"list\",\"data\":[{"
        << "\"id\":\"" << json_escape(st->cfg.model_alias) << "\","
        << "\"object\":\"model\",\"owned_by\":\"myllama\""
        << "}]}";
    return http_response(200, "OK", oss.str());
}

static std::string handle_metrics(ServerState * st) {
    PrefixCacheMetrics m;
    {
        std::lock_guard<std::mutex> lk(st->mu);
        m = st->last_cache;
        if (st->cfg.prefix_cache) m = st->cache.metrics();
    }
    std::ostringstream oss;
    oss << "{"
        << "\"completions\":" << st->total_completions.load() << ","
        << "\"batch_peak\":" << st->active_forwards_peak.load() << ","
        << "\"prefix_cache\":{"
        << "\"enabled\":" << (st->cfg.prefix_cache ? "true" : "false") << ","
        << "\"hits\":" << m.hits << ","
        << "\"misses\":" << m.misses << ","
        << "\"partial_hits\":" << m.partial_hits << ","
        << "\"publishes\":" << m.publishes << ","
        << "\"evictions\":" << m.evictions << ","
        << "\"tokens_prefill_avoided\":" << m.tokens_prefill_avoided << ","
        << "\"entries\":" << m.entries
        << "}}";
    return http_response(200, "OK", oss.str());
}

static void client_thread(ServerState * st, int fd) {
    const std::string raw = read_http_request(fd);
    if (raw.empty()) {
        ::close(fd);
        return;
    }
    const size_t line_end = raw.find("\r\n");
    const std::string req_line = line_end == std::string::npos ? raw : raw.substr(0, line_end);
    const size_t body_pos = raw.find("\r\n\r\n");
    const std::string body = body_pos == std::string::npos ? "" : raw.substr(body_pos + 4);

    std::string resp;
    if (req_line.find("OPTIONS ") == 0) {
        resp = http_response(204, "No Content", "");
    } else if (req_line.find("GET /health") == 0 || req_line.find("GET /v1/health") == 0) {
        resp = http_response(200, "OK", "{\"status\":\"ok\"}");
    } else if (req_line.find("GET /metrics") == 0 || req_line.find("GET /v1/metrics") == 0) {
        resp = handle_metrics(st);
    } else if (req_line.find("GET /v1/models") == 0) {
        resp = handle_models(st);
    } else if (req_line.find("POST /v1/chat/completions") == 0 ||
               req_line.find("POST /chat/completions") == 0) {
        resp = handle_chat_completions(st, body);
    } else {
        resp = http_response(404, "Not Found", "{\"error\":{\"message\":\"not found\"}}");
    }
    send_all(fd, resp);
    ::close(fd);
}

} // namespace

int run_openai_server(ModelRunner & runner, const Vocab & vocab, const gemma3_model & model,
                      const OpenAiServerConfig & cfg) {
    (void) model;
    ServerState st;
    st.runner = &runner;
    st.vocab = &vocab;
    st.cfg = cfg;
    st.sched = ContinuousScheduler(SchedulerLimits{cfg.max_active, cfg.prefill_chunk});

    PrefixCacheProfile prof;
    prof.model_path = cfg.model_alias;
    prof.vocab_fingerprint = std::to_string(vocab.id_to_token.size()) + ":" +
                             std::to_string(vocab.bos_id);
    prof.n_ctx = runner.cp.n_ctx;
    st.cache.set_profile(prof);
    st.cache.set_max_entries(cfg.prefix_cache_max_entries);
    st.cache.set_enabled(cfg.prefix_cache);

    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        perror("socket");
        return 1;
    }
    int yes = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t) cfg.port);
    if (::inet_pton(AF_INET, cfg.host.c_str(), &addr.sin_addr) != 1) {
        fprintf(stderr, "bad host %s\n", cfg.host.c_str());
        ::close(fd);
        return 1;
    }
    if (::bind(fd, (sockaddr *) &addr, sizeof(addr)) < 0) {
        perror("bind");
        ::close(fd);
        return 1;
    }
    if (::listen(fd, 64) < 0) {
        perror("listen");
        ::close(fd);
        return 1;
    }

    printf("myllama OpenAI server listening on http://%s:%d\n", cfg.host.c_str(), cfg.port);
    printf("  model alias: %s\n", cfg.model_alias.c_str());
    printf("  prefix_cache: %s  max_active: %d  chunk: %d\n",
           cfg.prefix_cache ? "on" : "off", cfg.max_active, cfg.prefill_chunk);
    printf("  endpoints: POST /v1/chat/completions  GET /v1/models  GET /health  GET /metrics\n");
    fflush(stdout);

    std::thread worker(worker_loop, &st);

    while (!st.stop.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        int cfd = ::accept(fd, (sockaddr *) &cli, &clen);
        if (cfd < 0) continue;
        std::thread(client_thread, &st, cfd).detach();
    }

    st.stop = true;
    st.cv_jobs.notify_all();
    st.cv_done.notify_all();
    worker.join();
    ::close(fd);
    return 0;
}

} // namespace myllama
