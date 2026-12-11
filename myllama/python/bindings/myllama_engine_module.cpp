#include "engine/runtime/myllama_engine.h"

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace myllama;

PYBIND11_MODULE(myllama_engine, m) {
    m.doc() = "myllama C++ inference engine (ContinuousScheduler + PagedKvPool)";

    py::enum_<RequestStatus>(m, "RequestStatus")
        .value("Queued", RequestStatus::Queued)
        .value("Running", RequestStatus::Running)
        .value("Streaming", RequestStatus::Streaming)
        .value("Completed", RequestStatus::Completed)
        .value("Failed", RequestStatus::Failed)
        .value("Cancelled", RequestStatus::Cancelled);

    py::class_<EngineConfig>(m, "EngineConfig")
        .def(py::init<>())
        .def_readwrite("model_path", &EngineConfig::model_path)
        .def_readwrite("model_alias", &EngineConfig::model_alias)
        .def_readwrite("n_ctx", &EngineConfig::n_ctx)
        .def_readwrite("n_threads", &EngineConfig::n_threads)
        .def_readwrite("prefill_chunk", &EngineConfig::prefill_chunk)
        .def_readwrite("max_slots", &EngineConfig::max_slots)
        .def_readwrite("max_active", &EngineConfig::max_active)
        .def_readwrite("kv_initial_blocks", &EngineConfig::kv_initial_blocks)
        .def_readwrite("kv_grow_blocks", &EngineConfig::kv_grow_blocks)
        .def_readwrite("kv_max_blocks", &EngineConfig::kv_max_blocks)
        .def_readwrite("prefix_cache", &EngineConfig::prefix_cache)
        .def_readwrite("prefix_cache_max_entries", &EngineConfig::prefix_cache_max_entries)
        .def_readwrite("max_new_default", &EngineConfig::max_new_default);

    py::class_<ChatMessage>(m, "ChatMessage")
        .def(py::init<>())
        .def(py::init([](const std::string & role, const std::string & content) {
            ChatMessage m;
            m.role = role;
            m.content = content;
            return m;
        }), py::arg("role"), py::arg("content"))
        .def_readwrite("role", &ChatMessage::role)
        .def_readwrite("content", &ChatMessage::content);

    py::class_<EngineSubmitOptions>(m, "EngineSubmitOptions")
        .def(py::init<>())
        .def_readwrite("model", &EngineSubmitOptions::model)
        .def_readwrite("max_tokens", &EngineSubmitOptions::max_tokens)
        .def_readwrite("temperature", &EngineSubmitOptions::temperature)
        .def_readwrite("top_p", &EngineSubmitOptions::top_p)
        .def_readwrite("stop", &EngineSubmitOptions::stop)
        .def_readwrite("stream", &EngineSubmitOptions::stream);

    py::class_<StreamChunk>(m, "StreamChunk")
        .def_readonly("text", &StreamChunk::text)
        .def_readonly("done", &StreamChunk::done)
        .def_readonly("finish_reason", &StreamChunk::finish_reason);

    py::class_<CompletionResult>(m, "CompletionResult")
        .def_readonly("request_id", &CompletionResult::request_id)
        .def_readonly("ok", &CompletionResult::ok)
        .def_readonly("text", &CompletionResult::text)
        .def_readonly("error", &CompletionResult::error)
        .def_readonly("finish_reason", &CompletionResult::finish_reason)
        .def_readonly("prompt_tokens", &CompletionResult::prompt_tokens)
        .def_readonly("completion_tokens", &CompletionResult::completion_tokens)
        .def_readonly("cached_tokens", &CompletionResult::cached_tokens)
        .def_readonly("queue_wait_ms", &CompletionResult::queue_wait_ms)
        .def_readonly("infer_ms", &CompletionResult::infer_ms)
        .def_readonly("status", &CompletionResult::status);

    py::class_<EngineMetrics>(m, "EngineMetrics")
        .def_readonly("total_requests", &EngineMetrics::total_requests)
        .def_readonly("active_requests", &EngineMetrics::active_requests)
        .def_readonly("queued_requests", &EngineMetrics::queued_requests)
        .def_readonly("completed_requests", &EngineMetrics::completed_requests)
        .def_readonly("failed_requests", &EngineMetrics::failed_requests)
        .def_readonly("cancelled_requests", &EngineMetrics::cancelled_requests)
        .def_readonly("peak_batch_size", &EngineMetrics::peak_batch_size)
        .def_readonly("last_batch_size", &EngineMetrics::last_batch_size)
        .def_readonly("prefix_hits", &EngineMetrics::prefix_hits)
        .def_readonly("prefix_misses", &EngineMetrics::prefix_misses)
        .def_readonly("prefix_tokens_reused", &EngineMetrics::prefix_tokens_reused)
        .def_readonly("prefix_publishes", &EngineMetrics::prefix_publishes)
        .def_readonly("prefix_evictions", &EngineMetrics::prefix_evictions)
        .def_readonly("prefill_ms", &EngineMetrics::prefill_ms)
        .def_readonly("decode_ms", &EngineMetrics::decode_ms)
        .def_readonly("kv_blocks_allocated", &EngineMetrics::kv_blocks_allocated)
        .def_readonly("kv_blocks_free", &EngineMetrics::kv_blocks_free)
        .def_readonly("kv_bytes", &EngineMetrics::kv_bytes)
        .def_readonly("kv_alloc_failures", &EngineMetrics::kv_alloc_failures)
        .def_readonly("model_loaded", &EngineMetrics::model_loaded)
        .def_readonly("prefix_cache_enabled", &EngineMetrics::prefix_cache_enabled)
        .def_readonly("model_alias", &EngineMetrics::model_alias);

    py::class_<MyLlamaEngine>(m, "MyLlamaEngine")
        .def(py::init<EngineConfig>(), py::arg("config") = EngineConfig{})
        .def("load_model", &MyLlamaEngine::load_model,
             py::call_guard<py::gil_scoped_release>())
        .def("is_loaded", &MyLlamaEngine::is_loaded)
        .def("model_alias", &MyLlamaEngine::model_alias)
        .def(
            "submit",
            [](MyLlamaEngine & eng, const std::vector<ChatMessage> & messages,
               const EngineSubmitOptions & opt) {
                return eng.submit(messages, opt);
            },
            py::arg("messages"), py::arg("options") = EngineSubmitOptions{},
            py::call_guard<py::gil_scoped_release>())
        .def(
            "submit_prompt",
            [](MyLlamaEngine & eng, const std::string & prompt,
               const EngineSubmitOptions & opt) {
                return eng.submit_prompt(prompt, opt);
            },
            py::arg("prompt"), py::arg("options") = EngineSubmitOptions{},
            py::call_guard<py::gil_scoped_release>())
        .def(
            "wait",
            [](MyLlamaEngine & eng, int request_id, int timeout_ms) {
                return eng.wait(request_id, timeout_ms);
            },
            py::arg("request_id"), py::arg("timeout_ms") = -1,
            py::call_guard<py::gil_scoped_release>())
        .def(
            "poll_stream",
            [](MyLlamaEngine & eng, int request_id, int timeout_ms)
                -> py::object {
                auto c = eng.poll_stream(request_id, timeout_ms);
                if (!c) return py::none();
                return py::cast(*c);
            },
            py::arg("request_id"), py::arg("timeout_ms") = 0,
            py::call_guard<py::gil_scoped_release>())
        .def("cancel", &MyLlamaEngine::cancel, py::arg("request_id"),
             py::call_guard<py::gil_scoped_release>())
        .def("status", &MyLlamaEngine::status, py::arg("request_id"),
             py::call_guard<py::gil_scoped_release>())
        .def("metrics", &MyLlamaEngine::metrics,
             py::call_guard<py::gil_scoped_release>())
        .def("shutdown", &MyLlamaEngine::shutdown,
             py::call_guard<py::gil_scoped_release>());
}
