#pragma once

#include <ggml.h>
#include <gguf.h>

#include <cstdint>
#include <string>
#include <vector>

namespace myllama {

struct GgufFile {
    gguf_context * gguf = nullptr;
    ggml_context * meta = nullptr;
    std::string    path;
    size_t         data_offset = 0;

    explicit GgufFile(const std::string & fname);
    ~GgufFile();
    GgufFile(const GgufFile &) = delete;
    GgufFile & operator=(const GgufFile &) = delete;

    bool        has(const std::string & key) const;
    std::string str(const std::string & key) const;
    uint32_t    u32(const std::string & key) const;
    int32_t     i32(const std::string & key) const;
    float       f32(const std::string & key) const;
    float       f32_or(const std::string & key, float dflt) const;
    bool        val_bool_or(const std::string & key, bool dflt) const;

    std::vector<std::string> arr_strs(const std::string & key) const;
    std::vector<int32_t>     arr_i32(const std::string & key) const;
    std::vector<float>       arr_f32(const std::string & key) const;

    ggml_tensor * tensor(const std::string & name) const;
    size_t        tensor_file_offset(const std::string & name) const;
};

} // namespace myllama