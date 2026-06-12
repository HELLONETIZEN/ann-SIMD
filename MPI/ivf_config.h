#pragma once

#include <cstddef>
#include <cstdlib>

inline int ivf_env_int_or_default(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    const int parsed = std::atoi(value);
    return parsed > 0 ? parsed : fallback;
}

inline int ivf_env_threads_or_default(const char* name, int fallback) {
    return ivf_env_int_or_default(name, fallback);
}

inline size_t ivf_env_size_or_default(const char* name, size_t fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    char* end = nullptr;
    const unsigned long long parsed = std::strtoull(value, &end, 10);
    if (end == value) return fallback;
    return static_cast<size_t>(parsed);
}

inline size_t ivf_env_positive_size_or_default(const char* name,
                                               size_t fallback) {
    const size_t parsed = ivf_env_size_or_default(name, fallback);
    return parsed > 0 ? parsed : fallback;
}

inline bool ivf_env_bool_or_default(const char* name, bool fallback) {
    const char* value = std::getenv(name);
    if (value == nullptr || value[0] == '\0') return fallback;
    if (value[0] == '0') return false;
    if (value[0] == 'f' || value[0] == 'F') return false;
    if (value[0] == 'n' || value[0] == 'N') return false;
    return true;
}
