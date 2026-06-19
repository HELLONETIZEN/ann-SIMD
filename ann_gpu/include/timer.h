#pragma once

#include <chrono>

namespace ann {

class WallTimer {
public:
    WallTimer() : start_(Clock::now()) {}

    void reset() {
        start_ = Clock::now();
    }

    double elapsed_ms() const {
        const auto end = Clock::now();
        return std::chrono::duration<double, std::milli>(end - start_).count();
    }

private:
    using Clock = std::chrono::high_resolution_clock;
    Clock::time_point start_;
};

}  // namespace ann
