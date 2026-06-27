#pragma once

#include <chrono>
#include <cstddef>
#include <vector>

namespace gpulab {

using clock_type = std::chrono::steady_clock;

template <typename Func>
std::vector<double> time_repeated(Func&& func, std::size_t warmup, std::size_t repeat)
{
    for (std::size_t i = 0; i < warmup; ++i) {
        func();
    }

    std::vector<double> samples;
    samples.reserve(repeat);
    for (std::size_t i = 0; i < repeat; ++i) {
        const auto start = clock_type::now();
        func();
        const auto stop = clock_type::now();
        const auto elapsed =
            std::chrono::duration<double, std::milli>(stop - start).count();
        samples.push_back(elapsed);
    }
    return samples;
}

double median_ms(std::vector<double> samples);

}  // namespace gpulab
