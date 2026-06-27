#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace gpulab::prefix_sum {

using value_type = std::int32_t;

constexpr value_type max_input_value = 4;

void serial(
    std::span<const value_type> input,
    std::span<value_type> output);

void openmp(
    std::span<const value_type> input,
    std::span<value_type> output);

}  // namespace gpulab::prefix_sum
