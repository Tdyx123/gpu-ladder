#pragma once

#include <cstddef>
#include <span>

namespace gpulab::stream_pipeline {

using value_type = float;

constexpr value_type alpha = 1.5f;

void serial(
    std::span<const value_type> a,
    std::span<const value_type> b,
    std::span<value_type> output);

void openmp(
    std::span<const value_type> a,
    std::span<const value_type> b,
    std::span<value_type> output);

}  // namespace gpulab::stream_pipeline
