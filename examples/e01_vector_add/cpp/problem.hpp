#pragma once

#include <span>

namespace gpulab::vector_add {

using value_type = float;

void serial(
    std::span<const value_type> a,
    std::span<const value_type> b,
    std::span<value_type> output);

void openmp(
    std::span<const value_type> a,
    std::span<const value_type> b,
    std::span<value_type> output);

}  // namespace gpulab::vector_add
