#pragma once

#include <cstddef>
#include <span>

namespace gpulab::matrix_transpose {

using value_type = float;

void serial(
    std::span<const value_type> input,
    std::span<value_type> output,
    std::size_t rows,
    std::size_t cols);

void openmp(
    std::span<const value_type> input,
    std::span<value_type> output,
    std::size_t rows,
    std::size_t cols);

}  // namespace gpulab::matrix_transpose
