#pragma once

#include <cstddef>
#include <span>

namespace gpulab::stencil_2d {

using value_type = float;

constexpr value_type center_weight = 0.5f;
constexpr value_type neighbor_weight = 0.125f;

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

}  // namespace gpulab::stencil_2d
