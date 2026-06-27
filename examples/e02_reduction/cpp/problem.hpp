#pragma once

#include <span>

namespace gpulab::reduction {

using value_type = float;

value_type serial(std::span<const value_type> input);

value_type openmp(std::span<const value_type> input);

}  // namespace gpulab::reduction
