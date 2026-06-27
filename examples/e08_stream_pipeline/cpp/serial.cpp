#include "problem.hpp"

namespace gpulab::stream_pipeline {

void serial(
    std::span<const value_type> a,
    std::span<const value_type> b,
    std::span<value_type> output)
{
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] = alpha * a[i] + b[i];
    }
}

}  // namespace gpulab::stream_pipeline
