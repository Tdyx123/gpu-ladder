#include "problem.hpp"

namespace gpulab::vector_add {

void openmp(
    std::span<const value_type> a,
    std::span<const value_type> b,
    std::span<value_type> output)
{
#pragma omp parallel for default(none) shared(a, b, output)
    for (std::size_t i = 0; i < output.size(); ++i) {
        output[i] = a[i] + b[i];
    }
}

}  // namespace gpulab::vector_add
