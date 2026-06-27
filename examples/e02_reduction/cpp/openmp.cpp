#include "problem.hpp"

namespace gpulab::reduction {

value_type openmp(std::span<const value_type> input)
{
    value_type sum = 0.0f;
#pragma omp parallel for default(none) shared(input) reduction(+ : sum)
    for (std::size_t i = 0; i < input.size(); ++i) {
        sum += input[i];
    }
    return sum;
}

}  // namespace gpulab::reduction
