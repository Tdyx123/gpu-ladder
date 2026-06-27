#include "problem.hpp"

namespace gpulab::prefix_sum {

void serial(
    std::span<const value_type> input,
    std::span<value_type> output)
{
    value_type running_sum = 0;
    for (std::size_t i = 0; i < input.size(); ++i) {
        running_sum += input[i];
        output[i] = running_sum;
    }
}

}  // namespace gpulab::prefix_sum
