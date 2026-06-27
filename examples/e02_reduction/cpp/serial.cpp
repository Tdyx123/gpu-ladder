#include "problem.hpp"

namespace gpulab::reduction {

value_type serial(std::span<const value_type> input)
{
    value_type sum = 0.0f;
    for (const value_type value : input) {
        sum += value;
    }
    return sum;
}

}  // namespace gpulab::reduction
