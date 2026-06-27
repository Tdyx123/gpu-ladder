#include "problem.hpp"

#include <algorithm>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace gpulab::prefix_sum {

void openmp(
    std::span<const value_type> input,
    std::span<value_type> output)
{
    const auto size = input.size();
    if (size == 0) {
        return;
    }

#ifdef _OPENMP
    std::vector<value_type> chunk_offsets;

#pragma omp parallel
    {
        const auto thread_id = omp_get_thread_num();
        const auto thread_count = omp_get_num_threads();
        const auto chunk_size =
            (size + static_cast<std::size_t>(thread_count) - 1) /
            static_cast<std::size_t>(thread_count);
        const auto begin = std::min(
            static_cast<std::size_t>(thread_id) * chunk_size,
            size);
        const auto end = std::min(begin + chunk_size, size);

#pragma omp single
        {
            chunk_offsets.assign(static_cast<std::size_t>(thread_count), 0);
        }

        value_type running_sum = 0;
        for (auto i = begin; i < end; ++i) {
            running_sum += input[i];
            output[i] = running_sum;
        }
        chunk_offsets[static_cast<std::size_t>(thread_id)] = running_sum;

#pragma omp barrier

#pragma omp single
        {
            value_type offset = 0;
            for (auto& total : chunk_offsets) {
                const auto chunk_total = total;
                total = offset;
                offset += chunk_total;
            }
        }

        const auto offset = chunk_offsets[static_cast<std::size_t>(thread_id)];
        if (offset != 0) {
            for (auto i = begin; i < end; ++i) {
                output[i] += offset;
            }
        }
    }
#else
    serial(input, output);
#endif
}

}  // namespace gpulab::prefix_sum
