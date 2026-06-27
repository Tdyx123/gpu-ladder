#include "problem.hpp"

namespace gpulab::stencil_2d {

void openmp(
    std::span<const value_type> input,
    std::span<value_type> output,
    std::size_t rows,
    std::size_t cols)
{
#pragma omp parallel for default(none) shared(input, output, rows, cols)
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            const auto index = row * cols + col;
            if (row == 0 || col == 0 || row + 1 == rows || col + 1 == cols) {
                output[index] = input[index];
                continue;
            }

            output[index] =
                center_weight * input[index] +
                neighbor_weight *
                    (input[index - cols] + input[index + cols] +
                     input[index - 1] + input[index + 1]);
        }
    }
}

}  // namespace gpulab::stencil_2d
