#include "problem.hpp"

namespace gpulab::matrix_transpose {

void serial(
    std::span<const value_type> input,
    std::span<value_type> output,
    std::size_t rows,
    std::size_t cols)
{
    for (std::size_t row = 0; row < rows; ++row) {
        for (std::size_t col = 0; col < cols; ++col) {
            output[col * rows + row] = input[row * cols + col];
        }
    }
}

}  // namespace gpulab::matrix_transpose
