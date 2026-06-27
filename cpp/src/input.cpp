#include "gpulab/input.hpp"

namespace gpulab {

std::vector<float> make_input(std::size_t size, float scale, float offset)
{
    std::vector<float> values(size);
    for (std::size_t i = 0; i < size; ++i) {
        const auto pattern = static_cast<float>((i * 13U + 7U) % 1024U);
        values[i] = pattern * scale + offset;
    }
    return values;
}

}  // namespace gpulab
