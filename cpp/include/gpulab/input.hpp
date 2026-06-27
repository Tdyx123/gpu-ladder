#pragma once

#include <cstddef>
#include <vector>

namespace gpulab {

std::vector<float> make_input(std::size_t size, float scale, float offset);

}  // namespace gpulab
