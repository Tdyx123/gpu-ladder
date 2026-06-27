#include "gpulab/benchmark.hpp"

#include <algorithm>

namespace gpulab {

double median_ms(std::vector<double> samples)
{
    if (samples.empty()) {
        return 0.0;
    }
    std::sort(samples.begin(), samples.end());
    const auto mid = samples.size() / 2;
    if (samples.size() % 2 == 1) {
        return samples[mid];
    }
    return (samples[mid - 1] + samples[mid]) / 2.0;
}

}  // namespace gpulab
