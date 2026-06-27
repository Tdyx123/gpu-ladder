#pragma once

#include <algorithm>
#include <cmath>
#include <span>

namespace gpulab {

struct CheckResult {
    bool passed{false};
    double max_abs_error{0.0};
    double max_rel_error{0.0};
};

template <typename T>
CheckResult check_close(
    std::span<const T> expected,
    std::span<const T> actual,
    double atol,
    double rtol)
{
    CheckResult result;
    result.passed = expected.size() == actual.size();
    if (!result.passed) {
        return result;
    }

    for (std::size_t i = 0; i < expected.size(); ++i) {
        const double exp = static_cast<double>(expected[i]);
        const double act = static_cast<double>(actual[i]);
        const double abs_error = std::abs(exp - act);
        const double denom = std::max(std::abs(exp), 1.0e-30);
        const double rel_error = abs_error / denom;
        result.max_abs_error = std::max(result.max_abs_error, abs_error);
        result.max_rel_error = std::max(result.max_rel_error, rel_error);
        if (abs_error > atol + rtol * std::abs(exp)) {
            result.passed = false;
        }
    }
    return result;
}

}  // namespace gpulab
