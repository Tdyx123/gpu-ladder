#include "problem.hpp"

#include "gpulab/benchmark.hpp"
#include "gpulab/check.hpp"
#include "gpulab/cli.hpp"
#include "gpulab/result.hpp"

#include <cstdlib>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using gpulab::prefix_sum::value_type;

void validate_size(std::size_t size)
{
    if (size == 0) {
        throw std::invalid_argument("--size must be positive");
    }

    constexpr auto max_safe_size =
        static_cast<std::size_t>(std::numeric_limits<value_type>::max()) /
        static_cast<std::size_t>(gpulab::prefix_sum::max_input_value);
    if (size > max_safe_size) {
        throw std::invalid_argument("--size is too large for int32 prefix sums");
    }
}

std::vector<value_type> make_prefix_sum_input(std::size_t size)
{
    validate_size(size);

    std::vector<value_type> values(size);
    for (std::size_t i = 0; i < size; ++i) {
        values[i] = static_cast<value_type>(((i * 13U + 7U) % 4U) + 1U);
    }
    return values;
}

void run_implementation(
    const std::string& implementation,
    std::span<const value_type> input,
    std::span<value_type> output)
{
    if (implementation == "serial") {
        gpulab::prefix_sum::serial(input, output);
        return;
    }
    if (implementation == "openmp") {
        gpulab::prefix_sum::openmp(input, output);
        return;
    }
    throw std::invalid_argument("unknown implementation: " + implementation);
}

std::string compiler_name()
{
#if defined(__clang__)
    return "clang++ " __clang_version__;
#elif defined(__GNUC__)
    return "g++ " __VERSION__;
#elif defined(_MSC_VER)
    return "msvc";
#else
    return "unknown";
#endif
}

}  // namespace

int main(int argc, char** argv)
{
    try {
        const gpulab::CliArgs args(argc, argv);
        const auto implementation = args.get_string("implementation", "serial");
        const auto size = args.get_number<std::size_t>("size", 1024);
        const auto warmup = args.get_number<std::size_t>("warmup", 1);
        const auto repeat = args.get_number<std::size_t>("repeat", 3);
        const auto threads = args.get_number<int>("threads", 0);
        const auto atol = args.get_number<double>("atol", 0.0);
        const auto rtol = args.get_number<double>("rtol", 0.0);

#ifdef _OPENMP
        if (threads > 0) {
            omp_set_num_threads(threads);
        }
#endif

        const auto input = make_prefix_sum_input(size);
        std::vector<value_type> expected(size);
        std::vector<value_type> output(size);
        gpulab::prefix_sum::serial(input, expected);

        const auto samples = gpulab::time_repeated(
            [&]() { run_implementation(implementation, input, output); },
            warmup,
            repeat);

        const auto check = gpulab::check_close<value_type>(expected, output, atol, rtol);

        gpulab::ResultRecord record;
        record.example = "e07_prefix_sum";
        record.implementation = implementation;
        record.backend = implementation == "openmp" ? "cpp-openmp" : "cpp";
        record.parameters = {
            {"dtype", "int32"},
            {"operation", "inclusive_prefix_sum"},
            {"size", static_cast<std::int64_t>(size)},
        };
        if (implementation == "openmp") {
            record.parameters["threads"] = static_cast<std::int64_t>(threads);
        }
        record.correctness = check;
        record.timing_ms = {{"end_to_end_samples", samples}};
        record.environment = {
            {"device", nullptr},
            {"compiler", compiler_name()},
            {"openmp_threads", implementation == "openmp" ? gpulab::JsonValue(static_cast<std::int64_t>(threads)) : gpulab::JsonValue(nullptr)},
        };

        std::cout << gpulab::to_json(record);
        return check.passed ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return EXIT_FAILURE;
    }
}
