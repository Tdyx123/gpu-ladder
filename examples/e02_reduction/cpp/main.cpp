#include "problem.hpp"

#include "gpulab/benchmark.hpp"
#include "gpulab/check.hpp"
#include "gpulab/cli.hpp"
#include "gpulab/input.hpp"
#include "gpulab/result.hpp"

#include <cstdlib>
#include <cstdint>
#include <exception>
#include <iostream>
#include <span>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using gpulab::reduction::value_type;

value_type run_implementation(
    const std::string& implementation,
    std::span<const value_type> input)
{
    if (implementation == "serial") {
        return gpulab::reduction::serial(input);
    }
    if (implementation == "openmp") {
        return gpulab::reduction::openmp(input);
    }
    throw std::invalid_argument("unknown implementation: " + implementation);
}

double reference_sum(std::span<const value_type> input)
{
    double sum = 0.0;
    for (const value_type value : input) {
        sum += static_cast<double>(value);
    }
    return sum;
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
        const auto atol = args.get_number<double>("atol", 1.0e-2);
        const auto rtol = args.get_number<double>("rtol", 1.0e-4);

#ifdef _OPENMP
        if (threads > 0) {
            omp_set_num_threads(threads);
        }
#endif

        const auto input = gpulab::make_input(size, 0.001f, 0.25f);
        const std::vector<double> expected{reference_sum(input)};
        value_type output = 0.0f;

        const auto samples = gpulab::time_repeated(
            [&]() { output = run_implementation(implementation, input); },
            warmup,
            repeat);

        const std::vector<double> actual{static_cast<double>(output)};
        const auto check = gpulab::check_close<double>(expected, actual, atol, rtol);

        gpulab::ResultRecord record;
        record.example = "e02_reduction";
        record.implementation = implementation;
        record.backend = implementation == "openmp" ? "cpp-openmp" : "cpp";
        record.parameters = {
            {"dtype", "float32"},
            {"operation", "sum"},
            {"size", static_cast<std::int64_t>(size)},
        };
        if (implementation == "openmp") {
            record.parameters["threads"] = static_cast<std::int64_t>(threads);
        }
        record.correctness = check;
        record.timing_ms = {{"end_to_end_samples", samples}};
        record.environment = {
            {"compiler", compiler_name()},
            {"device", nullptr},
            {"openmp_threads", implementation == "openmp" ? gpulab::JsonValue(static_cast<std::int64_t>(threads)) : gpulab::JsonValue(nullptr)},
        };

        std::cout << gpulab::to_json(record);
        return check.passed ? EXIT_SUCCESS : EXIT_FAILURE;
    } catch (const std::exception& ex) {
        std::cerr << "error: " << ex.what() << "\n";
        return EXIT_FAILURE;
    }
}
