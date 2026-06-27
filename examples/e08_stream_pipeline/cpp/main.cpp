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
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

using gpulab::stream_pipeline::value_type;

void validate_size(std::size_t size)
{
    if (size == 0) {
        throw std::invalid_argument("--size must be positive");
    }
}

void run_implementation(
    const std::string& implementation,
    std::span<const value_type> a,
    std::span<const value_type> b,
    std::span<value_type> output)
{
    if (implementation == "serial") {
        gpulab::stream_pipeline::serial(a, b, output);
        return;
    }
    if (implementation == "openmp") {
        gpulab::stream_pipeline::openmp(a, b, output);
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
        const auto atol = args.get_number<double>("atol", 1.0e-6);
        const auto rtol = args.get_number<double>("rtol", 1.0e-5);
        validate_size(size);

#ifdef _OPENMP
        if (threads > 0) {
            omp_set_num_threads(threads);
        }
#endif

        const auto a = gpulab::make_input(size, 0.001f, 0.25f);
        const auto b = gpulab::make_input(size, -0.0007f, 0.75f);
        std::vector<value_type> expected(size);
        std::vector<value_type> output(size);
        gpulab::stream_pipeline::serial(a, b, expected);

        const auto samples = gpulab::time_repeated(
            [&]() { run_implementation(implementation, a, b, output); },
            warmup,
            repeat);

        const auto check = gpulab::check_close<value_type>(expected, output, atol, rtol);

        gpulab::ResultRecord record;
        record.example = "e08_stream_pipeline";
        record.implementation = implementation;
        record.backend = implementation == "openmp" ? "cpp-openmp" : "cpp";
        record.parameters = {
            {"alpha", static_cast<double>(gpulab::stream_pipeline::alpha)},
            {"dtype", "float32"},
            {"operation", "saxpy_stream_pipeline"},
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
