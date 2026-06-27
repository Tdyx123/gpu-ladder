#pragma once

#include "gpulab/check.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace gpulab {

using JsonValue = std::variant<std::nullptr_t, bool, std::int64_t, double, std::string>;

struct ResultRecord {
    int schema_version{1};
    std::string example;
    std::string implementation;
    std::string backend;
    std::map<std::string, JsonValue> parameters;
    CheckResult correctness;
    std::map<std::string, std::vector<double>> timing_ms;
    std::map<std::string, JsonValue> environment;
};

std::string to_json(const ResultRecord& record);

}  // namespace gpulab
