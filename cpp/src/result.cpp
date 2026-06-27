#include "gpulab/result.hpp"

#include <iomanip>
#include <sstream>
#include <type_traits>

namespace gpulab {
namespace {

std::string escape_json(const std::string& value)
{
    std::ostringstream out;
    for (const char ch : value) {
        switch (ch) {
        case '\\':
            out << "\\\\";
            break;
        case '"':
            out << "\\\"";
            break;
        case '\n':
            out << "\\n";
            break;
        case '\r':
            out << "\\r";
            break;
        case '\t':
            out << "\\t";
            break;
        default:
            out << ch;
        }
    }
    return out.str();
}

void write_string_field(
    std::ostringstream& out,
    const std::string& key,
    const std::string& value,
    bool trailing_comma)
{
    out << "  \"" << key << "\": \"" << escape_json(value) << "\"";
    if (trailing_comma) {
        out << ",";
    }
    out << "\n";
}

void write_json_value(std::ostringstream& out, const JsonValue& value)
{
    std::visit(
        [&](const auto& item) {
            using T = std::decay_t<decltype(item)>;
            if constexpr (std::is_same_v<T, std::nullptr_t>) {
                out << "null";
            } else if constexpr (std::is_same_v<T, bool>) {
                out << (item ? "true" : "false");
            } else if constexpr (std::is_same_v<T, std::string>) {
                out << "\"" << escape_json(item) << "\"";
            } else {
                out << item;
            }
        },
        value);
}

void write_value_map(
    std::ostringstream& out,
    const std::map<std::string, JsonValue>& values)
{
    out << "{";
    bool first = true;
    for (const auto& [key, value] : values) {
        if (!first) {
            out << ",";
        }
        out << "\n    \"" << key << "\": ";
        write_json_value(out, value);
        first = false;
    }
    if (!values.empty()) {
        out << "\n  ";
    }
    out << "}";
}

void write_timing_map(
    std::ostringstream& out,
    const std::map<std::string, std::vector<double>>& timings)
{
    out << "{";
    bool first_key = true;
    for (const auto& [key, samples] : timings) {
        if (!first_key) {
            out << ",";
        }
        out << "\n    \"" << key << "\": [";
        for (std::size_t i = 0; i < samples.size(); ++i) {
            if (i != 0) {
                out << ", ";
            }
            out << samples[i];
        }
        out << "]";
        first_key = false;
    }
    if (!timings.empty()) {
        out << "\n  ";
    }
    out << "}";
}

}  // namespace

std::string to_json(const ResultRecord& record)
{
    std::ostringstream out;
    out << std::fixed << std::setprecision(6);
    out << "{\n";
    out << "  \"schema_version\": " << record.schema_version << ",\n";
    write_string_field(out, "example", record.example, true);
    write_string_field(out, "implementation", record.implementation, true);
    write_string_field(out, "backend", record.backend, true);
    out << "  \"parameters\": ";
    write_value_map(out, record.parameters);
    out << ",\n";
    out << "  \"correctness\": {\n";
    out << "    \"passed\": " << (record.correctness.passed ? "true" : "false") << ",\n";
    out << "    \"max_abs_error\": " << record.correctness.max_abs_error << ",\n";
    out << "    \"max_rel_error\": " << record.correctness.max_rel_error << "\n";
    out << "  },\n";
    out << "  \"timing_ms\": ";
    write_timing_map(out, record.timing_ms);
    out << ",\n";
    out << "  \"environment\": ";
    write_value_map(out, record.environment);
    out << "\n";
    out << "}\n";
    return out.str();
}

}  // namespace gpulab
