#pragma once

#include <charconv>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace gpulab {

class CliArgs {
public:
    CliArgs(int argc, char** argv)
    {
        for (int i = 1; i < argc; ++i) {
            std::string key = argv[i];
            if (!key.starts_with("--")) {
                throw std::invalid_argument("unexpected positional argument: " + key);
            }
            key.erase(0, 2);
            if (i + 1 >= argc) {
                throw std::invalid_argument("missing value for --" + key);
            }
            values_[key] = argv[++i];
        }
    }

    [[nodiscard]] std::string get_string(
        std::string_view key,
        std::string default_value) const
    {
        const auto found = values_.find(std::string(key));
        return found == values_.end() ? default_value : found->second;
    }

    template <typename T>
    [[nodiscard]] T get_number(std::string_view key, T default_value) const
    {
        const auto found = values_.find(std::string(key));
        if (found == values_.end()) {
            return default_value;
        }

        T parsed{};
        const auto& text = found->second;
        const auto* first = text.data();
        const auto* last = text.data() + text.size();
        const auto [ptr, ec] = std::from_chars(first, last, parsed);
        if (ec != std::errc{} || ptr != last) {
            throw std::invalid_argument("invalid numeric value for --" + std::string(key));
        }
        return parsed;
    }

private:
    std::unordered_map<std::string, std::string> values_;
};

}  // namespace gpulab
