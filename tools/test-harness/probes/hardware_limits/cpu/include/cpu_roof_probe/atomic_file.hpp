#pragma once

#include <filesystem>
#include <string_view>

namespace kamerton::cpu_roof_probe {

void publish_new_file_atomically(const std::filesystem::path &path,
                                 std::string_view contents);

namespace testing {

using BeforePublishObserver =
    void (*)(const std::filesystem::path &destination);
void publish_new_file_atomically_with_observer(
    const std::filesystem::path &path, std::string_view contents,
    BeforePublishObserver observer);

} // namespace testing

} // namespace kamerton::cpu_roof_probe
