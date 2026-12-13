#pragma once
#include "publication.hpp"
#include <filesystem>
#include <string_view>
namespace kamerton::roof_probe {
using kamerton::hardware_limits::PublicationStage;
using PublicationObserver = void (*)(PublicationStage,
                                     const std::filesystem::path &);
void publish_new_file_atomically(const std::filesystem::path &path,
                                 std::string_view contents,
                                 PublicationObserver observer = nullptr);
namespace testing {
void publish_new_file_with_proc_descriptor_link(
    const std::filesystem::path &path, std::string_view contents);
}
} // namespace kamerton::roof_probe
