#pragma once
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace kamerton::contracts::protocol {
/** Closed runner error identities; the C++ family runner package owns the one
 * runner error enum and type that every engine raises. */
inline constexpr std::array runner_error_identifiers{
    std::string_view{"invalid_json_format"},
    std::string_view{"invalid_request_schema"},
    std::string_view{"unsupported_protocol"},
    std::string_view{"noncanonical_request_id"},
    std::string_view{"unsupported_verb"},
    std::string_view{"invalid_execution"},
    std::string_view{"invalid_artifact"},
    std::string_view{"substitution_not_allowed"},
    std::string_view{"invalid_operation_shape"},
    std::string_view{"batch_admission_failed"},
    std::string_view{"output_set_mismatch"},
    std::string_view{"output_commit_failed"},
};

enum class ProtocolErrorCode : std::uint8_t {
  invalid_json_format,
  invalid_request_schema,
};
class ProtocolError final : public std::runtime_error {
public:
  ProtocolError(ProtocolErrorCode code, std::string_view message)
      : std::runtime_error(std::string(message)), code_(code) {}
  [[nodiscard]] ProtocolErrorCode code() const noexcept { return code_; }

private:
  ProtocolErrorCode code_;
};
} // namespace kamerton::contracts::protocol
