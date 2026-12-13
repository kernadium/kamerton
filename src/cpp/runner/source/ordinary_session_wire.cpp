#include "kamerton/runner/ordinary_session.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <memory>
#include <system_error>

namespace kamerton::runner::ordinary_session {
namespace json = contracts::protocol::detail;
namespace {
[[noreturn]] void usage(std::string_view message) {
  throw SessionError(2U, message);
}

void read_exact(SessionChannel &channel, std::span<std::byte> bytes) {
  while (!bytes.empty()) {
    const auto count = channel.read(bytes);
    if (count == 0U || count > bytes.size()) {
      throw SessionError(4U, "session frame ended before its declared extent");
    }
    bytes = bytes.subspan(count);
  }
}
} // namespace

namespace detail {
// Contract: fixed safety bound on session count, not a per-network work budget.
constexpr std::uint32_t maximum_work_count = 2147483647U;
// Derived: the largest integer represented exactly by the JSON binary64 domain.
constexpr std::uint64_t maximum_sequence = (1ULL << 53U) - 1ULL;

[[nodiscard]] JsonValue canonical_object(std::span<const std::byte> bytes) {
  try {
    auto value = json::parse_protocol_json(bytes);
    static_cast<void>(json::require_object(value, "session control"));
    if (!std::ranges::equal(json::canonicalize_protocol_json(value), bytes)) {
      throw SessionError(4U, "session control is not canonical JSON");
    }
    return value;
  } catch (const contracts::protocol::ProtocolError &) {
    throw SessionError(4U, "session control is not a canonical object");
  }
}

[[nodiscard]] const std::string &text(const json::JsonObject &object,
                                      std::string_view name) {
  try {
    return json::require_string(json::required(object, name, "session control"),
                                name);
  } catch (const contracts::protocol::ProtocolError &) {
    usage("session control requires a string field");
  }
}

[[nodiscard]] std::uint64_t integer(const json::JsonObject &object,
                                    std::string_view name) {
  const auto &value = [&] -> const JsonValue & {
    try {
      return json::required(object, name, "session control");
    } catch (const contracts::protocol::ProtocolError &) {
      usage("session control requires an integer field");
    }
  }();
  const auto *number = std::get_if<json::JsonNumber>(&value.storage);
  if (number == nullptr) {
    usage("session control requires an integer field");
  }
  std::uint64_t result = 0U;
  const auto &digits = number->lexeme;
  const auto *digits_end = std::to_address(digits.end());
  const auto [end, error] = std::from_chars(digits.data(), digits_end, result);
  if (error != std::errc{} || end != digits_end) {
    usage("session control integer is outside its domain");
  }
  return result;
}

void exact_fields(const json::JsonObject &object,
                  std::span<const std::string_view> fields) {
  try {
    json::require_exact_fields(object, fields, "session control");
  } catch (const contracts::protocol::ProtocolError &) {
    usage("session control field set differs");
  }
}

} // namespace detail

using detail::canonical_object;
using detail::exact_fields;
using detail::integer;
using detail::maximum_sequence;
using detail::maximum_work_count;
using detail::text;

SessionError::SessionError(std::uint8_t exit_code, std::string_view message,
                           bool report_committed)
    : std::runtime_error(std::string(message)), exit_code_(exit_code),
      report_committed_(report_committed) {}

std::uint8_t SessionError::exit_code() const noexcept { return exit_code_; }
bool SessionError::report_committed() const noexcept {
  return report_committed_;
}

std::vector<std::byte> read_frame(SessionChannel &channel) {
  std::array<std::byte, 4U> prefix{};
  read_exact(channel, prefix);
  std::uint32_t count = 0U;
  for (const auto byte : prefix) {
    count = (count << 8U) | std::to_integer<std::uint32_t>(byte);
  }
  if (count == 0U || count > maximum_frame_bytes) {
    throw SessionError(4U, "session frame extent is outside the request bound");
  }
  std::vector<std::byte> bytes(count);
  read_exact(channel, bytes);
  return bytes;
}

void write_frame(SessionChannel &channel, const JsonValue &value) {
  const auto bytes = json::canonicalize_protocol_json(value);
  if (bytes.empty() || bytes.size() > maximum_frame_bytes) {
    throw SessionError(4U, "session response exceeds the frame bound");
  }
  const auto count = static_cast<std::uint32_t>(bytes.size());
  // Contract: every family uses the same four-byte network-order length prefix.
  const std::array prefix{
      static_cast<std::byte>(count >> 24U),
      static_cast<std::byte>((count >> 16U) & 255U),
      static_cast<std::byte>((count >> 8U) & 255U),
      static_cast<std::byte>(count & 255U),
  };
  channel.write(prefix);
  channel.write(bytes);
}

Open parse_open(std::span<const std::byte> bytes) {
  const auto value = canonical_object(bytes);
  const auto &object = std::get<json::JsonObject>(value.storage);
  constexpr auto fields = std::to_array<std::string_view>({
      "kind",
      "request",
      "sequence",
      "session_id",
      "session_work_limit",
  });
  exact_fields(object, fields);
  if (text(object, "kind") != "open" || integer(object, "sequence") != 0U) {
    usage("session must begin with sequence-zero OPEN");
  }
  const auto &nonce = text(object, "session_id");
  if (nonce.size() != 32U || !std::ranges::all_of(nonce, [](char character) {
        return (character >= '0' && character <= '9') ||
               (character >= 'a' && character <= 'f');
      })) {
    usage("session nonce is not 32 lowercase hexadecimal characters");
  }
  const auto count = integer(object, "session_work_limit");
  if (count == 0U || count > maximum_work_count) {
    usage("session work limit exceeds the fixed safety bound");
  }
  const auto &request = json::required(object, "request", "session OPEN");
  if (!std::holds_alternative<json::JsonObject>(request.storage)) {
    usage("session OPEN request must be an object");
  }
  // Canonical whole-frame encoding fixes the request's lexical placement.
  // Retain the received slice, not a DTO reconstructed after source admission.
  constexpr std::string_view prefix = "{\"kind\":\"open\",\"request\":";
  const auto expected = json::canonicalize_protocol_json(request);
  const auto prefix_bytes =
      std::as_bytes(std::span(prefix.data(), prefix.size()));
  if (bytes.size() < prefix.size() + expected.size() ||
      !std::ranges::equal(bytes.first(prefix.size()), prefix_bytes) ||
      !std::ranges::equal(bytes.subspan(prefix.size(), expected.size()),
                          expected)) {
    throw SessionError(4U, "embedded request byte custody differs");
  }
  const auto retained = bytes.subspan(prefix.size(), expected.size());
  return {
      .request_bytes = {retained.begin(), retained.end()},
      .session_id = nonce,
      .work_limit = static_cast<std::uint32_t>(count),
  };
}

Command parse_command(std::span<const std::byte> bytes) {
  const auto value = canonical_object(bytes);
  const auto &object = std::get<json::JsonObject>(value.storage);
  const auto sequence = integer(object, "sequence");
  if (sequence == 0U || sequence > maximum_sequence) {
    usage("session control sequence is outside the exact integer domain");
  }
  const auto &kind = text(object, "kind");
  if (kind == "run") {
    constexpr std::array<std::string_view, 3U> fields{
        "kind",
        "sequence",
        "work_count",
    };
    exact_fields(object, fields);
    const auto count = integer(object, "work_count");
    if (count == 0U || count > maximum_work_count) {
      usage("RUN count exceeds the fixed safety bound");
    }
    return {
        .kind = CommandKind::run,
        .sequence = sequence,
        .work_count = static_cast<std::uint32_t>(count),
    };
  }
  constexpr std::array<std::string_view, 2U> fields{"kind", "sequence"};
  exact_fields(object, fields);
  if (kind == "empty") {
    return {.kind = CommandKind::empty, .sequence = sequence};
  }
  if (kind == "finish") {
    return {.kind = CommandKind::finish, .sequence = sequence};
  }
  usage("unknown session command");
}

} // namespace kamerton::runner::ordinary_session
