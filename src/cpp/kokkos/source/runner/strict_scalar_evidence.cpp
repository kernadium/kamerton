#include "strict_scalar_evidence.hpp"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "kamerton/artifacts/filesystem.hpp"
#include "kamerton/cryptography/sha256.hpp"
#include "producer_build.hpp"

namespace kamerton::kokkos::runner::detail {
namespace {

struct StrictFixture final {
  std::string byte_count;
  std::string sha256;
  std::string schema;
};

std::uint32_t fixture_word(std::string_view value) {
  std::uint32_t result = 0U;
  const auto *begin = std::to_address(value.begin());
  const auto *end = std::to_address(value.end());
  const auto parsed = std::from_chars(begin, end, result, 16);
  if (value.size() != sizeof(std::uint32_t) * 2U || parsed.ec != std::errc{} ||
      parsed.ptr != end) {
    throw std::logic_error(
        "Strict-math fixture words must use eight hexadecimal digits. Exact "
        "IEEE words make the independent "
        "battery reproducible. Restore the authored words; do not round values "
        "or skip rows. This numerical "
        "integrity invariant is non-waivable.");
  }
  return result;
}

} // namespace

void validate_strict_fixture_witnesses(
    const JsonObject &root,
    const determinism::StrictScalarWitnessResults &witnesses) {
  namespace wire = contracts::protocol::detail;
  const auto &operations = wire::require_object(
      wire::required(root, "operations", "strict fixture"), "operations");
  const auto &rows = wire::require_array(
      wire::required(operations, "log32", "operations"), "logarithm rows");
  std::set<std::uint32_t> consumed;
  for (const auto &value : rows) {
    const auto &row = wire::require_object(value, "logarithm row");
    const auto &expected = wire::require_object(
        wire::required(row, "expected", "logarithm row"), "expected result");
    if (std::ranges::find(expected.names, "bits") == expected.names.end()) {
      continue; // Domain-error fixtures are outside the positive-finite
                // provider's consumed battery.
    }
    const auto input = fixture_word(wire::require_string(
        wire::required(row, "input_bits", "logarithm row"), "input bits"));
    const auto bits = fixture_word(wire::require_string(
        wire::required(expected, "bits", "expected result"), "expected bits"));
    const bool matched =
        std::ranges::any_of(witnesses, [&](const auto &witness) {
          return witness.operation ==
                     determinism::StrictScalarOperation::logarithm &&
                 witness.operand_bits[0U] == input &&
                 witness.expected_bits == bits;
        });
    if (!matched || !consumed.insert(input).second) {
      throw std::logic_error(
          "Strict-math fixture differs from the executed independent logarithm "
          "witnesses. Evidence must name "
          "the numerical inputs actually consumed. Restore the same authored "
          "KAT words; do not repin file bytes "
          "or replace the witness expectations. This numerical integrity "
          "invariant is non-waivable.");
    }
  }
  if (consumed.size() !=
      static_cast<std::size_t>(std::ranges::count(
          witnesses, determinism::StrictScalarOperation::logarithm,
          &determinism::StrictScalarWitnessResult::operation))) {
    throw std::logic_error("Strict-math fixture omits an executed logarithm "
                           "witness. Every consumed row must be accounted for. "
                           "Restore the full KAT inventory; do not skip "
                           "comparisons or shrink the battery. This numerical "
                           "completeness invariant is non-waivable.");
  }
}

namespace {

StrictFixture
read_strict_fixture(const determinism::StrictScalarWitnessResults &witnesses) {
  const auto directory =
      std::filesystem::read_symlink("/proc/self/exe").parent_path();
  // Same finite allocation cap as ordinary native metadata inputs.
  constexpr std::uint64_t maximum_control_bytes = 16ULL * 1024ULL * 1024ULL;
  const auto bytes = artifacts::read_bounded_file(
      directory / "cpp-kokkos-strict-math-kats.json", maximum_control_bytes);
  namespace wire = contracts::protocol::detail;
  const auto document = wire::parse_strict_math_fixture_json(bytes);
  const auto &root = wire::require_object(document, "strict math fixture");
  const auto &schema = wire::require_string(
      wire::required(root, "schema_version", "strict math fixture"),
      "fixture schema");
  if (schema != build::strict_fixture_schema) {
    throw std::logic_error(
        "Strict-math fixture schema differs from the supported battery format. "
        "Witness evidence needs compatible input semantics. Restore the "
        "current fixture and regenerate; "
        "do not restore static hashes or skip witnesses. This numerical "
        "compatibility invariant is non-waivable.");
  }
  validate_strict_fixture_witnesses(root, witnesses);
  return {
      .byte_count = std::to_string(bytes.size()),
      .sha256 = cryptography::sha256_hex(bytes),
      .schema = schema,
  };
}

constexpr std::string_view expected_target_scheme =
#ifdef KAMERTON_KOKKOS_BACKEND_OPENMP
    "kokkos_openmp_cpu";
#else
    "hip_gcn_arch_name";
#endif

void validate_binding(const engine::detail::CapabilityAssessment &assessment,
                      StrictScalarPredicateBinding registration,
                      const JsonValue &device_key) {
  namespace wire = contracts::protocol::detail;
  constexpr std::array key_fields{
      std::string_view{"engine_id"},       std::string_view{"backend_id"},
      std::string_view{"provider_id"},     std::string_view{"device_id"},
      std::string_view{"target_identity"},
  };
  constexpr std::array<std::string_view, 2U> target_fields{"scheme", "value"};
  const auto &key = wire::require_object(device_key, "capability device key");
  wire::require_exact_fields(key, key_fields, "capability device key");
  const auto &target = wire::require_object(
      wire::required(key, "target_identity", "device key"), "target identity");
  wire::require_exact_fields(target, target_fields, "target identity");
  std::string route;
  for (const auto field : std::span(key_fields).first(3U)) {
    if (!route.empty()) {
      route += '.';
    }
    route +=
        wire::require_string(wire::required(key, field, "device key"), field);
  }
  const auto &scheme = wire::require_string(
      wire::required(target, "scheme", "target identity"), "target scheme");
  const auto &value = wire::require_string(
      wire::required(target, "value", "target identity"), "target value");
  const bool supported =
      std::ranges::all_of(assessment.scalar_witnesses,
                          &determinism::StrictScalarWitnessResult::passed);
  if (registration.provider_route_id != route ||
      registration.predicate_id !=
          route + "." + std::string(registration.kind) ||
      scheme != expected_target_scheme || value.empty() ||
      value != assessment.runtime.runtime_architecture ||
      supported != assessment.snapshot.strict_scalar_semantics_supported()) {
    throw std::logic_error(
        "execution evidence disagrees with its observed device or predicate");
  }
}

// Rule: bugprone-easily-swappable-parameters
// Reason: Evidence framing separates the witness word from its explicit BE
// byte count.
// Owner: CPP Kokkos
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
void append_word(std::vector<std::byte> &bytes, std::uint64_t word,
                 std::size_t count) {
  // NOLINTEND(bugprone-easily-swappable-parameters)
  for (std::size_t index = count; index != 0U; --index) {
    bytes.push_back(
        static_cast<std::byte>((word >> ((index - 1U) * 8U)) & 0xffU));
  }
}

void append_text(std::vector<std::byte> &bytes, std::string_view value) {
  if (value.empty() ||
      value.size() > std::numeric_limits<std::uint32_t>::max()) {
    throw std::logic_error(
        "execution assessment identity has invalid text framing");
  }
  append_word(bytes, value.size(), 4U);
  const auto payload = std::as_bytes(std::span(value.data(), value.size()));
  bytes.insert(bytes.end(), payload.begin(), payload.end());
}

[[nodiscard]] std::string
assessment_identity(const engine::detail::CapabilityAssessment &assessment,
                    StrictScalarPredicateBinding registration,
                    std::string_view runtime_identity,
                    const StrictFixture &fixture) {
  std::vector<std::byte> bytes;
  // Existing installed .NET recipe: length-prefixed UTF-8 text, then each
  // canonical witness ordinal as BE32 and expected/observed words as BE64.
  append_text(bytes, "strict_scalar_semantics_assessment_v1");
  append_text(bytes, registration.kind);
  append_text(bytes, registration.predicate_id);
  append_text(bytes, registration.evaluation_classification);
  append_text(bytes, registration.provider_route_id);
  append_text(bytes, registration.unsupported_reason_code);
  append_text(bytes, determinism::strict_scalar_battery_revision);
  append_text(bytes, runtime_identity);
  append_text(bytes, build::strict_fixture_source_path);
  append_text(bytes, fixture.byte_count);
  append_text(bytes, fixture.sha256);
  append_text(bytes, fixture.schema);
  for (std::size_t index = 0U; index < assessment.scalar_witnesses.size();
       ++index) {
    const auto &witness = assessment.scalar_witnesses[index];
    append_word(bytes, index, 4U);
    append_word(bytes, witness.expected_bits, 8U);
    append_word(bytes, witness.observed_bits, 8U);
  }
  bytes.push_back(static_cast<std::byte>(
      assessment.snapshot.strict_scalar_semantics_supported()));
  return cryptography::sha256_hex(bytes);
}

using ::kamerton::configuration::json_fields::text;

[[nodiscard]] JsonValue fixture_identity(const StrictFixture &identity) {
  JsonObject fixture;
  append(fixture, "source_path", text(build::strict_fixture_source_path));
  append(fixture, "byte_count", text(identity.byte_count));
  append(fixture, "sha256", text(identity.sha256));
  append(fixture, "schema_version", text(identity.schema));
  return {.storage = std::move(fixture)};
}

[[nodiscard]] std::string executed_runtime_identity(
    const engine::detail::RuntimeCapabilityObservation &runtime,
    const JsonValue &producer) {
  namespace wire = contracts::protocol::detail;
  const auto &identity = wire::require_object(producer, "executed producer");
  JsonObject environment;
  append(environment, "toolchain",
         wire::parse_protocol_json(wire::canonicalize_protocol_json(
             wire::required(identity, "toolchain", "producer"))));
  append(environment, "hip_runtime_version",
         text(std::to_string(runtime.hip_runtime_version)));
  append(environment, "hip_driver_version",
         text(std::to_string(runtime.hip_driver_version)));
  append(environment, "kokkos_version",
         text(std::to_string(runtime.kokkos_version)));
  append(environment, "device_ordinal",
         text(std::to_string(runtime.device_ordinal)));
  append(environment, expected_target_scheme,
         text(runtime.runtime_architecture));
  const auto bytes =
      wire::canonicalize_protocol_json({.storage = std::move(environment)});
  std::string result;
  result.reserve(bytes.size());
  for (const auto byte : bytes) {
    result.push_back(static_cast<char>(std::to_integer<unsigned char>(byte)));
  }
  return result;
}

} // namespace

StrictScalarEvidence compose_strict_scalar_evidence(
    const engine::detail::CapabilityAssessment &assessment,
    StrictScalarPredicateBinding registration, JsonValue device_key) {
  if (!build::committed ||
      registration.kind != "execution_environment_strict_scalar_semantics" ||
      registration.evaluation_classification != "runtime_query") {
    throw std::logic_error(
        "execution evidence requires committed inputs and the "
        "selected registration kind");
  }
  validate_binding(assessment, registration, device_key);
  const auto producer = producer_identity();
  const auto runtime_identity =
      executed_runtime_identity(assessment.runtime, producer);
  const auto fixture = read_strict_fixture(assessment.scalar_witnesses);
  auto identity =
      assessment_identity(assessment, registration, runtime_identity, fixture);
  JsonObject fields;
  append(fields, "device_key", std::move(device_key));
  append(fields, "assessment_identity", text(identity));
  append(fields, "battery_revision",
         text(determinism::strict_scalar_battery_revision));
  append(fields, "executed_runtime_identity", text(runtime_identity));
  append(fields, "fixture_identity", fixture_identity(fixture));
  append(fields, "predicate_id", text(registration.predicate_id));
  append(fields, "predicate_value",
         {.storage = assessment.snapshot.strict_scalar_semantics_supported()});
  append(fields, "witness_results", capability_witness_results(assessment));
  append(
      fields, "producer_identity_sha256",
      text(cryptography::sha256_hex(
          contracts::protocol::detail::canonicalize_protocol_json(producer))));
  return {
      .assessment_identity = std::move(identity),
      .fields = {.storage = std::move(fields)},
  };
}

} // namespace kamerton::kokkos::runner::detail
