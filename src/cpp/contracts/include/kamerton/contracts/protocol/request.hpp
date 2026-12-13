#pragma once

#include <cstddef>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "kamerton/configuration/configuration.hpp"

namespace kamerton::contracts::protocol {

inline constexpr std::string_view engine_protocol_contract_id =
    "kamerton:engine_protocol:1.0";
inline constexpr std::string_view initialization_record_contract_id =
    "kamerton:initialization:1.0";

struct RequestedDataTypes final {
  std::string master;
  std::string compute;
  std::string accumulation;
  std::string storage;

  friend bool operator==(const RequestedDataTypes &,
                         const RequestedDataTypes &) = default;
};

class RequestedExecution final {
public:
  RequestedExecution(configuration::ExecutionTarget target,
                     RequestedDataTypes data_types,
                     std::string materialization_permission);

  [[nodiscard]] const configuration::ExecutionTarget &target() const noexcept {
    return target_;
  }
  [[nodiscard]] const RequestedDataTypes &data_types() const noexcept {
    return data_types_;
  }
  [[nodiscard]] const std::string &materialization_permission() const noexcept {
    return materialization_permission_;
  }

  friend bool operator==(const RequestedExecution &,
                         const RequestedExecution &) = default;

private:
  configuration::ExecutionTarget target_;
  RequestedDataTypes data_types_;
  std::string materialization_permission_;
};

class ArtifactDeclarationBase {
public:
  [[nodiscard]] const std::string &name() const noexcept { return name_; }
  [[nodiscard]] const std::string &contract_id() const noexcept {
    return contract_id_;
  }
  [[nodiscard]] const std::string &media_type() const noexcept {
    return media_type_;
  }
  [[nodiscard]] const std::string &path() const noexcept { return path_; }

protected:
  ArtifactDeclarationBase(std::string name, std::string contract_id,
                          std::string media_type, std::string path)
      : name_(std::move(name)), contract_id_(std::move(contract_id)),
        media_type_(std::move(media_type)), path_(std::move(path)) {}
  ArtifactDeclarationBase(const ArtifactDeclarationBase &) = default;
  ArtifactDeclarationBase &operator=(const ArtifactDeclarationBase &) = default;
  ArtifactDeclarationBase(ArtifactDeclarationBase &&) noexcept = default;
  ArtifactDeclarationBase &
  operator=(ArtifactDeclarationBase &&) noexcept = default;
  ~ArtifactDeclarationBase() = default;

private:
  friend class ArtifactReference;
  friend class OutputDeclaration;

  [[nodiscard]] bool
  operator==(const ArtifactDeclarationBase &) const = default;

  std::string name_;
  std::string contract_id_;
  std::string media_type_;
  std::string path_;
};

class ArtifactReference final : public ArtifactDeclarationBase {
public:
  ArtifactReference(std::string name, std::string contract_id,
                    std::string media_type, std::string path,
                    std::string byte_count, std::string sha256);

  [[nodiscard]] const std::string &byte_count() const noexcept {
    return byte_count_;
  }
  [[nodiscard]] const std::string &sha256() const noexcept { return sha256_; }

  friend bool operator==(const ArtifactReference &,
                         const ArtifactReference &) = default;

private:
  std::string byte_count_;
  std::string sha256_;
};

struct RequiredOutput final {
  std::string_view name;
  std::string_view contract;
  std::string_view media;
};

class OutputDeclaration final : public ArtifactDeclarationBase {
public:
  OutputDeclaration(std::string name, std::string contract_id,
                    std::string media_type, std::string path);

  friend bool operator==(const OutputDeclaration &,
                         const OutputDeclaration &) = default;
};

class RunnerRequest final {
public:
  [[nodiscard]] const std::string &contract_id() const noexcept {
    return contract_id_;
  }
  [[nodiscard]] const std::string &request_id() const noexcept {
    return request_id_;
  }
  [[nodiscard]] const std::string &verb() const noexcept { return verb_; }
  [[nodiscard]] const std::string &output_directory() const noexcept {
    return output_directory_;
  }
  [[nodiscard]] const RequestedExecution &requested_execution() const noexcept {
    return requested_execution_;
  }
  [[nodiscard]] bool allow_substitution() const noexcept {
    return allow_substitution_;
  }
  [[nodiscard]] std::string_view configuration_json() const noexcept {
    return configuration_json_;
  }
  [[nodiscard]] bool configuration_is_object() const noexcept {
    return configuration_is_object_;
  }
  [[nodiscard]] std::span<const ArtifactReference> inputs() const noexcept {
    return inputs_;
  }
  [[nodiscard]] std::span<const OutputDeclaration>
  expected_outputs() const noexcept {
    return expected_outputs_;
  }
  /** Borrow a declared output only when its name, contract and media agree.
   * Absence/mismatch remains the consuming engine's operation-shape error. */
  [[nodiscard]] const OutputDeclaration *
  find_output_declaration(RequiredOutput expected) const;
  [[nodiscard]] std::span<const std::byte> canonical_json() const noexcept {
    return canonical_json_;
  }
  [[nodiscard]] const std::string &sha256() const noexcept { return sha256_; }

private:
  friend RunnerRequest parse_request(std::span<const std::byte> bytes);

  RunnerRequest(std::string contract_id, std::string request_id,
                std::string verb, std::string output_directory,
                RequestedExecution requested_execution, bool allow_substitution,
                std::string configuration_json, bool configuration_is_object,
                std::vector<ArtifactReference> inputs,
                std::vector<OutputDeclaration> expected_outputs,
                std::vector<std::byte> canonical_json, std::string sha256)
      : contract_id_(std::move(contract_id)),
        request_id_(std::move(request_id)), verb_(std::move(verb)),
        output_directory_(std::move(output_directory)),
        requested_execution_(std::move(requested_execution)),
        allow_substitution_(allow_substitution),
        configuration_json_(std::move(configuration_json)),
        configuration_is_object_(configuration_is_object),
        inputs_(std::move(inputs)),
        expected_outputs_(std::move(expected_outputs)),
        canonical_json_(std::move(canonical_json)), sha256_(std::move(sha256)) {
  }

  std::string contract_id_;
  std::string request_id_;
  std::string verb_;
  std::string output_directory_;
  RequestedExecution requested_execution_;
  bool allow_substitution_;
  std::string configuration_json_;
  bool configuration_is_object_;
  std::vector<ArtifactReference> inputs_;
  std::vector<OutputDeclaration> expected_outputs_;
  std::vector<std::byte> canonical_json_;
  std::string sha256_;
};

/** Parses one bounded JSON request into an owned closed protocol DTO. */
[[nodiscard]] RunnerRequest parse_request(std::span<const std::byte> bytes);

} // namespace kamerton::contracts::protocol
