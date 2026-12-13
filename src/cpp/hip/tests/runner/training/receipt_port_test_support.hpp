#pragma once

#include "doctest/doctest.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <variant>
#include <vector>

#include "../../../source/optimizer/device/device_port.hpp"
#include "kamerton/hip/engine/parameter_registry.hpp"
#include "kamerton/hip/optimizer/state.hpp"

namespace kamerton::hip::runner::receipt_port_test_support {

namespace engine = kamerton::hip::engine;
namespace optimizer = kamerton::hip::optimizer;
namespace port = optimizer::device_port;

/** A receipt-driven test port, not a CPU optimizer implementation. Program
 * outputs come from the independently executed existing host operation;
 * this exercises orchestration, typed boundaries and publication on host. */
class ReceiptPort final : public port::OptimizerDevicePort {
  struct Storage final : port::ViewStorage {
    explicit Storage(std::span<const std::byte> values)
        : bytes(values.begin(), values.end()) {}
    std::vector<std::byte> bytes;
  };

public:
  std::vector<std::vector<port::DeviceView>> receipts;
  std::vector<port::ProgramIdentity> programs;
  std::size_t consumed = 0U;
  bool reject_status = false;
  std::function<std::uint32_t()> on_finish_status_batch;

  template <typename Element>
  port::DeviceView view(std::span<const Element> values) {
    return upload_authenticated_state_view(
        {.element = sizeof(Element) == 1U ? port::StorageElement::unsigned8
                                          : port::StorageElement::binary32,
         .element_count = values.size()},
        std::as_bytes(values));
  }

  port::DeviceView
  upload_authenticated_state_view(const port::ViewShape &shape,
                                  std::span<const std::byte> values) override {
    REQUIRE(values.size() ==
            shape.element_count * port::element_byte_count(shape.element));
    return {shape, std::make_shared<Storage>(values)};
  }

  port::DeviceView materialize_fresh_uniform_view(const port::ViewShape &shape,
                                                  std::uint32_t bits) override {
    const auto width = port::element_byte_count(shape.element);
    std::vector<std::byte> values(shape.element_count * width);
    for (std::size_t index = 0U; index < values.size(); ++index) {
      values[index] =
          static_cast<std::byte>((bits >> ((index % width) * 8U)) & 0xffU);
    }
    return upload_authenticated_state_view(shape, values);
  }

  port::ProgramReceipt
  execute_optimizer_program(const port::ProgramRequest &request) override {
    REQUIRE(consumed < receipts.size());
    CHECK(request.program == programs[consumed]);
    const auto &outputs = receipts[consumed++];
    REQUIRE(outputs.size() == request.outputs.size());
    for (std::size_t index = 0U; index < outputs.size(); ++index) {
      CHECK(outputs[index].shape() == request.outputs[index]);
    }
    return {.outputs = outputs,
            .status = reject_status ? port::result_nonfinite_status : 0U};
  }

  std::vector<std::byte>
  download_explicit_state_view(const port::DeviceView &source,
                               port::TransferPurpose) override {
    return dynamic_cast<const Storage &>(source.storage()).bytes;
  }

  std::uint32_t finish_status_batch() override {
    return on_finish_status_batch ? on_finish_status_batch() : 0U;
  }

  void prepare_program_receipts(const engine::ParameterRegistry &parameters,
                                const optimizer::OptimizerState &state,
                                bool is_reset) {
    receipts.push_back({view(state.cohort_ages().first_beta_product()),
                        view(state.cohort_ages().second_beta_product())});
    programs.push_back(is_reset
                           ? port::ProgramIdentity::reset_cohort_products
                           : port::ProgramIdentity::advance_cohort_products);
    for (std::size_t index = 0U; index < parameters.entries().size(); ++index) {
      const auto &moments = state.parameter_states()[index];
      std::vector<port::DeviceView> outputs{
          view(parameters.entries()[index].tensor().values())};
      const bool q8 = std::holds_alternative<optimizer::Q8MomentStorage>(
          moments.first_moment());
      for (const auto *moment :
           {&moments.first_moment(), &moments.second_moment()}) {
        if (const auto *quantized =
                std::get_if<optimizer::Q8MomentStorage>(moment)) {
          outputs.push_back(view(quantized->moment_code()));
          outputs.push_back(view(quantized->moment_scale()));
        } else {
          outputs.push_back(
              view(std::get<kamerton::dtypes::OwnedTensor<float>>(*moment)
                       .values()));
        }
      }
      receipts.push_back(std::move(outputs));
      if (is_reset) {
        programs.push_back(
            q8 ? port::ProgramIdentity::reset_hybrid_q8_parameter
               : port::ProgramIdentity::reset_binary32_moment_parameter);
      } else {
        programs.push_back(
            q8 ? port::ProgramIdentity::update_hybrid_q8_parameter
               : port::ProgramIdentity::update_binary32_moment_parameter);
      }
    }
  }

  void prepare_reset(const engine::ParameterRegistry &parameters,
                     const optimizer::OptimizerState &state) {
    prepare_program_receipts(parameters, state, true);
  }

  void prepare_step(const engine::ParameterRegistry &parameters,
                    const optimizer::OptimizerState &state) {
    prepare_program_receipts(parameters, state, false);
  }
};

} // namespace kamerton::hip::runner::receipt_port_test_support
