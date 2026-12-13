#define DOCTEST_CONFIG_IMPLEMENT_WITH_MAIN
#include "doctest/doctest.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <experimental/scope>
#include <iostream>
#include <latch>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../../../source/backend/matrix_multiplication/product_evidence_emitter.hpp"
#include "../hip_device_test_support.hpp"
#include "hip_bf16_test_support.hpp"

namespace backend = kamerton::hip::backend;
namespace support = kamerton::hip::backend::test_support;
namespace bf16 = kamerton::hip::backend::test_support::bf16;

namespace {
using backend::detail::ProductEvidenceEmitter;

constexpr std::string_view product_line =
    "diagnostic=hip_bf16_product library=hipblaslt backend=hipblaslt "
    "logical_rows=3 logical_columns=2 K=2 result_dtype=FP32 provider_A_op=N "
    "provider_B_op=T kernel=example index=0 workspace=0 "
    "execution=vendor_completed native_matrix_core=false "
    "evidence=private_unqualified\n";

template <typename Operation>
void require_evidence_failure(Operation operation, std::string_view reason) {
  try {
    operation();
    FAIL("evidence operation unexpectedly succeeded");
  } catch (const backend::DeviceBackendError &error) {
    CHECK(error.code() == backend::DeviceBackendErrorCode::runtime_failure);
    CHECK(std::string_view(error.what()) == reason);
  }
}

class FailingBuffer final : public std::streambuf {
protected:
  std::streamsize xsputn(const char * /*bytes*/,
                         std::streamsize /*count*/) override {
    return 0;
  }
};

TEST_CASE(
    "Should emit each exact line once when ten thousand products repeat") {
  // Given: one owner and three distinct shapes, not a per-call history.
  ProductEvidenceEmitter emitter;
  std::ostringstream output;
  std::array<std::string, 3U> lines;
  std::size_t completions = 0U;
  for (std::size_t index = 0U; index < lines.size(); ++index) {
    lines[index] = product_line;
    lines[index].replace(lines[index].find("logical_rows=3"), 14U,
                         "logical_rows=" + std::to_string(index + 3U));
    CHECK(emitter.emit_once(lines[index], output, [&] { ++completions; }));
  }
  const auto first_pass = output.str();
  // When: ten thousand completed product records cycle the same shapes.
  for (std::size_t call = 0U; call < 10000U; ++call) {
    CHECK_FALSE(emitter.emit_once(lines[call % lines.size()], output,
                                  [&] { ++completions; }));
  }
  // Then: completion and emitted bytes run once per distinct line only.
  CHECK(completions == lines.size());
  CHECK(first_pass == lines[0U] + lines[1U] + lines[2U]);
  CHECK(output.str() == first_pass);
  CHECK(std::ranges::count(output.str(), '\n') == 3);
}

TEST_CASE(
    "Should retain every field when otherwise identical evidence differs") {
  // Given: every rendered field can distinguish a product/evidence class.
  const std::array replacements{
      std::pair{"library=hipblaslt", "library=other"},
      std::pair{"backend=hipblaslt", "backend=other"},
      std::pair{"logical_rows=3", "logical_rows=4"},
      std::pair{"logical_columns=2", "logical_columns=4"},
      std::pair{"K=2", "K=4"},
      std::pair{"result_dtype=FP32", "result_dtype=BF16"},
      std::pair{"provider_A_op=N", "provider_A_op=T"},
      std::pair{"provider_B_op=T", "provider_B_op=N"},
      std::pair{"kernel=example", "kernel=other"},
      std::pair{"index=0", "index=1"},
      std::pair{"workspace=0", "workspace=1"},
      std::pair{"execution=vendor_completed", "execution=other"},
      std::pair{"native_matrix_core=false", "native_matrix_core=true"},
      std::pair{"evidence=private_unqualified", "evidence=other"},
  };
  ProductEvidenceEmitter emitter;
  std::ostringstream output;
  std::string expected(product_line);
  std::size_t completions = 0U;
  CHECK(emitter.emit_once(product_line, output, [&] { ++completions; }));
  // When: only one field changes, with the variant repeated twice.
  for (const auto &[before, after] : replacements) {
    std::string line(product_line);
    line.replace(line.find(before), std::string_view(before).size(), after);
    CHECK(emitter.emit_once(line, output, [&] { ++completions; }));
    CHECK_FALSE(emitter.emit_once(line, output, [&] { ++completions; }));
    expected += line;
  }
  // Then: exact line identity triggers one completion and loses no field.
  CHECK(completions == replacements.size() + 1U);
  CHECK(output.str() == expected);
}

TEST_CASE("Should serialize first emission and complete concurrently when "
          "threads race") {
  // Given: one owner shared across threads racing on identical and distinct
  // lines, plus a latch inside completion for two distinct lines.
  ProductEvidenceEmitter emitter;
  std::ostringstream output;
  std::vector<std::jthread> threads;
  threads.reserve(4U);
  // When: four threads collectively submit ten thousand identical lines, and
  // two threads rendezvous inside completion for two distinct lines.
  for (std::size_t thread = 0U; thread < 4U; ++thread) {
    threads.emplace_back([&] {
      for (std::size_t call = 0U; call < 2500U; ++call) {
        static_cast<void>(emitter.emit_once(product_line, output, [] {}));
      }
    });
  }
  threads.clear(); // jthread joins before the destination is read.
  std::ostringstream concurrent_output;
  std::latch both_in_completion(2);
  std::atomic<std::size_t> concurrent_completions = 0U;
  std::jthread first([&] {
    static_cast<void>(emitter.emit_once("rows=11\n", concurrent_output, [&] {
      concurrent_completions.fetch_add(1U, std::memory_order_relaxed);
      both_in_completion.arrive_and_wait();
    }));
  });
  std::jthread second([&] {
    static_cast<void>(emitter.emit_once("rows=13\n", concurrent_output, [&] {
      concurrent_completions.fetch_add(1U, std::memory_order_relaxed);
      both_in_completion.arrive_and_wait();
    }));
  });
  first.join();
  second.join();
  // Then: concurrent first writers emit once without fragments, and distinct
  // lines complete concurrently without holding the emitter mutex.
  CHECK(output.str() == product_line);
  CHECK(concurrent_completions.load(std::memory_order_relaxed) == 2U);
  CHECK(std::ranges::count(concurrent_output.str(), '\n') == 2);
}

TEST_CASE("Should refuse and retry completion when completion or stream write "
          "fails") {
  // Given: a failing stream and a completion callback that can fail.
  ProductEvidenceEmitter emitter;
  FailingBuffer buffer;
  std::ostream failed(&buffer);
  std::ostringstream healthy;
  std::size_t completions = 0U;
  SUBCASE("destination rejects the write") {}
  SUBCASE("destination already has a failed state") {
    failed.setstate(std::ios::badbit);
  }
  // When: completion fails once, then stream write fails once, then a healthy
  // destination receives the same line twice.
  require_evidence_failure(
      [&] {
        static_cast<void>(emitter.emit_once(product_line, healthy, [&] {
          ++completions;
          throw backend::DeviceBackendError(
              backend::DeviceBackendErrorCode::runtime_failure,
              "simulated completion failure");
        }));
      },
      "simulated completion failure");
  CHECK(completions == 1U);
  CHECK(healthy.str().empty());
  require_evidence_failure(
      [&] {
        static_cast<void>(
            emitter.emit_once(product_line, failed, [&] { ++completions; }));
      },
      "BF16 product evidence stream failed");
  CHECK(completions == 2U);
  // Then: neither failure commits identity, so a later healthy destination
  // completes and emits once and skips completion on steady-state repeats.
  CHECK(emitter.emit_once(product_line, healthy, [&] { ++completions; }));
  CHECK_FALSE(emitter.emit_once(product_line, healthy, [&] { ++completions; }));
  CHECK(completions == 3U);
  CHECK(healthy.str() == product_line);
}

TEST_CASE(
    "Should refuse unseen evidence when cumulative unique bytes exhaust") {
  // Given: an exactly full owner, with its accepted identity retained.
  ProductEvidenceEmitter emitter;
  std::ostringstream output;
  std::string first(ProductEvidenceEmitter::maximum_unique_bytes / 2U, 'x');
  first.back() = '\n';
  std::string second = first;
  second.front() = 'y';
  CHECK(emitter.emit_once(first, output, [] {}));
  CHECK(emitter.emit_once(second, output, [] {}));
  // When: a duplicate and then a new line arrive at the exhausted boundary.
  CHECK_FALSE(emitter.emit_once(first, output, [] {}));
  require_evidence_failure(
      [&] {
        static_cast<void>(emitter.emit_once(product_line, output, [] {}));
      },
      "BF16 product evidence byte budget exhausted");
  // Then: no unseen bytes are partially emitted or silently accepted.
  CHECK(output.str() == first + second);
}

TEST_CASE("Should refuse oversized evidence when an empty owner receives it") {
  // Given: a single line larger than the process output budget.
  ProductEvidenceEmitter emitter;
  std::ostringstream output;
  const std::string oversized(ProductEvidenceEmitter::maximum_unique_bytes + 1U,
                              'x');
  // When: the oversized line is presented to the empty owner.
  require_evidence_failure(
      [&] { static_cast<void>(emitter.emit_once(oversized, output, [] {})); },
      "BF16 product evidence byte budget exhausted");
  // Then: refusal precedes output, leaving room for valid work.
  CHECK(output.str().empty());
  CHECK(emitter.emit_once(product_line, output, [] {}));
  CHECK(output.str() == product_line);
}

TEST_CASE("Should refuse narrow FP32 products without emitting evidence and "
          "deduplicate hipBLASLt records when supported products repeat") {
  // Given: a fresh executable process, a narrow 3x2,K2 FP32-store product
  // refused by hipBLASLt on gfx1151, and a supported 8x1 * 1x8 -> FP32
  // weight-gradient product with exact integer answers. No other case in this
  // executable invokes the production owner.
  constexpr std::array<std::uint16_t, 6U> narrow_a{
      0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0,
  };
  constexpr std::array<std::uint16_t, 4U> narrow_b{0x40E0, 0x4100, 0x4110,
                                                   0x4120};
  const bf16::MatrixStorage narrow_left(narrow_a, 3U, 2U,
                                        bf16::MatrixLayout::column_major);
  const bf16::MatrixStorage narrow_right(narrow_b, 2U, 2U,
                                         bf16::MatrixLayout::row_major);

  constexpr std::array<std::uint16_t, 8U> wide_a{
      0x3F80, 0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0, 0x4100};
  constexpr std::array<std::uint16_t, 8U> wide_b{
      0x4000, 0x4040, 0x4080, 0x40A0, 0x40C0, 0x40E0, 0x4100, 0x4110};
  std::array<float, 64U> expected{};
  for (std::size_t row = 0U; row < 8U; ++row) {
    for (std::size_t col = 0U; col < 8U; ++col) {
      expected[(row * 8U) + col] =
          static_cast<float>(row + 1U) * static_cast<float>(col + 2U);
    }
  }
  const bf16::MatrixStorage wide_left(wide_a, 8U, 1U,
                                      bf16::MatrixLayout::column_major);
  const bf16::MatrixStorage wide_right(wide_b, 1U, 8U,
                                       bf16::MatrixLayout::row_major);

  auto &executor = support::device_executor();
  std::ostringstream captured;
  std::streambuf *const previous = std::cerr.rdbuf(captured.rdbuf());
  const std::experimental::scope_exit restore(
      [&] { std::cerr.rdbuf(previous); });

  // When: the narrow unsupported product is requested first, then the supported
  // hipBLASLt product runs twice in this process.
  try {
    static_cast<void>(executor.matrix_weight_gradient(
        narrow_left.view(), narrow_right.view(), bf16::provider_execution()));
    FAIL("narrow FP32 product unexpectedly succeeded");
  } catch (const backend::DeviceBackendError &error) {
    CHECK(error.code() ==
          backend::DeviceBackendErrorCode::provider_problem_unsupported);
    CHECK(std::string_view(error.what()).find("below 8") !=
          std::string_view::npos);
    CHECK(std::string_view(error.what()).find("3x2 * 2x2 -> FP32") !=
          std::string_view::npos);
  }
  CHECK(captured.str().empty());

  const auto product = executor.matrix_weight_gradient(
      wide_left.view(), wide_right.view(), bf16::provider_execution());
  const auto repeated = executor.matrix_weight_gradient(
      wide_left.view(), wide_right.view(), bf16::provider_execution());
  std::ostream(previous) << captured.str();

  // Then: exact values and deduplicated hipBLASLt evidence are published once.
  CHECK(std::ranges::equal(product.result.values(), expected));
  CHECK(std::ranges::equal(repeated.result.values(), expected));
  CHECK(product.route.provider_id == "hipblaslt");
  CHECK(product.provider_solution.library == "hipblaslt");
  CHECK(product.provider_solution.backend == "hipblaslt");
  CHECK_FALSE(product.provider_solution.kernel_name.empty());
  CHECK(product.provider_solution.solution_index.has_value());
  CHECK(product.provider_solution.workspace_bytes.has_value());
  CHECK(captured.str().find("library=hipblaslt backend=hipblaslt") !=
        std::string::npos);
  CHECK(captured.str().find("execution=vendor_completed") != std::string::npos);
  CHECK(captured.str().find("evidence=private_unqualified") !=
        std::string::npos);
  for (const auto *field : {"kernel=", "index=", "workspace="}) {
    CHECK(captured.str().find(field) != std::string::npos);
  }
  CHECK(std::ranges::count(captured.str(), '\n') == 1);
}
} // namespace
