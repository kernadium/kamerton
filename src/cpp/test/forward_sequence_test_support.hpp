#pragma once

#include "doctest/doctest.h"

#include <cstdint>

namespace kamerton::test {

template <typename RunnerError, typename PreparedSequence>
[[nodiscard]] inline auto
run_single_step_prefix_session(PreparedSequence &prepared,
                               std::uint64_t expected_limit) {
  CHECK(prepared.work_limit() == expected_limit);
  CHECK(prepared.completed_work() == 0U);
  CHECK_THROWS_AS(static_cast<void>(prepared.finish_completed_prefix()),
                  RunnerError);
  prepared.run(1U);
  CHECK(prepared.completed_work() == 1U);
  CHECK_THROWS_AS(static_cast<void>(prepared.finish()), RunnerError);
  return prepared.finish_completed_prefix();
}

} // namespace kamerton::test
