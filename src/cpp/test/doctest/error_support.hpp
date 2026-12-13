#pragma once

#include "doctest/doctest.h"

#include <string>
#include <string_view>
#include <utility>

namespace kamerton::test {

/** Execute `operation` and assert via doctest that it throws `Error` with
 * `error.code() == expected`, invoking `on_caught(error)` before checking the
 * error code. */
template <typename Error, typename Operation, typename ExpectedCode,
          typename OnCaught>
inline void require_doctest_error_code(Operation &&operation,
                                       ExpectedCode expected,
                                       std::string_view missing_message,
                                       const OnCaught &on_caught) {
  try {
    std::forward<Operation>(operation)();
  } catch (const Error &error) {
    on_caught(error);
    CHECK(error.code() == expected);
    return;
  }
  FAIL(std::string(missing_message));
}

template <typename Error, typename Operation, typename ExpectedCode>
inline void require_doctest_error_code(Operation &&operation,
                                       ExpectedCode expected,
                                       std::string_view missing_message) {
  require_doctest_error_code<Error>(std::forward<Operation>(operation),
                                    expected, missing_message,
                                    [](const Error &) {});
}

} // namespace kamerton::test
