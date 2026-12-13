#pragma once

// Vendored doctest 2.4.11 (SHA-256 pinned in spec/cpp-package-layout.json)
// includes <ciso646> under Clang solely to probe _LIBCPP_VERSION. On libstdc++
// 16 in C++20+, <ciso646> emits `#warning` whenever __DEPRECATED is defined,
// and Clang diagnoses `#warning` even from -isystem headers. Temporarily
// undefining __DEPRECATED across only the vendored doctest include silences
// that single header without disabling -W#warnings (-Wno-cpp) anywhere else.
#ifdef __clang__
#pragma push_macro("__DEPRECATED")
#undef __DEPRECATED
#endif
#include "../../vendor/doctest/doctest.h"
#ifdef __clang__
#pragma pop_macro("__DEPRECATED")
#endif
