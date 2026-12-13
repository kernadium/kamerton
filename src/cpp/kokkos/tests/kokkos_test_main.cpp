#define DOCTEST_CONFIG_IMPLEMENT
#include "doctest/doctest.h"

#include <Kokkos_Core.hpp>

int main(int argument_count, char **argument_values) {
  const Kokkos::ScopeGuard kokkos_scope(argument_count, argument_values);
  doctest::Context context(argument_count, argument_values);
  return context.run();
}
