//! Self-test (`selftest`).

pub(super) mod declared_selftest;
#[cfg(test)]
pub(super) mod declared_selftest_test_support;
pub(super) mod selftest_application;
pub(super) mod selftest_case;
pub(super) mod selftest_common;
pub(super) mod selftest_execution;
pub(super) mod selftest_fixture;
pub(super) mod selftest_graph;
pub(super) mod selftest_optimizer;
#[cfg(test)]
pub(super) mod when_common_selftest_inventory_is_read_tests;
#[cfg(test)]
pub(super) mod when_declared_selftest_is_expanded_tests;
