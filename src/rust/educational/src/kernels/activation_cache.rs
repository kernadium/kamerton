//! Activation-cache port between kernels and the engine-owned cache.

pub(crate) mod activation_cache_port;
#[cfg(test)]
pub(super) mod when_activation_cache_authentication_is_checked_tests;
#[cfg(test)]
pub(super) mod when_activation_cache_is_used_tests;
