//! Neuron reset coordinates use the same paired Philox address value as initialization.

/// One checked collision-free normal-sampler address; admission stays in neuron_reset_address.
pub(crate) type NeuronResetAddress = crate::NormalAddress;
