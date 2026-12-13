abstract type AbstractGradientRegistryEntry end
abstract type AbstractGradientRegistry{Entry} <: AbstractVector{Entry} end

# Read-only gradient ports; concrete tensor iteration and copies remain engine-owned.
function gradient_values end
function gradient_registry_descriptor end
function gradient_registry_generation end
function gradient_registry_tensor end
