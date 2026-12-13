//! Burn's CubeCL environment database moves into rust_burn's declared root and nowhere else.

use super::*;

#[test]
fn should_place_the_cubecl_environment_in_the_burn_root_when_a_store_is_named() {
    // Given: the rust_burn ROCm root inside a named tuning store.
    let store = Path::new("/kamerton-tuning-store");
    // When: the engine builds the CubeCL configuration it installs for that root.
    let configuration = configuration_in(&store.join(BURN_CUBECL_TUNING_ROOT));
    // Then: CubeCL keeps its environment database in the Burn root, not a shared CubeCL root.
    assert_eq!(
        configuration.environment.path.root(),
        store.join("burn-cubecl-autotune")
    );
}
