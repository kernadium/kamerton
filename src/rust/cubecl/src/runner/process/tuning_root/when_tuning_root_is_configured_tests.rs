//! CubeCL's environment database moves into the declared root and nowhere else.

use super::*;

#[test]
fn should_keep_the_cubecl_environment_in_the_declared_root_when_a_store_is_named() {
    // Given: the rust_cubecl root inside a named tuning store.
    let root = Path::new("/kamerton-tuning-store").join(CUBECL_TUNING_ROOT);
    // When: the engine builds the CubeCL configuration it installs for that root.
    let configuration = configuration_in(&root);
    // Then: CubeCL resolves its environment database directory to exactly that root.
    assert_eq!(configuration.environment.path.root(), root);
}
