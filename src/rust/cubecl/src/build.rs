//! Build-time forwarding of Cargo's compiler-selected target identity and exact compiler.

#[path = "../../runner_support/build_support/llvm_bundle.rs"]
mod llvm_bundle;
#[path = "../../runner_support/build_support/rustc_identity.rs"]
mod rustc_identity;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if std::env::var("CARGO_CFG_TARGET_FAMILY")? != "wasm" {
        llvm_bundle::verify()?;
    }
    rustc_identity::main()
}
