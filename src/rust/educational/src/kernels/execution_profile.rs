//! Closed, already-resolved execution profiles accepted by educational kernels.

/// One complete numerical route selected before an educational kernel is called.
///
/// Unlike the engine-neutral execution record, this enum cannot represent unchecked provider,
/// backend, target, device, mode, data-type, or materialization identities. A future protocol
/// mapper may resolve those fields into one of these two profiles, but kernels accept only this
/// closed value.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EducationalExecutionProfile {
    /// Required fp32 master, compute, accumulation, and storage with no materialization.
    Binary32Diagnostic,
    /// Required fp32 master/accumulation and bfloat16 compute/storage with no materialization.
    BFloat16Conformance,
}
