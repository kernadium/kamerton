//! Stable content hashing and captured optimizer snapshot carriers across engine adapters.

use kamerton_cryptography::Sha256;

use super::{
    DiagnosticError, DiagnosticNumericMatrix, DiagnosticNumericSeries,
    DiagnosticOptimizerParameterSnapshot, ReadOnlyDiagnosticOptimizerSnapshot,
};

/// Domain-separated SHA-256 content identity builder for immutable diagnostic snapshots.
pub struct DiagnosticSnapshotIdentity {
    digest: Sha256,
}

/// Canonical element-series identity used when framing `rust_burn`'s series-wrapped digest.
pub const MATRIX_VALUES_SERIES_IDENTITY: &str = "matrix_values";

impl DiagnosticSnapshotIdentity {
    /// Starts a new domain-separated diagnostic snapshot identity digest.
    #[must_use]
    pub fn new(role: &str, configuration_sha256: &str, generation_id: &str) -> Self {
        let mut result = Self {
            digest: Sha256::new(),
        };
        result.append_text(role);
        result.append_text(configuration_sha256);
        result.append_text(generation_id);
        result
    }

    /// Appends one zero-terminated UTF-8 string field to the identity digest.
    pub fn append_text(&mut self, value: &str) {
        self.digest.update(value.as_bytes());
        self.digest.update(&[0]);
    }

    /// Appends one named numeric series with its explicit length to the identity digest.
    pub fn append_series(&mut self, identity: &str, values: &DiagnosticNumericSeries) {
        self.append_text(identity);
        self.append_u64(values.len() as u64);
        self.append_values(values);
    }

    /// Appends one named row-major numeric matrix.
    ///
    /// Supply `Some(MATRIX_VALUES_SERIES_IDENTITY)` for `rust_burn`'s series-wrapped digest framing
    /// and `None` for `rust_cubecl`'s raw matrix framing so future clean-ups do not alter snapshot digests.
    pub fn append_matrix(
        &mut self,
        identity: &str,
        values_identity: Option<&str>,
        values: &DiagnosticNumericMatrix,
    ) {
        self.append_matrix_header(identity, values);
        match values_identity {
            Some(series_identity) => self.append_series(series_identity, values.values()),
            None => self.append_values(values.values()),
        }
    }

    fn append_matrix_header(&mut self, identity: &str, values: &DiagnosticNumericMatrix) {
        self.append_text(identity);
        self.append_u64(values.row_count() as u64);
        self.append_u64(values.column_count() as u64);
    }

    /// Finalizes and returns the lowercase hexadecimal SHA-256 snapshot identity.
    #[must_use]
    pub fn finish(self) -> String {
        self.digest.finalize_hex()
    }

    fn append_values(&mut self, values: &DiagnosticNumericSeries) {
        for value in values.values() {
            self.digest.update(&value.to_bits().to_le_bytes());
        }
    }

    fn append_u64(&mut self, value: u64) {
        self.digest.update(&value.to_le_bytes());
    }
}

/// Immutable identity headers bound into one diagnostic optimizer snapshot digest.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DiagnosticOptimizerIdentity<'a> {
    /// Protocol schema role identifier for the captured optimizer snapshot.
    pub role: &'a str,
    /// Hexadecimal SHA-256 of the owning normalized configuration.
    pub configuration_sha256: &'a str,
    /// Parameter-generation lineage identifier active at capture.
    pub parameter_generation_id: &'a str,
    /// Static optimizer algorithm variant identifier.
    pub optimizer_variant_id: &'static str,
}

/// Shared immutable host-captured optimizer snapshot implementing [`ReadOnlyDiagnosticOptimizerSnapshot`].
pub struct CapturedDiagnosticOptimizerSnapshot {
    configuration_sha256: String,
    optimizer_variant_id: &'static str,
    parameter_generation_id: String,
    snapshot_identity_sha256: String,
    first_moment_codebook: Option<DiagnosticNumericSeries>,
    parameter_states: Box<[DiagnosticOptimizerParameterSnapshot]>,
}

impl CapturedDiagnosticOptimizerSnapshot {
    /// Captures immutable optimizer evidence and computes its exact role-bound SHA-256 identity.
    ///
    /// # Errors
    ///
    /// Returns [`DiagnosticError::AllocationFailed`] when bounded identity metadata cannot be reserved.
    pub fn new(
        identity: DiagnosticOptimizerIdentity<'_>,
        update_count: Option<u64>,
        first_moment_codebook: Option<DiagnosticNumericSeries>,
        parameter_states: Box<[DiagnosticOptimizerParameterSnapshot]>,
    ) -> Result<Self, DiagnosticError> {
        let DiagnosticOptimizerIdentity {
            role,
            configuration_sha256,
            parameter_generation_id,
            optimizer_variant_id,
        } = identity;
        let mut identity =
            DiagnosticSnapshotIdentity::new(role, configuration_sha256, parameter_generation_id);
        identity.append_text(optimizer_variant_id);
        if let Some(count) = update_count {
            identity.append_text(&format!("update_count:{count}"));
        }
        if let Some(codebook) = &first_moment_codebook {
            identity.append_series("signed_first_moment_codebook", codebook);
        }
        for (index, state) in parameter_states.iter().enumerate() {
            identity.append_text(if state.uses_blockwise_q8() {
                "blockwise_q8"
            } else {
                "binary32"
            });
            identity.append_series(&format!("first:{index}"), state.first_moment());
            identity.append_series(&format!("second:{index}"), state.second_moment());
            identity.append_series(
                &format!("first_beta_product:{index}"),
                state.first_beta_product(),
            );
            identity.append_series(
                &format!("second_beta_product:{index}"),
                state.second_beta_product(),
            );
        }
        Ok(Self {
            configuration_sha256: copy_text(configuration_sha256)?,
            optimizer_variant_id,
            parameter_generation_id: copy_text(parameter_generation_id)?,
            snapshot_identity_sha256: identity.finish(),
            first_moment_codebook,
            parameter_states,
        })
    }
}

impl ReadOnlyDiagnosticOptimizerSnapshot for CapturedDiagnosticOptimizerSnapshot {
    fn configuration_sha256(&self) -> &str {
        &self.configuration_sha256
    }

    fn optimizer_variant_id(&self) -> &str {
        self.optimizer_variant_id
    }

    fn parameter_generation_id(&self) -> &str {
        &self.parameter_generation_id
    }

    fn snapshot_identity_sha256(&self) -> &str {
        &self.snapshot_identity_sha256
    }

    fn first_moment_codebook(&self) -> Option<&DiagnosticNumericSeries> {
        self.first_moment_codebook.as_ref()
    }

    fn parameter_state(
        &self,
        parameter_index: usize,
    ) -> Option<&DiagnosticOptimizerParameterSnapshot> {
        self.parameter_states.get(parameter_index)
    }
}

fn copy_text(value: &str) -> Result<String, DiagnosticError> {
    let mut copied = String::new();
    copied
        .try_reserve_exact(value.len())
        .map_err(|_| DiagnosticError::AllocationFailed)?;
    copied.push_str(value);
    Ok(copied)
}

/// Defines a backend-owned immutable engine-and-optimizer diagnostic snapshot pair wrapper.
#[macro_export]
macro_rules! define_diagnostic_snapshot_pair {
    (
        $(#[$meta:meta])*
        $visibility:vis struct $PairName:ident($EngineType:ty);
    ) => {
        $(#[$meta])*
        $visibility struct $PairName {
            engine: $EngineType,
            optimizer: $crate::CapturedDiagnosticOptimizerSnapshot,
        }

        impl $PairName {
            /// Borrows this snapshot pair as the shared closed diagnostic inspection request.
            #[must_use]
            pub fn inspection_request<'snapshot>(
                &'snapshot self,
                configuration: &'snapshot ::kamerton_configuration::AdmittedConfiguration,
            ) -> $crate::DiagnosticInspectionRequest<'snapshot> {
                $crate::DiagnosticInspectionRequest::new(
                    configuration,
                    &self.engine as &dyn $crate::ReadOnlyDiagnosticEngineSnapshot,
                    Some(&self.optimizer as &dyn $crate::ReadOnlyDiagnosticOptimizerSnapshot),
                )
            }

            /// Returns the authenticated engine-snapshot identity.
            #[must_use]
            pub fn engine_snapshot_identity_sha256(&self) -> &str {
                $crate::ReadOnlyDiagnosticEngineSnapshot::snapshot_identity_sha256(&self.engine)
            }

            /// Returns the authenticated optimizer-snapshot identity.
            #[must_use]
            pub fn optimizer_snapshot_identity_sha256(&self) -> &str {
                $crate::ReadOnlyDiagnosticOptimizerSnapshot::snapshot_identity_sha256(
                    &self.optimizer,
                )
            }
        }
    };
}
