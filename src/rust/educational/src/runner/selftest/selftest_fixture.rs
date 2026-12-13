//! rust_educational-owned exact route admission around authenticated family fixture transport.

use kamerton_contracts::v1::{ExecutionConfiguration, ProtocolJsonValue};
pub(in crate::runner) use kamerton_runner_support::{
    retained_array as array, retained_field as field, retained_json as json, retained_text as text,
};

pub(in crate::runner) struct FixtureInventory(
    kamerton_host_runner::selftest::fixtures::FixtureInventory,
);

impl core::ops::Deref for FixtureInventory {
    type Target = kamerton_host_runner::selftest::fixtures::FixtureInventory;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl FixtureInventory {
    pub(in crate::runner) fn load() -> Result<Self, String> {
        super::declared_selftest::build_owned_digest().map_err(|error| error.to_string())?;
        let executions = super::super::protocol::execution_resolution::admitted_executions();
        for execution in &executions {
            super::super::protocol::execution_resolution::resolve_execution(execution)
                .map_err(|error| error.to_string())?;
        }
        kamerton_host_runner::selftest::fixtures::FixtureInventory::load(
            "rust_educational",
            &executions,
        )
        .map(Self)
    }

    #[cfg(test)]
    pub(in crate::runner) fn route_rows(
        &self,
        purpose: &str,
    ) -> Result<Vec<ProtocolJsonValue>, String> {
        let rows = self.0.route_rows(purpose)?;
        if rows.len() != 2 {
            return Err(
                "rust_educational route fixture requires both admitted numeric modes".into(),
            );
        }
        Ok(rows)
    }

    pub(in crate::runner) fn applicable_rows(
        &self,
        execution: &ExecutionConfiguration,
    ) -> Result<Vec<ProtocolJsonValue>, String> {
        super::super::protocol::execution_resolution::resolve_execution(execution)
            .map_err(|error| error.to_string())?;
        self.0.applicable_rows(execution)
    }
}
