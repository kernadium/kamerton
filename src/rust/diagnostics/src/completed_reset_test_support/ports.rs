//! Fixed read-only source and replay ports for behavior tests.

use std::cell::Cell;

use super::super::{
    CompletedResetMaterialReplay, CompletedResetMaterialReplayRequest, CompletedResetMaterialSlice,
    CompletedResetMomentKind, CompletedResetMomentSnapshot, CompletedResetQ8Replay,
    CompletedResetQ8ReplayRequest, CompletedResetSnapshotSource, CompletedResetStateSnapshot,
    CompletedResetValidation, CompletedResetValidationRequest, CompletedResetValidationRule,
    DiagnosticError, validate_completed_reset,
};
use super::fixture::CompletedResetFixture;

pub(crate) struct FixedSnapshotSource {
    snapshot: Option<CompletedResetStateSnapshot>,
    error: Option<DiagnosticError>,
    calls: Cell<usize>,
}

impl FixedSnapshotSource {
    pub(crate) fn present(snapshot: CompletedResetStateSnapshot) -> Self {
        Self {
            snapshot: Some(snapshot),
            error: None,
            calls: Cell::new(0),
        }
    }

    pub(crate) fn missing() -> Self {
        Self {
            snapshot: None,
            error: None,
            calls: Cell::new(0),
        }
    }

    pub(crate) fn failing(error: DiagnosticError) -> Self {
        Self {
            snapshot: None,
            error: Some(error),
            calls: Cell::new(0),
        }
    }

    pub(crate) fn call_count(&self) -> usize {
        self.calls.get()
    }
}

impl CompletedResetSnapshotSource for FixedSnapshotSource {
    fn capture_authenticated(
        &self,
    ) -> Result<Option<CompletedResetStateSnapshot>, DiagnosticError> {
        self.calls.set(self.calls.get() + 1);
        if let Some(error) = self.error {
            return Err(error);
        }
        Ok(self.snapshot.clone())
    }
}

pub(crate) struct FixedMaterialReplay {
    material: Option<Vec<CompletedResetMaterialSlice>>,
    calls: Cell<usize>,
}

impl FixedMaterialReplay {
    pub(crate) fn present(material: Vec<CompletedResetMaterialSlice>) -> Self {
        Self {
            material: Some(material),
            calls: Cell::new(0),
        }
    }

    pub(crate) fn missing() -> Self {
        Self {
            material: None,
            calls: Cell::new(0),
        }
    }

    pub(crate) fn call_count(&self) -> usize {
        self.calls.get()
    }
}

impl CompletedResetMaterialReplay for FixedMaterialReplay {
    fn replay(
        &self,
        _: CompletedResetMaterialReplayRequest<'_>,
    ) -> Result<Option<Vec<CompletedResetMaterialSlice>>, DiagnosticError> {
        self.calls.set(self.calls.get() + 1);
        Ok(self.material.clone())
    }
}

enum Q8ReplayMode {
    FromAfter(Box<CompletedResetStateSnapshot>),
    Missing,
    Fixed(CompletedResetMomentSnapshot),
}

pub(crate) struct FixedQ8Replay {
    mode: Q8ReplayMode,
    calls: Cell<usize>,
}

impl FixedQ8Replay {
    pub(crate) fn from_after(after: CompletedResetStateSnapshot) -> Self {
        Self {
            mode: Q8ReplayMode::FromAfter(Box::new(after)),
            calls: Cell::new(0),
        }
    }

    pub(crate) fn missing() -> Self {
        Self {
            mode: Q8ReplayMode::Missing,
            calls: Cell::new(0),
        }
    }

    pub(crate) fn fixed(moment: CompletedResetMomentSnapshot) -> Self {
        Self {
            mode: Q8ReplayMode::Fixed(moment),
            calls: Cell::new(0),
        }
    }

    pub(crate) fn call_count(&self) -> usize {
        self.calls.get()
    }
}

impl CompletedResetQ8Replay for FixedQ8Replay {
    fn replay(
        &self,
        request: CompletedResetQ8ReplayRequest<'_>,
    ) -> Result<Option<CompletedResetMomentSnapshot>, DiagnosticError> {
        self.calls.set(self.calls.get() + 1);
        match &self.mode {
            Q8ReplayMode::FromAfter(after) => Ok(moment_from_after(after, &request).cloned()),
            Q8ReplayMode::Missing => Ok(None),
            Q8ReplayMode::Fixed(moment) => Ok(Some(moment.clone())),
        }
    }
}

fn moment_from_after<'snapshot>(
    after: &'snapshot CompletedResetStateSnapshot,
    request: &CompletedResetQ8ReplayRequest<'_>,
) -> Option<&'snapshot CompletedResetMomentSnapshot> {
    let parameter = after
        .parameters()
        .iter()
        .find(|candidate| candidate.canonical_name() == request.parameter().canonical_name())?;
    match request.moment_kind() {
        CompletedResetMomentKind::First => Some(parameter.first_moment()),
        CompletedResetMomentKind::Second => Some(parameter.second_moment()),
    }
}

pub(crate) fn validate_snapshot(
    fixture: &CompletedResetFixture,
    after_snapshot: &CompletedResetStateSnapshot,
    action_identity: &str,
    material: FixedMaterialReplay,
    q8: FixedQ8Replay,
) -> Result<CompletedResetValidation, DiagnosticError> {
    let before = FixedSnapshotSource::present(fixture.before.clone());
    let after = FixedSnapshotSource::present(after_snapshot.clone());
    validate_completed_reset(CompletedResetValidationRequest {
        configuration: &fixture.configuration,
        initialization_record: &fixture.initialization_record,
        reset_plan: &fixture.plan,
        expected_action_identity_sha256: action_identity,
        before: &before,
        after: &after,
        material_replay: &material,
        q8_replay: &q8,
    })
}

pub(crate) fn valid_material(fixture: &CompletedResetFixture) -> FixedMaterialReplay {
    FixedMaterialReplay::present(fixture.material.clone())
}

pub(crate) fn valid_q8(fixture: &CompletedResetFixture) -> FixedQ8Replay {
    FixedQ8Replay::from_after(fixture.after.clone())
}

pub(crate) fn assert_validation_rule(
    observed: Result<CompletedResetValidation, DiagnosticError>,
    expected: CompletedResetValidationRule,
) {
    assert_eq!(
        observed,
        Err(DiagnosticError::CompletedResetValidation(expected))
    );
    assert_eq!(
        expected.id(),
        DiagnosticError::CompletedResetValidation(expected).to_string()
    );
}
