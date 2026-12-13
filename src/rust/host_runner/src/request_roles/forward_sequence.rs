//! Ordinary input cycles of a forward sequence; no clocks, execution selection or numerical work.

use super::RequestDispatchError;
use super::canonical_count::{CanonicalCountError, decode_canonical_count};
use crate::{operation_error::OperationFailure, training_state::reference};
use kamerton_contracts::v1::{
    ArtifactReference, ENGINE_PROTOCOL_CONTRACT_ID, EngineRequest, MAXIMUM_CYCLIC_TRAIN_PAIRS,
};
use kamerton_runner_support::ordinary_session::SessionWorkMode;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashSet};

/// Protocol-owned JSON work-control role, never a measurement request.
pub const CONTROL_ROLE: &str = "forward_sequence_control";
/// Conservative K allowance: (MEAS4096 files - six shared inputs) / two.
pub const MAXIMUM_INPUTS: usize = MAXIMUM_CYCLIC_TRAIN_PAIRS;
/// Actual-forward limit, independent of the input-file count.
pub const MAXIMUM_FORWARD_COUNT: usize = 4096;

/// Admitted scalar work control; it never owns inputs, native state or a completion counter.
#[derive(Clone, Copy)]
pub struct ForwardWork {
    limit: usize,
    mode: SessionWorkMode,
}

impl ForwardWork {
    /// Decodes the same authenticated control with the route's explicit completion domain.
    /// # Errors
    /// Refuses noncanonical control, invalid K or a declared value outside this mode's bounds.
    pub fn decode(
        bytes: &[u8],
        input_count: usize,
        mode: SessionWorkMode,
    ) -> Result<Self, RequestDispatchError> {
        Ok(Self {
            limit: bounded_forward_count(bytes, input_count, mode)?,
            mode,
        })
    }

    /// Returns only an allowance, not a request to allocate or execute this many forwards.
    #[must_use]
    pub const fn limit(self) -> usize {
        self.limit
    }

    /// Requires actual native completions to witness the exact run or permitted positive prefix.
    #[must_use]
    pub fn permits_finish(self, completed: usize, native_completed: u64) -> bool {
        native_completed == completed as u64 && self.mode.permits_finish(completed, self.limit)
    }
}

/// Poison-before-work prefix state tracker shared by all four engines' prepared forward owners.
#[derive(Clone, Copy)]
pub struct ForwardPrefixTracker {
    work: ForwardWork,
    completed: usize,
    closed: bool,
}

impl ForwardPrefixTracker {
    /// Creates an open prefix tracker bound to one decoded work control.
    #[must_use]
    pub const fn new(work: ForwardWork) -> Self {
        Self {
            work,
            completed: 0,
            closed: false,
        }
    }

    /// Returns the admitted work allowance without sizing allocation or work.
    #[must_use]
    pub const fn work_limit(&self) -> usize {
        self.work.limit()
    }

    /// Returns the number of committed actual forward completions recorded by this tracker.
    #[must_use]
    pub const fn completed(&self) -> usize {
        self.completed
    }

    /// Poisons before numerical work, executes the next admitted prefix, and verifies completion.
    ///
    /// # Errors
    /// Refuses closed/inconsistent state, invalid range bounds, or numerical/completion failures.
    pub fn run_prefix<Owner, Input, Output, Failure>(
        &mut self,
        owner: &mut Owner,
        batches: &[Input],
        count: usize,
        forward: impl FnMut(&mut Owner, &Input) -> Result<Output, Failure>,
        completed: impl Fn(&Owner) -> u64,
    ) -> Result<(Output, u64), OperationFailure>
    where
        Failure: Into<OperationFailure>,
    {
        if self.closed || completed(owner) != self.completed as u64 {
            return Err(OperationFailure::failed(
                "prepared prediction owner is closed or inconsistent",
            ));
        }
        // Poison before numerical work: a partly completed prefix can never be retried.
        self.closed = true;
        let output = run_admitted_range(
            owner,
            batches,
            self.work,
            self.completed,
            count,
            forward,
            &completed,
        )?;
        self.completed += count;
        let observed = completed(owner);
        if observed != self.completed as u64 {
            return Err(OperationFailure::failed(
                "prepared prediction completion prefix differs",
            ));
        }
        self.closed = false;
        Ok((output, observed))
    }

    /// Verifies that the owner is open and its native completion count permits `FINISH`, then closes.
    ///
    /// # Errors
    /// Refuses poisoned, incomplete, or mismatched completion state.
    pub fn close_for_finish(&mut self, native_completed: u64) -> Result<(), OperationFailure> {
        if self.closed || !self.work.permits_finish(self.completed, native_completed) {
            return Err(OperationFailure::failed(
                "prepared prediction FINISH requires complete live owner",
            ));
        }
        self.closed = true;
        Ok(())
    }
}

/// Returns whether any reserved resident-sequence role is present, including malformed mixes.
#[must_use]
pub fn is_sequence(request: &EngineRequest) -> bool {
    request
        .inputs()
        .iter()
        .any(|input| input.name() == CONTROL_ROLE || input.name().starts_with("step_"))
}

/// Authenticates work control before any model or numerical input file is read.
/// Nonsequence requests perform no I/O.
pub fn authenticate_control(
    request_path: &std::path::Path,
    request: &EngineRequest,
) -> Result<Option<usize>, OperationFailure> {
    authenticate_bounded_control(request_path, request, SessionWorkMode::Exact)
}

/// Authenticates a forward-session maximum before any model or numerical input is read.
pub(super) fn authenticate_session_control(
    request_path: &std::path::Path,
    request: &EngineRequest,
) -> Result<Option<usize>, OperationFailure> {
    authenticate_bounded_control(request_path, request, SessionWorkMode::PositivePrefix)
}

/// Authenticates ordinary memory forward control before model budgeting or parameter capture.
/// # Errors
/// Preserves file-control role, extent, digest, canonical JSON and exact-work bounds.
pub fn authenticate_memory_control(
    request: &EngineRequest,
    supplied: &[(&str, &[u8])],
) -> Result<Option<usize>, OperationFailure> {
    authenticate_control_with(request, SessionWorkMode::Exact, |declared| {
        let mut controls = supplied.iter().filter(|(name, _)| *name == CONTROL_ROLE);
        let (Some((_, bytes)), None) = (controls.next(), controls.next()) else {
            return Err(OperationFailure::io(
                "forward control authentication failed",
            ));
        };
        kamerton_runner_support::authenticate_memory_input(declared, bytes)
            .map_err(|_| OperationFailure::io("forward control authentication failed"))?;
        Ok(Cow::Borrowed(*bytes))
    })
}

fn authenticate_bounded_control(
    request_path: &std::path::Path,
    request: &EngineRequest,
    mode: SessionWorkMode,
) -> Result<Option<usize>, OperationFailure> {
    authenticate_control_with(request, mode, |declared| {
        kamerton_runner_support::authenticate_input(request_path, declared)
            .map(Cow::Owned)
            .map_err(|_| OperationFailure::io("forward control authentication failed"))
    })
}

fn authenticate_control_with<'bytes>(
    request: &EngineRequest,
    mode: SessionWorkMode,
    load: impl FnOnce(&ArtifactReference) -> Result<Cow<'bytes, [u8]>, OperationFailure>,
) -> Result<Option<usize>, OperationFailure> {
    if request.verb() != "forward" || !is_sequence(request) {
        return Ok(None);
    }
    let sources = sources(request).map_err(OperationFailure::usage)?;
    let control = load(reference(request, CONTROL_ROLE)?)?;
    bounded_forward_count(&control, sources.len(), mode)
        .map(Some)
        .map_err(OperationFailure::usage)
}

/// Performs bounded borrowed-input cycles and checks actual owner completions, never intended work.
/// The engine supplies the numerical call and its production completion witness.
pub fn run_cycles<Owner, Input, Output, Failure>(
    owner: &mut Owner,
    batches: &[Input],
    count: usize,
    forward: impl FnMut(&mut Owner, &Input) -> Result<Output, Failure>,
    completed: impl Fn(&Owner) -> u64,
) -> Result<Output, OperationFailure>
where
    Failure: Into<OperationFailure>,
{
    if batches.is_empty() || count < batches.len() || count > MAXIMUM_FORWARD_COUNT {
        return Err(OperationFailure::failed(
            "admitted resident cycle bounds differ",
        ));
    }
    run_cycle_range(owner, batches, count, 0, count, forward, completed)
}

/// Executes a chunk of the originally admitted finite cycle without resetting its input cursor.
/// Unlike a complete cycle, one chunk may be shorter than the distinct-input count.
/// # Errors
/// Refuses invalid original totals/ranges and missing actual owner completions.
pub fn run_cycle_range<Owner, Input, Output, Failure>(
    owner: &mut Owner,
    batches: &[Input],
    admitted_total: usize,
    offset: usize,
    count: usize,
    forward: impl FnMut(&mut Owner, &Input) -> Result<Output, Failure>,
    completed: impl Fn(&Owner) -> u64,
) -> Result<Output, OperationFailure>
where
    Failure: Into<OperationFailure>,
{
    run_admitted_range(
        owner,
        batches,
        ForwardWork {
            limit: admitted_total,
            mode: SessionWorkMode::Exact,
        },
        offset,
        count,
        forward,
        completed,
    )
}

/// Executes only the actual RUN prefix under its admitted mode; the maximum never sizes work.
/// # Errors
/// Refuses invalid K, range/allowance and missing actual native completions.
pub fn run_admitted_range<Owner, Input, Output, Failure>(
    owner: &mut Owner,
    batches: &[Input],
    work: ForwardWork,
    offset: usize,
    count: usize,
    mut forward: impl FnMut(&mut Owner, &Input) -> Result<Output, Failure>,
    completed: impl Fn(&Owner) -> u64,
) -> Result<Output, OperationFailure>
where
    Failure: Into<OperationFailure>,
{
    if batches.is_empty()
        || batches.len() > MAXIMUM_INPUTS
        || work.limit < batches.len()
        || work.limit > work.mode.maximum()
        || count == 0
        || offset.checked_add(count).is_none_or(|end| end > work.limit)
    {
        return Err(OperationFailure::failed(
            "admitted resident range bounds differ",
        ));
    }
    let before = completed(owner);
    let mut output = None;
    for ordinal in offset..offset + count {
        output = Some(forward(owner, &batches[ordinal % batches.len()]).map_err(Into::into)?);
    }
    if completed(owner).checked_sub(before) != Some(count as u64) {
        return Err(OperationFailure::failed(
            "resident actual forward count differs",
        ));
    }
    output.ok_or_else(|| OperationFailure::failed("resident forward output absent"))
}

/// Admits complete contiguous distinct input identities before any tensor is loaded.
///
/// # Errors
/// Refuses foreign/duplicate roles, repeated input identities, bounds or output inventory.
pub fn sources(request: &EngineRequest) -> Result<Vec<&ArtifactReference>, RequestDispatchError> {
    let mut ordered = BTreeMap::new();
    let mut names = HashSet::new();
    let mut identities = HashSet::new();
    for artifact in request.inputs() {
        if !names.insert(artifact.name()) {
            return Err(invalid("duplicate forward sequence role"));
        }
        let ordinal = step_ordinal(artifact.name())?;
        require_input_identity(artifact, ordinal.is_some())?;
        if let Some(ordinal) = ordinal {
            if !identities.insert((artifact.byte_count(), artifact.sha256())) {
                return Err(invalid(
                    "forward sequence input identities must be distinct",
                ));
            }
            ordered.insert(ordinal, artifact);
        }
    }
    require_state_inventory(&names)?;
    if ordered.is_empty()
        || ordered.len() > MAXIMUM_INPUTS
        || ordered.keys().copied().ne(0..ordered.len())
    {
        return Err(invalid(
            "forward sequence requires bounded contiguous inputs",
        ));
    }
    require_outputs(request)?;
    Ok(ordered.into_values().collect())
}

fn step_ordinal(name: &str) -> Result<Option<usize>, RequestDispatchError> {
    match name {
        "parameters" | CONTROL_ROLE | "parameter_state_report" | "last_reset_event" => Ok(None),
        name => kamerton_contracts::v1::train_step_role(name)
            .filter(|(_, is_input)| *is_input)
            .and_then(|(ordinal, _)| ordinal.parse::<usize>().ok().map(Some))
            .ok_or(invalid(
                "forward sequence requires exact eight-digit input roles",
            )),
    }
}

fn require_input_identity(
    artifact: &ArtifactReference,
    step: bool,
) -> Result<(), RequestDispatchError> {
    let (contract, media) = if artifact.name() == CONTROL_ROLE {
        (ENGINE_PROTOCOL_CONTRACT_ID, "application/json")
    } else {
        super::forward_request::input_contract(if step { "input" } else { artifact.name() })?
    };
    if artifact.contract_id() != contract || artifact.media_type() != media {
        return Err(invalid("forward sequence input contract/media differs"));
    }
    Ok(())
}

fn require_state_inventory(names: &HashSet<&str>) -> Result<(), RequestDispatchError> {
    if !names.contains("parameters")
        || !names.contains(CONTROL_ROLE)
        || !super::forward_request::parameter_authority_complete(|role| names.contains(role))
    {
        return Err(invalid(
            "forward sequence requires control and complete weight authority",
        ));
    }
    Ok(())
}

fn require_outputs(request: &EngineRequest) -> Result<(), RequestDispatchError> {
    let outputs = request.expected_outputs();
    if outputs.len() != 1
        || outputs[0].name() != "output"
        || outputs[0].contract_id() != kamerton_tensorpack::CONTRACT_ID
        || outputs[0].media_type() != kamerton_tensorpack::MEDIA_TYPE
    {
        return Err(invalid("forward sequence requires only its final output"));
    }
    Ok(())
}

/// Decodes the exact authenticated canonical work control before model/data materialization.
///
/// # Errors
/// Refuses unknown schema/fields, noncanonical JSON and noninteger/out-of-bound counts.
pub fn forward_count(bytes: &[u8], input_count: usize) -> Result<usize, RequestDispatchError> {
    bounded_forward_count(bytes, input_count, SessionWorkMode::Exact)
}

fn bounded_forward_count(
    bytes: &[u8],
    input_count: usize,
    mode: SessionWorkMode,
) -> Result<usize, RequestDispatchError> {
    if !(1..=MAXIMUM_INPUTS).contains(&input_count) {
        return Err(invalid(match mode {
            SessionWorkMode::Exact => {
                "forward control requires canonical schema and K <= count <= 4096"
            }
            SessionWorkMode::PositivePrefix => {
                "forward control requires canonical schema and K <= maximum <= 2147483647"
            }
        }));
    }
    decode_canonical_count(
        bytes,
        "kamerton.forward-sequence-control/v1",
        "forward_count",
        input_count,
        mode.maximum(),
    )
    .map_err(|error| {
        invalid(match error {
            CanonicalCountError::InvalidJson => "invalid forward sequence control JSON",
            CanonicalCountError::NotObject => "forward sequence control must be an object",
            CanonicalCountError::NonIntegerCount => "forward count must be an integer",
            CanonicalCountError::OutOfDomain => match mode {
                SessionWorkMode::Exact => {
                    "forward control requires canonical schema and K <= count <= 4096"
                }
                SessionWorkMode::PositivePrefix => {
                    "forward control requires canonical schema and K <= maximum <= 2147483647"
                }
            },
        })
    })
}

fn invalid(message: &'static str) -> RequestDispatchError {
    RequestDispatchError::InvalidForwardRequest(message)
}

#[cfg(test)]
mod when_actual_cycles_are_checked_tests;
#[cfg(test)]
mod when_forward_sequence_is_admitted_tests;
