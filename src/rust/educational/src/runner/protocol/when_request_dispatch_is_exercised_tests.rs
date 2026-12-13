use kamerton_contracts::v1::{ArtifactReference, EngineRequest, OutputDeclaration};
use rstest::rstest;

use crate::kernels::EducationalExecutionProfile;

use super::{
    super::{
        DispatchRoute, DispatchSelection, ExecutionIdentityField, RequestDispatchError,
        dispatch as execute_dispatch,
    },
    dispatch_test_support::{
        CapabilitiesMutation, SelftestMutation, SemanticMutation, empty_object, exact_execution,
        input, mutated_execution, request_with, valid_request, valid_request_values,
    },
};

fn dispatch(request: &EngineRequest) -> Result<DispatchSelection, RequestDispatchError> {
    execute_dispatch(request, |selection| selection)
}

#[test]
fn should_execute_handler_when_dispatch_is_admitted() {
    // Given: an admitted request and one handler that records its exact reached route.
    let request = valid_request("forward", EducationalExecutionProfile::Binary32Diagnostic);
    let mut reached = None;

    // When: dispatch completes admission and invokes the operation handler.
    let observed = execute_dispatch(&request, |selection| {
        reached = Some(selection.route());
        "executed"
    });

    // Then: the handler runs exactly once and its result crosses the dispatch boundary.
    assert_eq!(observed, Ok("executed"));
    assert_eq!(reached, Some(DispatchRoute::Forward));
}

#[test]
fn should_not_execute_handler_when_dispatch_is_refused() {
    // Given: an unsupported verb and a handler whose invocation would be observable.
    let request = valid_request("batch", EducationalExecutionProfile::Binary32Diagnostic);
    let mut executed = false;

    // When: dispatch refuses the request before operation execution.
    let observed = execute_dispatch(&request, |_| executed = true);

    // Then: the handler is not invoked and the exact admission refusal is retained.
    assert_eq!(observed, Err(RequestDispatchError::UnsupportedVerb));
    assert!(!executed);
}

#[rstest]
#[case::capabilities("capabilities", DispatchRoute::Capabilities)]
#[case::initialize("init", DispatchRoute::Initialize)]
#[case::forward("forward", DispatchRoute::Forward)]
#[case::backward("backward", DispatchRoute::Backward)]
#[case::backward_from_cache("backward-from-cache", DispatchRoute::BackwardFromCache)]
#[case::apply_optimizer("apply-optimizer", DispatchRoute::ApplyOptimizer)]
#[case::train_step("train-step", DispatchRoute::TrainStep)]
#[case::train("train", DispatchRoute::Train)]
#[case::inspect("inspect", DispatchRoute::Inspect)]
#[case::reset_neurons("reset-neurons", DispatchRoute::ResetNeurons)]
#[case::dump_activations("dump-activations", DispatchRoute::DumpActivations)]
#[case::selftest("selftest", DispatchRoute::Selftest)]
fn should_select_exact_route_when_frozen_ordinary_verb_is_dispatched(
    #[case] verb: &str,
    #[case] expected: DispatchRoute,
) {
    // Given: one request for a current PROTOCOL-001 ordinary verb.
    let request = valid_request(verb, EducationalExecutionProfile::Binary32Diagnostic);

    // When: semantic dispatch selects the implementation-local route.
    let observed = dispatch(&request);

    // Then: the typed route and resolved profile retain the exact requested identities.
    assert_eq!(
        observed.as_ref().map(|selection| selection.route()),
        Ok(expected)
    );
    assert_eq!(expected.verb(), verb);
    assert_eq!(
        expected.route_id(super::dispatch::ROUTE_ENGINE_ID).as_ref(),
        format!("rust_educational.{verb}")
    );
    assert_eq!(
        observed.map(|selection| selection.resolved_execution()),
        Ok(EducationalExecutionProfile::Binary32Diagnostic)
    );
}

#[rstest]
#[case::uppercase("Forward")]
#[case::trailing_space("forward ")]
#[case::batch_envelope("batch")]
#[case::kernel_name("matrix_multiplication")]
#[case::unknown("unknown")]
#[case::unknown_hyphenated_a("unknown-verb-a")]
#[case::unknown_hyphenated_b("unknown-verb-b")]
fn should_refuse_dispatch_when_verb_is_not_in_frozen_denominator(#[case] verb: &str) {
    // Given: a structurally complete request whose verb is not one frozen ordinary verb.
    let request = valid_request(verb, EducationalExecutionProfile::Binary32Diagnostic);

    // When: dispatch performs exact case-sensitive route selection.
    let observed = dispatch(&request);

    // Then: no operation route is selected.
    assert_eq!(observed, Err(RequestDispatchError::UnsupportedVerb));
}

#[rstest]
#[case::binary32(
    EducationalExecutionProfile::Binary32Diagnostic,
    EducationalExecutionProfile::Binary32Diagnostic
)]
#[case::bfloat16(
    EducationalExecutionProfile::BFloat16Conformance,
    EducationalExecutionProfile::BFloat16Conformance
)]
fn should_resolve_profile_when_complete_execution_identity_matches(
    #[case] requested: EducationalExecutionProfile,
    #[case] expected: EducationalExecutionProfile,
) {
    // Given: one request carrying every field of an admitted execution row.
    let request = valid_request("forward", requested);

    // When: dispatch resolves the closed execution configuration.
    let observed = dispatch(&request);

    // Then: the result contains the exact internal profile rather than unchecked strings.
    assert_eq!(
        observed.map(|selection| selection.resolved_execution()),
        Ok(expected)
    );
}

#[rstest]
#[case::engine(ExecutionIdentityField::EngineId)]
#[case::backend(ExecutionIdentityField::BackendId)]
#[case::provider(ExecutionIdentityField::ProviderId)]
#[case::configuration(ExecutionIdentityField::ConfigurationId)]
#[case::target(ExecutionIdentityField::TargetId)]
#[case::device(ExecutionIdentityField::DeviceId)]
#[case::master_dtype(ExecutionIdentityField::MasterDataType)]
#[case::compute_dtype(ExecutionIdentityField::ComputeDataType)]
#[case::accumulation_dtype(ExecutionIdentityField::AccumulationDataType)]
#[case::storage_dtype(ExecutionIdentityField::StorageDataType)]
#[case::materialization(ExecutionIdentityField::MaterializationPermission)]
fn should_refuse_dispatch_when_execution_identity_field_is_changed(
    #[case] field: ExecutionIdentityField,
) {
    // Given: an otherwise exact fp32 request with one contradictory execution field.
    let mut values = valid_request_values(
        "capabilities",
        EducationalExecutionProfile::Binary32Diagnostic,
    );
    values.requested_execution = mutated_execution(field);
    let request = EngineRequest::new(values);

    // When: dispatch authenticates the complete configuration row.
    let observed = dispatch(&request);

    // Then: the exact field is refused without substituting another route.
    assert_eq!(
        observed,
        Err(RequestDispatchError::UnsupportedExecutionIdentity(field))
    );
}

#[rstest]
#[case::foreign_protocol(
    SemanticMutation::ForeignProtocol,
    RequestDispatchError::UnsupportedProtocol
)]
#[case::uppercase_request_id(
    SemanticMutation::RequestId("Request-1"),
    RequestDispatchError::NoncanonicalRequestId
)]
#[case::empty_request_id(
    SemanticMutation::RequestId(""),
    RequestDispatchError::NoncanonicalRequestId
)]
#[case::oversized_request_id(
    SemanticMutation::OversizedRequestId,
    RequestDispatchError::NoncanonicalRequestId
)]
#[case::empty_output_directory(
    SemanticMutation::OutputDirectory("  "),
    RequestDispatchError::EmptyOutputDirectory
)]
#[case::nonobject_configuration(
    SemanticMutation::NonobjectConfiguration,
    RequestDispatchError::ConfigurationMustBeObject
)]
#[case::substitution(
    SemanticMutation::AllowSubstitution,
    RequestDispatchError::SubstitutionNotAllowed
)]
fn should_refuse_dispatch_when_request_semantics_are_invalid(
    #[case] mutation: SemanticMutation,
    #[case] expected: RequestDispatchError,
) {
    // Given: a parsed request whose closed shape is valid but one semantic value is not.
    let mut values =
        valid_request_values("forward", EducationalExecutionProfile::Binary32Diagnostic);
    mutation.apply(&mut values);
    let request = EngineRequest::new(values);

    // When: dispatch performs semantic admission after parsing.
    let observed = dispatch(&request);

    // Then: it returns the exact typed refusal and no partial selection.
    assert_eq!(observed, Err(expected));
}

#[rstest]
#[case::nonempty_configuration(CapabilitiesMutation::NonemptyConfiguration)]
#[case::input(CapabilitiesMutation::Input)]
#[case::missing_output(CapabilitiesMutation::MissingOutput)]
#[case::extra_output(CapabilitiesMutation::ExtraOutput)]
#[case::wrong_name(CapabilitiesMutation::WrongName)]
#[case::wrong_contract(CapabilitiesMutation::WrongContract)]
#[case::wrong_media_type(CapabilitiesMutation::WrongMediaType)]
fn should_refuse_dispatch_when_capabilities_shape_is_invalid(
    #[case] mutation: CapabilitiesMutation,
) {
    // Given: a capabilities request with one mutation to its exact operation shape.
    let mut values = valid_request_values(
        "capabilities",
        EducationalExecutionProfile::Binary32Diagnostic,
    );
    mutation.apply(&mut values);
    let request = EngineRequest::new(values);

    // When: dispatch validates the capabilities route before any evidence is produced.
    let observed = dispatch(&request);

    // Then: it refuses atomically without selecting or executing the route.
    assert_eq!(
        observed,
        Err(RequestDispatchError::InvalidCapabilitiesRequest)
    );
}

#[rstest]
#[case::configuration(SelftestMutation::Configuration)]
#[case::input(SelftestMutation::Input)]
#[case::output(SelftestMutation::Output)]
fn should_refuse_dispatch_when_selftest_shape_is_invalid(#[case] mutation: SelftestMutation) {
    // Given: a selftest request with one forbidden configuration or artifact member.
    let mut values =
        valid_request_values("selftest", EducationalExecutionProfile::Binary32Diagnostic);
    mutation.apply(&mut values);
    let request = EngineRequest::new(values);

    // When: dispatch validates the selftest operation shape.
    let observed = dispatch(&request);

    // Then: the request is refused before any self-test handler can run.
    assert_eq!(observed, Err(RequestDispatchError::InvalidSelftestRequest));
}

#[test]
fn should_refuse_dispatch_when_initialize_authority_or_output_contract_is_changed() {
    // Given: init candidates with a foreign input, missing configuration, or golden output.
    let mut reordered =
        valid_request_values("init", EducationalExecutionProfile::Binary32Diagnostic);
    reordered.inputs[0] = ArtifactReference::new(
        "initialization_event".into(),
        "kamerton:golden:1.0".into(),
        "application/json".into(),
        "event.json".into(),
        "1".into(),
        "0".repeat(64).into(),
    );
    let mut empty_configuration =
        valid_request_values("init", EducationalExecutionProfile::Binary32Diagnostic);
    empty_configuration.configuration = empty_object();
    let mut golden_output =
        valid_request_values("init", EducationalExecutionProfile::Binary32Diagnostic);
    golden_output.expected_outputs[0] = OutputDeclaration::new(
        "initial_parameters".into(),
        "kamerton:golden:1.0".into(),
        "application/json".into(),
        "outputs/result.json".into(),
    );

    // When: semantic admission checks each complete operation shape.
    let observed = [reordered, empty_configuration, golden_output]
        .map(EngineRequest::new)
        .map(|request| dispatch(&request));

    // Then: all are refused before the operation can consume inputs or publish any output.
    assert!(
        observed
            .into_iter()
            .all(|result| { result == Err(RequestDispatchError::InvalidInitializeRequest) })
    );
}

#[rstest]
#[case::uppercase("Input", RequestDispatchError::NoncanonicalInputName)]
#[case::hyphen("input-one", RequestDispatchError::NoncanonicalInputName)]
fn should_refuse_dispatch_when_input_name_is_noncanonical(
    #[case] name: &str,
    #[case] expected: RequestDispatchError,
) {
    // Given: one forward request with a noncanonical input role name.
    let request = request_with(
        "forward",
        exact_execution(EducationalExecutionProfile::Binary32Diagnostic),
        empty_object(),
        vec![input(name)],
        Vec::new(),
    );

    // When: dispatch validates operation input roles.
    let observed = dispatch(&request);

    // Then: the invalid name is rejected without route selection.
    assert_eq!(observed, Err(expected));
}

#[test]
fn should_refuse_dispatch_when_input_names_are_duplicated() {
    // Given: a valid forward request whose two declarations claim one input role.
    let request = request_with(
        "forward",
        exact_execution(EducationalExecutionProfile::Binary32Diagnostic),
        empty_object(),
        vec![input("input"), input("input")],
        Vec::new(),
    );

    // When: dispatch completes the late input-inventory semantic check.
    let observed = dispatch(&request);

    // Then: no partial route selection escapes the all-or-nothing boundary.
    assert_eq!(observed, Err(RequestDispatchError::DuplicateInputName));
}

#[rstest]
#[case::contract("foreign", "application/octet-stream", "input.bin", "1", LOWER_SHA256)]
#[case::media_type(
    "kamerton:test_input:1.0",
    "APPLICATION/octet-stream",
    "input.bin",
    "1",
    LOWER_SHA256
)]
#[case::empty_path(
    "kamerton:test_input:1.0",
    "application/octet-stream",
    " ",
    "1",
    LOWER_SHA256
)]
#[case::zero_extent(
    "kamerton:test_input:1.0",
    "application/octet-stream",
    "input.bin",
    "0",
    LOWER_SHA256
)]
#[case::uppercase_digest(
    "kamerton:test_input:1.0",
    "application/octet-stream",
    "input.bin",
    "1",
    UPPER_SHA256
)]
fn should_refuse_dispatch_when_input_artifact_identity_is_noncanonical(
    #[case] contract_id: &str,
    #[case] media_type: &str,
    #[case] path: &str,
    #[case] byte_count: &str,
    #[case] sha256: &str,
) {
    // Given: one input declaration with exactly one noncanonical identity field.
    let declared = ArtifactReference::new(
        "input".into(),
        contract_id.into(),
        media_type.into(),
        path.into(),
        byte_count.into(),
        sha256.into(),
    );
    let request = request_with(
        "forward",
        exact_execution(EducationalExecutionProfile::Binary32Diagnostic),
        empty_object(),
        vec![declared],
        Vec::new(),
    );

    // When: dispatch admits pure artifact metadata before any filesystem read.
    let observed = dispatch(&request);

    // Then: caller-owned lexical invalidity remains a typed usage refusal.
    assert_eq!(
        observed,
        Err(RequestDispatchError::NoncanonicalInputArtifact)
    );
}

#[test]
fn should_refuse_dispatch_when_output_artifact_identity_is_noncanonical() {
    // Given: a complete backward request with one otherwise valid output carrying a noncanonical path.
    let mut values =
        valid_request_values("backward", EducationalExecutionProfile::Binary32Diagnostic);
    let output = &values.expected_outputs[0];
    values.expected_outputs[0] = OutputDeclaration::new(
        output.name().into(),
        output.contract_id().into(),
        output.media_type().into(),
        "outputs/result\0.tensorpack".into(),
    );
    let request = EngineRequest::new(values);

    // When: dispatch validates the complete declared output inventory.
    let observed = dispatch(&request);

    // Then: it refuses before invoking any route handler.
    assert_eq!(
        observed,
        Err(RequestDispatchError::NoncanonicalOutputArtifact)
    );
}

const LOWER_SHA256: &str = "0000000000000000000000000000000000000000000000000000000000000000";
const UPPER_SHA256: &str = "AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA";
