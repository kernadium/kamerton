"""Real native process scenarios, retaining one CLI and exact test denominator."""

from std.collections import List
from std.sys import argv
from std.testing import assert_equal, TestSuite
from kamerton_mojo.runner.native.native_files import read_file
from kamerton_mojo.runner.native.native_paths import (
    apply_default_max_gpu_memory_manager_env,
    native_cwd,
    native_environment,
)
from kamerton_mojo.runner.native.native_publication import (
    _normalize_native_failure,
)
from kamerton_mojo.runner.operation_failure import OperationFailure
from kamerton_mojo.runner.artifact.artifact_publication_types import (
    ArtifactWrite,
)
from kamerton_mojo.runner.graph.graph_snapshot import _json_value
from kamerton_mojo.runner.snapshot.snapshot_json import array, field, text
from tests.native.native_process_support import (
    _context,
    _directory,
    _read,
    _report,
    _process,
    _request_bytes,
    _write_fixture,
)
from tests.optimizer.state.optimizer_state_load_support import _hash
from tests.runner.runner_dispatch_test_support import _parse
from tests.native.native_initialization_support import (
    _exercise_native_execute_exact_native_api_and_report_parity_when_graph_init_is_requested,
    _exercise_native_execute_all_five_exact_optimizer_state_artifacts_when_training_init_is_requested,
    _exercise_shared_initialization_matches_all_typed_artifacts,
    _exercise_shared_initialization_preserves_authentication_error_order,
)
from tests.native.native_forward_support import (
    _exercise_native_execute_scalar_forward_and_preserve_outputs_when_publication_is_repeated,
    _exercise_native_commit_failure_report_without_partial_outputs_when_input_checksum_is_wrong,
)
from tests.native.native_graph_support import (
    _exercise_native_sequence_control_before_artifact_io,
    _exercise_native_publish_exact_cache_with_actual_build_identity_when_cached_forward_is_requested,
    _exercise_native_publish_native_gradients_and_build_identity_when_backward_is_requested,
)
from tests.native.native_cached_process_support import (
    _exercise_native_replay_identical_cached_gradients_when_immutable_cache_is_restored_by_fresh_processes,
    _exercise_native_preserve_cache_authority_when_producer_build_is_incompatible,
    _exercise_native_preserve_cache_authority_when_target_is_nonfinite_before_execution,
    _exercise_native_consume_cache_authority_when_finite_target_overflows_during_backward,
    _exercise_native_preserve_original_bytes_and_producer_when_fp32_or_bf16_cache_is_dumped,
)
from tests.native.native_training_process_support import (
    _exercise_native_publish_real_native_training_step_with_complete_gradient_and_state_evidence,
    _exercise_native_advance_generation_and_count_without_changing_all_frozen_parameters,
    _exercise_native_refuse_out_of_range_freeze_without_publishing_partial_training_outputs,
)
from tests.native.native_resume_training_support import (
    _exercise_native_resume_all_frozen_state_using_complete_actual_producer_without_replacing_generation,
    _exercise_native_refuse_later_all_frozen_state_without_its_parameter_producer,
    _exercise_native_preserve_adopted_later_generation_and_independent_fingerprint_in_graph_gradients,
    _exercise_native_refuse_unrelated_valid_descriptor_before_resuming_produced_state,
)
from tests.native.native_optimizer_process_support import (
    _exercise_native_match_composed_training_when_native_gradients_are_applied_in_an_isolated_process,
    _exercise_native_match_composed_all_frozen_generation_when_gradients_are_applied_separately,
    _exercise_native_refuse_authenticated_nonfinite_imported_gradients_without_partial_optimizer_outputs,
)
from tests.native.native_train_sequence_support import (
    _exercise_native_match_two_isolated_updates_when_scrambled_train_pairs_execute_in_numeric_order,
    _exercise_native_publish_no_partial_steps_or_state_when_second_train_loss_overflows,
    _exercise_native_refuse_gapped_train_grammar_before_opening_missing_artifacts,
    _exercise_native_round_trip_large_stored_fp32_loss_as_binary64_report_number,
    _exercise_native_refuse_out_of_safe_range_integer_typed_configuration_before_train_execution,
)
from tests.native.native_reset_process_support import (
    _exercise_native_publish_initial_native_reset_with_exact_omitted_key_generation_and_five_artifacts,
    _exercise_native_reset_compatible_trained_state_without_advancing_update_count,
    _exercise_native_refuse_invalid_or_noncanonical_reset_selection_without_partial_state,
)
from tests.native.native_reset_continuation_support import (
    _exercise_native_resume_direct_reset_then_preserve_its_historical_event_after_real_optimizer_updates,
    _exercise_native_refuse_reset_state_without_its_exact_retained_event_before_training,
)


def test_should_default_only_cached_backward_disposition_when_native_failure_is_unspecified() raises:
    # Given: Cached and ordinary verbs with unspecified, unchanged, or consumed failures.
    var verbs: List[String] = ["backward-from-cache", "forward"]
    var unimplemented_flags: List[Bool] = [False, True]
    for verb in verbs:
        for disposition in range(3):
            for unimplemented in unimplemented_flags:
                var exit_code = Int32(1) if unimplemented else Int32(4)
                var original = OperationFailure(
                    exit_code,
                    unimplemented,
                    "fixture_failure",
                    UInt8(disposition),
                )
                var case_id = (
                    verb
                    + ":"
                    + String(disposition)
                    + ":"
                    + String(unimplemented)
                )
                # When: The same CPU/MAX failure normalization rule runs.
                var normalized = _normalize_native_failure(verb, original)
                # Then: Only cached-backward disposition zero gains the unchanged marker.
                var expected_disposition = UInt8(disposition)
                if verb == "backward-from-cache" and disposition == 0:
                    expected_disposition = 1
                var expected = OperationFailure(
                    exit_code,
                    unimplemented,
                    "fixture_failure",
                    expected_disposition,
                )
                assert_equal(
                    normalized.cache_disposition(),
                    expected_disposition,
                    case_id,
                )
                assert_equal(normalized.exit_code(), exit_code, case_id)
                assert_equal(
                    normalized.is_unimplemented(), unimplemented, case_id
                )
                assert_equal(normalized.message(), expected.message(), case_id)
                assert_equal(
                    original.cache_disposition(), UInt8(disposition), case_id
                )


def test_should_preserve_all_artifact_bytes_when_shared_initialization_admits_graph_or_training() raises:
    # Given: Graph and OPT-STATE-001 requests with the same maximum seed as the typed API.
    # When: The shared entry prepares their artifacts privately.
    _exercise_shared_initialization_matches_all_typed_artifacts()
    # Then: Every declaration and byte agrees in order, with no invented provenance.


def test_should_refuse_seed_before_outputs_when_shared_initialization_authentication_fails() raises:
    # Given: Missing, duplicate, invalid seed identities and an adjacent invalid output closure.
    # When: The shared entry authenticates the seed before preparing outputs.
    _exercise_shared_initialization_preserves_authentication_error_order()
    # Then: Exact refusal identities/order survive, including invalid seed plus invalid outputs.


def test_should_execute_exact_native_api_and_report_parity_when_graph_init_is_requested() raises:
    # Given: One graph-only initialization request and its immutable outputs.
    # When: A fresh native process and the native API execute the same request.
    _exercise_native_execute_exact_native_api_and_report_parity_when_graph_init_is_requested()
    # Then: Every published byte, hash and byte count matches the API outputs.


def test_should_execute_all_five_exact_optimizer_state_artifacts_when_training_init_is_requested() raises:
    # Given: One OPT-STATE-001 training initialization request and five artifact declarations.
    # When: A fresh native process and the native API execute the same request.
    _exercise_native_execute_all_five_exact_optimizer_state_artifacts_when_training_init_is_requested()
    # Then: All five published artifacts and their report identities match the API outputs.


def test_should_execute_scalar_forward_and_preserve_outputs_when_publication_is_repeated() raises:
    # Given: Actual native parameter/input TensorPacks and the independently pinned scalar KAT.
    # When: One current uncached forward request is processed literally by the native executable.
    _exercise_native_execute_scalar_forward_and_preserve_outputs_when_publication_is_repeated()
    # Then: Actual output words and report bindings are exact; a second publication overwrites nothing.


def test_should_commit_failure_report_without_partial_outputs_when_input_checksum_is_wrong() raises:
    # Given: A valid current request whose captured input bytes do not match its declared SHA.
    # When: The literal native process authenticates the complete snapshot before graph execution.
    _exercise_native_commit_failure_report_without_partial_outputs_when_input_checksum_is_wrong()
    # Then: A canonical IO failure report exists, with zero outputs and no invented predicate or success.


def test_should_publish_exact_cache_with_actual_build_identity_when_cached_forward_is_requested() raises:
    # Given: Native parameters, input and target; immutable real build inputs and explicit retained source binding.
    # When: The literal executable produces its output, loss, and actual retained forward cache.
    _exercise_native_publish_exact_cache_with_actual_build_identity_when_cached_forward_is_requested()
    # Then: The exact cache bytes and actual running-image/governing identities bind the current report.


def test_should_publish_native_gradients_and_build_identity_when_backward_is_requested() raises:
    # Given: One current scalar loss request and authentic parameter/input/target files.
    # When: The literal executable performs native forward and reverse, with no autodiff delegation.
    _exercise_native_publish_native_gradients_and_build_identity_when_backward_is_requested()
    # Then: Full gradient/backward TensorPacks match native API bytes and carry actual inline producer facts.


def test_should_replay_identical_cached_gradients_when_immutable_cache_is_restored_by_fresh_processes() raises:
    # Given: One actual same-build forward producer and relocatable immutable artifacts.
    # When: Two distinct literal child processes restore the same bytes, never replaying forward internally.
    _exercise_native_replay_identical_cached_gradients_when_immutable_cache_is_restored_by_fresh_processes()
    # Then: Both full gradient/backward payloads equal ordinary native backward; cache bytes never change.


def test_should_preserve_cache_authority_when_producer_build_is_incompatible() raises:
    # Given: An immutable cache from a real producer with only its binary identity changed.
    # When: A fresh backward-from-cache process authenticates the incompatible producer.
    _exercise_native_preserve_cache_authority_when_producer_build_is_incompatible()
    # Then: Preflight refuses without consuming the retained cache authority.


def test_should_preserve_cache_authority_when_target_is_nonfinite_before_execution() raises:
    # Given: An immutable cache and a correctly encoded nonfinite fp32 target.
    # When: A fresh backward-from-cache process validates the target before numerical work.
    _exercise_native_preserve_cache_authority_when_target_is_nonfinite_before_execution()
    # Then: Preflight refuses without consuming the retained cache authority.


def test_should_consume_cache_authority_when_finite_target_overflows_during_backward() raises:
    # Given: An immutable cache and a finite maximum-fp32 target.
    # When: A fresh backward-from-cache process overflows during MSE numerical work.
    _exercise_native_consume_cache_authority_when_finite_target_overflows_during_backward()
    # Then: Execution failure consumes the cache authority without claiming successful outputs.


def test_should_preserve_original_bytes_and_producer_when_fp32_or_bf16_cache_is_dumped() raises:
    # Given: Actual fp32 and bf16 cache producers and their immutable captured bytes.
    # When: Native cache-dump processes inspect each storage grammar.
    _exercise_native_preserve_original_bytes_and_producer_when_fp32_or_bf16_cache_is_dumped()
    # Then: The original bytes and producer remain exact, including failure identity.


def test_should_publish_complete_gradient_and_state_evidence_when_native_train_step_commits() raises:
    # Given: Compatible initial state, workload operands and no frozen cohorts.
    # When: The literal native train-step process and API compose one complete update.
    _exercise_native_publish_real_native_training_step_with_complete_gradient_and_state_evidence()
    # Then: All seven outputs and mandatory gradient/state evidence agree exactly.


def test_should_advance_generation_and_count_when_all_parameters_are_frozen() raises:
    # Given: Compatible initial state with all eleven actual update cohorts frozen.
    # When: The literal native train-step process and API compose one frozen update.
    _exercise_native_advance_generation_and_count_without_changing_all_frozen_parameters()
    # Then: Parameters stay exact while the bound generation and update count advance.


def test_should_refuse_without_partial_training_outputs_when_freeze_is_out_of_range() raises:
    # Given: A fully authenticated canonical leaf selecting ordinal eleven outside the eleven-cohort plan.
    # When: The actual process admits state and validates the selection before graph execution.
    _exercise_native_refuse_out_of_range_freeze_without_publishing_partial_training_outputs()
    # Then: A current usage report contains no artifact outputs and no partial files exist.


def test_should_preserve_generation_when_all_frozen_state_resumes_with_actual_producer() raises:
    # Given: A real prior all-frozen update whose unchanged parameters remain historical initial bytes.
    # When: A fresh process authenticates all four produced state members and applies its second transaction.
    _exercise_native_resume_all_frozen_state_using_complete_actual_producer_without_replacing_generation()
    # Then: The actual previous generation is incoming; generation/count advance without changing parameter bytes.


def test_should_refuse_later_all_frozen_state_when_parameter_producer_is_missing() raises:
    # Given: A real all-frozen update, exact historical initial parameter bytes, and no producer report.
    # When: A new process receives this later state as if it were report-free initial state.
    _exercise_native_refuse_later_all_frozen_state_without_its_parameter_producer()
    # Then: It does not fall back to equal byte fingerprints or publish a next-state claim.


def test_should_preserve_generation_and_fingerprint_when_later_graph_gradients_are_produced() raises:
    # Given: Unchanged initial parameter bytes with an actual later all-frozen producer generation.
    # When: A fresh backward process adopts that producer and executes one actual forward/reverse.
    _exercise_native_preserve_adopted_later_generation_and_independent_fingerprint_in_graph_gradients()
    # Then: Its gradient snapshot keeps authoritative freshness distinct from the independent byte fingerprint.


def test_should_refuse_unrelated_valid_descriptor_when_produced_state_is_resumed() raises:
    # Given: A real later producer plus its valid initial descriptor substituted for the produced descriptor.
    # When: The fresh process authenticates all input bytes and joins their four exact produced identities.
    _exercise_native_refuse_unrelated_valid_descriptor_before_resuming_produced_state()
    # Then: Valid codec bytes are not accepted as unrelated authority; no next-state output is claimed.


def test_should_match_composed_training_when_native_gradients_are_applied_in_an_isolated_process() raises:
    # Given: Matching nonfrozen state and real native graph-produced gradients.
    # When: A graph-free optimizer process imports the authenticated gradient snapshot.
    _exercise_native_match_composed_training_when_native_gradients_are_applied_in_an_isolated_process()
    # Then: All four next-state artifacts match the composed native training step.


def test_should_match_composed_all_frozen_generation_when_gradients_are_applied_separately() raises:
    # Given: Matching all-frozen state and real native graph-produced gradients.
    # When: A graph-free optimizer process imports the authenticated gradient snapshot.
    _exercise_native_match_composed_all_frozen_generation_when_gradients_are_applied_separately()
    # Then: All four state artifacts and freshness generation match the composed step.


def test_should_refuse_without_partial_optimizer_outputs_when_imported_gradients_are_nonfinite() raises:
    # Given: Current canonical producer bindings and a complete CRC-valid gradient pack containing a NaN word.
    # When: The graph-free native consumer authenticates its physical inventory and exact FP32 words.
    _exercise_native_refuse_authenticated_nonfinite_imported_gradients_without_partial_optimizer_outputs()
    # Then: No successful state/evidence or partial output is published.


def test_should_match_two_isolated_updates_when_scrambled_train_pairs_execute_in_numeric_order() raises:
    # Given: Identical native initial state and two paired steps in reverse transport array order.
    # When: A single real train process composes both native transitions privately.
    _exercise_native_match_two_isolated_updates_when_scrambled_train_pairs_execute_in_numeric_order()
    # Then: Four final artifacts exactly match two isolated updates; inline ordinals and generation links are contiguous.


def test_should_publish_no_partial_steps_or_state_when_second_train_loss_overflows() raises:
    # Given: One finite native step followed by a finite maximum target that overflows the second MSE loss.
    # When: The single actual train request advances only private intermediate state before nonfinite failure.
    _exercise_native_publish_no_partial_steps_or_state_when_second_train_loss_overflows()
    # Then: Its failure report exposes no adopted steps, update evidence or next-state artifacts.


def test_should_refuse_before_artifact_io_when_train_grammar_is_gapped() raises:
    # Given: Roles 00000000/00000002 and a missing input path whose I/O error must not win over grammar.
    # When: The native train consumer admits the contiguous paired-step grammar.
    _exercise_native_refuse_gapped_train_grammar_before_opening_missing_artifacts()
    # Then: Usage refusal wins before artifact I/O and no successful output is claimed.


def test_should_round_trip_binary64_report_number_when_stored_fp32_loss_is_large() raises:
    # Given: Exact 1e9 FP32 targets; the stored MSE is 0x5D5E0B6B with the independent ECMAScript spelling below.
    # When: Real native loss stores, exact binary64 widening, Ryu emission and canonical report reparse run together.
    _exercise_native_round_trip_large_stored_fp32_loss_as_binary64_report_number()
    # Then: An integral number spelling above 2**53 remains lawful floating-point evidence.


def test_should_refuse_before_train_execution_when_integer_configuration_exceeds_safe_range() raises:
    # Given: The floating-evidence writer accepts binary64 numbers, but block_count is still an integer-typed field.
    # When: The native train consumer validates typed configuration before artifacts or numerics.
    _exercise_native_refuse_out_of_safe_range_integer_typed_configuration_before_train_execution()
    # Then: The number is refused as an integer field and no next state is published.


def test_should_publish_exact_generation_and_five_artifacts_when_initial_native_reset_commits() raises:
    # Given: Current initial lineage and one authenticated reset selection.
    # When: The literal native reset process and API execute the same strict reset.
    _exercise_native_publish_initial_native_reset_with_exact_omitted_key_generation_and_five_artifacts()
    # Then: All five artifacts and the omitted-key generation/event agree exactly.


def test_should_preserve_update_count_when_compatible_trained_state_is_reset() raises:
    # Given: Compatible trained state and its exact authenticated train-step producer.
    # When: The batchless native reset process and API consume the same reset authority.
    _exercise_native_reset_compatible_trained_state_without_advancing_update_count()
    # Then: The reset outputs agree exactly and the optimizer update count does not advance.


def test_should_refuse_without_partial_state_when_reset_selection_is_invalid_or_noncanonical() raises:
    # Given: Initial state with an invalid coordinate or noncanonical selection JSON.
    # When: Each literal native reset process authenticates its selection input.
    _exercise_native_refuse_invalid_or_noncanonical_reset_selection_without_partial_state()
    # Then: Both refusal paths publish no partial state or successful artifacts.


def test_should_preserve_historical_event_when_direct_reset_is_followed_by_optimizer_updates() raises:
    # Given: A directly reset native state and its retained historical event and ledger.
    # When: Two fresh native optimizer updates resume that exact reset state.
    _exercise_native_resume_direct_reset_then_preserve_its_historical_event_after_real_optimizer_updates()
    # Then: The update count advances while the historical event and ledger stay exact.


def test_should_refuse_before_training_when_reset_state_event_is_missing() raises:
    # Given: A directly reset native state whose exact historical event is omitted.
    # When: A fresh native train-step process authenticates the resumed reset state.
    _exercise_native_refuse_reset_state_without_its_exact_retained_event_before_training()
    # Then: Missing event authority refuses before training without partial outputs.


def test_should_admit_control_before_artifact_io_when_forward_sequence_is_malformed() raises:
    # Given: CPU/MAX requests with authenticated malformed or corrupt controls and missing data.
    # When: The actual shared native CLI admits each control before other declared inputs.
    _exercise_native_sequence_control_before_artifact_io()
    # Then: Exact control usage/I/O errors win before parameter reads or GPU discovery.


def test_should_publish_truthful_cpu_capabilities_when_actual_native_process_runs() raises:
    # Given: The public diagnostic CPU tuple and one fresh evidence declaration.
    var context = _context()
    var directory = context[1] + "/cpu-capabilities"
    _directory(directory + "/outputs")
    var request = _parse(
        '{"allow_substitution":false,"configuration":{},"contract_id":"kamerton:engine_protocol:1.0",'
        + '"expected_outputs":[{"contract_id":"kamerton:engine_protocol:1.0","media_type":"application/json",'
        + '"name":"capability_evidence","path":"outputs/capability.json"}],"inputs":[],"output_directory":"outputs",'
        + '"request_id":"native-cpu-capabilities","requested_execution":{"accumulation_dtype":"fp32",'
        + '"backend_id":"cpu_scalar","compute_dtype":"bf16","configuration_id":"mojo_cpu_scalar_bf16",'
        + '"device_id":"host_cpu","engine_id":"mojo","master_dtype":"fp32","materialization_permission":"forbid",'
        + '"provider_id":"project_owned_scalar","storage_dtype":"bf16","target_id":"cpu"},"verb":"capabilities"}'
    )
    var writes = List[ArtifactWrite]()
    writes.append(ArtifactWrite("request.json", _request_bytes(request), True))
    _write_fixture(directory, writes^)
    var report_path = directory + "/outputs/report.json"
    # When: The shipping CLI dispatches the actual CPU query and report-last transaction.
    assert_equal(
        _process(
            context[0], "capabilities", directory + "/request.json", report_path
        ),
        Int32(0),
    )
    var report = _report(report_path)
    var bytes = _read(directory + "/outputs/capability.json")
    var image_sha = _hash(_read(context[0]))
    var valid: Bool
    try:
        var evidence = _json_value(bytes)
        var predicates = array(field(report.capabilities, "predicate_rows"))
        var devices = array(field(report.capabilities, "device_rows"))
        var target = field(field(evidence, "device_key"), "target_identity")
        var repeat = array(field(report.capabilities, "repeatability"))
        var resident = array(
            field(report.capabilities, "resident_forward_sequence")
        )
        valid = len(devices) == 1 and len(predicates) == 7
        valid = valid and text(field(target, "scheme")) == "posix_hostname"
        valid = valid and text(field(target, "value")) != ""
        valid = (
            valid
            and text(field(predicates[0], "predicate_value")) == "not_claimed"
        )
        valid = valid and text(field(repeat[0], "status")) == "not_assessed"
        valid = valid and text(field(resident[0], "status")) == "implemented"
        valid = (
            valid
            and text(field(evidence, "producer_identity_sha256")) == image_sha
        )
    except _:
        raise Error("native_cpu_capability_projection_invalid")
    # Then: Actual evidence is bound, without manufactured hardware or selftest proof.
    assert_equal(report.exit_code, Int32(0))
    assert_equal(len(report.outputs), 1)
    assert_equal(report.outputs[0].sha256(), _hash(bytes))
    assert_equal(report.request_sha256, _hash(request._source_snapshot()))
    assert_equal(valid, True)


def _env_read(name: String) raises -> Optional[String]:
    try:
        return native_environment(name)
    except error:
        raise Error(error.message())


comptime _MEMORY_MANAGER_ENV = (
    "MODULAR_DEVICE_CONTEXT_MEMORY_MANAGER_SIZE_PERCENT"
)


def _read_repo_text(relative_path: String) raises -> String:
    var raw: List[UInt8]
    try:
        var root = native_cwd()
        raw = read_file(root + "/" + relative_path, 4 * 1024 * 1024)
    except error:
        raise Error(error.message())
    return String(from_utf8=raw)


def test_should_default_and_preserve_gpu_memory_env_when_runner_sets_default() raises:
    # Given: The process environment before applying the set-once memory-manager default.
    var prior = _env_read(_MEMORY_MANAGER_ENV)
    # When: The single-source default helper runs twice.
    try:
        apply_default_max_gpu_memory_manager_env()
        apply_default_max_gpu_memory_manager_env()
    except error:
        raise Error(error.message())
    var after_engine = _env_read(_MEMORY_MANAGER_ENV)
    # Then: Unset key receives "0" and an existing user value is preserved verbatim.
    if prior:
        assert_equal(after_engine.value(), prior.value())
    else:
        assert_equal(after_engine.value(), "0")


def test_should_not_inject_gpu_memory_cap_when_mojo_gates_are_registered() raises:
    # Given: The live Mojo Makefile and quality-gates registry on disk.
    var makefile = _read_repo_text("src/mojo/Makefile")
    var gates = _read_repo_text("spec/quality-gates.json")
    # When: Checking whether either gate file injects the MAX AsyncRT memory-manager variable.
    var key = _MEMORY_MANAGER_ENV
    # Then: Neither gate file injects it; the engine launch path owns the default.
    assert_equal(makefile.find(key), -1)
    assert_equal(gates.find(key), -1)


def main() raises:
    var arguments = argv()
    var framework_arguments = List[type_of(arguments[0])]()
    framework_arguments.append(arguments[0])
    for index in range(4, len(arguments)):
        framework_arguments.append(arguments[index])
    TestSuite.discover_tests[__functions_in_module()](
        cli_args=framework_arguments^
    ).run()
