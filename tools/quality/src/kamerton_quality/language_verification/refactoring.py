"""Reviewed development coverage state; never an invocation flag or release permission."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from ..coverage_cpp import coverage_cpp_mutations
from ..coverage_dotnet import coverage_dotnet_mutations
from ..coverage_evidence.coverage_scope import CoverageScope
from ..coverage_julia import coverage_julia_mutations
from ..coverage_rust import coverage_rust_mutations, coverage_rust_partial
from ..gate_registry import QualityComponent, RegistryError, load_json_object

POLICY_PATH = Path("spec/development-verification.json")
SUSPENDED = "suspended for refactoring"
ENFORCED = "enforced"
RUST_ENGINES = coverage_rust_partial.RUST_ENGINES
UNITS = frozenset(
    {
        "dotnet",
        *RUST_ENGINES,
        "cpp",
        "julia",
        "python",
        "mojo",
        "shared_python_tooling",
        "canonical_reference",
    }
)
TEST_PLUGIN = "kamerton_quality.language_verification.refactoring_tests"
QUALITY_PARALLEL_ARGS = ("-p", "xdist", "-n", "8", "--dist", "loadscope")


def integrity_fields(suspended: bool) -> Mapping[str, object]:
    return {"coverage_status": SUSPENDED, "coverage_collected": False} if suspended else {}


def integrity_suspended(root: Path, decision: Mapping[str, object], *, development: bool) -> bool:
    """The same strict denominator controls return only when the build restores coverage."""
    suspended = development and load(root).any_suspended
    if not suspended:
        coverage_dotnet_mutations.require_decision_denominator(decision)
        coverage_rust_mutations.require_decision_denominator(decision)
        coverage_cpp_mutations.require_decision_denominator(decision)
        coverage_julia_mutations.require_decision_denominator(decision)
    return suspended


@dataclass(frozen=True, slots=True)
class Policy:
    """Eleven explicit units over the existing seven verification/collector groups."""

    units: Mapping[str, str]

    @property
    def enforced_rust_engines(self) -> tuple[str, ...]:
        return tuple(engine for engine in RUST_ENGINES if self.units[engine] == ENFORCED)

    @property
    def suspended_rust_engines(self) -> tuple[str, ...]:
        return tuple(engine for engine in RUST_ENGINES if self.units[engine] != ENFORCED)

    @property
    def rust_partial(self) -> bool:
        enforced = self.enforced_rust_engines
        return bool(enforced) and len(enforced) < len(RUST_ENGINES)

    @property
    def rust_partial_engines(self) -> frozenset[str] | None:
        return frozenset(self.enforced_rust_engines) if self.rust_partial else None

    @property
    def coverage_scope(self) -> CoverageScope:
        return CoverageScope(self.rust_partial_engines)

    def rust_engine_coverage(self) -> Mapping[str, Mapping[str, object]]:
        enforced = frozenset(self.enforced_rust_engines)
        return {
            engine: {"coverage_status": "passed"}
            if engine in enforced
            else {"coverage_status": SUSPENDED, "coverage_collected": False}
            for engine in RUST_ENGINES
        }

    def enabled(self, language: str) -> bool:
        if language == "docs_site":
            return self.units["shared_python_tooling"] == ENFORCED
        if language == "rust":
            return bool(self.enforced_rust_engines)
        return self.units[language] == ENFORCED

    @property
    def any_suspended(self) -> bool:
        return SUSPENDED in self.units.values()

    @property
    def all_suspended(self) -> bool:
        return all(value == SUSPENDED for value in self.units.values())

    def document(self) -> Mapping[str, object]:
        return {
            "units": dict(self.units),
            "release_coverage": "always_enforced",
            "python_collector": "Python/canonical restore together; no eighth collector",
            "partial_restoration": (
                "enforced units run coverage with unchanged floors after the shared global "
                "preflight precondition; suspended units stay ordinary"
            ),
        }


def load(root: Path) -> Policy:
    path = root / POLICY_PATH
    if path.is_symlink() or not path.is_file():
        raise RegistryError("development coverage registry must be a regular committed input")
    document = load_json_object(path)
    if (
        set(document) != {"schema", "coverage"}
        or document["schema"] != "kamerton.development-verification/v1"
    ):
        raise RegistryError("development verification registry fields or schema differ")
    values = document["coverage"]
    if not isinstance(values, dict) or set(values) != UNITS:
        raise RegistryError("development coverage registry must name all eleven verification units")
    if any(value not in {SUSPENDED, ENFORCED} for value in values.values()):
        raise RegistryError(
            "development coverage state must be suspended for refactoring or enforced"
        )
    if values["python"] != values["canonical_reference"]:
        raise RegistryError(
            "Python and canonical_reference share one collector and must restore together"
        )
    return Policy(dict(values))


def _development_pytest_command(component_id: str, command: tuple[str, ...]) -> tuple[str, ...]:
    if component_id == "quality_tools":
        insert_at = command.index("pytest") + 1
        return (
            *command[:insert_at],
            *QUALITY_PARALLEL_ARGS,
            *command[insert_at:],
            "-p",
            TEST_PLUGIN,
        )
    return (*command, "-p", TEST_PLUGIN)


def ordinary_components(
    root: Path, components: Sequence[QualityComponent], *, policy: Policy | None = None
) -> tuple[QualityComponent, ...]:
    """Adapt tooling pytest rows during suspended coverage; enforced rows stay exact."""
    current = policy or load(root)
    result = []
    for component in components:
        gates = dict(component.gates)
        if not current.enabled("shared_python_tooling") and component.component_id in {
            "quality_tools",
            "smoke_harness",
        }:
            gates = {
                gate: tuple(
                    _development_pytest_command(component.component_id, command)
                    if gate == "test" and "pytest" in command
                    else command
                    for command in commands
                )
                for gate, commands in gates.items()
            }
        result.append(replace(component, gates=gates))
    return tuple(result)


# Exact owners, not words such as "covered" (also present in "discovered") or "collector"
# (also benchmark memory/sample collection). New modules/cases remain ordinary until reviewed.
_COVERAGE_MODULES = frozenset(
    {
        "quality/coverage_evidence/test_coverage_part_reuse.py",
        "quality/coverage_julia/test_coverage_julia_lifecycle.py",
        "quality/coverage_execution/test_coverage_triton_compiler.py",
        "quality/coverage_core/test_coverage_threshold.py",
        "quality/coverage_rust/test_coverage_rust_path_integration.py",
        "quality/coverage_rust/test_coverage_rust_mutations.py",
        "quality/coverage_rust/test_coverage_rust_lifecycle.py",
        "quality/coverage_rust/test_coverage_rust_integration.py",
        "quality/coverage_rust/test_coverage_rust_input.py",
        "quality/coverage_rust/test_coverage_rust_environment.py",
        "quality/coverage_rust/test_coverage_rust_census.py",
        "quality/coverage_rust/test_coverage_rust.py",
        "quality/coverage_execution/test_coverage_runtime_attestation.py",
        "quality/coverage_execution/test_coverage_python_runtime.py",
        "quality/coverage_execution/test_coverage_python_core_selection.py",
        "quality/coverage_evidence/test_coverage_parts_annex.py",
        "quality/coverage_evidence/test_coverage_part_raw_authentication.py",
        "quality/coverage_evidence/test_coverage_part_unrecognized_schema.py",
        "quality/coverage_evidence/test_coverage_part_integrity.py",
        "quality/coverage_evidence/test_coverage_part_execution.py",
        "quality/coverage_evidence/test_coverage_part_counts.py",
        "quality/coverage_execution/test_coverage_outer_lock.py",
        "quality/coverage_julia/test_coverage_julia_environment.py",
        "quality/coverage_julia/test_coverage_julia_followers.py",
        "quality/coverage_julia/test_coverage_julia_bridge.py",
        "quality/coverage_julia/test_coverage_julia.py",
        "quality/coverage_core/test_coverage_gate_edges.py",
        "quality/coverage_core/test_coverage_gate_decisions.py",
        "quality/coverage_core/test_coverage_gate.py",
        "quality/coverage_core/test_coverage_floor_report.py",
        "quality/coverage_execution/test_coverage_failure.py",
        "quality/coverage_execution/test_coverage_execution_parallel.py",
        "quality/coverage_execution/test_coverage_execution_collect.py",
        "quality/coverage_evidence/test_coverage_evidence_validation.py",
        "quality/coverage_evidence/test_coverage_evidence_replay.py",
        "quality/coverage_evidence/test_coverage_evidence_edges.py",
        "quality/coverage_evidence/test_coverage_evidence.py",
        "quality/coverage_execution/test_coverage_environment_edges.py",
        "quality/coverage_dotnet/test_coverage_dotnet_source_census.py",
        "quality/coverage_dotnet/test_coverage_dotnet_semantics.py",
        "quality/coverage_dotnet/test_coverage_dotnet_package_cache.py",
        "quality/coverage_dotnet/test_coverage_dotnet.py",
        "quality/coverage_cpp/test_coverage_cpp_profile_selection.py",
        "quality/coverage_cpp/test_coverage_cpp_mutations.py",
        "quality/coverage_cpp/test_coverage_cpp_integration.py",
        "quality/coverage_cpp/test_coverage_cpp_input.py",
        "quality/coverage_cpp/test_coverage_cpp_environment.py",
        "quality/coverage_cpp/test_coverage_cpp.py",
        "quality/coverage_core/test_coverage_core_receipts.py",
        "quality/coverage_core/test_coverage_core_review_guards.py",
        "quality/coverage_core/test_coverage_core_admission_guards.py",
        "quality/coverage_core/test_coverage_components.py",
        "quality/coverage_core/test_coverage_canonical_suite_rounds.py",
        "quality/coverage_core/test_coverage_canonical_suite_retention.py",
        "quality/coverage_core/test_coverage_canonical_suite.py",
        "quality/coverage_core/test_coverage_benchmark_floor.py",
        "quality/coverage_core/test_coverage_attestation.py",
        "quality/coverage_core/test_coverage_architecture_live.py",
        "quality/coverage_core/test_coverage_architecture.py",
        "quality/rust_inputs/test_coverage_rust_build.py",
        "quality/rust_inputs/test_coverage_outputs.py",
        "quality/coverage_execution/test_rust_activation_transport.py",
        "quality/coverage_execution/test_julia_output_isolation.py",
        "quality/coverage_evidence/test_retained_build_binding.py",
        "quality/coverage_evidence/test_coverage_cpp_system_headers.py",
        "quality/checker_controls/test_cli_verify.py",
        "quality/gate_execution/test_covered_test_rows.py",
        "quality/language_verification/test_covered_test_reuse.py",
        "quality/language_verification/test_python_observations.py",
        "quality/language_verification/test_part_composition.py",
        "quality/language_verification/test_retained_preparation.py",
        "quality/language_verification/test_retention_proofs.py",
        "quality/language_verification/test_retention_bindings.py",
    }
)

# These modules mix actual coverage machinery with mandatory ordinary checks.
_COVERAGE_CASES: Mapping[str, tuple[str, ...]] = {
    "quality/checker_controls/test_cli_coverage.py": (
        "test_should_launch_no_child_when_coverage_preflight_fails",
        "test_should_block_collection_when_prerequisite_receipt_is_missing",
        "test_should_atomically_publish_when_outer_verify_exit_is_observed",
        "test_should_accept_replay_when_outer_observation_is_already_final",
        "test_should_finalize_nine_file_evidence_when_dotnet_is_active",
        "test_should_write_census_when_coverage_inputs_are_bound",
    ),
    "harness/core/test_benchmark_coverage_binding.py": (
        "test_should_close_descriptor_when_fake_current_receipt_is_consumed",
        "test_should_refuse_before_execution_when_coverage_binding_is_missing_or_stale",
        "test_should_refuse_registered_locator_when_current_receipt_has_adjacent_layout_failure",
        "test_should_count_exact_case_when_fake_full_root_collection_finishes",
        "test_should_require_both_engines_when_retained_real_case_dispatches",
    ),
    "quality/checker_controls/test_checker_registry.py": (
        "test_should_fire_all_dotnet_coverage_rules_when_adjacent_reports_mutate",
    ),
    "quality/checker_controls/test_cli_edges.py": (
        "test_should_reject_invalid_coverage_verify_inputs_when_validation_runs",
        "test_should_validate_both_integrity_receipts_when_census_matches",
        "test_should_reject_stale_census_when_integrity_receipts_are_pending",
        "test_should_bind_raw_output_when_receipt_fields_are_optional",
        "test_should_bind_both_raw_reports_when_dotnet_collection_executes",
    ),
    "quality/source_organization/test_quality_helper_extractions.py": (
        "test_should_preserve_coverage_guarantees_when_plain_conditions_replace_boolean_checks",
    ),
    "quality/gate_execution/test_declared_differences.py": (
        "test_should_accept_only_declared_differences_when_an_approved_row_reuses_coverage",
        "test_should_refuse_nonidentical_evidence_when_covered_observation_is_reused",
        "test_should_require_exact_pytest_configuration_when_coverage_is_reused",
    ),
    "quality/gate_execution/test_side_by_side_entries.py": (
        "test_should_give_each_collector_command_its_own_log_stem_when_commands_run_side_by_side",
    ),
    "quality/gate_execution/test_command_logs.py": (
        "test_should_log_beside_the_covered_run_when_the_ordinary_pass_follows_it",
    ),
    "quality/rust_inputs/test_recipe_anchors.py": (
        "test_should_bind_coverage_recipe_when_configuration_is_actually_consumed",
    ),
    "quality/shared_tools/test_julia_reactant_route_depots.py": (
        "test_should_select_the_compile_depot_by_route_when_a_coverage_command_launches",
    ),
    "quality/native_toolchains/test_cpp_rocm_location.py": (
        "test_should_preserve_coverage_root_restriction_when_ordinary_location_is_selected",
    ),
    "quality/checker_controls/test_registration_guard_edges.py": (
        "test_should_refuse_supplemental_language_when_raw_receipt_selector_is_unknown",
        "test_should_normalize_collector_order_when_language_contributions_are_composed",
        "test_should_refuse_noncanonical_contributions_when_live_coverage_evaluator_is_called",
    ),
    "quality/language_verification/test_release_preflight.py": (
        "test_should_run_independent_ordinary_when_the_named_real_collector_setup_phase_fails",
    ),
    "quality/language_verification/test_release_context.py": (
        "test_should_preserve_both_failures_when_covered_and_ordinary_stages_raise",
        "test_should_continue_ordinary_when_current_collector_input_binding_fails",
    ),
    "quality/language_verification/test_recorded_versions.py": (
        "test_should_retain_genuine_collector_when_only_an_unrelated_tool_version_changes",
    ),
    "quality/language_verification/test_failure_isolation.py": (
        "test_should_run_ordinary_but_not_collectors_when_coverage_preflight_alone_fails",
        "test_should_name_collector_binding_failure_when_mandatory_admission_has_passed",
    ),
    "quality/language_verification/test_language_workflow.py": (
        "test_should_continue_collection_when_an_independent_ordinary_check_fails",
        "test_should_keep_python_independent_when_its_own_collector_already_passes",
        "test_should_refuse_borrowed_pass_when_the_owning_collector_is_not_successful",
        "test_should_keep_registered_coverage_argv_when_python_tooling_is_separated",
    ),
    "quality/language_verification/test_context_and_release.py": (
        "test_should_refuse_union_when_collectors_have_different_original_runtimes",
        "test_should_allow_union_when_both_original_contexts_are_equal",
    ),
}


def _tool_key(relative: str) -> str:
    for prefix, owner in (
        ("tools/quality/tests/", "quality/"),
        ("tools/test-harness/tests/", "harness/"),
    ):
        if relative.startswith(prefix):
            return owner + relative.removeprefix(prefix)
    return ""


def suspended_tool_path(relative: str) -> bool:
    """Only reviewed complete coverage modules are excluded; unknown paths stay ordinary."""
    return _tool_key(relative) in _COVERAGE_MODULES


def suspended_tool_test(relative: str, name: str) -> bool:
    """Exact path/case ownership keeps all unreviewed and mixed-module ordinary cases selected."""
    key = _tool_key(relative)
    if key in _COVERAGE_MODULES or name.split("[", 1)[0] in _COVERAGE_CASES.get(key, ()):
        return True
    return key == "quality/checker_controls/test_checker_registry.py" and name == (
        "test_should_fire_every_builtin_rule_when_direct_controls_execute[coverage]"
    )
