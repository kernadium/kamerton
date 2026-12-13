"""BDD controls for the verdict-free same-source numerics configuration study."""

from __future__ import annotations

import json
import subprocess
from copy import deepcopy
from pathlib import Path
from typing import cast

import numpy as np
import pytest

from tests.suite.test_generation_source import _git, _repository, git_executable
from witnesses.numerics_study import numerics_configuration_study as study
from witnesses.numerics_study import numerics_runtime_attestation as runtime

__all__ = ["git_executable"]

type Record = dict[str, object]
type StudyRecords = tuple[Record, Record, Record, Record, Record, Record]

_PHASES = (
    "below_threshold_mse.forward",
    "below_threshold_mse.loss",
    "below_threshold_mse.input_gradient",
    "below_threshold_mse.ordered_parameter_gradients",
    "above_threshold_cross_entropy.forward",
    "above_threshold_cross_entropy.loss",
    "above_threshold_cross_entropy.input_gradient",
    "above_threshold_cross_entropy.ordered_parameter_gradients",
)
_SHA256_HEX_LENGTH = 64


def _request(
    thread_count: int = 1,
    *,
    core: str = "Haswell",
    provider: str = "scipy-openblas",
    numpy_disable_cpu_features: str | None = None,
    glibc_tunables: str | None = None,
) -> runtime.RuntimeRequest:
    return runtime.RuntimeRequest(
        provider,
        "0.3.34.237.2",
        study.PINNED_OPENBLAS_CONFIGURATION,
        thread_count,
        core,
        numpy_disable_cpu_features,
        glibc_tunables,
        openblas_l2_size="2048",
    )


def _object(record: Record | dict[str, object], key: str) -> dict[str, object]:
    return cast(dict[str, object], record[key])


def _attestation(record: Record) -> dict[str, object]:
    return _object(record, "runtime_attestation")


def _controls(record: Record) -> dict[str, object]:
    return _object(_attestation(record), "controls")


def _phases(record: Record) -> list[dict[str, str]]:
    return cast(list[dict[str, str]], record["phase_digests"])


@pytest.fixture(scope="module")
def study_records() -> StudyRecords:
    baseline = _request()
    return (
        study.run_study(baseline),
        study.run_study(baseline),
        study.run_study(_request(2)),
        study.run_study(_request(core="Sandybridge")),
        study.run_study(_request(numpy_disable_cpu_features="X86_V4")),
        study.run_study(_request(glibc_tunables="glibc.cpu.hwcaps=-AVX512F")),
    )


class WhenConfigurationsRunInFreshProcesses:
    def should_attest_isolation_and_repeat_exact_bytes(self, study_records: StudyRecords) -> None:
        # Given: NumPy is imported in this parent while each study arm starts a fresh process
        baseline, repeated, two_threads, _core, _numpy, _glibc = study_records

        # When: request, process-environment, and resolved thread receipts are inspected
        serialized = study.canonical_json(baseline)
        thread_counts = tuple(
            cast(int, _object(_attestation(record), "openblas")["thread_count"])
            for record in (baseline, repeated, two_threads)
        )
        process_environment = _object(_attestation(baseline), "process_environment")

        # Then: isolation is explicit, the repeated arm is exact, and no verdict is smuggled in
        assert np.__version__ == "2.5.5"
        assert thread_counts == (1, 1, 2)
        assert process_environment == _object(baseline, "requested_environment")
        assert serialized == study.canonical_json(repeated)
        assert serialized.endswith("\n")
        assert not any(
            word in serialized for word in ("timestamp", "tolerance", "golden", "verdict")
        )

    def should_clear_ambient_numeric_controls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        # Given: the parent requests controls that are absent from the explicit baseline arm
        monkeypatch.setenv("NPY_DISABLE_CPU_FEATURES", "X86_V4")
        monkeypatch.setenv("ATEN_CPU_CAPABILITY", "avx2")

        # When: a baseline worker is launched
        record = study.run_study(_request())
        process_environment = _object(_attestation(record), "process_environment")

        # Then: inherited controls do not leak across the process boundary
        assert process_environment["NPY_DISABLE_CPU_FEATURES"] is None
        assert process_environment["ATEN_CPU_CAPABILITY"] is None


class WhenTheRuntimeMatrixIsExamined:
    def should_bind_six_controls_without_false_resolution(
        self, study_records: StudyRecords
    ) -> None:
        # Given: one successful baseline worker receipt
        baseline, _repeated, _threads, _core, numpy_arm, glibc_arm = study_records

        # When: the control matrix and concrete OpenBLAS artifact are read
        controls = _controls(baseline)
        openblas = _object(_attestation(baseline), "openblas")
        library = _object(openblas, "library")
        numpy_control = _object(controls, "NPY_DISABLE_CPU_FEATURES")

        # Then: three controls are resolved, glibc is opaque, and unloaded consumers stay N/A
        assert set(controls) == set(runtime.CONTROL_VARIABLES)
        assert _object(controls, "OPENBLAS_NUM_THREADS")["resolution"] == "attested"
        assert _object(controls, "OPENBLAS_CORETYPE")["resolution"] == "attested"
        assert numpy_control["resolution"] == "attested"
        assert _object(controls, "GLIBC_TUNABLES")["resolution"] == (
            "unobservable_no_current_process_query"
        )
        unavailable = {"resolution": "not_applicable_consumer_not_loaded", "value": None}
        assert _object(controls, "ATEN_CPU_CAPABILITY") == unavailable
        assert _object(controls, "DNNL_MAX_CPU_ISA") == unavailable
        assert _object(controls, "OPENBLAS_L2_SIZE") == {
            "resolution": "requested_no_runtime_query",
            "value": "2048",
        }
        assert library == {
            "byte_count": 23_848_649,
            "path": "numpy.libs/libscipy_openblas64_-4b78795a.so",
            "sha256": "ad494a874a8241624183202c0313c67605d648c3b3d6807d899bd6b350347472",
        }
        assert (
            _object(_attestation(numpy_arm), "process_environment")["NPY_DISABLE_CPU_FEATURES"]
            == "X86_V4"
        )
        assert _object(_attestation(glibc_arm), "process_environment")["GLIBC_TUNABLES"] == (
            "glibc.cpu.hwcaps=-AVX512F"
        )

    def should_record_public_numpy_dispatch_targets(self, study_records: StudyRecords) -> None:
        # Given: baseline and X86_V4-disabled arms from the pinned NumPy wheel
        baseline, _repeated, _threads, _core, numpy_arm, _glibc = study_records

        # When: public introspection receipts are selected
        baseline_targets = _object(
            _object(_controls(baseline), "NPY_DISABLE_CPU_FEATURES"), "value"
        )
        disabled_targets = _object(
            _object(_controls(numpy_arm), "NPY_DISABLE_CPU_FEATURES"), "value"
        )

        # Then: the float64 reduction proxy and exp/log paths are explicit in each arm
        expected = {"add_float64_sum_proxy", "exp_float64", "log_float64"}
        assert set(baseline_targets) == expected
        assert set(disabled_targets) == expected
        assert cast(dict[str, str], baseline_targets["exp_float64"])["current"] == "X86_V4"
        assert cast(dict[str, str], disabled_targets["exp_float64"])["current"] == "X86_V3"
        assert all(
            set(cast(dict[str, str], target)) == {"available", "current"}
            for target in disabled_targets.values()
        )

    def should_prove_subnormal_inputs_and_outputs_survive(
        self, study_records: StudyRecords
    ) -> None:
        # Given: the fresh worker's cheap FTZ/DAZ negative control
        baseline, _repeated, _threads, _core, _numpy, _glibc = study_records

        # When: its exact binary64 input and product are inspected
        control = _object(_attestation(baseline), "mxcsr_negative_control")

        # Then: the smallest subnormal times two remains the second subnormal
        assert control == {
            "input_bits": "0000000000000001",
            "product_bits": "0000000000000002",
            "status": "subnormals_preserved",
        }


class WhenCanonicalCasesAreExecuted:
    def should_bind_threshold_loss_and_phase_hypotheses(self, study_records: StudyRecords) -> None:
        # Given: one same-source execution containing both diagnostic cases
        baseline, _repeated, _threads, _core, _numpy, _glibc = study_records

        # When: phase order, predictions, and unsupported claims are inspected
        phase_names = tuple(phase["phase"] for phase in _phases(baseline))
        hypotheses = cast(list[str], baseline["sensitivity_hypotheses"])
        unsupported = cast(list[str], baseline["unsupported_mechanisms"])

        # Then: below/above-threshold MSE/CE phases and bounded claims are explicit
        assert phase_names == _PHASES
        assert any("threshold" in hypothesis for hypothesis in hypotheses)
        assert any("float64 exp/log" in hypothesis for hypothesis in hypotheses)
        assert "cross_microarchitecture_bit_identity" in unsupported
        assert baseline["mode_matrix_rows"] == [
            "simd_basic_ops=accuracy_neutral_not_tested",
            "simd_reductions=repeatability_only_attested",
            "float64_exp_log_dispatch=accuracy_and_repeatability_attested",
            "fma_contraction=orthogonal_explicit_mode_unresolved",
        ]
        assert all(len(phase["sha256"]) == _SHA256_HEX_LENGTH for phase in _phases(baseline))
        assert all(
            len(cast(str, baseline[key])) == _SHA256_HEX_LENGTH
            for key in (
                "configuration_identity_sha256",
                "input_identity_sha256",
            )
        )
        assert set(_object(baseline, "source")) == {"source_commit", "source_dirty"}
        assert type(_object(baseline, "source")["source_dirty"]) is bool


class WhenNestedCanonicalSourceChanges:
    def should_record_actual_git_facts_when_a_nested_source_changes(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, git_executable: str
    ) -> None:
        # Given: a tiny actual worktree, nested canonical source and the existing closed locator.
        root, _revision = _repository(tmp_path / "repository", git_executable)
        nested = root / "canonical-reference/src/kamerton_canonical/configuration/model.py"
        nested.parent.mkdir(parents=True)
        nested.write_bytes(b"VALUE = 1\n")
        (root / ".gitignore").write_text("build/\n")
        receipt = root / "build/coverage/tmp/test-tools.json"
        receipt.parent.mkdir(parents=True)
        receipt.write_text(
            json.dumps(
                {
                    "schema": "kamerton.coverage-test-tools/v1",
                    "git_executable": git_executable,
                }
            )
        )
        _git(git_executable, root, "add", ".")
        commit_arguments = (
            "-c",
            "user.name=Kamerton Tests",
            "-c",
            "user.email=tests@example.invalid",
            "commit",
            "--quiet",
            "-m",
        )
        _git(git_executable, root, *commit_arguments, "fixture nested source")
        revision = _git(git_executable, root, "rev-parse", "HEAD")
        monkeypatch.setattr(
            study, "__file__", str(root / "canonical-reference/witnesses/numerics_study/study.py")
        )
        empty = tmp_path / "empty-path"
        empty.mkdir()
        monkeypatch.setenv("PATH", str(empty))
        baseline = study._source_record()
        # When: real nested bytes change, and are then committed without a fingerprint census.
        nested.write_bytes(b"VALUE = 2\n")
        dirty = study._source_record()
        _git(git_executable, root, "add", ".")
        _git(git_executable, root, *commit_arguments, "fixture nested source successor")
        committed = study._source_record()
        # Then: the outer record tells actual HEAD/dirty facts, never a manual source hash.
        assert baseline == {"source_commit": revision, "source_dirty": False}
        assert dirty == {"source_commit": revision, "source_dirty": True}
        assert committed["source_commit"] != revision
        assert committed["source_dirty"] is False


class WhenOneObservableMechanismChanges:
    @pytest.mark.parametrize(
        ("record_index", "mechanism"),
        (
            pytest.param(2, "OPENBLAS_NUM_THREADS", id="openblas-threads"),
            pytest.param(3, "OPENBLAS_CORETYPE", id="openblas-core"),
            pytest.param(4, "NPY_DISABLE_CPU_FEATURES", id="numpy-dispatch"),
        ),
    )
    def should_compare_actual_isolated_arms(
        self, study_records: StudyRecords, record_index: int, mechanism: str
    ) -> None:
        # Given: a baseline and one actual fresh-process arm changing a resolved control
        baseline = study_records[0]
        changed = study_records[record_index]

        # When: their descriptive phase comparison executes
        comparison = study.compare_studies(baseline, changed)

        # Then: exactly that mechanism is named and equality remains a lawful observation
        assert comparison["changed_mechanism"] == mechanism
        assert comparison["first_differing_phase"] in (None, *_PHASES)
        assert study.canonical_json(comparison).endswith("\n")

    def should_refuse_two_changed_mechanisms(self, study_records: StudyRecords) -> None:
        # Given: actual arms differing in both thread count and NumPy dispatch request
        _baseline, _repeated, two_threads, _core, numpy_arm, _glibc = study_records

        # When: pair validation runs with two mechanisms changed
        # Then: it refuses before comparing outputs
        with pytest.raises(study.NumericsStudyError, match="exactly one mechanism"):
            study.compare_studies(two_threads, numpy_arm)

    def should_refuse_nonmechanism_resolved_drift(self, study_records: StudyRecords) -> None:
        # Given: a valid thread arm with an unrelated changed glibc receipt
        baseline, _repeated, two_threads, _core, _numpy, _glibc = study_records
        drifted = deepcopy(two_threads)
        glibc = _object(_object(_controls(drifted), "GLIBC_TUNABLES"), "value")
        glibc["glibc_version"] = "0.0"

        # When: the resolved receipts are compared
        # Then: unrelated drift refuses even though phase bytes were not changed
        with pytest.raises(study.NumericsStudyError, match="non-mechanism resolved control drift"):
            study.compare_studies(baseline, drifted)


class WhenAControlCannotBeResolved:
    def should_refuse_a_causal_comparison(self, study_records: StudyRecords) -> None:
        # Given: actual baseline and GLIBC_TUNABLES arms with no current-process hwcaps resolver
        baseline, _repeated, _threads, _core, _numpy, glibc_arm = study_records

        # When: a causal comparison is requested
        # Then: the study refuses rather than treating the environment echo as resolution
        with pytest.raises(study.NumericsStudyError, match="no observable resolved effect"):
            study.compare_studies(baseline, glibc_arm)


class WhenRuntimeAttestationCannotBeTrusted:
    def should_refuse_a_worker_provider_mismatch(self) -> None:
        # Given: a request naming a provider other than the linked pinned OpenBLAS runtime
        request = _request(provider="unsupported-blas")

        # When: the fresh worker resolves its actual provider
        # Then: substitution refuses before graph evidence is accepted
        with pytest.raises(study.NumericsStudyError, match="provider, version, or configuration"):
            study.run_study(request)

    @pytest.mark.parametrize(
        "candidates",
        ((), (Path("first.so"), Path("second.so"))),
        ids=("missing", "ambiguous"),
    )
    def should_refuse_missing_or_ambiguous_openblas_libraries(
        self, candidates: tuple[Path, ...]
    ) -> None:
        # Given: a bundled-library census that is missing or ambiguous
        # When: runtime library selection is attempted
        # Then: the worker refuses rather than guessing a provider path
        with pytest.raises(runtime.NumericsRuntimeError, match="exactly one bundled OpenBLAS"):
            runtime._openblas_library(candidates)

    @pytest.mark.parametrize(
        "mutation",
        ("openblas", "environment", "numpy_dispatch", "mxcsr"),
        ids=("openblas-resolution", "environment-echo", "dispatch-shape", "subnormal-flush"),
    )
    def should_refuse_tampered_worker_attestation(
        self,
        study_records: StudyRecords,
        monkeypatch: pytest.MonkeyPatch,
        mutation: str,
    ) -> None:
        # Given: canonical worker JSON with one adjacent attestation mutation
        baseline, _repeated, _threads, _core, _numpy, _glibc = study_records
        tampered = deepcopy(baseline)
        if mutation == "openblas":
            _object(_attestation(tampered), "openblas")["thread_count"] = 2
        elif mutation == "environment":
            _object(_attestation(tampered), "process_environment")["OPENBLAS_NUM_THREADS"] = "2"
        elif mutation == "numpy_dispatch":
            _object(_controls(tampered), "NPY_DISABLE_CPU_FEATURES")["value"] = "X86_V4"
        else:
            _object(_attestation(tampered), "mxcsr_negative_control")["product_bits"] = (
                "0000000000000000"
            )
        completed = subprocess.CompletedProcess([], 0, study.canonical_json(tampered), "")
        monkeypatch.setattr(subprocess, "run", lambda *_args, **_kwargs: completed)

        # When: the launcher parses the apparently successful worker output
        # Then: the exact requested/resolved boundary rejects it
        with pytest.raises(study.NumericsStudyError):
            study.run_study(_request())
