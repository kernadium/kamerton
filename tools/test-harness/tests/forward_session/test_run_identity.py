"""Machine, engine CPU set and checkout commit recorded at session start and shown in reports."""

import copy
from pathlib import Path

import jsonschema
import pytest
from kamerton_benchmark.cli import COMMAND_SCHEMA
from kamerton_benchmark.forward_session.report import derive_session_report
from kamerton_benchmark.jsonio import (
    BenchmarkError,
    JsonObject,
    JsonValue,
    load_json,
    require_array,
    require_object,
    validate_public_document,
)
from kamerton_benchmark.machine.gpu_target import (
    GPU_TARGET_BASIS,
    decode_gfx_target_version,
    observe_gpu_architecture_target,
    parse_pci_bus_id,
)
from kamerton_benchmark.machine.machine_identity import (
    CPU_SET_BASIS,
    add_run_identity,
    observe_machine_identity,
    observe_source_checkout,
)
from kamerton_benchmark.measurement.measurement_report import (
    derive_measurement_report,
    measurement_campaign,
)

from . import session_repo_support
from .time_budget.test_time_budget_report import _raw, _session_raw

measured_bundle = session_repo_support.measured_bundle
_ROOT = Path(__file__).resolve().parents[4]
_COMMIT = "c0" * 20
_SIBLINGS: list[JsonValue] = [f"{core * 2}-{core * 2 + 1}" for core in range(16)]
_MACHINE: JsonObject = {
    "schema": "kamerton.machine-identity/v1",
    "cpu_model_names": ["AMD RYZEN AI MAX+ PRO 395 w/ Radeon 8060S"],
    "logical_cpu_count": 32,
    "physical_core_count": 16,
    "thread_siblings": _SIBLINGS,
    "gpu": None,
}


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="ascii")


def _with_identity(raw: JsonObject, *, tree: str) -> JsonObject:
    """A raw record whose session start carries the run identity and whose route binds 16-31."""
    changed = copy.deepcopy(raw)
    start = require_object(changed["session_start"], "session start")
    start["machine"] = copy.deepcopy(_MACHINE)
    start["source_checkout"] = {
        "schema": "kamerton.source-checkout/v1",
        "status": "observed",
        "commit": _COMMIT,
        "consumed_tree": tree,
        "reason": None,
    }
    binding = require_object(changed["binding"], "binding")
    # A producer binding keeps its own bound CPU set; the synthetic one binds CPUs 16-31.
    binding.setdefault(
        "same_computation", {"execution_settings": {"child_affinity": list(range(16, 32))}}
    )
    return changed


def test_should_read_cpu_cores_and_gpu_identity_when_sysfs_and_cpuinfo_describe_them(
    tmp_path: Path,
) -> None:
    # Given: two physical cores with two threads each, and a GPU without a product name.
    cpuinfo = "".join(f"processor\t: {cpu}\nmodel name\t: Test CPU 9000\n\n" for cpu in range(4))
    _write(tmp_path / "proc/cpuinfo", cpuinfo)
    for cpu, siblings in enumerate(("0-1", "0-1", "2-3", "2-3")):
        _write(
            tmp_path / f"sys/devices/system/cpu/cpu{cpu}/topology/thread_siblings_list", siblings
        )
    device = tmp_path / "sys/devices/pci0000:00/0000:c3:00.0"
    for name, value in (("vendor", "0x1002"), ("device", "0x1586"), ("revision", "0xd1")):
        _write(device / name, value + "\n")

    # When: the machine is observed with those roots.
    machine = observe_machine_identity(
        str(device), sys_root=tmp_path / "sys", proc_root=tmp_path / "proc"
    )

    # Then: model, counts, sibling map and the device's own identity files are recorded.
    assert machine["cpu_model_names"] == ["Test CPU 9000"]
    assert (machine["logical_cpu_count"], machine["physical_core_count"]) == (4, 2)
    assert machine["thread_siblings"] == ["0-1", "2-3"]
    files = require_object(require_object(machine["gpu"], "gpu")["identity_files"], "files")
    assert require_object(files["device"], "device")["value"] == "0x1586"
    assert require_object(files["product_name"], "product name")["status"] == "unassessable"


@pytest.mark.parametrize(
    ("gpu", "device"),
    [
        pytest.param({"applicable": False}, None, id="cpu-route"),
        pytest.param(
            {"applicable": True, "resolved_device_identity": "/sys/devices/gpu0"},
            "/sys/devices/gpu0",
            id="gpu-route",
        ),
    ],
)
def test_should_add_run_identity_to_session_start_when_the_route_starts(
    gpu: JsonObject, device: str | None
) -> None:
    # Given: a session-start boundary and an identity observer that records its arguments.
    boundary: JsonObject = {"gpu": gpu}
    calls: list[tuple[Path, str, str | None]] = []

    def observe(root: Path, engine_id: str, gpu_path: str | None) -> JsonObject:
        calls.append((root, engine_id, gpu_path))
        return {"machine": "observed", "source_checkout": "observed"}

    # When: the run identity is added for one engine.
    add_run_identity(boundary, _ROOT, "rust_burn", observe)

    # Then: the observer sees the GPU only on a GPU route, and its records join the boundary.
    assert calls == [(_ROOT, "rust_burn", device)]
    assert boundary["machine"] == boundary["source_checkout"] == "observed"


def test_should_record_no_commit_with_its_reason_when_the_checkout_is_not_git(
    tmp_path: Path,
) -> None:
    # Given: a directory that is not a Git checkout.
    # When: the source checkout is observed for an engine.
    checkout = observe_source_checkout(tmp_path, "dotnet_optimized")

    # Then: it is unavailable with a reason, never a guessed commit, and the run continues.
    assert checkout["status"] == "unavailable"
    assert checkout["commit"] is None and checkout["consumed_tree"] is None
    assert isinstance(checkout["reason"], str) and checkout["reason"]


@pytest.mark.parametrize(
    ("tree", "matches"),
    [
        pytest.param("17" * 20, True, id="commit-holds-bound-source"),
        pytest.param("18" * 20, False, id="commit-differs-from-bound-source"),
    ],
)
def test_should_report_machine_cpu_set_and_commit_when_session_start_recorded_them(
    tree: str, matches: bool
) -> None:
    # Given: a scored session whose start recorded this machine and the checkout commit.
    raw = _with_identity(_raw(), tree=tree)

    # When: the report is derived.
    report = derive_session_report(raw, "TEST_ONLY", ())

    # Then: the machine, the engine's CPUs with their physical cores, and the commit are shown.
    assert report["machine"] == _MACHINE
    assert report["engine_cpu_set"] == {
        "cpus": "16-31",
        "cpu_count": 16,
        "physical_core_count": 8,
        "basis": CPU_SET_BASIS,
    }
    assert report["source_checkout"] == {"commit": _COMMIT, "commit_matches_bound_source": matches}


@pytest.mark.parametrize(
    ("missing_field", "expected_detail"),
    [
        pytest.param("machine", "must record machine and source_checkout", id="missing-machine"),
        pytest.param(
            "source_checkout",
            "must record source_checkout alongside machine",
            id="missing-checkout",
        ),
    ],
)
def test_should_refuse_missing_run_identity_when_session_start_omits_required_fields(
    missing_field: str, expected_detail: str
) -> None:
    # Given: a scored session whose session_start omits a required run-identity field.
    raw = _raw()
    require_object(raw["session_start"], "session start").pop(missing_field)

    # When: deriving the session report.
    with pytest.raises(BenchmarkError) as refusal:
        derive_session_report(raw, "TEST_ONLY", ())

    # Then: derivation fails closed with BENCH_RUN_IDENTITY naming the missing field.
    assert refusal.value.code == "BENCH_RUN_IDENTITY"
    assert expected_detail in str(refusal.value)


def _mutate(report: JsonObject, fault: str) -> None:
    machine = require_object(report["machine"], "machine")
    if fault == "unknown-field":
        machine["invented"] = True
    elif fault == "zero-cores":
        machine["physical_core_count"] = 0
    elif fault == "malformed-cpu-set":
        require_object(report["engine_cpu_set"], "CPU set")["cpus"] = "16..31"
    elif fault == "observed-without-commit":
        fitness = require_object(require_array(report["fitness"], "fitness")[0], "fitness")
        start = require_object(fitness["before"], "session start")
        require_object(start["source_checkout"], "checkout")["commit"] = None


@pytest.mark.parametrize(
    "fault",
    [
        pytest.param(None, id="intact"),
        pytest.param("unknown-field", id="unknown-field"),
        pytest.param("zero-cores", id="zero-cores"),
        pytest.param("malformed-cpu-set", id="malformed-cpu-set"),
        pytest.param("observed-without-commit", id="observed-without-commit"),
    ],
)
def test_should_accept_only_well_formed_run_identity_when_the_public_report_is_validated(
    measured_bundle: Path, fault: str | None
) -> None:
    # Given: the real producer's scored public report with the run identity recorded.
    raw = _session_raw(measured_bundle, "scored")
    raw = _with_identity(raw, tree=str(require_object(raw["binding"], "binding")["source_tree"]))
    report = derive_measurement_report(raw, policy_root=measured_bundle.parents[5])
    assert require_object(report["source_checkout"], "checkout")["commit_matches_bound_source"]
    if fault is not None:
        _mutate(report, fault)
    envelope: JsonObject = {
        "schema": COMMAND_SCHEMA,
        "command": "report",
        "status": "success",
        "data": measurement_campaign([report]),
        "errors": [],
    }
    # When: the ordinary public validator checks the complete envelope.
    # Then: it accepts the intact record and refuses each malformed one.
    if fault is None:
        validate_public_document(_ROOT, "command-envelope.schema.json", envelope)
    else:
        with pytest.raises(BenchmarkError, match="validation failed"):
            validate_public_document(_ROOT, "command-envelope.schema.json", envelope)


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        pytest.param(110501, "gfx1151", id="gfx1151"),
        pytest.param(90010, "gfx90a", id="gfx90a-hex-stepping"),
        pytest.param(120001, "gfx1201", id="gfx1201"),
        pytest.param(0, None, id="zero-cpu-node"),
        pytest.param(111601, None, id="invalid-minor-nibble"),
    ],
)
def test_should_decode_kfd_gfx_target_version_when_within_hex_nibble_bounds(
    version: int, expected: str | None
) -> None:
    # Given: a numeric KFD gfx_target_version value inside or outside valid hex-nibble bounds.
    # When: decoding the KFD target version.
    decoded = decode_gfx_target_version(version)
    # Then: valid KFD versions decode to AMD gfx names and invalid versions return None.
    assert decoded == expected


@pytest.mark.parametrize(
    ("bus_id", "expected"),
    [
        pytest.param("0000:c3:00.0", ("0000:c3:00.0", 0, 49920), id="bus-c3-dev-00-fn-0"),
        pytest.param("0001:03:1f.7", ("0001:03:1f.7", 1, 1023), id="domain-1-dev-1f-fn-7"),
        pytest.param("0001:03:1F.7", ("0001:03:1f.7", 1, 1023), id="uppercase-hex-normalized"),
        pytest.param("0000:c2:20.0", None, id="device-0x20-overflow-rejected"),
        pytest.param("0000:c3:ff.0", None, id="device-0xff-overflow-rejected"),
        pytest.param("0000:c3:00.8", None, id="function-8-rejected"),
        pytest.param("gpu0", None, id="non-pci-alias-rejected"),
    ],
)
def test_should_parse_pci_bus_id_when_given_literal_kfd_location_vectors(
    bus_id: str, expected: tuple[str, int, int] | None
) -> None:
    # Given: a candidate PCI BDF text string covering valid vectors and out-of-range fields.
    # When: parsing the PCI bus identifier into KFD (bus_id, domain, location_id).
    parsed = parse_pci_bus_id(bus_id)
    # Then: valid PCI BDF strings match literal vectors and device fields > 0x1f are rejected.
    assert parsed == expected


def _kfd_node_text(
    *,
    version: int = 110501,
    vendor_id: int = 4098,
    device_id: int = 5510,
    location_id: int = 49920,
    domain: int = 0,
) -> str:
    return (
        f"cpu_cores_count 0\nsimd_count 80\ngfx_target_version {version}\n"
        f"vendor_id {vendor_id}\ndevice_id {device_id}\n"
        f"location_id {location_id}\ndomain {domain}\n"
    )


def _kfd_case_nodes(case: str) -> tuple[str, dict[str, str]]:
    cases: dict[str, tuple[str, dict[str, str]]] = {
        "unique-match": ("0000:c3:00.0", {"1": _kfd_node_text()}),
        "nonzero-domain-match": (
            "0001:03:1f.7",
            {"1": _kfd_node_text(version=90010, location_id=1023, domain=1)},
        ),
        "domain-mismatch": (
            "0001:03:1f.7",
            {"1": _kfd_node_text(version=90010, location_id=1023, domain=0)},
        ),
        "missing-node": ("0000:c3:00.0", {}),
        "ambiguous-nodes": ("0000:c3:00.0", {"1": _kfd_node_text(), "2": _kfd_node_text()}),
        "vendor-mismatch": ("0000:c3:00.0", {"1": _kfd_node_text(vendor_id=4099)}),
        "version-zero-gpu-node": ("0000:c3:00.0", {"1": _kfd_node_text(version=0)}),
        "malformed-properties": (
            "0000:c3:00.0",
            {"1": "domain 0\nlocation_id not_an_int\ngfx_target_version 110501\n"},
        ),
    }
    return cases[case]


@pytest.mark.parametrize(
    ("case", "expect_status", "expect_value", "expect_reason"),
    [
        pytest.param("unique-match", "observed", "gfx1151", None, id="unique-match"),
        pytest.param("nonzero-domain-match", "observed", "gfx90a", None, id="nonzero-domain-match"),
        pytest.param(
            "domain-mismatch",
            "unassessable",
            None,
            "no KFD topology GPU node",
            id="domain-mismatch",
        ),
        pytest.param(
            "missing-node", "unassessable", None, "no KFD topology GPU node", id="missing"
        ),
        pytest.param(
            "ambiguous-nodes", "unassessable", None, "ambiguous KFD topology", id="ambiguous"
        ),
        pytest.param(
            "vendor-mismatch",
            "unassessable",
            None,
            "PCI vendor/device differs",
            id="vendor-mismatch",
        ),
        pytest.param(
            "version-zero-gpu-node",
            "unassessable",
            None,
            "lacks gfx_target_version",
            id="version-zero-gpu-node",
        ),
        pytest.param(
            "malformed-properties",
            "unassessable",
            None,
            "properties could not be read",
            id="malformed-properties",
        ),
    ],
)
def test_should_observe_gpu_target_when_kfd_node_uniquely_matches_pci(
    tmp_path: Path,
    case: str,
    expect_status: str,
    expect_value: str | None,
    expect_reason: str | None,
) -> None:
    # Given: a sysfs GPU PCI device and literal KFD topology nodes under sys_root.
    bus_id, gpu_nodes = _kfd_case_nodes(case)
    sys_root = tmp_path / "sys"
    device = sys_root / "devices/pci0000:00" / bus_id
    _write(device / "vendor", "0x1002\n")
    _write(device / "device", "0x1586\n")
    _write(
        sys_root / "class/kfd/kfd/topology/nodes/0/properties",
        "cpu_cores_count 32\nsimd_count 0\ngfx_target_version 0\n"
        "vendor_id 0\ndevice_id 0\nlocation_id 0\ndomain 0\n",
    )
    for node_id, node_text in gpu_nodes.items():
        _write(sys_root / f"class/kfd/kfd/topology/nodes/{node_id}/properties", node_text)

    # When: observing machine identity and validating architecture_target against the schema.
    machine = observe_machine_identity(str(device), sys_root=sys_root, proc_root=tmp_path / "proc")
    target = require_object(require_object(machine["gpu"], "gpu")["architecture_target"], "target")
    schema = load_json(_ROOT / "benchmarks/schemas/command-envelope.schema.json", "envelope schema")
    validator = jsonschema.Draft202012Validator(
        {
            "$schema": schema["$schema"],
            "$defs": schema["$defs"],
            "$ref": "#/$defs/gpuArchitectureTarget",
        }
    )
    validator.validate(target)

    # Then: unique PCI matches observe the gfx target; mismatch/zero/malformed stay unassessable.
    assert target["basis"] == GPU_TARGET_BASIS
    assert target["status"] == expect_status
    assert target["value"] == expect_value
    if expect_reason is not None:
        assert expect_reason in str(target["reason"])
    else:
        assert target["reason"] is None and target["pci_bus_id"] == bus_id
        assert observe_gpu_architecture_target(device, sys_root=sys_root)["value"] == expect_value


def test_should_report_equal_gpu_identity_when_device_path_is_a_symlink(
    tmp_path: Path,
) -> None:
    # Given: a fake sysfs root where class/drm/card1/device symlinks to the PCI device directory.
    _write(tmp_path / "proc/cpuinfo", "processor\t: 0\nmodel name\t: Test CPU 9000\n\n")
    _write(tmp_path / "sys/devices/system/cpu/cpu0/topology/thread_siblings_list", "0\n")
    sys_root = tmp_path / "sys"
    real_device = sys_root / "devices/pci0000:00/0000:00:08.1/0000:c3:00.0"
    for name, value in (
        ("vendor", "0x1002"),
        ("device", "0x1586"),
        ("subsystem_vendor", "0x103c"),
        ("subsystem_device", "0x8d01"),
        ("revision", "0xd1"),
    ):
        _write(real_device / name, value + "\n")
    _write(sys_root / "class/kfd/kfd/topology/nodes/1/properties", _kfd_node_text())
    symlink_device = sys_root / "class/drm/card1/device"
    symlink_device.parent.mkdir(parents=True, exist_ok=True)
    symlink_device.symlink_to("../../../devices/pci0000:00/0000:00:08.1/0000:c3:00.0")

    # When: machine identity is observed via the symlink path and via the resolved PCI path.
    from_symlink = observe_machine_identity(
        str(symlink_device), sys_root=sys_root, proc_root=tmp_path / "proc"
    )
    from_resolved = observe_machine_identity(
        str(real_device.resolve()), sys_root=sys_root, proc_root=tmp_path / "proc"
    )

    # Then: both paths produce identical machine identities with resolved sensor sources.
    assert from_symlink == from_resolved
    gpu = require_object(from_symlink["gpu"], "gpu")
    resolved_dir = real_device.resolve()
    assert gpu["device_path"] == str(resolved_dir)
    files = require_object(gpu["identity_files"], "identity_files")
    for name, raw_entry in files.items():
        assert require_object(raw_entry, name)["source"] == str(resolved_dir / name)
    target = require_object(gpu["architecture_target"], "architecture_target")
    assert target["status"] == "observed" and target["value"] == "gfx1151"
