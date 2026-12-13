"""The HIP route's compile target: the override, else the one GPU in the KFD topology."""

from collections.abc import Sequence
from pathlib import Path

import pytest

from kamerton_iree.kernels import runtime_identity
from kamerton_iree.kernels.errors import TargetIdentityNotObservedError
from kamerton_iree.kernels.execution_target import HIP_TARGET, LOCAL_TASK_TARGET


def _topology(directory: Path, versions: tuple[int, ...]) -> Path:
    """A KFD topology with one node per version; version 0 is a CPU agent."""
    for node, encoded in enumerate(versions):
        (directory / str(node)).mkdir()
        (directory / str(node) / "properties").write_text(
            f"cpu_cores_count 0\ngfx_target_version {encoded}\nsimd_count 40\n", encoding="ascii"
        )
    return directory


@pytest.fixture
def detected(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> pytest.MonkeyPatch:
    """No override; the test supplies the topology the detection reads."""
    monkeypatch.delenv(runtime_identity.HIP_TARGET_SETTING, raising=False)
    monkeypatch.setattr(runtime_identity, "_KFD_TOPOLOGY_NODES", tmp_path / "nodes")
    (tmp_path / "nodes").mkdir()
    runtime_identity.hip_target_architecture.cache_clear()
    return monkeypatch


@pytest.mark.usefixtures("detected")
@pytest.mark.parametrize(
    ("versions", "expected"),
    (
        pytest.param((0, 110501), "gfx1151", id="apu-cpu-and-gpu-nodes"),
        pytest.param((0, 90010, 90010), "gfx90a", id="two-gpus-of-one-isa-hex-stepping"),
        pytest.param((110000,), "gfx1100", id="one-gpu-node"),
    ),
)
def test_should_compile_for_the_present_gpu_when_no_override_is_set(
    tmp_path: Path, versions: tuple[int, ...], expected: str
) -> None:
    # Given: a KFD topology whose GPU nodes all report one ISA
    _topology(tmp_path / "nodes", versions)

    # When: the HIP route resolves its compile target and arguments
    architecture = HIP_TARGET.target_architecture
    arguments = HIP_TARGET.compiler_arguments

    # Then: both name the present GPU's ISA, enable split-reduction, and omit CPU data-tiling
    assert architecture == expected
    assert "--iree-dispatch-creation-enable-split-reduction" in arguments
    assert "--iree-opt-data-tiling" not in arguments
    assert arguments[-1] == f"--iree-rocm-target={expected}"


@pytest.mark.usefixtures("detected")
@pytest.mark.parametrize(
    ("versions", "reason"),
    (
        pytest.param((0,), "no AMD GPU", id="cpu-only-machine"),
        pytest.param((), "no AMD GPU", id="empty-topology"),
        pytest.param((110501, 90402), "several ISAs", id="two-different-gpus"),
    ),
)
def test_should_refuse_the_hip_route_when_no_single_gpu_isa_is_present(
    tmp_path: Path, versions: tuple[int, ...], reason: str
) -> None:
    # Given: a topology with no GPU, or GPUs of two ISAs, and no override
    _topology(tmp_path / "nodes", versions)

    # When: the HIP route asks for its compile target
    with pytest.raises(TargetIdentityNotObservedError, match=reason) as failure:
        runtime_identity.hip_target_architecture()

    # Then: the refusal names the override that would choose a target
    assert runtime_identity.HIP_TARGET_SETTING in str(failure.value)


@pytest.mark.usefixtures("detected")
def test_should_leave_the_cpu_route_working_when_the_machine_has_no_gpu(tmp_path: Path) -> None:
    # Given: a machine whose topology lists only its CPU
    _topology(tmp_path / "nodes", (0,))

    # When: the CPU route reads its own target and arguments
    architecture = LOCAL_TASK_TARGET.target_architecture
    arguments = LOCAL_TASK_TARGET.compiler_arguments

    # Then: it compiles for the host CPU with data-tiling and never asked for a GPU
    assert architecture == "host"
    assert "--iree-llvmcpu-target-cpu=host" in arguments
    assert "--iree-opt-data-tiling" in arguments


@pytest.mark.parametrize(
    ("override", "accepted"),
    (
        pytest.param("gfx942", True, id="named-isa"),
        pytest.param("gfx1151", True, id="this-machines-isa"),
        pytest.param("native", False, id="not-an-isa"),
        pytest.param("gfx1151 --iree-flag", False, id="argument-injection"),
    ),
)
def test_should_use_only_a_well_formed_override_when_one_is_set(
    detected: pytest.MonkeyPatch, tmp_path: Path, override: str, accepted: bool
) -> None:
    # Given: a topology with this machine's GPU and an explicit override
    _topology(tmp_path / "nodes", (0, 110501))
    detected.setenv(runtime_identity.HIP_TARGET_SETTING, override)

    # When: the HIP route resolves its compile target
    if accepted:
        resolved = runtime_identity.hip_target_architecture()
    else:
        with pytest.raises(TargetIdentityNotObservedError, match="must name one AMD GPU ISA"):
            runtime_identity.hip_target_architecture()
        resolved = None

    # Then: a well-formed override wins over the topology; anything else is refused
    assert resolved == (override if accepted else None)


@pytest.mark.parametrize(
    ("encoded", "expected"),
    (
        pytest.param(110501, "gfx1151", id="gfx1151"),
        pytest.param(90010, "gfx90a", id="stepping-10-is-a"),
        pytest.param(90012, "gfx90c", id="stepping-12-is-c"),
        pytest.param(120001, "gfx1201", id="gfx1201"),
        pytest.param(90402, "gfx942", id="gfx942"),
    ),
)
def test_should_write_minor_and_stepping_in_hex_when_a_target_version_is_decoded(
    encoded: int, expected: str
) -> None:
    # Given: one KFD gfx_target_version value
    # When: the HIP route decodes it
    decoded = runtime_identity.isa_from_target_version(encoded)
    # Then: steppings of 10 and above become hex letters
    assert decoded == expected


def test_should_reject_a_decimal_decode_when_the_rows_are_checked() -> None:
    # Given: a mutant that writes the stepping in decimal, as a careless decode would, and the
    # literal rows of the decode test above
    def decimal_decode(encoded: int) -> str:
        return f"gfx{encoded // 10000}{encoded // 100 % 100}{encoded % 100}"

    decode_test = test_should_write_minor_and_stepping_in_hex_when_a_target_version_is_decoded
    marks: Sequence[pytest.Mark] = getattr(decode_test, "pytestmark", ())
    (mark,) = marks
    rows = [_decoded_row(row.values) for row in mark.args[1]]

    # When: the mutant decodes the same rows
    wrong = [expected for encoded, expected in rows if decimal_decode(encoded) != expected]

    # Then: the rows tell it apart (both steppings of 10 and above), while the real decode passes
    assert wrong == ["gfx90a", "gfx90c"]
    assert all(
        runtime_identity.isa_from_target_version(encoded) == expected for encoded, expected in rows
    )


def _decoded_row(values: Sequence[object]) -> tuple[int, str]:
    """One decode row's encoded version and expected ISA name, with their types checked."""
    encoded, expected = values
    assert isinstance(encoded, int)
    assert isinstance(expected, str)
    return encoded, expected
