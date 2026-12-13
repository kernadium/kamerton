"""Each actual contributing build proves optimization independently."""

from pathlib import Path

import pytest
from kamerton_benchmark.compiler_inputs.rust import NativeProducer
from kamerton_benchmark.jsonio import BenchmarkError, JsonValue, require_array, require_object
from kamerton_benchmark.measurement.measurement_build import (
    build_configuration,
    registered_build_commands,
)


@pytest.mark.parametrize(
    "commands",
    [
        pytest.param(
            [["cmake", "-B", "native"], ["julia", "-O2", "build.jl"]], id="native-unoptimized"
        ),
        pytest.param(
            [["cmake", "-B", "native", "-DCMAKE_BUILD_TYPE=Release"], ["cargo", "build"]],
            id="unoptimized-other-contributor",
        ),
        pytest.param(
            [
                ["cmake", "-B", "native", "-DCMAKE_BUILD_TYPE=Release"],
                ["cmake", "--build", "other"],
            ],
            id="unconfigured-build-directory",
        ),
    ],
)
def test_should_refuse_timing_when_any_contributing_build_is_unproven(
    commands: list[JsonValue],
) -> None:
    # Given: one optimized command cannot attest a different command or build directory.
    # When: timing admission joins every contributing command.
    with pytest.raises(BenchmarkError, match="explicit optimized"):
        build_configuration(commands, measured=True)
    # Then: unproven contributors do not inherit another program's optimization marker.
    assert build_configuration(commands, measured=False)["optimized"] is False


@pytest.mark.parametrize(
    "engine",
    [
        pytest.param("cpp_hip", id="hip"),
        pytest.param("cpp_kokkos", id="kokkos"),
        pytest.param("julia", id="julia"),
    ],
)
def test_should_join_release_configuration_when_actual_registered_contributors_are_optimized(
    engine: str,
) -> None:
    # Given: the composed real registry, including CMake configure/build and Julia commands.
    root = Path(__file__).resolve().parents[4]
    commands = registered_build_commands(root, engine)
    # When: each build joins its own explicit optimization or exact configured directory.
    observed = build_configuration(commands, measured=True)
    # Then: every current optimized contributor is proved without compiler execution.
    assert observed["optimized"] is True
    assert observed["instrumented_or_debug"] is False


def test_should_refuse_unoptimized_julia_when_other_language_helper_is_release() -> None:
    # Given: a Release native helper followed by an explicitly unoptimized Julia runtime build.
    commands: list[JsonValue] = [
        ["cmake", "-DCMAKE_BUILD_TYPE=Release"],
        ["env", "JULIA_NUM_THREADS=1", "julia", "-O0", "build.jl"],
    ]
    # When: the existing classifier joins this multi-language registered component.
    with pytest.raises(BenchmarkError, match="optimized, non-instrumented"):
        build_configuration(commands, measured=True)
    # Then: another language's Release marker cannot stand in for actual Julia optimization.
    assert build_configuration(commands, measured=False)["optimized"] is False


def _rust_optimized_commands() -> list[JsonValue]:
    root = Path(__file__).resolve().parents[4]
    return registered_build_commands(root, "rust_optimized")


def test_should_attest_only_the_native_producer_when_its_receipt_selected_it() -> None:
    # Given: the real Rust optimized rows (native release, WASM release, copy-only packaging).
    commands = _rust_optimized_commands()
    producer = NativeProducer(0, commands[0])
    # When: timing admission classifies them with and without the receipt-selected producer.
    with pytest.raises(BenchmarkError, match="explicit optimized"):
        build_configuration(commands, measured=True)
    observed = build_configuration(commands, measured=True, producer=producer)
    # Then: only the native producer is attested, every row is retained and the scope says so.
    assert observed["optimized"] is True
    assert observed["instrumented_or_debug"] is False
    assert observed["commands"] == commands
    scope = require_object(observed["optimization_scope"], "scope")
    assert scope["kind"] == "native_compiler_producer"
    assert scope["build_index"] == 0


@pytest.mark.parametrize(
    "change",
    [
        pytest.param("debug", id="native-without-release"),
        pytest.param("instrumented", id="native-instrumented"),
    ],
)
def test_should_refuse_timing_when_the_native_producer_is_unoptimized_or_instrumented(
    change: str,
) -> None:
    # Given: the real rows with only the native producer weakened; the WASM row stays release.
    commands = _rust_optimized_commands()
    native = [item for item in require_array(commands[0], "native") if item != "--release"]
    if change == "instrumented":
        native = [*require_array(commands[0], "native"), "--features", "instrument"]
    commands[0] = native
    # When: timing admission classifies them with the receipt-selected producer.
    with pytest.raises(BenchmarkError, match="explicit optimized"):
        build_configuration(commands, measured=True, producer=NativeProducer(0, native))
    # Then: another row's release build cannot stand in for the measured executable's producer.
    assert build_configuration(commands, measured=False, producer=NativeProducer(0, native))[
        "optimized"
    ] is (change == "instrumented")


@pytest.mark.parametrize(
    ("index", "argv_change"),
    [
        pytest.param(3, False, id="index-outside-registry"),
        pytest.param(1, False, id="wasm-row-named-as-producer"),
        pytest.param(0, True, id="argv-differs-from-registry"),
    ],
)
def test_should_refuse_a_producer_when_it_is_not_the_registered_command(
    index: int, argv_change: bool
) -> None:
    # Given: a producer whose index or command differs from the registered native row.
    commands = _rust_optimized_commands()
    argv = (
        [*require_array(commands[0], "native"), "--features", "x"] if argv_change else commands[0]
    )
    # When: timing admission classifies the real rows with it.
    with pytest.raises(BenchmarkError) as caught:
        build_configuration(commands, measured=True, producer=NativeProducer(index, argv))
    # Then: a producer must be exactly the registered command at its index.
    assert caught.value.code == "BENCH_MEAS_BUILD"
