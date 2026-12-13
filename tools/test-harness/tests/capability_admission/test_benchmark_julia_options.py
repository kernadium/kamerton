"""Pinned Julia option grammar controls, not compiler or benchmark evidence."""

import pytest
from kamerton_benchmark.jsonio import BenchmarkError
from kamerton_benchmark.measurement.measurement_build import build_configuration


@pytest.mark.parametrize(
    "option,value",
    [
        pytest.param("-H", "fixture/julia", id="short-home"),
        pytest.param("--home", "fixture/julia", id="long-home"),
        pytest.param("--machine-file", "machines", id="machine-file"),
        pytest.param("-t", "1", id="short-threads"),
        pytest.param("--threads", "1", id="long-threads"),
        pytest.param("-p", "1", id="short-procs"),
        pytest.param("--procs", "1", id="long-procs"),
        pytest.param("-J", "image.so", id="short-sysimage"),
        pytest.param("--sysimage", "image.so", id="long-sysimage"),
        pytest.param("-C", "native", id="short-cpu-target"),
        pytest.param("--cpu-target", "native", id="long-cpu-target"),
        pytest.param("--gcthreads", "1", id="gc-threads"),
        pytest.param("--startup-file", "no", id="startup-file"),
        pytest.param("--handle-signals", "yes", id="handle-signals"),
        pytest.param("--sysimage-native-code", "yes", id="sysimage-native-code"),
        pytest.param("--compiled-modules", "existing", id="compiled-modules"),
        pytest.param("--pkgimages", "yes", id="pkgimages"),
        pytest.param("--banner", "no", id="banner"),
        pytest.param("--color", "no", id="color"),
        pytest.param("--history-file", "no", id="history-file"),
        pytest.param("--depwarn", "error", id="depwarn"),
        pytest.param("--warn-overwrite", "yes", id="warn-overwrite"),
        pytest.param("--warn-scope", "yes", id="warn-scope"),
        pytest.param("--min-optlevel", "2", id="min-optlevel"),
        pytest.param("--inline", "yes", id="inline"),
        pytest.param("--check-bounds", "auto", id="check-bounds"),
        pytest.param("--math-mode", "ieee", id="math-mode"),
        pytest.param("--heap-size-hint", "1G", id="heap-size-hint"),
        pytest.param("--compile", "yes", id="compile"),
        pytest.param("--output-o", "output.o", id="output-o"),
        pytest.param("--output-ji", "output.ji", id="output-ji"),
        pytest.param("--output-unopt-bc", "output.bc", id="output-unopt-bc"),
        pytest.param("--output-bc", "output.bc", id="output-bc"),
        pytest.param("--output-asm", "output.s", id="output-asm"),
        pytest.param("--compress-sysimage", "yes", id="compress-sysimage"),
        pytest.param("--output-incremental", "yes", id="output-incremental"),
        pytest.param("--timeout-for-safepoint-straggler", "1", id="safepoint-timeout"),
        pytest.param("--trace-compile", "trace.jl", id="trace-compile"),
        pytest.param("--task-metrics", "yes", id="task-metrics"),
        pytest.param("--permalloc-pkgimg", "yes", id="permalloc-pkgimg"),
        pytest.param("--trim", "safe", id="trim"),
        pytest.param("--trace-eval", "trace.jl", id="trace-eval"),
        pytest.param("--hard-heap-limit", "1G", id="hard-heap-limit"),
        pytest.param("--heap-target-increment", "1G", id="heap-target-increment"),
    ],
)
def test_should_refuse_optimized_attestation_when_override_follows_required_option_value(
    option: str,
    value: str,
) -> None:
    # Given: a pinned Julia required option, its separate value, and an actual final -O0.
    command = ["julia", "-O2", option, value, "-O0", "build.jl"]
    # When: the classifier reads the whole runtime prefix, not just its first option.
    with pytest.raises(BenchmarkError, match="optimized, non-instrumented") as failure:
        build_configuration([list(command)], measured=True)
    # Then: a value cannot disguise the final nonoptimized runtime selection.
    assert failure.value.code == "BENCH_MEAS_BUILD"


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(["-O0", "--project", "build.jl", "-O2"], id="bare-project-program-boundary"),
        pytest.param(["-O2", "-H"], id="missing-home-value"),
        pytest.param(["-O2", "--machine-file"], id="missing-machine-file-value"),
        pytest.param(["-O2"], id="missing-program"),
        pytest.param(["-O2", "--"], id="missing-program-after-boundary"),
        pytest.param(["-O2", "--unknown", "build.jl"], id="unknown-option"),
        pytest.param(["-O0", "--", "build.jl", "-O2"], id="explicit-program-boundary"),
        pytest.param(["-O2", "-e", "println(1)"], id="eval"),
        pytest.param(["-O2", "-E", "1"], id="print"),
        pytest.param(["-O2", "--eval=1"], id="attached-eval"),
        pytest.param(["-O2", "--print", "1"], id="long-print"),
        pytest.param(["-O2", "--print=1"], id="attached-long-print"),
        pytest.param(["-O2", "-E1"], id="attached-short-print"),
        pytest.param(["-O2", "-L", "init.jl", "build.jl"], id="load"),
        pytest.param(["-O2", "--load=init.jl", "build.jl"], id="attached-load"),
        pytest.param(["-O2", "-m", "Package", "-O0"], id="module-entrypoint"),
        pytest.param(["-O2", "--module=Package"], id="attached-module"),
    ],
)
def test_should_refuse_optimized_attestation_when_julia_program_boundary_or_code_is_unproven(
    arguments: list[str],
) -> None:
    # Given: missing/unknown option values, immediate code, or a marker after the program.
    # When: the same classifier considers this actual Julia prefix for timing.
    with pytest.raises(BenchmarkError, match="optimized, non-instrumented") as failure:
        build_configuration([["julia", *arguments]], measured=True)
    # Then: no ordinary optimized script build is claimed for the unproven command.
    assert failure.value.code == "BENCH_MEAS_BUILD"


@pytest.mark.parametrize(
    "arguments",
    [
        pytest.param(["-H", "fixture/julia", "-O2", "build.jl"], id="home-before-optimization"),
        pytest.param(["-Hfixture/julia", "-O2", "build.jl"], id="attached-short-home"),
        pytest.param(["--home=fixture/julia", "-O2", "build.jl"], id="attached-long-home"),
        pytest.param(["--machine-file", "machines", "-O2", "build.jl"], id="machine-file"),
        pytest.param(["-O2", "--project", "build.jl", "-O0"], id="bare-project-program-arguments"),
        pytest.param(["-O2", "--project=owned", "build.jl"], id="attached-project"),
        pytest.param(["-O2", "-g", "build.jl"], id="optional-debug-info"),
        pytest.param(["-O2", "-g0", "build.jl"], id="attached-debug-info"),
        pytest.param(["-O2", "--", "build.jl", "-O0"], id="explicit-program-arguments"),
    ],
)
def test_should_admit_optimized_script_when_values_and_program_arguments_are_distinct(
    arguments: list[str],
) -> None:
    # Given: an explicit -O2 and valid separate/attached runtime option values.
    # When: the classifier stops at the program instead of reading its arguments as Julia flags.
    configuration = build_configuration([["julia", *arguments]], measured=True)
    # Then: only the runtime prefix determines the attested optimization selection.
    assert configuration["optimized"] is True
