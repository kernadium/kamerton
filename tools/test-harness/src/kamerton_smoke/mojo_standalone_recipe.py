"""Standalone CPU-only Mojo recipe verification (never imported on the shipping ROCm build)."""

from __future__ import annotations

import re
from typing import Protocol


class _TextReader(Protocol):
    def read_text(self, relative: str) -> str: ...


def verify_standalone_cpu_recipe_from_reader(reader: _TextReader, mojo_entry: str) -> None:
    """Fail closed if the standalone CPU Mojo recipe drifts from its isolated CPU-only inputs."""
    makefile = reader.read_text("src/mojo/Makefile")
    gates = reader.read_text("src/mojo/quality-gates.mk")
    required = (
        "MOJO_IMPORT_ROOT := src/mojo",
        "MOJO_CPU_ONLY_ROOT := build/mojo/cpu-only",
        "FORMATTER_SHIM_MANIFEST := src/rust/ryu-js-ffi/Cargo.toml",
        "NATIVE_ARTIFACT_OBJECT := build/mojo/posix_artifacts.o",
        "NATIVE_BUILD_INPUT_CPU_OBJECT := $(MOJO_CPU_ONLY_ROOT)/embedded_build_inputs.o",
        "MAX_QUERY_TRANSPORT_CPU_OBJECT := build/mojo/cpu-only/max_gpu_query_transport_cpu_only.o",
        "MAX_LINK_TRANSPORT_OBJECT := build/mojo/max_gpu_link_transport.o",
        "override export ROCR_VISIBLE_DEVICES := -1",
        "override export HIP_VISIBLE_DEVICES := -1",
        "override export CUDA_VISIBLE_DEVICES :=",
        "MOJO_STANDALONE_NO_GPU_ENV := "
        "env ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=",
    )
    if any(line not in makefile.splitlines() for line in required):
        raise ValueError("unresolved Mojo standalone CPU build configuration")
    verify_rule = makefile[makefile.index("verify-toolchain:") :].split("\n\n", 1)[0]
    required_probe_tokens = (
        'if [ "$(MOJO_STANDALONE_CPU)" = "1" ]; then',
        '$(MOJO_STANDALONE_NO_GPU_ENV) "$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) '
        "$(MOJO_WERROR_FLAGS) --print-effective-target $(NATIVE_ENTRY_POINT) 2>&1",
        "--target-triple",
        "--target-accelerator",
    )
    if any(token not in verify_rule for token in required_probe_tokens):
        raise ValueError("unresolved Mojo standalone CPU effective-target probe")
    if "MOJO_CPU_ONLY_ENGINE := $(MOJO_CPU_ONLY_ROOT)/kamerton-engine-mojo" not in (
        gates.splitlines()
    ):
        raise ValueError("unresolved Mojo standalone CPU output path binding")
    match = re.search(r"^build-mojo-engine-cpu:((?:[^\n\\]|\\\n)*)\n", gates, re.MULTILINE)
    expected = (
        "verify-max-toolchain formatter-shim $(NATIVE_ARTIFACT_OBJECT) "
        "$(MAX_QUERY_TRANSPORT_CPU_OBJECT) $(MAX_LINK_TRANSPORT_OBJECT) "
        "mojo-standalone-cpu-build-inputs"
    )
    if match is None or " ".join(match.group(1).replace("\\\n", " ").split()) != expected:
        raise ValueError("unresolved Mojo standalone CPU link input set")
    recipe = gates[gates.index("build-mojo-engine-cpu:") :].split("\n\n", 1)[0]
    if re.findall(r"\bsrc/[^\s\\]+", recipe) != ["src/rust", mojo_entry]:
        raise ValueError("unresolved Mojo standalone CPU entry input")
    required_recipe_tokens = (
        '$(MOJO_STANDALONE_NO_GPU_ENV) "$(MOJO)" build',
        '-Xlinker "$(FINAL_ROOT)/$(NATIVE_BUILD_INPUT_CPU_OBJECT)"',
        '-Xlinker "$(FINAL_ROOT)/$(MAX_QUERY_TRANSPORT_CPU_OBJECT)"',
        '-o "$(MOJO_CPU_ONLY_ENGINE)"',
    )
    forbidden_recipe_tokens = (
        "$(MAX_QUERY_TRANSPORT_OBJECT)",
        "$(MOJO_GATE_INPUT_OBJECT)",
        "$(MOJO_GATE_ENGINE)",
    )
    if any(token not in recipe for token in required_recipe_tokens) or any(
        token in recipe for token in forbidden_recipe_tokens
    ):
        raise ValueError("unresolved Mojo standalone CPU linker or output binding")
    typecheck_rule = gates[gates.index("_typecheck-mojo-engine-cpu:") :].split("\n\n", 1)[0]
    if '$(MOJO_STANDALONE_NO_GPU_ENV) "$(MOJO)" build' not in typecheck_rule:
        raise ValueError("unresolved Mojo standalone CPU typecheck no-accelerator prefix")
    metadata_rule = gates[gates.index("mojo-standalone-cpu-build-inputs:") :].split("\n\n", 1)[0]
    if (
        "$(call mojo_build_embedded_inputs,$(NATIVE_BUILD_INPUT_CPU_OBJECT),,--standalone-cpu)"
        not in metadata_rule
    ):
        raise ValueError("unresolved Mojo standalone CPU metadata input binding")
