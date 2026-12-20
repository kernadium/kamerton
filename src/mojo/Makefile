# Keep going after a failed target: the test gate runs independent groups
# (normal, strict, GPU, AOT and host-transport tests), and stopping at the
# first failing group would leave every later group without a result. Make
# still exits non-zero when any target fails.
MAKEFLAGS += --keep-going
.DELETE_ON_ERROR:

MOJO ?= mojo
# MAX package metadata comes from the Python environment that provides the Mojo launcher.
MAX_PYTHON ?= $(dir $(realpath $(shell command -v $(MOJO) 2>/dev/null)))python3
MOJO_CALIBRATED_PYTHON ?= $(FINAL_ROOT)/.venv/bin/python
CC ?= cc
# Selected Linux/POSIX/libdl API visibility is a compiler input, not an authored
# reserved macro or an inference about device capabilities.
MOJO_NATIVE_C_CPPFLAGS := -D_GNU_SOURCE
RUSTC ?= rustc

# Observed compiler CLI and installed MAX distribution versions.
# Keep exact whole-string/version equality guards.
EXPECTED_MOJO_VERSION := Mojo 1.2.0 (2016d0cd)
EXPECTED_MAX_VERSION := 26.7.0
# hardware: compile_target mojo_gpu_max_bf16. Every Mojo compile passes an
# explicit accelerator. The default is the GPU in this machine, read when make
# starts from the kernel's KFD topology (each GPU node's gfx_target_version,
# major * 10000 + minor * 100 + stepping), which opens no device. Override with
# MOJO_MAX_TARGET_ACCELERATOR=<arch> to build for another GPU, to choose between
# several, or to cross-compile on a machine without one. The target names what
# was built for, not a capability: a different target changes compiler
# attributes and code and needs its own image evidence and device qualification.
KFD_TOPOLOGY_NODES ?= /sys/class/kfd/kfd/topology/nodes
KFD_DEVICE ?= /dev/kfd
MOJO_STANDALONE_CPU ?= 0
_MOJO_STANDALONE_CPU_ONLY_GOALS := Release-cpu build-mojo-engine-cpu \
	mojo-standalone-cpu-build-inputs typecheck-mojo-engine-cpu \
	_typecheck-mojo-engine-cpu format-mojo-cpu lint-mojo-native-cpu \
	test-mojo-cpu-only-gates test-max-link-transport-cpu-only \
	test-max-link-file-hash-cpu-only
ifeq ($(MOJO_STANDALONE_CPU),0)
ifneq ($(strip $(MAKECMDGOALS)),)
ifeq ($(strip $(filter-out $(_MOJO_STANDALONE_CPU_ONLY_GOALS),$(MAKECMDGOALS))),)
MOJO_STANDALONE_CPU := 1
endif
endif
endif
ifeq ($(MOJO_STANDALONE_CPU),1)
MOJO_DETECTED_ACCELERATORS :=
MOJO_MAX_TARGET_ACCELERATOR :=
MOJO_MAX_TARGET_FLAGS :=
MOJO_CPU_TARGET_FLAGS :=
override export ROCR_VISIBLE_DEVICES := -1
override export HIP_VISIBLE_DEVICES := -1
override export CUDA_VISIBLE_DEVICES :=
# Explicit per-command prefix repeats the override exports so static recipe
# checks verify the hidden-GPU mask directly on build, typecheck, and probe commands.
MOJO_STANDALONE_NO_GPU_ENV := env ROCR_VISIBLE_DEVICES=-1 HIP_VISIBLE_DEVICES=-1 CUDA_VISIBLE_DEVICES=
else
MOJO_DETECTED_ACCELERATORS := $(shell cat $(KFD_TOPOLOGY_NODES)/*/properties 2>/dev/null \
	| awk '$$1 == "gfx_target_version" && $$2 > 0 { printf "gfx%d%x%x\n", $$2 / 10000, ($$2 / 100) % 100, $$2 % 100 }' \
	| sort -u)
MOJO_MAX_TARGET_ACCELERATOR ?= $(MOJO_DETECTED_ACCELERATORS)
MOJO_MAX_TARGET_FLAGS := --target-accelerator=$(strip $(MOJO_MAX_TARGET_ACCELERATOR))
# CPU-only compiles pass the same explicit target, so the compiler never opens a
# GPU to look for one. With no GPU and no override there is nothing to open, and
# they compile for no accelerator.
MOJO_CPU_TARGET_FLAGS := $(if $(strip $(MOJO_MAX_TARGET_ACCELERATOR)),$(MOJO_MAX_TARGET_FLAGS))
MOJO_STANDALONE_NO_GPU_ENV :=
endif
# Every Mojo compile and run treats compiler warnings as errors by default.
# Override MOJO_WERROR_FLAGS= (empty) only when diagnosing warnings under a
# newer Mojo compiler before fixing them.
MOJO_WERROR_FLAGS ?= --Werror
# test_contract: contraction-off lanes execute independent exact CPU checks.
STRICT_GPU_TEST_DEFINE := -D KAMERTON_GPU_STRICT_REFERENCE_REQUIRED
MOJO_LANE_ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
MOJO_MAKEFILE := $(firstword $(MAKEFILE_LIST))
FINAL_ROOT := $(abspath $(MOJO_LANE_ROOT)/../..)
MOJO_IMPORT_ROOT := src/mojo
MOJO_BUILD_JOBS ?= 4
MOJO_CPU_GATE_JOBS ?= $(MOJO_BUILD_JOBS)
MOJO_TEST_JOBS ?= $(MOJO_BUILD_JOBS)
MOJO_TEST_INPUTS_STAMP := build/mojo/.mojo-inputs.sha256
MOJO_CPU_ONLY_ROOT := build/mojo/cpu-only
MOJO_CPU_ONLY_TEST_STAMP := $(MOJO_CPU_ONLY_ROOT)/.mojo-inputs.sha256
FORMATTER_SHIM_MANIFEST := src/rust/ryu-js-ffi/Cargo.toml
FORMATTER_SHIM_TARGET_DIRECTORY := build/rust
FORMATTER_SHIM_STATIC_LIBRARY := $(FINAL_ROOT)/build/rust/release/libkamerton_ryu_js_ffi.a
FORMATTER_SHIM_KAT := src/mojo/tests/ryu_js_formatter_ffi_kat.mojo
CONFIGURATION_CODEC_KAT := src/mojo/tests/configuration/configuration_codec_kat.mojo
# Native candidate target: Linux/POSIX filesystem glue and libc only; no registration or GPU claim.
NATIVE_ARTIFACT_OBJECT := build/mojo/posix_artifacts.o
NATIVE_BUILD_INPUT_OBJECT := build/mojo/embedded_build_inputs.o
NATIVE_BUILD_INPUT_CPU_OBJECT := $(MOJO_CPU_ONLY_ROOT)/embedded_build_inputs.o
MAX_QUERY_TRANSPORT_OBJECT := build/mojo/max_gpu_query_transport.o
MAX_QUERY_TRANSPORT_CPU_OBJECT := build/mojo/cpu-only/max_gpu_query_transport_cpu_only.o
MAX_LINK_TRANSPORT_OBJECT := build/mojo/max_gpu_link_transport.o
# Existing JIT recipes use shared-library packaging, not AOT .o/.a inputs.
# Check the loader against the active C ABI/source; shipping AOT still links
# statically. This is not new number-conversion code.
MAX_JIT_SUPPORT_LIBRARY := build/mojo/libmojo_jit_support.so
MAX_JIT_SUPPORT_SOURCES := src/mojo/native/posix_artifacts.c \
	src/mojo/native/embedded_build_inputs.c src/mojo/native/max_gpu_query_transport.c \
	src/mojo/native/max_gpu_link_transport.c
MAX_JIT_SUPPORT_CPU_LIBRARY := $(MOJO_CPU_ONLY_ROOT)/libmojo_jit_support.so
MAX_JIT_SUPPORT_CPU_SOURCES := src/mojo/native/posix_artifacts.c \
	src/mojo/native/embedded_build_inputs.c src/mojo/native/max_gpu_query_transport_cpu_only.c \
	src/mojo/native/max_gpu_link_transport.c
ifeq ($(MOJO_STANDALONE_CPU),1)
MOJO_ACTIVE_OUT_ROOT := $(MOJO_CPU_ONLY_ROOT)
MOJO_ACTIVE_TEST_STAMP := $(MOJO_CPU_ONLY_TEST_STAMP)
MOJO_ACTIVE_BUILD_INPUT_OBJECT := $(NATIVE_BUILD_INPUT_CPU_OBJECT)
MOJO_ACTIVE_QUERY_TRANSPORT_OBJECT := $(MAX_QUERY_TRANSPORT_CPU_OBJECT)
MOJO_ACTIVE_JIT_SUPPORT_LIBRARY := $(MAX_JIT_SUPPORT_CPU_LIBRARY)
else
MOJO_ACTIVE_OUT_ROOT := build/mojo
MOJO_ACTIVE_TEST_STAMP := $(MOJO_TEST_INPUTS_STAMP)
MOJO_ACTIVE_BUILD_INPUT_OBJECT := $(NATIVE_BUILD_INPUT_OBJECT)
MOJO_ACTIVE_QUERY_TRANSPORT_OBJECT := $(MAX_QUERY_TRANSPORT_OBJECT)
MOJO_ACTIVE_JIT_SUPPORT_LIBRARY := $(MAX_JIT_SUPPORT_LIBRARY)
endif
FORMATTER_SHIM_KAT_BINARY := $(MOJO_ACTIVE_OUT_ROOT)/ryu_js_formatter_ffi_kat
FORMATTER_SHIM_STRICT_KAT_BINARY := $(MOJO_ACTIVE_OUT_ROOT)/ryu_js_formatter_ffi_kat_strict
CONFIGURATION_CODEC_KAT_BINARY := $(MOJO_ACTIVE_OUT_ROOT)/configuration_codec_kat
CONFIGURATION_CODEC_STRICT_KAT_BINARY := $(MOJO_ACTIVE_OUT_ROOT)/configuration_codec_kat_strict
# Retained formatter native-static-libs; re-attest if its Rust toolchain changes.
MAX_JIT_RUST_NATIVE_LIBRARIES := -lgcc_s -lutil -lrt -lpthread -lm -ldl -lc
MAX_COMPILED_ROUTE_EVIDENCE ?=
# Installed ROCm SDK stream-hash fixture, not a GPU capability claim. Its test
# receives the size and SHA-256 that stat and sha256sum measure at build time,
# so a container update that replaces the file cannot leave the test stale.
# The SDK location: ROCM_PATH when set, otherwise discovered once from hipconfig in PATH.
# Standalone CPU mode never queries hipconfig; SDK-consuming targets validate via verify-rocm-sdk.
ifeq ($(MOJO_STANDALONE_CPU),1)
ROCM_PATH :=
else ifeq ($(origin ROCM_PATH),undefined)
ROCM_PATH := $(strip $(shell hipconfig --rocmpath 2>/dev/null))
else
ROCM_PATH := $(strip $(ROCM_PATH))
endif
MAX_STREAM_HASH_FILE ?= $(if $(ROCM_PATH),$(realpath $(ROCM_PATH)/lib/llvm/lib/libLLVM.so.24.0git))
ROCM_INCLUDE_ROOT ?= $(if $(ROCM_PATH),$(ROCM_PATH)/include)
MOJO_DECISION_DIRECTORY ?= $(FINAL_ROOT)/spec/decisions
NATIVE_ENGINE_BINARY := $(MOJO_ACTIVE_OUT_ROOT)/native-process-fixture/kamerton-engine-mojo
NATIVE_ENTRY_POINT := src/mojo/kamerton-engine-mojo.mojo
NATIVE_PROCESS_TEST_OBJECT := $(MOJO_ACTIVE_OUT_ROOT)/native_process_test_support.o
NATIVE_PROCESS_TEST_BINARY := $(MOJO_ACTIVE_OUT_ROOT)/ordinary_native_process_tests
NO_ACCELERATOR_REFUSAL_TEST_BINARY := $(MOJO_CPU_ONLY_ROOT)/no_accelerator_gpu_refusal_tests
# Optimizer persistence uses the same locked canonical-number formatter as configuration.
MOJO_FORMATTER_TESTS := \
	src/mojo/tests/runner/execution_target_tests.mojo \
	src/mojo/tests/runner/ordinary_session_tests.mojo \
	src/mojo/tests/runner/ordinary_session_delayed_completion_tests.mojo \
	src/mojo/tests/runner/json_number_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_q8_identity_tests.mojo \
	src/mojo/tests/ordinary/ordinary_forward_sequence_bounds_tests.mojo \
	src/mojo/tests/engine/resident_prediction_tests.mojo \
	src/mojo/tests/ordinary/ordinary_forward_sequence_tests.mojo \
	src/mojo/tests/ordinary/ordinary_cyclic_train_admission_tests.mojo \
	src/mojo/tests/ordinary/ordinary_cyclic_train_producer_tests.mojo \
	src/mojo/tests/ordinary/ordinary_cyclic_train_session_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_portable_state_tests.mojo \
	src/mojo/tests/cpu_train_residency_tests.mojo \
	src/mojo/tests/engine/engine_capability_tests.mojo \
	src/mojo/tests/runner/runner_diagnostic_snapshot_tests.mojo \
	src/mojo/tests/ordinary/ordinary_cached_forward_tests.mojo \
	src/mojo/tests/ordinary/ordinary_model_trainer_tests.mojo \
	src/mojo/tests/runner/runner_graph_snapshot_tests.mojo \
	src/mojo/tests/runner/runner_snapshot_producer_identity_tests.mojo \
	src/mojo/tests/ordinary/ordinary_backward_tests.mojo \
	src/mojo/tests/ordinary/ordinary_forward_tests.mojo \
	src/mojo/tests/runner/runner_tensor_artifacts_tests.mojo \
	src/mojo/tests/initialization_input_tests.mojo \
	src/mojo/tests/ordinary/ordinary_initialization_tests.mojo \
	src/mojo/tests/runner/runner_dispatch_tests.mojo \
	src/mojo/tests/runner/runner_request_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_load_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_dump_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_compatibility_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_shape_budget_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_reset_tests.mojo \
	src/mojo/tests/optimizer/reset/optimizer_reset_material_receipt_tests.mojo \
	src/mojo/tests/optimizer/reset/optimizer_reset_evidence_tests.mojo \
	src/mojo/tests/diagnostic/diagnostic_reset_tests.mojo \
	src/mojo/tests/optimizer/step/optimizer_step_tests.mojo \
	src/mojo/tests/optimizer/step/optimizer_step_hybrid_tests.mojo \
	src/mojo/tests/optimizer/step/optimizer_step_parallel_cpu_tests.mojo \
	src/mojo/tests/optimizer/step/optimizer_step_q8_binary_search_tests.mojo
MOJO_TESTS := \
	src/mojo/tests/runner/execution_target_tests.mojo \
	src/mojo/tests/runner/ordinary_session_tests.mojo \
	src/mojo/tests/runner/ordinary_session_delayed_completion_tests.mojo \
	src/mojo/tests/runner/json_number_tests.mojo \
	src/mojo/tests/runner/init_reset_semantic_versions_tests.mojo \
	src/mojo/tests/runner/selftest_generator_inputs_tests.mojo \
	src/mojo/tests/runner/consumed_metadata_tests.mojo \
	src/mojo/tests/runner/execution_profile_repeatability_tests.mojo \
	src/mojo/tests/optimizer/step/q8_zero_free_tests.mojo \
	src/mojo/tests/optimizer/step/q8_hard_case_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_q8_identity_tests.mojo \
	src/mojo/tests/ordinary/ordinary_forward_sequence_bounds_tests.mojo \
	src/mojo/tests/engine/resident_prediction_tests.mojo \
	src/mojo/tests/ordinary/ordinary_forward_sequence_tests.mojo \
	src/mojo/tests/ordinary/ordinary_cyclic_train_admission_tests.mojo \
	src/mojo/tests/ordinary/ordinary_cyclic_train_producer_tests.mojo \
	src/mojo/tests/ordinary/ordinary_cyclic_train_session_tests.mojo \
	src/mojo/tests/result_validation_reporting_tests.mojo \
	src/mojo/tests/modular_matmul/modular_matmul_suitability_probe.mojo \
	src/mojo/tests/max_gpu/link/max_gpu_link_evidence_tests.mojo \
	src/mojo/tests/max_gpu/link/max_gpu_link_authentication_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_current_producer_tests.mojo \
	src/mojo/tests/max_gpu/compiled/max_gpu_compiled_non_use_tests.mojo \
	src/mojo/tests/mojo_catalog_registration_tests.mojo \
	src/mojo/tests/max_gpu/cache/max_gpu_cache_facts_tests.mojo \
	src/mojo/tests/max_gpu/query/max_gpu_query_binding_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_capabilities_result_tests.mojo \
	src/mojo/tests/selftest/selftest_build_owned_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_capability_facts_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_route_selection_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_portable_state_tests.mojo \
	src/mojo/tests/cpu_train_residency_tests.mojo \
	src/mojo/tests/runner/runner_diagnostic_snapshot_tests.mojo \
	src/mojo/tests/selftest/selftest_common_tests.mojo \
	src/mojo/tests/selftest/selftest_graph_tests.mojo \
	src/mojo/tests/selftest/selftest_optimizer_tests.mojo \
	src/mojo/tests/selftest/selftest_tests.mojo \
	src/mojo/tests/selftest/selftest_output_identity_tests.mojo \
	src/mojo/tests/ordinary/ordinary_cached_forward_tests.mojo \
	src/mojo/tests/ordinary/ordinary_model_trainer_tests.mojo \
	src/mojo/tests/runner/runner_graph_snapshot_tests.mojo \
	src/mojo/tests/runner/runner_snapshot_producer_identity_tests.mojo \
	src/mojo/tests/runner/runner_snapshot_inventory_tests.mojo \
	src/mojo/tests/ordinary/ordinary_backward_tests.mojo \
	src/mojo/tests/engine/engine_activation_cache_state_tests.mojo \
	src/mojo/tests/ordinary/ordinary_forward_tests.mojo \
	src/mojo/tests/runner/runner_tensor_artifacts_tests.mojo \
	src/mojo/tests/initialization_input_tests.mojo \
	src/mojo/tests/ordinary/ordinary_initialization_tests.mojo \
	src/mojo/tests/runner/runner_dispatch_tests.mojo \
	src/mojo/tests/configuration/configuration_tests.mojo \
	src/mojo/tests/parameter/parameter_shape_plan_tests.mojo \
	src/mojo/tests/data_type_tests.mojo \
	src/mojo/tests/tensor_extent_tests.mojo \
	src/mojo/tests/portable_tensor_payload_tests.mojo \
	src/mojo/tests/tensor_conversion_tests.mojo \
	src/mojo/tests/finite_values_tests.mojo \
	src/mojo/tests/core/core_kernels_cpu_tests.mojo \
	src/mojo/tests/core/core_conversion_and_projection_edge_tests.mojo \
	src/mojo/tests/core/cpu_projection_scratch_overwrite_tests.mojo \
	src/mojo/tests/core/core_rms_norm_edge_tests.mojo \
	src/mojo/tests/core/core_elementwise_edge_tests.mojo \
	src/mojo/tests/core/core_loss_edge_tests.mojo \
	src/mojo/tests/random_number_generation_tests.mojo \
	src/mojo/tests/parameter/parameter_initialization_math_tests.mojo \
	src/mojo/tests/parameter/parameter_initialization_tests.mojo \
	src/mojo/tests/engine/engine_capability_tests.mojo \
	src/mojo/tests/graph/model_program_order_tests.mojo \
	src/mojo/tests/graph/graph_forward_tests.mojo \
	src/mojo/tests/graph/graph_backward_tests.mojo \
	src/mojo/tests/engine/engine_state_load_tests.mojo \
	src/mojo/tests/engine/engine_state_dump_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_create_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_load_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_dump_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_compatibility_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_shape_budget_tests.mojo \
	src/mojo/tests/optimizer/state/optimizer_state_reset_tests.mojo \
	src/mojo/tests/optimizer/reset/optimizer_reset_material_receipt_tests.mojo \
	src/mojo/tests/optimizer/reset/optimizer_reset_evidence_tests.mojo \
	src/mojo/tests/optimizer/step/optimizer_step_tests.mojo \
	src/mojo/tests/optimizer/step/optimizer_step_hybrid_tests.mojo \
	src/mojo/tests/optimizer/step/optimizer_step_parallel_cpu_tests.mojo \
	src/mojo/tests/optimizer/step/optimizer_step_q8_binary_search_tests.mojo \
	src/mojo/tests/optimizer/step/optimizer_device_snapshot_tests.mojo \
	src/mojo/tests/diagnostic/diagnostic_inspection_tests.mojo \
	src/mojo/tests/diagnostic/diagnostic_reset_tests.mojo \
	src/mojo/tests/runner/runner_request_tests.mojo \
	src/mojo/tests/runner/runner_cancellation_tests.mojo \
	src/mojo/tests/runner/runner_ordered_batch_tests.mojo \
	src/mojo/tests/runner/runner_artifact_publication_tests.mojo \
	src/mojo/tests/tensorpack/tensorpack_tests.mojo

MOJO_GPU_TESTS := \
	src/mojo/tests/max_gpu/max_gpu_resident_generation_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_resident_prediction_tests.mojo \
	src/mojo/tests/modular_matmul/modular_matmul_suitability_probe.mojo \
	src/mojo/tests/modular_matmul/modular_matmul_upstream_canary_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_capability_query_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_sha256_tests.mojo \
	src/mojo/tests/max_gpu/activation/max_gpu_activation_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_loss_tests.mojo \
	src/mojo/tests/max_gpu/full_graph/max_gpu_full_graph_tests.mojo \
	src/mojo/tests/max_gpu/full_graph/max_gpu_full_graph_backward_tests.mojo \
	src/mojo/tests/max_gpu/full_graph/max_gpu_case1a_backward_diagnostic_tests.mojo \
	src/mojo/tests/max_gpu/full_graph/max_gpu_full_graph_training_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_hybrid_training_tests.mojo \
	src/mojo/tests/max_gpu/optimizer/max_gpu_optimizer_transfer_tests.mojo \
	src/mojo/tests/max_gpu/optimizer/max_gpu_fp32_state_validation_tests.mojo \
	src/mojo/tests/max_gpu/optimizer/max_gpu_optimizer_checkpoint_tests.mojo \
	src/mojo/tests/max_gpu/optimizer/max_gpu_q8_hard_case_tests.mojo \
	src/mojo/tests/max_gpu/native/max_gpu_native_train_tests.mojo \
	src/mojo/tests/max_gpu/native/max_gpu_native_cyclic_train_tests.mojo \
	src/mojo/tests/max_gpu/native/max_gpu_native_reset_tests.mojo \
	src/mojo/tests/selftest/selftest_max_gpu_graph_tests.mojo \
	src/mojo/tests/selftest/selftest_max_gpu_optimizer_tests.mojo \
	src/mojo/tests/selftest/selftest_max_gpu_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_selected_selftest_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_visibility_mapping_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_private_dispatch_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_prediction_tests.mojo \
	src/mojo/tests/max_gpu/native/max_gpu_native_forward_tests.mojo \
	src/mojo/tests/max_gpu/native/max_gpu_native_cache_tests.mojo \
	src/mojo/tests/max_gpu/native/max_gpu_native_backward_tests.mojo \
	src/mojo/tests/max_gpu/native/max_gpu_native_optimizer_tests.mojo \
	src/mojo/tests/max_gpu/native/max_gpu_native_training_step_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_target_observation_tests.mojo \
	src/mojo/tests/max_gpu/full_graph/max_gpu_full_graph_reset_tests.mojo \
	src/mojo/tests/max_gpu/full_graph/max_gpu_full_graph_backward_edge_tests.mojo

.PHONY: test test-strict test-gpu test-gpu-strict test-gpu-aot-strict \
	prepare-mojo-test-inputs verify-mojo-gpu-test-freshness verify-rocm-sdk \
	build-mojo-cpu-normal-tests build-mojo-cpu-strict-tests \
	_build-cpu-normal-bins _build-cpu-strict-bins \
	build-mojo-gpu-tests build-mojo-gpu-strict-tests _build-gpu-strict-bins \
	run-mojo-gpu-tests run-mojo-gpu-strict-tests \
	test-max-query-transport-host test-max-link-file-hash-host \
	test-max-link-transport-cpu-only test-max-link-file-hash-cpu-only \
	test-formatter-shim-aot test-configuration-codec-aot verify-toolchain \
	verify-max-toolchain formatter-shim build-native-process-fixture test-native-process \
	test-calibrated-comparisons-cpu test-calibrated-comparisons-gpu verify-mojo-cpu-target verify-mojo-target-accelerator

MOJO_JIT_ONLY_CPU_TESTS := \
	src/mojo/tests/max_gpu/link/max_gpu_link_authentication_tests.mojo

MOJO_LINK_TRANSPORT_CPU_TESTS := \
	src/mojo/tests/max_gpu/link/max_gpu_link_evidence_tests.mojo \
	src/mojo/tests/max_gpu/compiled/max_gpu_compiled_non_use_tests.mojo

MOJO_ARTIFACT_CPU_TESTS := \
	src/mojo/tests/selftest/selftest_build_owned_tests.mojo \
	src/mojo/tests/runner/init_reset_semantic_versions_tests.mojo \
	src/mojo/tests/runner/selftest_generator_inputs_tests.mojo \
	src/mojo/tests/runner/consumed_metadata_tests.mojo \
	src/mojo/tests/runner/execution_profile_repeatability_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_current_producer_tests.mojo \
	src/mojo/tests/max_gpu/query/max_gpu_query_binding_tests.mojo \
	src/mojo/tests/max_gpu/max_gpu_capabilities_result_tests.mojo \
	src/mojo/tests/mojo_catalog_registration_tests.mojo \
	src/mojo/tests/selftest/selftest_common_tests.mojo \
	src/mojo/tests/selftest/selftest_graph_tests.mojo \
	src/mojo/tests/selftest/selftest_optimizer_tests.mojo \
	src/mojo/tests/selftest/selftest_tests.mojo \
	src/mojo/tests/selftest/selftest_output_identity_tests.mojo

MOJO_AOT_CPU_TESTS := $(filter-out $(MOJO_JIT_ONLY_CPU_TESTS),$(MOJO_TESTS))
MOJO_CPU_NORMAL_BINARIES := $(patsubst %,$(MOJO_ACTIVE_OUT_ROOT)/cpu/%,$(notdir $(basename $(MOJO_AOT_CPU_TESTS))))
MOJO_CPU_STRICT_BINARIES := $(patsubst %,$(MOJO_ACTIVE_OUT_ROOT)/cpu/%_strict,$(notdir $(basename $(MOJO_AOT_CPU_TESTS))))
MOJO_GPU_STRICT_BINARIES := $(patsubst %,build/mojo/gpu-strict/%,$(notdir $(basename $(MOJO_GPU_TESTS))))
MOJO_CALIBRATED_GPU_CAPTURE_BINARY := build/mojo/gpu-strict/calibrated_comparison_capture_gpu
MOJO_CALIBRATED_GPU_TIMEOUT_SECONDS ?= 600
MOJO_CALIBRATED_GPU_KILL_AFTER_SECONDS ?= 30
MOJO_GPU_TEST_TIMEOUT_SECONDS ?= 600

# Bound device execution and pass stop signals to the timed job before returning.
define mojo_run_timed_gpu_command
	child_active=0; \
	forward_stop() { \
		sig="$$1"; \
		if [ "$$child_active" = 1 ] && [ -n "$${!:-}" ]; then \
			kill "-$$sig" "$$!" 2>/dev/null || true; \
			wait "$$!" 2>/dev/null || true; \
		fi; \
		$(3); \
		trap - "$$sig" EXIT; \
		kill "-$$sig" "$$$$"; \
	}; \
	trap '$(3)' EXIT; \
	trap 'forward_stop TERM' TERM; \
	trap 'forward_stop INT' INT; \
	trap 'forward_stop HUP' HUP; \
	child_active=1; \
	env --default-signal=INT,QUIT timeout --foreground --signal=TERM \
		--kill-after="$(MOJO_CALIBRATED_GPU_KILL_AFTER_SECONDS)" "$(1)" $(2) & \
	wait "$$!"; \
	child_active=0;
endef

test-calibrated-comparisons-cpu: verify-toolchain formatter-shim $(NATIVE_ARTIFACT_OBJECT) $(MOJO_ACTIVE_BUILD_INPUT_OBJECT) $(MOJO_ACTIVE_QUERY_TRANSPORT_OBJECT) $(MAX_LINK_TRANSPORT_OBJECT)
	@cd "$(FINAL_ROOT)" && set -eu; \
	mkdir -p "$(MOJO_ACTIVE_OUT_ROOT)"; \
	capture_root="$$(mktemp -d "$(FINAL_ROOT)/$(MOJO_ACTIVE_OUT_ROOT)/calibrated-comparisons.XXXXXXXX")"; \
	trap 'rm -rf "$$capture_root"' EXIT; \
	mkdir -p "$$capture_root/capture" "$$capture_root/tmp"; \
	TMPDIR="$$capture_root/tmp" "$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) \
		-I "$(MOJO_IMPORT_ROOT)" src/mojo/tests/calibrated/calibrated_comparison_capture.mojo \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_BUILD_INPUT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_QUERY_TRANSPORT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl -o "$$capture_root/capture-calibrated"; \
	TMPDIR="$$capture_root/tmp" "$$capture_root/capture-calibrated" "$$capture_root/capture" bf16; \
	PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
		PYTHONPATH="$(FINAL_ROOT)/canonical-reference/src:$(FINAL_ROOT)/tools/test-harness/src:$(FINAL_ROOT)/tools/test-harness/tests:$(FINAL_ROOT)/src/mojo/tests/calibrated" \
		TMPDIR="$$capture_root/tmp" \
		KAMERTON_MOJO_CALIBRATED_CAPTURE_DIRECTORY="$$capture_root/capture" \
		KAMERTON_MOJO_CALIBRATED_NUMERIC_MODE="bf16" \
		"$(MOJO_CALIBRATED_PYTHON)" -m pytest -q -s -p no:cacheprovider \
		--basetemp="$$capture_root/pytest" src/mojo/tests/calibrated/test_calibrated_comparisons.py

test-calibrated-comparisons-gpu: verify-mojo-target-accelerator verify-max-toolchain prepare-mojo-test-inputs
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j "$(MOJO_BUILD_JOBS)" "$(MOJO_CALIBRATED_GPU_CAPTURE_BINARY)"
	@cd "$(FINAL_ROOT)" && set -eu; \
	mkdir -p build/mojo; \
	capture_root="$$(mktemp -d "$(FINAL_ROOT)/build/mojo/calibrated-comparisons-gpu.XXXXXXXX")"; \
	mkdir -p "$$capture_root/capture" "$$capture_root/tmp"; \
	export TMPDIR="$$capture_root/tmp"; \
	$(call mojo_run_timed_gpu_command,$(MOJO_CALIBRATED_GPU_TIMEOUT_SECONDS),"$(MOJO_CALIBRATED_GPU_CAPTURE_BINARY)" "$$capture_root/capture" bf16,rm -rf "$$capture_root") \
	PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 \
		PYTHONPATH="$(FINAL_ROOT)/canonical-reference/src:$(FINAL_ROOT)/tools/test-harness/src:$(FINAL_ROOT)/tools/test-harness/tests:$(FINAL_ROOT)/src/mojo/tests/calibrated" \
		KAMERTON_MOJO_CALIBRATED_CAPTURE_DIRECTORY="$$capture_root/capture" \
		KAMERTON_MOJO_CALIBRATED_NUMERIC_MODE="bf16" \
		"$(MOJO_CALIBRATED_PYTHON)" -m pytest -q -s -p no:cacheprovider \
		--basetemp="$$capture_root/pytest" src/mojo/tests/calibrated/test_calibrated_comparisons.py

$(NATIVE_ARTIFACT_OBJECT): src/mojo/native/posix_artifacts.c
	@mkdir -p build/mojo
	tmp="$@.$$$$.tmp"; "$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror -c $< -o "$$tmp" && mv -f "$$tmp" "$@"

.PHONY: force-mojo-build-metadata
force-mojo-build-metadata:

verify-rocm-sdk:
	@if [ -z "$(ROCM_PATH)" ]; then \
		echo "ROCM_PATH is empty and hipconfig --rocmpath was not found on PATH; set ROCM_PATH to an existing ROCm SDK directory" >&2; \
		exit 1; \
	fi
	@if [ ! -d "$(ROCM_PATH)" ]; then \
		echo 'ROCM_PATH="$(ROCM_PATH)" does not name an existing ROCm SDK directory' >&2; \
		exit 1; \
	fi

$(NATIVE_BUILD_INPUT_OBJECT): force-mojo-build-metadata src/mojo/native/embedded_build_inputs.c src/rust/Cargo.lock spec/engines.json
	@mkdir -p build/mojo
	$(call mojo_build_embedded_inputs,$@,,)

$(NATIVE_BUILD_INPUT_CPU_OBJECT): force-mojo-build-metadata src/mojo/native/embedded_build_inputs.c src/rust/Cargo.lock spec/engines.json
	@mkdir -p "$(MOJO_CPU_ONLY_ROOT)"
	$(call mojo_build_embedded_inputs,$@,,--standalone-cpu)

$(MAX_QUERY_TRANSPORT_OBJECT): src/mojo/native/max_gpu_query_transport.c src/mojo/native/max_gpu_query_transport.h src/mojo/native/max_gpu_query_abi.h src/mojo/native/max_gpu_memory_policy.h src/mojo/native/max_gpu_cache_name_read.h src/mojo/native/max_gpu_transport_bytes.h | verify-rocm-sdk
	@mkdir -p build/mojo
	tmp="$@.$$$$.tmp"; "$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror -I "$(ROCM_INCLUDE_ROOT)" -c src/mojo/native/max_gpu_query_transport.c -o "$$tmp" && mv -f "$$tmp" "$@"

$(MAX_QUERY_TRANSPORT_CPU_OBJECT): src/mojo/native/max_gpu_query_transport_cpu_only.c src/mojo/native/max_gpu_query_abi.h src/mojo/native/max_gpu_memory_policy.h
	@mkdir -p "$(MOJO_CPU_ONLY_ROOT)"
	tmp="$@.$$$$.tmp"; "$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror -c src/mojo/native/max_gpu_query_transport_cpu_only.c -o "$$tmp" && mv -f "$$tmp" "$@"

$(MAX_LINK_TRANSPORT_OBJECT): src/mojo/native/max_gpu_link_transport.c src/mojo/native/max_gpu_link_transport.h src/mojo/native/max_gpu_link_image_read.h src/mojo/native/max_gpu_transport_bytes.h
	@mkdir -p build/mojo
	tmp="$@.$$$$.tmp"; "$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror -c $< -o "$$tmp" && mv -f "$$tmp" "$@"

$(MAX_JIT_SUPPORT_LIBRARY): formatter-shim $(MAX_JIT_SUPPORT_SOURCES) $(wildcard src/mojo/native/*.h) src/rust/Cargo.lock spec/engines.json | verify-rocm-sdk
	@mkdir -p build/mojo
	set -e; pid=$$$$; meta="$(abspath $@).$$pid.metadata.json"; tmp="$@.$$pid.tmp"; \
		PYTHONPATH="$(FINAL_ROOT)/tools/test-harness/src" "$(MAX_PYTHON)" \
			tools/quality/src/kamerton_build/adapters/mojo_source_inputs.py \
			--repository-root "$(FINAL_ROOT)" --output "$$meta" \
			$(if $(strip $(MOJO_PUBLIC_COMMIT)),--public-commit "$(MOJO_PUBLIC_COMMIT)"); \
		"$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror -fPIC -shared \
			-I "$(ROCM_INCLUDE_ROOT)" \
			"-DKAMERTON_BUILD_METADATA=\"$$meta\"" \
			'-DKAMERTON_FORMATTER_LOCK="$(FINAL_ROOT)/src/rust/Cargo.lock"' \
			'-DKAMERTON_ENGINE_CATALOG="$(FINAL_ROOT)/spec/engines.json"' \
			$(MAX_JIT_SUPPORT_SOURCES) \
			-Wl,--undefined=kamerton_ryu_js_format_binary64 -Wl,-z,defs \
			"$(FORMATTER_SHIM_STATIC_LIBRARY)" $(MAX_JIT_RUST_NATIVE_LIBRARIES) -o "$$tmp"; \
		mv -f "$$meta" "$@.metadata.json"; \
		mv -f "$$tmp" "$@"

$(MAX_JIT_SUPPORT_CPU_LIBRARY): formatter-shim $(MAX_JIT_SUPPORT_CPU_SOURCES) src/mojo/native/max_gpu_query_abi.h src/mojo/native/max_gpu_memory_policy.h src/mojo/native/max_gpu_link_transport.h src/mojo/native/max_gpu_link_image_read.h src/mojo/native/max_gpu_transport_bytes.h src/rust/Cargo.lock spec/engines.json
	@mkdir -p "$(MOJO_CPU_ONLY_ROOT)"
	set -e; pid=$$$$; meta="$(abspath $@).$$pid.metadata.json"; tmp="$@.$$pid.tmp"; \
		PYTHONPATH="$(FINAL_ROOT)/tools/test-harness/src" "$(MAX_PYTHON)" \
			tools/quality/src/kamerton_build/adapters/mojo_source_inputs.py \
			--repository-root "$(FINAL_ROOT)" --output "$$meta" --standalone-cpu \
			$(if $(strip $(MOJO_PUBLIC_COMMIT)),--public-commit "$(MOJO_PUBLIC_COMMIT)"); \
		"$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror -fPIC -shared \
			"-DKAMERTON_BUILD_METADATA=\"$$meta\"" \
			'-DKAMERTON_FORMATTER_LOCK="$(FINAL_ROOT)/src/rust/Cargo.lock"' \
			'-DKAMERTON_ENGINE_CATALOG="$(FINAL_ROOT)/spec/engines.json"' \
			$(MAX_JIT_SUPPORT_CPU_SOURCES) \
			-Wl,--undefined=kamerton_ryu_js_format_binary64 -Wl,-z,defs \
			"$(FORMATTER_SHIM_STATIC_LIBRARY)" $(MAX_JIT_RUST_NATIVE_LIBRARIES) -o "$$tmp"; \
		mv -f "$$meta" "$@.metadata.json"; \
		mv -f "$$tmp" "$@"

test-max-query-transport-host: verify-rocm-sdk verify-toolchain $(MAX_QUERY_TRANSPORT_OBJECT) $(MAX_LINK_TRANSPORT_OBJECT)
	@mkdir -p build/mojo
	"$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror -I "$(ROCM_INCLUDE_ROOT)" \
		src/mojo/tests/max_gpu/query/max_gpu_query_transport_tests.c $(MAX_QUERY_TRANSPORT_OBJECT) -ldl -pthread -o build/mojo/max_gpu_query_transport_tests
	build/mojo/max_gpu_query_transport_tests
	"$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror -I "$(ROCM_INCLUDE_ROOT)" \
		-c src/mojo/tests/max_gpu/cache/max_gpu_cache_decode_test_support.c -o build/mojo/max_gpu_cache_decode_test_support.o
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) -I "$(MOJO_IMPORT_ROOT)" \
		src/mojo/tests/max_gpu/cache/max_gpu_cache_transport_decode_tests.mojo \
		-Xlinker "$(FINAL_ROOT)/build/mojo/max_gpu_cache_decode_test_support.o" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_QUERY_TRANSPORT_OBJECT)" \
		-Xlinker -ldl -o build/mojo/max_gpu_cache_transport_decode_tests
	build/mojo/max_gpu_cache_transport_decode_tests
	"$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror \
		src/mojo/tests/max_gpu/link/max_gpu_link_transport_tests.c $(MAX_LINK_TRANSPORT_OBJECT) -ldl -pthread -o build/mojo/max_gpu_link_transport_tests
	build/mojo/max_gpu_link_transport_tests
	"$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror \
		src/mojo/tests/max_gpu/query/max_gpu_query_transport_cpu_only_tests.c \
		src/mojo/native/max_gpu_query_transport_cpu_only.c \
		-o build/mojo/max_gpu_query_transport_cpu_only_tests
	build/mojo/max_gpu_query_transport_cpu_only_tests

test-max-link-transport-cpu-only: verify-toolchain $(MAX_QUERY_TRANSPORT_CPU_OBJECT) $(MAX_LINK_TRANSPORT_OBJECT)
	@mkdir -p "$(MOJO_CPU_ONLY_ROOT)"
	"$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror \
		src/mojo/tests/max_gpu/link/max_gpu_link_transport_tests.c $(MAX_LINK_TRANSPORT_OBJECT) -ldl -pthread -o "$(MOJO_CPU_ONLY_ROOT)/max_gpu_link_transport_tests"
	"$(MOJO_CPU_ONLY_ROOT)/max_gpu_link_transport_tests"
	"$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror \
		src/mojo/tests/max_gpu/query/max_gpu_query_transport_cpu_only_tests.c $(MAX_QUERY_TRANSPORT_CPU_OBJECT) -o "$(MOJO_CPU_ONLY_ROOT)/max_gpu_query_transport_cpu_only_tests"
	"$(MOJO_CPU_ONLY_ROOT)/max_gpu_query_transport_cpu_only_tests"

test-max-link-file-hash-host: verify-rocm-sdk verify-toolchain formatter-shim $(NATIVE_ARTIFACT_OBJECT) $(NATIVE_BUILD_INPUT_OBJECT) $(MAX_LINK_TRANSPORT_OBJECT)
	@test -n "$(MAX_STREAM_HASH_FILE)" && test -r "$(MAX_STREAM_HASH_FILE)"
	set -eu; \
	byte_count="$$(stat -L -c %s "$(MAX_STREAM_HASH_FILE)")"; \
	file_sha256="$$(sha256sum < "$(MAX_STREAM_HASH_FILE)")"; \
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) -I "$(MOJO_IMPORT_ROOT)" \
		src/mojo/tests/max_gpu/link/max_gpu_link_file_hash_tests.mojo \
		-D "KAMERTON_STREAM_HASH_FILE=$(abspath $(MAX_STREAM_HASH_FILE))" \
		-D "KAMERTON_STREAM_HASH_FILE_BYTES=$$byte_count" \
		-D "KAMERTON_STREAM_HASH_FILE_SHA256=$${file_sha256%% *}" \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_BUILD_INPUT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl \
		-o build/mojo/max_gpu_link_file_hash_tests
	build/mojo/max_gpu_link_file_hash_tests

test-max-link-file-hash-cpu-only: verify-toolchain formatter-shim $(NATIVE_ARTIFACT_OBJECT) $(NATIVE_BUILD_INPUT_CPU_OBJECT) $(MAX_LINK_TRANSPORT_OBJECT)
	@mkdir -p "$(MOJO_CPU_ONLY_ROOT)"
	set -eu; \
	scratch="$$(mktemp -d "$(FINAL_ROOT)/$(MOJO_CPU_ONLY_ROOT)/stream-hash-fixture.XXXXXXXX")"; \
	trap 'rm -rf "$$scratch"' EXIT; \
	fixture="$$scratch/stream-fixture-129mib.bin"; \
	"$(MAX_PYTHON)" -c 'import pathlib, sys; chunk = bytes((i * 31 + 17) & 0xff for i in range(1048576)); p = pathlib.Path(sys.argv[1]); f = p.open("wb"); [f.write(chunk) for _ in range(129)]; f.close()' "$$fixture"; \
	byte_count="$$(stat -L -c %s "$$fixture")"; \
	file_sha256="$$(sha256sum < "$$fixture")"; \
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) -I "$(MOJO_IMPORT_ROOT)" \
		src/mojo/tests/max_gpu/link/max_gpu_link_file_hash_tests.mojo \
		-D "KAMERTON_STREAM_HASH_FILE=$$fixture" \
		-D "KAMERTON_STREAM_HASH_FILE_BYTES=$$byte_count" \
		-D "KAMERTON_STREAM_HASH_FILE_SHA256=$${file_sha256%% *}" \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_BUILD_INPUT_CPU_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl \
		-o "$(MOJO_CPU_ONLY_ROOT)/max_gpu_link_file_hash_tests"; \
	"$(MOJO_CPU_ONLY_ROOT)/max_gpu_link_file_hash_tests"

build-native-process-fixture: verify-toolchain formatter-shim $(NATIVE_ARTIFACT_OBJECT) $(MOJO_ACTIVE_BUILD_INPUT_OBJECT) $(MOJO_ACTIVE_QUERY_TRANSPORT_OBJECT) $(MAX_LINK_TRANSPORT_OBJECT)
	@cd "$(FINAL_ROOT)" && set -eu; \
	mkdir -p "$(dir $(NATIVE_ENGINE_BINARY))"; \
	cc_version="$$($(CC) --version | head -n 1)"; \
	mojo_version="$$($(MOJO) --version)"; \
	rust_version="$$(cd src/rust && $(RUSTC) --version)"; \
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) \
		-D "KAMERTON_CC_VERSION=$$cc_version" \
		-D "KAMERTON_MOJO_VERSION=$$mojo_version" \
		-D "KAMERTON_RUST_VERSION=$$rust_version" \
		-D "KAMERTON_REPOSITORY_ROOT=$(FINAL_ROOT)" \
		-I "$(MOJO_IMPORT_ROOT)" "$(NATIVE_ENTRY_POINT)" \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_BUILD_INPUT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_QUERY_TRANSPORT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl \
		-o "$(NATIVE_ENGINE_BINARY)"

test-native-process: build-native-process-fixture
	@cd "$(FINAL_ROOT)" && set -eu; \
	"$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror \
		-c src/mojo/tests/native/native_process_test_support.c -o "$(NATIVE_PROCESS_TEST_OBJECT)"; \
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) \
		-I "$(MOJO_IMPORT_ROOT)" src/mojo/tests/ordinary/ordinary_native_process_tests.mojo \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_PROCESS_TEST_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_BUILD_INPUT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_QUERY_TRANSPORT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl -o "$(NATIVE_PROCESS_TEST_BINARY)"; \
	fixture_directory="$$(mktemp -d "$(FINAL_ROOT)/$(MOJO_ACTIVE_OUT_ROOT)/native-process.XXXXXXXX")"; \
	"$(NATIVE_PROCESS_TEST_BINARY)" "$(FINAL_ROOT)/$(NATIVE_ENGINE_BINARY)" "$$fixture_directory" "$(MOJO_DECISION_DIRECTORY)"
ifeq ($(MOJO_STANDALONE_CPU),1)
	@cd "$(FINAL_ROOT)" && set -eu; \
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) \
		-I "$(MOJO_IMPORT_ROOT)" src/mojo/tests/standalone_cpu/no_accelerator_gpu_refusal_tests.mojo \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_PROCESS_TEST_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_BUILD_INPUT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_QUERY_TRANSPORT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl -o "$(NO_ACCELERATOR_REFUSAL_TEST_BINARY)"; \
	refusal_directory="$$(mktemp -d "$(FINAL_ROOT)/$(MOJO_CPU_ONLY_ROOT)/no-accelerator-refusals.XXXXXXXX")"; \
	"$(NO_ACCELERATOR_REFUSAL_TEST_BINARY)" "$(FINAL_ROOT)/$(NATIVE_ENGINE_BINARY)" "$$refusal_directory" "$(MOJO_DECISION_DIRECTORY)"
endif

# Every compile names its target while a GPU is present, or the compiler would
# open the device to find one. Several detected architectures need a choice.
verify-mojo-cpu-target:
	@if [ "$(MOJO_STANDALONE_CPU)" != "1" ]; then \
		case "$(strip $(MOJO_MAX_TARGET_ACCELERATOR))" in *" "*) \
			echo "several GPU architectures found ($(strip $(MOJO_MAX_TARGET_ACCELERATOR))); set MOJO_MAX_TARGET_ACCELERATOR to the one to build for" >&2; \
			exit 2;; esac; \
		if [ -e "$(KFD_DEVICE)" ] && [ -z "$(strip $(MOJO_MAX_TARGET_ACCELERATOR))" ]; then \
			echo "$(KFD_DEVICE) exists but no GPU architecture was read from $(KFD_TOPOLOGY_NODES); set MOJO_MAX_TARGET_ACCELERATOR so compiles do not open the GPU" >&2; \
			exit 2; \
		fi; \
	fi

# GPU code needs one known target. Without a GPU in this machine, set
# MOJO_MAX_TARGET_ACCELERATOR to cross-compile (see mojo build
# --print-supported-accelerators). The shipping recipe runs this check in its
# own recipe, because its prerequisite list is the pinned shipping input set.
define mojo_require_target_accelerator
	@if [ -z "$(strip $(MOJO_MAX_TARGET_ACCELERATOR))" ]; then \
		echo "no GPU found in $(KFD_TOPOLOGY_NODES): set MOJO_MAX_TARGET_ACCELERATOR to the GPU architecture to build the GPU route for" >&2; \
		exit 2; \
	fi
endef

verify-mojo-target-accelerator: verify-mojo-cpu-target
	$(mojo_require_target_accelerator)

verify-toolchain: verify-mojo-cpu-target
	@command -v "$(MOJO)" >/dev/null 2>&1 || { \
		echo "required Mojo executable not found: $(MOJO)" >&2; \
		exit 1; \
	}
	@actual_version="$$($(MOJO) --version)"; \
	if [ "$$actual_version" != "$(EXPECTED_MOJO_VERSION)" ]; then \
		echo "unsupported Mojo toolchain: $$actual_version" >&2; \
		echo "expected: $(EXPECTED_MOJO_VERSION)" >&2; \
		exit 1; \
	fi
	@if [ "$(MOJO_STANDALONE_CPU)" = "1" ]; then \
		effective_target="$$($(MOJO_STANDALONE_NO_GPU_ENV) "$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --print-effective-target $(NATIVE_ENTRY_POINT) 2>&1)" || { \
			echo "standalone CPU effective-target probe failed: $$effective_target" >&2; \
			exit 1; \
		}; \
		printf '%s\n' "$$effective_target" | grep -Eq '^[[:space:]]*--target-triple[[:space:]]+[A-Za-z0-9_.-]+[[:space:]]*$$' || { \
			echo "standalone CPU effective-target probe returned no valid target triple: $$effective_target" >&2; \
			exit 1; \
		}; \
		if printf '%s\n' "$$effective_target" | grep -Fq -- '--target-accelerator'; then \
			echo "standalone CPU build resolved an unexpected accelerator target: $$effective_target" >&2; \
			exit 1; \
		fi; \
	fi

verify-max-toolchain: verify-toolchain
	@command -v "$(MAX_PYTHON)" >/dev/null 2>&1 || { \
		echo "required MAX package-metadata interpreter not found: $(MAX_PYTHON)" >&2; \
		exit 1; \
	}
	@actual_version="$$($(MAX_PYTHON) -c 'from importlib.metadata import version; print("|".join(version(name) for name in ("max", "max-mojo-libs", "max-core")))')"; \
	expected="$(EXPECTED_MAX_VERSION)|$(EXPECTED_MAX_VERSION)|$(EXPECTED_MAX_VERSION)"; \
	if [ "$$actual_version" != "$$expected" ]; then \
		echo "unsupported installed MAX/max-mojo-libs/max-core: $$actual_version" >&2; \
		echo "expected: $$expected" >&2; \
		exit 1; \
	fi

formatter-shim:
	@cd "$(FINAL_ROOT)/src/rust" && RUSTC="$(RUSTC)" cargo build --locked --offline --release \
		--manifest-path "$(FINAL_ROOT)/$(FORMATTER_SHIM_MANIFEST)" \
		--target-dir "$(FINAL_ROOT)/$(FORMATTER_SHIM_TARGET_DIRECTORY)"

MOJO_TEST_INPUTS_NATIVE_ARTIFACTS := \
	$(FORMATTER_SHIM_STATIC_LIBRARY) \
	$(NATIVE_ARTIFACT_OBJECT) \
	$(MOJO_ACTIVE_BUILD_INPUT_OBJECT) \
	$(MOJO_ACTIVE_QUERY_TRANSPORT_OBJECT) \
	$(MAX_LINK_TRANSPORT_OBJECT)

MOJO_TEST_INPUTS_DIGEST_PY := import hashlib, importlib.metadata, os, pathlib, subprocess, sys; root = pathlib.Path(sys.argv[1]); stamp = root / sys.argv[2]; ver = subprocess.check_output([sys.argv[3], "--version"], text=True).strip(); max_vers = [f"pkg:{pkg}={importlib.metadata.version(pkg)}" for pkg in ("max", "max-mojo-libs", "max-core")]; recipe_files = [root / "src/mojo/Makefile", root / "src/mojo/quality-gates.mk"]; entries = [f"mojo={ver}", f"cpu={sys.argv[4]}", f"max={sys.argv[5]}", f"strict={sys.argv[6]}"] + max_vers + [f"recipe:{p.relative_to(root).as_posix()}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in recipe_files] + [f"src:{p.relative_to(root).as_posix()}:{hashlib.sha256(p.read_bytes()).hexdigest()}" for p in sorted((root / "src/mojo").rglob("*.mojo"))] + [f"bin:{a}:{hashlib.sha256((pathlib.Path(a) if pathlib.Path(a).is_absolute() else (root / a)).read_bytes()).hexdigest()}" for a in sys.argv[7:]]; digest = hashlib.sha256("\n".join(entries).encode()).hexdigest() + "\n"

prepare-mojo-test-inputs: verify-toolchain formatter-shim $(NATIVE_ARTIFACT_OBJECT) $(MOJO_ACTIVE_BUILD_INPUT_OBJECT) $(MOJO_ACTIVE_QUERY_TRANSPORT_OBJECT) $(MAX_LINK_TRANSPORT_OBJECT)
	@cd "$(FINAL_ROOT)" && mkdir -p "$(MOJO_ACTIVE_OUT_ROOT)/cpu" build/mojo/gpu-strict && \
	"$(MAX_PYTHON)" -c '$(MOJO_TEST_INPUTS_DIGEST_PY); tmp = stamp.with_name(f"{stamp.name}.{os.getpid()}.tmp"); (tmp.write_text(digest), tmp.replace(stamp)) if (not stamp.is_file() or stamp.read_text() != digest) else None' \
		"$(FINAL_ROOT)" "$(MOJO_ACTIVE_TEST_STAMP)" "$(MOJO)" \
		"$(MOJO_CPU_TARGET_FLAGS)" "$(MOJO_MAX_TARGET_ACCELERATOR)" "$(STRICT_GPU_TEST_DEFINE)" \
		$(MOJO_TEST_INPUTS_NATIVE_ARTIFACTS)

$(MOJO_ACTIVE_TEST_STAMP):
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" MOJO_STANDALONE_CPU=$(MOJO_STANDALONE_CPU) prepare-mojo-test-inputs

verify-mojo-gpu-test-freshness:
	@cd "$(FINAL_ROOT)" && \
	"$(MAX_PYTHON)" -c '$(MOJO_TEST_INPUTS_DIGEST_PY); bins = [root / b for b in os.environ["MOJO_GPU_BINS"].split()]; (sys.exit("missing or stale mojo test inputs stamp; run build-mojo-gpu-tests first") if (not stamp.is_file() or stamp.read_text() != digest) else None); stamp_ns = stamp.stat().st_mtime_ns; bad = [str(b) for b in bins if (not b.is_file() or not os.access(b, os.X_OK) or b.stat().st_mtime_ns < stamp_ns)]; (sys.exit("missing or stale GPU test binaries: " + ", ".join(bad[:5])) if bad else None)' \
		"$(FINAL_ROOT)" "$(MOJO_TEST_INPUTS_STAMP)" "$(MOJO)" \
		"$(MOJO_CPU_TARGET_FLAGS)" "$(MOJO_MAX_TARGET_ACCELERATOR)" "$(STRICT_GPU_TEST_DEFINE)" \
		$(MOJO_TEST_INPUTS_NATIVE_ARTIFACTS)

define mojo_cpu_link_flags
$(if $(filter $(1),$(MOJO_LINK_TRANSPORT_CPU_TESTS) $(MOJO_ARTIFACT_CPU_TESTS) $(MOJO_FORMATTER_TESTS)),-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" -Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" -Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_BUILD_INPUT_OBJECT)" -Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_QUERY_TRANSPORT_OBJECT)" -Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl,)
endef

define mojo_cpu_test_rules
$(MOJO_ACTIVE_OUT_ROOT)/cpu/$(notdir $(basename $(1))): $(1) $(MOJO_ACTIVE_TEST_STAMP)
	@mkdir -p "$(MOJO_ACTIVE_OUT_ROOT)/cpu"
	"$$(MOJO)" build $$(MOJO_CPU_TARGET_FLAGS) $$(MOJO_WERROR_FLAGS) -j 1 -I "$$(MOJO_IMPORT_ROOT)" "$(1)" $(strip $(call mojo_cpu_link_flags,$(1))) -o "$$@"

$(MOJO_ACTIVE_OUT_ROOT)/cpu/$(notdir $(basename $(1)))_strict: $(1) $(MOJO_ACTIVE_TEST_STAMP)
	@mkdir -p "$(MOJO_ACTIVE_OUT_ROOT)/cpu"
	"$$(MOJO)" build $$(MOJO_CPU_TARGET_FLAGS) $$(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j 1 -I "$$(MOJO_IMPORT_ROOT)" "$(1)" $(strip $(call mojo_cpu_link_flags,$(1))) -o "$$@"
endef

$(foreach test_file,$(MOJO_AOT_CPU_TESTS),$(eval $(call mojo_cpu_test_rules,$(test_file))))

define mojo_gpu_probe_flag
$(if $(filter src/mojo/tests/modular_matmul/modular_matmul_suitability_probe.mojo,$(1)),-D KAMERTON_MATMUL_GPU_PROBE,)
endef

define mojo_gpu_test_rules
build/mojo/gpu-strict/$(notdir $(basename $(1))): $(1) $(MOJO_TEST_INPUTS_STAMP) | verify-mojo-target-accelerator
	@mkdir -p build/mojo/gpu-strict
	"$$(MOJO)" build $$(MOJO_MAX_TARGET_FLAGS) $$(STRICT_GPU_TEST_DEFINE) $(strip $(call mojo_gpu_probe_flag,$(1))) $$(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j 1 -I "$$(MOJO_IMPORT_ROOT)" "$(1)" -Xlinker "$$(FORMATTER_SHIM_STATIC_LIBRARY)" -Xlinker "$$(FINAL_ROOT)/$$(NATIVE_ARTIFACT_OBJECT)" -Xlinker "$$(FINAL_ROOT)/$$(NATIVE_BUILD_INPUT_OBJECT)" -Xlinker "$$(FINAL_ROOT)/$$(MAX_QUERY_TRANSPORT_OBJECT)" -Xlinker "$$(FINAL_ROOT)/$$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl -o "$$@"
endef

$(foreach test_file,$(MOJO_GPU_TESTS),$(eval $(call mojo_gpu_test_rules,$(test_file))))

$(MOJO_CALIBRATED_GPU_CAPTURE_BINARY): src/mojo/tests/calibrated/calibrated_comparison_capture_gpu.mojo $(MOJO_TEST_INPUTS_STAMP) | verify-mojo-target-accelerator
	@mkdir -p build/mojo/gpu-strict
	"$(MOJO)" build $(MOJO_MAX_TARGET_FLAGS) $(STRICT_GPU_TEST_DEFINE) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j 1 \
		-I "$(MOJO_IMPORT_ROOT)" src/mojo/tests/calibrated/calibrated_comparison_capture_gpu.mojo \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_BUILD_INPUT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_QUERY_TRANSPORT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl -o "$@"

_build-cpu-normal-bins: $(MOJO_CPU_NORMAL_BINARIES)
_build-cpu-strict-bins: $(MOJO_CPU_STRICT_BINARIES)
_build-gpu-strict-bins: $(MOJO_GPU_STRICT_BINARIES) $(MOJO_CALIBRATED_GPU_CAPTURE_BINARY)

build-mojo-cpu-normal-tests: prepare-mojo-test-inputs
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j "$(MOJO_TEST_JOBS)" MOJO_STANDALONE_CPU=$(MOJO_STANDALONE_CPU) _build-cpu-normal-bins

build-mojo-cpu-strict-tests: prepare-mojo-test-inputs
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j "$(MOJO_TEST_JOBS)" MOJO_STANDALONE_CPU=$(MOJO_STANDALONE_CPU) _build-cpu-strict-bins

build-mojo-gpu-strict-tests: verify-mojo-target-accelerator verify-max-toolchain prepare-mojo-test-inputs
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j "$(MOJO_TEST_JOBS)" _build-gpu-strict-bins

build-mojo-gpu-tests: build-mojo-gpu-strict-tests

test: build-mojo-cpu-normal-tests $(if $(filter $(MOJO_JIT_ONLY_CPU_TESTS),$(MOJO_TESTS)),$(MOJO_ACTIVE_JIT_SUPPORT_LIBRARY))
	@cd "$(FINAL_ROOT)" && set -eu; \
	for test_file in $(MOJO_TESTS); do \
		echo "==> $$test_file"; \
		if [ "$$test_file" = src/mojo/tests/max_gpu/link/max_gpu_link_authentication_tests.mojo ]; then \
			"$(MOJO)" run $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) -j $(MOJO_BUILD_JOBS) -I "$(MOJO_IMPORT_ROOT)" \
				-Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_JIT_SUPPORT_LIBRARY)" "$$test_file"; continue; \
		fi; \
		test_name="$$(basename "$$test_file" .mojo)"; \
		"$(MOJO_ACTIVE_OUT_ROOT)/cpu/$$test_name"; \
	done

test-strict: build-mojo-cpu-strict-tests $(if $(filter $(MOJO_JIT_ONLY_CPU_TESTS),$(MOJO_TESTS)),$(MOJO_ACTIVE_JIT_SUPPORT_LIBRARY))
	@cd "$(FINAL_ROOT)" && set -eu; \
	for test_file in $(MOJO_TESTS); do \
		echo "==> $$test_file (strict fp contraction off)"; \
		if [ "$$test_file" = src/mojo/tests/max_gpu/link/max_gpu_link_authentication_tests.mojo ]; then \
			"$(MOJO)" run $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) -I "$(MOJO_IMPORT_ROOT)" \
				-Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_JIT_SUPPORT_LIBRARY)" "$$test_file"; continue; \
		fi; \
		test_name="$$(basename "$$test_file" .mojo)"; \
		"$(MOJO_ACTIVE_OUT_ROOT)/cpu/$${test_name}_strict"; \
	done

test-gpu: verify-mojo-target-accelerator verify-max-toolchain $(MAX_JIT_SUPPORT_LIBRARY)
	@cd "$(FINAL_ROOT)" && set -eu; \
	for test_file in $(MOJO_GPU_TESTS); do \
		matmul_probe_flags=""; \
		if [ "$$test_file" = src/mojo/tests/modular_matmul/modular_matmul_suitability_probe.mojo ]; then \
			matmul_probe_flags="-D KAMERTON_MATMUL_GPU_PROBE"; \
		fi; \
		echo "==> $$test_file (physical GPU)"; \
		( $(call mojo_run_timed_gpu_command,$(MOJO_GPU_TEST_TIMEOUT_SECONDS),"$(MOJO)" run $(MOJO_MAX_TARGET_FLAGS) $$matmul_probe_flags $(MOJO_WERROR_FLAGS) -j $(MOJO_BUILD_JOBS) -I "$(MOJO_IMPORT_ROOT)" -Xlinker "$(FINAL_ROOT)/$(MAX_JIT_SUPPORT_LIBRARY)" "$$test_file",:) ); \
	done

test-gpu-strict: verify-mojo-target-accelerator verify-max-toolchain $(MAX_JIT_SUPPORT_LIBRARY)
	@cd "$(FINAL_ROOT)" && set -eu; \
	for test_file in $(MOJO_GPU_TESTS); do \
		matmul_probe_flags=""; \
		if [ "$$test_file" = src/mojo/tests/modular_matmul/modular_matmul_suitability_probe.mojo ]; then \
			matmul_probe_flags="-D KAMERTON_MATMUL_GPU_PROBE"; \
		fi; \
		echo "==> $$test_file (physical GPU, strict fp contraction off)"; \
		( $(call mojo_run_timed_gpu_command,$(MOJO_GPU_TEST_TIMEOUT_SECONDS),"$(MOJO)" run $(MOJO_MAX_TARGET_FLAGS) $(STRICT_GPU_TEST_DEFINE) $$matmul_probe_flags $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) -I "$(MOJO_IMPORT_ROOT)" -Xlinker "$(FINAL_ROOT)/$(MAX_JIT_SUPPORT_LIBRARY)" "$$test_file",:) ); \
	done

run-mojo-gpu-strict-tests: verify-mojo-target-accelerator verify-max-toolchain
	@MOJO_GPU_BINS="$(MOJO_GPU_STRICT_BINARIES)" $(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 verify-mojo-gpu-test-freshness
	@cd "$(FINAL_ROOT)" && set -eu; \
	for test_file in $(MOJO_GPU_TESTS); do \
		test_name="$$(basename "$$test_file" .mojo)"; \
		echo "==> $$test_file (physical GPU strict AOT)"; \
		( $(call mojo_run_timed_gpu_command,$(MOJO_GPU_TEST_TIMEOUT_SECONDS),"build/mojo/gpu-strict/$$test_name",:) ); \
	done

run-mojo-gpu-tests:
	@rc=0; \
	$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 test-gpu || rc=$$?; \
	$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 test-gpu-strict || rc=$$?; \
	$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 run-mojo-gpu-strict-tests || rc=$$?; \
	$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 test-calibrated-comparisons-gpu || rc=$$?; \
	exit $$rc

test-gpu-aot-strict:
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" build-mojo-gpu-strict-tests
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 run-mojo-gpu-strict-tests

$(FORMATTER_SHIM_KAT_BINARY): $(FORMATTER_SHIM_KAT) $(MOJO_ACTIVE_TEST_STAMP)
	@mkdir -p "$(MOJO_ACTIVE_OUT_ROOT)"
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) -j 1 -I "$(MOJO_IMPORT_ROOT)" \
		"$(FORMATTER_SHIM_KAT)" \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-o "$(FORMATTER_SHIM_KAT_BINARY)"

$(FORMATTER_SHIM_STRICT_KAT_BINARY): $(FORMATTER_SHIM_KAT) $(MOJO_ACTIVE_TEST_STAMP)
	@mkdir -p "$(MOJO_ACTIVE_OUT_ROOT)"
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j 1 \
		-I "$(MOJO_IMPORT_ROOT)" "$(FORMATTER_SHIM_KAT)" \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-o "$(FORMATTER_SHIM_STRICT_KAT_BINARY)"

test-formatter-shim-aot: prepare-mojo-test-inputs
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j "$(MOJO_TEST_JOBS)" MOJO_STANDALONE_CPU=$(MOJO_STANDALONE_CPU) \
		"$(FORMATTER_SHIM_KAT_BINARY)" "$(FORMATTER_SHIM_STRICT_KAT_BINARY)"
	"$(FORMATTER_SHIM_KAT_BINARY)"
	"$(FORMATTER_SHIM_STRICT_KAT_BINARY)"

$(CONFIGURATION_CODEC_KAT_BINARY): $(CONFIGURATION_CODEC_KAT) $(MOJO_ACTIVE_TEST_STAMP)
	@mkdir -p "$(MOJO_ACTIVE_OUT_ROOT)"
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) -j 1 -I "$(MOJO_IMPORT_ROOT)" \
		"$(CONFIGURATION_CODEC_KAT)" \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-o "$(CONFIGURATION_CODEC_KAT_BINARY)"

$(CONFIGURATION_CODEC_STRICT_KAT_BINARY): $(CONFIGURATION_CODEC_KAT) $(MOJO_ACTIVE_TEST_STAMP)
	@mkdir -p "$(MOJO_ACTIVE_OUT_ROOT)"
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j 1 \
		-I "$(MOJO_IMPORT_ROOT)" "$(CONFIGURATION_CODEC_KAT)" \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-o "$(CONFIGURATION_CODEC_STRICT_KAT_BINARY)"

test-configuration-codec-aot: prepare-mojo-test-inputs
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j "$(MOJO_TEST_JOBS)" MOJO_STANDALONE_CPU=$(MOJO_STANDALONE_CPU) \
		"$(CONFIGURATION_CODEC_KAT_BINARY)" "$(CONFIGURATION_CODEC_STRICT_KAT_BINARY)"
	"$(CONFIGURATION_CODEC_KAT_BINARY)"
	"$(CONFIGURATION_CODEC_STRICT_KAT_BINARY)"

include src/mojo/quality-gates.mk
