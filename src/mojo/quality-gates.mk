# Ordinary engine build and complete test modes. Admission is a separate gate.
MOJO_GATE_ROOT ?= build/mojo/quality-gates
MOJO_GATE_INPUT_OBJECT := $(MOJO_GATE_ROOT)/embedded_build_inputs.o
MOJO_GATE_ENGINE := $(MOJO_GATE_ROOT)/kamerton-engine-mojo
MOJO_GATE_TYPE_IR := $(MOJO_GATE_ROOT)/kamerton-engine-mojo.typecheck.bc
# Shipping observation is optional. Parser fixtures cannot establish current
# image/per-operation execution evidence or supply a capability verdict.
MOJO_GATE_RECEIPT ?=
MBLACK ?= mblack
CLANG_FORMAT ?= /usr/sbin/clang-format
CLANG_TIDY ?= $(ROCM_PATH)/lib/llvm/bin/clang-tidy
LLVM_OBJDUMP ?= $(ROCM_PATH)/lib/llvm/bin/llvm-objdump
MOJO_C_FILES := $(sort $(wildcard src/mojo/native/*.c src/mojo/tests/native/*.c src/mojo/tests/max_gpu/cache/*.c src/mojo/tests/max_gpu/link/*.c src/mojo/tests/max_gpu/query/*.c))
MOJO_C_HEADERS := $(sort $(wildcard src/mojo/native/*.h))

.PHONY: Release mojo-shipping-build-inputs build-mojo-engine typecheck-mojo-engine \
	test-mojo-gates test-mojo-cpu-gates test-mojo-gpu-gates \
	test-max-compiled-candidate-host test-max-compiled-image-host \
	test-max-current-object-decodes-host \
	build-max-current-object-decode-control \
	verify-mojo-format-toolchain verify-mojo-native-toolchain format-mojo lint-mojo-native

verify-mojo-format-toolchain:
	@actual="$$($(MAX_PYTHON) -c 'from importlib.metadata import version; print(version("mblack"))')"; \
	test "$$actual" = "26.7.0" || { echo "unsupported mblack distribution: $$actual" >&2; exit 1; }

# Same admitted C/C++ pins, independently checked at the Mojo gate boundary.
verify-mojo-native-toolchain:
	@actual="$$($(CLANG_FORMAT) --version)"; \
	case "$$actual" in *"clang-format version 23.1.6 "*) ;; *) echo "unsupported clang-format: $$actual" >&2; exit 1;; esac
	@actual="$$($(CLANG_TIDY) --version)"; \
	case "$$actual" in *"AMD LLVM version 24.0.0git"*) ;; *) echo "unsupported clang-tidy: $$actual" >&2; exit 1;; esac

format-mojo: verify-mojo-format-toolchain verify-mojo-native-toolchain
	"$(MBLACK)" --target-version mojo --check --safe --workers 1 --include '\.mojo$$' src/mojo
	"$(CLANG_FORMAT)" --style=LLVM --dry-run --Werror $(MOJO_C_FILES) $(MOJO_C_HEADERS)

lint-mojo-native: verify-mojo-native-toolchain
	"$(CLANG_TIDY)" --config-file=src/mojo/.clang-tidy --header-filter='.*/src/mojo/.*' --quiet $(MOJO_C_FILES) -- \
		$(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -Wall -Wextra -Werror -I "$(ROCM_INCLUDE_ROOT)" \
		'-DKAMERTON_BUILD_METADATA="build/mojo/embedded_build_inputs.o.metadata.json"' \
		'-DKAMERTON_FORMATTER_LOCK="src/rust/Cargo.lock"' \
		'-DKAMERTON_ENGINE_CATALOG="spec/engines.json"' \
		'-DKAMERTON_MAX_COMPILED_ROUTE_EVIDENCE="$(MOJO_GATE_RECEIPT)"'

# The shared primitive verifies exact committed names/modes/objects; runtime
# environment claims never replace this compiled immutable source identity.
MOJO_PUBLIC_COMMIT ?=

define mojo_capture_build_metadata
	PYTHONPATH="$(FINAL_ROOT)/tools/test-harness/src" "$(MAX_PYTHON)" \
		tools/quality/src/kamerton_build/adapters/mojo_source_inputs.py \
		--repository-root "$(FINAL_ROOT)" --output "$(abspath $(1))" \
		$(if $(strip $(MOJO_PUBLIC_COMMIT)),--public-commit "$(MOJO_PUBLIC_COMMIT)") \
		$(if $(strip $(2)),--receipt "$(2)")
endef

# Always rebuild immutable input bytes. Each object has its own metadata path,
# so a parallel private fixture cannot overwrite the shipping source identity.
define mojo_build_embedded_inputs
	set -e; pid=$$$$; meta="$(abspath $(1)).$$pid.metadata.json"; obj="$(1).$$pid.o"; \
		PYTHONPATH="$(FINAL_ROOT)/tools/test-harness/src" "$(MAX_PYTHON)" \
			tools/quality/src/kamerton_build/adapters/mojo_source_inputs.py \
			--repository-root "$(FINAL_ROOT)" --output "$$meta" \
			$(if $(strip $(MOJO_PUBLIC_COMMIT)),--public-commit "$(MOJO_PUBLIC_COMMIT)") \
			$(if $(strip $(2)),--receipt "$(2)"); \
		"$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -O2 -Wall -Wextra -Werror \
			"-DKAMERTON_BUILD_METADATA=\"$$meta\"" \
			'-DKAMERTON_FORMATTER_LOCK="$(FINAL_ROOT)/src/rust/Cargo.lock"' \
			'-DKAMERTON_ENGINE_CATALOG="$(FINAL_ROOT)/spec/engines.json"' \
			$(if $(strip $(2)),'-DKAMERTON_MAX_COMPILED_ROUTE_EVIDENCE="$(abspath $(2))"') \
			-c src/mojo/native/embedded_build_inputs.c -o "$$obj"; \
		if cmp -s "$$meta" "$(1).metadata.json" 2>/dev/null; then \
			rm -f "$$meta"; \
		else \
			mv -f "$$meta" "$(1).metadata.json"; \
		fi; \
		if cmp -s "$$obj" "$(1)" 2>/dev/null; then \
			rm -f "$$obj"; \
		else \
			mv -f "$$obj" "$(1)"; \
		fi
endef

mojo-shipping-build-inputs:
	@if test -n "$(MOJO_GATE_RECEIPT)"; then test -r "$(MOJO_GATE_RECEIPT)"; fi
	@mkdir -p "$(MOJO_GATE_ROOT)"
	$(call mojo_build_embedded_inputs,$(MOJO_GATE_INPUT_OBJECT),$(MOJO_GATE_RECEIPT))

# Expose the actual optimized, non-instrumented profile to the neutral harness.
# This alias keeps one shipping recipe: Mojo -O3 and the formatter's Cargo release.
Release: build-mojo-engine

build-mojo-engine: verify-max-toolchain formatter-shim $(NATIVE_ARTIFACT_OBJECT) \
	$(MAX_QUERY_TRANSPORT_OBJECT) $(MAX_LINK_TRANSPORT_OBJECT) mojo-shipping-build-inputs \
	build-max-current-object-decode-control
	$(mojo_require_target_accelerator)
	"$(MOJO)" build $(MOJO_MAX_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) \
		-I "$(MOJO_IMPORT_ROOT)" \
		-D "KAMERTON_CC_VERSION=$$($(CC) --version | head -n 1)" \
		-D "KAMERTON_MOJO_VERSION=$$($(MOJO) --version)" \
		-D "KAMERTON_RUST_VERSION=$$(cd src/rust && $(RUSTC) --version)" \
		-D "KAMERTON_REPOSITORY_ROOT=$(FINAL_ROOT)" \
		src/mojo/kamerton-engine-mojo.mojo \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MOJO_GATE_INPUT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_QUERY_TRANSPORT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl \
		-Xlinker "-Map=$(FINAL_ROOT)/$(MOJO_GATE_ROOT)/shipping.link-map" \
		-o "$(MOJO_GATE_ENGINE)"
	$(mojo_check_current_object_decodes)

# Consume the image just produced by the ordinary Release recipe. This target
# does not rebuild it, run kernels, create a receipt, or admit a capability.
build-max-current-object-decode-control: verify-max-toolchain formatter-shim \
	$(NATIVE_ARTIFACT_OBJECT) $(NATIVE_BUILD_INPUT_OBJECT) $(MAX_LINK_TRANSPORT_OBJECT)
	@test -x "$(LLVM_OBJDUMP)"
	@mkdir -p "$(MOJO_GATE_ROOT)"
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) -I "$(MOJO_IMPORT_ROOT)" \
		src/mojo/tests/max_gpu/compiled/max_gpu_compiled_object_controls.mojo \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_BUILD_INPUT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl \
		-o "$(MOJO_GATE_ROOT)/max_gpu_compiled_object_controls-host"
define mojo_check_current_object_decodes
	# Unique retained scratch prevents concurrent/prior evidence overwrite. The
	# Python control bounds each output and this run's total retained byte count.
	@decode_root="$$(mktemp -d "$(abspath $(MOJO_GATE_ROOT))/current-object-decodes.XXXXXXXX")"; \
	"$(MAX_PYTHON)" src/mojo/tests/max_gpu/compiled/check_current_object_decodes.py \
		--control "$(MOJO_GATE_ROOT)/max_gpu_compiled_object_controls-host" \
		--image "$(MOJO_GATE_ENGINE)" --objdump "$(LLVM_OBJDUMP)" --output "$$decode_root"
endef

test-max-current-object-decodes-host: build-max-current-object-decode-control
	@test -r "$(MOJO_GATE_ENGINE)"
	$(mojo_check_current_object_decodes)

# Separate compiler-only concrete entry elaboration; never executes test bodies.
# Emit the same full unoptimized LLVM module as documented compact bitcode:
# textual output exceeds the existing 128MiB bound and has no product consumer.
typecheck-mojo-engine: verify-mojo-target-accelerator verify-max-toolchain
	@mkdir -p "$(MOJO_GATE_ROOT)"
	"$(MOJO)" build $(MOJO_MAX_TARGET_FLAGS) --emit llvm-bitcode $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) \
		-I "$(MOJO_IMPORT_ROOT)" \
		-D "KAMERTON_CC_VERSION=$$($(CC) --version | head -n 1)" \
		-D "KAMERTON_MOJO_VERSION=$$($(MOJO) --version)" \
		-D "KAMERTON_RUST_VERSION=$$(cd src/rust && $(RUSTC) --version)" \
		-D "KAMERTON_REPOSITORY_ROOT=$(FINAL_ROOT)" \
		src/mojo/kamerton-engine-mojo.mojo -o "$(MOJO_GATE_TYPE_IR)"

# Normal and strict JIT plus strict AOT are distinct existing compiler modes.
# The processor gates need no GPU; GPU strict AOT binaries compile on CPU and run on device.
test-mojo-gates:
	@rc=0; \
	$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 test-mojo-cpu-gates || rc=$$?; \
	$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 test-mojo-gpu-gates || rc=$$?; \
	exit $$rc

MOJO_CPU_GATE_HEAVY_JOBS := $(or $(strip $(shell printf '%s\n' '$(MOJO_CPU_GATE_JOBS)' | awk '/^[0-9]+$$/ && $$1 >= 4 { print int($$1 / 2); next } { print 1 }')),1)
MOJO_CPU_GATE_HEAVY_TARGETS := test test-strict
MOJO_CPU_GATE_LIGHT_TARGETS := \
	test-mojo-build-metadata-host test-session-transport \
	test-max-query-transport-host test-max-link-file-hash-host test-native-process \
	test-formatter-shim-aot test-configuration-codec-aot test-max-compiled-image-host \
	test-max-compiled-candidate-host test-calibrated-comparisons-cpu
MOJO_CPU_GATE_TARGETS := \
	test-mojo-build-metadata-host $(MOJO_CPU_GATE_HEAVY_TARGETS) \
	$(filter-out test-mojo-build-metadata-host,$(MOJO_CPU_GATE_LIGHT_TARGETS))

test-mojo-cpu-gates:
	@bash -u -c ' \
		set -u; \
		max_jobs="$(MOJO_CPU_GATE_JOBS)"; \
		case "$$max_jobs" in ""|*[!0-9]*|0) max_jobs=1;; esac; \
		if [ "$$max_jobs" -le 1 ]; then \
			rc=0; \
			for target in $(MOJO_CPU_GATE_TARGETS); do \
				"$(MAKE)" --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 "$$target" || rc=$$?; \
			done; \
			exit $$rc; \
		fi; \
		log_dir="$$(mktemp -d "$${TMPDIR:-/tmp}/mojo-cpu-gates.XXXXXXXX")"; \
		trap "rm -rf \"$$log_dir\"" EXIT; \
		declare -A pid_cost=(); \
		active_cost=0; rc=0; \
		wait_slot() { \
			while [ "$$((active_cost + cost))" -gt "$$max_jobs" ] && [ "$$active_cost" -gt 0 ]; do \
				done_pid=""; \
				wait -n -p done_pid || rc=$$?; \
				if [ -n "$$done_pid" ] && [ -n "$${pid_cost[$$done_pid]+x}" ]; then \
					active_cost=$$((active_cost - pid_cost[$$done_pid])); \
					unset "pid_cost[$$done_pid]"; \
				fi; \
			done; \
		}; \
		cost="$(MOJO_CPU_GATE_HEAVY_JOBS)"; \
		for target in $(MOJO_CPU_GATE_HEAVY_TARGETS); do \
			wait_slot; \
			"$(MAKE)" --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 \
				MOJO_BUILD_JOBS=1 MOJO_TEST_JOBS="$(MOJO_CPU_GATE_HEAVY_JOBS)" "$$target" \
				>"$$log_dir/$$target.log" 2>&1 & \
			pid_cost[$$!]=$$cost; \
			active_cost=$$((active_cost + cost)); \
		done; \
		cost=1; \
		for target in $(MOJO_CPU_GATE_LIGHT_TARGETS); do \
			wait_slot; \
			"$(MAKE)" --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 \
				MOJO_BUILD_JOBS=1 MOJO_TEST_JOBS=1 "$$target" \
				>"$$log_dir/$$target.log" 2>&1 & \
			pid_cost[$$!]=$$cost; \
			active_cost=$$((active_cost + cost)); \
		done; \
		for p in "$${!pid_cost[@]}"; do \
			wait "$$p" || rc=$$?; \
		done; \
		for target in $(MOJO_CPU_GATE_TARGETS); do \
			if [ -f "$$log_dir/$$target.log" ]; then \
				cat "$$log_dir/$$target.log"; \
			fi; \
		done; \
		exit $$rc'

test-mojo-gpu-gates:
	@rc=0; aot_built=1; \
	$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j "$(MOJO_BUILD_JOBS)" build-mojo-gpu-tests || { rc=$$?; aot_built=0; }; \
	$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 test-gpu || rc=$$?; \
	$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 test-gpu-strict || rc=$$?; \
	if [ "$$aot_built" -eq 1 ]; then \
		$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 run-mojo-gpu-strict-tests || rc=$$?; \
		$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 test-calibrated-comparisons-gpu || rc=$$?; \
	fi; \
	exit $$rc

build/mojo/ordinary_session_transport_tests: src/mojo/tests/runner/ordinary_session_transport_tests.mojo $(MOJO_TEST_INPUTS_STAMP)
	@mkdir -p build/mojo
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) \
		-I "$(MOJO_IMPORT_ROOT)" src/mojo/tests/runner/ordinary_session_transport_tests.mojo \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-o "$@"

.PHONY: test-session-transport
test-session-transport: prepare-mojo-test-inputs
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" build/mojo/ordinary_session_transport_tests
	build/mojo/ordinary_session_transport_tests

.PHONY: test-mojo-build-metadata-host
test-mojo-build-metadata-host:
	PYTHONPATH="$(FINAL_ROOT)/tools/test-harness/src" "$(MAX_PYTHON)" \
		-m unittest discover -v -s tools/quality/tests/source_organization -p test_mojo_source_inputs.py
	"$(MAX_PYTHON)" -m unittest discover -v \
		-s src/mojo/tests/max_gpu/compiled -p test_check_current_object_decodes.py
	"$(MAX_PYTHON)" -m unittest discover -v \
		-s src/mojo/tests/compile_target -p test_target_accelerator.py
	"$(MAX_PYTHON)" -m unittest discover -v \
		-s src/mojo/tests/compile_target -p test_gate_orchestration.py
	PYTHONPATH="$(FINAL_ROOT):$(FINAL_ROOT)/tools/quality/src:$(FINAL_ROOT)/tools/test-harness/src" "$(MAX_PYTHON)" \
		-m unittest discover -v -s tools/quality/tests/source_organization -p test_mojo_warning_and_format_gates.py
	PYTHONPATH="$(FINAL_ROOT):$(FINAL_ROOT)/tools/quality/src:$(FINAL_ROOT)/tools/test-harness/src" "$(MAX_PYTHON)" \
		-m unittest discover -v -s tools/quality/tests/source_organization -p test_mojo_gpu_memory_policy.py

build/mojo/max_gpu_compiled_image_tests: src/mojo/tests/max_gpu/compiled/max_gpu_compiled_image_tests.mojo $(MOJO_TEST_INPUTS_STAMP)
	@mkdir -p build/mojo
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) -I "$(MOJO_IMPORT_ROOT)" \
		src/mojo/tests/max_gpu/compiled/max_gpu_compiled_image_tests.mojo \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl \
		-o "$@"

test-max-compiled-image-host: prepare-mojo-test-inputs
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" build/mojo/max_gpu_compiled_image_tests
	build/mojo/max_gpu_compiled_image_tests

build/mojo/quality-gates/max_gpu_compiled_candidate_binding-host: src/mojo/tests/max_gpu/compiled/max_gpu_compiled_candidate_binding_tests.mojo $(MOJO_TEST_INPUTS_STAMP)
	@mkdir -p "$(MOJO_GATE_ROOT)"
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) -I "$(MOJO_IMPORT_ROOT)" \
		src/mojo/tests/max_gpu/compiled/max_gpu_compiled_candidate_binding_tests.mojo \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_BUILD_INPUT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl \
		-o "$@"

# Structural fixtures never stand in for current-PID physical admission.
test-max-compiled-candidate-host: prepare-mojo-test-inputs
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" build/mojo/quality-gates/max_gpu_compiled_candidate_binding-host
	build/mojo/quality-gates/max_gpu_compiled_candidate_binding-host
