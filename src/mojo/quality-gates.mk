# Ordinary engine build and complete test modes. Admission is a separate gate.
MOJO_GATE_ROOT ?= build/mojo/quality-gates
MOJO_GATE_INPUT_OBJECT := $(MOJO_GATE_ROOT)/embedded_build_inputs.o
MOJO_GATE_ENGINE := $(MOJO_GATE_ROOT)/kamerton-engine-mojo
MOJO_GATE_TYPE_IR := $(MOJO_GATE_ROOT)/kamerton-engine-mojo.typecheck.bc
MOJO_CPU_ONLY_ENGINE := $(MOJO_CPU_ONLY_ROOT)/kamerton-engine-mojo
MOJO_CPU_ONLY_TYPE_IR := $(MOJO_CPU_ONLY_ROOT)/kamerton-engine-mojo.typecheck.bc
# Shipping observation is optional. Parser fixtures cannot establish current
# image/per-operation execution evidence or supply a capability verdict.
MOJO_GATE_RECEIPT ?=
MBLACK ?= mblack
CLANG_FORMAT ?= /usr/sbin/clang-format
CLANG_TIDY ?= $(ROCM_PATH)/lib/llvm/bin/clang-tidy
LLVM_OBJDUMP ?= $(ROCM_PATH)/lib/llvm/bin/llvm-objdump
MOJO_C_FILES := $(sort $(wildcard src/mojo/native/*.c src/mojo/tests/native/*.c src/mojo/tests/max_gpu/cache/*.c src/mojo/tests/max_gpu/link/*.c src/mojo/tests/max_gpu/query/*.c))
MOJO_C_HEADERS := $(sort $(wildcard src/mojo/native/*.h))

.PHONY: Release Release-cpu mojo-shipping-build-inputs mojo-standalone-cpu-build-inputs \
	build-mojo-engine build-mojo-engine-cpu typecheck-mojo-engine \
	typecheck-mojo-engine-cpu _typecheck-mojo-engine-cpu \
	test-mojo-gates test-mojo-cpu-gates test-mojo-cpu-only-gates test-mojo-gpu-gates \
	test-max-compiled-candidate-host test-max-compiled-image-host \
	test-max-current-object-decodes-host \
	build-max-current-object-decode-control \
	verify-mojo-format-toolchain verify-mojo-native-toolchain \
	format-mojo format-mojo-cpu lint-mojo-native lint-mojo-native-cpu

verify-mojo-format-toolchain:
	@actual="$$($(MAX_PYTHON) -c 'from importlib.metadata import version; print(version("mblack"))')"; \
	test "$$actual" = "26.7.0" || { echo "unsupported mblack distribution: $$actual" >&2; exit 1; }

# Same admitted C/C++ pins, independently checked at the Mojo gate boundary.
verify-mojo-native-toolchain: verify-rocm-sdk
	@actual="$$($(CLANG_FORMAT) --version)"; \
	case "$$actual" in *"clang-format version 23.1.6 "*) ;; *) echo "unsupported clang-format: $$actual" >&2; exit 1;; esac
	@actual="$$($(CLANG_TIDY) --version)"; \
	case "$$actual" in *"AMD LLVM version 24.0.0git"*) ;; *) echo "unsupported clang-tidy: $$actual" >&2; exit 1;; esac

format-mojo: verify-mojo-format-toolchain verify-mojo-native-toolchain
	"$(MBLACK)" --target-version mojo --check --safe --workers 1 --include '\.mojo$$' src/mojo
	"$(CLANG_FORMAT)" --style=LLVM --dry-run --Werror $(MOJO_C_FILES) $(MOJO_C_HEADERS)

format-mojo-cpu: verify-mojo-format-toolchain
	"$(MBLACK)" --target-version mojo --check --safe --workers 1 --include '\.mojo$$' src/mojo

MOJO_CPU_ONLY_STUB_C := src/mojo/native/max_gpu_query_transport_cpu_only.c

# The refusal stub implements the exact shared ABI in max_gpu_query_abi.h and
# leaves caller output buffers untouched, so parameter-usage heuristics
# (readability-non-const-parameter, bugprone-easily-swappable-parameters) are
# scoped off for that single stub file only; every other C unit keeps full rules.
lint-mojo-native: verify-rocm-sdk verify-mojo-native-toolchain
	"$(CLANG_TIDY)" --config-file=src/mojo/.clang-tidy --header-filter='.*/src/mojo/.*' --quiet \
		$(filter-out $(MOJO_CPU_ONLY_STUB_C),$(MOJO_C_FILES)) -- \
		$(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -Wall -Wextra -Werror -I "$(ROCM_INCLUDE_ROOT)" \
		'-DKAMERTON_BUILD_METADATA="build/mojo/embedded_build_inputs.o.metadata.json"' \
		'-DKAMERTON_FORMATTER_LOCK="src/rust/Cargo.lock"' \
		'-DKAMERTON_ENGINE_CATALOG="spec/engines.json"' \
		'-DKAMERTON_MAX_COMPILED_ROUTE_EVIDENCE="$(MOJO_GATE_RECEIPT)"'
	"$(CLANG_TIDY)" --config-file=src/mojo/.clang-tidy \
		--checks='-bugprone-easily-swappable-parameters,-readability-non-const-parameter' \
		--header-filter='.*/src/mojo/.*' --quiet $(MOJO_CPU_ONLY_STUB_C) -- \
		$(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -Wall -Wextra -Werror

MOJO_CPU_ONLY_C_FILES := src/mojo/native/posix_artifacts.c \
	src/mojo/native/max_gpu_link_transport.c \
	src/mojo/native/max_gpu_query_transport_cpu_only.c \
	src/mojo/tests/max_gpu/query/max_gpu_query_transport_cpu_only_tests.c \
	src/mojo/tests/native/native_process_test_support.c

lint-mojo-native-cpu:
	@for source in $(MOJO_CPU_ONLY_C_FILES); do \
		"$(CC)" $(MOJO_NATIVE_C_CPPFLAGS) -std=c17 -Wall -Wextra -Werror -fsyntax-only "$$source" || exit $$?; \
	done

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
			$(if $(strip $(2)),--receipt "$(2)") \
			$(3); \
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
	$(call mojo_build_embedded_inputs,$(MOJO_GATE_INPUT_OBJECT),$(MOJO_GATE_RECEIPT),)

mojo-standalone-cpu-build-inputs:
	@mkdir -p "$(MOJO_CPU_ONLY_ROOT)"
	$(call mojo_build_embedded_inputs,$(NATIVE_BUILD_INPUT_CPU_OBJECT),,--standalone-cpu)

# Expose the actual optimized, non-instrumented profile to the neutral harness.
# This alias keeps one shipping recipe: Mojo -O3 and the formatter's Cargo release.
Release: build-mojo-engine

Release-cpu:
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" MOJO_STANDALONE_CPU=1 build-mojo-engine-cpu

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

# Standalone CPU-only build: no ROCm SDK, no GPU accelerator, no shipping receipt.
# MOJO_STANDALONE_NO_GPU_ENV repeats the override exports for static recipe auditability.
build-mojo-engine-cpu: verify-max-toolchain formatter-shim $(NATIVE_ARTIFACT_OBJECT) \
	$(MAX_QUERY_TRANSPORT_CPU_OBJECT) $(MAX_LINK_TRANSPORT_OBJECT) \
	mojo-standalone-cpu-build-inputs
	@if [ "$(MOJO_STANDALONE_CPU)" != "1" ]; then \
		echo "build-mojo-engine-cpu requires MOJO_STANDALONE_CPU=1 (use Release-cpu)" >&2; \
		exit 2; \
	fi
	@mkdir -p "$(MOJO_CPU_ONLY_ROOT)"
	$(MOJO_STANDALONE_NO_GPU_ENV) "$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) \
		-I "$(MOJO_IMPORT_ROOT)" \
		-D "KAMERTON_CC_VERSION=$$($(CC) --version | head -n 1)" \
		-D "KAMERTON_MOJO_VERSION=$$($(MOJO) --version)" \
		-D "KAMERTON_RUST_VERSION=$$(cd src/rust && $(RUSTC) --version)" \
		-D "KAMERTON_REPOSITORY_ROOT=$(FINAL_ROOT)" \
		src/mojo/kamerton-engine-mojo.mojo \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_BUILD_INPUT_CPU_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_QUERY_TRANSPORT_CPU_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl \
		-o "$(MOJO_CPU_ONLY_ENGINE)"

# Consume the image just produced by the ordinary Release recipe. This target
# does not rebuild it, run kernels, create a receipt, or admit a capability.
build-max-current-object-decode-control: verify-rocm-sdk verify-max-toolchain formatter-shim \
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

typecheck-mojo-engine-cpu:
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" MOJO_STANDALONE_CPU=1 _typecheck-mojo-engine-cpu

_typecheck-mojo-engine-cpu: verify-max-toolchain
	@mkdir -p "$(MOJO_CPU_ONLY_ROOT)"
	$(MOJO_STANDALONE_NO_GPU_ENV) "$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) --emit llvm-bitcode $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) \
		-I "$(MOJO_IMPORT_ROOT)" \
		-D "KAMERTON_CC_VERSION=$$($(CC) --version | head -n 1)" \
		-D "KAMERTON_MOJO_VERSION=$$($(MOJO) --version)" \
		-D "KAMERTON_RUST_VERSION=$$(cd src/rust && $(RUSTC) --version)" \
		-D "KAMERTON_REPOSITORY_ROOT=$(FINAL_ROOT)" \
		src/mojo/kamerton-engine-mojo.mojo -o "$(MOJO_CPU_ONLY_TYPE_IR)"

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

MOJO_CPU_ONLY_GATE_LIGHT_TARGETS := \
	test-session-transport \
	test-max-link-transport-cpu-only test-max-link-file-hash-cpu-only test-native-process \
	test-formatter-shim-aot test-configuration-codec-aot test-max-compiled-image-host \
	test-max-compiled-candidate-host test-calibrated-comparisons-cpu
MOJO_CPU_ONLY_GATE_TARGETS := \
	$(MOJO_CPU_GATE_HEAVY_TARGETS) $(MOJO_CPU_ONLY_GATE_LIGHT_TARGETS)

# Shared CPU gate scheduler: $(1)=standalone flag (0/1), $(2)=ordered targets,
# $(3)=heavy targets, $(4)=light targets, $(5)=log directory prefix.
define mojo_run_cpu_gate_loop
	@bash -u -c ' \
		set -u; \
		max_jobs="$(MOJO_CPU_GATE_JOBS)"; \
		case "$$max_jobs" in ""|*[!0-9]*|0) max_jobs=1;; esac; \
		if [ "$$max_jobs" -le 1 ]; then \
			rc=0; \
			for target in $(2); do \
				"$(MAKE)" --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 MOJO_STANDALONE_CPU=$(1) "$$target" || rc=$$?; \
			done; \
			exit $$rc; \
		fi; \
		log_dir="$$(mktemp -d "$${TMPDIR:-/tmp}/$(5).XXXXXXXX")"; \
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
		for target in $(3); do \
			wait_slot; \
			"$(MAKE)" --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 MOJO_STANDALONE_CPU=$(1) \
				MOJO_BUILD_JOBS=1 MOJO_TEST_JOBS="$(MOJO_CPU_GATE_HEAVY_JOBS)" "$$target" \
				>"$$log_dir/$$target.log" 2>&1 & \
			pid_cost[$$!]=$$cost; \
			active_cost=$$((active_cost + cost)); \
		done; \
		cost=1; \
		for target in $(4); do \
			wait_slot; \
			"$(MAKE)" --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 MOJO_STANDALONE_CPU=$(1) \
				MOJO_BUILD_JOBS=1 MOJO_TEST_JOBS=1 "$$target" \
				>"$$log_dir/$$target.log" 2>&1 & \
			pid_cost[$$!]=$$cost; \
			active_cost=$$((active_cost + cost)); \
		done; \
		for p in "$${!pid_cost[@]}"; do \
			wait "$$p" || rc=$$?; \
		done; \
		for target in $(2); do \
			if [ -f "$$log_dir/$$target.log" ]; then \
				cat "$$log_dir/$$target.log"; \
			fi; \
		done; \
		exit $$rc'
endef

test-mojo-cpu-gates:
	$(call mojo_run_cpu_gate_loop,0,$(MOJO_CPU_GATE_TARGETS),$(MOJO_CPU_GATE_HEAVY_TARGETS),$(MOJO_CPU_GATE_LIGHT_TARGETS),mojo-cpu-gates)

test-mojo-cpu-only-gates:
	$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" -j 1 MOJO_STANDALONE_CPU=0 test-mojo-build-metadata-host
	$(call mojo_run_cpu_gate_loop,1,$(MOJO_CPU_ONLY_GATE_TARGETS),$(MOJO_CPU_GATE_HEAVY_TARGETS),$(MOJO_CPU_ONLY_GATE_LIGHT_TARGETS),mojo-cpu-only-gates)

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

$(MOJO_ACTIVE_OUT_ROOT)/ordinary_session_transport_tests: src/mojo/tests/runner/ordinary_session_transport_tests.mojo $(MOJO_ACTIVE_TEST_STAMP)
	@mkdir -p "$(MOJO_ACTIVE_OUT_ROOT)"
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) \
		-I "$(MOJO_IMPORT_ROOT)" src/mojo/tests/runner/ordinary_session_transport_tests.mojo \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-o "$@"

.PHONY: test-session-transport
test-session-transport: prepare-mojo-test-inputs
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" MOJO_STANDALONE_CPU=$(MOJO_STANDALONE_CPU) "$(MOJO_ACTIVE_OUT_ROOT)/ordinary_session_transport_tests"
	"$(MOJO_ACTIVE_OUT_ROOT)/ordinary_session_transport_tests"

.PHONY: test-mojo-build-metadata-host
test-mojo-build-metadata-host:
	env -u MAKEFLAGS -u MFLAGS -u MOJO_STANDALONE_CPU \
		PYTHONPATH="$(FINAL_ROOT)/tools/test-harness/src" "$(MAX_PYTHON)" \
		-m unittest discover -v -s tools/quality/tests/source_organization -p test_mojo_source_inputs.py
	env -u MAKEFLAGS -u MFLAGS -u MOJO_STANDALONE_CPU "$(MAX_PYTHON)" -m unittest discover -v \
		-s src/mojo/tests/max_gpu/compiled -p test_check_current_object_decodes.py
	env -u MAKEFLAGS -u MFLAGS -u MOJO_STANDALONE_CPU "$(MAX_PYTHON)" -m unittest discover -v \
		-s src/mojo/tests/compile_target -p test_target_accelerator.py
	env -u MAKEFLAGS -u MFLAGS -u MOJO_STANDALONE_CPU "$(MAX_PYTHON)" -m unittest discover -v \
		-s src/mojo/tests/compile_target -p test_gate_orchestration.py
	env -u MAKEFLAGS -u MFLAGS -u MOJO_STANDALONE_CPU \
		PYTHONPATH="$(FINAL_ROOT):$(FINAL_ROOT)/tools/quality/src:$(FINAL_ROOT)/tools/test-harness/src" "$(MAX_PYTHON)" \
		-m unittest discover -v -s tools/quality/tests/source_organization -p test_mojo_warning_and_format_gates.py
	env -u MAKEFLAGS -u MFLAGS -u MOJO_STANDALONE_CPU \
		PYTHONPATH="$(FINAL_ROOT):$(FINAL_ROOT)/tools/quality/src:$(FINAL_ROOT)/tools/test-harness/src" "$(MAX_PYTHON)" \
		-m unittest discover -v -s tools/quality/tests/source_organization -p test_mojo_gpu_memory_policy.py

$(MOJO_ACTIVE_OUT_ROOT)/max_gpu_compiled_image_tests: src/mojo/tests/max_gpu/compiled/max_gpu_compiled_image_tests.mojo $(MOJO_ACTIVE_TEST_STAMP)
	@mkdir -p "$(MOJO_ACTIVE_OUT_ROOT)"
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) -I "$(MOJO_IMPORT_ROOT)" \
		src/mojo/tests/max_gpu/compiled/max_gpu_compiled_image_tests.mojo \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl \
		-o "$@"

test-max-compiled-image-host: prepare-mojo-test-inputs
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" MOJO_STANDALONE_CPU=$(MOJO_STANDALONE_CPU) "$(MOJO_ACTIVE_OUT_ROOT)/max_gpu_compiled_image_tests"
	"$(MOJO_ACTIVE_OUT_ROOT)/max_gpu_compiled_image_tests"

$(MOJO_ACTIVE_OUT_ROOT)/quality-gates/max_gpu_compiled_candidate_binding-host: src/mojo/tests/max_gpu/compiled/max_gpu_compiled_candidate_binding_tests.mojo $(MOJO_ACTIVE_TEST_STAMP)
	@mkdir -p "$(MOJO_ACTIVE_OUT_ROOT)/quality-gates"
	"$(MOJO)" build $(MOJO_CPU_TARGET_FLAGS) $(MOJO_WERROR_FLAGS) --fp-mode contract=off -O3 -j $(MOJO_BUILD_JOBS) -I "$(MOJO_IMPORT_ROOT)" \
		src/mojo/tests/max_gpu/compiled/max_gpu_compiled_candidate_binding_tests.mojo \
		-Xlinker "$(FORMATTER_SHIM_STATIC_LIBRARY)" \
		-Xlinker "$(FINAL_ROOT)/$(NATIVE_ARTIFACT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MOJO_ACTIVE_BUILD_INPUT_OBJECT)" \
		-Xlinker "$(FINAL_ROOT)/$(MAX_LINK_TRANSPORT_OBJECT)" -Xlinker -ldl \
		-o "$@"

# Structural fixtures never stand in for current-PID physical admission.
test-max-compiled-candidate-host: prepare-mojo-test-inputs
	@$(MAKE) --no-print-directory -f "$(MOJO_MAKEFILE)" MOJO_STANDALONE_CPU=$(MOJO_STANDALONE_CPU) "$(MOJO_ACTIVE_OUT_ROOT)/quality-gates/max_gpu_compiled_candidate_binding-host"
	"$(MOJO_ACTIVE_OUT_ROOT)/quality-gates/max_gpu_compiled_candidate_binding-host"
