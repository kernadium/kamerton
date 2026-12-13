PYTHON := $(abspath ../.venv/bin/python)
SOURCE_PATHS := src tests witnesses
PYTHON_PATHS := src:.:../tools/quality/src:../tools/test-harness/src
REPOSITORY_ROOT := $(abspath ..)
ROOT_PYTHON_PATHS := canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src
PYTHON_ENV := env -u ATEN_CPU_CAPABILITY -u BLIS_NUM_THREADS -u DNNL_MAX_CPU_ISA -u GLIBC_TUNABLES -u GOTO_NUM_THREADS -u MKL_NUM_THREADS -u OMP_NUM_THREADS -u VECLIB_MAXIMUM_THREADS OPENBLAS_CORETYPE=Haswell OPENBLAS_L2_SIZE=2048 OPENBLAS_NUM_THREADS=1 NPY_DISABLE_CPU_FEATURES=X86_V4 LC_ALL=C.UTF-8 PYTEST_ADDOPTS='' PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0 PYTHONIOENCODING=utf-8 PYTHONNOUSERSITE=1 PYTHONPATH=$(PYTHON_PATHS) PYTHONUTF8=1 SOURCE_DATE_EPOCH=0 TZ=UTC
PYTEST_ARGUMENTS := --strict-config --strict-markers -W error -o 'python_classes=Test* When*' -o 'python_functions=test_* should_*' -p no:cacheprovider -ra tests witnesses

.NOTPARALLEL: verify
.PHONY: cpu-check test-tools format-check lint typecheck test verify docs-examples-check docs-examples-write muon-kat-check

# The pinned Haswell OpenBLAS kernels need AVX2 and FMA on x86-64; elsewhere they would stop
# the tests with an illegal instruction, so this refuses first, with the reason.
cpu-check:
	env PYTHONPATH=$(PYTHON_PATHS) $(PYTHON) -B -m kamerton_quality.host_checks

format-check:
	$(PYTHON_ENV) $(PYTHON) -m ruff format --check --no-cache $(SOURCE_PATHS)

lint:
	$(PYTHON_ENV) $(PYTHON) -m ruff check --no-cache $(SOURCE_PATHS)

# Run from the repository root, as the registered check does. From this folder mypy treats the
# shared tools on PYTHONPATH as installed untyped packages and stops with import-untyped.
typecheck:
	cd $(REPOSITORY_ROOT) && $(PYTHON_ENV) PYTHONPATH=$(ROOT_PYTHON_PATHS) MYPYPATH=canonical-reference/src:canonical-reference $(PYTHON) -m mypy --strict --explicit-package-bases --cache-dir=/dev/null $(addprefix canonical-reference/,$(SOURCE_PATHS))

# The source-record witnesses resolve Git only through the build's local test-tool locator
# (build/coverage/tmp/test-tools.json). Write it from this shell's PATH, as the build does.
test-tools:
	env PYTHONPATH=$(PYTHON_PATHS) $(PYTHON) -B -c 'import os, pathlib; from kamerton_quality.coverage_execution.coverage_environment_hosts import stage_test_git_executable; stage_test_git_executable(pathlib.Path("$(REPOSITORY_ROOT)"), os.environ)'

test: cpu-check test-tools
	$(PYTHON_ENV) $(PYTHON) -m pytest $(PYTEST_ARGUMENTS)

verify: format-check lint typecheck test

# Generated teaching examples and direct optimizer vectors use the same numerical profile as tests.
docs-examples-check: cpu-check
	$(PYTHON_ENV) $(PYTHON) -m kamerton_quality.docs_site.reference_examples --check

docs-examples-write: cpu-check
	$(PYTHON_ENV) $(PYTHON) -m kamerton_quality.docs_site.reference_examples --write

muon-kat-check: cpu-check
	$(PYTHON_ENV) $(PYTHON) -m kamerton_canonical.runner.muon_reference_assets.vectors --output ../spec/assets/muon-step-kat.json --check
