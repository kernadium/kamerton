PYTHON := .venv/bin/python
QUALITY_ENV := PYTHONPATH=canonical-reference/src:canonical-reference:tools/quality/src:tools/test-harness/src:tools/benchmark-tui/src PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
COMPARISON_REF ?=

.PHONY: bootstrap coverage-activate format-check lint typecheck test handoff-check quality ci-quality development-quality release-quality mutations coverage

# Creates the shared installs once and links them into this work folder.
bootstrap:
	./kamerton setup --family python
	./kamerton setup --family julia

coverage-activate:
	$(QUALITY_ENV) $(PYTHON) -m kamerton_quality coverage activate --repository-root .

format-check:
	$(PYTHON) -m ruff format --check --no-cache tools/quality tools/test-harness tools/benchmark-tui

lint:
	$(PYTHON) -m ruff check --no-cache tools/quality tools/test-harness tools/benchmark-tui

typecheck:
	MYPYPATH=canonical-reference/src:canonical-reference $(QUALITY_ENV) $(PYTHON) -m mypy --strict --cache-dir=build/quality/mypy-cache tools/quality/src tools/test-harness/src tools/quality/tests tools/test-harness/tests tools/benchmark-tui

test:
	$(QUALITY_ENV) $(PYTHON) -m pytest -W error -m 'not coverage_bound_dotnet_educational_train' tools/quality/tests tools/test-harness/tests tools/benchmark-tui/tests

# Run once for a completed candidate, not after each edit or focused unit test.
handoff-check:
	$(QUALITY_ENV) $(PYTHON) -m kamerton_quality.duplication --repository-root . --comparison-ref "$(COMPARISON_REF)" --min-tokens 75

quality:
	$(QUALITY_ENV) $(PYTHON) -m kamerton_quality check --repository-root . --require-complete --comparison-ref "$(COMPARISON_REF)"

ci-quality:
	$(QUALITY_ENV) $(PYTHON) -m kamerton_quality check-ci --repository-root . --require-complete --comparison-ref "$(COMPARISON_REF)"

# Fresh output per attempt; state references only authenticated unchanged language passes.
development-quality:
	$(QUALITY_ENV) $(PYTHON) -m kamerton_quality verify-languages --repository-root . --comparison-ref "$(COMPARISON_REF)" $(if $(strip $(DEVELOPMENT_STATE)),--development-state "$(DEVELOPMENT_STATE)") --development-output "$(DEVELOPMENT_OUTPUT)"

release-quality:
	@test -n "$(RELEASE_OUTPUT)" || (echo "RELEASE_OUTPUT must name a fresh build directory" >&2; exit 2)
	$(QUALITY_ENV) $(PYTHON) -m kamerton_quality verify-languages --repository-root . --comparison-ref "$(COMPARISON_REF)" --release --release-output "$(RELEASE_OUTPUT)"

mutations:
	$(QUALITY_ENV) $(PYTHON) -m kamerton_quality mutate-checkers --repository-root . --require-complete

coverage:
	$(QUALITY_ENV) $(PYTHON) -m kamerton_quality coverage execute --repository-root .
