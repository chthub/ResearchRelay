PY := .venv/bin/python
CLI := .venv/bin/researchrelay
TESTS ?=
PYTEST_ARGS ?=
TEST_ENV := PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
	PYTHONPATH="$(CURDIR)/src:$(CURDIR)/tests"

.PHONY: setup doctor test test-integration test-core test-vec test-all require-tests help
setup:
	uv sync --locked --link-mode=copy
doctor:
	$(CLI) doctor
require-tests:
	@test -n "$(strip $(TESTS))" || { echo 'Set TESTS="tests/test_file.py" (or file.py::test_name); use make test-all for a full run.' >&2; exit 2; }
test: require-tests
	$(TEST_ENV) $(PY) -m pytest -m "not integration" $(TESTS) $(PYTEST_ARGS)
test-integration: require-tests
	$(TEST_ENV) $(PY) -m pytest -m integration $(TESTS) $(PYTEST_ARGS)
test-core:
	$(TEST_ENV) $(PY) -m pytest --full-suite --ignore=tests/vec --ignore-glob '*/test_harness_t[123].py' $(PYTEST_ARGS)
# VEC's baseline builder updates these three test files at their original paths.
test-vec:
	$(TEST_ENV) $(PY) -m pytest --full-suite tests/vec tests/test_harness_t[123].py $(PYTEST_ARGS)
test-all:
	$(TEST_ENV) $(PY) -m pytest --full-suite $(PYTEST_ARGS)
help:
	$(CLI) --help
