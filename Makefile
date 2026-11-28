PY := .venv/bin/python
CLI := .venv/bin/researchrelay
# VEC competition tools (task bundle, not part of the core package).
VEC := PYTHONPATH="$(CURDIR)/examples/vec" $(PY) -m vec_tools
TESTS ?=
PYTEST_ARGS ?=
TEST_ENV := PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
	PYTHONPATH="$(CURDIR)/src:$(CURDIR)/tests"

.PHONY: setup doctor test test-integration test-all require-tests fixture baseline validate public help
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
test-all:
	$(TEST_ENV) $(PY) -m pytest --full-suite $(PYTEST_ARGS)
fixture: data/fixture/index.json
data/fixture/index.json:
	$(VEC) fixture --out data/fixture
baseline: fixture
	$(VEC) baseline --input data/fixture/synthetic.h5ad --out outputs/mock/prediction.h5ad --panel-dir data/fixture --board T1:mock --normalization log1p_normalized --seed 42
validate:
	$(VEC) validate --input outputs/mock/prediction.h5ad --panel-dir data/fixture --board T1:mock
public:
	$(VEC) public --out data/public/$$(date -u +%Y%m%dT%H%M%SZ)
help:
	$(CLI) --help
