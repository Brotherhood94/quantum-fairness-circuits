PYTHON ?= .venv/bin/python
export OPENBLAS_NUM_THREADS := 1
export OMP_NUM_THREADS := 1
export MPLCONFIGDIR := $(CURDIR)/runs/.matplotlib

CONFIG := experiments/config_uniform_records.json
RESULTS := runs/validation

.PHONY: test example reproduce

test:
	$(PYTHON) -m pytest -q -W ignore::DeprecationWarning tests

example:
	$(PYTHON) -m examples.mark_positive

reproduce:
	$(PYTHON) -m experiments.run_validation --config $(CONFIG) --output-dir $(RESULTS)
	$(PYTHON) -m experiments.edge_cases --config $(CONFIG) --output-dir $(RESULTS)
	$(PYTHON) -m scripts.check_uniform_records --config $(CONFIG) --output-dir $(RESULTS)
	$(PYTHON) -m scripts.check_reproducibility --config $(CONFIG) --output-dir $(RESULTS)
	$(PYTHON) -m scripts.audit_uniform_results --config $(CONFIG) --output-dir $(RESULTS)
	$(PYTHON) -m scripts.compare_reference --reference-dir results/reference --results-dir $(RESULTS)
	$(PYTHON) -m scripts.paper_results --results-dir $(RESULTS) --output-dir runs/paper
