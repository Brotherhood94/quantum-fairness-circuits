# Quantum Circuits for Estimating Group Fairness Metrics

This repository contains the Qiskit circuits and experiments for *Quantum Circuits for Estimating Group Fairness Metrics*. Each record contains a group, a true label, and a classifier prediction. Twelve reversible circuits mark the events that enter four group fairness metrics. The experiments estimate the event probabilities with iterative quantum amplitude estimation (IQAE), compute the metrics with classical arithmetic, and compare the results with exact counts from the same records.

## Install

From a terminal with Python 3.12 and Make installed, run:

```sh
git clone https://github.com/Brotherhood94/quantum-fairness-circuits.git
cd quantum-fairness-circuits
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock
```

Run `make test` to check the circuit and estimation code. The example and experiments use an ideal finite-shot simulator and run locally.

## Try one event

Run `make example` (or `python -m examples.mark_positive`) to draw a marker and estimate the probability that a uniformly chosen record belongs to group 0 **and** has a positive prediction. Exactly one of the four records meets both conditions. Dividing by all four records gives the joint probability, 1/4. The example constructs the marker with:

```python
from qfair import Event, event_marker, toy_preparation

# Each tuple is (group, true label, predicted label).
records = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1)]
preparation, registers = toy_preparation(records)
event = Event(a=0, prediction=1)
marker = event_marker(preparation.num_qubits, registers, event)
```

The marker flips its last qubit for each matching record. The example then passes the same preparation and event to `estimate_events`. With seed 7 and the pinned dependencies, it prints:

```text
Exact probability from the records: 1/4
IQAE estimate: 0.24957
95% confidence interval: [0.21843, 0.28072]
```

For all four metrics, pass `events_for()` to `estimate_events`. The report contains a point estimate, interval, and status for each metric under `metrics`. The four keys are `dp_difference` and `dp_ratio` for demographic parity, `eop_difference` for equal opportunity, and `eo_difference` for equalized odds. Check a metric's status before interpreting its value, since a conditional rate requires a positive denominator.

## Reproduce the paper

Run `make reproduce` to regenerate the experiment results, Table 3, and Figure 11. The experiment uses one index per record in three synthetic datasets:

| Dataset | Records | What it tests |
| --- | ---: | --- |
| Balanced | 8 | All eight triples occur once, giving exact parity. |
| Unequal | 16 | Group and true-label counts stay balanced while prediction rates differ. |
| Minority | 64 | Only six records belong to group 1, so its label-specific rates have small denominators. |

For each dataset, the experiment evaluates three event-probability error targets (0.08, 0.04, and 0.02) with 30 seeds per target, for 270 runs. Each IQAE round uses 16,384 shots. Each run divides its failure probability of 0.05 across the twelve events, then propagates their intervals to the four metrics.

The regenerated table is available as `runs/paper/table-3.csv` and `runs/paper/table-3.tex`, and the figure is `runs/paper/figure-11.pdf`. The reproduction command compares the 270 new reports under `runs/validation/` with the archived estimates and intervals and reports platform metadata separately. The table has one row per dataset and error target. The original measurements remain available under `results/reference/` for comparison.

## Repository contents

| Path | Contents |
| --- | --- |
| `qfair/` | Event markers, state preparation, Grover amplification, finite-shot simulation, IQAE, and classical metric calculations. |
| `experiments/` | Synthetic datasets, original experiment configuration, and validation code. |
| `examples/mark_positive.py` | Complete four-record example, including the independent classical count. |
| `scripts/` | Reproducibility checks, comparison with the archived results, and generation of the paper table and figure. |
| `tests/` | Automated tests for the implementation. |
| `results/reference/` | Archived results from the paper, including exact values, per-run estimates, and summaries. |
| `runs/` | Output created locally when reproducing the experiments. |
| `requirements.lock` | Pinned Python dependencies. |

The code is available under the [MIT License](LICENSE).
