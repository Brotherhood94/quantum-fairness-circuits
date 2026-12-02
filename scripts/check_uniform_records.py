"""Audit indexed states, direct counts, and actual IQAE circuit powers to 1e-10."""
import argparse
import json

import numpy as np
from qiskit.quantum_info import Statevector
from qiskit_algorithms import EstimationProblem, IterativeAmplitudeEstimation

from experiments.datasets import add_io_arguments, dataset, dataset_manifest, validate_protocol
from qfair import toy_preparation, events_for, event_preparation, grover_operator
from qfair.simulation import circuit_statevector

TOLERANCE = 1e-10


def check_dataset(config, name, powers=None):
    rows, weights = dataset(config, name)
    assert weights is None, 'This audit requires individually indexed uniform records'
    prep, reg = toy_preparation(rows)
    metadata = dataset_manifest(config, name)
    n = metadata['index_qubits']
    expected = np.zeros(2**prep.num_qubits, dtype=complex)
    for i, (a, y, h) in enumerate(rows):
        expected[i | int(a)<<n | int(y)<<(n+1) | int(h)<<(n+2)] = 1/np.sqrt(len(rows))
    state = circuit_statevector(prep)
    preparation_residual = float(np.max(np.abs(state.data-expected)))
    assert preparation_residual < TOLERANCE
    # Comparing the entire vector verifies the encoding, duplicate indices and no extra support.
    zero = np.zeros_like(expected); zero[0] = 1
    inverse_residual = float(np.max(np.abs(state.evolve(prep.inverse()).data-zero)))
    assert inverse_residual < TOLERANCE
    if len(rows) == 2**n:
        assert prep.count_ops().get('h', 0) == n
        assert 'state_preparation' not in prep.count_ops()
    checks = {}
    for event in events_for():
        b = event_preparation(prep, reg, event)
        q = grover_operator(b)
        problem = EstimationProblem(state_preparation=b, grover_operator=q,
                                    objective_qubits=[b.num_qubits-1])
        p = sum(event.matches(row) for row in rows)/len(rows)
        theta = np.arcsin(np.sqrt(p))
        tested = sorted(set(range(5)) | set((powers or {}).get(event.key, [])))
        residuals = {}
        for k in tested:
            circuit = IterativeAmplitudeEstimation(.02, .05).construct_circuit(problem, k, measurement=False)
            actual = float(circuit_statevector(circuit).probabilities([b.num_qubits-1])[1])
            residuals[str(k)] = abs(actual-float(np.sin((2*k+1)*theta)**2))
            assert residuals[str(k)] < TOLERANCE, (name, event.key, k, residuals[str(k)])
        checks[event.key] = {'direct_probability':p, 'powers':tested, 'residuals':residuals}
    return {'record_count':len(rows), 'iqae_qubits':prep.num_qubits+1,
            'preparation_max_residual':preparation_residual, 'inverse_max_residual':inverse_residual,
            'events':checks}


def main():
    parser=argparse.ArgumentParser()
    add_io_arguments(parser)
    cli=parser.parse_args()
    config=json.loads(cli.config.read_text())
    validate_protocol(config)
    raw=json.loads((cli.output_dir/'raw.json').read_text())
    assert len(raw)==len(config['examples'])*len(config['precisions'])*len(config['seeds'])
    output={'tolerance':TOLERANCE,'reports_checked':len(raw),'datasets':{}}
    for name in config['examples']:
        powers={event.key:set() for event in events_for()}
        for report in raw:
            if report['example']==name:
                for key,resource in report['resources'].items():
                    powers[key].update(r['k'] for r in resource['rounds'])
        output['datasets'][name]=check_dataset(config,name,powers)
        print(f'{name}: indexed preparation, inverse, 12 direct counts and all encountered powers passed',flush=True)
    (cli.output_dir/'circuit-checks.json').write_text(json.dumps(output,indent=2)+'\n')


if __name__=='__main__': main()
