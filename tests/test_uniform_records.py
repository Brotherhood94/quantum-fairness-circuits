import json
from pathlib import Path

import numpy as np
import pytest
from qiskit.quantum_info import Statevector

from experiments.datasets import dataset, expand_records
from qfair import toy_preparation, events_for, exact_events, derive_metrics
from scripts.check_uniform_records import check_dataset
from qfair.simulation import circuit_statevector


CONFIG = json.loads(Path('experiments/config_uniform_records.json').read_text())


@pytest.mark.parametrize('name,n,qubits', [('balanced',8,7),('unequal',16,8),('minority',64,10)])
def test_uniform_record_circuits(name,n,qubits):
    rows,weights=dataset(CONFIG,name)
    expected=[row for row,count in zip(CONFIG['rows'],CONFIG['examples'][name]) for _ in range(count)]
    assert weights is None
    assert rows.tolist()==expected
    result=check_dataset(CONFIG,name)
    assert result['record_count']==n
    assert result['iqae_qubits']==qubits


def test_minority_unweighted_reference_values():
    rows,_=dataset(CONFIG,'minority')
    prep,reg=toy_preparation(rows)
    metrics=derive_metrics(exact_events(prep,reg,events_for()))
    for key,value in {'dp_difference':1/6,'dp_ratio':2/3,
                      'eop_difference':63/116,'eo_difference':63/116}.items():
        assert metrics[key].value==pytest.approx(value,abs=1e-12)
    assert sum(rows[:,0]==0)==58
    assert sum(rows[:,0]==1)==6


@pytest.mark.parametrize('counts', [[1],[-1,2],[0,0],[1.5,2],[True,1]])
def test_invalid_multiplicities(counts):
    with pytest.raises(ValueError): expand_records([(0,0,0),(1,1,1)],counts)


def test_uniform_non_power_of_two_does_not_load_padding():
    rows=[(0,0,0),(0,0,0),(1,1,1)]
    prep,_=toy_preparation(rows)
    state=Statevector.from_instruction(prep)
    expected=np.zeros(32,complex)
    expected[[0,1,2+4+8+16]]=1/np.sqrt(3)
    np.testing.assert_allclose(state.data,expected,atol=1e-12)
    restored=state.evolve(prep.inverse()).data
    np.testing.assert_allclose(restored,np.eye(1,32,0)[0],atol=1e-12)


@pytest.mark.parametrize('ctrl_state',[0,2,7])
def test_sparse_mcx_simulation_matches_qiskit_with_permuted_wires(ctrl_state):
    from qiskit import QuantumCircuit
    from qiskit.circuit.library import MCXGate
    rng=np.random.default_rng(178)
    inner=QuantumCircuit(5)
    for i in range(5):
        inner.ry(rng.uniform(-3,3),i); inner.rz(rng.uniform(-3,3),i)
    inner.append(MCXGate(3,ctrl_state=ctrl_state),[4,0,2,1])
    inner.global_phase=.37
    outer=QuantumCircuit(6)
    outer.h(2)
    outer.append(inner.to_gate(),[3,5,0,4,1])
    outer.append(inner.inverse().to_gate(),[1,0,4,5,3])
    outer.global_phase=-.19
    np.testing.assert_allclose(circuit_statevector(outer).data,
                               Statevector.from_instruction(outer).data,atol=1e-12)


def test_sparse_simulation_matches_qiskit_for_full_amplified_weighted_circuit():
    from qfair import Event,event_preparation,grover_operator
    prep,reg=toy_preparation([(0,0,0),(1,1,1),(1,0,1)],[.1,.3,.6])
    b=event_preparation(prep,reg,Event(1,1,1))
    circuit=b.copy()
    circuit.compose(grover_operator(b).power(3),inplace=True)
    np.testing.assert_allclose(circuit_statevector(circuit).data,
                               Statevector.from_instruction(circuit).data,atol=1e-12)


def test_runner_records_rejected_seed_and_resume_preserves_archive(tmp_path,monkeypatch):
    import sys
    from experiments import run_validation
    from qfair.estimation import IQAEContractError
    config={**CONFIG,'examples':{'balanced':CONFIG['examples']['balanced']},
            'seeds':[0],'precisions':[.08]}
    source=tmp_path/'config.json';source.write_text(json.dumps(config))
    output=tmp_path/'results'
    argv=['run_validation','--config',str(source),'--output-dir',str(output)]
    monkeypatch.setattr(sys,'argv',argv)
    def reject(*args,**kwargs):
        raise IQAEContractError('Repeated IQAE power',{'event':'a0','powers':[0,0],
                                                     'rounds':[{'shots':16384,'ones':8192}]})
    monkeypatch.setattr(run_validation,'estimate_events',reject)
    run_validation.main()
    failure=json.loads((output/'failures.json').read_text())[0]
    assert failure['seed']==0 and failure['status']=='rejected'
    assert failure['diagnostics']['powers']==[0,0]
    summary=json.loads((output/'summary.json').read_text())[0]
    assert summary['planned_runs']==summary['rejected_runs']==1
    assert summary['runs']==0
    before={p.name:p.read_bytes() for p in output.iterdir()}
    source.write_text(json.dumps({**config,'seeds':[0,1]}))
    monkeypatch.setattr(sys,'argv',argv+['--resume'])
    with pytest.raises(ValueError,match='Cannot resume'):
        run_validation.main()
    assert {p.name:p.read_bytes() for p in output.iterdir()}==before
