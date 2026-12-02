from itertools import product
import numpy as np
import pytest
from fairlearn.metrics import demographic_parity_difference, demographic_parity_ratio, equalized_odds_difference
from qiskit import QuantumCircuit
from qiskit_algorithms import IterativeAmplitudeEstimation

from qfair import toy_preparation, events_for, exact_events, derive_metrics, estimate_events, Event
from qfair.estimation import Estimate, conditional, difference, symmetric_ratio, CircuitSampler


def test_exact_reference_and_fairlearn():
    rows = np.array(list(product((0,1), repeat=3)))
    weights = np.array([3,1,1,3,1,3,2,2]) / 16
    prep, reg = toy_preparation(rows,weights)
    metrics = derive_metrics(exact_events(prep,reg,events_for()))
    args = dict(y_true=rows[:,1],y_pred=rows[:,2],sensitive_features=rows[:,0],sample_weight=weights)
    assert metrics['dp_difference'].value == pytest.approx(demographic_parity_difference(**args))
    assert metrics['dp_ratio'].value == pytest.approx(demographic_parity_ratio(**args))
    assert metrics['eo_difference'].value == pytest.approx(equalized_odds_difference(**args))
    assert metrics['eop_difference'].value == pytest.approx(.25)


@pytest.mark.parametrize("rows,dp,eop,ratio", [
    ([(0,0,0),(0,1,1)], 'undefined','undefined','undefined'),
    ([(0,0,1),(1,1,1)],'ok','undefined','ok'),
    ([(0,0,0),(0,1,0),(1,0,0),(1,1,0)],'ok','ok','undefined'),
])
def test_undefined_rates(rows,dp,eop,ratio):
    prep,reg=toy_preparation(rows)
    metrics=derive_metrics(exact_events(prep,reg,events_for()))
    assert metrics['dp_difference'].status == dp
    assert metrics['eop_difference'].status == eop
    assert metrics['dp_ratio'].status == ratio
    if ratio == 'undefined' and dp == 'ok': assert metrics['dp_difference'].value == 0


def test_insufficient_precision_and_inconsistency():
    p=Estimate(.02,(0,.04)); q=Estimate(.04,(0,.08))
    assert conditional(p,q).status == 'insufficient_precision'
    assert symmetric_ratio(p,q).status == 'insufficient_precision'
    assert conditional(Estimate(.7,(.6,.8)),Estimate(.2,(.1,.3))).status == 'inconsistent_intervals'


def test_interval_and_analytic_bounds_randomized():
    rng=np.random.default_rng(2026)
    for _ in range(1000):
        q=rng.uniform(.1,1); p=rng.uniform(0,q); eta=.02
        ph=np.clip(p+rng.uniform(-eta,eta),0,1); qh=np.clip(q+rng.uniform(-eta,eta),0,1)
        out=conditional(Estimate(ph,(max(0,ph-eta),min(1,ph+eta))),Estimate(qh,(max(0,qh-eta),min(1,qh+eta))))
        assert out.interval[0]-1e-12 <= p/q <= out.interval[1]+1e-12
        assert abs(out.value-p/q) <= 2*eta/(q-eta)+1e-12
        x,y=rng.uniform(.1,.9,2); xh,yh=np.clip([x,y]+rng.uniform(-eta,eta,2),0,1)
        xx=Estimate(xh,(max(0,xh-eta),min(1,xh+eta)))
        yy=Estimate(yh,(max(0,yh-eta),min(1,yh+eta)))
        for value,output in [(abs(x-y),difference(xx,yy)),(min(x,y)/max(x,y),symmetric_ratio(xx,yy))]:
            assert output.interval[0]-1e-12 <= value <= output.interval[1]+1e-12
        assert abs(symmetric_ratio(xx,yy).value-min(x,y)/max(x,y)) <= 2*eta/(max(x,y)-eta)+1e-12


def test_finite_shot_iqae_reproducibility_and_resource_accounting():
    prep,reg=toy_preparation([(0,0,0),(0,1,1),(1,0,1),(1,1,1)])
    args=(prep,reg,events_for(['dp_difference']),.04,.05)
    cache={}
    first=estimate_events(*args,seed=7,cache=cache)
    second=estimate_events(*args,seed=7,cache=cache)
    assert first == second
    for event,estimate in first['probabilities'].items():
        assert estimate.interval[1]-estimate.interval[0] <= .08
        d=first['resources'][event]
        assert d['u_d_calls']+d['u_d_inverse_calls'] == d['marker_calls']
        assert d['marker_calls'] == sum(r['shots']*(2*r['k']+1) for r in d['rounds'])
        assert all(r['shots']==16384 for r in d['rounds'])


def test_sampler_draws_fresh_batches():
    qc=QuantumCircuit(1,1); qc.ry(.8,0); qc.measure(0,0)
    sampler=CircuitSampler(seed=9,shots=1000)
    sampler.run([qc]).result(); sampler.run([qc]).result()
    assert sampler.records[0]['ones'] != sampler.records[1]['ones']


def test_v2_sampler_register_counts_and_shot_precedence():
    from qiskit import ClassicalRegister, QuantumRegister
    from qiskit.primitives import BaseSamplerV2
    circuit = QuantumCircuit(QuantumRegister(1), ClassicalRegister(1, "objective"))
    circuit.x(0); circuit.measure(0, 0)
    sampler = CircuitSampler(seed=5, shots=11)
    assert isinstance(sampler, BaseSamplerV2)
    results = sampler.run([circuit, (circuit, None, 7)], shots=13).result()
    for result, shots in zip(results, [13, 7]):
        assert result.data.objective.get_counts() == {"1": shots}
        assert result.data.objective.num_shots == result.metadata['shots'] == shots
    assert sampler.run([circuit]).result()[0].metadata['shots'] == 11


def test_v2_sampler_rejects_parameter_sweeps():
    from qiskit.circuit import Parameter
    circuit = QuantumCircuit(1, 1)
    circuit.ry(Parameter('theta'), 0); circuit.measure(0, 0)
    with pytest.raises(ValueError, match='Only bound circuits'):
        CircuitSampler(seed=5).run([(circuit, [[.2], [.4]])])


def test_v2_sampler_rejects_multiple_objectives():
    circuit = QuantumCircuit(2, 2); circuit.measure([0, 1], [0, 1])
    with pytest.raises(ValueError, match='Exactly one objective'):
        CircuitSampler(seed=5).run([circuit]).result()


def test_sampler_cache_respects_measured_qubit():
    cache={}
    sampler=CircuitSampler(seed=9,shots=100,cache=cache)
    for qubit,expected in [(0,100),(1,0)]:
        qc=QuantumCircuit(2,1);qc.x(0);qc.measure(qubit,0)
        sampler.run([qc]).result()
        assert sampler.records[-1]['ones'] == expected


def test_repeated_power_guard(monkeypatch):
    original=IterativeAmplitudeEstimation.estimate
    def forced_repeat(self,problem):
        r=original(self,problem); r.powers=[0,0,0]; return r
    monkeypatch.setattr(IterativeAmplitudeEstimation,'estimate',forced_repeat)
    prep,reg=toy_preparation([(0,0,0),(1,1,1)])
    with pytest.raises(RuntimeError,match='Repeated IQAE power'):
        estimate_events(prep,reg,[Event(1)],.08,.05)


def test_report_serialization_roundtrips_json():
    import json
    from qfair.estimation import serializable
    result=serializable({'available':Estimate(.5,(.4,.6)), 'absent':Estimate(None,None,'undefined')})
    assert result==json.loads(json.dumps(result,allow_nan=False))


def test_sampler_cache_reuses_named_equivalent_circuits():
    from qfair import event_preparation,grover_operator
    from qiskit_algorithms import EstimationProblem
    prep,reg=toy_preparation([(0,0,0),(0,1,1),(1,0,1),(1,1,1)])
    sampler=CircuitSampler(4,shots=100)
    for _ in range(2):
        b=event_preparation(prep,reg,Event(0,1,1))
        problem=EstimationProblem(state_preparation=b,grover_operator=grover_operator(b),objective_qubits=[b.num_qubits-1])
        qc=IterativeAmplitudeEstimation(.02,.05,sampler=sampler).construct_circuit(problem,4,measurement=True)
        sampler.run([qc]).result()
    assert len(sampler.cache)==1
