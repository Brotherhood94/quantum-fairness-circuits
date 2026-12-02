from itertools import product
import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector, Operator
from qiskit import transpile

from qfair import Event, Registers, event_marker, event_preparation, grover_operator, toy_preparation, events_for, exact_events


@pytest.mark.parametrize("event", events_for())
def test_truth_table_both_objective_inputs_and_inverse(event):
    marker = event_marker(3, Registers(0, 1, 2), event)
    op = Operator(marker).data
    for a, y, h, b in product((0, 1), repeat=4):
        before = a + 2*y + 4*h + 8*b
        after = a + 2*y + 4*h + 8*(b ^ event.matches((a, y, h)))
        assert np.argmax(abs(op[:, before])) == after
        assert abs(op[after, before] - 1) < 1e-12
    np.testing.assert_allclose(op @ op, np.eye(16), atol=1e-12)


def test_non_power_of_two_weighted_preparation_and_inverse():
    rows = [(0,0,0),(0,1,1),(1,0,1),(1,1,0),(1,1,1)]
    weights = np.array([1,2,3,4,5]) / 15
    prep, registers = toy_preparation(rows, weights)
    state = Statevector.from_instruction(prep)
    for i, (a,y,h) in enumerate(rows):
        index = i | a<<3 | y<<4 | h<<5
        assert abs(state.data[index] - np.sqrt(weights[i])) < 1e-12
    unused = [j for j in range(64) if j & 7 >= 5]
    assert np.sum(abs(state.data[unused])**2) < 1e-20
    restored = state.evolve(prep.inverse())
    assert abs(restored.data[0] - 1) < 1e-12
    for event in events_for():
        p = exact_events(prep, registers, [event])[event.key].value
        assert p == pytest.approx(sum(w for row,w in zip(rows,weights) if event.matches(row)))


def test_permuted_mapping_and_untouched_workspace():
    # Nonstandard placement, a spare workspace qubit at position 1.
    prep = QuantumCircuit(5)
    prep.h(3); prep.cx(3, 0); prep.x(4)
    reg = Registers(3,4,0)
    event = Event(1,1,1)
    b = event_preparation(prep, reg, event)
    state = Statevector.from_instruction(b)
    assert state.probabilities([5])[1] == pytest.approx(.5)
    assert state.probabilities([1])[1] == pytest.approx(0)
    state = state.evolve(b.inverse())
    assert abs(state.data[0]) == pytest.approx(1)


@pytest.mark.parametrize("event", events_for())
def test_amplification_law_with_full_reflection(event):
    rows = list(product((0,1), repeat=3))
    weights = np.arange(1,9) / 36
    prep, reg = toy_preparation(rows, weights)
    b = event_preparation(prep, reg, event)
    q = grover_operator(b)
    state = Statevector.from_instruction(b)
    p = sum(w for row,w in zip(rows,weights) if event.matches(row))
    theta = np.arcsin(np.sqrt(p))
    for k in range(5):
        assert state.probabilities([b.num_qubits - 1])[1] == pytest.approx(np.sin((2*k+1)*theta)**2, abs=1e-11)
        state = state.evolve(q)


def test_bad_inputs_and_nonunitary_preparation():
    for rows,weights in [([],None), ([(0,1,2)],None), ([(0,1,1)],[-1]), ([(0,0,0)],[.9])]:
        with pytest.raises(ValueError): toy_preparation(rows, weights)
    with pytest.raises(ValueError): event_marker(3, Registers(0,0,2), Event(1))
    qc = QuantumCircuit(3); qc.initialize([1,0], 0)
    with pytest.raises(ValueError): event_preparation(qc, Registers(0,1,2), Event(1))


def test_single_row_and_event_deduplication():
    prep, reg = toy_preparation([(1,0,1)])
    assert prep.num_qubits == 3
    assert exact_events(prep,reg,[Event(1,0,1)])["a1_y0_h1"].value == pytest.approx(1)
    assert len(events_for()) == 12
    assert len(events_for(["eo_difference", "eop_difference"])) == 8


def test_small_positive_group_is_not_silently_made_absent():
    prep,reg=toy_preparation([(0,0,0),(1,1,1)],[1-1e-14,1e-14])
    p=exact_events(prep,reg,[Event(1)])["a1"].value
    assert p > 0
    assert p == pytest.approx(1e-14,rel=.01,abs=0)


@pytest.mark.parametrize("controls,expected_cx", [(1,1),(2,6),(3,14)])
def test_reported_marker_basis_costs(controls, expected_cx):
    event = {1:Event(1),2:Event(1,prediction=1),3:Event(1,1,1)}[controls]
    qc = transpile(event_marker(3, Registers(0,1,2),event), basis_gates=["u","cx"], optimization_level=0)
    assert qc.num_qubits == 4
    assert qc.count_ops()["cx"] == expected_cx
