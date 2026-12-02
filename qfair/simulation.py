"""Gate-by-gate statevector simulation with sparse multi-controlled X updates.

Qiskit's general MCX decomposition is costly for the larger indexed fixtures.
Apply its exact computational-basis permutation directly; use Qiskit evolution
for the other elementary gates. Composite instructions are traversed, including
their global phases. No event probability or amplification formula is used.
"""
import numpy as np
from qiskit.circuit.library import MCXGate
from qiskit.quantum_info import Statevector


def circuit_statevector(circuit):
    state = Statevector.from_int(0, 2**circuit.num_qubits)
    indices = np.arange(len(state.data))

    def evolve(qc, wires):
        nonlocal state
        if qc.global_phase:
            state = Statevector(state.data * np.exp(1j * float(qc.global_phase)))
        for item in qc.data:
            if item.clbits:
                raise ValueError('Statevector simulation requires a circuit without classical operands')
            operation = item.operation
            placed = [wires[qc.find_bit(q).index] for q in item.qubits]
            if isinstance(operation, MCXGate):
                controls, target = placed[:-1], placed[-1]
                mask = sum(1 << q for q in controls)
                required = sum(((operation.ctrl_state >> j) & 1) << q for j,q in enumerate(controls))
                low = indices[((indices & mask) == required) & ((indices & (1 << target)) == 0)]
                high = low | (1 << target)
                data = state.data
                saved = data[low].copy()
                data[low] = data[high]
                data[high] = saved
            elif (not operation.base_class.__module__.startswith('qiskit.circuit.library.standard_gates.')
                  and operation.definition is not None):
                evolve(operation.definition, placed)
            else:
                state = state.evolve(operation, placed)

    evolve(circuit, list(range(circuit.num_qubits)))
    return state
