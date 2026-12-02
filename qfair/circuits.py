"""Reusable gates. All integer qubit indices follow Qiskit's little-endian convention."""
from dataclasses import dataclass
import math
from numbers import Integral

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit.library import MCXGate, StatePreparation


@dataclass(frozen=True)
class Registers:
    a: int
    y: int
    prediction: int

    def validate(self, n: int):
        bits = (self.a, self.y, self.prediction)
        if len(set(bits)) != 3 or any(not isinstance(i, Integral) or not 0 <= i < n for i in bits):
            raise ValueError("A, Y and prediction must be distinct valid preparation-qubit indices")


@dataclass(frozen=True)
class Event:
    a: int
    y: int | None = None
    prediction: int | None = None

    def __post_init__(self):
        if self.a not in (0, 1) or self.y not in (None, 0, 1) or self.prediction not in (None, 0, 1):
            raise ValueError("Event literals must be binary; only Y and prediction may be omitted")

    @property
    def key(self):
        return "_".join(f"{name}{value}" for name, value in (("a", self.a), ("y", self.y), ("h", self.prediction)) if value is not None)

    def literals(self, registers):
        return [(q, bit) for q, bit in ((registers.a, self.a), (registers.y, self.y), (registers.prediction, self.prediction)) if bit is not None]

    def matches(self, row):
        return row[0] == self.a and (self.y is None or row[1] == self.y) and (self.prediction is None or row[2] == self.prediction)


def events_for(metrics=("dp_difference", "dp_ratio", "eop_difference", "eo_difference")):
    """Direct joint events, with exact deduplication across all requested metrics."""
    allowed = {"dp_difference", "dp_ratio", "eop_difference", "eo_difference"}
    if not set(metrics) <= allowed:
        raise ValueError("Unknown metric")
    events = set()
    if set(metrics) & {"dp_difference", "dp_ratio"}:
        events.update(Event(a, prediction=h) for a in (0, 1) for h in (None, 1))
    if set(metrics) & {"eop_difference", "eo_difference"}:
        events.update(Event(a, y, h) for a in (0, 1) for y in ((0, 1) if "eo_difference" in metrics else (1,)) for h in (None, 1))
    return sorted(events, key=lambda e: e.key)


def event_marker(n_data: int, registers: Registers, event: Event):
    """Append objective qubit b at n_data; implement b XOR conjunction, no workspace."""
    registers.validate(n_data)
    qc = QuantumCircuit(n_data + 1, name=f"O_{event.key}")
    literals = event.literals(registers)
    negative = [q for q, value in literals if value == 0]
    for q in negative:
        qc.x(q)
    controls = [q for q, _ in literals]
    if len(controls) == 1:
        qc.cx(controls[0], n_data)
    elif len(controls) == 2:
        qc.ccx(*controls, n_data)
    else:
        qc.append(MCXGate(len(controls)), [*controls, n_data])
    for q in reversed(negative):
        qc.x(q)
    return qc


def validate_preparation(preparation):
    if preparation.num_clbits or preparation.num_parameters:
        raise ValueError("Preparation must be bound and have no classical bits")
    # to_gate rejects reset, initialize, measurement and other nonunitary instructions.
    try:
        preparation.to_gate().inverse()
    except Exception as exc:
        raise ValueError("Preparation must be a unitary circuit with an inverse") from exc


def event_preparation(preparation, registers, event):
    validate_preparation(preparation)
    registers.validate(preparation.num_qubits)
    n = preparation.num_qubits
    qc = QuantumCircuit(n + 1, name=f"B_{event.key}")
    qc.compose(preparation, range(n), inplace=True)
    qc.compose(event_marker(n, registers, event), inplace=True)
    return qc


def grover_operator(prepared_event):
    """Q=-B S0 B† Z_b, with S0=I-2|0><0| on ALL data and objective qubits."""
    n = prepared_event.num_qubits
    qc = QuantumCircuit(n, name="Q")
    qc.z(n - 1)
    qc.compose(prepared_event.inverse(), inplace=True)
    qc.x(range(n))
    qc.h(n - 1)
    qc.append(MCXGate(n - 1), range(n))
    qc.h(n - 1)
    qc.x(range(n))
    qc.compose(prepared_event, inplace=True)
    qc.global_phase += np.pi
    return qc


def toy_preparation(rows, weights=None):
    """Simulation fixture ONLY: load classical rows into an explicit index/data state.

    This linear-size lookup construction is not a data-loading speedup assumption.
    Index is little-endian at [0,n); A,Y,prediction at n,n+1,n+2.
    Zero amplitude is assigned to unused index states, including non-power-of-two N.
    """
    rows = np.asarray(rows)
    if rows.ndim != 2 or rows.shape[1] != 3 or len(rows) == 0 or not np.isin(rows, [0, 1]).all():
        raise ValueError("rows must be a nonempty N by 3 binary array in A,Y,prediction order")
    weights = np.full(len(rows), 1 / len(rows)) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != (len(rows),) or not np.isfinite(weights).all() or np.any(weights < 0) or not np.isclose(weights.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("weights must be nonnegative, finite and sum to one")
    n = math.ceil(math.log2(len(rows)))
    qc = QuantumCircuit(n + 3, name="U_D")
    if n:
        if len(rows) == 2**n and np.all(weights == 1 / len(rows)):
            qc.h(range(n))
        else:
            amplitudes = np.zeros(2**n)
            amplitudes[:len(rows)] = np.sqrt(weights)
            qc.append(StatePreparation(amplitudes), range(n))
    for i, row in enumerate(rows):
        if not np.any(row):
            continue
        negative = [q for q in range(n) if not (i >> q) & 1]
        for q in negative:
            qc.x(q)
        for j, bit in enumerate(row):
            if bit:
                if n:
                    qc.append(MCXGate(n), [*range(n), n + j])
                else:
                    qc.x(j)
        for q in reversed(negative):
            qc.x(q)
    return qc, Registers(n, n + 1, n + 2)

