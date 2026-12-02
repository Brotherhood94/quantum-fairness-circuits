"""IQAE probability estimates and conservative classical interval propagation."""
from dataclasses import asdict, dataclass
import math

import numpy as np
from qiskit.primitives import BaseSamplerV2, BitArray, DataBin, PrimitiveResult, SamplerPubResult
from qiskit.primitives.containers.sampler_pub import SamplerPub
from qiskit.primitives.primitive_job import PrimitiveJob
from qiskit.quantum_info import Statevector
from qiskit_algorithms import EstimationProblem, IterativeAmplitudeEstimation
import hashlib

from .circuits import Event, event_marker, event_preparation, grover_operator
from .simulation import circuit_statevector


@dataclass
class Estimate:
    value: float | None
    interval: tuple[float, float] | None
    status: str = "ok"


class IQAEContractError(RuntimeError):
    """A rejected estimate, with the measured batches preserved for inspection."""
    def __init__(self, message, diagnostics):
        super().__init__(message)
        self.diagnostics = diagnostics


def _circuit_digest(circuit):
    """Hash actual gates and wires, ignoring generated subcircuit names."""
    memo = {}

    def operation_digest(operation):
        identity = id(operation)
        if identity in memo:
            return memo[identity]
        base_class = operation.base_class
        standard = base_class.__module__.startswith("qiskit.circuit.library.standard_gates.")
        state_preparation = base_class.__name__ == "StatePreparation" and base_class.__module__.startswith("qiskit.")
        # Native gates have complete public semantics in their class, parameters,
        # control state, width and name. Avoid expanding their elementary-gate trees.
        definition = None if standard or state_preparation else operation.definition
        if definition is not None:
            data = ("defined", digest(definition))
        else:
            data = (type(operation).__module__, type(operation).__qualname__, operation.name,
                    operation.num_qubits, getattr(operation, "ctrl_state", None), repr(operation.params))
        result = hashlib.sha256(repr(data).encode()).hexdigest()
        # Keep references alive to prevent Python object-ID reuse within a call.
        memo[identity] = result
        objects.append(operation)
        return result

    def digest(qc):
        data = (qc.num_qubits, float(qc.global_phase), tuple(
            (operation_digest(item.operation), tuple(qc.find_bit(q).index for q in item.qubits))
            for item in qc.data))
        return hashlib.sha256(repr(data).encode()).hexdigest()

    objects = []
    return digest(circuit)


class CircuitSampler(BaseSamplerV2):
    """Finite-shot ideal circuit simulation, with cached objective probabilities.

    Only measured, bound, single-objective circuits are supported. Every call draws
    fresh binomial shots from a persistent RNG. Cached probabilities never enter
    the estimator result. Keys include gates, definitions, global phases,
    wire placement and measured qubit; generated circuit names are irrelevant.
    """
    def __init__(self, seed, shots=16384, cache=None):
        super().__init__()
        if not isinstance(shots, int) or shots < 1:
            raise ValueError("shots must be a positive integer")
        self.shots = shots
        self.rng = np.random.default_rng(seed)
        self.cache = {} if cache is None else cache
        self.records = []

    def run(self, pubs, *, shots=None):
        pubs = [SamplerPub.coerce(pub, self.shots if shots is None else shots) for pub in pubs]
        if any(pub.circuit.num_parameters or pub.shape for pub in pubs):
            raise ValueError("Only bound circuits without parameter sweeps are supported")
        job = PrimitiveJob(self._sample, pubs)
        job._submit()
        return job

    def _sample(self, pubs):
        results = []
        for pub in pubs:
            circuit, shots = pub.circuit, pub.shots
            measurements = [item for item in circuit.data if item.operation.name == "measure"]
            if len(measurements) != 1 or circuit.num_clbits != 1 or len(circuit.cregs) != 1:
                raise ValueError("Exactly one objective measurement required")
            q = circuit.find_bit(measurements[0].qubits[0]).index
            clean = circuit.remove_final_measurements(inplace=False)
            key = (q, _circuit_digest(clean))
            if key not in self.cache:
                self.cache[key] = float(circuit_statevector(clean).probabilities([q])[1])
            p = float(np.clip(self.cache[key], 0, 1))
            ones = int(self.rng.binomial(shots, p))
            # IQAE consumes counts, not shot order. Preserve the binomial sampling
            # protocol while returning the V2 register-keyed bit-array container.
            bits = BitArray.from_counts({"0": shots - ones, "1": ones}, num_bits=1)
            results.append(SamplerPubResult(
                DataBin(**{circuit.cregs[0].name: bits}),
                metadata={"shots": shots, "circuit_metadata": circuit.metadata},
            ))
            self.records.append({"shots": shots, "ones": ones})
        return PrimitiveResult(results, metadata={"version": 2})


def exact_events(preparation, registers, events):
    """Exact statevector check, never substituted for finite-shot IQAE."""
    result = {}
    for event in sorted(set(events), key=lambda e: e.key):
        b = event_preparation(preparation, registers, event)
        p = float(Statevector.from_instruction(b).probabilities([b.num_qubits - 1])[1])
        # Bound roundoff at one, but never erase a small positive event mass.
        p = float(np.clip(p, 0, 1))
        result[event.key] = Estimate(p, (p, p))
    return result


def estimate_events(preparation, registers, events, precision, failure_probability, *, seed=0, shots=16384, cache=None):
    """Joint confidence budget across distinct events; all resource counts include shots.

    Uses the established Qiskit IQAE implementation with Chernoff intervals.
    Rejects repeated powers, avoiding version 0.4.0's repeated-batch Chernoff
    aggregation path. Increase shots if this diagnostic is triggered. No modified
    IQAE algorithm is substituted. Precision is a probability half-width.
    """
    events = sorted(set(events), key=lambda e: e.key)
    if not events or not 0 < precision <= 0.25 or not 0 < failure_probability < 1:
        raise ValueError("Require events, precision in (0,.25], and failure probability in (0,1)")
    sampler = CircuitSampler(seed, shots, cache)
    probabilities, diagnostics = {}, {}
    for event in events:
        b = event_preparation(preparation, registers, event)
        problem = EstimationProblem(state_preparation=b, grover_operator=grover_operator(b), objective_qubits=[b.num_qubits - 1])
        algorithm = IterativeAmplitudeEstimation(precision, failure_probability / len(events), confint_method="chernoff", min_ratio=2, sampler=sampler)
        before = len(sampler.records)
        result = algorithm.estimate(problem)
        powers = [int(k) for k in result.powers[1:]]
        rounds = sampler.records[before:]
        rejection = {'event': event.key, 'powers': powers, 'rounds': rounds,
                     'completed_events': serializable(diagnostics)}
        if len(powers) != len(set(powers)):
            raise IQAEContractError("Repeated IQAE power: increase shots; no certified estimate returned", rejection)
        max_rounds = int(np.log(np.pi / (4 * precision)) / np.log(2)) + 1
        low, high = result.confidence_interval
        if len(powers) > max_rounds or not 0 <= low <= high <= 1 or high-low > 2*precision+1e-12:
            raise IQAEContractError("IQAE confidence contract failed; no certified estimate returned", rejection)
        assert len(rounds) == len(powers)
        for record, k in zip(rounds, powers):
            record["k"] = k
        s = sum(r["shots"] for r in rounds)
        q = sum(r["shots"] * r["k"] for r in rounds)
        assert q == result.num_oracle_queries
        probabilities[event.key] = Estimate(float(result.estimation), tuple(float(x) for x in result.confidence_interval))
        diagnostics[event.key] = {
            "alpha": failure_probability / len(events), "rounds": rounds,
            "shots": s, "grover_calls": q, "u_d_calls": s + q,
            "u_d_inverse_calls": q, "marker_calls": s + 2 * q,
            "reflection_s0_calls": q, "reflection_z_calls": q,
            "max_k": max(powers), "qubits": b.num_qubits,
            "objective_ancillas": 1, "marker_workspace": 0,
            "marker_logical_gates": dict(event_marker(preparation.num_qubits, registers, event).count_ops()),
            "supplied_preparation_operations": dict(preparation.count_ops()),
        }
    return {"probabilities": probabilities, "metrics": derive_metrics(probabilities), "resources": diagnostics,
            "precision": precision, "failure_probability": failure_probability, "seed": seed}


def conditional(numerator: Estimate, denominator: Estimate):
    p, q = numerator, denominator
    if q.interval[1] == 0:
        return Estimate(None, None, "undefined")
    if q.interval[0] <= 0:
        return Estimate(None, None, "insufficient_precision")
    if p.interval[0] > q.interval[1]:
        return Estimate(None, None, "inconsistent_intervals")
    low, high = p.interval[0] / q.interval[1], min(1.0, p.interval[1] / q.interval[0])
    if low > high:
        return Estimate(None, None, "inconsistent_intervals")
    return Estimate(float(np.clip(p.value / q.value, 0, 1)), (low, high))


def _invalid(*values):
    for status in ("undefined", "inconsistent_intervals", "insufficient_precision"):
        if any(v.status == status for v in values):
            return Estimate(None, None, status)
    return None


def difference(x: Estimate, y: Estimate):
    invalid = _invalid(x, y)
    if invalid: return invalid
    lx, ux = x.interval; ly, uy = y.interval
    return Estimate(abs(x.value - y.value), (max(0.0, lx - uy, ly - ux), max(abs(lx - uy), abs(ux - ly))))


def symmetric_ratio(x: Estimate, y: Estimate):
    invalid = _invalid(x, y)
    if invalid: return invalid
    lx, ux = x.interval; ly, uy = y.interval
    if max(ux, uy) == 0:
        return Estimate(None, None, "undefined")
    if max(lx, ly) <= 0:
        return Estimate(None, None, "insufficient_precision")
    low = min(lx, ly) / max(ux, uy)
    high = min(1.0, min(ux, uy) / max(lx, ly))
    return Estimate(min(x.value, y.value) / max(x.value, y.value), (low, high))


def derive_metrics(probabilities):
    """Construct only metrics whose complete joint-event set was supplied."""
    rates, metrics = {}, {}
    for name, y in (("s", None), ("t", 1), ("f", 0)):
        for a in (0, 1):
            p, q = Event(a, y, 1).key, Event(a, y).key
            if p in probabilities and q in probabilities:
                rates[f"{name}{a}"] = conditional(probabilities[p], probabilities[q])
    if {"s0", "s1"} <= rates.keys():
        metrics["dp_difference"] = difference(rates["s0"], rates["s1"])
        metrics["dp_ratio"] = symmetric_ratio(rates["s0"], rates["s1"])
    if {"t0", "t1"} <= rates.keys():
        metrics["eop_difference"] = difference(rates["t0"], rates["t1"])
    if {"t0", "t1", "f0", "f1"} <= rates.keys():
        t, f = metrics["eop_difference"], difference(rates["f0"], rates["f1"])
        metrics["eo_difference"] = _invalid(t, f) or Estimate(max(t.value, f.value), (max(t.interval[0], f.interval[0]), max(t.interval[1], f.interval[1])))
    return {**rates, **metrics}


def serializable(result):
    """Strict JSON: undefined values are null, never NaN or fabricated zero."""
    if isinstance(result, Estimate): return serializable(asdict(result))
    if isinstance(result, dict): return {k: serializable(v) for k, v in result.items()}
    if isinstance(result, (tuple, list)): return [serializable(v) for v in result]
    return result
