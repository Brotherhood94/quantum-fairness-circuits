"""Mark positive predictions in group 0 and estimate their joint probability."""

from fractions import Fraction

from qfair import Event, estimate_events, event_marker, toy_preparation


def main():
    # Each record contains (group, true label, predicted label).
    records = [(0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 1)]
    preparation, registers = toy_preparation(records)
    event = Event(a=0, prediction=1)
    marker = event_marker(preparation.num_qubits, registers, event)
    print(f"{marker.name} marks A=0 and predicted label=1:")
    print(marker.draw(output="text", fold=-1))

    report = estimate_events(
        preparation, registers, [event],
        precision=0.04, failure_probability=0.05, seed=7, shots=16_384,
    )
    estimate = report["probabilities"][event.key]
    lower, upper = estimate.interval
    matching = sum(group == 0 and prediction == 1 for group, _, prediction in records)
    exact = Fraction(matching, len(records))
    print(f"Exact probability from the records: {exact}")
    print(f"IQAE estimate: {estimate.value:.5f}")
    print(f"95% confidence interval: [{lower:.5f}, {upper:.5f}]")


if __name__ == "__main__":
    main()
