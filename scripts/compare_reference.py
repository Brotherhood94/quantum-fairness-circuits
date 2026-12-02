"""Compare a fresh run of the paper's experiment with its archived results."""

import argparse
import json
import math
import sys
from itertools import product
from pathlib import Path


def read(directory, filename):
    with (directory / filename).open(encoding="utf-8") as source:
        return json.load(source)


def compare(reference, result, path):
    """Compare every field, allowing only floating-point roundoff."""
    if isinstance(reference, dict) and isinstance(result, dict):
        if reference.keys() != result.keys():
            raise ValueError(f"{path}: different keys {reference.keys() ^ result.keys()}")
        for key in reference:
            compare(reference[key], result[key], f"{path}.{key}")
    elif isinstance(reference, list) and isinstance(result, list):
        if len(reference) != len(result):
            raise ValueError(f"{path}: expected {len(reference)} entries, got {len(result)}")
        for i, (expected, actual) in enumerate(zip(reference, result)):
            compare(expected, actual, f"{path}[{i}]")
    elif type(reference) is float and type(result) in (float, int):
        if not math.isclose(reference, result, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError(f"{path}: expected {reference}, got {result}")
    elif type(reference) is not type(result) or reference != result:
        raise ValueError(f"{path}: expected {reference!r}, got {result!r}")


def indexed(rows, fields, expected_keys, path):
    records = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in records:
            raise ValueError(f"{path}: duplicate {key}")
        records[key] = row
    missing = expected_keys - records.keys()
    extra = records.keys() - expected_keys
    if missing or extra:
        raise ValueError(f"{path}: missing {sorted(missing)}, unexpected {sorted(extra)}")
    return records


def scientific_results(directory):
    manifest = read(directory, "manifest.json")
    provenance = {
        key: manifest.pop(key) for key in (
            "config_path", "python", "platform", "versions",
            "implementation_sha256", "execution_sha256",
        )
    }

    datasets = ("balanced", "unequal", "minority")
    precisions = (0.08, 0.04, 0.02)
    run_fields = ("example", "precision", "seed")
    grid = set(product(datasets, precisions, range(30)))
    raw = indexed(read(directory, "raw.json"), run_fields, grid, directory / "raw.json")
    for key, row in raw.items():
        if row.pop("execution_sha256") != provenance["execution_sha256"]:
            raise ValueError(f"{directory}/raw.json {key}: execution differs from manifest")

    groups = set(product(datasets, precisions))
    summary = indexed(read(directory, "summary.json"), run_fields[:2],
                      groups, directory / "summary.json")
    replays = indexed(read(directory, "replay-check.json"), run_fields,
                      set(product(datasets, precisions, [0])), directory / "replay-check.json")
    verification = read(directory, "verification.json")
    provenance["audit_script_sha256"] = verification.pop("audit_script_sha256")
    results = {
        "raw": raw, "summary": summary, "replay-check": replays,
        "verification": verification, "manifest": manifest,
    }
    for name in ("config", "datasets", "exact", "failures", "edge_cases", "circuit-checks"):
        results[name] = read(directory, f"{name}.json")
    return results, provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference-dir", type=Path, default=Path("results/reference"))
    parser.add_argument("--results-dir", type=Path, default=Path("runs/validation"))
    args = parser.parse_args()
    try:
        archived, original_environment = scientific_results(args.reference_dir)
        fresh, run_environment = scientific_results(args.results_dir)
        compare(archived, fresh, "results")
    except (OSError, KeyError, ValueError, TypeError) as error:
        sys.exit(f"Comparison failed: {error}")
    print("All 270 seeded reports and all 9 dataset/precision summaries match.")
    counts = fresh["verification"]
    print(f"Intervals containing the exact value: "
          f"{counts['event_intervals_covered']}/{counts['event_estimates']} event estimates, "
          f"{counts['metric_intervals_covered']}/{counts['metric_outputs_available']} metric estimates.")
    differences = [key for key, value in original_environment.items()
                   if value != run_environment[key]]
    print("Differences in execution metadata: " + (", ".join(differences) or "none"))


if __name__ == "__main__":
    main()
