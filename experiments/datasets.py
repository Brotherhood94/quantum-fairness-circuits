"""One deterministic input interpretation for validation and independent replay."""
import math
from numbers import Integral
from pathlib import Path

import numpy as np


def expand_records(rows, multiplicities):
    """Keep row order and give every occurrence its own consecutive index."""
    rows = np.asarray(rows)
    counts = list(multiplicities)
    if (rows.ndim != 2 or rows.shape[1] != 3 or not np.isin(rows, [0, 1]).all()
            or len(counts) != len(rows)
            or any(isinstance(c, bool) or not isinstance(c, Integral) or c < 0 for c in counts)
            or sum(counts) == 0):
        raise ValueError("Require binary triples and nonnegative integer multiplicities with positive total")
    return np.repeat(rows.astype(int), counts, axis=0)


def dataset(config, name):
    model = config.get('input_model', 'weighted_triples')
    if model == 'uniform_indexed_records':
        return expand_records(config['rows'], config['examples'][name]), None
    if model == 'weighted_triples':
        counts = np.asarray(config['examples'][name], dtype=float)
        return np.asarray(config['rows'], dtype=int), counts / counts.sum()
    raise ValueError(f'Unknown input model: {model}')


def dataset_manifest(config, name):
    rows, weights = dataset(config, name)
    n = math.ceil(math.log2(len(rows)))
    return {
        'input_model': config.get('input_model', 'weighted_triples'),
        'multiplicities': config['examples'][name],
        'record_count': len(rows), 'index_qubits': n,
        'attribute_qubits': {'a': n, 'y': n + 1, 'prediction': n + 2},
        'preparation_qubits': n + 3, 'iqae_qubits': n + 4,
        'records': [{'index': i, 'a': int(row[0]), 'y': int(row[1]),
                     'prediction': int(row[2])} for i, row in enumerate(rows)],
        'weights': None if weights is None else weights.tolist(),
        'group_record_counts': [int(sum(rows[:, 0] == a)) for a in (0, 1)],
    }


def add_io_arguments(parser):
    parser.add_argument('--config', type=Path, default=Path('experiments/config.json'))
    parser.add_argument('--output-dir', type=Path, default=Path('experiments/results'))


def validate_protocol(config):
    # These are fixed in the public estimator; fail rather than silently ignore them.
    if config['confidence_method'] != 'chernoff' or config['minimum_power_ratio'] != 2:
        raise ValueError('The estimator requires Chernoff intervals and growth ratio two')
    if len(set(config['seeds'])) != len(config['seeds']) or len(set(config['precisions'])) != len(config['precisions']):
        raise ValueError('Duplicate seeds or precisions would duplicate reports')
