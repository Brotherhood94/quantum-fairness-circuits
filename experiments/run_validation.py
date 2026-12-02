"""Run from repository root: python -m experiments.run_validation."""
from pathlib import Path
import importlib.metadata
import json
import platform
import csv
import hashlib
import argparse
import numpy as np
from fairlearn.metrics import demographic_parity_difference, demographic_parity_ratio, equalized_odds_difference, true_positive_rate

from qfair import toy_preparation, events_for, exact_events, derive_metrics, estimate_events
from qfair.estimation import Estimate, serializable
from experiments.datasets import add_io_arguments, dataset, dataset_manifest, validate_protocol


def execution_provenance():
    """Bind checkpoints to the actual implementation and numerical environment."""
    files = [*sorted(Path('qfair').glob('*.py')), *sorted(Path('experiments').glob('*.py')),
             Path('scripts/check_reproducibility.py'), Path('scripts/check_uniform_records.py'),
             Path('requirements.lock')]
    provenance = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'versions': {k: importlib.metadata.version(k) for k in
                     ['qiskit', 'qiskit-algorithms', 'numpy', 'scipy', 'fairlearn', 'matplotlib']},
        'implementation_sha256': {str(p.relative_to(Path.cwd()) if p.is_absolute() else p):
                                  hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
    }
    digest = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    return provenance, digest


def main():
    parser=argparse.ArgumentParser()
    add_io_arguments(parser)
    parser.add_argument('--resume',action='store_true',help='Resume only raw reports with this exact configuration hash')
    args_cli=parser.parse_args()
    config_path=args_cli.config
    config=json.loads(config_path.read_text())
    validate_protocol(config)
    config_hash=hashlib.sha256(config_path.read_bytes()).hexdigest()
    provenance, execution_hash = execution_provenance()
    out=args_cli.output_dir; out.mkdir(parents=True,exist_ok=True)
    events=events_for()
    exact, summaries, raw = {}, [], []
    previous={}; failures=[]
    datasets={name:dataset_manifest(config,name) for name in config['examples']}
    if args_cli.resume and (out/'failures.json').exists():
        failures=json.loads((out/'failures.json').read_text())
        if any(r.get('config_sha256') != config_hash or r.get('execution_sha256') != execution_hash for r in failures):
            raise ValueError('Cannot resume failures from another configuration, implementation, or environment')
    rejected={(r['example'],r['precision'],r['seed']) for r in failures}
    if args_cli.resume and (out/'raw.json').exists():
        for r in json.loads((out/'raw.json').read_text()):
            if r.get('config_sha256') != config_hash or r.get('execution_sha256') != execution_hash:
                raise ValueError('Cannot resume results from another or unrecorded configuration, implementation, or environment')
            # Restore value objects for the same summarization path as fresh runs.
            for field in ['probabilities','metrics']:
                r[field]={k:Estimate(v['value'],tuple(v['interval']) if v['interval'] is not None else None,v['status']) for k,v in r[field].items()}
            previous[(r['example'],r['precision'],r['seed'])]=r
    # Validate all checkpoints before writing anything into an existing archive.
    (out/'datasets.json').write_text(json.dumps(datasets,indent=2)+'\n')
    (out/'config.json').write_bytes(config_path.read_bytes())
    datasets_hash=hashlib.sha256((out/'datasets.json').read_bytes()).hexdigest()
    metrics=['dp_difference','dp_ratio','eop_difference','eo_difference']
    for name,counts in config['examples'].items():
        rows,weights=dataset(config,name)
        prep,reg=toy_preparation(rows,weights)
        masses=np.full(len(rows),1/len(rows)) if weights is None else weights
        classical={e.key:Estimate(float(sum(e.matches(row) for row in rows)/len(rows)
                        if weights is None else sum(w for row,w in zip(rows,masses) if e.matches(row))),(0,0)) for e in events}
        for p in classical.values(): p.interval=(p.value,p.value)
        reference=derive_metrics(classical)
        statevector=exact_events(prep,reg,events)
        max_residual=max(abs(classical[k].value-statevector[k].value) for k in classical)
        assert max_residual < 1e-11
        args=dict(y_true=rows[:,1],y_pred=rows[:,2],sensitive_features=rows[:,0])
        if weights is not None: args['sample_weight']=weights
        fairlearn={
            'dp_difference':float(demographic_parity_difference(**args)),
            'dp_ratio':float(demographic_parity_ratio(**args)),
            'eo_difference':float(equalized_odds_difference(**args)),
        }
        tprs=[float(true_positive_rate(rows[rows[:,0]==a,1],rows[rows[:,0]==a,2],
                    **({} if weights is None else {'sample_weight':weights[rows[:,0]==a]}))) for a in (0,1)]
        fairlearn['eop_difference']=abs(tprs[0]-tprs[1])
        for metric,value in fairlearn.items(): assert abs(value-reference[metric].value)<1e-12
        exact[name]={'probabilities':serializable(classical),'metrics':serializable(reference),
                     'fairlearn':fairlearn,'fairlearn_group_tprs':tprs,
                     'fairlearn_uses_sample_weights':weights is not None,'max_statevector_residual':max_residual}
        cache={}
        for eta in config['precisions']:
            runs=[]
            for seed in config['seeds']:
                if (name,eta,seed) in rejected: continue
                result=previous.get((name,eta,seed))
                if result is None:
                    try:
                        result=estimate_events(prep,reg,events,eta,config['failure_probability'],seed=seed,shots=config['shots_per_round'],cache=cache)
                    except RuntimeError as exc:
                        failures.append({'example':name,'precision':eta,'seed':seed,
                            'status':'rejected','error_type':type(exc).__name__,'error':str(exc),
                            'diagnostics':getattr(exc,'diagnostics',None),
                            'config_sha256':config_hash,'execution_sha256':execution_hash})
                        (out/'failures.json').write_text(json.dumps(failures,indent=2,allow_nan=False)+'\n')
                        print(f'{name} epsilon={eta} seed={seed}: REJECTED: {exc}',flush=True)
                        continue
                result['example']=name
                result['config_sha256']=config_hash
                result['execution_sha256']=execution_hash
                result['all_probabilities_covered']=all(v.interval[0] <= classical[k].value <= v.interval[1] for k,v in result['probabilities'].items())
                runs.append(result); raw.append(serializable(result))
                (out/'raw.json').write_text(json.dumps(raw,indent=2,allow_nan=False)+'\n')
            def mean(values): return float(np.mean(values)) if values else None
            errors=[abs(v.value-classical[k].value) for r in runs for k,v in r['probabilities'].items()]
            covered=sum(v.interval[0]<=classical[k].value<=v.interval[1] for r in runs for k,v in r['probabilities'].items())
            summary={'example':name,'precision':eta,'planned_runs':len(config['seeds']),'runs':len(runs),
                'rejected_runs':len(config['seeds'])-len(runs),'iqae_qubits':prep.num_qubits+1,
                'joint_probability_covered':sum(r['all_probabilities_covered'] for r in runs),
                'joint_probability_coverage':mean([r['all_probabilities_covered'] for r in runs]),
                'event_estimates':len(errors),'event_probability_covered':covered,
                'probability_mae':mean(errors),'probability_max_error':max(errors,default=None),
                'probability_mean_width':mean([v.interval[1]-v.interval[0] for r in runs for v in r['probabilities'].values()]),
                'median_probability_max_error':float(np.median([max(abs(v.value-classical[k].value) for k,v in r['probabilities'].items()) for r in runs])) if runs else None,
                'mean_preparation_calls':mean([sum(d['u_d_calls']+d['u_d_inverse_calls'] for d in r['resources'].values()) for r in runs]),
                'mean_shots':mean([sum(d['shots'] for d in r['resources'].values()) for r in runs]),
                'mean_grover_calls':mean([sum(d['grover_calls'] for d in r['resources'].values()) for r in runs]),
                'max_k':max((d['max_k'] for r in runs for d in r['resources'].values()),default=None)}
            for metric in metrics:
                valid=[r['metrics'][metric] for r in runs if r['metrics'][metric].status=='ok']
                truth=reference[metric].value
                summary[metric+'_certified']=len(valid)
                for status in ['undefined','insufficient_precision','inconsistent_intervals']:
                    summary[metric+'_'+status]=sum(r['metrics'][metric].status==status for r in runs)
                summary[metric+'_mae']=float(np.mean([abs(v.value-truth) for v in valid])) if valid else None
                summary[metric+'_max_error']=float(max(abs(v.value-truth) for v in valid)) if valid else None
                summary[metric+'_mean_width']=float(np.mean([v.interval[1]-v.interval[0] for v in valid])) if valid else None
                summary[metric+'_covered']=sum(v.interval[0]-1e-12<=truth<=v.interval[1]+1e-12 for v in valid)
            summaries.append(summary)
            print(f'{name} epsilon={eta}: {len(runs)} accepted, {summary["rejected_runs"]} rejected, EO certified={summary["eo_difference_certified"]}, calls={summary["mean_preparation_calls"]}',flush=True)
            (out/'raw.json').write_text(json.dumps(raw,indent=2,allow_nan=False)+'\n')
    (out/'exact.json').write_text(json.dumps(exact,indent=2,allow_nan=False)+'\n')
    (out/'summary.json').write_text(json.dumps(summaries,indent=2,allow_nan=False)+'\n')
    with (out/'summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(summaries[0]));writer.writeheader();writer.writerows(summaries)
    (out/'failures.json').write_text(json.dumps(failures,indent=2,allow_nan=False)+'\n')
    manifest={'config_path':str(config_path),'config_sha256':config_hash, 'execution_sha256':execution_hash,
              'datasets_sha256':datasets_hash, **provenance,
              'planned_reports':len(config['examples'])*len(config['precisions'])*len(config['seeds']),
              'rejected_reports':len(failures),'runs':len(raw),'event_estimates':len(raw)*len(events),
              'confidence':'joint across 12 events within each run; not a familywise guarantee over all runs'}
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


if __name__=='__main__': main()
