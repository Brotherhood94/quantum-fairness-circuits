"""Check the complete saved experiment grid, coverage, resources and fingerprints."""
import argparse
import hashlib
import json
from itertools import product
from pathlib import Path

from experiments.datasets import add_io_arguments, dataset, dataset_manifest
from experiments.run_validation import execution_provenance
from qfair import events_for


def main():
    parser=argparse.ArgumentParser()
    add_io_arguments(parser)
    cli=parser.parse_args()
    read=lambda name:json.loads((cli.output_dir/name).read_text())
    config=json.loads(cli.config.read_text())
    assert config['input_model']=='uniform_indexed_records'
    assert config['precisions']==[.08,.04,.02] and config['seeds']==list(range(30))
    assert config['shots_per_round']==16384 and config['failure_probability']==.05
    assert config['minimum_power_ratio']==2 and config['confidence_method']=='chernoff'
    manifest=read('manifest.json');raw=read('raw.json');summary=read('summary.json')
    assert manifest['config_sha256']==hashlib.sha256(cli.config.read_bytes()).hexdigest()
    assert manifest['execution_sha256']==execution_provenance()[1]
    assert manifest['datasets_sha256']==hashlib.sha256((cli.output_dir/'datasets.json').read_bytes()).hexdigest()
    datasets=read('datasets.json');checks=read('circuit-checks.json');exact=read('exact.json')
    events=events_for();metrics=['dp_difference','dp_ratio','eop_difference','eo_difference']
    expected=set(product(config['examples'],config['precisions'],config['seeds']))
    keys=[(r['example'],r['precision'],r['seed']) for r in raw]
    failures=read('failures.json')
    rejected=[(r['example'],r['precision'],r['seed']) for r in failures]
    assert len(keys)==len(set(keys)) and len(rejected)==len(set(rejected))
    assert not set(keys)&set(rejected) and set(keys)|set(rejected)==expected
    assert manifest['runs']==len(raw) and manifest['rejected_reports']==len(failures)
    event_covered=joint_covered=metric_available=metric_covered=0
    total_shots=total_calls=max_k=0
    for name,records,qubits in [('balanced',8,7),('unequal',16,8),('minority',64,10)]:
        rows,weights=dataset(config,name)
        assert weights is None and len(rows)==records
        assert datasets[name]==dataset_manifest(config,name) and datasets[name]['iqae_qubits']==qubits
        for event in events:
            truth=sum(event.matches(row) for row in rows)/len(rows)
            assert exact[name]['probabilities'][event.key]['value']==truth
    for report in raw:
        name=report['example'];covered=[]
        assert report['config_sha256']==manifest['config_sha256']
        assert report['execution_sha256']==manifest['execution_sha256']
        assert set(report['probabilities'])=={e.key for e in events}
        for event in events:
            key=event.key;value=report['probabilities'][key];resource=report['resources'][key]
            truth=exact[name]['probabilities'][key]['value'];lo,hi=value['interval']
            assert 0<=lo<=value['value']<=hi<=1 and hi-lo<=2*report['precision']+1e-12
            covered.append(lo<=truth<=hi)
            rounds=resource['rounds'];powers=[r['k'] for r in rounds]
            assert len(powers)==len(set(powers)) and all(r['shots']==16384 for r in rounds)
            assert all(0<=r['ones']<=r['shots'] for r in rounds)
            assert set(powers)<=set(checks['datasets'][name]['events'][key]['powers'])
            shots=sum(r['shots'] for r in rounds);grover=sum(r['shots']*r['k'] for r in rounds)
            assert resource['shots']==shots and resource['grover_calls']==grover
            assert resource['u_d_calls']==shots+grover and resource['u_d_inverse_calls']==grover
            assert resource['marker_calls']==shots+2*grover
            assert resource['reflection_s0_calls']==resource['reflection_z_calls']==grover
            assert resource['qubits']==datasets[name]['iqae_qubits']
            assert resource['alpha']==.05/12
            total_shots+=shots;total_calls+=shots+2*grover;max_k=max(max_k,*powers)
        event_covered+=sum(covered);joint_covered+=all(covered)
        for metric in metrics:
            value=report['metrics'][metric]
            if value['status']=='ok':
                metric_available+=1;lo,hi=value['interval'];truth=exact[name]['metrics'][metric]['value']
                metric_covered+=lo-1e-12<=truth<=hi+1e-12
    assert sum(s['event_probability_covered'] for s in summary)==event_covered
    assert sum(s['joint_probability_covered'] for s in summary)==joint_covered
    assert sum(s[m+'_certified'] for s in summary for m in metrics)==metric_available
    assert sum(s[m+'_covered'] for s in summary for m in metrics)==metric_covered
    replays=read('replay-check.json')
    assert {(r['example'],r['precision'],r['seed']) for r in replays}==set(product(config['examples'],config['precisions'],[0]))
    assert all(r['identical'] for r in replays)
    output={'planned_reports':len(expected),'accepted_reports':len(raw),'rejected_reports':len(failures),
            'event_estimates':len(raw)*12,'event_intervals_covered':int(event_covered),
            'joint_reports_covered':int(joint_covered),'metric_outputs_available':metric_available,
            'metric_intervals_covered':int(metric_covered),'total_shots':total_shots,
            'total_preparation_and_inverse_calls':total_calls,'maximum_power':max_k,
            'identical_seed_zero_replays':len(replays),'fingerprints_match':True,
            'audit_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (cli.output_dir/'verification.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps(output,indent=2))


if __name__=='__main__': main()
