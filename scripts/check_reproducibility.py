"""Replay one fixed seed per final configuration after implementation changes."""
from pathlib import Path
import json
import argparse
import hashlib
from qfair import toy_preparation,events_for,estimate_events
from qfair.estimation import serializable
from experiments.datasets import add_io_arguments, dataset, dataset_manifest, validate_protocol


def main():
    parser=argparse.ArgumentParser()
    add_io_arguments(parser)
    parser.add_argument('--report',type=Path)
    cli=parser.parse_args()
    config=json.loads(cli.config.read_text())
    validate_protocol(config)
    raw=json.loads((cli.output_dir/'raw.json').read_text())
    manifest=json.loads((cli.output_dir/'manifest.json').read_text())
    assert manifest['config_sha256']==hashlib.sha256(cli.config.read_bytes()).hexdigest()
    if (cli.output_dir/'datasets.json').exists():
        assert json.loads((cli.output_dir/'datasets.json').read_text())=={
            name:dataset_manifest(config,name) for name in config['examples']}
    replayed=[]
    for name,counts in config['examples'].items():
        rows,weights=dataset(config,name)
        prep,reg=toy_preparation(rows,weights)
        cache={}
        for eta in config['precisions']:
            expected=next(r for r in raw if r['example']==name and r['precision']==eta and r['seed']==0)
            actual=serializable(estimate_events(prep,reg,events_for(),eta,config['failure_probability'],seed=0,shots=config['shots_per_round'],cache=cache))
            for key in ['probabilities','metrics','resources','precision','failure_probability','seed']:
                assert actual[key]==expected[key],(name,eta,key)
            replayed.append({'example':name,'precision':eta,'seed':0,'identical':True})
    report=cli.report or (Path('output/replay-check.json') if cli.output_dir==Path('experiments/results') else cli.output_dir/'replay-check.json')
    report.parent.mkdir(parents=True,exist_ok=True)
    report.write_text(json.dumps(replayed,indent=2)+'\n')
    print(f'All {len(replayed)} replayed reports are identical, including every sampled count and power.')


if __name__=='__main__':main()
