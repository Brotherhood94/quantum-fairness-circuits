"""Exact and finite-shot boundary cases, separate from the 270 main reports."""
import json
import argparse
from pathlib import Path
from qfair import toy_preparation,events_for,estimate_events,exact_events,derive_metrics
from qfair.estimation import serializable
from experiments.datasets import add_io_arguments, validate_protocol


def main():
    parser=argparse.ArgumentParser()
    add_io_arguments(parser)
    cli=parser.parse_args()
    config=json.loads(cli.config.read_text())
    validate_protocol(config)
    cases={
        'absent_group':[(0,0,0),(0,1,1)],
        'missing_label_stratum':[(0,0,1),(1,1,1)],
        'zero_selection':[(0,0,0),(0,1,0),(1,0,0),(1,1,0)],
        'five_records':[(0,0,0),(0,1,1),(1,0,1),(1,1,0),(1,1,1)],
        'single_record':[(1,0,1)]}
    output={}
    for name,rows in cases.items():
        prep,reg=toy_preparation(rows)
        exact=derive_metrics(exact_events(prep,reg,events_for()))
        finite=estimate_events(prep,reg,events_for(),.04,config['failure_probability'],
                               seed=2026,shots=config['shots_per_round'])
        output[name]={'rows':rows,'exact':serializable(exact),'finite':serializable(finite)}
    assert output['absent_group']['exact']['dp_difference']['status']=='undefined'
    assert output['absent_group']['finite']['metrics']['dp_difference']['status']=='insufficient_precision'
    assert output['missing_label_stratum']['finite']['metrics']['eo_difference']['status']=='insufficient_precision'
    assert output['zero_selection']['exact']['dp_difference']['value']==0
    assert output['zero_selection']['exact']['dp_ratio']['status']=='undefined'
    assert output['zero_selection']['finite']['metrics']['dp_ratio']['status']=='insufficient_precision'
    assert output['single_record']['exact']['dp_difference']['status']=='undefined'
    cli.output_dir.mkdir(parents=True,exist_ok=True)
    (cli.output_dir/'edge_cases.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')


if __name__=='__main__': main()
