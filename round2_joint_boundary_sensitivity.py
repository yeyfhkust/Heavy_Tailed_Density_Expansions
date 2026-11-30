"""Wider common-box sensitivity for the configured European samples."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import round2_joint_calibration as joint
from study_inputs import input_name, study

ROOT = Path(__file__).resolve().parents[2]

def main():
    joint.LOWER = np.array([.005,.1,.1])
    joint.UPPER = np.array([.5,20.,20.])
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify-only',action='store_true')
    args=parser.parse_args()
    path = ROOT/'code/results/round2_joint_boundary_sensitivity.json'
    if args.verify_only:
        joint.verify(json.loads(path.read_text(encoding='utf-8')))
        return
    input_files = (input_name('selected_quotes'), input_name('index_summary'))
    report = {'method':'Same joint objective, quotes, forward, positivity constraint and optimizer as the primary joint comparison, with a wider common parameter box for both models. This sensitivity addresses the binding original shape bounds. Best feasible fits found; no global certification.','bounds':{'sigma':[.005,.5],'c1':[.1,20.],'c2':[.1,20.],'additional_constraint':'sigma<c2'},'source_sha256':{name:hashlib.sha256((ROOT/'code/results'/name).read_bytes()).hexdigest() for name in input_files},'fits':[]}
    for name in study()['index_sample']['sensitivity_symbols']:
        for loss in ('relative','dollar'):
            fit = joint.fit_one(name,loss)
            report['fits'].append(fit)
            path.write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8')
            joint.show(fit)
    fields=('underlying','optimized_loss','base_relative_SSE','expansion_relative_SSE','base_RMSE','expansion_RMSE','relative_SSE_reduction_pct','dollar_SSE_reduction_pct')
    with path.with_suffix('.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for row in report['fits']:
            writer.writerow({'underlying':row['underlying'],'optimized_loss':row['optimized_loss'],'base_relative_SSE':row['base']['relative_SSE'],'expansion_relative_SSE':row['expansion']['relative_SSE'],'base_RMSE':row['base']['quote_unit_RMSE'],'expansion_RMSE':row['expansion']['quote_unit_RMSE'],'relative_SSE_reduction_pct':row['relative_SSE_reduction_pct'],'dollar_SSE_reduction_pct':row['dollar_SSE_reduction_pct']})
    joint.verify(report)

if __name__=='__main__':main()
