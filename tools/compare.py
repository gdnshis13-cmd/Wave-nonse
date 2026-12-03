
import argparse,json
from pathlib import Path
import numpy as np

def load(p):
    p=Path(p)
    if p.suffix.lower()=='.npy': a=np.load(p,allow_pickle=False)
    else:a=np.loadtxt(p,delimiter=',' if p.suffix.lower()=='.csv' else None,ndmin=2)
    if a.ndim==1:a=a[:,None]
    if a.ndim!=2 or not np.isfinite(a).all():raise ValueError('Inputs must be finite numeric matrices.')
    return a.astype(float)

def compare(reference,actual,out):
    ref,act=load(reference),load(actual)
    if ref.shape!=act.shape:raise ValueError(f'Shape mismatch: {ref.shape} vs {act.shape}')
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    delta=act-ref
    summary=np.vstack([ref.mean(0),act.mean(0),delta.mean(0),abs(delta).mean(0),np.sqrt(np.mean(delta**2,axis=0)),np.max(abs(delta),axis=0)]).T
    for name,a in [('actual_minus_reference',delta),('absolute_difference',abs(delta)),('column_summary',summary)]:
        np.savetxt(out/(name+'.csv'),a,delimiter=',',fmt='%.8f')
    ri,ci=np.nonzero(ref)
    relative=np.column_stack([ri+1,ci+1,100*delta[ri,ci]/abs(ref[ri,ci])])
    np.savetxt(out/'relative_percent_nonzero.csv',relative,delimiter=',',fmt='%.8f')
    (out/'comparison_notes.json').write_text(json.dumps({
        'reference':str(reference),'actual':str(actual),'shape':list(ref.shape),
        'column_summary_columns':['reference_mean','actual_mean','mean_signed_difference','MAE','RMSE','maximum_absolute_difference'],
        'column_summary_rows':'One row per input column, same order.',
        'relative_percent_nonzero_columns':['row_1based','column_1based','100*(actual-reference)/abs(reference)'],
        'relative_omitted_zero_reference_cells':int((ref==0).sum()),
        'note':'Do not interpret rowwise differences as paired observations unless identities are truly matched. No inference tests are performed.'},indent=2))
    return summary

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',required=True);p.add_argument('--actual',required=True);p.add_argument('--out',required=True)
    a=p.parse_args();compare(a.reference,a.actual,a.out)
    print('Saved numerical differences to',a.out)
