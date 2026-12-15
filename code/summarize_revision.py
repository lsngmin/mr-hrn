"""Summaries only; raw observations and predictions stay on the GPU server."""
import csv,json,hashlib
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
R=ROOT/'results';D=ROOT/'deliverables';D.mkdir(exist_ok=True)
plan=json.loads((R/'protocol.json').read_text())
def metric(y,p):return float(np.sqrt(np.mean((y.astype(float)-p)**2)))

def load(mid,protocol):
 preds=[];ref=None
 for seed in plan['seeds']:
  paths=[R/mid/f'{protocol}_f{f}_s{seed}.npz' for f in ([0] if protocol=='year' else [0,1,2])]
  if not all(p.exists() for p in paths):return None
  z=[np.load(p,allow_pickle=True) for p in paths]
  row={k:np.concatenate([a[k] for a in z]) for k in ['y','pred','plant','week','constant','cohort']}
  row['fold']=np.concatenate([np.full(len(a['y']),i) for i,a in enumerate(z)])
  if ref is not None:
   for k in ['y','plant','week','fold']:
    assert np.array_equal(ref[k],row[k]),(mid,protocol,'seed mismatch',k)
  else:ref=row
  preds.append(row['pred'])
 ref['pred']=np.array(preds)
 return ref

def rows():
 out=[]
 for m in plan['methods']:
  for protocol in ['year','forward']:
   z=load(m['id'],protocol)
   if z is None:continue
   scores=[metric(z['y'],p) for p in z['pred']]
   meta=json.loads((R/m['id']/f'{protocol}_f0_s0.json').read_text())
   out.append(dict(method=m['id'],protocol=protocol,n=len(z['y']),
    rmse_mean=float(np.mean(scores)),rmse_sd=float(np.std(scores,ddof=1)),
    seed_0=scores[0],seed_1=scores[1],seed_2=scores[2],
    ensemble_rmse=metric(z['y'],z['pred'].mean(0)),
    constant_rmse=metric(z['y'],z['constant']),cohort_rmse=metric(z['y'],z['cohort']),
    parameters=meta['parameters']))
 return out

def bootstrap_weights(z,kind,rng,draws=5000,block=4):
 # Independent resampling of plants and moving blocks of calendar weeks.
 # Paired weights are shared by both methods and all three trained seeds.
 plants,pi=np.unique(z['plant'],return_inverse=True)
 weights=np.ones((draws,len(z['y'])),dtype=np.float64)
 if kind in ['plant','two_way']:
  counts=np.array([np.bincount(rng.integers(len(plants),size=len(plants)),minlength=len(plants)) for _ in range(draws)])
  weights*=counts[:,pi]
 if kind in ['time','two_way']:
  for ix in [np.arange(len(z['y']))]:
   weeks,wi=np.unique(z['week'][ix],return_inverse=True)
   size=min(block,len(weeks));nblocks=int(np.ceil(len(weeks)/size))
   counts=[]
   for _ in range(draws):
    starts=rng.integers(len(weeks)-size+1,size=nblocks)
    indices=np.concatenate([np.arange(s,s+size) for s in starts])[:len(weeks)]
    counts.append(np.bincount(indices,minlength=len(weeks)))
   weights[:,ix]*=np.array(counts)[:,wi]
 valid=weights.sum(1)>0
 return weights[valid]

def compare(ref,other,weights):
 assert all(np.array_equal(ref[k],other[k]) for k in ['y','plant','week','fold'])
 er=(ref['pred'].astype(float)-ref['y'][None,:])**2
 eo=(other['pred'].astype(float)-other['y'][None,:])**2
 den=weights.sum(1)[:,None]
 vals=(np.sqrt(weights@eo.T/den)-np.sqrt(weights@er.T/den)).mean(1)
 point=float(np.sqrt(eo.mean(1)).mean()-np.sqrt(er.mean(1)).mean())
 return dict(difference_other_minus_mrhrn=point,ci95=[float(x) for x in np.quantile(vals,[.025,.975])],draws=len(vals))

def main():
 out=rows();expected=len(plan['methods'])*2
 summary=dict(complete=len(out)==expected,completed_protocols=len(out),expected_protocols=expected,
              metric='mean of three seed RMSEs; sample SD (ddof=1); ensemble reported separately',rows=out)
 (D/'results_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
 if out:
  with (D/'results_summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
   w=csv.DictWriter(f,fieldnames=list(out[0]));w.writeheader();w.writerows(out)
 print(json.dumps(summary,ensure_ascii=False),flush=True)
 if not summary['complete']:return
 cis={}
 for protocol in ['year','forward']:
  ref=load('mrhrn',protocol);cis[protocol]={}
  for kind in ['plant','time','two_way']:
   w=bootstrap_weights(ref,kind,np.random.default_rng(20261109))
   result={}
   for method in plan['methods']:
    if method['id']=='mrhrn':continue
    result[method['id']]=compare(ref,load(method['id'],protocol),w)
   for label in ['constant','cohort']:
    other=dict(ref);other['pred']=np.tile(ref[label],(3,1))
    result[label]=compare(ref,other,w)
   cis[protocol][kind]=result
 ciout=dict(interpretation='Exploratory paired intervals conditional on existing trained seeds and available greenhouse/years; no multiple-comparison adjustment. Time blocks resample contiguous observed weeks, including across forward-evaluation fold boundaries. Only twelve forward origin weeks and one held-out season are available; do not interpret as evidence of cross-season generalization.',
           statistic='mean per-seed RMSE difference, other minus MR-HRN',block_length=4,results=cis)
 (D/'paired_intervals.json').write_text(json.dumps(ciout,ensure_ascii=False,indent=2),encoding='utf-8')
 files={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(R.rglob('*')) if p.is_file()}
 (D/'result_hashes.json').write_text(json.dumps(files,indent=2),encoding='utf-8')
 (D/'protocol.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2),encoding='utf-8')
 print('SUMMARY_AND_PAIRED_INTERVALS_COMPLETE',flush=True)
 report=Path(__file__).with_name('build_korean_report.py')
 if report.exists():
  import subprocess,sys
  subprocess.run([sys.executable,str(report)],check=True)

def selftest():
 z=dict(y=np.zeros(16),plant=np.tile(np.array(['a','b']),8),
        week=np.repeat(np.arange(8),2),fold=np.zeros(16),
        pred=np.tile(np.array([1.,-1.,1.])[:,None],(1,16)))
 for kind in ['plant','time','two_way']:
  w=bootstrap_weights(z,kind,np.random.default_rng(9),draws=100)
  same=compare(z,z,w)
  assert same['difference_other_minus_mrhrn']==0 and same['ci95']==[0.,0.]
  other=dict(z);other['pred']=np.zeros((3,16))
  check=compare(z,other,w)
  assert check['difference_other_minus_mrhrn']==-1 and check['ci95']==[-1.,-1.]
 print('STATISTICAL_SUMMARY_SELFTEST_PASSED',flush=True)

if __name__=='__main__':
 import sys
 if '--selftest' in sys.argv:selftest()
 else:main()
