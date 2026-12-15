"""Frozen follow-up evaluation. Existing model/data remain untouched.

All fits use 150 epochs without evaluation-driven checkpoint selection.
Annual holdout: 2018 -> 2019. Temporal holdouts: train targets observable
at the first forecast origin, then evaluate 26-29, 30-33, 34-37 of 2018.
The 2019 dataset has already been inspected; this is a retrospective audit,
not a new untouched external validation.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, copy, hashlib, json, time, warnings
from pathlib import Path
import numpy as np
import torch
from torch import nn
from pipeline import s3_data as s3
from pipeline import config as C
from pipeline.features import growth_features
from models.mrhan_v2 import MRHANv2Model
from models.baselines import FlatSeq

warnings.filterwarnings('ignore', category=UserWarning)
torch.set_num_threads(4)
ROOT=Path(__file__).resolve().parent
OUT=ROOT.parent/'results'
BASE=dict(d_model=64,L=3,dropout=0.3,lr=0.001,weight_decay=0.01,
          epochs=150,batch_size=64,patience=20,slot_stride=1,verbose=False)
SEEDS=[0,1,2]
METHODS=[
 dict(id='mrhrn',group=0),
 dict(id='flat_gru',group=0,encoder='gru'),
 dict(id='patch_encoder',group=0,encoder='patchtst'),
 dict(id='inverted_encoder',group=0,encoder='itransformer'),
 dict(id='mrhrn_6h',group=0,resolution='6h'),
 dict(id='flat_gru_6h',group=0,encoder='gru',resolution='6h'),
 dict(id='no_growth',group=0,ablation='no_growth'),
 dict(id='no_past_harvest',group=0,ablation='no_past'),
 dict(id='softmax',group=1,mid_fusion='softmax'),
 dict(id='uniform_mean',group=1,mid_fusion='mean'),
 dict(id='unconditional_gate',group=1,mid_fusion='uncond'),
 dict(id='no_lowfreq',group=1,ablation='no_lowfreq'),
 dict(id='zero_missing_query',group=1,missing='zero'),
 dict(id='locf_growth',group=1,missing='locf'),
 dict(id='growth_10pct',group=1,rate=0.1),
 dict(id='flat_gru_growth_10pct',group=1,encoder='gru',rate=0.1),
]

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def metric(y,p):return float(np.sqrt(np.mean((np.asarray(y,dtype=float)-p)**2)))
def write_json(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix(path.suffix+'.tmp')
 tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
 tmp.replace(path)

def raw(which,rate=1.0):
 X,G,Y,W,P,F,T=s3._raw(which)
 if rate<1:
  d=np.load(C.DATASET_NPZ,allow_pickle=True)
  levels=d['G_'+which].astype(float).copy()
  obs=np.isfinite(levels).all(1)
  keep=np.zeros(len(W),bool)
  rng=np.random.default_rng(4200+(0 if which=='train' else 1))
  step=int(round(1/rate))
  for plant in sorted(set(P.tolist())):
   ix=np.flatnonzero(obs&(P==plant));ix=ix[np.argsort(W[ix])]
   if len(ix):
    offset=int(rng.integers(min(step,len(ix))))
    keep[ix[offset::step]]=True
  levels[~keep]=np.nan
  G=np.column_stack([growth_features(levels,P,W),G[:,6:]])
 return X,G,Y,W,P,F,T

def make_pair(a,b,train_sel,test_sel,L=3):
 X,G,Y,W,P,F,T=a
 sc=s3.Scaler().fit(X[train_sel],G[train_sel],T[train_sel])
 tr=s3._make(sc,X,G,Y,W,P,T,train_sel,4,'train',L)
 X,G,Y,W,P,F,T=b
 te=s3._make(sc,X,G,Y,W,P,T,test_sel,4,'evaluation',L)
 return tr,te

def splits(rate=1.0):
 a,b=raw('train',rate),raw('test',rate)
 va=np.isfinite(a[2][:,3]);vb=np.isfinite(b[2][:,3])
 tr,te=make_pair(a,b,va,vb)
 out=[('year',0,tr,te)]
 for fold,(first,last) in enumerate([(26,29),(30,33),(34,37)]):
  # At origin first, all training target harvests must have been observed.
  train=va&(a[3]+4<=first)
  test=va&(a[3]>=first)&(a[3]<=last)
  tr,te=make_pair(a,a,train,test)
  assert tr.week.max()+4<=te.week.min()
  out.append(('forward',fold,tr,te))
 return out

class FlatLateFusion(nn.Module):
 """Sequence encoder control: same environment, current query and head.

 Uses project's adapted encoders; not advertised as official reproductions.
 """
 def __init__(self,base,encoder,slots):
  super().__init__()
  self.query=base.query;self.missing_q=base.missing_q;self.head=base.head
  patch=24 if slots==96 else 1  # fixed six-hour patch duration
  self.env=FlatSeq(2,64,0.3,encoder=encoder,patch=patch)
  self.env.head=nn.Identity()
 def forward(self,X,obs_mask,g,g_obs,hist_mask,g_seq=None):
  B,L,N,T,C=X.shape
  # Missing history is explicitly zeroed for all aligned controls.
  X=X*hist_mask[:,:,None,None,None]
  mask=obs_mask&hist_mask[:,:,None,None]
  q=torch.where(g_obs[:,None],self.query(g),self.missing_q[None,:])
  z=self.env(X.reshape(B,L*N*T,C),mask.reshape(B,L*N*T))
  return self.head(torch.cat([z,q],-1)).squeeze(-1)

class RevisionModel(MRHANv2Model):
 def __init__(self,method,seed,epochs=150):
  super().__init__(mid_fusion=method.get('mid_fusion','gate'),
                   **{**BASE,'seed':seed,'epochs':epochs})
  self.method=method
 def _tensors(self,split):
  sp=copy.copy(split)
  sp.Gr=split.Gr.copy();sp.g_mask=split.g_mask.copy()
  ab=self.method.get('ablation')
  if ab=='no_growth':
   sp.Gr[:,:6]=0
   sp.g_mask[:,0]=split.g_mask[:,6:].any(1)
  elif ab=='no_past':sp.Gr[:,6:]=0
  elif ab=='no_lowfreq':sp.Gr[:]=0;sp.g_mask[:]=False
  if self.method.get('missing')=='locf':
   # Carry only observed growth features forward; keep current harvest inputs.
   allg=split.Gr_all.copy();allm=split.g_mask_all.copy()
   for plant in sorted(set(split.plant_all.tolist())):
    ix=np.flatnonzero(split.plant_all==plant)
    ix=ix[np.argsort(split.week_all[ix])];prev=None
    for i in ix:
     if allm[i,0]:prev=i
     elif prev is not None:
      allg[i,:6]=allg[prev,:6];allm[i,:6]=allm[prev,:6]
   own=split.hist_idx[:,-1]
   sp.Gr[:,:6]=allg[own,:6];sp.g_mask[:,0]=allm[own,0]
  args=list(super()._tensors(sp))
  if self.method.get('resolution')=='6h':
   x,m=args[:2];B,L,N,T,C=x.shape
   xx=x.reshape(B,L,N,4,24,C);mm=m.reshape(B,L,N,4,24,1)
   args[0]=(xx*mm).sum(4)/mm.sum(4).clamp(min=1)
   args[1]=mm.any(4).squeeze(-1)
  return tuple(args)
 def _build(self,n_growth):
  net=super()._build(n_growth)
  if self.method.get('encoder'):
   net=FlatLateFusion(net,self.method['encoder'],
                     4 if self.method.get('resolution')=='6h' else 96).to(self.device)
  if self.method.get('missing')=='zero':
   net.missing_q.requires_grad_(False)
  return net

def protocol():
 return dict(version='2026-11-09-v1',seeds=SEEDS,base=BASE,methods=METHODS,
  annual='2018 train / 2019 evaluation, previously inspected dataset',
  temporal='2018 forward blocks 26-29,30-33,34-37; train w+4 <= first origin',
  selection='fixed 150 epochs, no evaluation-driven stopping or tuning',
  missing='primary preserves existing learned whole-query replacement when growth absent',
  controls='flat controls use identical current low-frequency query and 15-minute or 6-hour mean environment',
  thinning='retain approximately 10% of observed raw growth rows per plant, recompute differences; past harvest retained; fixed pattern seed',
  scope='no external greenhouse added; encoder controls are project adaptations',
  dataset_sha256=digest(C.DATASET_NPZ),
  code_sha256={str(p.relative_to(ROOT)):digest(p) for folder in ['models','pipeline'] for p in sorted((ROOT/folder).glob('*.py'))},
  runner_sha256=digest(__file__))

def preflight():
 checks={}
 fs=splits()
 checks['splits']=[dict(protocol=p,fold=f,train=len(tr),evaluation=len(te),
  train_weeks=[int(tr.week.min()),int(tr.week.max())],
  evaluation_weeks=[int(te.week.min()),int(te.week.max())]) for p,f,tr,te in fs]
 full,te=fs[0][2:]
 checks['constant_year']=metric(te.y,s3.constant_baseline(full,te))
 checks['cohort_year']=metric(te.y,s3.cohort_baseline(full,te))
 r0=raw('train');r1=raw('train',0.1)
 assert np.array_equal(r0[1][:,6:],r1[1][:,6:],equal_nan=True)
 checks['growth_thinning_preserves_harvest']=True
 checks['growth_observed_rows']=[int(np.isfinite(r[1][:,0]).sum()) for r in [r0,r1]]
 # Same environment and current query supplied to aligned GRU and MR-HRN.
 a=RevisionModel(METHODS[0],0)._tensors(te)
 b=RevisionModel(METHODS[1],0)._tensors(te)
 assert all(torch.equal(x,y) for x,y in zip(a,b))
 checks['aligned_inputs_equal']=True
 for method in METHODS:
  m=RevisionModel(method,0,epochs=1)
  inputs=m._tensors(te)
  assert all(torch.isfinite(t).all() for t in inputs if t.is_floating_point())
  m.model=m._build(inputs[2].shape[1]);m.model.eval()
  with torch.no_grad():
   pred=m.model(*(t[:2].to(m.device) for t in inputs[:-1]))
  assert pred.shape==(2,) and torch.isfinite(pred).all()
  if method.get('ablation')=='no_growth':assert torch.all(inputs[2][:,:6]==0)
  if method.get('ablation')=='no_past':assert torch.all(inputs[2][:,6:]==0)
  if method.get('ablation')=='no_lowfreq':assert not inputs[3].any()
  if method.get('resolution')=='6h':assert inputs[0].shape[-2]==4
  del m
 checks['all_method_forward_passes']=True
 write_json(OUT/'preflight.json',checks)
 print(json.dumps(checks,ensure_ascii=False),flush=True)

def evaluate(method,seeds,epochs):
 mid=method['id'];dest=OUT/mid;dest.mkdir(parents=True,exist_ok=True)
 fs=splits(method.get('rate',1.0))
 for seed in seeds:
  for name,fold,tr,te in fs:
   path=dest/f'{name}_f{fold}_s{seed}.npz'
   if path.exists():continue
   t=time.time();m=RevisionModel(method,seed,epochs)
   m.fit(tr)  # evaluation split is never passed into training
   p=m.predict(te)
   nparams=sum(q.numel() for q in m.model.parameters())
   assert np.isfinite(p).all()
   np.savez_compressed(path,y=te.y,pred=p,plant=te.plant,week=te.week,
    constant=s3.constant_baseline(tr,te),cohort=s3.cohort_baseline(tr,te),
    train_weeks=np.unique(tr.week),seed=np.array(seed),fold=np.array(fold))
   row=dict(method=mid,protocol=name,fold=fold,seed=seed,n=len(te),
    rmse=metric(te.y,p),parameters=nparams,epochs=epochs,
    seconds=round(time.time()-t,2))
   write_json(path.with_suffix('.json'),row)
   print(json.dumps(row),flush=True)
   del m;torch.cuda.empty_cache()
 records=[json.loads(p.read_text()) for p in dest.glob('*_f*_s*.json')]
 write_json(dest/'summary.json',dict(method=method,records=records))

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--group',type=int)
 ap.add_argument('--preflight',action='store_true');ap.add_argument('--only',nargs='*')
 args=ap.parse_args();OUT.mkdir(parents=True,exist_ok=True)
 manifest=protocol();target=OUT/'protocol.json'
 if target.exists():
  previous=json.loads(target.read_text())
  # Scheduling/resume edits are recorded separately; scientific settings and
  # model/data checksums must still match the frozen manifest exactly.
  assert {k:v for k,v in previous.items() if k!='runner_sha256'}=={k:v for k,v in manifest.items() if k!='runner_sha256'},'Frozen scientific protocol changed'
 else:write_json(target,manifest)
 if args.preflight:preflight();return
 write_json(OUT/f'execution_{os.getpid()}.json',dict(runner_sha256=manifest['runner_sha256'],argv=vars(args),pid=os.getpid()))
 for m in METHODS:
  if args.group is not None and m['group']!=args.group:continue
  if args.only and m['id'] not in args.only:continue
  evaluate(m,SEEDS,150)
 print('ALL_REQUESTED_EXPERIMENTS_FINISHED',flush=True)

if __name__=='__main__':main()
