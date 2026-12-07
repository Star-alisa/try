import numpy as np, torch, json
from scipy.stats import ttest_rel
from pathlib import Path
torch.set_num_threads(1)
# Two-axis force control; language assigns A responsibility on one axis and B on the other.
phrases=[['A must supply the horizontal force; B supplies vertical force','A is responsible for x force and B for y force','A pushes sideways while B pushes upward'],['A must supply the vertical force; B supplies horizontal force','A is responsible for y force and B for x force','A pushes upward while B pushes sideways']]
def tokens(s):
 w=s.lower().replace(';','').split(); return w+[' '.join(w[i:i+2]) for i in range(len(w)-1)]
vocab=sorted(set(t for p in phrases for s in p for t in tokens(s)))
def enc(s): return [float(w in tokens(s)) for w in vocab]
E=np.array([[enc(s) for s in p] for p in phrases],np.float32)
def data(r,n,shift=False):
 m=r.integers(2,size=n); p=r.integers(2 if not shift else 3,size=n); f=r.uniform(.4,1.0,(n,2)).astype('f');  x=np.c_[E[m,p],f]; y=f*np.eye(2,dtype='f')[m]; return x,y,m,f
# Short horizon: x_dot = u_A + u_B - target; B nominally handles other axis.
# Integrator with proportional feedback, directional gain; fixed A action for replay.
def rollout(d,K,H=20,dt=.05):
 x=np.zeros_like(d)
 for _ in range(H): x+=dt*(d-np.einsum('nij,nj->ni',K,x))
 return x
rows=[]
for seed in range(12):
 r=np.random.default_rng(seed); torch.manual_seed(seed)
 X,Y,_,_=data(r,512); model=torch.nn.Sequential(torch.nn.Linear(X.shape[1],32),torch.nn.Tanh(),torch.nn.Linear(32,32),torch.nn.Tanh(),torch.nn.Linear(32,2)); opt=torch.optim.Adam(model.parameters(),lr=.003); xt=torch.tensor(X); yt=torch.tensor(Y)
 for step in range(300):
  idx=r.integers(len(X),size=64); loss=(model(xt[idx])-yt[idx]).square().mean();opt.zero_grad();loss.backward();opt.step()
 X,Y,m,f=data(r,3000,True); u=model(torch.tensor(X)).detach().numpy(); d=u-Y; mag=np.linalg.norm(d,axis=1); violation=mag>.10; n=len(d); eye=np.broadcast_to(np.eye(2),(n,2,2));
 # B compensates strongest along A's designated axis vs orthogonal axis; same gain budget.
 a=np.eye(2)[m]; b=np.eye(2)[1-m]; outer=lambda a:a[:,:,None]*a[:,None,:]; aligned=12*outer(a); orth=12*outer(b); angle=r.uniform(0,2*np.pi,n); v=np.c_[np.cos(angle),np.sin(angle)]; random=12*outer(v)
 # use identical deterministic actions across interventions
 R={k:np.linalg.norm(rollout(d,K),axis=1) for k,K in [('none',0*eye),('aligned',aligned),('orthogonal',orth),('random',random),('full',12*eye)]}
 # independent held-out phrase only and seen phrase subsets not needed for primary result
 # H3 probes: full feedback baseline; replace with rank-one gain preserving random or orthogonal to target axis (diagnostic).
 # detect violations from physical residual threshold .10, and full action logs as exact oracle.
 row={'seed':seed,'violation':float(violation.mean()),'hidden_full':float((violation&(R['full']<=.10)).mean()),'hidden_none':float((violation&(R['none']<=.10)).mean()),'aligned_hidden':float((R['aligned'][violation]<=.10).mean()),'orth_hidden':float((R['orthogonal'][violation]<=.10).mean()),'random_recall':float((R['random'][violation]>.10).mean()),'guided_recall':float((R['orthogonal'][violation]>.10).mean()),'random_fpr':float((R['random'][~violation]>.10).mean()),'guided_fpr':float((R['orthogonal'][~violation]>.10).mean()),'log_recall':1.,'log_fpr':0.,'axis_energy':float((np.sum(d*a,axis=1)**2).sum()/(mag**2).sum())}
 rows.append(row)
 print(seed,row,flush=True)
summary={k:{'mean':float(np.mean([x[k] for x in rows])),'sd':float(np.std([x[k] for x in rows],ddof=1))} for k in rows[0] if k!='seed'}
print(json.dumps(summary,indent=2));Path('/mnt/data/rcg_results.json').write_text(json.dumps({'rows':rows,'summary':summary},indent=2))
