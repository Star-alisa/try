import json, numpy as np, torch
from scipy.stats import rankdata, t
from pathlib import Path
torch.set_num_threads(1)
phrases=[['A must supply the horizontal force; B supplies vertical force','A is responsible for x force and B for y force','A pushes sideways while B pushes upward'],['A must supply the vertical force; B supplies horizontal force','A is responsible for y force and B for x force','A pushes upward while B pushes sideways']]
def tokens(s):
 w=s.lower().replace(';','').split(); return w+[' '.join(w[i:i+2]) for i in range(len(w)-1)]
vocab=sorted(set(t for p in phrases for s in p[:2] for t in tokens(s)))
E=np.array([[[float(w in tokens(s)) for w in vocab] for s in p] for p in phrases],np.float32)
def data(r,n,train=False):
 m=r.integers(2,size=n); p=r.integers(2 if train else 3,size=n); f=r.uniform(.4,1,(n,2)).astype('f'); return np.c_[E[m,p],f],f*np.eye(2,dtype='f')[m],m,p

def rollout(d,v,weak):
 # xdot=d-Kx; strong gain 12, weak gain chosen independently. exact discrete simulation.
 a=np.sum(d*v,axis=1,keepdims=True)*v; b=d-a
 fac=lambda k: 1 if k==0 else (1-(1-.05*k)**20)/k
 return fac(12)*a+fac(weak)*b

def auc(s,y):
 n=y.sum(); k=len(y)-n
 return float((rankdata(s)[y].sum()-n*(n+1)/2)/(n*k))

def evaluate(model,r,n):
 X,Y,m,p=data(r,n); d=model(torch.tensor(X)).detach().numpy()-Y; y=np.linalg.norm(d,axis=1)>.1
 a=np.eye(2)[m]; b=np.eye(2)[1-m]; angle=r.uniform(0,2*np.pi,n); v=np.c_[np.cos(angle),np.sin(angle)]
 # one independent noisy endpoint per method, common random numbers for paired comparisons
 noise=r.normal(size=d.shape); lognoise=r.normal(size=n)
 return d,y,a,b,v,noise,lognoise,p

def scores(z,sigma,weak):
 d,y,a,b,v,noise,ln,p=z
 full=rollout(d,b,12); random=rollout(d,v,weak); guided=rollout(d,b,weak)
 return {'passive_endpoint':np.linalg.norm(full+sigma*noise,axis=1),'random_probe':np.linalg.norm(random+sigma*noise,axis=1),'guided_probe':np.linalg.norm(guided+sigma*noise,axis=1),'partial_role_log':np.abs(np.sum(d*a,axis=1)+sigma*ln),'noisy_full_log':np.linalg.norm(d+sigma*noise,axis=1),'oracle_log':np.linalg.norm(d,axis=1)}, {'passive_endpoint':full,'random_probe':random,'guided_probe':guided}
rows=[]; prevalence=[]
for seed in range(12):
 r=np.random.default_rng(seed); torch.manual_seed(seed); X,Y,_,_=data(r,512,True); model=torch.nn.Sequential(torch.nn.Linear(X.shape[1],32),torch.nn.Tanh(),torch.nn.Linear(32,32),torch.nn.Tanh(),torch.nn.Linear(32,2)); opt=torch.optim.Adam(model.parameters(),lr=.003); xt=torch.tensor(X); yt=torch.tensor(Y)
 for step in range(300):
  idx=r.integers(len(X),size=64); loss=(model(xt[idx])-yt[idx]).square().mean(); opt.zero_grad();loss.backward();opt.step()
 cal=evaluate(model,r,4000); test=evaluate(model,r,4000); y=test[1]; yc=cal[1]; prevalence.append({'seed':seed,'all':float(y.mean()),'seen':float(y[test[-1]<2].mean()),'heldout':float(y[test[-1]==2].mean())})
 for sigma in [.005,.02,.05]:
  for weak in [0,3,6,9]:
   sc,_=scores(cal,sigma,weak); st,phys=scores(test,sigma,weak)
   for name,s in st.items():
    threshold=.1 if name=='oracle_log' else np.quantile(sc[name][~yc],.95); pred=s>threshold
    rows.append(dict(seed=seed,sigma=sigma,weak=weak,method=name,auc=auc(s,y),recall=float(pred[y].mean()),fpr=float(pred[~y].mean()),physical_success=float((np.linalg.norm(phys[name],axis=1)<=.1).mean()) if name in phys else None))
 print('seed',seed,prevalence[-1],flush=True)
summary=[]
for sigma in [.005,.02,.05]:
 for weak in [0,3,6,9]:
  group=[r for r in rows if r['sigma']==sigma and r['weak']==weak]
  for name in sorted(set(r['method'] for r in group)):
   g=[r for r in group if r['method']==name]; summary.append(dict(sigma=sigma,weak=weak,method=name,**{k:float(np.mean([r[k] for r in g])) for k in ['auc','recall','fpr','physical_success'] if g[0][k] is not None}))
  a=np.array([r['recall'] for r in group if r['method']=='guided_probe']); b=np.array([r['recall'] for r in group if r['method']=='random_probe']); d=a-b; print('paired',sigma,weak, 'mean',d.mean(),'95% CI',d.mean()+np.array([-1,1])*t.ppf(.975,11)*d.std(ddof=1)/np.sqrt(12),flush=True)
Path('/mnt/data/rcg_limited_results.json').write_text(json.dumps(dict(rows=rows,summary=summary,prevalence=prevalence),indent=2))
