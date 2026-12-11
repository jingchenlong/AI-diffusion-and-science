from scipy import stats,sparse
from scipy.sparse.csgraph import connected_components
import numpy as np
import pandas as pd

def codes(frame,cols):return pd.factorize(pd.MultiIndex.from_frame(frame[cols]),sort=True)[0]

def absorb(a,groups,w=None,tol=1e-10,maxiter=3000):
 z=np.asarray(a,float).copy();w=np.ones(len(z)) if w is None else np.asarray(w,float)
 scales=np.maximum(np.std(z,axis=0),1e-7);z/=scales
 sizes=[np.bincount(g,weights=w) for g in groups]
 for it in range(maxiter):
  change=0.
  for g,den in zip(groups,sizes):
   means=np.column_stack([np.bincount(g,weights=w*z[:,j],minlength=len(den))/den for j in range(z.shape[1])])
   change=max(change,float(np.abs(means).max()));z-=means[g]
  if change<tol:return z*scales,it+1,change
 raise RuntimeError(('Absorption failed',change))

def singleton_prune(f,groupcols):
 original=len(f)
 while True:
  keep=np.ones(len(f),bool)
  for cols0 in groupcols:
   g=codes(f,cols0);keep&=np.bincount(g)[g]>1
  if keep.all():return f.reset_index(drop=True),original-len(f)
  f=f.loc[keep].copy()

def fe_rank_bound(groups):
 # Exact rank for two categorical effects; conservative pairwise rank bound for three.
 sizes=[int(g.max())+1 for g in groups]
 def components(a,b):
  na=int(a.max())+1;nb=int(b.max())+1
  graph=sparse.coo_matrix((np.ones(len(a)),(a,b+na)),shape=(na+nb,na+nb)).tocsr()
  return connected_components(graph,directed=False,return_labels=False)
 rank=sizes[0]
 for j in range(1,len(groups)):rank+=sizes[j]-max(components(groups[i],groups[j]) for i in range(j))
 return int(rank)

def estimate(y,x,cluster,rank,w):
 sw=np.sqrt(w);xw=x*sw[:,None];yw=y*sw
 beta=np.linalg.lstsq(xw,yw,rcond=None)[0];res=y-x@beta
 bread=np.linalg.inv(xw.T@xw);score=np.column_stack([np.bincount(cluster,weights=w*x[:,j]*res) for j in range(x.shape[1])])
 n=len(y);G=len(score);K=x.shape[1];df=n-rank-K
 assert df>0 and G>2
 cov=bread@(score.T@score)@bread*(G/(G-1))*((n-1)/df)
 se=np.sqrt(np.maximum(np.diag(cov),0));p=2*stats.t.sf(abs(beta/se),df=G-1);crit=stats.t.ppf(.975,G-1)
 r2=1-np.sum(w*res**2)/np.sum(w*y**2)
 return beta,cov,se,p,crit,r2,df

def bh(p):
 p=np.asarray(p);o=np.argsort(p);v=np.minimum.accumulate((p[o]*len(p)/np.arange(1,len(p)+1))[::-1])[::-1];r=np.empty(len(p));r[o]=np.minimum(v,1);return r

def dyadic_estimate(y,x,n1,n2,pairs,rank):
 beta=np.linalg.lstsq(x,y,rcond=None)[0];res=y-x@beta;bread=np.linalg.inv(x.T@x);score=x*res[:,None]
 node=np.column_stack([np.bincount(n1,weights=score[:,j],minlength=int(max(n1.max(),n2.max()))+1)+np.bincount(n2,weights=score[:,j],minlength=int(max(n1.max(),n2.max()))+1) for j in range(x.shape[1])])
 pair=np.column_stack([np.bincount(pairs,weights=score[:,j]) for j in range(x.shape[1])])
 meat=node.T@node-pair.T@pair
 G=len(np.unique(np.r_[n1,n2]));N=len(y);K=x.shape[1];factor=G/(G-1)*(N-1)/(N-rank-K)
 raw=(bread@meat@bread)*factor;raw=(raw+raw.T)/2
 ev,U=np.linalg.eigh(raw);neg=int((ev<0).sum());cov=(U*np.maximum(ev,0))@U.T
 se=np.sqrt(np.maximum(np.diag(cov),0));pv=2*stats.t.sf(abs(beta/se),G-1);crit=stats.t.ppf(.975,G-1)
 return beta,cov,se,pv,crit,dict(countries=G,cov_negative_eigenvalues=neg,cov_min_eigenvalue=float(ev.min()),cov_relative_adjustment=float(np.linalg.norm(cov-raw)/max(np.linalg.norm(raw),1e-30)),residual_df=N-rank-K),raw

def contrast(beta,cov,vec,G):
 val=float(vec@beta);se=float(np.sqrt(max(0,vec@cov@vec)));crit=stats.t.ppf(.975,G-1)
 return dict(estimate=val,se=se,ci_low=val-crit*se,ci_high=val+crit*se,p=float(2*stats.t.sf(abs(val/se),G-1)))
