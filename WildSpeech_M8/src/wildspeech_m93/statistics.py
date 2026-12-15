"""Student-level raw/conditional evidence, crossfit nonlinear gain and uncertainty.

The M90 residual is descriptive. Formal incremental diagnostics refit a small
nuisance regression within the frozen outer partitions, on the same observed
student support. Bootstrap intervals condition on fitted residuals; not causal.
"""
from __future__ import annotations
import numpy as np,pandas as pd
from scipy.stats import spearmanr,pearsonr,rankdata
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm
from wildspeech_m84.reference import THETAS
from wildspeech_m91.assessment import safe_base

def rho(a,b,min_n=20):
    a=np.asarray(a,float);b=np.asarray(b,float);ok=np.isfinite(a)&np.isfinite(b)
    if ok.sum()<min_n or np.std(a[ok])<1e-10 or np.std(b[ok])<1e-10:return np.nan
    return float(spearmanr(a[ok],b[ok]).statistic)
def pearson(a,b,min_n=20):
    a=np.asarray(a,float);b=np.asarray(b,float);ok=np.isfinite(a)&np.isfinite(b)
    if ok.sum()<min_n or np.std(a[ok])<1e-10 or np.std(b[ok])<1e-10:return np.nan
    return float(np.corrcoef(a[ok],b[ok])[0,1])
def bh(p):
    p=np.asarray(p,float);out=np.full(len(p),np.nan);idx=np.flatnonzero(np.isfinite(p));order=idx[np.argsort(p[idx])]
    if len(order):out[order]=np.minimum(1,np.minimum.accumulate((p[order]*len(order)/np.arange(1,len(order)+1))[::-1])[::-1])
    return out

def design(meta,clips):
    x=safe_base(meta,clips)
    for k in THETAS:
        x[k+'_sq']=x[k]**2
        x[k+'_wj4']=x[k]*meta.instrument.eq('wj4').astype(float)
    return x.replace([np.inf,-np.inf],np.nan)

def prep(a,b):
    a=np.asarray(a,float);b=np.asarray(b,float)
    med=np.array([np.median(v[np.isfinite(v)]) if np.isfinite(v).any() else 0. for v in a.T])
    am=~np.isfinite(a);bm=~np.isfinite(b)
    aa=np.where(am,med,a);bb=np.where(bm,med,b)
    aa=np.column_stack([aa,am]);bb=np.column_stack([bb,bm])
    mu=aa.mean(0);sd=aa.std(0);sd[sd<1e-8]=1
    return np.column_stack([np.ones(len(a)),(aa-mu)/sd]),np.column_stack([np.ones(len(b)),(bb-mu)/sd])
def solve(a,b,target,alpha=10.):
    # Fixed modest shrinkage for low-dimensional statistical nuisance fit.
    k=a.T@a+np.eye(a.shape[1])*alpha;k[0,0]-=alpha
    return b@np.linalg.solve(k,a.T@target)
def single_factor(x,y,Z,folds,scheme,repeat):
    rx=np.full(len(y),np.nan);ry=rx.copy();p0=rx.copy();p1=rx.copy();p2=rx.copy()
    for f in folds[(folds.scheme==scheme)&(folds.repeat==repeat)].itertuples():
        tr=np.asarray(f.train_pos,int);va=np.asarray(f.valid_pos,int)
        tr=tr[np.isfinite(x[tr])];va=va[np.isfinite(x[va])]
        if len(tr)<30 or not len(va) or np.std(x[tr])<1e-10:continue
        a,b=prep(Z[tr],Z[va])
        yy=y[tr];mu=x[tr].mean();sd=x[tr].std()
        u=np.clip((x[tr]-mu)/sd,-6,6);v=np.clip((x[va]-mu)/sd,-6,6)
        pred=solve(a,b,np.column_stack([x[tr],yy]))
        rx[va]=x[va]-pred[:,0];ry[va]=y[va]-pred[:,1];p0[va]=pred[:,1]
        p1[va]=solve(np.column_stack([a,u]),np.column_stack([b,v]),yy)
        p2[va]=solve(np.column_stack([a,u,u*u]),np.column_stack([b,v,v*v]),yy)
    good=np.isfinite(p0)&np.isfinite(p1)&np.isfinite(p2)
    if good.sum()<30:return rx,ry,dict(n_cond=int(good.sum()),rho_cond=np.nan,delta_linear=np.nan,delta_nonlinear=np.nan)
    den=np.square(y[good]-y[good].mean()).sum()
    sse=lambda p:np.square(y[good]-p[good]).sum()
    return rx,ry,dict(n_cond=int(good.sum()),rho_cond=rho(rx,ry),delta_linear=float((sse(p0)-sse(p1))/den) if den>0 else np.nan,delta_nonlinear=float((sse(p0)-sse(p2))/den) if den>0 else np.nan)

def uncertainty(a,b,school,instrument,theta,seed=42,B=299):
    """Approximate cluster bootstrap and stratified residual permutation.
    Fit is held fixed, strata are coarse, and exchangeability is not guaranteed.
    """
    good=np.isfinite(a)&np.isfinite(b)
    a=np.asarray(a)[good];b=np.asarray(b)[good];school=np.asarray(school,dtype=str)[good];instrument=np.asarray(instrument,dtype=str)[good];theta=np.asarray(theta,float)[good]
    if len(a)<40 or np.std(a)<1e-10 or np.std(b)<1e-10:return dict(ci_low=np.nan,ci_high=np.nan,perm_p=np.nan,schools=0,permutable_fraction=np.nan)
    rng=np.random.default_rng(seed)
    groups=[np.flatnonzero(school==k) for k in np.unique(school)]
    boot=[]
    # Bootstrap sampling schools, not clips or repeated CV rows.
    if len(groups)>=5:
        for _ in range(B):
            ix=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
            boot.append(rho(a[ix],b[ix]))
    ar=rankdata(a);br=rankdata(b);ar=(ar-ar.mean())/ar.std();br=(br-br.mean())/br.std()
    obs=abs(np.mean(ar*br))
    bins=np.digitize(theta,[-1,0,1]);bins[~np.isfinite(theta)]=4
    keys=np.array([s+'|'+i+'|'+str(t) for s,i,t in zip(school,instrument,bins)])
    strata=[np.flatnonzero(keys==k) for k in np.unique(keys)]
    movable=sum(len(ix) for ix in strata if len(ix)>1)/len(a)
    exceed=0
    if movable>=.5:
        for _ in range(B):
            p=br.copy()
            for ix in strata:
                if len(ix)>1:p[ix]=rng.permutation(br[ix])
            exceed+=abs(np.mean(ar*p))>=obs-1e-12
    finite=np.asarray(boot,float);finite=finite[np.isfinite(finite)]
    low,high=np.quantile(finite,[.025,.975]) if len(finite)>=30 else (np.nan,np.nan)
    return dict(ci_low=float(low),ci_high=float(high),perm_p=(1+exceed)/(B+1) if movable>=.5 else np.nan,schools=len(groups),permutable_fraction=movable)

def analyze(X,registry,meta,clips,y,anchor,folds,B=299):
    """All X measurements: raw and matched-support conditional signals.
    Repeated CV used as discovery, primary uncertainty uses school repetition 0.
    """
    Z=design(meta,clips).to_numpy(float);Y=np.asarray(y,float)
    # A second nuisance contract controls theta and instrument only. This
    # distinguishes exposure/duration contributions from features redundant
    # with the stronger full screening baseline.
    tz=meta[THETAS].copy()
    for k in THETAS:tz[k+'_sq']=tz[k]**2
    tz['instrument_wj4']=meta.instrument.eq('wj4').astype(float)
    T=tz.to_numpy(float)
    residual=anchor.school_residual.to_numpy(float)
    lo,hi=np.quantile(residual,[.2,.8])
    school=meta.school_id.fillna('UNKNOWN').astype(str).to_numpy()
    ins=meta.instrument.astype(str).to_numpy();theta=meta[THETAS].mean(axis=1).to_numpy(float)
    rows=[];group_rows=[];res_x={};res_y={}
    # One independent pooled student and school repeat, not 100 copies of each student.
    with threadpool_limits(limits=1):
        for j,k in enumerate(tqdm(X.columns,desc='Explanatory factors')):
            v=X[k].to_numpy(float);ok=np.isfinite(v)
            info=dict(factor=k,n=int(ok.sum()),pearson_y=pearson(v,Y),spearman_y=rho(v,Y),rho_m90_student=rho(v,anchor.student_residual),rho_m90_school=rho(v,anchor.school_residual))
            _,_,theta_info=single_factor(v,Y,T,folds,'school',0)
            info['school_theta_only_rho']=theta_info['rho_cond']
            info['school_theta_only_delta_nonlinear']=theta_info['delta_nonlinear']
            low=ok&(residual<=lo);high=ok&(residual>=hi)
            sd=np.nanstd(v) if ok.any() else np.nan
            info['residual_tail_effect']=float((v[high].mean()-v[low].mean())/sd) if low.sum()>=15 and high.sum()>=15 and sd>1e-8 else np.nan
            info['tail_n_low']=int(low.sum());info['tail_n_high']=int(high.sum())
            for scheme in ('student','school'):
                a,b,m=single_factor(v,Y,Z,folds,scheme,0)
                info.update({scheme+'_'+n:t for n,t in m.items()})
                if scheme=='school':
                    res_x[k]=a;res_y[k]=b
                    info.update(uncertainty(a,b,school,ins,theta,seed=42+j,B=B))
                    vals=[]
                    for group in np.unique(school):
                        ix=school==group;r=rho(a[ix],b[ix],min_n=12)
                        if np.isfinite(r):vals.append(r)
                        group_rows.append(dict(factor=k,group_type='school',group=group,n=int(np.sum(ix&np.isfinite(a)&np.isfinite(b))),rho=r))
                    sign=np.sign(m['rho_cond'])
                    info['school_sign_agreement']=float(np.mean(np.sign(vals)==sign)) if vals and np.isfinite(sign) else np.nan
                    info['schools_evaluable']=len(vals)
                    for group in np.unique(ins):
                        ix=ins==group
                        group_rows.append(dict(factor=k,group_type='instrument',group=group,n=int(np.sum(ix&np.isfinite(a)&np.isfinite(b))),rho=rho(a[ix],b[ix],min_n=20)))
            # Within-school centered raw association (diagnostic contextual control).
            frame=pd.DataFrame({'x':v,'y':Y,'school':school}).dropna()
            if len(frame):
                a=frame.x-frame.groupby('school').x.transform('mean')
                b=frame.y-frame.groupby('school').y.transform('mean')
                info['within_school_rho']=rho(a,b)
            else:info['within_school_rho']=np.nan
            rows.append(info)
    result=pd.DataFrame(rows).merge(registry,on='factor',validate='one_to_one')
    result['perm_q_bh']=bh(result.perm_p)
    return result,pd.DataFrame(group_rows),pd.DataFrame(res_x,index=X.index),pd.DataFrame(res_y,index=X.index)
