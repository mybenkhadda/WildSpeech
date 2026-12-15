"""Outcome-blind matched students, item-level and error-severity intelligence."""
import numpy as np,pandas as pd
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm
from wildspeech_m84.reference import THETAS
from wildspeech_m84.data import TASKS
from .statistics import rho,bh

def match_students(meta,c,within_school=True,max_distance=1.0,min_jaccard=.25):
    """Greedy non-overlapping outcome-blind matches, exact instrument and
    missing-theta pattern; optional exact school, recording rate.
    Distance on standardized theta + exposure overlap. No Y input.
    """
    ids=meta.index.astype(str).to_numpy()
    raw=meta[THETAS].to_numpy(float);ok=np.isfinite(raw)
    sd=np.nanstd(raw,axis=0);sd[~np.isfinite(sd)|(sd<1e-8)]=1
    keys=c.groupby('subject_id').key.agg(set).to_dict()
    school=meta.school_id.fillna('UNKNOWN').astype(str).to_numpy()
    instrument=meta.instrument.astype(str).to_numpy()
    rate=meta.original_sample_rate.astype(str).to_numpy()
    edges=[]
    for i in range(len(ids)):
        for j in range(i+1,len(ids)):
            if instrument[i]!=instrument[j] or rate[i]!=rate[j] or (within_school and school[i]!=school[j]):continue
            if not np.array_equal(ok[i],ok[j]) or ok[i].sum()<2:continue
            d=float(np.sqrt(np.mean(((raw[i,ok[i]]-raw[j,ok[i]])/sd[ok[i]])**2)))
            if d>max_distance:continue
            a=keys.get(ids[i],set());b=keys.get(ids[j],set())
            jac=len(a&b)/len(a|b) if a|b else 0.
            if jac<min_jaccard:continue
            edges.append((d+.5*(1-jac),d,-jac,i,j))
    used=set();rows=[]
    for cost,d,nj,i,j in sorted(edges):
        if i in used or j in used:continue
        used.update([i,j])
        rows.append(dict(a=ids[i],b=ids[j],theta_distance=d,item_jaccard=-nj,cost=cost,instrument=instrument[i],school_a=school[i],school_b=school[j],within_school=within_school))
    return pd.DataFrame(rows,columns=['a','b','theta_distance','item_jaccard','cost','instrument','school_a','school_b','within_school'])

def pair_evidence(pairs,X,y,anchor,B=499,progress=False,label='Matched factors'):
    """Do not select pairs using outcomes for statistical comparisons.
    Outcome gaps are attached only after match construction.
    Cluster-level sign flips are approximate and exploratory.

    The implementation is vectorized over permutations, but intentionally keeps
    the original statistic and deterministic per-factor seeds.  Keeping this in
    the tested module (rather than an edited notebook cell) makes the artifact
    contract describe the code that produced the results.
    """
    p=pairs.copy();p['gap']=p.a.map(y)-p.b.map(y)
    p['residual_gap']=p.a.map(anchor.school_residual)-p.b.map(anchor.school_residual)
    # Illustrative large-gap pairs separately, never the inference sample.
    examples=p.assign(abs_gap=p.gap.abs()).sort_values('abs_gap',ascending=False).head(30)
    A=X.reindex(p.a.to_numpy()).to_numpy(dtype=float)
    Z=X.reindex(p.b.to_numpy()).to_numpy(dtype=float)
    D=A-Z
    gaps=p.gap.to_numpy(float);residual_gaps=p.residual_gap.to_numpy(float)
    scales=X.std(axis=0).to_numpy(float)
    clusters=p.school_a.to_numpy() if len(p) and p.within_school.all() else np.arange(len(p))
    rows=[]
    iterator=tqdm(X.columns,desc=label,total=X.shape[1],dynamic_ncols=True,disable=not progress)
    with threadpool_limits(limits=1):
        for j,k in enumerate(iterator):
            d=D[:,j];ok=np.isfinite(d)&np.isfinite(residual_gaps);n=int(ok.sum())
            result=dict(factor=k,n_pairs=n,pair_rho=np.nan,pair_raw_rho=np.nan,pair_effect=np.nan,pair_p=np.nan)
            if n<15:
                rows.append(result);continue
            dd=d[ok];gg=residual_gaps[ok];raw=gaps[ok]
            result['pair_rho']=rho(dd,gg,15);result['pair_raw_rho']=rho(dd,raw,15)
            scale=scales[j]
            if np.isfinite(scale) and scale>1e-8:result['pair_effect']=float(np.mean(dd*np.sign(gg))/scale)
            # For same-school pairs, flip at school level to retain dependence.
            _,group_index=np.unique(clusters[ok],return_inverse=True)
            n_groups=int(group_index.max())+1
            if n_groups>=5:
                contributions=np.bincount(group_index,weights=dd*gg,minlength=n_groups)
                observed=abs(contributions.sum());rng=np.random.default_rng(93+j)
                signs=rng.integers(0,2,size=(B,n_groups),dtype=np.int8)*2-1
                permuted=np.abs(signs@contributions)
                hits=np.count_nonzero(permuted>=observed-1e-12*n)
                result['pair_p']=(1+hits)/(B+1)
            rows.append(result)
    result=pd.DataFrame(rows);result['pair_q_bh']=bh(result.pair_p)
    return p,examples,result

def residualize(a,Z):
    Z=np.column_stack([np.ones(len(a)),Z])
    return a-Z@np.linalg.lstsq(Z,a,rcond=None)[0]

def item_atlas(c,anchor,blocks,min_n=50):
    """One row per student/item, not one independent outcome per clip.
    Observed correctness is only a research target/stratum, never test feature.
    """
    z=c.copy()
    z['outcome']=z.subject_id.map(anchor.outcome)
    z['residual']=z.subject_id.map(anchor.school_residual)
    # Empirical item success, leave student's own responses out of item prior.
    q=z.dropna(subset=['item_score'])
    by=q.groupby('key').item_score.agg(['sum','count'])
    own=q.groupby(['subject_id','key']).item_score.agg(['sum','count'])
    idx=pd.MultiIndex.from_frame(z[['subject_id','key']])
    totals=z.key.map(by['sum']).fillna(0).to_numpy(float);counts=z.key.map(by['count']).fillna(0).to_numpy(float)
    so=own['sum'].reindex(idx).fillna(0).to_numpy(float);no=own['count'].reindex(idx).fillna(0).to_numpy(float)
    # Fixed neutral prior avoids own-label leakage into prior; descriptive only.
    z['loo_item_success']=(totals-so+8*.5)/(counts-no+8)
    z['unexpected_correctness']=z.item_score-z.loo_item_success
    factors=['item_score','duration_sec']+list(dict.fromkeys(k for g in blocks.values() for k in g if k in z))
    item=[];relations=[];strata=[]
    for key,b in z.groupby('key'):
        task=str(b.task.iloc[0]);theta=task+'_theta'
        cols=list(dict.fromkeys(factors+['outcome','residual',theta,'unexpected_correctness']))
        u=b.groupby('subject_id')[cols].mean(numeric_only=True)
        item.append(dict(key=key,instrument=b.instrument.iloc[0],task=task,n_clips=len(b),students=len(u),correctness=u.item_score.mean(),theta_discrimination=rho(u.item_score,u[theta],min_n),outcome_discrimination=rho(u.item_score,u.outcome,min_n),residual_discrimination=rho(u.item_score,u.residual,min_n)))
        for feature in factors:
            for target in ('outcome','residual'):
                # Control same-task theta and log-duration on common student support.
                cc=list(dict.fromkeys([feature,target,theta,'duration_sec']))
                v=u[cc].dropna()
                if len(v)<min_n or v[feature].nunique()<2 or v[target].nunique()<2:continue
                ctr=v[[theta]].to_numpy(float)
                if feature!='duration_sec':ctr=np.column_stack([ctr,np.log1p(v.duration_sec.clip(lower=0))])
                a=residualize(v[feature].to_numpy(float),ctr);d=residualize(v[target].to_numpy(float),ctr)
                raw=spearmanr(v[feature],v[target]);conditional=spearmanr(a,d)
                relations.append(dict(key=key,instrument=b.instrument.iloc[0],task=task,feature=feature,target=target,n=len(v),raw_rho=float(raw.statistic),conditional_rho=float(conditional.statistic),conditional_p=float(conditional.pvalue)))
            if feature in ('item_score','duration_sec'):continue
            for score in (0,1):
                # Exact observed score strata, not inferred clinical labels.
                v=b[b.item_score.eq(score)].groupby('subject_id')[[feature,'residual',theta]].mean().dropna()
                if len(v)<min_n:continue
                ctr=v[[theta]].to_numpy(float)
                a=residualize(v[feature].to_numpy(float),ctr);d=residualize(v.residual.to_numpy(float),ctr)
                conditional=spearmanr(a,d)
                strata.append(dict(key=key,task=task,feature=feature,observed_score=score,n=len(v),conditional_rho=float(conditional.statistic),conditional_p=float(conditional.pvalue)))
    # Unexpected correctness atlas: difficulty and score consistency on training students only.
    difficulty=z.groupby(['subject_id','task']).agg(n=('item_score','count'),mean_correctness=('item_score','mean'),expected=('loo_item_success','mean'),unexpected=('unexpected_correctness','mean')).reset_index()
    rel=pd.DataFrame(relations,columns=['key','instrument','task','feature','target','n','raw_rho','conditional_rho','conditional_p'])
    cond=pd.DataFrame(strata,columns=['key','task','feature','observed_score','n','conditional_rho','conditional_p'])
    if len(rel):rel['conditional_q_bh']=rel.groupby(['task','target']).conditional_p.transform(lambda s:bh(s.to_numpy()))
    else:rel['conditional_q_bh']=pd.Series(dtype=float)
    if len(cond):cond['conditional_q_bh']=cond.groupby(['task','observed_score']).conditional_p.transform(lambda s:bh(s.to_numpy()))
    else:cond['conditional_q_bh']=pd.Series(dtype=float)
    return pd.DataFrame(item),rel,cond,difficulty

def student_item_pair_details(pairs,c,anchor,blocks,limit=20):
    """Private illustrative cases, matched on outcome-blind rules before ranking gap.
    No waveforms or transcripts shared outside local workspace.
    """
    rows=[]
    cols=list(dict.fromkeys(k for v in blocks.values() for k in v if k in c))
    cols=['item_score','duration_sec']+cols
    for r in pairs.head(limit).itertuples():
        a,b=(r.a,r.b) if r.gap>=0 else (r.b,r.a)
        x=c[c.subject_id.eq(a)].groupby('key')[cols].mean()
        y=c[c.subject_id.eq(b)].groupby('key')[cols].mean()
        for key in sorted(set(x.index)&set(y.index)):
            for k in cols:
                v=x.loc[key,k];u=y.loc[key,k]
                if np.isfinite(v) and np.isfinite(u):
                    rows.append(dict(high_id=a,low_id=b,key=key,feature=k,high=v,low=u,delta=v-u,outcome_gap=abs(r.gap),theta_distance=r.theta_distance,item_jaccard=r.item_jaccard))
    return pd.DataFrame(rows,columns=['high_id','low_id','key','feature','high','low','delta','outcome_gap','theta_distance','item_jaccard'])
