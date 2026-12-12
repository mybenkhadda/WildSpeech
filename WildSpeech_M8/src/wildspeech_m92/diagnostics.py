"""Descriptive clip and shared-item research atlas. No atlas statistics enter CV."""
import numpy as np,pandas as pd
import matplotlib.pyplot as plt,seaborn as sns
from scipy.stats import spearmanr
from wildspeech_m91.workspace import save
from .conditioning import common_keys

def atlas(c,blocks,coverage,paths,data):
    R=paths['20_RESULTS'];P=paths['30_REPORTS'];F=P/'atlas_figures';F.mkdir(exist_ok=True)
    save(coverage,R/'m87_cache_status_PRIVATE.parquet')
    records=[]
    for name,cols in blocks.items():
        for (instrument,task),g in c.groupby(['instrument','task']):
            records.append(dict(family=name,instrument=instrument,task=task,eligible=len(g),usable=int(g[cols].notna().any(axis=1).sum()),fraction=g[cols].notna().any(axis=1).mean()))
    cov=pd.DataFrame(records);save(cov,R/'eligible_coverage_PRIVATE.parquet')
    plt.figure(figsize=(11,6));sns.heatmap(cov.pivot(index='family',columns=['instrument','task'],values='fraction'),annot=True,fmt='.2f',vmin=0,vmax=1);plt.tight_layout();plt.savefig(F/'eligible_coverage.png',dpi=150);plt.close()
    if 'm811_status' in c:
        g=c.assign(failure=c.get('m811_failure',pd.Series('UNKNOWN',index=c.index)).fillna('NONE'))
        fail=g.groupby(['instrument','task','m811_status','failure'],dropna=False).size().rename('n').reset_index()
        save(fail,R/'m811_failures_PRIVATE.parquet')
        gg=g.groupby(['instrument','task']).m811_status.agg(lambda v:v.eq('VALID').mean()).reset_index(name='valid_fraction')
        plt.figure(figsize=(9,5));sns.barplot(data=gg,x='task',y='valid_fraction',hue='instrument');plt.tight_layout();plt.savefig(F/'m811_valid_by_task.png',dpi=150);plt.close()
    keys=common_keys(c);w=c[c.key.isin(keys)].copy()
    # Cross-fitted M90 residuals from verified output are optional; use only
    # descriptive plots, never as predictor or supervised selection input.
    w['outcome']=w.subject_id.map(data.labels)
    cols=[k for group in blocks.values() for k in group]
    rows=[]
    for key,b in w.groupby('key'):
        theta='sentence_repetition_theta'
        for col in cols:
            x=b[[col,'item_score','outcome',theta,'subject_id']].groupby('subject_id').mean(numeric_only=True)
            for target in ['item_score','outcome']:
                z=x[[col,target,theta]].dropna()
                if len(z)<25 or z[col].nunique()<2 or z[target].nunique()<2:continue
                X=np.column_stack([np.ones(len(z)),z[theta]])
                ar=z[col]-X@np.linalg.lstsq(X,z[col],rcond=None)[0]
                br=z[target]-X@np.linalg.lstsq(X,z[target],rcond=None)[0]
                rows.append(dict(key=key,feature=col,target=target,n=len(z),rho=float(spearmanr(z[col],z[target]).statistic),partial_rho=float(spearmanr(ar,br).statistic)))
    out=pd.DataFrame(rows,columns=['key','feature','target','n','rho','partial_rho'])
    save(out,R/'shared_item_associations_DIAGNOSTIC_PRIVATE.parquet')
    if len(out):
        q=out[out.target.eq('outcome')].copy();q['item']=q.key.map({k:f'item_{i:02d}' for i,k in enumerate(keys)})
        mat=q.pivot(index='feature',columns='item',values='partial_rho')
        if not mat.empty:
            plt.figure(figsize=(10,max(5,.25*len(mat))));sns.heatmap(mat,center=0,cmap='vlag',vmin=-.4,vmax=.4);plt.tight_layout();plt.savefig(F/'item_conditional_associations.png',dpi=150);plt.close()
    return cov,out
