"""Research atlas, item structure diagnostics and paired CV reporting."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wildspeech_m84.data import atomic_json
from .assessment import normalize,COMPLEXITY
from .evaluate import metrics
from .workspace import save

def assessment_atlas(data,paths):
    R=paths['20_RESULTS'];P=paths['30_REPORTS'];F=P/'figures';F.mkdir(exist_ok=True)
    sns.set_theme(style='whitegrid');index=[]
    def plot(name,caption):
        plt.tight_layout();plt.savefig(F/(name+'.png'),dpi=150,bbox_inches='tight');plt.close();index.append(dict(figure=name,interpretation=caption))
    m=data.train_students;c=normalize(m,data.train_clips,True)
    c['score_observed']=c.item_score.notna()
    item=c.groupby(['instrument','task','key'],as_index=False).agg(n=('subject_id','size'),students=('subject_id','nunique'),success=('item_score','mean'),mean_chars=('chars','mean'),mean_words=('words','mean'),mean_duration=('duration_sec','mean'))
    rows=[]
    for k,b in c.groupby('key'):
        t=str(b.task.iloc[0])+'_theta';v=b[[t,'item_score']].dropna()
        rows.append(dict(key=k,theta_discrimination=v[t].corr(v.item_score) if len(v)>=8 and v[t].nunique()>1 and v.item_score.nunique()>1 else np.nan))
    item=item.merge(pd.DataFrame(rows),on='key',validate='one_to_one')
    save(item,R/'item_atlas_DIAGNOSTIC_PRIVATE.parquet')
    counts=pd.crosstab(c.subject_id,c.task).reindex(m.index,fill_value=0)
    counts=counts.join(m[['instrument','school_id']]);counts['outcome']=data.labels
    save(counts.reset_index(),R/'exposure_atlas_PRIVATE.parquet')
    for task,b in c.groupby('task'):
        sub=item[item.task.eq(task)]
        plt.figure(figsize=(9,5));sns.scatterplot(data=sub,x='students',y='success',hue='instrument',size='mean_chars');plot('01_item_difficulty_'+task,'Observed training correctness and item exposure; descriptive only.')
        plt.figure(figsize=(8,5));sns.scatterplot(data=sub,x='mean_chars',y='success',hue='instrument',size='students');plot('02_item_complexity_'+task,'Expected-text length and empirical item success; not a causal difficulty measure.')
        plt.figure(figsize=(8,4));sns.scatterplot(data=sub,x='success',y='theta_discrimination',hue='instrument');plot('03_item_discrimination_'+task,'Item discrimination proxy, Pearson correlation with same-task theta.')
        plt.figure(figsize=(8,4));sns.boxplot(data=counts,x='instrument',y=task);plot('04_exposure_'+task,'Number of administered items; no inferred chronology.')
        plt.figure(figsize=(8,4));sns.scatterplot(data=counts,x=task,y='outcome',hue='instrument',alpha=.5);plot('05_exposure_outcome_'+task,'Diagnostic association between item count and outcome.')
        b=b.copy();b['theta']=b[task+'_theta'];b['theta_bin']=pd.cut(b.theta,[-np.inf,-2,-1,0,1,2,np.inf]).astype(str)
        tbl=b.groupby(['instrument','theta_bin'],as_index=False).agg(mean_correct=('item_score','mean'),mean_chars=('chars','mean'),n=('key','size'))
        save(tbl,R/('theta_complexity_'+task+'_PRIVATE.parquet'))
        for field in ['mean_correct','mean_chars']:
            plt.figure(figsize=(8,4));sns.lineplot(data=tbl,x='theta_bin',y=field,hue='instrument',marker='o');plt.xticks(rotation=30);plot('06_'+field+'_'+task,'Screening-conditioned response/exposure curve; descriptive training data.')
    plt.figure(figsize=(9,5));sns.heatmap(counts[list(data.train_clips.task.unique())].sort_values(list(data.train_clips.task.unique())).T,xticklabels=False);plot('07_task_availability','Task exposure and missingness.')
    # Descriptive train/test metadata availability; no learned transform fits test.
    avail=[]
    for name,students,clips in [('train',data.train_students,data.train_clips),('test',data.test_students,data.test_clips)]:
        for task in sorted(c.task.unique()):
            avail.append(dict(split=name,task=task,n_students=len(students),exposed=clips.loc[clips.task.eq(task),'subject_id'].nunique(),clips=int(clips.task.eq(task).sum())))
    save(pd.DataFrame(avail),R/'task_availability_PRIVATE.parquet')
    pd.DataFrame(index).to_csv(P/'assessment_figure_index.csv',index=False)
    return item,counts

def report(o,choices,data,folds,paths,contract):
    R=paths['20_RESULTS'];P=paths['30_REPORTS'];F=P/'figures';F.mkdir(exist_ok=True)
    summary,rep,fm,cmp=metrics(o,folds)
    for n,t in [('model_summary',summary),('repeat_metrics',rep),('fold_metrics',fm),('paired_comparisons',cmp)]:save(t,R/(n+'_PRIVATE.parquet'))
    index=[]
    def plot(name,caption):
        plt.tight_layout();plt.savefig(F/(name+'.png'),dpi=150,bbox_inches='tight');plt.close();index.append(dict(figure=name,interpretation=caption))
    for scheme,b in summary.groupby('scheme'):
        plt.figure(figsize=(11,max(5,len(b)*.28)));sns.barplot(data=b.sort_values('r2'),x='r2',y='model');plot('10_leaderboard_'+scheme,'Pooled repeat R²; oracle arms are historical diagnostics only.')
        t=cmp[cmp.scheme.eq(scheme)&cmp.role.eq('deployable')]
        plt.figure(figsize=(10,7));sns.barplot(data=t.sort_values('delta_r2'),x='delta_r2',y='model');plt.axvline(0,color='k');plot('11_matched_gain_'+scheme,'Incremental R² vs architecture-matched screening baseline.')
        b=o[o.scheme.eq(scheme)].copy()
        p=b.groupby('subject_id')[['y_true','M90_safe_catboost','nested_selected']].mean()
        p['baseline_residual']=p.y_true-p.M90_safe_catboost;p['new_residual']=p.y_true-p.nested_selected
        p['actual_quintile']=pd.qcut(p.y_true,5,duplicates='drop')
        p['base_abs']=p.baseline_residual.abs();p['new_abs']=p.new_residual.abs()
        tail=p.groupby('actual_quintile',observed=True).agg(actual=('y_true','mean'),base_pred=('M90_safe_catboost','mean'),new_pred=('nested_selected','mean'),base_mae=('base_abs','mean'),new_mae=('new_abs','mean')).reset_index()
        tail.actual_quintile=tail.actual_quintile.astype(str);save(tail,R/('tail_'+scheme+'_PRIVATE.parquet'))
        plt.figure(figsize=(7,5));plt.scatter(p.y_true,p.M90_safe_catboost,alpha=.3,label='M90');plt.scatter(p.y_true,p.nested_selected,alpha=.3,label='M91 selected');lo=p.y_true.min();hi=p.y_true.max();plt.plot([lo,hi],[lo,hi],'k--');plt.legend();plot('12_calibration_'+scheme,'Cross-fitted actual vs predicted.')
        plt.figure(figsize=(8,4));tail.set_index('actual_quintile')[['base_mae','new_mae']].plot.bar(ax=plt.gca());plot('13_tail_'+scheme,'Retrospective actual-outcome quintiles; not deployable gates.')
        s=choices[(choices.scheme==scheme)&(choices.model=='nested_selected')].spec.value_counts()
        plt.figure(figsize=(8,4));s.plot.bar();plot('14_selection_'+scheme,'Model selected exclusively by inner CV.')
    pivot=summary.pivot(index='model',columns='scheme',values='r2')
    cmp_p=cmp.pivot(index='model',columns='scheme',values='delta_r2')
    base=pivot.loc['M90_safe_catboost'];rank=pivot.copy()
    rank['student_vs_M90']=rank.student-base.student;rank['school_vs_M90']=rank.school-base.school
    rank['oracle']=rank.index.str.startswith('oracle_')
    rank['promising']=(~rank.oracle)&(rank.student_vs_M90>=.01)&(rank.school_vs_M90>=0)
    rank=rank.reset_index().sort_values('student',ascending=False)
    save(rank,R/'ranked_candidates_PRIVATE.parquet')
    pd.DataFrame(index).to_csv(P/'evaluation_figure_index.csv',index=False)
    findings=dict(status='FULL_EXPLORATORY_COMPLETE',fold_hash=contract['fold_hash'],n_students=len(data.ids),n_folds=len(folds),n_models=o.shape[1]-7,baseline=base.to_dict(),nested_selected=pivot.loc['nested_selected'].to_dict(),promising=rank.loc[rank.promising,'model'].tolist(),historical_bytes_verified=contract['historical_bytes_verified'],m90_bytes_verified=contract['m90_bytes_verified'])
    atomic_json(P/'M91_RESULTS.json',findings)
    report=['# M9.1 Psychometric reconstruction — PRIVATE','## Run contract',json.dumps(findings,indent=2),'## OOF leaderboard',rank.to_markdown(index=False),'## Matched comparisons',cmp.to_markdown(index=False),'## Interpretation','Score-free representations use only inference-available metadata and training-fold item-score calibration. No actual held-out correctness is used for deployable features. Oracle I1–I5 use observed scores and cannot be submitted. Pseudo-ability is a model-derived proxy, not identified official IRT. No verified chronology; exposure does not prove adaptive stopping. Repeated CV is exploratory and not an independent audit. No new speech extraction.','## Decision','If nested-selected does not improve both schemes, retain M90 screening and proceed to M9.2 localization/measurement validation. Any promising individual arm requires independent confirmation before promotion.']
    (P/'M91_RESEARCH_REPORT_PRIVATE.md').write_text('\n\n'.join(report),encoding='utf-8')
    return summary,cmp,rank,findings
