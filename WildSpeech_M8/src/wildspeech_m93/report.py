"""Private scientific atlas, phenotype stability, evidence synthesis and figures."""
from pathlib import Path
import json
import numpy as np,pandas as pd
import matplotlib.pyplot as plt,seaborn as sns
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score,silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from wildspeech_m84.reference import THETAS
from wildspeech_m84.data import atomic_json
from wildspeech_m91.workspace import save
from .statistics import rho

class Atlas:
    def __init__(self,paths):
        self.R=paths['20_RESULTS'];self.P=paths['30_REPORTS'];self.F=self.P/'figures';self.F.mkdir(exist_ok=True)
        self.index=[];sns.set_theme(style='whitegrid',palette='colorblind')
    def fig(self,name,caption):
        plt.tight_layout();plt.savefig(self.F/(name+'.png'),dpi=150,bbox_inches='tight');plt.close()
        self.index.append(dict(figure=name,interpretation=caption))
    def table(self,name,t):save(t,self.R/(name+'_PRIVATE.parquet'));return t
    def target(self,meta,anchor):
        d=meta[THETAS].join(anchor)
        self.table('target_summary',d.groupby('instrument').outcome.agg(['count','mean','std','min','median','max']).reset_index())
        self.table('school_outcome_diagnostic',d.groupby(['instrument','school_id']).outcome.agg(['count','mean','std']).reset_index())
        mu=d.outcome.mean();sst=((d.outcome-mu)**2).sum()
        g=d.groupby('school_id').outcome.agg(['size','mean'])
        fractions=dict(between_school=float((g['size']*(g['mean']-mu)**2).sum()/sst),min=float(d.outcome.min()),max=float(d.outcome.max()),n_unique=int(d.outcome.nunique()),min_frequency=int(d.outcome.eq(d.outcome.min()).sum()),max_frequency=int(d.outcome.eq(d.outcome.max()).sum()))
        atomic_json(self.R/'target_structure_PRIVATE.json',fractions)
        plt.figure(figsize=(9,5));sns.histplot(data=d,x='outcome',hue='instrument',stat='density',common_norm=False,element='step');self.fig('01_target_distribution','Observed score distribution by outcome instrument; extrema are not proven test floors/ceilings.')
        plt.figure(figsize=(9,5));sns.boxplot(data=d,x='school_id',y='outcome');plt.xticks(rotation=45);self.fig('02_outcome_school','Institutional variation, diagnostic only.')
        plt.figure(figsize=(7,5));sns.scatterplot(data=d,x='school_baseline',y='outcome',hue='instrument',alpha=.6);lo=d.outcome.min();hi=d.outcome.max();plt.plot([lo,hi],[lo,hi],'k--');self.fig('03_baseline_compression','Mean repeated school OOF prediction versus outcome, not fold-pooled R².')
        plt.figure(figsize=(8,4));sns.histplot(data=d,x='school_residual',hue='instrument',element='step');self.fig('04_residual_distribution','Residual after M90 screening-only school OOF prediction.')
        curves=[]
        for k in THETAS:
            b=d[[k,'outcome','instrument','school_residual']].dropna()
            if b[k].nunique()<2:continue
            b['bin']=pd.qcut(b[k],5,duplicates='drop').astype(str)
            s=b.groupby(['instrument','bin'],as_index=False).agg(theta=(k,'mean'),outcome=('outcome','mean'),outcome_sd=('outcome','std'),residual=('school_residual','mean'),n=(k,'size'));s['factor']=k;curves.append(s)
            plt.figure(figsize=(8,5));sns.scatterplot(data=b,x=k,y='outcome',hue='instrument',alpha=.35);sns.lineplot(data=s.sort_values('theta'),x='theta',y='outcome',hue='instrument',legend=False,marker='o');self.fig('05_'+k,'Screening score and binned outcome relationship, descriptive.')
            plt.figure(figsize=(8,4));sns.lineplot(data=s.sort_values('theta'),x='theta',y='outcome_sd',hue='instrument',marker='o');self.fig('06_variance_'+k,'Conditional outcome SD by theta bin; uncertainty includes unobserved factors.')
        self.table('theta_response_curves',pd.concat(curves,ignore_index=True))
        for i,a in enumerate(THETAS):
            for b in THETAS[i+1:]:
                q=d[[a,b,'outcome']].dropna()
                if q[a].nunique()<2 or q[b].nunique()<2:continue
                q['a']=pd.qcut(q[a],4,duplicates='drop').astype(str);q['b']=pd.qcut(q[b],4,duplicates='drop').astype(str)
                mean=q.pivot_table(index='a',columns='b',values='outcome',aggfunc='mean')
                n=q.pivot_table(index='a',columns='b',values='outcome',aggfunc='size')
                plt.figure(figsize=(9,6));sns.heatmap(mean.where(n>=5),annot=True,fmt='.1f',cmap='viridis');self.fig('07_interaction_'+a+'_'+b,'Joint screening profile, bins with >=5 students; descriptive.')
        return fractions
    def quality(self,c,blocks,availability):
        if 'm811_status' in c:
            d=c.assign(failure=c.get('m811_failure',pd.Series('UNKNOWN',index=c.index)).fillna('NONE'))
            fail=d.groupby(['instrument','task','m811_status','failure'],dropna=False).size().rename('n').reset_index()
            self.table('event_failure_atlas',fail)
            q=d.groupby(['instrument','task']).m811_status.agg(lambda v:v.eq('VALID').mean()).reset_index(name='valid_fraction')
            plt.figure(figsize=(9,4));sns.barplot(data=q,x='task',y='valid_fraction',hue='instrument');self.fig('08_event_coverage','M811 VALID status, not human-verified localization.')
        q=availability.groupby('family',as_index=False)[['train_fraction','test_fraction']].median()
        self.table('family_coverage',q)
        plt.figure(figsize=(9,max(4,len(q)*.4)));sns.heatmap(q.set_index('family'),annot=True,fmt='.2f',vmin=0,vmax=1);self.fig('09_factor_coverage','Median factor availability among eligible students; no test labels used.')
    def matching(self,pairs,examples,detail,table):
        self.table('matched_pairs_diagnostic',pairs);self.table('large_gap_examples_diagnostic',examples);self.table('matched_shared_item_details_diagnostic',detail)
        if len(pairs):
            plt.figure(figsize=(7,4));sns.scatterplot(data=pairs,x='theta_distance',y=pairs.gap.abs(),hue='instrument');self.fig('10_match_quality','Outcome-blind matching; large outcome gaps revealed after construction.')
            plt.figure(figsize=(7,4));sns.histplot(data=pairs,x='item_jaccard');self.fig('11_exposure_overlap','Shared item-key overlap for matched pairs.')
        p=table.dropna(subset=['pair_rho']).sort_values('pair_rho',key=lambda x:x.abs(),ascending=False).head(20)
        if len(p):
            plt.figure(figsize=(11,7));sns.barplot(data=p.sort_values('pair_rho'),x='pair_rho',y='factor');plt.axvline(0,color='k');self.fig('12_matched_factors','Correlation of within-pair factor differences with M90 school residual differences.')
    def item(self,items,rel,strata):
        for n,t in [('item_registry_diagnostic',items),('item_associations_diagnostic',rel),('correctness_strata_diagnostic',strata)]:self.table(n,t)
        for task,b in items.groupby('task'):
            plt.figure(figsize=(8,5));sns.scatterplot(data=b,x='theta_discrimination',y='residual_discrimination',hue='instrument',size='students');plt.axhline(0,color='k');self.fig('13_discrimination_'+task,'Observed training correctness versus theta and outcome residual; no causal or test-time correctness claim.')
        q=rel[(rel.instrument=='wj4')&(rel.task=='sentence_repetition')&(rel.target=='residual')].copy()
        if len(q):
            keys={k:f'item_{i:02d}' for i,k in enumerate(sorted(q.key.unique()))};q['item']=q.key.map(keys)
            mat=q.pivot(index='feature',columns='item',values='conditional_rho')
            plt.figure(figsize=(10,max(5,len(mat)*.28)));sns.heatmap(mat,cmap='vlag',center=0,vmin=-.4,vmax=.4);self.fig('14_shared_sentence_items','WJ-IV-group shared-item conditional associations; each row of underlying analysis is a student/item aggregate.')
        if len(strata):
            t=strata.groupby(['task','feature','observed_score'],as_index=False).conditional_rho.median()
            self.table('correctness_strata_summary_diagnostic',t)
    def evidence(self,X,table,anchor):
        q=table.dropna(subset=['school_rho_cond']).sort_values('school_rho_cond',key=lambda a:a.abs(),ascending=False).head(30)
        if len(q):
            plt.figure(figsize=(11,10));sns.barplot(data=q.sort_values('school_rho_cond'),x='school_rho_cond',y='factor',hue='family',dodge=False);plt.legend(fontsize=8);self.fig('15_conditional_factor_map','School cross-fitted partial Spearman associations; exploratory.')
            plt.figure(figsize=(8,6));sns.scatterplot(data=table,x='spearman_y',y='school_rho_cond',hue='role',alpha=.55);plt.axhline(0,color='k');plt.axvline(0,color='k');self.fig('16_raw_vs_conditional','Separate raw screening-related signal from conditional signal.')
            plt.figure(figsize=(8,6));sns.scatterplot(data=table,x='student_rho_cond',y='school_rho_cond',hue='role',alpha=.5);plt.axhline(0,color='k');plt.axvline(0,color='k');self.fig('17_student_vs_school','Stability across frozen student/school schemes, first repeat.')
            plt.figure(figsize=(8,5));sns.scatterplot(data=table,x='school_delta_linear',y='school_delta_nonlinear',hue='role',alpha=.5);plt.axhline(0,color='k');plt.axvline(0,color='k');self.fig('18_nonlinear_gain','Matched observed-support single-factor incremental R² using fixed linear/quadratic nuisance model; not global CatBoost gain.')
        rows=[]
        eligible=q[q.factor.isin(X.columns)].head(16)
        for r in eligible.itertuples():
            d=pd.DataFrame({'x':X[r.factor],'y':anchor.outcome,'residual':anchor.school_residual}).dropna()
            if len(d)<30 or d.x.nunique()<3:continue
            d['bin']=pd.qcut(d.x,5,duplicates='drop').astype(str)
            z=d.groupby('bin',as_index=False).agg(value=('x','mean'),outcome=('y','mean'),residual=('residual','mean'),sd=('y','std'),n=('y','size')).sort_values('value')
            z['factor']=r.factor;rows.append(z)
            plt.figure(figsize=(8,4));sns.lineplot(data=z,x='value',y='residual',marker='o');plt.axhline(0,color='k');self.fig('19_curve_'+str(len(rows)).zfill(2),r.factor+' versus M90 school residual; selected for descriptive visualization only.')
        if rows:self.table('factor_response_curves_diagnostic',pd.concat(rows,ignore_index=True))
        if len(eligible)>1:
            plt.figure(figsize=(11,9));sns.heatmap(X[eligible.factor.tolist()].corr(method='spearman'),center=0,cmap='vlag',vmin=-1,vmax=1);self.fig('20_factor_redundancy','Correlations among exploratory leading factors, not feature-selection input.')
    def finish(self):
        pd.DataFrame(self.index).to_csv(self.P/'figure_index.csv',index=False)

def phenotype(X,registry,meta,anchor,atlas):
    """Outcome-free low-dimensional grouping on predeclared skill proxy axes.
    Full-training clustering is purely descriptive. Assess subsample stability.
    """
    axes={}
    for t in THETAS:axes[t]=X[t]
    # Explicit orientation. Do not pretend acoustic confidence is a validated skill.
    for family,patterns,direction in [('phonetic_precision',['child_phone_edit_rate_mean','child_phone_weighted_edit_rate_mean'],-1),('word_recall',['word_word_coverage_mean','word_word_lcs_ratio_mean'],1),('consistency',['child_phone_edit_rate_std'],-1),('complexity_resilience',['word_word_coverage_slope_chars','word_word_lcs_ratio_slope_chars'],1)]:
        cols=[k for k in X if any(k.endswith(p) for p in patterns)]
        if cols:
            z=X[cols].copy()
            for k in z:
                z[k]=(z[k]-z[k].mean())/max(1e-8,z[k].std()) if z[k].notna().sum()>1 else np.nan
            axes[family]=direction*z.mean(axis=1)
    A=pd.DataFrame(axes,index=X.index)
    keep=A.columns[A.notna().mean()>=.3]
    A=A[keep]
    if A.shape[1]<2:return pd.DataFrame(),pd.DataFrame()
    M=StandardScaler().fit_transform(SimpleImputer(strategy='median',add_indicator=True).fit_transform(A))
    rng=np.random.default_rng(42);results=[];labels={}
    for k in (2,3,4):
        m=KMeans(n_clusters=k,n_init=20,random_state=42).fit(M)
        if len(np.unique(m.labels_))<2:continue
        ari=[]
        for j in range(40):
            ix=rng.choice(len(M),size=int(.8*len(M)),replace=False)
            mm=KMeans(n_clusters=k,n_init=10,random_state=42+j).fit(M[ix]);ari.append(adjusted_rand_score(m.labels_,mm.predict(M)))
        results.append(dict(k=k,silhouette=silhouette_score(M,m.labels_),median_ari=float(np.median(ari)),min_cluster=int(np.bincount(m.labels_).min())))
        labels[k]=m.labels_
    diag=pd.DataFrame(results)
    if diag.empty:return diag,pd.DataFrame()
    # No outcome-dependent k selection.  If every solution contains a tiny
    # cluster, report the diagnostics but do not manufacture a phenotype.
    valid=diag[(diag.min_cluster>=25)&(diag.median_ari>=.75)].copy()
    if valid.empty:
        atlas.table('phenotype_stability_diagnostic',diag)
        return diag,pd.DataFrame()
    best=int(valid.assign(criterion=valid.silhouette*valid.median_ari).sort_values('criterion',ascending=False).k.iloc[0])
    profiles=A.join(anchor[['outcome','school_residual','instrument','school_id']]);profiles['cluster']=labels[best]
    atlas.table('phenotype_stability_diagnostic',diag)
    atlas.table('phenotype_profiles_diagnostic',profiles.reset_index())
    centers=profiles.groupby('cluster')[list(A)].mean()
    z=(centers-A.mean())/A.std().replace(0,np.nan)
    plt.figure(figsize=(8,5));sns.heatmap(z,center=0,cmap='vlag',annot=True,fmt='.1f');atlas.fig('21_skill_profiles','Outcome-free exploratory groups; proxy axes, not clinical phenotypes.')
    plt.figure(figsize=(7,4));sns.boxplot(data=profiles,x='cluster',y='school_residual');atlas.fig('22_profile_residuals','Retrospective outcome residual distributions, not independent validation.')
    return diag,profiles

def classify_registry(t):
    """Assign transparent tiers without treating correlated diagnostics as replications."""
    t=t.copy()
    t['direction_stable']=np.sign(t.student_rho_cond).eq(np.sign(t.school_rho_cond))
    t['pair_agrees']=np.sign(t.pair_rho).eq(np.sign(t.school_rho_cond))
    t['conditional_ci_excludes_zero']=(t.ci_low>0)|(t.ci_high<0)
    t['test_ready']=t.test_available.fillna(False)&t.role.eq('candidate')
    t['reliability_ok']=(t.paired_students.fillna(0)>=50)&(t.split_half_rho.fillna(-np.inf)>=.20)
    t['multiplicity_ok']=(t.perm_q_bh.fillna(1)<=.10)&(t.pair_q_bh.fillna(1)<=.10)
    t['evidence_count']=(t.direction_stable.astype(int)+t.pair_agrees.astype(int)+t.conditional_ci_excludes_zero.astype(int)+(t.school_delta_nonlinear>0).astype(int)+(t.school_sign_agreement>=.6).astype(int))
    lead=t.test_ready&(t.school_n_cond>=100)&(t.test_fraction>=.8)&(t.evidence_count>=4)&(t.school_rho_cond.abs()>=.1)
    priority=lead&t.reliability_ok&t.multiplicity_ok&(t.school_delta_nonlinear>0)
    t['statistical_gate']=priority
    t['promotion_gate']=priority
    t['tier']=np.select(
        [t.role.eq('oracle'),t.role.eq('diagnostic'),t.role.eq('control'),~t.test_ready,priority,lead],
        ['ORACLE_ONLY','DIAGNOSTIC_ONLY','CONTROL','UNVERIFIED_TEST','PRIORITY_HYPOTHESIS','EXPLORATORY_LEAD'],
        default='EXPLORATORY')
    return t

def synthesize(stats,availability,reliability,pair,registry,paths,issues,contract,confirmation=None):
    t=stats.merge(availability,on='factor',how='left',validate='one_to_one').merge(reliability,on='factor',how='left',validate='one_to_one').merge(pair,on='factor',how='left',validate='one_to_one')
    t=classify_registry(t)
    # Statistical convergence alone is an exploratory lead.  Final promotion
    # additionally requires a positive, stable school-disjoint block result.
    t['predictive_gate']=False
    if confirmation is not None and len(confirmation):
        arm={'complexity':'cpu_complexity','exposure':'cpu_exposure','child':'cpu_child','task_phone':'cpu_linguistic','word':'cpu_linguistic'}
        school=confirmation[confirmation.scheme.eq('school')].set_index('model')
        passed={name:bool(name in school.index and school.loc[name,'repeats']>=10 and school.loc[name,'matched_delta']>0 and school.loc[name,'win_rate']>=.6) for name in set(arm.values())}
        t['predictive_gate']=t.family.map(lambda f:passed.get(arm.get(f,''),False))
    t['promotion_gate']=t.statistical_gate&t.predictive_gate
    t.loc[t.tier.eq('PRIORITY_HYPOTHESIS')&~t.promotion_gate,'tier']='EXPLORATORY_LEAD'
    t=t.sort_values(['test_ready','evidence_count','school_rho_cond'],ascending=[False,False,False],key=lambda s:s.abs() if s.name=='school_rho_cond' else s)
    R=paths['20_RESULTS'];P=paths['30_REPORTS'];save(t,R/'X_FACTOR_REGISTRY_PRIVATE.parquet')
    fam=t.groupby(['family','role'],as_index=False).agg(factors=('factor','size'),test_ready=('test_ready','sum'),reliable=('reliability_ok','sum'),promoted=('promotion_gate','sum'),median_abs_rho=('school_rho_cond',lambda x:x.abs().median()),max_abs_rho=('school_rho_cond',lambda x:x.abs().max()),median_increment=('school_delta_nonlinear','median'))
    save(fam,R/'factor_family_summary_PRIVATE.parquet')
    priority=t[t.tier.eq('PRIORITY_HYPOTHESIS')].head(25)
    leads=t[t.tier.eq('EXPLORATORY_LEAD')].head(25)
    columns=['factor','family','tier','n','test_fraction','spearman_y','school_rho_cond','ci_low','ci_high','perm_q_bh','pair_rho','pair_q_bh','school_delta_nonlinear','split_half_rho','statistical_gate','predictive_gate','promotion_gate']
    report=['# M93 — Student Outcome Factor Discovery (PRIVATE)','## Research question','Which measurable variables explain differences in later reading outcomes beyond screening? Associations, not causal effects.','## Data contract',json.dumps(contract,indent=2),'## Priority hypotheses passing all gates',priority[columns].to_markdown(index=False),'## Exploratory leads requiring independent confirmation',leads[columns].to_markdown(index=False),'## Family evidence',fam.to_markdown(index=False),'## Highest-ranked exploratory measurements',t[columns].head(35).to_markdown(index=False),'## Measurement blockers',*(issues or ['No additional input blockers recorded.']),'## Methodological boundaries','School is diagnostic only. Outcome-blind matching followed by illustrative large-gap selection. Evidence-count components are correlated diagnostics, not independent replications. M90 residual averaged across repeats is descriptive; statistical factor models refit within first frozen student/school repetition. Cluster bootstrap holds nuisance fits fixed; stratified permutation is approximate and BH correction exploratory. No independent audit. Item-level tables use task/target BH correction but remain exploratory. Item difficulty proxies reflect exposure and ability selection. Timing is not validated latency. Child localization is heuristic; random segments can contain child speech. No clinical or causal interpretations. Test coverage is availability, not predictive utility.']
    if confirmation is not None:report+=['## Compact predictive confirmation',confirmation.to_markdown(index=False),'Models use only fixed static blocks or outer-training-only selection; no global association table enters training.']
    (P/'M93_RESEARCH_REPORT_PRIVATE.md').write_text('\n\n'.join(report),encoding='utf-8')
    atomic_json(P/'M93_RESULTS.json',dict(status='EXPLORATORY_COMPLETE',n_factors=len(t),n_test_ready=int(t.test_ready.sum()),priority_hypotheses=priority.factor.tolist(),exploratory_leads=leads.factor.tolist(),issues=issues,contract=contract,confirmation=confirmation is not None))
    return t,fam
