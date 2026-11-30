# ================================================================
# WILDSPEECH M8.9 — ONE-CELL OUTCOME SCORE / TIER EDA
# Paste into the notebook AFTER official DATA is loaded (Section 03).
# Optional: EVIDENCE = prepared M8.7 clip-level feature frame.
# Uses TRAIN students/outcome labels ONLY. No test outcome access.
# No new ASR, no GPU training, no frozen-fold modification.
# ================================================================
from pathlib import Path
import warnings, json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats
from sklearn.mixture import GaussianMixture
from sklearn.model_selection import StratifiedKFold, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.metrics import balanced_accuracy_score, f1_score, confusion_matrix
from wildspeech_m84.reference import metadata_features

assert 'DATA' in globals(), 'Run the official DATA loading cell first.'
SEED = 42
RNG = np.random.default_rng(SEED)
TASKS = ('blending', 'deletion', 'sentence_repetition')
TIER_NAMES = ('Lower', 'Middle', 'Upper')  # descriptive, NOT diagnostic/normative
OUT = Path(globals().get('M88_ROOT', Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('/content'))) / 'M89_SCORE_TIER_EDA_PRIVATE'
OUT.mkdir(parents=True, exist_ok=True)

# ---- 1. Student-level score table: canonical official alignment ----
meta = DATA.train_students.copy()
meta.index = meta.index.astype(str)
y = pd.to_numeric(DATA.labels.reindex(meta.index), errors='coerce').rename('outcome_score')
assert meta.index.is_unique and y.index.equals(meta.index) and np.isfinite(y).all()
assert len(meta) >= 60, 'Too few labeled students for 5-fold tier comparison.'
clip = DATA.train_clips.copy()
clip['subject_id'] = clip.subject_id.astype(str)
assert set(clip.subject_id).issubset(set(meta.index))
Xref = metadata_features(clip, meta).apply(pd.to_numeric, errors='coerce')
D = Xref.copy()
D.insert(0, 'outcome_score', y)
D['instrument'] = meta['instrument'].astype('string').fillna('UNKNOWN').astype(str)
D['school_id'] = meta['school_id'].astype('string').fillna('UNKNOWN').astype(str)
D['subject_id'] = D.index

# ---- 2. Selected speech evidence pooled by student/task (optional) ----
# Deliberately small, interpretable set. Source EVIDENCE is strictly train-only.
AUDIO_COLS = [
    'duration_s', 'speech_activity_ratio', 'rms', 'silence_frac',
    'whole_blank_share', 'whole_posterior_entropy',
    'whole_phone_edit_rate', 'whole_target_logp_per_phone',
    'layer_08_09', 'layer_08_22', 'layer_10_20', 'word_coverage',
]
audio_features = []
if 'EVIDENCE' in globals() and isinstance(EVIDENCE, pd.DataFrame):
    au = EVIDENCE.copy()
    if 'split' in au.columns:
        au = au.loc[au.split.eq('train')].copy()
    au['subject_id'] = au.subject_id.astype(str)
    au = au.loc[au.subject_id.isin(meta.index)].copy()
    if 'uid' in au and au.uid.duplicated().any():
        raise RuntimeError('Duplicate speech evidence UID')
    use = [c for c in AUDIO_COLS if c in au and pd.to_numeric(au[c], errors='coerce').notna().sum() >= 30]
    for col in use:
        au[col] = pd.to_numeric(au[col], errors='coerce').replace([np.inf, -np.inf], np.nan)
    for task in TASKS:
        aa = au.loc[au.task.eq(task)]
        if aa.empty:
            continue
        for col in use:
            v = aa.groupby('subject_id')[col].median()
            new = f'audio__{task}__{col}__median'
            D[new] = v.reindex(meta.index)
            if D[new].notna().sum() >= 30 and D[new].nunique(dropna=True) > 2:
                audio_features.append(new)
    print(f'[M89 score EDA] Added {len(audio_features)} selected, task-pooled acoustic predictors.')
else:
    print('[M89 score EDA] EVIDENCE not present: metadata and clip-score EDA only.')

# ---- 3. Distribution, candidate score tiers and stability ----
score = y.to_numpy(float)
quantile_probs = np.array([1/3, 2/3])
cut = np.quantile(score, quantile_probs)
if cut[0] >= cut[1]:
    raise RuntimeError('Score distribution too discrete for three distinct quantile tiers.')
D['score_tier'] = pd.Categorical.from_codes(
    np.searchsorted(cut, score, side='right'), categories=TIER_NAMES, ordered=True)

B = 400
boot_cuts = np.array([np.quantile(RNG.choice(score, len(score), replace=True), quantile_probs)
                      for _ in range(B)])
cut_ci = np.quantile(boot_cuts, [.025, .975], axis=0)
cutoff_table = pd.DataFrame({
    'boundary': ['Lower → Middle', 'Middle → Upper'],
    'score_cut': cut,
    'bootstrap_95ci_low': cut_ci[0],
    'bootstrap_95ci_high': cut_ci[1],
})
tiers = D.groupby('score_tier', observed=True).outcome_score.agg(['size','min','median','mean','max','std']).reset_index()

# GMM tests whether the score histogram suggests natural modes. BIC can prefer
# one component: in that case the quantile tier labels remain ONLY descriptive.
gmm = []
for k in range(1, min(5, len(np.unique(score))) + 1):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        m = GaussianMixture(n_components=k, reg_covar=0.3, n_init=4,
                            random_state=SEED).fit(score.reshape(-1,1))
    gmm.append({'components':k, 'BIC':float(m.bic(score.reshape(-1,1))),
                'AIC':float(m.aic(score.reshape(-1,1)))})
gmm = pd.DataFrame(gmm)
preferred_gmm = int(gmm.loc[gmm.BIC.idxmin(),'components'])

# ---- 4. Score vs school / instrument ----
inst = D.groupby('instrument').outcome_score.agg(['size','mean','std','median','min','max']).sort_values('mean')
school = D.groupby('school_id').outcome_score.agg(['size','mean','std','median','min','max']).sort_values('mean')
by_instrument_tier = pd.crosstab(D.instrument, D.score_tier, normalize='index')
by_school_tier = pd.crosstab(D.school_id, D.score_tier, normalize='index')
def group_eta(frame, col):
    vals = frame.outcome_score.to_numpy(float)
    grand, denom = vals.mean(), float(((vals-vals.mean())**2).sum())
    terms = [(len(g),g.outcome_score.mean()) for _,g in frame.groupby(col)]
    return sum(n*(v-grand)**2 for n,v in terms)/denom if denom>0 else np.nan
eta_instr = group_eta(D,'instrument')
eta_school = group_eta(D,'school_id')

# ---- 5. Univariate relationships (feature-to-score is ASSOCIATION, not causation) ----
features = list(Xref.columns) + audio_features
assoc = []
# Descriptive within-school-and-instrument residual associations account for
# group mean shifts; they are not causality or valid predictive effect sizes.
grp = D['school_id'].astype(str) + '|' + D['instrument'].astype(str)
yres = D.outcome_score - D.groupby(grp).outcome_score.transform('mean')
for col in dict.fromkeys(features):
    v = pd.to_numeric(D[col], errors='coerce').replace([np.inf,-np.inf],np.nan)
    valid = v.notna() & y.notna()
    if valid.sum() < 35 or v[valid].nunique() < 3:
        continue
    r,p = stats.spearmanr(v[valid], y[valid])
    vres = v - v.groupby(grp).transform('mean')
    keep = valid & vres.notna()
    rw = (stats.spearmanr(vres[keep], yres[keep]).statistic
          if keep.sum() >= 35 and vres[keep].std() > 1e-9 and yres[keep].std() > 1e-9
          else np.nan)
    assoc.append({'feature':col,'family':('speech' if col.startswith('audio__') else 'screening'),
                  'n':int(valid.sum()),'missing_frac':float(1-valid.mean()),
                  'spearman_rho':float(r),'p_value':float(p),
                  'within_school_instrument_rho':float(rw) if np.isfinite(rw) else np.nan})
assoc = pd.DataFrame(assoc)
if not assoc.empty:
    # Benjamini-Hochberg descriptive FDR correction (not a model-selection rule).
    p = assoc.p_value.to_numpy()
    order = np.argsort(p)
    q = np.minimum.accumulate((p[order]*len(p)/(np.arange(len(p))+1))[::-1])[::-1]
    corrected = np.empty(len(p));corrected[order] = np.clip(q,0,1)
    assoc['bh_q_value'] = corrected
    assoc = assoc.sort_values('spearman_rho',key=lambda z:z.abs(),ascending=False).reset_index(drop=True)

# ---- 6. Are the tiers actually predictable? CROSS-VALIDATED, not in-sample ----
# Each split derives its OWN tier boundaries from y_train. No validation score
# can choose a tier threshold, feature transformation, or model parameter.
# School is used for held-out grouping ONLY; not as a predictor.
theta_cols = [f'{t}_theta' for t in TASKS if f'{t}_theta' in Xref]
# Train clip 'item_score' is NOT available for held-out/test students.
# Its pct_correct aggregates are descriptive only, never CV predictors.
# Use only metadata/clip administration fields deployable on test.
deployable_screen = [c for c in Xref.columns if not c.endswith('_pct_correct')]
sets = {'theta_only':theta_cols,
        'screening_deployable':deployable_screen}
if audio_features:
    sets['screening_plus_speech'] = deployable_screen + audio_features
schemes = {
    'student_5fold': list(StratifiedKFold(5,shuffle=True,random_state=SEED).split(
        np.arange(len(D)), np.searchsorted(cut,score,side='right'))),
}
if D.school_id.nunique() >= 5:
    schemes['school_5fold'] = list(GroupKFold(5).split(
        np.arange(len(D)),groups=D.school_id.to_numpy()))

results=[]; oof_tiers=[]
for scheme, folds in schemes.items():
    for model_name,cols in [('majority',[])] + list(sets.items()):
        actual=[]; predicted=[]
        for fold,(tr,va) in enumerate(folds):
            # Train-fold boundaries, not boundaries fitted on the full label set.
            fold_cut=np.quantile(score[tr],quantile_probs)
            if fold_cut[0] >= fold_cut[1]:
                continue
            yt=np.searchsorted(fold_cut,score[tr],side='right')
            yv=np.searchsorted(fold_cut,score[va],side='right')
            if len(np.unique(yt))<2:
                continue
            if model_name=='majority':
                classifier=DummyClassifier(strategy='most_frequent')
                xx=np.zeros((len(D),1))
                classifier.fit(xx[tr],yt)
                pred=classifier.predict(xx[va])
            else:
                xx=D[cols].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
                classifier=make_pipeline(
                    SimpleImputer(strategy='median',add_indicator=True,keep_empty_features=True),
                    StandardScaler(),
                    LogisticRegression(C=.35,max_iter=2000,random_state=SEED))
                classifier.fit(xx.iloc[tr],yt)
                pred=classifier.predict(xx.iloc[va])
            actual.extend(yv.tolist());predicted.extend(pred.tolist())
            for k,ix in enumerate(va):
                oof_tiers.append({'scheme':scheme,'model':model_name,'fold':fold,
                                  'subject_id':D.index[ix],
                                  'actual_tier':int(yv[k]),'predicted_tier':int(pred[k]),
                                  'train_boundary_low':float(fold_cut[0]),
                                  'train_boundary_high':float(fold_cut[1])})
        if actual:
            results.append({'scheme':scheme,'model':model_name,'n_eval':len(actual),
                            'balanced_accuracy':balanced_accuracy_score(actual,predicted),
                            'macro_f1':f1_score(actual,predicted,labels=[0,1,2],average='macro',zero_division=0),
                            'tier_accuracy':float(np.mean(np.array(actual)==np.array(predicted))),
                            'ordinal_tier_mae':float(np.mean(np.abs(np.array(actual)-np.array(predicted))))})
cv = pd.DataFrame(results).sort_values(['scheme','balanced_accuracy'],ascending=[True,False])
cv_preds = pd.DataFrame(oof_tiers)

# ---- 7. Diagnostic figures: actual outcome score + candidate tiers ----
fig,ax=plt.subplots(2,3,figsize=(17,10))
ax[0,0].hist(score,bins=min(32,max(12,len(np.unique(score)))),edgecolor='white',alpha=.9)
for v in cut:ax[0,0].axvline(v,color='black',ls='--',lw=1)
ax[0,0].set(title='Outcome score distribution and tertile cuts',xlabel='outcome_score',ylabel='Students')
ax[0,1].boxplot([D.loc[D.score_tier.eq(t),'outcome_score'] for t in TIER_NAMES],tick_labels=TIER_NAMES)
ax[0,1].set(title='Descriptive score tiers',ylabel='outcome_score')
ax[0,2].plot(gmm.components,gmm.BIC,'o-',label='BIC');ax[0,2].plot(gmm.components,gmm.AIC,'s--',label='AIC')
ax[0,2].set(title='Natural modes? Gaussian mixture selection',xlabel='Number of components',ylabel='Information criterion');ax[0,2].legend()
I=[D.loc[D.instrument.eq(t),'outcome_score'].values for t in inst.index]
ax[1,0].boxplot(I,tick_labels=inst.index,showfliers=False)
ax[1,0].set(title=f'Score by instrument (between-group η²={eta_instr:.3f})',ylabel='outcome_score')
S = school[school['size']>=8]
ax[1,1].errorbar(S['mean'],np.arange(len(S)),xerr=S['std']/np.sqrt(S['size']),fmt='o',capsize=2)
ax[1,1].set_yticks(np.arange(len(S)),S.index,fontsize=7)
ax[1,1].set(title=f'School means ± SE (between-group η²={eta_school:.3f})',xlabel='Mean outcome_score')
T = by_instrument_tier.reindex(columns=TIER_NAMES,fill_value=0)
left=np.zeros(len(T))
for t in TIER_NAMES:
    z=T[t].to_numpy();ax[1,2].barh(T.index,z,left=left,label=t);left+=z
ax[1,2].set(xlim=(0,1),title='Tier composition by instrument',xlabel='Fraction of students');ax[1,2].legend()
fig.suptitle('M8.9 — score-only EDA and tier validity',fontsize=15)
fig.tight_layout();fig.savefig(OUT/'01_score_distribution_tiers_groups.png',dpi=155);plt.show()

fig,ax=plt.subplots(1,3,figsize=(18,5))
if not assoc.empty:
    z=assoc.head(18).iloc[::-1]
    ax[0].barh(z.feature,z.spearman_rho)
    ax[0].axvline(0,color='black',lw=.8);ax[0].set(title='Strongest univariate score associations',xlabel='Spearman rho')
    z=assoc.dropna(subset=['within_school_instrument_rho']).head(18).iloc[::-1]
    ax[1].barh(z.feature,z.within_school_instrument_rho)
    ax[1].axvline(0,color='black',lw=.8);ax[1].set(title='Within-school/instrument associations',xlabel='Residualized Spearman rho')
if not cv.empty:
    pivot=cv.pivot(index='model',columns='scheme',values='balanced_accuracy').fillna(np.nan)
    pivot.plot.bar(ax=ax[2],rot=30);ax[2].axhline(1/3,ls='--',color='black',lw=.8)
ax[2].set(title='Can we predict held-out score tiers?',ylabel='Balanced accuracy (3-class)')
fig.tight_layout();fig.savefig(OUT/'02_score_features_and_tier_predictability.png',dpi=155);plt.show()

# ---- 8. Private machine-readable outputs + brief interpretation ----
tables={'student_score_tiers_PRIVATE':D,
        'score_summary':pd.DataFrame([{'n_students':len(D),'mean':y.mean(),'std':y.std(),
           'median':y.median(),'min':y.min(),'max':y.max(),
           'skew':stats.skew(score),'unique_scores':y.nunique(),
           'instrument_eta_squared':eta_instr,'school_eta_squared':eta_school,
           'preferred_gmm_components':preferred_gmm}]),
        'tier_cutoff_bootstrap':cutoff_table,'tier_counts':tiers,
        'gmm_components':gmm,'instrument_score':inst,'school_score':school,
        'tier_by_instrument':by_instrument_tier,'tier_by_school':by_school_tier,
        'feature_score_associations':assoc,'tier_cv_results':cv,
        'tier_oof_predictions_PRIVATE':cv_preds}
for name,table in tables.items():table.to_csv(OUT/f'{name}.csv',index=True if name in ('student_score_tiers_PRIVATE','instrument_score','school_score','tier_by_instrument','tier_by_school') else False)
print('\n'+'='*75)
print('WILDSPEECH — OUTCOME SCORE EDA (TRAIN LABELS ONLY)')
print('='*75)
print(tables['score_summary'].round(3).to_string(index=False))
print('\n[TERTILE BOUNDARIES — descriptively defined]')
print(cutoff_table.round(2).to_string(index=False))
print('\n[TIER SIZE / SCORE RANGES]')
print(tiers.round(2).to_string(index=False))
print('\n[NATURAL SCORE MODES]')
print(gmm.round(1).to_string(index=False))
if preferred_gmm==1:
    print('BIC favors one score component: NO clear evidence of natural outcome-score clusters.')
else:
    print(f'BIC favors {preferred_gmm} components: exploratory; not evidence of clinical tiers.')
print('\n[TOP SCORE-RELATED FEATURES — observational]')
if not assoc.empty:print(assoc.head(15).round(3).to_string(index=False))
print('\n[OUT-OF-FOLD TIER PREDICTABILITY — cutoffs learned in each training fold]')
print(cv.round(3).to_string(index=False))
print('\nCONCLUSION RULE: Tiers are predictive only if balanced accuracy exceeds')
print('both majority baseline and approximately 0.333 on BOTH student and school CV.')
print('Train item_score/pct_correct are descriptive ONLY; absent from test-side CV predictors.')
print('A target quantile tier is a description, NOT a feature available on test.')
print('Correlations, group differences and score tiers are not causal or diagnostic.')
print(f'Artifacts (private): {OUT}')
