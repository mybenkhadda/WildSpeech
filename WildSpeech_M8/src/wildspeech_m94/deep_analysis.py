"""Multilevel EDA and leakage-aware multimodal relationship analysis.

The student is the predictive unit, clips/items are repeated measurements, and
school is the primary generalization group.  Full-data associations are marked
descriptive; conditional associations are constructed out-of-fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr
from sklearn.feature_selection import mutual_info_regression
from threadpoolctl import threadpool_limits

from wildspeech_m84.data import TASKS
from wildspeech_m84.reference import THETAS, metadata_features
from wildspeech_m91.assessment import safe_base
from wildspeech_m93.factors import make_factors, availability
from wildspeech_m93.statistics import prep, solve, rho, bh


VIEW_FAMILIES = {
    "text": {"complexity", "exposure"},
    "recording": {"recording_duration"},
    "phonetic": {"child", "task_phone"},
    "word": {"word"},
    "timing": {"timing"},
    "quality": {"coverage"},
    "controls": {"random", "whole", "context"},
}


def _finite(frame):
    return frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def dataset_overview(data, clips, blocks):
    """Return hierarchy, task, item, target and modality inventory tables."""
    students = data.train_students.copy()
    y = data.labels.reindex(students.index)
    c = clips.copy()
    c["subject_id"] = c.subject_id.astype(str)
    hierarchy = pd.DataFrame([
        dict(level="student", rows=len(students), unique_units=len(students),
             schools=students.school_id.nunique(dropna=False),
             instruments=students.instrument.nunique(dropna=False)),
        dict(level="clip", rows=len(c), unique_units=c.uid.nunique() if "uid" in c else len(c),
             schools=students.school_id.nunique(dropna=False),
             instruments=students.instrument.nunique(dropna=False)),
        dict(level="item_key", rows=c.key.nunique(), unique_units=c.key.nunique(),
             schools=np.nan, instruments=np.nan),
    ])
    task = c.groupby("task", dropna=False).agg(
        clips=("subject_id", "size"), students=("subject_id", "nunique"),
        item_keys=("key", "nunique"), duration_mean=("duration_sec", "mean"),
        duration_median=("duration_sec", "median"), duration_sd=("duration_sec", "std"),
        correctness_mean=("item_score", "mean"), correctness_sd=("item_score", "std"),
    ).reset_index()
    item = c.groupby(["task", "key"], dropna=False).agg(
        clips=("subject_id", "size"), students=("subject_id", "nunique"),
        prompt=("expected_text", "first"), duration_mean=("duration_sec", "mean"),
        correctness=("item_score", "mean"), correctness_sd=("item_score", "std"),
    ).reset_index()
    target = pd.DataFrame({"outcome_score": y, "instrument": students.instrument,
                           "school_id": students.school_id.astype(str)})
    target_summary = target.groupby("instrument", dropna=False).outcome_score.agg(
        ["count", "mean", "std", "min", "median", "max"]).reset_index()
    family = []
    for name, columns in blocks.items():
        present = [x for x in columns if x in c]
        values = c[present] if present else pd.DataFrame(index=c.index)
        family.append(dict(
            family=name, columns=len(present), clips=len(c),
            mean_clip_coverage=float(values.notna().mean().mean()) if len(present) else 0.,
            students_with_any=int(c.loc[values.notna().any(axis=1), "subject_id"].nunique()) if len(present) else 0,
        ))
    missing = students.isna().mean().rename("missing_fraction").rename_axis("field").reset_index()
    return dict(hierarchy=hierarchy, task=task, item=item, target=target.reset_index(),
                target_summary=target_summary, modality=pd.DataFrame(family),
                student_missingness=missing)


def _specificity_contrasts(x, xt, registry):
    """Child-vs-control contrasts for matched phonetic error measurements."""
    rows = []
    child = registry[(registry.family == "child") & registry.factor.str.contains("_mean$")]
    for r in child.itertuples():
        for control in ("random", "whole"):
            other = r.factor.replace("_child_child_", f"_{control}_{control}_")
            if other not in x or other not in xt or r.factor not in xt:
                continue
            # These matched fields are error rates: positive means the child
            # segment is more target-specific than the control segment.
            name = "specificity__" + control + "_minus_child__" + r.factor
            x[name] = x[other] - x[r.factor]
            xt[name] = xt[other] - xt[r.factor]
            rows.append(dict(factor=name, family="specificity", task=r.task,
                             role="candidate", source=r.source, stat="contrast",
                             definition=f"Matched {control} error minus child error"))
    return x, xt, pd.DataFrame(rows)


def build_student_views(data, clips, test_clips, blocks, min_fraction=.20):
    """Create deployable student-level views and a complete feature registry."""
    x, registry = make_factors(data.train_students, clips, blocks, train=True)
    xt, test_registry = make_factors(data.test_students, test_clips, blocks, train=False)
    x, xt, extra = _specificity_contrasts(x, xt, registry)
    if len(extra):
        registry = pd.concat([registry, extra], ignore_index=True)
        test_registry = pd.concat([test_registry, extra], ignore_index=True)
    common = [k for k in x if k in xt]
    x = x[common];xt = xt[common]
    avail = availability(x, xt, registry[registry.factor.isin(common)], clips, test_clips)
    reg = registry[registry.factor.isin(common)].drop_duplicates("factor").merge(
        avail, on="factor", validate="one_to_one")
    reg["deployable"] = (
        reg.role.isin(("candidate", "control")) & reg.test_available &
        reg.train_fraction.fillna(0).ge(min_fraction) &
        reg.test_fraction.fillna(0).ge(min_fraction) &
        reg.factor.map(x.nunique(dropna=True)).fillna(0).gt(1)
    )
    views = {};views_test = {}
    for view, families in VIEW_FAMILIES.items():
        cols = reg.loc[reg.deployable & reg.family.isin(families), "factor"].tolist()
        views[view] = _finite(x[cols]);views_test[view] = _finite(xt[cols])
    spec = reg.loc[reg.deployable & reg.family.eq("specificity"), "factor"].tolist()
    views["specificity"] = _finite(x[spec]);views_test["specificity"] = _finite(xt[spec])
    baseline = safe_base(data.train_students, data.train_clips)
    baseline_test = safe_base(data.test_students, data.test_clips)
    if not baseline.index.equals(x.index) or not baseline_test.index.equals(xt.index):
        raise ValueError("Student-level view alignment failed")
    views = {"screening": _finite(baseline), **views}
    views_test = {"screening": _finite(baseline_test), **views_test}
    return views, views_test, x, xt, reg


def combine_views(views, include=None):
    include = list(views) if include is None else list(include)
    parts = []
    for view in include:
        if view not in views or views[view].empty:
            continue
        parts.append(views[view].add_prefix(view + "__"))
    if not parts:
        return pd.DataFrame(index=next(iter(views.values())).index)
    out = pd.concat(parts, axis=1)
    if out.columns.duplicated().any():
        raise ValueError("Duplicated multiview feature names")
    return _finite(out)


def raw_associations(views, y, meta, min_n=25, seed=94):
    """Descriptive raw, nonlinear, subgroup and missingness associations."""
    x = combine_views(views)
    yy = pd.Series(np.asarray(y, float), index=x.index)
    school = meta.school_id.fillna("UNKNOWN").astype(str)
    instrument = meta.instrument.fillna("UNKNOWN").astype(str)
    rows = []
    for j, name in enumerate(x):
        s = pd.to_numeric(x[name], errors="coerce");ok = s.notna() & yy.notna()
        row = dict(feature=name, view=name.split("__", 1)[0], n=int(ok.sum()),
                   coverage=float(ok.mean()), unique=int(s[ok].nunique()))
        if ok.sum() >= min_n and s[ok].nunique() > 1 and s[ok].std() > 1e-8:
            sp = spearmanr(s[ok], yy[ok]);pe = pearsonr(s[ok], yy[ok])
            row.update(spearman=float(sp.statistic), spearman_p=float(sp.pvalue),
                       pearson=float(pe.statistic), pearson_p=float(pe.pvalue))
            try:
                row["mutual_information"] = float(mutual_info_regression(
                    s[ok].to_numpy()[:, None], yy[ok].to_numpy(), random_state=seed+j)[0])
            except ValueError:
                row["mutual_information"] = np.nan
            q20, q80 = s[ok].quantile([.2, .8])
            low = ok & s.le(q20);high = ok & s.ge(q80)
            scale = yy[ok].std()
            row["outcome_q5_effect"] = float((yy[high].mean()-yy[low].mean())/scale) if scale > 0 else np.nan
            z = pd.DataFrame({"x": s, "y": yy, "school": school}).dropna()
            zx = z.x-z.groupby("school").x.transform("mean")
            zy = z.y-z.groupby("school").y.transform("mean")
            row["within_school_spearman"] = rho(zx, zy, min_n=min_n)
            inst_rho = []
            for _, idx in instrument.groupby(instrument).groups.items():
                use = ok & x.index.isin(idx)
                value = rho(s[use], yy[use], min_n=max(15, min_n//2))
                if np.isfinite(value):inst_rho.append(value)
            row["instrument_sign_agreement"] = float(np.mean(np.sign(inst_rho)==np.sign(row["spearman"]))) if inst_rho else np.nan
        else:
            row.update(spearman=np.nan, spearman_p=np.nan, pearson=np.nan,
                       pearson_p=np.nan, mutual_information=np.nan,
                       outcome_q5_effect=np.nan, within_school_spearman=np.nan,
                       instrument_sign_agreement=np.nan)
        missing = ~s.notna()
        row["missing_n"] = int(missing.sum())
        row["missing_outcome_gap"] = float(yy[missing].mean()-yy[~missing].mean()) if missing.sum() >= 10 and (~missing).sum() >= 10 else np.nan
        rows.append(row)
    result = pd.DataFrame(rows)
    result["spearman_q_bh"] = bh(result.spearman_p.to_numpy(float))
    result["abs_spearman"] = result.spearman.abs()
    return result.sort_values(["abs_spearman", "mutual_information"], ascending=False)


def crossfit_conditional_associations(views, baseline, y, folds, repeats=10,
                                      min_n=25, alpha=20.):
    """Residual association after fold-fitted screening adjustment.

    All nuisance predictions for a student are generated without that student;
    school folds also exclude the student's complete school.
    """
    x = combine_views({k:v for k,v in views.items() if k != "screening"})
    keep = x.columns[x.notna().mean().ge(.10) & x.nunique(dropna=True).gt(1)]
    x = x[keep];mask = x.notna().to_numpy();raw = x.to_numpy(float)
    b = _finite(baseline).to_numpy(float);yy = np.asarray(y, float)
    rows = []
    with threadpool_limits(limits=1):
        for scheme in ("student", "school"):
            for repeat in range(repeats):
                rx = np.full_like(raw, np.nan);ry = np.full(len(yy), np.nan)
                subset = folds[(folds.scheme == scheme) & (folds.repeat == repeat)]
                for f in subset.itertuples():
                    tr = np.asarray(f.train_pos, int);va = np.asarray(f.valid_pos, int)
                    a, z = prep(b[tr], b[va])
                    med = np.array([np.nanmedian(raw[tr, j]) if np.isfinite(raw[tr, j]).any() else 0.
                                    for j in range(raw.shape[1])])
                    train_x = np.where(np.isfinite(raw[tr]), raw[tr], med)
                    pred = solve(a, z, np.column_stack([train_x, yy[tr]]), alpha=alpha)
                    block = raw[va]-pred[:, :-1]
                    block[~mask[va]] = np.nan
                    rx[va] = block
                    ry[va] = yy[va]-pred[:, -1]
                for j, feature in enumerate(x.columns):
                    ok = np.isfinite(rx[:, j]) & np.isfinite(ry)
                    value = rho(rx[ok, j], ry[ok], min_n=min_n)
                    rows.append(dict(scheme=scheme, repeat=repeat, feature=feature,
                                     view=feature.split("__", 1)[0], n=int(ok.sum()),
                                     conditional_spearman=value))
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["scheme", "feature", "view"], as_index=False).agg(
        conditional_rho=("conditional_spearman", "median"),
        conditional_rho_mean=("conditional_spearman", "mean"),
        conditional_rho_min=("conditional_spearman", "min"),
        conditional_rho_max=("conditional_spearman", "max"),
        sign_stability=("conditional_spearman", lambda z: max((z>0).mean(), (z<0).mean())),
        repeats=("repeat", "nunique"), n=("n", "median"))
    summary["abs_conditional_rho"] = summary.conditional_rho.abs()
    return detail, summary.sort_values(["scheme", "abs_conditional_rho"], ascending=[True, False])


def binned_relationships(views, y, features, bins=5):
    """Quantile response curves for selected features."""
    x = combine_views(views);yy = pd.Series(np.asarray(y, float), index=x.index)
    rows = []
    for feature in features:
        if feature not in x:continue
        z = pd.DataFrame({"feature_value": x[feature], "outcome": yy}).dropna()
        if len(z) < bins*8 or z.feature_value.nunique() < bins:continue
        try:z["bin"] = pd.qcut(z.feature_value, bins, duplicates="drop")
        except ValueError:continue
        for order, (_, g) in enumerate(z.groupby("bin", observed=True)):
            rows.append(dict(feature=feature, view=feature.split("__",1)[0], bin=order,
                             n=len(g), feature_mean=g.feature_value.mean(),
                             outcome_mean=g.outcome.mean(), outcome_sd=g.outcome.std()))
    return pd.DataFrame(rows)


def redundancy_clusters(views, threshold=.90, max_features=180):
    """Unsupervised Spearman-redundancy groups; representatives use coverage only."""
    x = combine_views(views)
    coverage = x.notna().mean();unique = x.nunique(dropna=True)
    cols = coverage[unique.gt(1)].sort_values(ascending=False).head(max_features).index.tolist()
    if not cols:return pd.DataFrame(), pd.DataFrame()
    corr = x[cols].rank().corr().fillna(0.)
    parent = list(range(len(cols)))
    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]];i = parent[i]
        return i
    for i in range(len(cols)):
        for j in range(i):
            if abs(corr.iat[i,j]) >= threshold:
                a,b = root(i),root(j)
                if a != b:parent[a] = b
    groups = {}
    for i,col in enumerate(cols):groups.setdefault(root(i),[]).append(col)
    rows=[]
    for cluster,members in enumerate(sorted(groups.values(),key=lambda z:(-len(z),z[0]))):
        representative=sorted(members,key=lambda k:(-coverage[k],len(k),k))[0]
        for member in members:
            rows.append(dict(cluster=cluster,feature=member,view=member.split("__",1)[0],
                             representative=representative,coverage=float(coverage[member]),
                             cluster_size=len(members)))
    return pd.DataFrame(rows),corr

