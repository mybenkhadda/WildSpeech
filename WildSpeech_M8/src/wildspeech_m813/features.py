"""Fold-fitted response, acoustic, and gate-reliability features for M8.13."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold


def edit_count(value):
    edits = json.loads(value) if isinstance(value, str) and value else []
    if not isinstance(edits, list):
        raise ValueError("word_edits_json must contain a JSON list")
    return len(edits)


def prepare(data, clips, cache_root):
    """Join the verified cache and retain distributional event-patch evidence."""
    from wildspeech_m87.contracts import clip_inventory

    required = {"uid", "subject_id", "task", "expected_text", "shard", "shard_row",
                "n_events", "n_discrepancies", "child_candidate",
                "word_asr_available", "word_edits_json"}
    missing = required - set(clips.columns)
    if missing:
        raise ValueError(f"Event cache is missing columns: {sorted(missing)}")
    keys = ["uid", "subject_id", "task", "expected_text"]
    official = clip_inventory(data).query("split == 'train'")[keys + ["item_score"]]
    frame = official.merge(clips.drop(columns="item_score", errors="ignore"), on=keys,
                           how="outer", validate="one_to_one", indicator=True)
    if not frame.pop("_merge").eq("both").all():
        raise ValueError("Event cache and official training inventory differ")
    frame["subject_id"] = frame.subject_id.astype(str)
    features = frame[["n_events", "n_discrepancies", "child_candidate",
                      "word_asr_available"]].astype(float)
    words = frame.expected_text.fillna("").str.split().str.len().clip(lower=1)
    features["prompt_words"] = words
    features["prompt_chars"] = frame.expected_text.fillna("").str.len()
    features["word_error_rate"] = (frame.word_edits_json.map(edit_count) / words
                                   ).where(frame.word_asr_available)

    statistics = ("mean", "std", "q10", "q90")
    bank = np.full((len(frame), 32 * len(statistics)), np.nan, dtype=np.float32)
    for shard, group in frame.groupby("shard"):
        shard_path = Path(cache_root) / "shards" / f"{shard}.npz"
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing event-patch shard: {shard_path}")
        with np.load(shard_path, allow_pickle=False) as arrays:
            patches, masks = arrays["patches"], arrays["masks"]
            for index, row in group.shard_row.items():
                position = int(row)
                if position < 0 or position >= len(patches):
                    raise IndexError(f"Invalid shard_row={position} for {shard_path}")
                valid = patches[position][masks[position]]
                if len(valid):
                    # [event, band, time] -> all event-time observations per band.
                    values = np.transpose(valid, (0, 2, 1)).reshape(-1, valid.shape[1])
                    bank[index] = np.concatenate([
                        values.mean(axis=0), values.std(axis=0),
                        np.quantile(values, 0.10, axis=0),
                        np.quantile(values, 0.90, axis=0),
                    ]).astype(np.float32)
    columns = [f"mel_{stat}_{band:02d}" for stat in statistics for band in range(32)]
    return frame, features.join(pd.DataFrame(bank, columns=columns, index=frame.index))


def _item_predictions(fit, rows, features, seeds=(42, 43, 44)):
    """Predict held-out response scores using only training-side item labels."""
    from catboost import CatBoostClassifier, CatBoostRegressor

    score = pd.to_numeric(fit.item_score, errors="coerce")
    if score.isna().any() or not score.between(0, 1).all():
        raise ValueError("Training item scores must be finite and inside [0, 1]")
    global_mean = float(score.mean())
    item_stats = fit.assign(_score=score).groupby("expected_text")._score.agg(["sum", "count"])
    prior = (item_stats["sum"] + 8.0 * global_mean) / (item_stats["count"] + 8.0)
    train = features.loc[fit.index].copy()
    valid = features.loc[rows.index].copy()
    train["item_prior"] = fit.expected_text.map(prior).fillna(global_mean).to_numpy()
    valid["item_prior"] = rows.expected_text.map(prior).fillna(global_mean).to_numpy()
    train = train.apply(pd.to_numeric, errors="coerce")
    valid = valid.reindex(columns=train.columns).apply(pd.to_numeric, errors="coerce")

    if score.nunique() == 1:
        value = np.full(len(rows), global_mean)
        return value, np.full(len(rows), 1e-4), valid["item_prior"].to_numpy(float)
    binary = set(score.unique()).issubset({0.0, 1.0})
    draws = []
    fitted = []
    for seed in seeds:
        common = dict(iterations=260, depth=3, learning_rate=0.035, l2_leaf_reg=20.0,
                      random_seed=int(seed), random_strength=0.5, verbose=False,
                      allow_writing_files=False, thread_count=2)
        if binary:
            model = CatBoostClassifier(loss_function="Logloss", **common)
            model.fit(train, score.astype(int))
            draws.append(model.predict_proba(valid)[:, 1])
            fitted.append(model.predict_proba(train)[:, 1])
        else:
            model = CatBoostRegressor(loss_function="RMSE", **common)
            model.fit(train, score)
            draws.append(np.clip(model.predict(valid), 0, 1))
            fitted.append(np.clip(model.predict(train), 0, 1))
    draws = np.stack(draws, axis=1)
    fitted = np.stack(fitted, axis=1)
    value = np.clip(draws.mean(axis=1), 0, 1)
    epistemic = draws.var(axis=1)
    if binary:
        aleatoric = value * (1.0 - value)
    else:
        residual_floor = max(float(np.mean(np.square(score - fitted.mean(axis=1)))), 1e-4)
        aleatoric = np.full(len(value), residual_floor)
    return value, epistemic + aleatoric, valid["item_prior"].to_numpy(float)


def response_profile(train, valid, features, subjects):
    """Create task-specific student profiles without reading held-out scores."""
    blocks = []
    tasks = sorted(train.task.dropna().astype(str).unique())
    for task in tasks:
        fit = train.loc[train.task.astype(str).eq(task) & train.item_score.notna()]
        rows = valid.loc[valid.task.astype(str).eq(task)]
        if fit.empty:
            raise ValueError(f"Missing training responses for task {task}")
        if rows.empty:
            block = pd.DataFrame(index=pd.Index(subjects, name="subject"))
            for column in ("value", "adjusted", "uncertainty", "p_low", "p_full",
                           "asr", "usable", "easier", "harder", "spread", "responses"):
                block[column] = np.nan
            blocks.append(block.add_prefix(f"{task}_"))
            continue
        value, uncertainty, difficulty = _item_predictions(fit, rows, features)
        part = pd.DataFrame({
            "subject": rows.subject_id.to_numpy(),
            "value": value,
            "adjusted": value - difficulty,
            "uncertainty": uncertainty,
            "p_low": 1.0 - value,
            "p_full": value,
            "asr": rows.word_asr_available.astype(float).to_numpy(),
            "usable": rows.child_candidate.astype(float).to_numpy(),
        }, index=rows.index)
        split = float(np.nanmedian(difficulty))
        part["easier"] = part.adjusted.where(difficulty >= split)
        part["harder"] = part.adjusted.where(difficulty < split)
        grouped = part.groupby("subject")
        block = grouped.mean(numeric_only=True)
        block["spread"] = grouped.adjusted.std()
        block["responses"] = grouped.size()
        blocks.append(block.add_prefix(f"{task}_"))
    if not blocks:
        raise ValueError("No response tasks were found")
    return pd.concat(blocks, axis=1).reindex(pd.Index(subjects, name="subject"))


def cross_fitted_profiles(frame, features, subject_ids, groups=None, n_splits=3, seed=42):
    ids = np.asarray(subject_ids, dtype=str)
    positions = np.arange(len(ids))
    if groups is None:
        splits = KFold(n_splits=n_splits, shuffle=True, random_state=seed).split(positions)
    else:
        splits = GroupKFold(n_splits=n_splits).split(positions, groups=np.asarray(groups))
    blocks = []
    for fit_pos, hold_pos in splits:
        fit_ids, hold_ids = ids[fit_pos], ids[hold_pos]
        fit = frame[frame.subject_id.isin(fit_ids)]
        hold = frame[frame.subject_id.isin(hold_ids)]
        blocks.append(response_profile(fit, hold, features, hold_ids))
    out = pd.concat(blocks).reindex(ids)
    if not out.index.astype(str).tolist() == ids.tolist():
        raise RuntimeError("Cross-fitted response profiles lost student order")
    return out


def acoustic_profile(frame, features, subjects):
    columns = [column for column in features if column.startswith("mel_")]
    joined = features[columns].join(frame[["subject_id", "task"]])
    means = joined.groupby(["subject_id", "task"])[columns].mean().unstack()
    means.columns = [f"{task}_{feature}" for feature, task in means.columns]
    return means.reindex(pd.Index(subjects, name="subject_id"))


def reliability_features(frame, features, subjects, response, acoustic, base):
    ids = pd.Index(np.asarray(subjects, dtype=str), name="subject_id")
    local = frame.assign(
        _valid=frame.child_candidate.astype(float),
        _asr=frame.word_asr_available.astype(float),
        _has_event=(pd.to_numeric(frame.n_events, errors="coerce") > 0).astype(float),
        _events=pd.to_numeric(frame.n_events, errors="coerce"),
        _discrepancy=pd.to_numeric(frame.n_discrepancies, errors="coerce"),
    )
    grouped = local.groupby("subject_id")
    output = grouped.agg(
        clips=("uid", "size"), valid_fraction=("_valid", "mean"),
        asr_fraction=("_asr", "mean"), event_fraction=("_has_event", "mean"),
        mean_events=("_events", "mean"), mean_discrepancies=("_discrepancy", "mean"),
        task_coverage=("task", "nunique"),
    ).reindex(ids)
    for name, view in (("response", response), ("acoustic", acoustic), ("base", base)):
        aligned = view.reindex(ids)
        output[f"{name}_missing_fraction"] = aligned.isna().mean(axis=1).to_numpy()
    task_counts = pd.crosstab(frame.subject_id, frame.task).reindex(ids, fill_value=0)
    for task in task_counts:
        output[f"clips_{task}"] = task_counts[task].to_numpy(float)
    return output.replace([np.inf, -np.inf], np.nan)


def build_views(base, response, acoustic):
    """Six intentionally different views; diversity is required for useful gating."""
    base = base.copy()
    base.index = base.index.astype(str)
    response = response.copy()
    response.index = response.index.astype(str)
    acoustic = acoustic.copy()
    acoustic.index = acoustic.index.astype(str)
    base.index.name = response.index.name = acoustic.index.name = None
    base.columns = [str(column) for column in base.columns]
    item_columns = [column for column in base if column.lower().startswith(("i1_", "i2_", "i3_", "i4_"))]
    screen_columns = [column for column in base if column not in item_columns]
    if not item_columns:
        item_columns = base.columns.tolist()
    if not screen_columns:
        screen_columns = base.columns.tolist()
    speech = response.join(acoustic, how="left")
    return {
        "screening": base[screen_columns],
        "item": base[item_columns],
        "response": response,
        "acoustic": acoustic,
        "speech": speech,
        "full": base.join(speech, how="left"),
    }
