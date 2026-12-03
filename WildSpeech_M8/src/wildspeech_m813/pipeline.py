"""M8.13 FULL evaluation on the frozen 5x10 student and school folds."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from .features import (acoustic_profile, build_views, cross_fitted_profiles, prepare,
                       reliability_features, response_profile)
from .model import CrossFittedMoE


def _atomic_csv(frame, path):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _atomic_json(payload, path):
    path = Path(path)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(temporary, path)


def _split(students, clips, positions):
    subset = students.iloc[np.asarray(positions, dtype=int)].copy()
    subset.index = subset.index.astype(str)
    child = clips[clips.subject_id.astype(str).isin(subset.index)].copy()
    child["subject_id"] = child.subject_id.astype(str)
    return subset, child


def _source_digest():
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(path.name.encode() + path.read_bytes())
    return digest.hexdigest()


def run_signature(ids, labels, folds, frame, cache_root, config):
    fold_contract = [{
        "scheme": str(row.scheme), "repeat": int(row.repeat), "fold": int(row.fold),
        "train": np.asarray(row.train_pos, dtype=int).tolist(),
        "valid": np.asarray(row.valid_pos, dtype=int).tolist(),
    } for row in folds.itertuples()]
    identity_columns = [column for column in
                        ("uid", "subject_id", "task", "expected_text", "item_score",
                         "shard", "shard_row", "status") if column in frame]
    identity = hashlib.sha256(pd.util.hash_pandas_object(
        frame[identity_columns].astype(str), index=True).values.tobytes()).hexdigest()
    cache_files = {}
    for name in ("manifest.json", "clips_PRIVATE.parquet"):
        path = Path(cache_root) / name
        if path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            cache_files[name] = digest.hexdigest()
    shard_digest = hashlib.sha256()
    shard_paths = sorted((Path(cache_root) / "shards").glob("*.npz"))
    if not shard_paths:
        raise FileNotFoundError("The event cache has no NPZ patch shards")
    for path in shard_paths:
        shard_digest.update(path.name.encode())
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                shard_digest.update(block)
    cache_files["all_npz_shards"] = shard_digest.hexdigest()
    payload = {
        "ids": list(map(str, ids)),
        "labels": hashlib.sha256(np.asarray(labels, dtype=float).tobytes()).hexdigest(),
        "folds": fold_contract,
        "event_identity": identity,
        "cache_contracts": cache_files,
        "source": _source_digest(),
        "config": config,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest(), payload


def _validate_checkpoint(rows, fold, ids, labels, valid_positions,
                         prediction_columns, evidence_columns=()):
    expected = np.asarray(valid_positions, dtype=int)
    required = {"scheme", "repeat", "fold", "pos", "subject_id", "y_true",
                *prediction_columns, *evidence_columns}
    if required - set(rows.columns):
        raise RuntimeError("Incomplete M8.13 fold checkpoint")
    if rows.pos.to_numpy(int).tolist() != expected.tolist():
        raise RuntimeError("Checkpoint validation positions changed")
    if rows.subject_id.astype(str).tolist() != ids[expected].tolist():
        raise RuntimeError("Checkpoint student identities changed")
    if not np.array_equal(rows.y_true.to_numpy(float), labels[expected]):
        raise RuntimeError("Checkpoint outcomes changed")
    if not (rows.scheme.eq(fold.scheme).all() and rows.repeat.eq(fold.repeat).all()
            and rows.fold.eq(fold.fold).all()):
        raise RuntimeError("Checkpoint fold identity changed")
    if not np.isfinite(rows[list(prediction_columns)].to_numpy(float)).all():
        raise RuntimeError("Checkpoint contains invalid predictions")
    if evidence_columns and not np.isfinite(
            rows[list(evidence_columns)].to_numpy(float)).all():
        raise RuntimeError("Checkpoint contains invalid gate evidence")
    weight_columns = [column for column in evidence_columns
                      if column.startswith("gate_weight_")]
    if weight_columns:
        weights = rows[weight_columns].to_numpy(float)
        if (weights < 0).any() or (weights > 1).any() or not np.allclose(
                weights.sum(axis=1), 1.0, atol=1e-6):
            raise RuntimeError("Checkpoint gate weights are not convex")


def assess(oof, n_students):
    """Pooled-repeat metrics plus corrected repeated-fold comparisons."""
    models = [column for column in oof if column.startswith("pred_")]
    if not models or "pred_guarded_moe" not in models:
        raise RuntimeError("Missing M8.13 prediction columns")
    repeat_rows, fold_rows = [], []
    for scheme in ("student", "school"):
        subset = oof[oof.scheme.eq(scheme)]
        if len(subset) != 10 * n_students:
            raise RuntimeError(f"Incomplete {scheme} OOF matrix")
        for repeat, block in subset.groupby("repeat"):
            if len(block) != n_students or block.pos.duplicated().any():
                raise RuntimeError("Repeated OOF coverage is invalid")
            for model in models:
                y = block.y_true.to_numpy(float)
                prediction = block[model].to_numpy(float)
                repeat_rows.append({
                    "scheme": scheme, "model": model.removeprefix("pred_"),
                    "repeat": int(repeat), "r2": float(r2_score(y, prediction)),
                    "rmse": float(np.sqrt(mean_squared_error(y, prediction))),
                    "mae": float(mean_absolute_error(y, prediction)),
                    "bias": float(np.mean(prediction - y)),
                })
        for (repeat, fold), block in subset.groupby(["repeat", "fold"]):
            if len(block) < 2:
                continue
            y = block.y_true.to_numpy(float)
            for model in models:
                prediction = block[model].to_numpy(float)
                fold_rows.append({
                    "scheme": scheme, "model": model.removeprefix("pred_"),
                    "repeat": int(repeat), "fold": int(fold),
                    "r2": float(r2_score(y, prediction)),
                    "mae": float(mean_absolute_error(y, prediction)),
                })
    repeats = pd.DataFrame(repeat_rows)
    fold_metrics = pd.DataFrame(fold_rows)
    summary = repeats.groupby(["scheme", "model"], as_index=False).agg(
        r2=("r2", "mean"), r2_sd=("r2", "std"), rmse=("rmse", "mean"),
        mae=("mae", "mean"), bias=("bias", "mean"),
    ).sort_values(["scheme", "r2"], ascending=[True, False])

    comparisons = []
    for scheme, block in fold_metrics.groupby("scheme"):
        reference = block[block.model.eq("expert_full")].set_index(["repeat", "fold"])
        for model, candidate in block.groupby("model"):
            if model == "expert_full":
                continue
            aligned = candidate.set_index(["repeat", "fold"]).join(
                reference[["r2", "mae"]], rsuffix="_reference", how="inner")
            delta = (aligned.r2 - aligned.r2_reference).to_numpy(float)
            n = len(delta)
            variance = float(np.var(delta, ddof=1)) if n > 1 else 0.0
            corrected_se = np.sqrt(max(variance, 0.0) * (1.0 / max(n, 1) + 0.25))
            statistic = float(np.mean(delta) / corrected_se) if corrected_se > 0 else np.nan
            p_value = float(2 * stats.t.sf(abs(statistic), df=max(n - 1, 1))) if np.isfinite(statistic) else np.nan
            comparisons.append({
                "scheme": scheme, "model": model, "reference": "expert_full",
                "mean_delta_fold_r2": float(np.mean(delta)),
                "fold_win_rate": float(np.mean(delta > 0)),
                "mean_mae_gain": float(np.mean(aligned.mae_reference - aligned.mae)),
                "corrected_t": statistic, "corrected_p_two_sided": p_value,
                "n_folds": n,
            })
    return {"summary": summary, "repeats": repeats, "folds": fold_metrics,
            "comparisons": pd.DataFrame(comparisons)}


def evaluate(data, folds, clips, cache_root, output, resume=True,
             iterations=450, expert_seeds=(42, 43, 44)):
    """Run all 100 frozen folds; there is deliberately no reduced research mode."""
    from wildspeech_m811.runner import _check_full_folds
    from wildspeech_m86.features import M86Features

    _check_full_folds(folds)
    frame, clip_features = prepare(data, clips, cache_root)
    students = data.train_students.copy()
    students.index = students.index.astype(str)
    official_clips = data.train_clips.copy()
    official_clips["subject_id"] = official_clips.subject_id.astype(str)
    ids = students.index.to_numpy(str)
    labels = data.labels.reindex(ids).to_numpy(float)
    if not np.isfinite(labels).all():
        raise ValueError("Official outcomes contain missing values")
    config = {"iterations": int(iterations), "expert_seeds": list(expert_seeds),
              "inner_folds": 3, "views": ["screening", "item", "response",
                                           "acoustic", "speech", "full"]}
    signature, contract = run_signature(ids, labels, folds, frame, cache_root, config)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "run_manifest_PRIVATE.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("signature") != signature:
            raise RuntimeError("Existing M8.13 output belongs to different code or data")
    else:
        if list(output.glob("*_PRIVATE.csv")):
            raise RuntimeError("M8.13 checkpoints exist without a matching manifest")
        _atomic_json({"signature": signature, "contract": contract,
                      "expected_folds": len(folds)}, manifest_path)

    prediction_columns = tuple(
        [f"pred_expert_{name}" for name in config["views"]]
        + ["pred_equal", "pred_soft_moe", "pred_guarded_moe"]
    )
    evidence_columns = tuple(
        [f"gate_weight_{name}" for name in config["views"]]
        + [f"expert_variance_{name}" for name in config["views"]]
        + ["soft_moe_std", "gate_entropy"]
    )
    all_rows, diagnostics = [], []
    all_acoustic = acoustic_profile(frame, clip_features, ids)
    for number, fold in enumerate(folds.itertuples(), 1):
        train_pos = np.asarray(fold.train_pos, dtype=int)
        valid_pos = np.asarray(fold.valid_pos, dtype=int)
        checkpoint = output / f"{fold.scheme}_{fold.repeat}_{fold.fold}_PRIVATE.csv"
        diagnostic_path = checkpoint.with_suffix(".json")
        if resume and checkpoint.is_file() and diagnostic_path.is_file():
            rows = pd.read_csv(checkpoint, dtype={"subject_id": str})
            _validate_checkpoint(rows, fold, ids, labels, valid_pos,
                                 prediction_columns, evidence_columns)
            all_rows.append(rows)
            diagnostics.append(json.loads(diagnostic_path.read_text()))
            print(f"[M8.13] {number}/{len(folds)} resumed", flush=True)
            continue

        train_students, train_clips = _split(students, official_clips, train_pos)
        valid_students, valid_clips = _split(students, official_clips, valid_pos)
        builder = M86Features(("I1", "I2", "I3", "I4"))
        base_train = builder.fit_transform(train_students, train_clips)
        base_valid = builder.transform(valid_students, valid_clips)
        base_train.index = base_train.index.astype(str)
        base_valid.index = base_valid.index.astype(str)

        train_ids, valid_ids = ids[train_pos], ids[valid_pos]
        event_train = frame[frame.subject_id.isin(train_ids)]
        event_valid = frame[frame.subject_id.isin(valid_ids)]
        school_groups = np.asarray(data.groups)[train_pos] if fold.scheme == "school" else None
        response_train = cross_fitted_profiles(event_train, clip_features, train_ids,
                                                groups=school_groups, n_splits=3,
                                                seed=42 + int(fold.repeat))
        response_valid = response_profile(event_train, event_valid, clip_features, valid_ids)
        acoustic_train = all_acoustic.reindex(train_ids)
        acoustic_valid = all_acoustic.reindex(valid_ids)
        reliability_train = reliability_features(event_train, clip_features, train_ids,
                                                  response_train, acoustic_train, base_train)
        reliability_valid = reliability_features(event_valid, clip_features, valid_ids,
                                                  response_valid, acoustic_valid, base_valid)
        train_views = build_views(base_train.reindex(train_ids), response_train,
                                  acoustic_train)
        valid_views = build_views(base_valid.reindex(valid_ids), response_valid,
                                  acoustic_valid)
        seed = 42 + 101 * int(fold.repeat) + int(fold.fold)
        model = CrossFittedMoE(
            config["views"], n_splits=3, seed=seed,
            seeds=tuple(seed + int(original) - 42 for original in expert_seeds),
            iterations=iterations, depth=3,
        )
        result = model.fit_predict(train_views, labels[train_pos], valid_views,
                                   reliability_train, reliability_valid,
                                   groups=school_groups)
        values = {f"pred_{name}": prediction for name, prediction in result.predictions.items()}
        for expert_number, name in enumerate(config["views"]):
            values[f"gate_weight_{name}"] = result.gate_weights[:, expert_number]
            values[f"expert_variance_{name}"] = result.expert_variances[:, expert_number]
        soft_prediction = np.asarray(result.predictions["soft_moe"], dtype=float)
        mixture_variance = np.sum(result.gate_weights * (
            result.expert_variances
            + np.square(result.expert_means - soft_prediction[:, None])), axis=1)
        values["soft_moe_std"] = np.sqrt(np.maximum(mixture_variance, 1e-8))
        values["gate_entropy"] = -np.sum(
            result.gate_weights * np.log(np.clip(result.gate_weights, 1e-12, 1.0)), axis=1)
        rows = pd.DataFrame({
            "scheme": fold.scheme, "repeat": int(fold.repeat), "fold": int(fold.fold),
            "pos": valid_pos, "subject_id": valid_ids, "y_true": labels[valid_pos], **values,
        })
        rows = rows[["scheme", "repeat", "fold", "pos", "subject_id", "y_true",
                     *prediction_columns, *evidence_columns]]
        _validate_checkpoint(rows, fold, ids, labels, valid_pos,
                             prediction_columns, evidence_columns)
        fold_diagnostic = {
            "scheme": fold.scheme, "repeat": int(fold.repeat), "fold": int(fold.fold),
            **result.diagnostics,
            "gate_weight_quantiles": {
                name: np.quantile(result.gate_weights[:, i], [0.1, 0.5, 0.9]).tolist()
                for i, name in enumerate(config["views"])
            },
        }
        _atomic_csv(rows, checkpoint)
        _atomic_json(fold_diagnostic, diagnostic_path)
        all_rows.append(rows)
        diagnostics.append(fold_diagnostic)
        print(f"[M8.13] {number}/{len(folds)} trained; "
              f"guard={result.diagnostics['selected_by_inner_oof']}", flush=True)

    oof = pd.concat(all_rows, ignore_index=True)
    reports = assess(oof, len(ids))
    _atomic_csv(oof, output / "oof_PRIVATE.csv")
    for name, table in reports.items():
        _atomic_csv(table, output / f"{name}_PRIVATE.csv")
    _atomic_json(diagnostics, output / "gate_diagnostics_PRIVATE.json")
    return {**reports, "oof": oof, "diagnostics": diagnostics}
