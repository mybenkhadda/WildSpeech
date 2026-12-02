"""M8.12 cross-fitted item-response profiles on the frozen WildSpeech folds."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import GroupKFold, KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


PREDICTION_COLUMNS = (
    'pred_I5_frozen', 'pred_speech', 'pred_i5_speech',
    'pred_i5_speech_tree', 'pred_residual', 'pred_i5_speech_acoustic',
    'pred_observed_diagnostic', 'pred_i5_observed_diagnostic',
)


def _atomic_csv(frame, path):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    frame.to_csv(temporary, index=False)
    os.replace(temporary, path)


def _atomic_json(payload, path):
    path = Path(path)
    temporary = path.with_name(path.name + f'.tmp.{os.getpid()}')
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True))
    os.replace(temporary, path)


def _edit_count(value):
    edits = json.loads(value) if isinstance(value, str) and value else []
    if not isinstance(edits, list):
        raise ValueError('word_edits_json must contain a JSON list')
    return len(edits)


def prepare(data, clips, root):
    from wildspeech_m87.contracts import clip_inventory

    required = {'uid', 'subject_id', 'task', 'expected_text', 'shard', 'shard_row',
                'n_events', 'n_discrepancies', 'child_candidate',
                'word_asr_available', 'word_edits_json'}
    missing = required - set(clips.columns)
    if missing:
        raise ValueError(f'Event cache is missing columns: {sorted(missing)}')
    keys = ['uid', 'subject_id', 'task', 'expected_text']
    official = clip_inventory(data).query("split == 'train'")[keys + ['item_score']]
    frame = official.merge(clips.drop(columns='item_score', errors='ignore'), on=keys,
                           how='outer', validate='one_to_one', indicator=True)
    if not frame.pop('_merge').eq('both').all():
        raise ValueError('Event cache and official training inventory differ')
    features = frame[['n_events', 'n_discrepancies', 'child_candidate', 'word_asr_available']].astype(float)
    length = frame.expected_text.fillna('').str.split().str.len().clip(lower=1)
    features['prompt_words'] = length
    features['word_error_rate'] = (frame.word_edits_json.map(_edit_count) / length
                                   ).where(frame.word_asr_available)
    bands = np.full((len(frame), 32), np.nan)
    for shard, group in frame.groupby('shard'):
        shard_path = Path(root) / 'shards' / f'{shard}.npz'
        if not shard_path.is_file():
            raise FileNotFoundError(f'Missing event-patch shard: {shard_path}')
        with np.load(shard_path, allow_pickle=False) as bank:
            patches, masks = bank['patches'], bank['masks']
            for idx, row in group.shard_row.items():
                shard_row = int(row)
                if shard_row < 0 or shard_row >= len(patches):
                    raise IndexError(f'Invalid shard_row={shard_row} for {shard_path}')
                valid = patches[shard_row][masks[shard_row]]
                if len(valid):
                    bands[idx] = valid.mean(axis=(0, 2), dtype=np.float32)
    acoustic = pd.DataFrame(bands, columns=[f'mel_{i}' for i in range(32)])
    return frame, features.join(acoustic)


def _score_predictions(fit, rows, features):
    score = pd.to_numeric(fit.item_score, errors='coerce')
    if not score.between(0, 1).all():
        raise ValueError('M8.12 expects item_score in [0, 1]')
    train_x = features.loc[fit.index]
    valid_x = features.loc[rows.index]
    binary = score.nunique() > 1 and set(score.unique()).issubset({0.0, 1.0})
    if binary:
        estimator = LogisticRegression(max_iter=500, class_weight='balanced', random_state=42)
        model = make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True),
                              StandardScaler(), estimator)
        model.fit(train_x, score.astype(int))
        probability = model.predict_proba(valid_x)
        classes = model[-1].classes_.astype(float)
        value = probability @ classes
    else:
        model = make_pipeline(SimpleImputer(add_indicator=True, keep_empty_features=True),
                              StandardScaler(), Ridge(alpha=20))
        model.fit(train_x, score)
        value = np.clip(model.predict(valid_x), 0, 1)
    uncertainty = -(value * np.log(np.clip(value, 1e-12, 1)) +
                    (1 - value) * np.log(np.clip(1 - value, 1e-12, 1)))
    return value, uncertainty


def profile(train, valid, features, subjects, observed=False):
    blocks = []
    for task, rows in valid.groupby('task'):
        fit = train.loc[train.task.eq(task) & train.item_score.notna()]
        if fit.empty:
            raise ValueError(f'Missing training scores for {task}')
        score = fit.item_score.astype(float)
        counts = fit.assign(score=score).groupby('expected_text').score.agg(['sum', 'count'])
        prior = (counts['sum'] + 5 * score.mean()) / (counts['count'] + 5)
        difficulty = rows.expected_text.map(prior).fillna(score.mean())
        if observed:
            value = pd.to_numeric(rows.item_score, errors='coerce').clip(0, 1)
            uncertainty = np.zeros(len(rows))
        else:
            value, uncertainty = _score_predictions(fit, rows, features)
        part = pd.DataFrame(dict(subject=rows.subject_id, value=value, adjusted=value-difficulty,
                                 uncertainty=uncertainty,
                                 p_low=1 - value, p_full=value,
                                 asr=rows.word_asr_available.astype(float),
                                 usable=rows.child_candidate.astype(float)))
        for name, mask in [('easier', difficulty >= prior.median()), ('harder', difficulty < prior.median())]:
            part[name] = part.adjusted.where(mask)
        grouped = part.groupby('subject')
        block = grouped.mean().join(grouped.adjusted.std().rename('spread'))
        block['responses'] = grouped.size()
        blocks.append(block.add_prefix(f'{task}_'))
    return pd.concat(blocks, axis=1).reindex(subjects)


def fit_head(x, y, v):
    model = make_pipeline(SimpleImputer(strategy='constant', fill_value=0,
                                        add_indicator=True, keep_empty_features=True),
                          StandardScaler(), Ridge(alpha=20))
    return model.fit(x, y).predict(v.reindex(columns=x.columns))


def _run_signature(ids, folds, frame):
    source = Path(__file__).read_bytes()
    fold_contract = [{
        'scheme': str(row.scheme), 'repeat': int(row.repeat), 'fold': int(row.fold),
        'train': np.asarray(row.train_pos, dtype=int).tolist(),
        'valid': np.asarray(row.valid_pos, dtype=int).tolist(),
    } for row in folds.itertuples()]
    identity_columns = [column for column in
                        ('uid', 'subject_id', 'task', 'shard', 'shard_row', 'status')
                        if column in frame]
    identity_hash = hashlib.sha256(pd.util.hash_pandas_object(
        frame[identity_columns].astype(str), index=True).values.tobytes()).hexdigest()
    contract = json.dumps({'ids': list(ids), 'folds': fold_contract,
                           'event_identity': identity_hash,
                           'predictions': PREDICTION_COLUMNS},
                          sort_keys=True).encode()
    return hashlib.sha256(source + contract).hexdigest()


def _validate_checkpoint(rows, fold, ids, y, valid_positions):
    expected = np.asarray(valid_positions, dtype=int)
    required = {'scheme', 'repeat', 'fold', 'pos', 'subject_id', 'y_true', *PREDICTION_COLUMNS}
    if required - set(rows.columns):
        raise RuntimeError('Incomplete M8.12 fold checkpoint')
    if rows.pos.to_numpy(int).tolist() != expected.tolist():
        raise RuntimeError('Checkpoint validation positions differ from frozen fold')
    if rows.subject_id.astype(str).tolist() != ids[expected].tolist():
        raise RuntimeError('Checkpoint student identities differ from frozen fold')
    if not np.array_equal(rows.y_true.to_numpy(float), y[expected]):
        raise RuntimeError('Checkpoint outcomes differ from official labels')
    if not (rows['scheme'].eq(fold.scheme).all()
            and rows['repeat'].eq(fold.repeat).all()
            and rows['fold'].eq(fold.fold).all()):
        raise RuntimeError('Checkpoint fold identity mismatch')
    if not np.isfinite(rows[list(PREDICTION_COLUMNS)].to_numpy(float)).all():
        raise RuntimeError('Checkpoint contains invalid predictions')


def evaluate(data, folds, anchor, clips, root, output, resume=True):
    from wildspeech_m811.runner import reference_i5, assess_predictions, _check_full_folds
    from wildspeech_m86.nested_cv import FoldWorkspace

    _check_full_folds(folds)
    frame, features = prepare(data, clips, root)
    ids = data.train_students.index.astype(str).to_numpy()
    y = data.labels.reindex(ids).to_numpy(float)
    acoustic = features.filter(like='mel_').join(frame[['subject_id', 'task']]).groupby(
        ['subject_id', 'task']).mean().unstack().reindex(ids)
    acoustic.columns = ['_'.join(col) for col in acoustic.columns]
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    signature = _run_signature(ids, folds, frame)
    manifest_path = output / 'run_manifest_PRIVATE.json'
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text())
        if manifest.get('signature') != signature:
            raise RuntimeError('Existing M8.12 output was created by different code or data')
    else:
        old_checkpoints = list(output.glob('student_*_PRIVATE.csv')) + list(
            output.glob('school_*_PRIVATE.csv'))
        if old_checkpoints:
            raise RuntimeError('Fold checkpoints exist without an M8.12 run manifest')
        _atomic_json({'signature': signature, 'n_folds': len(folds),
                      'models': list(PREDICTION_COLUMNS)}, manifest_path)
    all_rows = []
    for fold in folds.itertuples():
        tr, va = np.asarray(fold.train_pos), np.asarray(fold.valid_pos)
        checkpoint = output / f'{fold.scheme}_{fold.repeat}_{fold.fold}_PRIVATE.csv'
        if resume and checkpoint.is_file():
            rows = pd.read_csv(checkpoint, dtype={'subject_id': str})
            _validate_checkpoint(rows, fold, ids, y, va)
            all_rows.append(rows)
            print(f'{len(all_rows)}/{len(folds)} resumed', flush=True)
            continue
        train = frame[frame.subject_id.isin(ids[tr])]
        valid = frame[frame.subject_id.isin(ids[va])]
        groups = np.asarray(data.groups)[tr]
        splits = (GroupKFold(3).split(tr, groups=groups) if fold.scheme == 'school'
                  else KFold(3, shuffle=True, random_state=42).split(tr))
        inner_profiles = {False: [], True: []}
        inner_i5 = np.empty(len(tr))
        for a, b in splits:
            workspace = FoldWorkspace(data.train_students, data.train_clips, y, tr[a], tr[b])
            inner_i5[b] = workspace.predict('I5')[0]
            ta = train[train.subject_id.isin(ids[tr[a]])]
            tb = train[train.subject_id.isin(ids[tr[b]])]
            for observed, blocks in inner_profiles.items():
                blocks.append(profile(ta, tb, features, ids[tr[b]], observed))
        if not np.isfinite(inner_i5).all():
            raise RuntimeError('Incomplete inner out-of-fold I5 predictions')
        base = reference_i5(anchor, fold, ids, y)
        rows = pd.DataFrame(dict(scheme=fold.scheme, repeat=fold.repeat, fold=fold.fold,
                                 pos=va, subject_id=ids[va], y_true=y[va], pred_I5_frozen=base))
        for observed, blocks in inner_profiles.items():
            x = pd.concat(blocks).reindex(ids[tr])
            v = profile(train, valid, features, ids[va], observed)
            label = 'observed_diagnostic' if observed else 'speech'
            rows['pred_'+label] = fit_head(x, y[tr], v)
            x, v = x.assign(i5=inner_i5), v.assign(i5=base)
            rows['pred_i5_'+label] = fit_head(x, y[tr], v)
            if not observed:
                from catboost import CatBoostRegressor
                tree = CatBoostRegressor(iterations=180, depth=3, learning_rate=0.035,
                                         verbose=False, random_seed=42, allow_writing_files=False)
                tree.fit(x, y[tr])
                rows['pred_i5_speech_tree'] = tree.predict(v.reindex(columns=x.columns))
                rows['pred_residual'] = base + fit_head(x, y[tr]-inner_i5, v)
                rows['pred_i5_speech_acoustic'] = fit_head(x.join(acoustic), y[tr], v.join(acoustic))
        rows = rows[['scheme', 'repeat', 'fold', 'pos', 'subject_id', 'y_true',
                     *PREDICTION_COLUMNS]]
        _validate_checkpoint(rows, fold, ids, y, va)
        all_rows.append(rows)
        _atomic_csv(rows, checkpoint)
        print(f'{len(all_rows)}/{len(folds)}', flush=True)
    oof = pd.concat(all_rows, ignore_index=True)
    result = assess_predictions(oof, len(ids))
    result['oof'] = oof
    for name, table in result.items():
        _atomic_csv(table, output / f'{name}_PRIVATE.csv')
    return result
