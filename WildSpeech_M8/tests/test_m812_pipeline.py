"""Synthetic contracts for the M8.12 item-response architecture."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1] / 'src'
sys.path.insert(0, str(ROOT))

from wildspeech_m812.pipeline import _edit_count, _score_predictions, fit_head, profile


def synthetic_clips():
    rows = []
    for student in range(12):
        for item in range(4):
            rows.append({
                'subject_id': f's{student:02d}',
                'task': 'blending' if item < 2 else 'deletion',
                'expected_text': f'item {item}',
                'item_score': float((student + item) % 2),
                'word_asr_available': item % 2 == 0,
                'child_candidate': True,
            })
    return pd.DataFrame(rows)


def synthetic_features(clips):
    rng = np.random.default_rng(42)
    features = pd.DataFrame(rng.normal(size=(len(clips), 5)), index=clips.index)
    features.iloc[::7, 0] = np.nan
    return features


def test_word_edit_contract():
    assert _edit_count('[{"kind":"substitution"}]') == 1
    assert _edit_count('') == 0
    with pytest.raises(ValueError):
        _edit_count('{"kind":"substitution"}')


def test_binary_item_scorer_is_bounded_and_finite():
    clips = synthetic_clips()
    features = synthetic_features(clips)
    value, uncertainty = _score_predictions(clips.iloc[:36], clips.iloc[36:], features)
    assert len(value) == 12
    assert np.isfinite(value).all() and np.isfinite(uncertainty).all()
    assert ((value >= 0) & (value <= 1)).all()
    assert (uncertainty >= 0).all()


def test_continuous_item_scorer_is_supported():
    clips = synthetic_clips()
    clips['item_score'] = np.linspace(0, 1, len(clips))
    features = synthetic_features(clips)
    value, uncertainty = _score_predictions(clips.iloc[:36], clips.iloc[36:], features)
    assert np.isfinite(value).all() and np.isfinite(uncertainty).all()
    assert ((value >= 0) & (value <= 1)).all()


def test_profiles_have_stable_task_features_and_student_order():
    clips = synthetic_clips()
    features = synthetic_features(clips)
    train = clips[clips.subject_id.isin([f's{i:02d}' for i in range(8)])]
    valid = clips[clips.subject_id.isin([f's{i:02d}' for i in range(8, 12)])]
    subjects = ['s11', 's08', 's10', 's09']
    predicted = profile(train, valid, features, subjects, observed=False)
    observed = profile(train, valid, features, subjects, observed=True)
    assert predicted.index.tolist() == subjects
    assert predicted.columns.tolist() == observed.columns.tolist()
    assert {'blending_value', 'deletion_adjusted', 'blending_uncertainty'} <= set(predicted)
    assert np.isfinite(predicted.fillna(0).to_numpy()).all()


def test_deployable_profile_ignores_heldout_item_scores():
    clips = synthetic_clips()
    features = synthetic_features(clips)
    train = clips[clips.subject_id.isin([f's{i:02d}' for i in range(8)])]
    valid = clips[clips.subject_id.isin([f's{i:02d}' for i in range(8, 12)])].copy()
    subjects = ['s08', 's09', 's10', 's11']
    first = profile(train, valid, features, subjects, observed=False)
    valid['item_score'] = 1 - valid.item_score
    second = profile(train, valid, features, subjects, observed=False)
    pd.testing.assert_frame_equal(first, second)


def test_student_head_aligns_validation_schema():
    train = pd.DataFrame({'a': [0, 1, 2, 3], 'missing': [np.nan] * 4})
    valid = pd.DataFrame({'a': [4, 5], 'extra': [10, 20]})
    prediction = fit_head(train, np.array([1., 2., 3., 4.]), valid)
    assert prediction.shape == (2,)
    assert np.isfinite(prediction).all()


def test_score_range_is_enforced():
    clips = synthetic_clips()
    clips.loc[0, 'item_score'] = 2.0
    with pytest.raises(ValueError, match=r'\[0, 1\]'):
        _score_predictions(clips.iloc[:36], clips.iloc[36:], synthetic_features(clips))
