"""Synthetic contracts for the M8.13 outcome-supervised expert mixture."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(ROOT))

from wildspeech_m813.features import build_views, response_profile
from wildspeech_m813.model import CrossFittedMoE, SoftmaxGate, inner_splits
from wildspeech_m813.pipeline import _validate_checkpoint, assess


def test_gate_is_convex_and_reacts_to_reliability():
    rng = np.random.default_rng(4)
    n = 80
    y = rng.normal(size=n)
    means = np.column_stack([y + rng.normal(0, 0.15, n), y + rng.normal(0, 0.7, n)])
    variances = np.column_stack([np.full(n, 0.03), np.full(n, 0.5)])
    reliability = pd.DataFrame({"coverage": rng.uniform(size=n)})
    gate = SoftmaxGate().fit(reliability, means, variances, y)
    weights = gate.weights(reliability, means, variances)
    assert weights.shape == means.shape
    assert np.allclose(weights.sum(axis=1), 1.0)
    assert (weights >= 0).all() and (weights <= 1).all()
    assert weights[:, 0].mean() > weights[:, 1].mean()


def test_group_inner_folds_never_share_a_school():
    groups = np.repeat(np.arange(9), 4)
    for fit, hold in inner_splits(len(groups), groups=groups, n_splits=3):
        assert set(groups[fit]).isdisjoint(set(groups[hold]))


def test_response_profile_does_not_read_heldout_scores():
    rows = []
    for student in range(15):
        for item in range(6):
            rows.append({
                "subject_id": f"s{student:02d}",
                "task": "blending" if item < 3 else "deletion",
                "expected_text": f"prompt {item}",
                "item_score": float((student + item) % 2),
                "word_asr_available": item % 2 == 0,
                "child_candidate": True,
            })
    clips = pd.DataFrame(rows)
    rng = np.random.default_rng(42)
    features = pd.DataFrame(rng.normal(size=(len(clips), 8)), index=clips.index)
    train = clips[clips.subject_id.isin([f"s{i:02d}" for i in range(10)])]
    valid = clips[clips.subject_id.isin([f"s{i:02d}" for i in range(10, 15)])].copy()
    ids = [f"s{i:02d}" for i in range(10, 15)]
    first = response_profile(train, valid, features, ids)
    valid["item_score"] = 1.0 - valid.item_score
    second = response_profile(train, valid, features, ids)
    pd.testing.assert_frame_equal(first, second)
    assert np.isfinite(first.fillna(0).to_numpy()).all()


def test_cross_fitted_moe_returns_all_guarded_predictions():
    rng = np.random.default_rng(12)
    n, m = 54, 12
    latent = rng.normal(size=n + m)
    y = 3.0 * latent[:n] + rng.normal(0, 0.2, n)
    train_views = {
        "strong": pd.DataFrame({"x": latent[:n], "noise": rng.normal(size=n)}),
        "weak": pd.DataFrame({"x": rng.normal(size=n), "missing": np.nan}),
    }
    valid_views = {
        "strong": pd.DataFrame({"x": latent[n:], "noise": rng.normal(size=m)}),
        "weak": pd.DataFrame({"x": rng.normal(size=m), "missing": np.nan}),
    }
    train_reliability = pd.DataFrame({"coverage": rng.uniform(size=n)})
    valid_reliability = pd.DataFrame({"coverage": rng.uniform(size=m)})
    model = CrossFittedMoE(("strong", "weak"), n_splits=3, seed=8,
                           seeds=(8,), iterations=35, depth=2)
    result = model.fit_predict(train_views, y, valid_views,
                               train_reliability, valid_reliability)
    assert {"expert_strong", "expert_weak", "equal", "soft_moe", "guarded_moe"} == set(result.predictions)
    assert all(np.isfinite(value).all() and len(value) == m
               for value in result.predictions.values())
    assert np.allclose(result.gate_weights.sum(axis=1), 1.0)
    assert result.diagnostics["selected_by_inner_oof"] in result.predictions


def test_view_builder_has_six_distinct_registered_views():
    ids = pd.Index(["a", "b", "c"])
    base = pd.DataFrame({"s2_theta": [1, 2, 3], "i1_answer": [0, 1, 0]}, index=ids)
    response = pd.DataFrame({"blend_value": [0.1, 0.2, 0.3]}, index=ids)
    acoustic = pd.DataFrame({"blend_mel": [1.0, 1.5, 2.0]}, index=ids)
    views = build_views(base, response, acoustic)
    assert set(views) == {"screening", "item", "response", "acoustic", "speech", "full"}
    assert all(len(frame) == 3 and frame.shape[1] > 0 for frame in views.values())


def test_active_m813_source_excludes_forbidden_linear_estimator():
    forbidden = "ri" + "dge"
    package = ROOT / "wildspeech_m813"
    for source in package.glob("*.py"):
        assert forbidden not in source.read_text().lower()


def test_full_assessment_uses_pooled_repeat_coverage_and_corrected_comparison():
    rng = np.random.default_rng(81)
    rows = []
    n_students = 25
    truth = rng.normal(100, 10, n_students)
    for scheme in ("student", "school"):
        for repeat in range(10):
            permutation = rng.permutation(n_students)
            folds = np.array_split(permutation, 5)
            for fold, positions in enumerate(folds):
                for position in positions:
                    full = truth[position] + rng.normal(0, 5)
                    rows.append({
                        "scheme": scheme, "repeat": repeat, "fold": fold,
                        "pos": position, "subject_id": f"s{position:02d}",
                        "y_true": truth[position], "pred_expert_full": full,
                        "pred_guarded_moe": 0.8 * full + 0.2 * truth[position],
                    })
    report = assess(pd.DataFrame(rows), n_students)
    assert set(report) == {"summary", "repeats", "folds", "comparisons"}
    assert len(report["repeats"]) == 40
    assert set(report["comparisons"].model) == {"guarded_moe"}
    assert report["comparisons"].n_folds.eq(50).all()


def test_checkpoint_requires_finite_convex_gate_evidence():
    class Fold:
        scheme = "student"
        repeat = 0
        fold = 0

    ids = np.array(["a", "b"])
    labels = np.array([90.0, 110.0])
    rows = pd.DataFrame({
        "scheme": ["student", "student"], "repeat": [0, 0], "fold": [0, 0],
        "pos": [0, 1], "subject_id": ids, "y_true": labels,
        "pred_guarded_moe": [92.0, 108.0],
        "gate_weight_a": [0.7, 0.2], "gate_weight_b": [0.3, 0.8],
        "expert_variance_a": [2.0, 3.0], "expert_variance_b": [4.0, 5.0],
        "soft_moe_std": [2.1, 2.4], "gate_entropy": [0.61, 0.50],
    })
    evidence = ("gate_weight_a", "gate_weight_b", "expert_variance_a",
                "expert_variance_b", "soft_moe_std", "gate_entropy")
    _validate_checkpoint(rows, Fold(), ids, labels, [0, 1],
                         ("pred_guarded_moe",), evidence)
    rows.loc[0, "gate_weight_a"] = 0.9
    try:
        _validate_checkpoint(rows, Fold(), ids, labels, [0, 1],
                             ("pred_guarded_moe",), evidence)
    except RuntimeError as error:
        assert "convex" in str(error)
    else:
        raise AssertionError("Invalid gate weights were accepted")
