"""Immutable M8.8 contracts and preregistered research arms."""
from __future__ import annotations
from dataclasses import dataclass, asdict
import hashlib
import json

TASKS = ("blending", "deletion", "sentence_repetition")
ARMS = ("C0", "E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8")
CONTROLS = ("C0",)
PRIMARY = ("E1", "E5", "E7")
DEFAULT_SCREEN = ("C0", "E1", "E2", "E3", "E4", "E5", "E7")

@dataclass(frozen=True)
class M88Config:
    seed: int = 42
    folds_inner: int = 3
    item_teacher_folds: int = 3
    item_ridge_alpha: float = 20.0
    outcome_ridge_alpha: float = 100.0
    correction_alpha: float = 100.0
    correction_strength: float = .25
    phenotype_clusters: int = 3
    min_phenotype_clips: int = 90
    training_device: str = "cpu"  # explicit 'cuda' enables GPU Ridge; no silent fallback
    allow_unreviewed_child: bool = False
    mode: str = "SCREEN"
    arms: tuple[str, ...] = DEFAULT_SCREEN

    def validate(self):
        if self.mode not in ("SMOKE", "SCREEN", "FULL"):
            raise ValueError("Invalid M8.8 mode")
        if not self.arms or set(self.arms) - set(ARMS) or len(self.arms) != len(set(self.arms)):
            raise ValueError("Invalid/duplicate M8.8 arms")
        from .gpu_ridge import ensure_device
        ensure_device(self.training_device)
        if self.mode == "FULL" and set(self.arms) != set(ARMS):
            raise ValueError("FULL must include all preregistered arms and C0 control")
        if not 0 < self.correction_strength <= 1:
            raise ValueError("Invalid residual strength")
        if self.folds_inner < 2 or self.item_teacher_folds < 2:
            raise ValueError("Inner folds must be >= 2")
        return self

    def signature(self):
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True,
                separators=(",", ":")).encode()).hexdigest()
