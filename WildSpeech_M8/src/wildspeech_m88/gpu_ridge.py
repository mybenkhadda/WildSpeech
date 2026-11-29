"""Optional CUDA Ridge engine for M8.8's item teachers and outcome models.

The original CPU path remains sklearn. The CUDA path retains the same
train-only imputation and standardization semantics but solves the regularized
linear system with PyTorch on GPU. No fold splitting or feature selection is
performed here; callers remain responsible for leakage-safe training.
"""
from __future__ import annotations

import time
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

_FITS = 0
_FIT_SECONDS = 0.0


def ensure_device(device: str) -> str:
    """Explicit CUDA request must not silently fall back to CPU."""
    if device not in ("cpu", "cuda"):
        raise ValueError("training_device must be 'cpu' or 'cuda'")
    if device == "cuda":
        try:
            import torch
        except ImportError as exc:
            raise RuntimeError("CUDA training requires a PyTorch installation") from exc
        if not torch.cuda.is_available():
            raise RuntimeError("M8.8 requested CUDA, but PyTorch has no CUDA device. "
                               "Enable GPU in Colab Runtime > Change runtime type.")
    return device


def training_report():
    result = {"cuda_ridge_fits": _FITS, "cuda_fit_seconds": round(_FIT_SECONDS, 3)}
    try:
        import torch
        if torch.cuda.is_available():
            result["gpu"] = torch.cuda.get_device_name(0)
            result["peak_cuda_allocated_mib"] = round(
                torch.cuda.max_memory_allocated(0) / (1024**2), 2)
    except ImportError:
        pass
    return result


def ridge_model(alpha: float, training_device: str = "cpu", solver: str = "auto"):
    """sklearn baseline on CPU; GPU least-squares solve when requested."""
    ensure_device(training_device)
    if training_device == "cpu":
        return make_pipeline(
            SimpleImputer(strategy="constant", fill_value=0,
                          keep_empty_features=True, add_indicator=True),
            StandardScaler(), Ridge(alpha=float(alpha), solver=solver))
    return CUDARidge(alpha=alpha, device=training_device)


class CUDARidge:
    """Sklearn-compatible fit/predict, fold-local preprocessing and CUDA Ridge.

    Centers the transformed design/label, leaves the intercept unpenalized,
    and solves the smaller of primal/dual systems. Uses float32 for T4 speed;
    compare with CPU before treating tiny score differences as improvements.
    """
    def __init__(self, alpha: float = 100.0, device: str = "cuda"):
        self.alpha = float(alpha)
        self.device = str(device)

    def fit(self, x, y):
        global _FITS, _FIT_SECONDS
        if not np.isfinite(self.alpha) or self.alpha <= 0:
            raise ValueError("Ridge alpha must be positive")
        if self.device != "cpu":
            ensure_device(self.device)
        import torch
        start = time.perf_counter()
        values = np.asarray(y, dtype=np.float64).reshape(-1)
        if not np.isfinite(values).all() or len(x) != len(values):
            raise ValueError("Nonfinite/unaligned Ridge target")
        self.imputer_ = SimpleImputer(strategy="constant", fill_value=0,
                                      keep_empty_features=True, add_indicator=True)
        self.scaler_ = StandardScaler()
        matrix = self.scaler_.fit_transform(self.imputer_.fit_transform(x))
        if matrix.ndim != 2 or matrix.shape[1] < 1 or not np.isfinite(matrix).all():
            raise ValueError("Ridge design contains invalid values")
        self.n_features_in_ = matrix.shape[1]
        with torch.no_grad():
            a = torch.as_tensor(np.ascontiguousarray(matrix, dtype=np.float32),
                                device=self.device)
            b = torch.as_tensor(np.ascontiguousarray(values, dtype=np.float32),
                                device=self.device)
            xbar = a.mean(dim=0)
            ybar = b.mean()
            xc = a - xbar
            yc = b - ybar
            n, p = xc.shape
            if p <= n:
                gram = xc.T @ xc
                gram.diagonal().add_(self.alpha)
                rhs = xc.T @ yc
                coef = torch.linalg.solve(gram, rhs)
            else:
                gram = xc @ xc.T
                gram.diagonal().add_(self.alpha)
                dual = torch.linalg.solve(gram, yc)
                coef = xc.T @ dual
            intercept = ybar - (xbar @ coef)
            self.coef_ = coef.detach().cpu().numpy().astype(np.float64)
            self.intercept_ = float(intercept.detach().cpu())
        if not np.isfinite(self.coef_).all() or not np.isfinite(self.intercept_):
            raise RuntimeError("Nonfinite CUDA Ridge coefficients")
        self.fit_seconds_ = time.perf_counter() - start
        if self.device == "cuda":
            _FITS += 1
            _FIT_SECONDS += self.fit_seconds_
        return self

    def predict(self, x):
        if not hasattr(self, "coef_"):
            raise RuntimeError("Ridge predictor must be fitted")
        matrix = self.scaler_.transform(self.imputer_.transform(x))
        if matrix.shape[1] != self.n_features_in_:
            raise ValueError("Ridge held-out schema mismatch")
        # Small held-out data are faster to score on CPU and keep GPU free.
        return np.asarray(matrix @ self.coef_ + self.intercept_, dtype=float)
