"""Parity, missingness, dual formulation and explicit-device tests for M8.8."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SRC))
from wildspeech_m88.contracts import M88Config
from wildspeech_m88.gpu_ridge import CUDARidge, ridge_model, ensure_device


class TestRidgeBackend(unittest.TestCase):
    def test_parity_cpu_torch_primal_and_dual(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed in CPU-only test environment")
        rng = np.random.default_rng(1337)
        for n, p in ((100, 6), (25, 180), (300, 48)):
            frame = pd.DataFrame(rng.normal(size=(n, p)))
            frame.iloc[0, 0] = np.nan
            frame.iloc[-1, 1] = np.nan
            y = rng.normal(size=n)
            for alpha in (20.0, 100.0):
                sklearn = ridge_model(alpha, "cpu").fit(frame, y)
                torchcpu = CUDARidge(alpha, "cpu").fit(frame, y)
                np.testing.assert_allclose(torchcpu.predict(frame),
                                           sklearn.predict(frame), atol=1e-4, rtol=1e-4)

    def test_unseen_nan_does_not_refit(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        x = pd.DataFrame({"a": [1., 2., np.nan, 4.],
                          "b": [0., 2., 4., np.nan]})
        y = np.array([.1, .2, .5, .9])
        m = CUDARidge(alpha=10, device="cpu").fit(x, y)
        val = pd.DataFrame({"a": [np.nan, 9.], "b": [12., np.nan]})
        a = m.predict(val)
        b = m.predict(val)
        np.testing.assert_array_equal(a, b)

    def test_cpu_default_and_invalid_device(self):
        self.assertEqual(M88Config().training_device, "cpu")
        self.assertEqual(M88Config(training_device="cpu").validate().training_device, "cpu")
        with self.assertRaises(ValueError):
            M88Config(training_device="gpu").validate()
        if not self._cuda():
            with self.assertRaises(RuntimeError):
                ensure_device("cuda")

    @staticmethod
    def _cuda():
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False

    @unittest.skipUnless(__import__("importlib").util.find_spec("torch") is not None,
                         "PyTorch optional")
    def test_cuda_predictions_when_available(self):
        import torch
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available in this environment")
        rng = np.random.default_rng(4)
        x = pd.DataFrame(rng.normal(size=(200, 35)))
        y = rng.normal(size=len(x))
        a = ridge_model(20, "cpu").fit(x, y).predict(x)
        b = ridge_model(20, "cuda").fit(x, y).predict(x)
        np.testing.assert_allclose(b, a, atol=1e-3, rtol=1e-3)


if __name__ == "__main__":
    unittest.main()
