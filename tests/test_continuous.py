"""Regression tests. The independent floating-point checks are diagnostics only."""

import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from flint import arb
from scipy.special import roots_legendre

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
import certify_continuous as cc


def noise_gradient(q):
    """State-conditioned z integral, independent of fixed-y differentiation."""
    x, p, block, _ = np.loadtxt(
        cc.ROOT / "data/staircase_controller.csv", delimiter=",", skiprows=1, unpack=True
    )
    p /= p.sum()
    index = (3 + np.sign(x) * block).astype(int)
    pi = np.bincount(index, weights=p)
    B = np.vstack((-np.eye(3)[::-1], np.zeros(3), np.eye(3)))
    s = B @ q
    g = 0.08 * B[index].T @ (p * (s[index] - x))
    u, w = roots_legendre(32)
    z = (np.arange(-12, 12)[:, None] + 0.5 * (u + 1)).ravel()
    weight = 0.5 * np.tile(w, 24) * np.exp(-(z**2) / 2) / np.sqrt(2 * np.pi)
    y = z[:, None] + s
    post = pi * np.exp(-0.5 * (y[:, :, None] - s) ** 2)
    post /= post.sum(axis=2, keepdims=True)
    mean = post @ s
    variance = post @ (s * s) - mean**2
    return g + 2 * B.T @ (pi * (weight @ ((s - mean) * (1 - variance))))


class CertificateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.run_data = cc.certify()
        cls.saved = json.loads((cc.ROOT / "data/continuous_certificate.json").read_text())

    def test_inclusions_and_cost(self):
        for name in ("gh61", "continuous"):
            run, ref = self.run_data[name], self.saved[name]
            self.assertTrue(run["strict_inclusion"])
            self.assertLess(max(run["contraction_row_bounds"]), 1)
            self.assertLess(np.abs(run["image_minus_center"]).max(), run["radius"])
            self.assertGreater(min(lo for lo, _ in run["shifted_ldl_pivots"]), 0)
            self.assertGreaterEqual(
                float(run["symmetric_eigenvalue_floor"]), float(ref["symmetric_eigenvalue_floor"])
            )
            # Repeated runs may differ in the last bits of outward rounding.
            for field in ("image", "jacobian_on_box", "gradient_at_center"):
                a, b = np.array(run[field]), np.array(ref[field])
                self.assertEqual(a.shape, b.shape)
                self.assertTrue(np.all(a[..., 0] <= b[..., 1]))
                self.assertTrue(np.all(b[..., 0] <= a[..., 1]))
        np.testing.assert_allclose(
            self.run_data["continuous"]["cost_at_root"],
            self.saved["continuous"]["cost_at_root"],
            rtol=0,
            atol=1e-14,
        )
        self.assertGreater(self.run_data["continuous_cost_drop"][0], 5.41e-6)
        old = self.run_data["continuous_at_gh61"]
        self.assertLess(old["gradient_on_box"][1][1], -3.6e-4)

    def test_gaussian_gradient_and_hessian(self):
        for center, field in (("gh61", "continuous_at_gh61"), ("continuous", "continuous")):
            q = np.array(self.run_data[center]["center"])
            entry = self.run_data[field]
            gradient = noise_gradient(q)
            np.testing.assert_allclose(
                gradient, np.mean(entry["gradient_at_center"], axis=-1), atol=1e-13, rtol=0
            )
            # Complex-step columns of the independent gradient.
            H = np.column_stack([noise_gradient(q + 1e-20j * v).imag / 1e-20 for v in np.eye(3)])
            bounds = np.array(entry["jacobian_on_box"])
            self.assertTrue(np.all(bounds[..., 0] <= H + 1e-13))
            self.assertTrue(np.all(bounds[..., 1] >= H - 1e-13))

    def test_boundary_contact_is_rejected(self):
        # For F(x)=x+1 the Newton image touches the left endpoint of [-1,1].
        with self.assertRaises(ArithmeticError):
            cc.inclusion([arb(0)], arb(1), [arb(1)], [[arb(1)]], "0.5")

    def test_indefinite_hessian_is_rejected(self):
        H = [[arb(1), arb(2)], [arb(2), arb(1)]]
        with self.assertRaises(ArithmeticError):
            cc.positive_pivots(H, arb("0.1"))

    def test_inadequate_quadrature_is_rejected(self):
        for setting, value in (("DEN", 32), ("LIMIT", 25)):
            with (
                self.subTest(setting=setting),
                patch.object(cc, setting, value),
                self.assertRaises(ArithmeticError),
            ):
                cc.error_budget()


if __name__ == "__main__":
    unittest.main()
