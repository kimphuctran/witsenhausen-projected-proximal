"""Check the regenerated 61-node certificate against the stored experiment."""
from pathlib import Path
import json
import numpy as np

def verify():
    ref = json.loads(Path("data/certificate.json").read_text())
    run = json.loads(Path("results/certificate.json").read_text())
    if run["surrogate_order"] != 61 or not run["strict_inclusion"]:
        raise ValueError("Expected strict Krawczyk inclusion at order 61")
    for (lo, hi), (a, b) in zip(run["box"], run["krawczyk_image"], strict=True):
        if not lo < a <= b < hi:
            raise ValueError("Krawczyk image outside box")
    if run["verified_symmetric_jacobian_eigenvalue_lower"] <= 0:
        raise ValueError("Nonpositive Jacobian lower bound")
    for key in ["support_masses", "surrogate_refined_q", "validated_surrogate_cost"]:
        np.testing.assert_allclose(run[key], ref[key], rtol=0, atol=1e-10)
    print("61-node certificate passed the regression checks.")

if __name__ == "__main__":
    verify()
