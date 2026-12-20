# Validated Projected Proximal Optimization for Witsenhausen’s Counterexample

Kim-Phuc Tran · **Under review**

[Open the diagnostics in Google Colab](https://colab.research.google.com/github/kimphuctran/witsenhausen-projected-proximal/blob/master/diagnostics.ipynb)

How much does a stationary point move when the quadrature rule changes? The notebook compares Gauss–Hermite orders and evaluates the continuous Gaussian gradient at the 61-node solution. The experiment uses a 201-point state grid with a fixed odd staircase partition and three positive reconstruction levels.

## Reproduce the finite certificate

From the repository root with Python 3.12, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/witsenhausen_complete_certified_solver.py
python verify.py
```

The solver reads the block labels in data/staircase_controller.csv. It defaults to 61 nodes and a box radius of 1e-7. The checks compare the regenerated results/certificate.json with data/certificate.json, test strict inclusion of the Krawczyk image and check the lower bound on the symmetric Jacobian. The stored quadrature nodes and weights include their hexadecimal representations in data/gauss_hermite_rule.csv.

## Check the cost at the stored controller

```bash
python code/witsenhausen_validated_quadrature.py data/staircase_controller.csv --truncation 12 --target-width 2e-6
```

This separate calculation uses interval quadrature and a Gaussian tail bound. It can take considerably longer than the finite certificate. Compare the printed total interval with the continuous cost enclosure in data/certificate.json.

The Krawczyk inclusion concerns the fixed binary64 quadrature map on the reduced family. The continuous cost enclosure concerns one controller. Continuous stationarity and global optimality remain separate questions.
