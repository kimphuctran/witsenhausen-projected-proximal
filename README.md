# Validated Projected Proximal Optimization for Witsenhausen’s Counterexample

**English** · [Français](README.fr.md) · [Nederlands](README.nl.md) · [Tiếng Việt](README.vi.md)

Kim-Phuc Tran · **Under review**

[Open the diagnostics in Google Colab](https://colab.research.google.com/github/kimphuctran/witsenhausen-projected-proximal/blob/master/diagnostics.ipynb)

## Continuous Gaussian noise

$\color{red}{\text{Certified strict local minimum on the fixed partition}}$

The old 61-node box contains no stationary point of the continuous-noise objective. Its second gradient component stays below −0.00036. Solving the gradient equation and checking a new box gives a unique stationary point and strict local minimum there, with cost between **0.171455977308331 and 0.171455977308335**. This experiment fixes the 201-state partition and varies three positive reconstruction levels.

See the [derivation and scope](CONTINUOUS.md), the [reproducible calculation](code/certify_continuous.py) and the [interval record](data/continuous_certificate.json). In the notebook, red passages mark the revision. The final section runs the interval calculation locally or in Colab.

## Why actions can carry information

The first controller observes a state x and pays for a move u. The second sees only y = x + u + noise and tries to estimate the new state x + u. The first move therefore changes both the physical state and the evidence available to the second controller. The team trades off the cost of moving against the cost of a mistaken estimate.

For example, consider states 1.8 and 2.2. Moving both to 2 costs effort but removes the need to distinguish those two states. If other groups move to well-separated levels, the second controller can often identify the intended level despite noise. A proportional rule simply rescales the distance between states. In some regimes a nonlinear staircase can outperform every linear policy. Widely spaced levels also require larger moves, so the advantage depends on the noise, state distribution and cost weights.

### Where to look for this trade-off

| Setting | What the action might communicate | What to measure |
|---|---|---|
| Networked control and IoT | A local actuator can steer a physical quantity towards levels a remote sensor can distinguish. Ordinary quantisation of a message is a separate, explicit channel. | Compare effort and downstream error under the same communication budget. |
| Robots, drones and autonomous vehicles | A visible manoeuvre can convey an intended turn to a teammate with limited radio contact. | In simulation, compare legibility, delay and energy under identical safety constraints. |
| Multi-agent reinforcement learning | A learned first policy may produce clusters that a second agent can decode from a noisy observation. | Compare with an optimised linear pair. Perturb the observation and check whether the coordination benefit disappears. |
| Economics and mechanism design | A costly capacity commitment may reveal private information to a supplier deciding how much to produce. | Specify incentives and beliefs separately. Unlike a control team, the parties may have conflicting objectives. |

### What this study contributes

A staircase seen in a numerical solution may depend on how the noise integral was approximated. The notebook lets you vary the quadrature order while holding the partition fixed. Compare the residual for the finite rule with the continuous gradient before interpreting a candidate as stationary. The certificate checks a local property within the specified finite family. It cannot certify a globally optimal signalling strategy or predict savings in any of the applications above.

For the distinction between signalling through the plant and sending a separate message, see P. Grover and A. Sahai, [Implicit and explicit communication in decentralized control](https://arxiv.org/abs/1010.4854).

## Reproduce the continuous certificate

From the repository root with Python 3.12, run

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/certify_continuous.py
python -m unittest discover -s tests -v
```

The first command after installation computes fresh enclosures in `results/continuous_certificate.json`. The tests independently differentiate a noise-coordinate calculation, check the stored record and exercise rejection conditions.

## Reproduce the original finite calculation

```bash
python code/witsenhausen_complete_certified_solver.py
python verify.py
```

The solver reads the block labels in data/staircase_controller.csv. It defaults to 61 nodes and a box radius of 1e-7. The checks compare the regenerated results/certificate.json with data/certificate.json, test strict inclusion of the Krawczyk image and check the lower bound on the symmetric Jacobian. The stored quadrature nodes and weights include their hexadecimal representations in data/gauss_hermite_rule.csv.

## Check the cost at the stored controller

```bash
python code/witsenhausen_validated_quadrature.py data/staircase_controller.csv --truncation 12 --target-width 2e-6
```

This separate calculation uses interval quadrature and a Gaussian tail bound. It can take considerably longer than the finite certificate. Compare the printed total interval with the continuous cost enclosure in data/certificate.json.

The original `data/certificate.json` records the historical calculation. The independent 144-bit calculation checks the fixed rule again and separately handles the continuous gradient. Neither result establishes global optimality.
