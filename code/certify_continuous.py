"""Reproduce the local certificates in CONTINUOUS.md with Arb ball arithmetic.

All centres are input data, never assumed to be roots. No optimiser, floating
point quadrature, or floating point eigenvalue enters the inclusion tests.
Run from the repository root with python code/certify_continuous.py.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

from flint import arb, arb_mat, ctx

ROOT = Path(__file__).resolve().parents[1]
GRID = (6.52419124945827, 13.15837803243659, 19.939957939905433)
DEN, LIMIT = 384, 40  # h = 1/DEN, both endpoints included
LEVEL = (2, 1, 0, None, 0, 1, 2)
SIGN = (-1, -1, -1, 0, 1, 1, 1)


def require(ok, message):
    if not ok:
        raise ArithmeticError(message)


def zeros(n):
    return [arb(0) for _ in range(n)]


def matrix(n):
    return [zeros(n) for _ in range(n)]


def interval(x):
    """JSON binary64 endpoints checked to enclose the entire Arb ball."""
    require(x.is_finite(), "non-finite interval")
    lo = math.nextafter(float(x.lower()), -math.inf)
    hi = math.nextafter(float(x.upper()), math.inf)
    require(arb(lo) < x < arb(hi), "endpoint conversion failed")
    return [lo, hi]


def bounds(xs):
    return [interval(x) for x in xs]


def read_csv(name):
    with (ROOT / "data" / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def density(z):
    return (-z * z / 2).exp() / (2 * arb.pi()).sqrt()


def grid_data():
    """Hull the ideal Voronoi model, binary64 CSV and compressed experiment."""
    rows = read_csv("staircase_controller.csv")
    require(len(rows) == 201, "expected 201 states")
    raw = [arb(float(row["p"])) for row in rows]
    require(all(p > 0 for p in raw), "nonpositive mass")
    total = sum(raw)
    edges = (
        [arb(0)]
        + [((arb(18 * i + 9) / 500 / arb(2).sqrt()).erf() + 1) / 2 for i in range(-100, 100)]
        + [arb(1)]
    )
    candidates = []
    for mode in ("ideal", "csv", "normalized"):
        p, b, c = zeros(7), zeros(3), arb(0)
        for i, row in enumerate(rows):
            j = i - 100
            x = arb(18 * j) / 100 if mode == "ideal" else arb(float(row["x"]))
            w = edges[i + 1] - edges[i] if mode == "ideal" else raw[i]
            if mode == "normalized":
                w /= total
            block = int(row["level_block"])
            # round(|0.18 j|/6.54155) with integer arithmetic
            require(block == (36000 * abs(j) + 654155) // 1308310, "unexpected partition")
            sign = (j > 0) - (j < 0)
            require((j == 0 and x == 0) or sign * x > 0, "invalid state sign")
            p[3 + sign * block] += w
            if block:
                b[block - 1] += w * abs(x)
            c += w * x * x
        candidates.append((p, [p[2 - i] + p[4 + i] for i in range(3)], b, c))

    ref = json.loads((ROOT / "data/certificate.json").read_text())
    candidates.append(
        (
            list(map(arb, ref["support_masses"])),
            list(map(arb, (0.4556486161482024, 0.0486404801899773, 0.0011220040634199254))),
            list(map(arb, (2.614059847136807, 0.5624135144331244, 0.019380449427271598))),
            candidates[1][3],
        )
    )
    p, m, b, c = candidates[0]
    for pp, mm, bb, cc in candidates[1:]:
        p = [a.union(d) for a, d in zip(p, pp)]
        m = [a.union(d) for a, d in zip(m, mm)]
        b = [a.union(d) for a, d in zip(b, bb)]
        c = c.union(cc)
    k2 = (arb(1) / 25).union(arb(0.2) ** 2).union(arb(0.2**2))
    return p, m, b, c, k2


def grid_model(theta, data):
    """Support, mass derivatives and exact quadratic control contribution."""
    n = len(theta)
    require(n == 3, "expected three positive levels")
    g, H = zeros(n), matrix(n)
    # Entries are (threshold index, first, second) derivatives of each mass.
    changes = [[] for _ in range(7)]
    q = theta
    require(0 < q[0] < q[1] < q[2] < 24, "level constraints")
    s = [-q[2], -q[1], -q[0], arb(0), *q]
    p, m, b, c, k2 = data
    value = k2 * (c + sum(m[i] * q[i] ** 2 - 2 * b[i] * q[i] for i in range(len(q))))
    for i in range(len(q)):
        g[i] = 2 * k2 * (m[i] * q[i] - b[i])
        H[i][i] = 2 * k2 * m[i]
    return s, p, changes, value, g, H, LEVEL, SIGN


def error_budget():
    """Uniform per-entry bounds, including the omitted discrete tails."""
    C = arb(10) ** 11
    r = arb(LIMIT - 24)
    require(r >= 12, "invalid tail cutoff")
    mesh = 32 * C / ((2 * arb.pi() * DEN / 24).exp() - 1)
    tail = 4 * C * (r + 2 + 2 / r) * density(r)
    require(mesh + tail < arb("1e-30"), "insufficient quadrature accuracy")
    return mesh, tail


def integrate(theta, model, hessian=False):
    """Integrate at fixed observation y. Return (value, gradient) or Hessian."""
    s, p, changes, value, g, H, levels, signs = model(theta)
    n = len(theta)
    require(
        all(w > arb("0.0001") for w in p) and sum(p) < 2, "mass assumptions of strip bound failed"
    )
    for derivatives in changes:
        for _, dp, ddp in derivatives:
            require(
                abs(dp) < arb("0.08") and abs(ddp) < arb("0.01"),
                "threshold density derivative bound failed",
            )
    m0, m1 = arb(0), zeros(n)
    m2 = matrix(n)
    lower = [(i, j) for i in range(n) for j in range(i + 1)]
    scale = 1 / (2 * arb.pi()).sqrt()
    for k in range(-LIMIT * DEN, LIMIT * DEN + 1):
        y = arb(k) / DEN
        d = [y - u for u in s]
        phi = [scale * (-u * u / 2).exp() for u in d]
        w = [a * b for a, b in zip(p, phi)]
        A = sum(w)
        require(A > 0, "unresolved observation density")
        mu = sum(a * b for a, b in zip(w, s)) / A
        D = zeros(n)
        for i, (wi, si) in enumerate(zip(w, s)):
            e, z, j, sign = si - mu, d[i], levels[i], signs[i]
            e2 = e * e
            if not hessian:
                m0 += wi * e2
                if sign:
                    m1[j] += sign * wi * (z * e2 + 2 * e)
                for a, dp, _ in changes[i]:
                    m1[a] += phi[i] * dp * e2
                continue
            if sign:
                D[j] += sign * wi * (1 + z * e)
                m2[j][j] += wi * ((z * z - 1) * e2 + 4 * z * e + 2)
            for a, dp, ddp in changes[i]:
                D[a] += phi[i] * dp * e
                m2[a][a] += phi[i] * ddp * e2
                if sign:
                    m2[a][j] += sign * phi[i] * dp * (z * e2 + 2 * e)
        if hessian:
            factor = 2 / A
            for a, b in lower:
                m2[a][b] -= factor * D[a] * D[b]
    allowance = arb(0, sum(error_budget()))
    if hessian:
        for i, j in lower:
            H[i][j] = H[j][i] = H[i][j] + m2[i][j] / DEN + allowance
        return H
    return value + m0 / DEN + allowance, [g[i] + m1[i] / DEN + allowance for i in range(n)]


def positive_pivots(H, shift):
    """Interval LDL^T on the symmetric part, with a prescribed positive shift."""
    n = len(H)
    require(shift > 0, "positive spectral floor required")
    S = [[(H[i][j] + H[j][i]) / 2 for j in range(n)] for i in range(n)]
    pivots = []
    for k in range(n):
        pivot = S[k][k] - shift
        require(pivot > 0, f"nonpositive pivot {k}: {pivot}")
        pivots.append(pivot)
        for i in range(k + 1, n):
            for j in range(k + 1, i + 1):
                S[i][j] -= S[i][k] * S[j][k] / pivot
    return pivots


def inclusion(center, radius, g, H, floor):
    """Certify a contraction on the specified box in displacement coordinates."""
    n = len(center)
    C = arb_mat(H).mid().inv().mid()
    I = arb_mat([[int(i == j) for j in range(n)] for i in range(n)])
    R = I - C * arb_mat(H)
    rows = [sum(x.abs_upper() for x in row) for row in R.tolist()]
    require(all(v < 1 for v in rows), "contraction bound failed")
    shift = -(C * arb_mat([[x] for x in g]))
    dx = [shift[i, 0] + arb(0, rows[i] * radius) for i in range(n)]
    require(all(abs(v) < radius for v in dx), "strict inclusion failed")
    pivots = positive_pivots(H, arb(floor))
    report = {
        "center": [float(x) for x in center],
        "radius": float(radius),
        "box": bounds([x + arb(0, radius) for x in center]),
        "gradient_at_center": bounds(g),
        "jacobian_on_box": [bounds(row) for row in H],
        "preconditioner_enclosure": [bounds(row) for row in C.tolist()],
        "contraction_row_bounds": [interval(x)[1] for x in rows],
        "image_minus_center": bounds(dx),
        "image": bounds([x + d for x, d in zip(center, dx)]),
        "strict_inclusion": True,
        "symmetric_eigenvalue_floor": floor,
        "shifted_ldl_pivots": bounds(pivots),
    }
    return report, dx


def continuous(center, radius, floor, model):
    x = list(map(arb, center))
    r = arb(radius)
    box = [v + arb(0, r) for v in x]
    J, g = integrate(x, model)
    H = integrate(box, model, hessian=True)
    report, dx = inclusion(x, r, g, H, floor)
    # Taylor at the centre, with the actual Krawczyk displacement enclosure.
    Jstar = J + sum(v * d for v, d in zip(g, dx))
    Jstar += sum(a * b * c for a, row in zip(dx, H) for b, c in zip(row, dx)) / 2
    report["cost_at_center"] = interval(J)
    report["cost_at_root"] = interval(Jstar)
    return report, Jstar


def fixed_rule(theta, data, jacobian=False):
    """Recheck the exact stored 61-node map in state-conditioned coordinates."""
    s, p, _, value, g, H, _, _ = grid_model(theta, data)
    B = [[SIGN[i] * int(LEVEL[i] == j) for j in range(3)] for i in range(7)]
    rule = read_csv("gauss_hermite_rule.csv")
    require(len(rule) == 61, "expected 61 nodes")
    for row in rule:
        z, w = (arb(float.fromhex(row[k + "_hex"])) for k in ("node", "weight"))
        require(w > 0, "weight sign")
        for i in range(7):
            a = LEVEL[i]
            if jacobian and not SIGN[i]:
                continue
            d = [v - s[i] if j != i else arb(0) for j, v in enumerate(s)]
            v = [p[j] * (-((z - d[j]) ** 2) / 2).exp() for j in range(7)]
            total = sum(v)
            require(total > 0, "unresolved GH denominator")
            u = [x / total for x in v]
            m = sum(x * y for x, y in zip(u, d))
            raw = sum(x * y * y for x, y in zip(u, d))
            var = raw - m * m
            weight = 2 * SIGN[i] * p[i] * w
            if not jacobian:
                value += p[i] * w * m * m
                if SIGN[i]:
                    g[a] -= weight * m * (1 - var)
                continue
            for b in range(3):
                # Differentiate the two normalised posterior moments of d.
                dm, dr = arb(0), arb(0)
                for j in range(7):
                    slope = B[j][b] - B[i][b]
                    if slope:
                        log_derivative = (z - d[j]) * slope
                        dm += u[j] * (slope + (d[j] - m) * log_derivative)
                        dr += u[j] * (2 * d[j] * slope + (d[j] ** 2 - raw) * log_derivative)
                H[a][b] -= weight * (dm * (1 - var) - m * (dr - 2 * m * dm))
    return H if jacobian else (value, g)


def certify():
    with ctx.workprec(144):
        data = grid_data()

        def model(x):
            return grid_model(x, data)

        ref = json.loads((ROOT / "data/certificate.json").read_text())
        old = list(map(arb, ref["surrogate_refined_q"]))
        r = arb("1e-7")
        box = [v + arb(0, r) for v in old]
        cost61, f = fixed_rule(old, data)
        D = fixed_rule(box, data, jacobian=True)
        finite, _ = inclusion(old, r, f, D, "0.00051")
        finite["fixed_rule_cost_at_center"] = interval(cost61)

        # A failed transfer budget alone cannot exclude a root. Bound G over
        # the whole old box from G(c) and the mean-value theorem instead.
        old_cost, g = integrate(old, model)
        # Binary64 addition in the old file rounded two edges outwards.
        outer = arb("1.000001e-7")
        for v, pair in zip(old, ref["box"], strict=True):
            require(all(abs(arb(x) - v) < outer for x in pair), "legacy box mismatch")
        H = integrate([v + arb(0, outer) for v in old], model, hessian=True)
        whole = [v + arb(0, outer * sum(x.abs_upper() for x in row)) for v, row in zip(g, H)]
        require(whole[1] < arb("-0.00036"), "old box exclusion inconclusive")
        current, cost = continuous(GRID, "1e-7", "0.00039", model)
        require(old_cost - cost > 0, "cost ordering inconclusive")
        mesh, tail = error_budget()
        return {
            "scope": (
                "Three ordered positive levels, fixed labels on 201 states. "
                "Continuous refers to the Gaussian observation noise."
            ),
            "arithmetic_bits": ctx.prec,
            "mesh_denominator": DEN,
            "observation_cutoff": LIMIT,
            "mesh_error_upper": interval(mesh)[1],
            "discrete_tail_upper": interval(tail)[1],
            "gh61": finite,
            "continuous_at_gh61": {
                "exclusion_radius": float(outer),
                "cost_at_center": interval(old_cost),
                "gradient_at_center": bounds(g),
                "gradient_on_box": bounds(whole),
                "jacobian_on_box": [bounds(row) for row in H],
            },
            "continuous": current,
            "continuous_cost_drop": interval(old_cost - cost),
        }


def save(name, report):
    target = ROOT / "results" / name
    target.parent.mkdir(exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    report = certify()
    save("continuous_certificate.json", report)
    print("Continuous gradient on the GH61 box:", report["continuous_at_gh61"]["gradient_on_box"])
    print("Continuous local minimum:", report["continuous"]["cost_at_root"])
    print("Cost decrease:", report["continuous_cost_drop"])
