#!/usr/bin/env python3
"""Outward-rounded adaptive Simpson enclosure for a finite-mixture MMSE cost.

The routine is intentionally self-contained.  It uses IEEE-754 double
intervals with every elementary result expanded by ``nextafter`` and fourth-
order interval automatic differentiation.  Simpson remainders are enclosed on
each adaptively bisected cell; the omitted Gaussian tails are bounded
analytically.  Inputs are interpreted as their stored binary floating-point
values.  The code validates a *fixed* controller; the paper explains how the
same oracle is used inside the line search and for gradient enclosures.
"""

from __future__ import annotations

import argparse
import heapq
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def down(x):
    return np.nextafter(np.asarray(x, dtype=float), -np.inf)


def up(x):
    return np.nextafter(np.asarray(x, dtype=float), np.inf)


@dataclass
class IV:
    lo: np.ndarray
    hi: np.ndarray

    @staticmethod
    def point(x) -> "IV":
        a = np.asarray(x, dtype=float)
        return IV(a, a)

    @staticmethod
    def hull(lo, hi) -> "IV":
        return IV(np.asarray(lo, dtype=float), np.asarray(hi, dtype=float))

    def __add__(self, other) -> "IV":
        other = as_iv(other)
        return IV(down(self.lo + other.lo), up(self.hi + other.hi))

    __radd__ = __add__

    def __neg__(self) -> "IV":
        return IV(down(-self.hi), up(-self.lo))

    def __sub__(self, other) -> "IV":
        return self + (-as_iv(other))

    def __rsub__(self, other) -> "IV":
        return as_iv(other) - self

    def __mul__(self, other) -> "IV":
        other = as_iv(other)
        products = np.stack(
            (
                self.lo * other.lo,
                self.lo * other.hi,
                self.hi * other.lo,
                self.hi * other.hi,
            ),
            axis=0,
        )
        return IV(down(np.min(products, axis=0)), up(np.max(products, axis=0)))

    __rmul__ = __mul__

    def reciprocal(self) -> "IV":
        if np.any((self.lo <= 0.0) & (self.hi >= 0.0)):
            raise ZeroDivisionError("interval denominator contains zero")
        return IV(down(1.0 / self.hi), up(1.0 / self.lo))

    def __truediv__(self, other) -> "IV":
        return self * as_iv(other).reciprocal()

    def exp(self) -> "IV":
        # exp is enclosed by a range-reduced Taylor polynomial implemented
        # below; this avoids relying on an unverified system libm.
        lo_box = _exp_point_enclosure(self.lo)
        hi_box = _exp_point_enclosure(self.hi)
        return IV(lo_box.lo, hi_box.hi)

    def square(self) -> "IV":
        """Tight enclosure of x**2, preserving the repeated-operand dependency."""
        alo = np.abs(self.lo)
        ahi = np.abs(self.hi)
        upper = up(np.maximum(alo, ahi) ** 2)
        crosses = (self.lo <= 0.0) & (self.hi >= 0.0)
        lower = down(np.minimum(alo, ahi) ** 2)
        lower = np.where(crosses, 0.0, lower)
        return IV(lower, upper)

    def width(self):
        return up(self.hi - self.lo)

    def abs_sup(self):
        return up(np.maximum(np.abs(self.lo), np.abs(self.hi)))


def as_iv(x) -> IV:
    return x if isinstance(x, IV) else IV.point(x)


_LN2_MID = float.fromhex("0x1.62e42fefa39efp-1")
_LN2 = IV.hull(down(_LN2_MID), up(_LN2_MID))
_EXP_DEGREE = 14
_EXP_COEFF = [
    IV.hull(down(1.0 / math.factorial(j)), up(1.0 / math.factorial(j)))
    for j in range(_EXP_DEGREE + 1)
]
_INV_SQRT_2PI_MID = 0.3989422804014327
_INV_SQRT_2PI = IV.hull(down(_INV_SQRT_2PI_MID), up(_INV_SQRT_2PI_MID))


def _exp_point_enclosure(x) -> IV:
    """Rigorous exp enclosure for finite binary64 x, vectorized over x."""
    xx = np.asarray(x, dtype=float)
    k = np.rint(xx / _LN2_MID).astype(np.int64)
    # r = x-k*log(2); nearest-integer reduction keeps |r| below 1.
    r = IV.point(xx) - IV.point(k.astype(float)) * _LN2
    if np.any(r.abs_sup() > 1.0):
        raise ArithmeticError("exp range reduction left the certified Taylor range")
    poly = _EXP_COEFF[-1]
    for coeff in reversed(_EXP_COEFF[:-1]):
        poly = coeff + r * poly
    rpow = IV.point(r.abs_sup())
    for _ in range(_EXP_DEGREE):
        rpow = rpow * IV.point(r.abs_sup())
    rem = (IV.point(3.0) / IV.point(float(math.factorial(_EXP_DEGREE + 1)))) * rpow
    poly = poly + IV.hull(-rem.hi, rem.hi)

    lo = np.empty_like(xx)
    hi = np.empty_like(xx)
    normal = k >= -1074
    lo[normal] = down(np.ldexp(poly.lo[normal], k[normal]))
    hi[normal] = up(np.ldexp(poly.hi[normal], k[normal]))
    # When the exact result is below the smallest positive subnormal, [0,
    # minsub] is a valid and sharper enclosure than invoking ldexp overflow.
    lo[~normal] = 0.0
    hi[~normal] = np.nextafter(0.0, np.inf)
    return IV(lo, hi)


def iv_sum(x: IV, axis: int) -> IV:
    """Rigorous long-double accumulation with a Higham gamma bound."""
    lo = np.moveaxis(x.lo, axis, -1).astype(np.longdouble)
    hi = np.moveaxis(x.hi, axis, -1).astype(np.longdouble)
    n = lo.shape[-1]
    unit = np.finfo(np.longdouble).eps / 2.0
    # Four times the standard gamma bound leaves ample room for the few
    # long-double operations used to form the bound itself.
    gamma = 4.0 * np.longdouble(n) * unit / (1.0 - 4.0 * np.longdouble(n) * unit)
    slo = np.sum(lo, axis=-1, dtype=np.longdouble)
    shi = np.sum(hi, axis=-1, dtype=np.longdouble)
    elo = gamma * np.sum(np.abs(lo), axis=-1, dtype=np.longdouble)
    ehi = gamma * np.sum(np.abs(hi), axis=-1, dtype=np.longdouble)
    # Conversion to binary64 followed by one outward ulp also covers the final
    # cast.  The gamma term covers every long-double addition.
    return IV(down(np.asarray(slo - elo, dtype=float)), up(np.asarray(shi + ehi, dtype=float)))


ORDER = 4
BINOM = np.array(
    [[math.comb(n, k) if k <= n else 0 for k in range(ORDER + 1)] for n in range(ORDER + 1)]
)


@dataclass
class Jet:
    d: list[IV]

    @staticmethod
    def constant(x) -> "Jet":
        if isinstance(x, IV):
            zero = np.zeros_like(x.lo)
            return Jet([x] + [IV.point(zero) for _ in range(ORDER)])
        zero = np.zeros_like(np.asarray(x, dtype=float))
        return Jet([IV.point(x)] + [IV.point(zero) for _ in range(ORDER)])

    @staticmethod
    def variable(lo: float, hi: float) -> "Jet":
        return Jet(
            [IV.hull(lo, hi), IV.point(1.0)]
            + [IV.point(0.0) for _ in range(ORDER - 1)]
        )

    def __add__(self, other) -> "Jet":
        other = as_jet(other)
        return Jet([self.d[n] + other.d[n] for n in range(ORDER + 1)])

    __radd__ = __add__

    def __neg__(self) -> "Jet":
        return Jet([-x for x in self.d])

    def __sub__(self, other) -> "Jet":
        return self + (-as_jet(other))

    def __rsub__(self, other) -> "Jet":
        return as_jet(other) - self

    def __mul__(self, other) -> "Jet":
        other = as_jet(other)
        out: list[IV] = []
        for n in range(ORDER + 1):
            value = IV.point(0.0)
            for k in range(n + 1):
                value = value + BINOM[n, k] * self.d[k] * other.d[n - k]
            out.append(value)
        return Jet(out)

    __rmul__ = __mul__

    def reciprocal(self) -> "Jet":
        out = [self.d[0].reciprocal()]
        for n in range(1, ORDER + 1):
            value = IV.point(0.0)
            for k in range(1, n + 1):
                value = value + BINOM[n, k] * self.d[k] * out[n - k]
            out.append(-out[0] * value)
        return Jet(out)

    def __truediv__(self, other) -> "Jet":
        return self * as_jet(other).reciprocal()

    def exp(self) -> "Jet":
        out = [self.d[0].exp()]
        for n in range(1, ORDER + 1):
            value = IV.point(0.0)
            for k in range(1, n + 1):
                value = value + BINOM[n - 1, k - 1] * self.d[k] * out[n - k]
            out.append(value)
        return Jet(out)

    def square(self) -> "Jet":
        out: list[IV] = [self.d[0].square()]
        for n in range(1, ORDER + 1):
            value = IV.point(0.0)
            for k in range(n + 1):
                value = value + BINOM[n, k] * self.d[k] * self.d[n - k]
            out.append(value)
        return Jet(out)


def as_jet(x) -> Jet:
    return x if isinstance(x, Jet) else Jet.constant(x)


def jet_sum(x: Jet, axis: int) -> Jet:
    return Jet([iv_sum(v, axis) for v in x.d])


class CostIntegrand:
    def __init__(self, s: np.ndarray, p: np.ndarray, tau: float):
        self.s = np.asarray(s, dtype=float)
        self.p = np.asarray(p, dtype=float)
        self.tau = float(tau)
        self.offset = self.s[:, None] - self.s[None, :]

    def jet(self, a: float, b: float) -> Jet:
        z = Jet.variable(a, b)
        u = z + self.offset
        kernels = (-0.5 / self.tau**2 * u * u).exp() * self.p[None, :]
        den = jet_sum(kernels, axis=1)
        num = jet_sum(kernels * self.s[None, :], axis=1)
        decoder = num / den
        # Keep the Jet on the left; NumPy's reflected-object dispatch is not
        # reliable for ndarray - Jet.
        residual = (-decoder) + self.s
        density = (-0.5 / self.tau**2 * z * z).exp() * (
            _INV_SQRT_2PI / IV.point(self.tau)
        )
        by_state = residual.square() * density
        return jet_sum(by_state * self.p, axis=0)

    def value(self, z: float) -> IV:
        zz = IV.point(z)
        u = zz + self.offset
        kernels = (-0.5 / self.tau**2 * u * u).exp() * self.p[None, :]
        den = iv_sum(kernels, axis=1)
        num = iv_sum(kernels * self.s[None, :], axis=1)
        decoder = num / den
        residual = IV.point(self.s) - decoder
        density = (_INV_SQRT_2PI / IV.point(self.tau)) * (
            -0.5 / self.tau**2 * zz * zz
        ).exp()
        return iv_sum(residual.square() * density * self.p, axis=0)


@dataclass
class Cell:
    a: float
    b: float
    enclosure: IV
    score: float


def enclose_cell(fun: CostIntegrand, a: float, b: float) -> Cell:
    m = 0.5 * (a + b)
    fa, fm, fb = fun.value(a), fun.value(m), fun.value(b)
    h = IV.point(b - a)
    simpson = (h / IV.point(6.0)) * (fa + 4.0 * fm + fb)
    fourth = float(fun.jet(a, b).d[4].abs_sup())
    h5 = h * h * h * h * h
    remainder_box = (h5 / IV.point(2880.0)) * IV.point(fourth)
    remainder = float(remainder_box.hi)
    enclosure = simpson + IV.hull(-remainder, remainder)
    return Cell(a, b, enclosure, float(enclosure.width()))


def adaptive_enclosure(
    fun: CostIntegrand,
    truncation: float,
    target_width: float,
    initial_cells: int,
    max_cells: int,
) -> tuple[IV, int]:
    edges = np.linspace(-truncation, truncation, initial_cells + 1)
    heap: list[tuple[float, int, Cell]] = []
    cells: dict[int, Cell] = {}
    serial = 0
    for a, b in zip(edges[:-1], edges[1:]):
        cell = enclose_cell(fun, float(a), float(b))
        cells[serial] = cell
        heapq.heappush(heap, (-cell.score, serial, cell))
        serial += 1

    def total() -> IV:
        acc = IV.point(0.0)
        for cell in cells.values():
            acc = acc + cell.enclosure
        return acc

    enclosure = total()
    while float(enclosure.width()) > target_width and len(cells) < max_cells:
        _, key, cell = heapq.heappop(heap)
        if cells.get(key) is not cell:
            continue
        del cells[key]
        mid = 0.5 * (cell.a + cell.b)
        for a, b in ((cell.a, mid), (mid, cell.b)):
            child = enclose_cell(fun, a, b)
            cells[serial] = child
            heapq.heappush(heap, (-child.score, serial, child))
            serial += 1
        # Recompute after a batch of refinements; doing it every cell keeps the
        # stopping rule transparent and the reported interval easy to audit.
        enclosure = total()
    return enclosure, len(cells)


def exact_control_interval(s: np.ndarray, x: np.ndarray, p: np.ndarray, k: float) -> IV:
    terms = IV.point(k) * IV.point(k) * IV.point(p) * (
        IV.point(s) - IV.point(x)
    ) * (IV.point(s) - IV.point(x))
    return iv_sum(terms, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("controller", type=Path)
    parser.add_argument("--tau", type=float, default=1.0)
    parser.add_argument("--k", type=float, default=0.2)
    parser.add_argument("--bound", type=float, default=24.0)
    parser.add_argument("--truncation", type=float, default=8.0)
    parser.add_argument("--target-width", type=float, default=2.0e-6)
    parser.add_argument("--initial-cells", type=int, default=64)
    parser.add_argument("--max-cells", type=int, default=4096)
    args = parser.parse_args()

    df = pd.read_csv(args.controller, float_precision="round_trip")
    x = df["x"].to_numpy(float)
    p = df["p"].to_numpy(float)
    s = df["s_final"].to_numpy(float)
    fun = CostIntegrand(s, p, args.tau)
    estimation, cells = adaptive_enclosure(
        fun,
        args.truncation,
        args.target_width,
        args.initial_cells,
        args.max_cells,
    )

    # |S-g(Y)| <= 2M and P(|Z|>T)=2Q(T/tau).
    # Mills' ratio Q(a) <= phi(a)/a for a>0, evaluated entirely with the
    # verified elementary interval operations above.
    a = IV.point(args.truncation) / IV.point(args.tau)
    phi_a = _INV_SQRT_2PI * (-0.5 * a * a).exp()
    qtail_upper = float((phi_a / a).hi)
    tail = float((IV.point(8.0) * IV.point(args.bound) * IV.point(args.bound) * IV.point(qtail_upper)).hi)
    estimation = estimation + IV.hull(0.0, tail)
    control = exact_control_interval(s, x, p, args.k)
    total = control + estimation

    print(f"cells={cells}")
    print(f"tail_bound={tail:.17g}")
    print(f"control=[{float(control.lo):.17g},{float(control.hi):.17g}]")
    print(f"estimation=[{float(estimation.lo):.17g},{float(estimation.hi):.17g}]")
    print(f"total=[{float(total.lo):.17g},{float(total.hi):.17g}]")
    print(f"total_width={float(total.width()):.17g}")


if __name__ == "__main__":
    main()
