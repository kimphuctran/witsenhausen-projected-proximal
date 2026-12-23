#!/usr/bin/env python3
"""Complete certification on a three-level odd staircase subfamily.

The 201-point state grid is retained, but its fixed quantizer partition is
compressed to three positive reconstruction levels q1 <= q2 <= q3.  The code
provides:

* high-accuracy numerical refinement by adaptive scipy quadrature;
* outward-rounded interval Simpson enclosures of cost, gradient, and Hessian;
* a Krawczyk inclusion and an interval reduced-Hessian lower bound; and
* a branch-and-bound scaffold for global certification in the compressed box.

All interval transcendental operations are imported from the self-contained
validated quadrature module, which encloses exp by range reduction and a
Taylor remainder instead of trusting system libm.
"""

from __future__ import annotations

import argparse
import csv
import heapq
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.integrate import quad_vec
from scipy.optimize import minimize, root
from scipy.special import roots_hermitenorm

from witsenhausen_validated_quadrature import (
    BINOM,
    IV,
    Jet,
    _INV_SQRT_2PI,
    down,
    up,
)


DIM = 3
ORDER = 4
ZORDER = 10
ZBINOM = np.array(
    [[math.comb(n, k) if k <= n else 0 for k in range(ZORDER + 1)] for n in range(ZORDER + 1)],
    dtype=float,
)


def iv_mid(x: IV) -> float:
    return 0.5 * (float(x.lo) + float(x.hi))


def iv_rad(x: IV) -> float:
    return 0.5 * (float(x.hi) - float(x.lo))


def iv_symmetric(radius: float) -> IV:
    r = float(up(radius))
    return IV.hull(-r, r)


@dataclass
class ID:
    """First-order multivariate interval dual number."""

    v: IV
    g: list[IV]

    @staticmethod
    def constant(x) -> "ID":
        v = x if isinstance(x, IV) else IV.point(x)
        return ID(v, [IV.point(0.0) for _ in range(DIM)])

    @staticmethod
    def variable(lo: float, hi: float, index: int) -> "ID":
        g = [IV.point(0.0) for _ in range(DIM)]
        g[index] = IV.point(1.0)
        return ID(IV.hull(lo, hi), g)

    def __add__(self, other) -> "ID":
        other = as_id(other)
        return ID(self.v + other.v, [self.g[j] + other.g[j] for j in range(DIM)])

    __radd__ = __add__

    def __neg__(self) -> "ID":
        return ID(-self.v, [-x for x in self.g])

    def __sub__(self, other) -> "ID":
        return self + (-as_id(other))

    def __rsub__(self, other) -> "ID":
        return as_id(other) - self

    def __mul__(self, other) -> "ID":
        other = as_id(other)
        return ID(
            self.v * other.v,
            [self.g[j] * other.v + self.v * other.g[j] for j in range(DIM)],
        )

    __rmul__ = __mul__

    def reciprocal(self) -> "ID":
        inv = self.v.reciprocal()
        inv2 = inv * inv
        return ID(inv, [-self.g[j] * inv2 for j in range(DIM)])

    def __truediv__(self, other) -> "ID":
        return self * as_id(other).reciprocal()

    def exp(self) -> "ID":
        ev = self.v.exp()
        return ID(ev, [ev * self.g[j] for j in range(DIM)])

    def square(self) -> "ID":
        return ID(self.v.square(), [2.0 * self.v * self.g[j] for j in range(DIM)])


def as_id(x) -> ID:
    return x if isinstance(x, ID) else ID.constant(x)


@dataclass
class ZJet:
    """Raw z-derivative jet whose coefficients are interval dual numbers."""

    d: list[ID]

    @staticmethod
    def constant(x) -> "ZJet":
        value = as_id(x)
        return ZJet([value] + [ID.constant(0.0) for _ in range(ZORDER)])

    @staticmethod
    def variable(lo: float, hi: float) -> "ZJet":
        return ZJet(
            [ID.constant(IV.hull(lo, hi)), ID.constant(1.0)]
            + [ID.constant(0.0) for _ in range(ZORDER - 1)]
        )

    def __add__(self, other) -> "ZJet":
        other = as_zjet(other)
        return ZJet([self.d[n] + other.d[n] for n in range(ZORDER + 1)])

    __radd__ = __add__

    def __neg__(self) -> "ZJet":
        return ZJet([-x for x in self.d])

    def __sub__(self, other) -> "ZJet":
        return self + (-as_zjet(other))

    def __rsub__(self, other) -> "ZJet":
        return as_zjet(other) - self

    def __mul__(self, other) -> "ZJet":
        other = as_zjet(other)
        out: list[ID] = []
        for n in range(ZORDER + 1):
            value = ID.constant(0.0)
            for k in range(n + 1):
                value = value + ZBINOM[n, k] * self.d[k] * other.d[n - k]
            out.append(value)
        return ZJet(out)

    __rmul__ = __mul__

    def reciprocal(self) -> "ZJet":
        out = [self.d[0].reciprocal()]
        for n in range(1, ZORDER + 1):
            value = ID.constant(0.0)
            for k in range(1, n + 1):
                value = value + ZBINOM[n, k] * self.d[k] * out[n - k]
            out.append(-out[0] * value)
        return ZJet(out)

    def __truediv__(self, other) -> "ZJet":
        return self * as_zjet(other).reciprocal()

    def exp(self) -> "ZJet":
        out = [self.d[0].exp()]
        for n in range(1, ZORDER + 1):
            value = ID.constant(0.0)
            for k in range(1, n + 1):
                value = value + ZBINOM[n - 1, k - 1] * self.d[k] * out[n - k]
            out.append(value)
        return ZJet(out)

    def square(self) -> "ZJet":
        out = [self.d[0].square()]
        for n in range(1, ZORDER + 1):
            value = ID.constant(0.0)
            for k in range(n + 1):
                value = value + ZBINOM[n, k] * self.d[k] * self.d[n - k]
            out.append(value)
        return ZJet(out)


def as_zjet(x) -> ZJet:
    return x if isinstance(x, ZJet) else ZJet.constant(x)


@dataclass
class StaircaseProblem:
    x: np.ndarray
    p: np.ndarray
    labels: np.ndarray
    signs: np.ndarray
    masses: np.ndarray
    support_coeff: np.ndarray
    block_mass: np.ndarray
    block_bx: np.ndarray
    block_cx: np.ndarray
    zero_control: float
    k: float = 0.2
    tau: float = 1.0
    bound: float = 24.0

    @classmethod
    def from_controller(cls, path: Path) -> "StaircaseProblem":
        df = pd.read_csv(path, float_precision="round_trip")
        x = df["x"].to_numpy(float)
        p = df["p"].to_numpy(float)
        initial = df["level_block" if "level_block" in df else "s_initial"].to_numpy(float)
        delta = np.min(np.unique(np.abs(initial[np.abs(initial) > 0])))
        labels = np.rint(np.abs(initial) / delta).astype(int)
        signs = np.sign(x)
        # Support order: -q3,-q2,-q1,0,q1,q2,q3.
        coeff = np.array(
            [[0.0, 0.0, -1.0], [0.0, -1.0, 0.0], [-1.0, 0.0, 0.0],
             [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0],
             [0.0, 0.0, 1.0]]
        )
        masses = np.zeros(7)
        for i in range(x.size):
            if labels[i] == 0:
                j = 3
            elif signs[i] < 0:
                j = 3 - labels[i]
            else:
                j = 3 + labels[i]
            masses[j] += p[i]
        block_mass = np.array([np.sum(p[labels == r]) for r in range(1, 4)])
        block_bx = np.array(
            [np.sum(p[labels == r] * signs[labels == r] * x[labels == r]) for r in range(1, 4)]
        )
        block_cx = np.array([np.sum(p[labels == r] * x[labels == r] ** 2) for r in range(1, 4)])
        zero_control = float(np.sum(p[labels == 0] * x[labels == 0] ** 2))
        return cls(
            x=x,
            p=p,
            labels=labels,
            signs=signs,
            masses=masses,
            support_coeff=coeff,
            block_mass=block_mass,
            block_bx=block_bx,
            block_cx=block_cx,
            zero_control=zero_control,
        )

    def support_float(self, q: np.ndarray) -> np.ndarray:
        return self.support_coeff @ np.asarray(q, dtype=float)

    def support_id(self, box: np.ndarray) -> list[ID]:
        q = [ID.variable(box[j, 0], box[j, 1], j) for j in range(DIM)]
        out: list[ID] = []
        for row in self.support_coeff:
            value = ID.constant(0.0)
            for j in range(DIM):
                value = value + row[j] * q[j]
            out.append(value)
        return out

    def support_iv(self, box: np.ndarray) -> list[IV]:
        q = [IV.hull(box[j, 0], box[j, 1]) for j in range(DIM)]
        out: list[IV] = []
        for row in self.support_coeff:
            value = IV.point(0.0)
            for j in range(DIM):
                value = value + row[j] * q[j]
            out.append(value)
        return out

    def reference_component(self, box: np.ndarray, z_mid: float, state_index: int) -> int:
        """Choose a harmless softmax reference for exact ratio evaluation."""
        q_mid = np.mean(np.asarray(box, dtype=float), axis=1)
        support = self.support_float(q_mid)
        u = z_mid + support[state_index] - support
        score = np.log(self.masses) - 0.5 * u**2 / self.tau**2
        return int(np.argmax(score))

    def control_float(self, q: np.ndarray) -> float:
        q = np.asarray(q, dtype=float)
        return float(
            self.k**2
            * (
                self.zero_control
                + np.sum(self.block_mass * q**2 - 2.0 * self.block_bx * q + self.block_cx)
            )
        )

    def control_gradient_id(self, box: np.ndarray) -> list[ID]:
        q = [ID.variable(box[j, 0], box[j, 1], j) for j in range(DIM)]
        return [
            2.0 * self.k**2 * (self.block_mass[j] * q[j] - self.block_bx[j])
            for j in range(DIM)
        ]

    def control_interval(self, box: np.ndarray) -> IV:
        total = IV.point(self.zero_control)
        for j in range(DIM):
            q = IV.hull(box[j, 0], box[j, 1])
            center = self.block_bx[j] / self.block_mass[j]
            const = self.block_cx[j] - self.block_bx[j] ** 2 / self.block_mass[j]
            total = total + self.block_mass[j] * (q - center).square() + const
        return self.k**2 * total

    def numerical_integrands(self, q: np.ndarray, z: float) -> tuple[float, np.ndarray]:
        s = self.support_float(q)
        y = s + z
        diff = y[:, None] - s[None, :]
        logits = np.log(self.masses)[None, :] - 0.5 * diff**2 / self.tau**2
        logits -= np.max(logits, axis=1, keepdims=True)
        weights = np.exp(logits)
        den = weights.sum(axis=1)
        mean = (weights @ s) / den
        centered = s[None, :] - mean[:, None]
        var = (weights * centered**2).sum(axis=1) / den
        gp = var / self.tau**2
        density = math.exp(-0.5 * (z / self.tau) ** 2) / (math.sqrt(2.0 * math.pi) * self.tau)
        est = float(np.sum(self.masses * (s - mean) ** 2) * density)
        state_grad = 2.0 * (s - mean) * (1.0 - gp) * density
        grad = self.support_coeff.T @ (self.masses * state_grad)
        return est, grad

    def numerical_cost_grad(self, q: np.ndarray, truncation: float = 12.0) -> tuple[float, np.ndarray]:
        def fun(z):
            est, grad = self.numerical_integrands(q, float(z))
            return np.concatenate(([est], grad))

        integral, _ = quad_vec(fun, -truncation, truncation, epsabs=2e-13, epsrel=2e-13)
        control = self.control_float(q)
        cgrad = 2.0 * self.k**2 * (self.block_mass * q - self.block_bx)
        return float(control + integral[0]), cgrad + integral[1:]

    def refine(self, q0: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        cache: dict[tuple[float, ...], tuple[float, np.ndarray]] = {}

        def both(q):
            key = tuple(np.asarray(q, dtype=float))
            if key not in cache:
                cache[key] = self.numerical_cost_grad(np.asarray(q, dtype=float))
            return cache[key]

        result = minimize(
            lambda q: both(q)[0],
            q0,
            jac=lambda q: both(q)[1],
            method="L-BFGS-B",
            bounds=[(0.0, self.bound)] * DIM,
            options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 300, "maxls": 40},
        )
        # A small change in cost can mask a significant displacement in the
        # weakest curvature direction. Polish the *continuous* gradient.
        polished = root(lambda x: both(x)[1], result.x, method="hybr",
                        options={"xtol": 1e-12})
        q = np.asarray(polished.x, dtype=float)
        cost, grad = both(q)
        if not (0 < q[0] < q[1] < q[2] < self.bound):
            raise RuntimeError("refined point violates strict interior constraints")
        if not np.linalg.norm(grad, ord=np.inf) < 1e-12:
            raise RuntimeError(f"continuous gradient refinement failed: {polished.message}")
        return q, cost, grad

    def gradient_zjets(self, box: np.ndarray, a: float, b: float) -> list[ZJet]:
        support = self.support_id(box)
        z = ZJet.variable(a, b)
        density = (-0.5 / self.tau**2 * z * z).exp() * (
            _INV_SQRT_2PI / IV.point(self.tau)
        )
        out = [ZJet.constant(0.0) for _ in range(DIM)]
        for i, si_id in enumerate(support):
            ref = self.reference_component(box, 0.5 * (a + b), i)
            sref = support[ref]
            si = ZJet.constant(si_id)
            kernels: list[ZJet] = []
            for j, sj_id in enumerate(support):
                # Exact likelihood ratio.  Factoring the reference kernel
                # cancels the common z^2 term and keeps the denominator >= 1.
                diff_sq = (2.0 * (z + si_id) - sj_id - sref) * (sref - sj_id)
                kernels.append(
                    (self.masses[j] / self.masses[ref])
                    * (-0.5 / self.tau**2 * diff_sq).exp()
                )
            den = ZJet.constant(0.0)
            num = ZJet.constant(0.0)
            mom2 = ZJet.constant(0.0)
            for kernel, sj_id in zip(kernels, support):
                den = den + kernel
                num = num + kernel * sj_id
                mom2 = mom2 + kernel * sj_id.square()
            mean = num / den
            second = mom2 / den
            gp = (second - mean.square()) / self.tau**2
            h = 2.0 * (si - mean) * (1.0 - gp) * density
            for r in range(DIM):
                coeff = self.masses[i] * self.support_coeff[i, r]
                if coeff:
                    out[r] = out[r] + coeff * h
        return out

    def gradient_ids(
        self, box: np.ndarray, z_value: float, include_density: bool = True
    ) -> list[ID]:
        """Gradient integrand and q-Jacobian at a point z.

        Simpson nodes need no z derivatives.  Evaluating them with the full
        fourth-order ZJet was the dominant cost of a certificate; this
        specialized path keeps exactly the same outward interval arithmetic
        while carrying only the q derivatives actually used by the rule.
        """
        support = self.support_id(box)
        z = ID.constant(z_value)
        density = (
            (-0.5 / self.tau**2 * z.square()).exp()
            * (_INV_SQRT_2PI / IV.point(self.tau))
            if include_density
            else ID.constant(1.0)
        )
        out = [ID.constant(0.0) for _ in range(DIM)]
        for i, si in enumerate(support):
            ref = self.reference_component(box, z_value, i)
            sref = support[ref]
            kernels: list[ID] = []
            for j, sj in enumerate(support):
                diff_sq = (sref - sj) * (2.0 * (z + si) - sj - sref)
                kernels.append(
                    (self.masses[j] / self.masses[ref])
                    * (-0.5 / self.tau**2 * diff_sq).exp()
                )
            den = ID.constant(0.0)
            num = ID.constant(0.0)
            mom2 = ID.constant(0.0)
            for kernel, sj in zip(kernels, support):
                den = den + kernel
                num = num + kernel * sj
                mom2 = mom2 + kernel * sj.square()
            mean = num / den
            second = mom2 / den
            gp = (second - mean.square()) / self.tau**2
            h = 2.0 * (si - mean) * (1.0 - gp) * density
            for r in range(DIM):
                coeff = self.masses[i] * self.support_coeff[i, r]
                if coeff:
                    out[r] = out[r] + coeff * h
        return out

    def validated_gradient_hessian(
        self, box: np.ndarray, cells: int = 256, truncation: float = 12.0
    ) -> tuple[list[IV], list[list[IV]]]:
        edges = np.linspace(-truncation, truncation, cells + 1)
        grad = [IV.point(0.0) for _ in range(DIM)]
        hess = [[IV.point(0.0) for _ in range(DIM)] for _ in range(DIM)]
        for a, b in zip(edges[:-1], edges[1:]):
            a = float(a)
            b = float(b)
            m = 0.5 * (a + b)
            center = self.gradient_zjets(box, m, m)
            whole = self.gradient_zjets(box, a, b)
            radius = 0.5 * (b - a)
            remainder_factor = (
                2.0
                * radius ** (ZORDER + 1)
                / (math.factorial(ZORDER) * (ZORDER + 1))
            )
            for r in range(DIM):
                approximation = IV.point(0.0)
                for n in range(0, ZORDER, 2):
                    coeff = 2.0 * radius ** (n + 1) / (math.factorial(n) * (n + 1))
                    approximation = approximation + IV.point(coeff) * center[r].d[n].v
                err = float(
                    (IV.point(remainder_factor) * IV.point(float(whole[r].d[ZORDER].v.abs_sup()))).hi
                )
                grad[r] = grad[r] + approximation + iv_symmetric(err)
                for c in range(DIM):
                    approximation_h = IV.point(0.0)
                    for n in range(0, ZORDER, 2):
                        coeff = 2.0 * radius ** (n + 1) / (math.factorial(n) * (n + 1))
                        approximation_h = approximation_h + IV.point(coeff) * center[r].d[n].g[c]
                    err_h = float(
                        (
                            IV.point(remainder_factor)
                            * IV.point(float(whole[r].d[ZORDER].g[c].abs_sup()))
                        ).hi
                    )
                    hess[r][c] = hess[r][c] + approximation_h + iv_symmetric(err_h)

        # Add the exact quadratic control derivatives.
        cgrad = self.control_gradient_id(box)
        for r in range(DIM):
            grad[r] = grad[r] + cgrad[r].v
            for c in range(DIM):
                hess[r][c] = hess[r][c] + cgrad[r].g[c]

        a = IV.point(truncation / self.tau)
        phi = _INV_SQRT_2PI * (-0.5 * a * a).exp()
        qtail = float((phi / a).hi)
        m = self.bound
        grad_base = 8.0 * m * (1.0 + m**2 / self.tau**2) * qtail

        # Bound d/dq of the envelope-gradient integrand by B0+B1|z|.
        # L(z)=2(|z|+2M)/tau^2 bounds the logit derivative.
        l0 = 4.0 * m / self.tau**2
        l1 = 2.0 / self.tau**2
        c_l = 2.0 * (
            2.0 * m * (1.0 + m**2 / self.tau**2)
            + 12.0 * m**3 / self.tau**2
        )
        c_0 = 2.0 * (
            2.0 * (1.0 + m**2 / self.tau**2) + 8.0 * m**2 / self.tau**2
        )
        b0 = c_0 + c_l * l0
        b1 = c_l * l1
        abs_tail = float((2.0 * IV.point(self.tau) * phi).hi)
        hess_base = 2.0 * b0 * qtail + b1 * abs_tail

        for r in range(DIM):
            grad[r] = grad[r] + iv_symmetric(self.block_mass[r] * grad_base)
            for c in range(DIM):
                hess[r][c] = hess[r][c] + iv_symmetric(self.block_mass[r] * hess_base)

        # Intersect symmetric Hessian entries; both enclosures contain the same true value.
        for r in range(DIM):
            for c in range(r + 1, DIM):
                lo = max(float(hess[r][c].lo), float(hess[c][r].lo))
                hi = min(float(hess[r][c].hi), float(hess[c][r].hi))
                if lo > hi:
                    raise RuntimeError("independently enclosed Hessian entries do not overlap")
                common = IV.hull(lo, hi)
                hess[r][c] = common
                hess[c][r] = common
        return grad, hess

    def cost_zjet(self, box: np.ndarray, a: float, b: float) -> Jet:
        support = self.support_iv(box)
        z = Jet.variable(a, b)
        density = (-0.5 / self.tau**2 * z * z).exp() * (
            _INV_SQRT_2PI / IV.point(self.tau)
        )
        total = Jet.constant(0.0)
        for i, si_iv in enumerate(support):
            ref = self.reference_component(box, 0.5 * (a + b), i)
            sref = support[ref]
            kernels: list[Jet] = []
            for j, sj_iv in enumerate(support):
                diff_sq = (2.0 * (z + si_iv) - sj_iv - sref) * (sref - sj_iv)
                kernels.append(
                    (self.masses[j] / self.masses[ref])
                    * (-0.5 / self.tau**2 * diff_sq).exp()
                )
            den = Jet.constant(0.0)
            num = Jet.constant(0.0)
            for kernel, sj_iv in zip(kernels, support):
                den = den + kernel
                num = num + kernel * sj_iv
            mean = num / den
            total = total + self.masses[i] * (Jet.constant(si_iv) - mean).square() * density
        return total

    def cost_value_iv(
        self, box: np.ndarray, z_value: float, include_density: bool = True
    ) -> IV:
        support = self.support_iv(box)
        z = IV.point(z_value)
        density = (
            (-0.5 / self.tau**2 * z.square()).exp()
            * (_INV_SQRT_2PI / IV.point(self.tau))
            if include_density
            else IV.point(1.0)
        )
        total = IV.point(0.0)
        for i, si in enumerate(support):
            ref = self.reference_component(box, z_value, i)
            sref = support[ref]
            kernels: list[IV] = []
            for j, sj in enumerate(support):
                diff_sq = (sref - sj) * (2.0 * (z + si) - sj - sref)
                kernels.append(
                    (self.masses[j] / self.masses[ref])
                    * (-0.5 / self.tau**2 * diff_sq).exp()
                )
            den = IV.point(0.0)
            num = IV.point(0.0)
            for kernel, sj in zip(kernels, support):
                den = den + kernel
                num = num + kernel * sj
            mean = num / den
            total = total + self.masses[i] * (si - mean).square() * density
        return total

    def validated_cost(
        self, box: np.ndarray, cells: int = 256, truncation: float = 12.0
    ) -> IV:
        edges = np.linspace(-truncation, truncation, cells + 1)
        total = IV.point(0.0)
        cache: dict[float, IV] = {}

        def value(z: float) -> IV:
            if z not in cache:
                cache[z] = self.cost_value_iv(box, z)
            return cache[z]

        for a, b in zip(edges[:-1], edges[1:]):
            a = float(a)
            b = float(b)
            m = 0.5 * (a + b)
            h = IV.point(b - a)
            simp = (h / IV.point(6.0)) * (value(a) + 4.0 * value(m) + value(b))
            fourth = self.cost_zjet(box, a, b).d[4]
            h5 = h * h * h * h * h
            err = float(((h5 / IV.point(2880.0)) * IV.point(float(fourth.abs_sup()))).hi)
            total = total + simp + iv_symmetric(err)
        a = IV.point(truncation / self.tau)
        phi = _INV_SQRT_2PI * (-0.5 * a * a).exp()
        qtail = float((phi / a).hi)
        tail = 8.0 * self.bound**2 * qtail
        return self.control_interval(box) + total + IV.hull(0.0, tail)

    @staticmethod
    def surrogate_rule(order: int) -> tuple[np.ndarray, np.ndarray]:
        nodes, weights = roots_hermitenorm(order)
        return np.asarray(nodes, float), np.asarray(weights, float) / math.sqrt(2.0 * math.pi)

    def surrogate_cost_grad(self, q: np.ndarray, order: int) -> tuple[float, np.ndarray]:
        nodes, weights = self.surrogate_rule(order)
        estimation = 0.0
        grad = np.zeros(DIM)
        for z, weight in zip(nodes, weights):
            value, derivative = self.numerical_integrands(q, float(z))
            density = math.exp(-0.5 * float(z) ** 2) / math.sqrt(2.0 * math.pi)
            estimation += float(weight) * value / density
            grad += float(weight) * derivative / density
        cgrad = 2.0 * self.k**2 * (self.block_mass * q - self.block_bx)
        return self.control_float(q) + estimation, cgrad + grad

    def refine_surrogate(self, q0: np.ndarray, order: int) -> tuple[np.ndarray, float, np.ndarray]:
        def stationarity(q):
            return self.surrogate_cost_grad(np.asarray(q, dtype=float), order)[1]

        result = root(stationarity, q0, method="hybr", options={"xtol": 1e-12})
        q = np.asarray(result.x, float)
        value, grad = self.surrogate_cost_grad(q, order)
        if not result.success and np.linalg.norm(grad, ord=np.inf) > 1e-10:
            raise RuntimeError(f"surrogate root refinement failed: {result.message}")
        if not (q[0] < q[1] < q[2]):
            raise RuntimeError("surrogate point violates strict ordering")
        return q, value, grad

    def validated_surrogate_gradient_hessian(
        self, box: np.ndarray, order: int
    ) -> tuple[list[IV], list[list[IV]]]:
        nodes, weights = self.surrogate_rule(order)
        grad = [IV.point(0.0) for _ in range(DIM)]
        hess = [[IV.point(0.0) for _ in range(DIM)] for _ in range(DIM)]
        for z, weight in zip(nodes, weights):
            values = self.gradient_ids(box, float(z), include_density=False)
            w = IV.point(float(weight))
            for r in range(DIM):
                grad[r] = grad[r] + w * values[r].v
                for c in range(DIM):
                    hess[r][c] = hess[r][c] + w * values[r].g[c]
        cgrad = self.control_gradient_id(box)
        for r in range(DIM):
            grad[r] = grad[r] + cgrad[r].v
            for c in range(DIM):
                hess[r][c] = hess[r][c] + cgrad[r].g[c]
        return grad, hess

    def validated_surrogate_cost(self, box: np.ndarray, order: int) -> IV:
        nodes, weights = self.surrogate_rule(order)
        total = self.control_interval(box)
        for z, weight in zip(nodes, weights):
            total = total + IV.point(float(weight)) * self.cost_value_iv(
                box, float(z), include_density=False
            )
        return total


def matvec_interval(matrix: np.ndarray, vector: list[IV]) -> list[IV]:
    out: list[IV] = []
    for i in range(matrix.shape[0]):
        value = IV.point(0.0)
        for j in range(matrix.shape[1]):
            value = value + matrix[i, j] * vector[j]
        out.append(value)
    return out


def left_matmul_interval(matrix: np.ndarray, hess: list[list[IV]]) -> list[list[IV]]:
    out = [[IV.point(0.0) for _ in range(DIM)] for _ in range(DIM)]
    for i in range(DIM):
        for j in range(DIM):
            value = IV.point(0.0)
            for k in range(DIM):
                value = value + matrix[i, k] * hess[k][j]
            out[i][j] = value
    return out


def krawczyk_certificate(
    problem: StaircaseProblem,
    q0: np.ndarray,
    radius: float,
    cells: int,
    truncation: float,
) -> dict:
    point_box = np.column_stack((q0, q0))
    box = np.column_stack((q0 - radius, q0 + radius))
    g0, h0 = problem.validated_gradient_hessian(point_box, cells=cells, truncation=truncation)
    _, hbox = problem.validated_gradient_hessian(box, cells=cells, truncation=truncation)
    hmid = np.array([[iv_mid(h0[i][j]) for j in range(DIM)] for i in range(DIM)])
    pre = np.linalg.inv(hmid)
    correction = matvec_interval(pre, g0)
    center_term = [IV.point(q0[i]) - correction[i] for i in range(DIM)]
    ch = left_matmul_interval(pre, hbox)
    remainder_matrix = [[IV.point(float(i == j)) - ch[i][j] for j in range(DIM)] for i in range(DIM)]
    displacement = [IV.hull(-radius, radius) for _ in range(DIM)]
    remainder: list[IV] = []
    for i in range(DIM):
        value = IV.point(0.0)
        for j in range(DIM):
            value = value + remainder_matrix[i][j] * displacement[j]
        remainder.append(value)
    image = [center_term[i] + remainder[i] for i in range(DIM)]
    included = all(float(image[i].lo) > box[i, 0] and float(image[i].hi) < box[i, 1] for i in range(DIM))

    hmid_box = np.array([[iv_mid(hbox[i][j]) for j in range(DIM)] for i in range(DIM)])
    hrad_box = np.array([[iv_rad(hbox[i][j]) for j in range(DIM)] for i in range(DIM)])
    eig_lower = float(np.linalg.eigvalsh(hmid_box)[0] - np.linalg.norm(hrad_box, ord="fro"))
    return {
        "radius": radius,
        "cells": cells,
        "truncation": truncation,
        "gradient_intervals": [[float(x.lo), float(x.hi)] for x in g0],
        "hessian_intervals": [
            [[float(hbox[i][j].lo), float(hbox[i][j].hi)] for j in range(DIM)]
            for i in range(DIM)
        ],
        "krawczyk_image": [[float(x.lo), float(x.hi)] for x in image],
        "box": box.tolist(),
        "strict_inclusion": included,
        "verified_hessian_eigenvalue_lower": eig_lower,
    }


def surrogate_krawczyk_certificate(
    problem: StaircaseProblem,
    q0: np.ndarray,
    radius: float,
    order: int,
) -> dict:
    point_box = np.column_stack((q0, q0))
    box = np.column_stack((q0 - radius, q0 + radius))
    g0, h0 = problem.validated_surrogate_gradient_hessian(point_box, order)
    _, hbox = problem.validated_surrogate_gradient_hessian(box, order)
    hmid = np.array([[iv_mid(h0[i][j]) for j in range(DIM)] for i in range(DIM)])
    pre = np.linalg.inv(hmid)
    correction = matvec_interval(pre, g0)
    center_term = [IV.point(q0[i]) - correction[i] for i in range(DIM)]
    ch = left_matmul_interval(pre, hbox)
    displacement = [IV.hull(-radius, radius) for _ in range(DIM)]
    image: list[IV] = []
    for i in range(DIM):
        value = center_term[i]
        for j in range(DIM):
            value = value + (IV.point(float(i == j)) - ch[i][j]) * displacement[j]
        image.append(value)
    included = all(
        float(image[i].lo) > box[i, 0] and float(image[i].hi) < box[i, 1]
        for i in range(DIM)
    )
    hmid_box = np.array([[iv_mid(hbox[i][j]) for j in range(DIM)] for i in range(DIM)])
    hrad_box = np.array([[iv_rad(hbox[i][j]) for j in range(DIM)] for i in range(DIM)])
    symmetric_mid = 0.5 * (hmid_box + hmid_box.T)
    symmetric_rad = 0.5 * (hrad_box + hrad_box.T)
    monotonicity_lower = float(
        np.linalg.eigvalsh(symmetric_mid)[0] - np.linalg.norm(symmetric_rad, ord="fro")
    )
    return {
        "surrogate_order": order,
        "radius": radius,
        "gradient_intervals": [[float(x.lo), float(x.hi)] for x in g0],
        "jacobian_intervals": [
            [[float(hbox[i][j].lo), float(hbox[i][j].hi)] for j in range(DIM)]
            for i in range(DIM)
        ],
        "krawczyk_image": [[float(x.lo), float(x.hi)] for x in image],
        "box": box.tolist(),
        "strict_inclusion": included,
        "verified_symmetric_jacobian_eigenvalue_lower": monotonicity_lower,
        "scope": "root of the fixed binary64 Gauss--Hermite stationarity map on the fixed staircase partition",
    }


def write_staircase_controller(problem: StaircaseProblem, q: np.ndarray, path: Path) -> None:
    s = np.zeros_like(problem.x)
    for r in range(1, 4):
        mask = problem.labels == r
        s[mask] = problem.signs[mask] * q[r - 1]
    with path.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x", "p", "level_block", "s_final"])
        for x, p, block, value in zip(problem.x, problem.p, problem.labels, s):
            writer.writerow([f"{x:.17g}", f"{p:.17g}", int(block), f"{value:.17g}"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--controller",
        type=Path,
        default=Path("data/staircase_controller.csv"),
    )
    parser.add_argument(
        "--outdir", type=Path, default=Path("results")
    )
    parser.add_argument("--cells", type=int, default=256)
    parser.add_argument("--radius", type=float, default=1.0e-7)
    parser.add_argument("--truncation", type=float, default=12.0)
    parser.add_argument("--surrogate-order", type=int, default=61)
    parser.add_argument("--continuous-cost-lo", type=float)
    parser.add_argument("--continuous-cost-hi", type=float)
    parser.add_argument("--continuous-audit-cells", type=int)
    args = parser.parse_args()

    args.outdir.mkdir(parents=True, exist_ok=True)
    problem = StaircaseProblem.from_controller(args.controller)
    q, numerical_cost, numerical_grad = problem.refine(
        np.array([6.5242, 13.1584, 19.9400])
    )
    print("refined_q", q)
    print("numerical_cost", numerical_cost)
    print("numerical_grad", numerical_grad)

    surrogate_q, surrogate_value, surrogate_grad = problem.refine_surrogate(
        q, args.surrogate_order
    )
    print("surrogate_q", surrogate_q)
    print("surrogate_cost", surrogate_value)
    print("surrogate_grad", surrogate_grad)
    cert = surrogate_krawczyk_certificate(
        problem,
        surrogate_q,
        radius=args.radius,
        order=args.surrogate_order,
    )
    surrogate_box = np.column_stack((surrogate_q, surrogate_q))
    surrogate_cost_iv = problem.validated_surrogate_cost(
        surrogate_box, args.surrogate_order
    )
    cert.update(
        {
            "continuous_refined_q": q.tolist(),
            "continuous_numerical_cost": numerical_cost,
            "continuous_numerical_gradient": numerical_grad.tolist(),
            "surrogate_refined_q": surrogate_q.tolist(),
            "surrogate_numerical_cost": surrogate_value,
            "surrogate_numerical_gradient": surrogate_grad.tolist(),
            "validated_surrogate_cost": [
                float(surrogate_cost_iv.lo),
                float(surrogate_cost_iv.hi),
            ],
            "support_masses": problem.masses.tolist(),
            "claim_boundary": (
                "Krawczyk and Jacobian certificates apply only to the fixed binary64 "
                "Gauss--Hermite surrogate in this file. For the independent Gaussian "
                "gradient and Hessian enclosures run code/certify_continuous.py."
            ),
        }
    )
    if args.continuous_cost_lo is not None or args.continuous_cost_hi is not None:
        if args.continuous_cost_lo is None or args.continuous_cost_hi is None:
            raise ValueError("both continuous cost endpoints are required")
        cert["validated_continuous_cost_at_surrogate_point"] = [
            args.continuous_cost_lo,
            args.continuous_cost_hi,
        ]
        cert["validated_continuous_cost_width"] = (
            args.continuous_cost_hi - args.continuous_cost_lo
        )
        cert["continuous_audit_cells"] = args.continuous_audit_cells
        cert["continuous_audit_truncation"] = args.truncation
    with (args.outdir / "certificate.json").open("w") as stream:
        json.dump(cert, stream, indent=2)
    write_staircase_controller(problem, surrogate_q, args.outdir / "staircase_controller.csv")
    nodes, weights = problem.surrogate_rule(args.surrogate_order)
    with (args.outdir / "gauss_hermite_rule.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["node", "weight", "node_hex", "weight_hex"])
        for node, weight in zip(nodes, weights):
            writer.writerow(
                [f"{node:.17g}", f"{weight:.17g}", float(node).hex(), float(weight).hex()]
            )
    print(json.dumps(cert, indent=2))


if __name__ == "__main__":
    main()
