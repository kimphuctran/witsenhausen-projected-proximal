# Local certification with continuous observation noise

The input grid has 201 states. The initial quantiser fixes seven cells, with
levels $s=(-q_3,-q_2,-q_1,0,q_1,q_2,q_3)$. Set $k=1/5$ and noise standard
deviation 1. This file describes the independent calculation in
[certify_continuous.py](code/certify_continuous.py). The full numerical
record is [continuous_certificate.json](data/continuous_certificate.json).

| Box centre | Map | Result on the radius $10^{-7}$ cube |
|---|---|---|
| Stored GH61 centre | Fixed 61-node map | One zero, symmetric Jacobian greater than $0.00051 I$ |
| Stored GH61 centre | Continuous gradient | Second component below $-0.00036$ throughout |
| Polished centre | Continuous gradient | One zero, Hessian greater than $0.00039 I$ |

The polished centre is $(6.52419124945827,13.15837803243659,19.939957939905433)$.
The continuous cost at the enclosed minimum lies in
$[0.171455977308331,0.171455977308335]$.
Evaluating both controllers with the same continuous noise law gives a decrease
in $[5.41058203,5.41058205]\,10^{-6}$ from the stored GH61 centre. These
statements concern three free reconstruction levels. They leave the other
partitions and the full control space open.

## Inputs and arithmetic

The ideal grid uses $x_j=0.18j$ for $-100\le j\le100$, Gaussian input
variance 25 and Voronoi masses including the two unbounded end cells.
The code checks the label of every state against the initial spacing 6.54155.
It takes interval hulls of the ideal coefficients, the stored binary64 CSV
moments with and without normalization, and the compressed notebook data.
The hull also includes the two binary64 conventions for squaring 0.2.
Each model has a zero in the reported box. No equality of the different
models' zeros is assumed.

Centres and the hexadecimal GH table are exact binary64 data. Radii and
spectral shifts are the indicated decimal rationals. Arb computes with
144-bit midpoints, enclosing arithmetic, exponentials and Gaussian probabilities.
The endpoints exported to JSON are rounded further out and checked against
the balls. The box is defined by its centre and radius. Printed endpoints
enclose it. For exclusion the code extends the radius to $1.000001\,10^{-7}$
and verifies that it contains the previously saved rounded endpoints.

## Differentiation at a fixed observation

Let $\pi_i$ be the mass at $s_i$, $\phi$ the standard normal density,
$w_i=\pi_i\phi(y-s_i)$, $A=\sum_i w_i$, $\mu=\sum_i w_i s_i/A$,
$e_i=s_i-\mu$, and $b_i=\nabla s_i$. Write $d_i=y-s_i$.
The estimation cost integrates $L=\sum_i w_i e_i^2$ over the real line.
The quadratic control term is evaluated separately from the input moments.
Since $\sum_i w_i e_i=0$, direct differentiation gives

$$
\nabla L=\sum_i w_i b_i(d_i e_i^2+2e_i),\qquad
D=\sum_i w_i b_i(1+d_i e_i),
$$

$$
\nabla^2 L=\sum_i w_i b_i b_i^\top
  \big[(d_i^2-1)e_i^2+4d_i e_i+2\big]-2DD^\top/A .
$$

The rank-one term accounts for the dependence of the decoder on the levels.
The GH61 check instead differentiates its own state-conditioned posterior
moments at the stored nodes. That map need not have symmetric derivatives.

## Quadrature error for each entry

For $y=x+it$ with $|t|\le1/24$, rotating all weights by $\exp(itx)$
leaves phases $\exp(its_i)$. Thus $|A|\ge\sum_i|w_i|/2$ since
$\cos(1)>1/2$. Consequently $|\mu|\le48$ and $|e_i|\le72$.
With $U_i=1+|x-s_i|$, $|d_i|\le U_i$. Cauchy–Schwarz gives
$(\sum_i |w_i|U_i)^2\le\sum_i|w_i|\sum_i|w_i|U_i^2$.
Hence every entry above is analytic in the strip and bounded by
$C\sum_i |w_i|U_i^2$. For the Hessian it suffices to take
$2(72)^2+4(72)+2+4(73)^2<40000$. The implementation uses the
looser common constant $C=10^{11}$. The Gaussian envelope also justifies
both real differentiations under the integral.

Since $|w_i|=e^{t^2/2}\pi_i\phi(x-s_i)$, $\sum_i\pi_i<2$ and
$\mathbb E(1+|Z|)^2\le4$, each horizontal integral of the modulus is at
most $16C$. Theorem 5.1 of [Trefethen and Weideman (2014)](https://doi.org/10.1137/130932132)
bounds the infinite trapezoidal error for step $h=1/384$ by

$$
E_h=32C/(\exp(2\pi/(24h))-1).
$$

Keep both endpoints at $\pm40$ with full weight. Every omitted sample
is at distance beyond $r=40-24=16$ from every support point. On either
side, compare the decreasing envelope $(1+u)^2\phi(u)$ with its integral.
Integration by parts and the Mills bound give

$$
E_T\le4C(r+2+2/r)\phi(r),\qquad E_h+E_T<10^{-30}.
$$

Add this error symmetrically to every sum, in addition to the radii already
provided by [Arb](https://doi.org/10.1109/TC.2017.2690633).

## Strict inclusion and curvature

For centre $c$, radius $\rho$ and an enclosure $H$ of all Jacobians on
the cube, let $C_0$ be a point preconditioner computed from the midpoint.
Set $\eta_i=\sum_j\sup |(I-C_0 H)_{ij}|$. The code requires $\max_i\eta_i<1$
and verifies componentwise

$$
\sup |(C_0 G(c))_i|+\rho\eta_i<\rho .
$$

The map $q\mapsto q-C_0G(q)$ therefore contracts the cube into its interior.
The norm bound implies invertibility of $C_0$. An interval $LDL^\top$
factorization checks positivity of every pivot of
$\operatorname{sym}(H)-\delta I$. For the continuous gradient this proves
strict local minimality. The cost at the zero is enclosed by Taylor's
formula using the image displacements and the whole-box Hessian.
For exclusion the mean-value bound is applied to $G$ directly on the old box.
A failed transfer budget alone would not have established exclusion.
