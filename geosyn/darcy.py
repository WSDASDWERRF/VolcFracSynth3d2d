# -*- coding: utf-8 -*-
"""darcy.py -- steady single-phase Darcy finite-volume solver (pure numpy / scipy).

Extracted unchanged from the shared data layer of the paper project, with the
coupling to micro-CT data indexing and the training pipeline removed so that the
synthetic data generator can be installed and run independently. The numerical
definitions are identical to those in the paper:

* Grid: the admittance field is first coarsened to ``FLOW_GRID x FLOW_GRID`` (default 50x50);
* Edge admittance: harmonic mean of the admittances of two adjacent nodes,
  ``g_e = 2 k_l k_r / (k_l + k_r)``;
* Boundary conditions: for axis=0 the left/right columns are held at 1 / 0 with
  top/bottom closed; for axis=1 the top/bottom rows are held at 1 / 0;
* Solve: five-point stencil assembled into a sparse matrix; free-node pressures are
  obtained with ``scipy.sparse.linalg.spsolve``;
* Equivalent admittance: Thomson's minimum-energy principle ``Q = sum_e g_e (dp_e)^2``,
  ``K = Q / Q0``, where Q0 is the flux through the same grid with uniform medium ``k=1``;
* First-order sensitivity: the envelope theorem gives ``dQ/dg_e = (dp_e)^2``, and the
  chain rule yields ``dQ/dk_i``, used to determine which pixels control the flow.

Strict boundary: K is a **relative** equivalent admittance in the two-point flux
formulation (matrix admittance = 1); it is not a core-flooding measurement, not LBM,
contains no absolute aperture calibration, and cannot be converted to absolute
permeability.
"""
from functools import lru_cache

import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

FLOW_GRID = 50           # coarsened grid used by the physics gate
KAPPA_FLOW = 1000        # open-fracture / matrix permeability ratio (evaluation setting)


def pool(a, grid, how="mean"):
    """Coarsen an HxW field to grid x grid without overlap; mean conserves volume, max preserves channels."""
    a = np.asarray(a, np.float64)
    h, w = a.shape
    hh, ww = h // grid * grid, w // grid * grid
    if hh == 0 or ww == 0:
        return np.full((grid, grid), float(a.mean()))
    b = a[:hh, :ww].reshape(grid, hh // grid, grid, ww // grid)
    return b.mean(axis=(1, 3)) if how == "mean" else b.max(axis=(1, 3))


def darcy_solve(k, axis, with_sens=False):
    """Five-point finite-volume steady Darcy solver. Returns ``(Q, sens_or_None)``.

    ``axis=0`` applies fixed pressures left/right (flow in x), ``axis=1`` applies
    fixed pressures top/bottom (flow in y). With ``with_sens=True``, the ``dQ/dk``
    sensitivity map (same shape as k) is also returned.
    """
    k = np.asarray(k, np.float64)
    n, m = k.shape
    N = n * m
    kid = np.arange(N).reshape(n, m)
    kl, kr = k[:, :-1], k[:, 1:]
    ku, kv = k[:-1, :], k[1:, :]
    gh = 2.0 * kl * kr / np.maximum(kl + kr, 1e-12)
    gv = 2.0 * ku * kv / np.maximum(ku + kv, 1e-12)

    # Each edge (u, v, g) contributes [-g, -g, g, g] to the matrix
    uh, vh, ghi = kid[:, :-1].ravel(), kid[:, 1:].ravel(), gh.ravel()
    uv, vv, gvi = kid[:-1, :].ravel(), kid[1:, :].ravel(), gv.ravel()
    rows = np.concatenate([uh, vh, uh, vh, uv, vv, uv, vv])
    cols = np.concatenate([vh, uh, uh, vh, vv, uv, uv, vv])
    vals = np.concatenate([-ghi, -ghi, ghi, ghi, -gvi, -gvi, gvi, gvi])
    A = coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsc()

    if axis == 0:
        fixed = np.concatenate([kid[:, 0], kid[:, -1]])
        fval = np.concatenate([np.ones(n), np.zeros(n)])
    else:
        fixed = np.concatenate([kid[0, :], kid[-1, :]])
        fval = np.concatenate([np.ones(m), np.zeros(m)])
    is_fixed = np.zeros(N, bool)
    is_fixed[fixed] = True
    free = np.flatnonzero(~is_fixed)
    p = np.zeros(N, np.float64)
    p[fixed] = fval
    b = -np.asarray(A[free][:, fixed].dot(fval)).ravel()
    p[free] = spsolve(A[free][:, free], b)
    p = p.reshape(n, m)

    eh = (p[:, :-1] - p[:, 1:]) ** 2
    ev = (p[:-1, :] - p[1:, :]) ** 2
    Q = float((gh * eh).sum() + (gv * ev).sum())
    if not with_sens:
        return Q, None

    # dQ/dk_i = sum_{e∋i} (dp_e)^2 · dg_e/dk_i (note: not g_e·(dp)^2)
    s = np.zeros_like(k)
    dl = 2.0 * kr ** 2 / np.maximum(kl + kr, 1e-12) ** 2
    dr = 2.0 * kl ** 2 / np.maximum(kl + kr, 1e-12) ** 2
    du = 2.0 * kv ** 2 / np.maximum(ku + kv, 1e-12) ** 2
    dd = 2.0 * ku ** 2 / np.maximum(ku + kv, 1e-12) ** 2
    s[:, :-1] += eh * dl
    s[:, 1:] += eh * dr
    s[:-1, :] += ev * du
    s[1:, :] += ev * dd
    return Q, s


@lru_cache(maxsize=16)
def q0_uniform(grid, axis):
    """Reference flux for a uniform medium k=1; the cache only affects speed, not values."""
    q, _ = darcy_solve(np.ones((grid, grid), np.float64), axis, False)
    return q


def permeability(mask, grid=FLOW_GRID, kappa=KAPPA_FLOW, pool_how="mean", axes=(0, 1)):
    """Binary mask -> admittance field -> relative equivalent admittance K along both directions."""
    phi = pool(mask.astype(np.float64), grid, pool_how)
    k = 1.0 + (kappa - 1.0) * phi
    q0 = [q0_uniform(grid, ax) for ax in axes]
    out = []
    for ax, q0i in zip(axes, q0):
        q, _ = darcy_solve(k, ax, False)
        out.append(q / q0i)
    return np.asarray(out, np.float64)


def flow_sensitivity(phi, kappa=KAPPA_FLOW, grid=FLOW_GRID, norm=None):
    """Two-axis-averaged flow-control sensitivity s=dQ/dk from a soft porosity field φ."""
    phi = pool(phi, grid, "mean") if phi.shape[0] != grid else np.asarray(phi, np.float32)
    k = 1.0 + (kappa - 1.0) * phi.astype(np.float64)
    acc = np.zeros_like(k)
    for axis in (0, 1):
        _, s = darcy_solve(k, axis, True)
        acc += s
    acc /= 2.0
    acc = ndi.gaussian_filter(acc, 0.7)
    if norm is not None:
        acc = np.clip(acc / max(float(norm), 1e-12), 0.0, 1.0)
    return acc.astype(np.float32)


__all__ = ["FLOW_GRID", "KAPPA_FLOW", "pool", "darcy_solve", "q0_uniform",
           "permeability", "flow_sensitivity"]
