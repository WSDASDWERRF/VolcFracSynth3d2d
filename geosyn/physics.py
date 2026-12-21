# -*- coding: utf-8 -*-
"""physics.py -- physics-constrained layer of the fused synthetic generator.

Every constraint corresponds to a recomputable quantity. The generator uses these
quantities as a "rejection-sampling gate", and GeoTopoNet-V uses the same set as
architectural priors, closing the loop.

Physics items
-------------
1. Parallel-plate cubic law: local conductance g of a single fracture is proportional
   to the cube of aperture a.
2. Darcy finite volume: solve steady single-phase flow on the admittance field to obtain
   the equivalent K and first-order sensitivity s_i. Reuses geosyn.darcy.darcy_solve
   directly, identical to the permeability line of the paper.
3. Percolation/spanning cluster: only clusters crossing the boundary contribute to
   macroscopic flow; the generator guarantees at least one spanning fracture per sample.
4. Aperture-length scaling: a ∝ L^beta; aperture and trace length are not sampled
   independently at random.
5. Mechanical consistency: columnar joints are near-orthogonal, and conjugate shear
   fractures make an angle of ~60 degrees set by the internal friction angle; newer
   generations cut older ones, and older fractures are offset at intersections.
6. Beer-Lambert imaging: I = I0 exp(-∫ mu ds), with mu taken from the mineral linear
   attenuation coefficient table; beam hardening uses a low-order polynomial correction
   and noise follows a Poisson count approximation.
7. REV: a sample is considered representative of average transport properties only if
   the coefficient of variation of sub-block statistics is below a threshold.
8. Volume conservation: 3D porosity and 2D slice foreground ratio are cross-checked
   through the coarsening operator.

Boundary note: K is a single-phase equivalent admittance from the two-point flux
finite-volume formulation, in matrix-admittance units; it is not a core-flooding
measurement, contains no absolute aperture calibration, and does not give absolute
permeability.
"""
import math
import numpy as np
from scipy import ndimage as ndi

from .darcy import darcy_solve, q0_uniform, FLOW_GRID

# Relative linear attenuation coefficients (X-ray CT, with volcanic-glass matrix = 1)
MINERAL_MU = {
    "matrix": 1.00,
    "open": 0.02,          # open fracture / vesicle, approximately air
    "calcite": 1.66,       # calcite-filled vein
    "quartz": 1.41,        # quartz-filled vein
    "chlorite": 1.55,      # chlorite-filled vein
    "pyroxene": 1.96,      # pyroxene phenocrysts
    "magnetite": 2.62,     # magnetite phenocrysts
    "vesicle": 0.03,       # unfilled vesicle
}

FILL_MINERALS = ("calcite", "quartz", "chlorite")
PHENOCRYST_MINERALS = ("pyroxene", "magnetite")


# ---------------------------------------------------------------------------
# 1 / 4 Aperture and the cubic law
# ---------------------------------------------------------------------------
def aperture_from_length(L_px, beta=0.62, a0=1.35, L0=100.0, rng=None, sigma=0.22):
    """Aperture-length scaling a = a0 (L/L0)^beta with a log-normal perturbation.

    beta in the range 0.5-1.0 is a sub-linear scaling typical of fracture mechanics;
    this constraint makes long fractures naturally wider, avoiding the physical
    mismatch caused by independent sampling of length and aperture in the original
    2D generator.
    """
    a = a0 * (max(L_px, 1.0) / L0) ** beta
    if rng is not None:
        a *= float(np.exp(rng.normal(0.0, sigma)))
    return float(np.clip(a, 0.6, 7.0))


def cubic_law_admittance(aperture, a_ref=1.0, kappa=1000.0, eps=1e-9):
    """Cubic-law admittance field: normalised form of k = 1 + (kappa-1) * (a/a_ref)^3.

    Returns a relative admittance field comparable to binary porosity, used for the
    Darcy solve. The cube of the aperture map means that a small error in width is
    strongly amplified, which is exactly why permeability is sensitive to segmentation
    error.
    """
    a = np.asarray(aperture, np.float64)
    phi = np.clip((a / a_ref) ** 3, 0.0, 1.0)
    return 1.0 + (kappa - 1.0) * phi


def coarsen(field, grid=FLOW_GRID, how="mean"):
    """Volume-conserving coarsening: reduce an HxW field to a grid x grid admittance grid."""
    a = np.asarray(field, np.float64)
    h, w = a.shape
    hh, ww = h // grid * grid, w // grid * grid
    if hh == 0 or ww == 0:
        return np.full((grid, grid), float(a.mean()))
    b = a[:hh, :ww].reshape(grid, hh // grid, grid, ww // grid)
    return b.mean(axis=(1, 3)) if how == "mean" else b.max(axis=(1, 3))


# ---------------------------------------------------------------------------
# 2 Darcy: identical to the main line of the paper
# ---------------------------------------------------------------------------
def darcy_metrics(admittance_hw, grid=FLOW_GRID, axes=(0, 1)):
    """Compute equivalent K, principal-axis anisotropy and the sensitivity map from a high-resolution admittance field.

    Returns a dict: K_mean, K_x, K_y, aniso, sens (normalised grid x grid).
    """
    k = coarsen(admittance_hw, grid, "mean")
    if k.shape != (grid, grid):
        k = np.asarray(k).reshape(grid, grid)
    Ks = []
    for ax in axes:
        q0 = q0_uniform(grid, ax)
        q, _ = darcy_solve(k, ax, False)
        Ks.append(float(q / max(q0, 1e-12)))
    # Sensitivity: compute dQ/dk once per direction and average
    sens = np.zeros((grid, grid), np.float64)
    for ax in axes:
        _, s = darcy_solve(k, ax, True)
        sens += s
    sens /= max(len(axes), 1)
    sens = ndi.gaussian_filter(sens, 0.7)
    mx = float(sens.max())
    if mx > 0:
        sens /= mx
    return {"K_x": Ks[0], "K_y": Ks[1],
            "K_mean": float(np.mean(Ks)),
            "aniso": float(abs(math.log(max(Ks[0], 1e-9) / max(Ks[1], 1e-9)))),
            "sens": sens.astype(np.float32)}


# ---------------------------------------------------------------------------
# 3 Percolation and spanning clusters
# ---------------------------------------------------------------------------
def percolation(mask, conn=1):
    """Return (spans, largest cluster fraction, spanning cluster fraction, number of components).

    Spanning is defined as a single connected cluster touching both the left and right
    boundaries or both the top and bottom boundaries. This is a necessary condition for
    macroscopic flow: clusters that do not span contribute storage but not equivalent
    permeability.
    """
    m = np.asarray(mask) > 0
    if not m.any():
        return False, 0.0, 0.0, 0
    st = ndi.generate_binary_structure(2, conn)
    lab, n = ndi.label(m, structure=st)
    sizes = np.bincount(lab.ravel())
    left = set(np.unique(lab[:, 0]).tolist()) - {0}
    right = set(np.unique(lab[:, -1]).tolist()) - {0}
    top = set(np.unique(lab[0, :]).tolist()) - {0}
    bot = set(np.unique(lab[-1, :]).tolist()) - {0}
    spanning = (left & right) | (top & bot)
    sspan = sum(sizes[i] for i in spanning)
    return bool(spanning), float(sizes[1:].max() / m.sum()), float(sspan / m.sum()), int(n)


# ---------------------------------------------------------------------------
# 5 Mechanical consistency
# ---------------------------------------------------------------------------
def conjugate_offset(friction_deg=30.0, rng=None, jitter_deg=4.0):
    """Conjugate shear-fracture angle: from the internal friction angle, 2*theta ~ 90 - phi,
    typically about 60 degrees for tectonic fractures in volcanic rocks."""
    base = 90.0 - friction_deg
    if rng is not None:
        base += float(rng.normal(0.0, jitter_deg))
    return float(np.clip(base, 45.0, 75.0))


def columnar_offset(rng=None, jitter_deg=6.0):
    """Columnar joints are near-orthogonal (cooling-contraction tensile stress field), angle about 90 degrees."""
    v = 90.0
    if rng is not None:
        v += float(rng.normal(0.0, jitter_deg))
    return float(np.clip(v, 78.0, 102.0))


# ---------------------------------------------------------------------------
# 6 Beer-Lambert imaging chain
# ---------------------------------------------------------------------------
def beer_lambert(mu_field, I0=255.0, beam_hardening=0.06, path=1.0):
    """Generate transmitted intensity from a linear attenuation coefficient field, with a low-order beam-hardening correction.

    I = I0 exp(-mu * path); beam hardening slightly lowers the effective mu in thick or
    dense regions and is approximated by the first-order correction mu_eff = mu (1 - c * mu),
    rather than simply adding "nice-looking" noise.
    """
    mu = np.asarray(mu_field, np.float64)
    mu_eff = mu * (1.0 - beam_hardening * np.clip(mu - 1.0, 0.0, None))
    return I0 * np.exp(-np.clip(mu_eff, 0.0, None) * path)


def poisson_noise(I, rng, photons=800.0):
    """Poisson approximation of CT photon-count noise (stronger signal gives larger absolute noise but higher SNR)."""
    I = np.clip(np.asarray(I, np.float64), 0.0, None)
    lam = I / 255.0 * photons
    counts = rng.poisson(np.clip(lam, 0.0, None)).astype(np.float64)
    return np.clip(counts / photons * 255.0, 0, 255).astype(np.float32)


# ---------------------------------------------------------------------------
# 7 REV and volume conservation
# ---------------------------------------------------------------------------
def rev_cv(field, blocks=4):
    """Coefficient of variation of sub-block means; smaller values indicate a closer approach to a representative volume element."""
    a = np.asarray(field, np.float64)
    h, w = a.shape
    vals = []
    for i in range(blocks):
        for j in range(blocks):
            b = a[i * h // blocks:(i + 1) * h // blocks,
                  j * w // blocks:(j + 1) * w // blocks]
            vals.append(float(b.mean()))
    vals = np.asarray(vals)
    return float(vals.std() / max(abs(vals.mean()), 1e-9))


def physical_gate(mask, aperture, gray, fg_range=(0.005, 0.0441),
                  require_spanning=True, max_rev_cv=2.0):
    """Generator rejection-sampling gate: if any condition fails, the seed is resampled.

    Returns (ok: bool, report: dict). The report is written into the sample metadata so
    that physical plausibility is auditable rather than merely asserted.
    """
    fg = float((mask > 0).mean())
    span, largest, span_frac, ncomp = percolation(mask)
    adm = cubic_law_admittance(aperture)
    d = darcy_metrics(adm)
    cv = rev_cv(coarsen(aperture, FLOW_GRID, "mean"))
    rep = {"fg_ratio": round(fg, 6), "spanning": bool(span),
           "largest_cluster_frac": round(largest, 5),
           "spanning_frac": round(span_frac, 5), "components": int(ncomp),
           "K_mean": round(d["K_mean"], 4), "K_x": round(d["K_x"], 4),
           "K_y": round(d["K_y"], 4), "aniso": round(d["aniso"], 5),
           "rev_cv": round(cv, 5), "gray_mean": round(float(np.asarray(gray).mean()), 3)}
    ok = (fg_range[0] <= fg <= fg_range[1]
          and (span or not require_spanning)
          and cv <= max_rev_cv
          and np.isfinite(d["K_mean"]) and d["K_mean"] > 0)
    rep["accepted"] = bool(ok)
    return bool(ok), rep


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    H = W = 256
    a = np.ones((H, W), np.float32) * 0.05
    a[100:104, :] = 3.0            # a spanning fracture
    m = (a > 1).astype(np.uint8)
    print("percolation:", percolation(m))
    print("darcy:", {k: v for k, v in darcy_metrics(cubic_law_admittance(a)).items()
                     if k != "sens"})
    print("conjugate offset:", conjugate_offset(rng=rng))
    print("gate:", physical_gate(m, a, np.full((H, W), 120, np.uint8)))
