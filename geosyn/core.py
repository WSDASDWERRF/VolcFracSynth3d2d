# -*- coding: utf-8 -*-
"""core.py -- volcanic lithofacies synthesis core (shared by the 3D+2D fused generator and the 2D baseline).

Purpose
-------
Explicitly parameterise the geological priors that segmentation algorithms can exploit
in volcanic-rock micro-CT, so that both synthesis algorithms share the same definitions:

  * geosyn/fused.py     3D+2D fused generator (GeoSyn-Volc Fused)
  * geosyn/legacy2d.py  legacy 2D GeoSyn-2D baseline

Geological basis
----------------
Reservoir space in volcanic rocks results from one or more superimposed
"eruption - cooling - alteration" cycles, not from a single set of fractures under one
stress field. This work decomposes the observable linear discontinuities into three
generations:

  G1 cooling-contraction generation: columnar/globular joints with regular attitude,
      occurring in sets; two sets are nearly conjugate and have the highest orientation
      concentration; dominated by low-density open fractures.
  G2 tectonic-fracturing generation: controlled by the regional stress field, a single
      dominant orientation, the longest traces and prone to spanning; commonly filled
      later by calcite, quartz or chlorite, hence the highest fraction of bright
      mineral-filled veins.
  G3 weathering and micro-fracture generation: developed near exposed surfaces,
      near-isotropic in orientation, short and dense, with the smallest apertures.

Polarity is the most fundamental difference between volcanic-rock CT and ordinary crack
photographs: open fractures are low-density dark lines while filled veins are
high-density bright lines. They have opposite gray-level polarity yet belong to the same
geometric class of "linear discontinuity". The original generator produced only dark
lines, so a model could not learn bright veins and could not suppress rounded
vesicle/amygdale false positives.

Alignment with GeoTopoNet-type segmentation algorithms
-------------------------------------------------------
  GOP / MoGOP rely on estimable circular orientation statistics -> this module outputs
      mu/kappa/weights explicitly for each generation
  MSF         relies on multi-scale thin-line responses    -> this module provides
      power-law lengths + log-normal aperture spectra
  Bipolar ridge responses rely on both bright and dark linear bodies -> this module
      assigns polarity per fracture
  Vesicle-suppression gates rely on rounded distractors      -> this module provides
      banded vesicles + amygdales + phenocrysts
  Domain gap (synthetic images too bright, real background dark gray) -> this module
      provides gray-level histogram matching to the real W21 distribution

All randomness is controlled by the numpy Generator passed in; the same seed reproduces
the same result exactly.
"""
import os
import json
import math
import numpy as np

try:
    import cv2
except ImportError:  # a 3D pipeline venv may not have cv2; fall back to numpy
    cv2 = None

from scipy import special as _sp
from scipy import ndimage as _ndi

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Empirical gray-level CDF of the W21 training block shipped with the repository
# (256 quantiles, no raw images). It is a set of aggregate statistics containing no
# original CT pixels, so it can be published safely. To substitute your own core,
# recompute it with cdf_from_images() and overwrite the file.
DEFAULT_CDF = os.path.join(REPO_ROOT, "configs", "gray_cdf_w21.json")

# ---------------------------------------------------------------------------
# Geological parameters for the three generations (angles in degrees, orientation period 180 degrees)
# ---------------------------------------------------------------------------
GENERATIONS = {
    "G1_cooling": {
        "label": "Cooling-contraction joints (columnar/globular joints, occurring as conjugate sets)",
        "weight": 0.30,
        "mu_range": (0.0, 180.0),
        "kappa_range": (9.0, 26.0),
        "count_range": (2, 5),
        "length_range": (90.0, 210.0),
        "aperture_range": (1.2, 3.0),
        "fill_prob": 0.12,          # fraction of bright mineral-filled veins
        "conjugate": True,          # two nearly conjugate orientations
        "conjugate_offset_deg": 62.0,
    },
    "G2_tectonic": {
        "label": "Tectonic fractures (oriented, through-going, often mineral-filled)",
        "weight": 0.42,
        "mu_range": (0.0, 180.0),
        "kappa_range": (6.0, 18.0),
        "count_range": (1, 3),
        "length_range": (170.0, 340.0),
        "aperture_range": (2.0, 5.5),
        "fill_prob": 0.58,
        "conjugate": False,
    },
    "G3_weathering": {
        "label": "Weathering and micro-fractures (near-isotropic, short and dense)",
        "weight": 0.28,
        "mu_range": (0.0, 180.0),
        "kappa_range": (0.4, 2.6),
        "count_range": (7, 22),
        "length_range": (12.0, 70.0),
        "aperture_range": (0.7, 1.8),
        "fill_prob": 0.28,
        "conjugate": False,
    },
}

# Gray-level intensities: real volcanic-rock CT has a dark-gray matrix, darker open
# fractures, and brighter filled veins and phenocrysts
INTENSITY = {
    "matrix": 118.0,
    "open_fracture": 38.0,       # low-density open fracture / vesicle
    "filled_vein": 214.0,        # high-density filled vein such as calcite or quartz
    "amygdale_core": 196.0,      # mineral filling of amygdales
    "amygdale_rim": 52.0,        # dark rim of amygdales
    "phenocryst": 232.0,         # pyroxene, magnetite phenocrysts
    "matrix_perlin_amp": 9.0,
    "matrix_grf_amp": 5.0,
}

# Foreground-ratio range of real W21 slices (measured 0.50% - 4.41%)
TARGET_FG_RANGE = (0.005, 0.0441)


def von_mises_deg(mu_deg, kappa, rng, n=1):
    """Sample orientation angles with period 180 degrees; returns radians. mu_deg is the dominant orientation in [0,180)."""
    mu = np.deg2rad(mu_deg)
    out = np.empty(n, np.float64)
    for i in range(n):
        for _ in range(200):
            x = rng.uniform(-np.pi / 2, np.pi / 2)
            if rng.random() < np.exp(kappa * (np.cos(2 * (x - mu)) - 1)):
                out[i] = x
                break
        else:
            out[i] = mu
    return out


def sample_generations(rng, jitter=True):
    """Sample the orientation-field parameters of the three generations. Returns a dict that can be written directly to metadata.

    The returned structure is consistent with the GOP/MoGOP prior: mu is the dominant
    orientation in double-angle representation (degrees), kappa is the concentration, and
    weight is the share of that generation in the fracture network.
    """
    out = {}
    for key, g in GENERATIONS.items():
        mu = float(rng.uniform(*g["mu_range"]))
        kap = float(rng.uniform(*g["kappa_range"]))
        w = g["weight"]
        if jitter:
            w *= float(rng.uniform(0.80, 1.20))
        out[key] = {
            "label": g["label"],
            "mu_deg": round(mu, 3),
            "kappa": round(kap, 3),
            "weight": round(w, 5),
            "count": int(rng.integers(g["count_range"][0], g["count_range"][1] + 1)),
            "length_px": [round(float(x), 2) for x in g["length_range"]],
            "aperture_px": [round(float(x), 2) for x in g["aperture_range"]],
            "fill_prob": g["fill_prob"],
            "conjugate": g["conjugate"],
        }
    s = sum(v["weight"] for v in out.values())
    for v in out.values():
        v["weight"] = round(v["weight"] / s, 5)
    return out


def assign_polarity(rng, fill_prob, n=1):
    """Assign polarity per fracture: 0=open dark fracture, 1=high-density mineral-filled bright vein."""
    return (rng.random(n) < fill_prob).astype(np.uint8)


def power_law_length(rng, lo, hi, alpha=2.1):
    """Power-law sampling of hierarchical fracture lengths, p(l) ~ l^-alpha, truncated to [lo, hi]."""
    u = rng.random()
    lo_a, hi_a = lo ** (1 - alpha), hi ** (1 - alpha)
    return float((lo_a + u * (hi_a - lo_a)) ** (1.0 / (1.0 - alpha)))


# ---------------------------------------------------------------------------
# Circular statistics: identical to the Rayleigh / von Mises definitions of GOP
# ---------------------------------------------------------------------------
def _skeleton_orientations(mask, radius=3, max_pts=4000):
    """Obtain a set of orientation angles (radians, period pi) from the local principal direction of the binary-mask skeleton."""
    try:
        from skimage.morphology import skeletonize
        sk = skeletonize(np.asarray(mask) > 0)
    except ImportError:
        sk = _ndi.binary_erosion(np.asarray(mask) > 0, iterations=1)
    yy, xx = np.nonzero(sk)
    if len(xx) == 0:
        return np.array([])
    if len(xx) > max_pts:
        sel = np.random.default_rng(0).choice(len(xx), max_pts, replace=False)
        yy, xx = yy[sel], xx[sel]
    h, w = sk.shape
    angs = []
    for y, x in zip(yy, xx):
        y0, y1 = max(0, y - radius), min(h, y + radius + 1)
        x0, x1 = max(0, x - radius), min(w, x + radius + 1)
        ly, lx = np.nonzero(sk[y0:y1, x0:x1])
        if len(lx) < 3:
            continue
        pts = np.stack([lx + x0 - x, ly + y0 - y], 1).astype(np.float64)
        cov = pts.T @ pts
        ev, evec = np.linalg.eigh(cov)
        v = evec[:, -1]
        angs.append(math.atan2(v[1], v[0]))
    return np.asarray(angs)


def kappa_from_R(R, lo=1e-4, hi=60.0, iters=60):
    """Invert the von Mises concentration from the mean resultant length R (numerical inverse of A1(k)=I1(k)/I0(k))."""
    R = float(np.clip(R, 1e-6, 0.999999))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        a1 = _sp.i1e(mid) / max(_sp.i0e(mid), 1e-12)
        if a1 < R:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def orientation_prior(mask, max_pts=4000):
    """Estimate (mu_deg, kappa, R, n) from a mask, consistent with the orientation prior of GeoTopoNet.

    max_pts can be lowered to speed up large-batch statistics; the default of 4000 is used
    for generator metadata.
    """
    angs = _skeleton_orientations(mask, max_pts=max_pts)
    if len(angs) < 10:
        return {"mu_deg": 0.0, "kappa": 0.0, "R": 0.0, "n": int(len(angs))}
    z = np.exp(2j * angs).mean()
    R = float(abs(z))
    mu = (float(np.angle(z)) / 2.0) % np.pi
    return {"mu_deg": round(math.degrees(mu), 3),
            "kappa": round(kappa_from_R(R), 4),
            "R": round(R, 5), "n": int(len(angs))}


# ---------------------------------------------------------------------------
# Real-domain gray-level alignment: addresses the domain gap documented in
# author_synth_report.md (synthetic images are too bright)
# ---------------------------------------------------------------------------
def load_cdf(path=None):
    """Load the empirical gray-level CDF of the real domain (length 256, monotone, last value 1).

    By default reads the ``configs/gray_cdf_w21.json`` shipped with the repository; ``--cdf``
    can also point to a CDF file recomputed from your own CT slices.
    """
    path = path or DEFAULT_CDF
    with open(path, encoding="utf-8") as f:
        obj = json.load(f)
    cdf = np.asarray(obj["cdf"], np.float64)
    if cdf.shape != (256,) or not np.all(np.diff(cdf) >= 0) or cdf[-1] < 0.999999:
        raise ValueError("Invalid gray-level CDF: %s" % path)
    cdf[-1] = 1.0
    return cdf


def ct_to_gray8(im, lo_p=0.5, hi_p=99.5):
    """uint16 CT -> uint8, per-slice 0.5/99.5 percentile stretch (consistent with the paper preprocessing)."""
    x = np.asarray(im, np.float32)
    lo, hi = np.percentile(x, [lo_p, hi_p])
    x = np.clip((x - lo) / max(hi - lo, 1.0), 0.0, 1.0)
    return (x * 255.0 + 0.5).astype(np.uint8)


def cdf_from_images(images, source="user CT slices"):
    """Recompute the CDF from a set of uint8 (or uint16) grayscale images; returns a dict ready to be saved.

    The generator only needs this 256-bin aggregate, so raw CT slices **need not** be
    published with the code.
    """
    hist = np.zeros(256, np.float64)
    got = 0
    for im in images:
        g = ct_to_gray8(im) if np.asarray(im).dtype != np.uint8 else np.asarray(im)
        hist += np.bincount(g.ravel(), minlength=256).astype(np.float64)
        got += 1
    if got == 0:
        raise RuntimeError("No slices available; cannot build the gray-level CDF")
    cdf = np.cumsum(hist / max(hist.sum(), 1.0))
    cdf[-1] = 1.0
    return {"source": source, "n_slices": got,
            "cdf": [round(float(v), 8) for v in cdf]}


def save_cdf(obj, path):
    """Write the result of cdf_from_images() to JSON."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False)
    return path


def match_gray_to_real(I, cdf=None, strength=1.0):
    """Histogram matching: map synthetic gray-level quantiles to the empirical W21 distribution.

    strength=0 is the identity; 0<strength<1 retains part of the synthetic-domain contrast.
    The default CDF comes from configs/gray_cdf_w21.json shipped with the repository and
    depends on no local data.
    """
    I = np.asarray(I, np.float32)
    if cdf is None:
        cdf = load_cdf()
    cdf = np.asarray(cdf, np.float64)
    flat = I.ravel()
    order = np.argsort(flat, kind="stable")
    ranks = np.empty(len(flat), np.float64)   # must be float, otherwise ranks are truncated to integers
    ranks[order] = np.arange(len(flat), dtype=np.float64) / max(len(flat) - 1, 1)
    mapped = np.interp(ranks, cdf, np.arange(256, dtype=np.float64))
    mapped = mapped.reshape(I.shape)
    out = (1.0 - strength) * I + strength * mapped
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def js_divergence(a, b, bins=256):
    """Jensen-Shannon divergence of the gray-level histograms of two images, quantifying the domain gap."""
    ha = np.histogram(np.asarray(a).ravel(), bins=bins, range=(0, 255))[0].astype(np.float64)
    hb = np.histogram(np.asarray(b).ravel(), bins=bins, range=(0, 255))[0].astype(np.float64)
    ha /= max(ha.sum(), 1); hb /= max(hb.sum(), 1)
    m = 0.5 * (ha + hb)
    def kl(p, q):
        nz = p > 0
        return float((p[nz] * np.log2(p[nz] / np.maximum(q[nz], 1e-12))).sum())
    return 0.5 * kl(ha, m) + 0.5 * kl(hb, m)


def connectivity_stats(mask):
    """Connectivity statistics for topological comparison along the permeability line of work."""
    m = np.asarray(mask) > 0
    if not m.any():
        return {"components": 0, "largest_frac": 0.0, "branch_points": 0}
    lab, n = _ndi.label(m, structure=np.ones((3, 3), int))
    sizes = np.bincount(lab.ravel())[1:]
    try:
        from skimage.morphology import skeletonize
        sk = skeletonize(m)
        nb = _ndi.convolve(sk.astype(np.uint8), np.ones((3, 3), np.uint8),
                           mode="constant") - sk.astype(np.uint8)
        branch = int(((sk) & (nb >= 3)).sum())
    except ImportError:
        branch = 0
    return {"components": int(n), "largest_frac": round(float(sizes.max() / m.sum()), 5),
            "branch_points": branch}


def summarize(I, mask, extra=None):
    """Per-sample quality-control record: foreground ratio, polarity, orientation prior, connectivity."""
    rec = {"fg_ratio": round(float((mask > 0).mean()), 6),
           "gray_mean": round(float(np.asarray(I).mean()), 3),
           "gray_std": round(float(np.asarray(I).std()), 3),
           "orientation": orientation_prior(mask),
           "connectivity": connectivity_stats(mask)}
    if extra:
        rec.update(extra)
    return rec


if __name__ == "__main__":
    cdf = load_cdf()
    print("gray CDF loaded, len =", len(cdf), "median gray =",
          int(np.searchsorted(cdf, 0.5)))
    g = sample_generations(np.random.default_rng(0))
    for k, v in g.items():
        print(k, "mu=%.1f kappa=%.1f w=%.3f n=%d" %
              (v["mu_deg"], v["kappa"], v["weight"], v["count"]))
