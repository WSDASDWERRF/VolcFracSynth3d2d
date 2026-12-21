# -*- coding: utf-8 -*-
"""fused.py -- GeoSyn-Volc Fused: a fused generator combining a 3D plane volume with 2D imaging.

How the two parts are fused (each contributes its strengths rather than being two
separate variants)
-------------------------------------------------------------------------------------
From the 3D Fisher fracture-plane volume pipeline (an independent, compact
re-implementation; see NOTICE.md):
  * true 3D fracture surfaces (a Fisher spherical orientation yields strike + dip),
    instead of a single line drawn in 2D;
  * 3D connectivity and percolation: the same fracture continues across adjacent
    slices, which is exactly the physical prerequisite of the permeability line of work;
  * multi-generation cross-cutting, banded vesicles, amygdale filling and high-density
    phenocrysts;
  * multi-mineral linear attenuation coefficients and a CT imaging chain.
From the project's 2D GeoSyn-2D:
  * von Mises circular orientation field and interpretable kappa concentration (the
    prior convention of GOP/MoGOP);
  * Gaussian random field wall roughness, power-law length hierarchy and log-normal
    apertures;
  * multi-octave Perlin mineral texture, PSF blur, ring artifacts and histogram
    alignment to the real domain;
  * all parameters are explicit, a single seed is fully reproducible, and labels are
    frozen before imaging degradation.

Fusion order: 3D plane volume -> slicing along z -> 2D orientation/roughness refinement
-> Beer-Lambert projection -> reconstruction-domain CT degradation -> gray-level
alignment to real W21 -> physics gate (rejection sampling).

The physics constraints are provided by geosyn/physics.py; all are genuinely computed
and written into metadata so that they can be audited:
  cubic-law admittance a^3, Darcy equivalent K and sensitivity, percolating clusters,
  aperture-length scaling, conjugate-angle mechanical consistency, REV coefficient of
  variation, Beer-Lambert imaging.

Run (from the repository root; 240 train + 60 val is the paper's production dataset):
  python -m geosyn.generate fused --n-train 240 --n-val 60 --out data/synthetic_volc
"""
import os
import json
import math
import time
import copy
import argparse

import numpy as np
import cv2
from PIL import Image
from scipy import ndimage as ndi

from . import core as vsc
from . import physics as phy

SIZE = 256
DEPTH = 40                      # 3D volume depth (number of slices), balancing connectivity and memory
TARGET_FG = (0.005, 0.0441)     # foreground-ratio range measured on the eight real W21 slice stacks
SLICES_PER_VOLUME = 5
SEED_OFFSET_TRAIN = 0
SEED_OFFSET_VAL = 900000
HIST_STRENGTH = 0.85


# ---------------------------------------------------------------------------
# 3D base: Fisher spherical orientation -> plane normal -> rough fracture surface
# ---------------------------------------------------------------------------
def _fisher_normal(strike_deg, dip_deg, rng, kappa):
    """Construct a fracture-plane normal from strike/dip and add a Fisher spherical perturbation.

    This is a compact implementation of the 3D pipeline's _sample_fisher_direction:
    the normal is n = (sin(dip)sin(strike), sin(dip)cos(strike), -cos(dip)).
    """
    s, d = np.deg2rad(strike_deg), np.deg2rad(dip_deg)
    n = np.array([np.sin(d) * np.sin(s), np.sin(d) * np.cos(s), -np.cos(d)])
    n /= np.linalg.norm(n)
    # Planes controlled by the same stress field are not exactly parallel: perturb by an angular distance ~ 1/sqrt(kappa)
    pert = rng.normal(0, 1.0 / max(math.sqrt(kappa), 1e-3) * 0.35, 3)
    n = n + pert - np.dot(n, pert) * n
    return n / np.linalg.norm(n)


def _rough_field_3d(shape, corr, rng):
    """3D Gaussian random field simulating spectral roughness of the fracture wall (Hurst-type low-frequency undulation)."""
    w = rng.normal(size=shape).astype(np.float32)
    return ndi.gaussian_filter(w, sigma=corr, mode="reflect")


def _draw_plane(frac, gen, fill, ap, n, center, half_extent, aperture,
                rough, rng, gen_id, polarity, mineral_id):
    """Write one rough 3D fracture plane into the volume arrays; an ellipsoidal window controls trace length."""
    H, W, D = frac.shape
    # Volume array axis order is fixed as (H, W, D) = (y, x, z)
    yy, xx, zz = np.ogrid[:H, :W, :D]
    dx, dy, dz = xx - center[0], yy - center[1], zz - center[2]
    dist = n[0] * dx + n[1] * dy + n[2] * dz
    if rough is not None:
        dist = dist + rough * aperture * 0.9
    # Ellipsoidal window: extended along the two in-plane directions, very thin in the normal direction (no in-place ops, to avoid broadcast conflicts)
    along = ((dx * (-n[1]) + dy * n[0]) ** 2 / max(half_extent ** 2, 1.0)
             + dz ** 2 / max((half_extent * 0.55) ** 2, 1.0))
    win = along < 1.0
    band = (np.abs(dist) < max(0.55, aperture * 0.5)) & win
    if not band.any():
        return 0
    # Generation cross-cutting: the new generation overwrites the old one at intersections, and older fractures are offset
    if gen_id > 0:
        cut = band & (gen < gen_id)
        if cut.any():
            frac[cut & (np.abs(dist) > 0.25)] = 0
    frac[band] = 1
    gen[band] = gen_id + 1
    fill[band] = (mineral_id if polarity else 0)
    ap[band] = aperture
    return int(band.sum())


def _vesicle_volume(shape, rng, banded=True):
    """Vesicles enriched at the top and bottom of the lava flow, plus amygdales partially filled with minerals.

    Vesicles concentrate at the top and bottom of a lava flow because volatiles escape
    there, and are sparse in the middle; this is the most distinctive geometric feature
    that separates volcanic rocks from clastic-rock pores, and it is also the main source
    of rounded false positives for segmentation models.
    """
    H, W, D = shape
    ves = np.zeros(shape, np.uint8)
    amyg = np.zeros(shape, np.uint8)
    z = np.linspace(0, 1, D)
    if banded:
        p = np.exp(-0.5 * ((z - 0.12) / 0.10) ** 2) + np.exp(-0.5 * ((z - 0.88) / 0.10) ** 2)
    else:
        p = np.ones(D)
    p = p / p.sum()
    n = int(rng.integers(45, 150))
    for _ in range(n):
        cz = int(rng.choice(D, p=p))
        cy, cx = int(rng.integers(0, H)), int(rng.integers(0, W))
        r = float(rng.uniform(2.0, 9.0))
        z0, z1 = max(0, int(cz - r * 0.6)), min(D, int(cz + r * 0.6) + 1)
        y0, y1 = max(0, int(cy - r)), min(H, int(cy + r) + 1)
        x0, x1 = max(0, int(cx - r)), min(W, int(cx + r) + 1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            continue
        yy, xx, zz = np.ogrid[y0:y1, x0:x1, z0:z1]
        # Array axis order is fixed as (H,W,D): yy->H, xx->W, zz->D
        e = ((yy - cy) / max(r, 1)) ** 2 + ((xx - cx) / max(r * 1.25, 1)) ** 2 + \
            ((zz - cz) / max(r * 0.6, 1)) ** 2
        ball = e < 1.0
        sl = (slice(y0, y1), slice(x0, x1), slice(z0, z1))
        vsub = ves[sl]
        vsub[ball] = 1
        if rng.random() < 0.35:                       # amygdale: vesicle filled with mineral
            asub = amyg[sl]
            asub[e < 0.42] = 1
    return ves, amyg


def make_volume(seed, size=None, depth=None):
    """Generate one 3D volcanic rock volume and return (volumes, geology_meta).

    When size/depth are None, the module-level configuration is used (which --config
    can override).
    """
    size = SIZE if size is None else int(size)
    depth = DEPTH if depth is None else int(depth)
    rng = np.random.default_rng(seed)
    shape = (size, size, depth)
    frac = np.zeros(shape, np.uint8)
    gen = np.zeros(shape, np.uint8)
    fill = np.zeros(shape, np.uint8)     # 0=open fracture, 1..3=filling-mineral id
    ap = np.zeros(shape, np.float32)
    gens = vsc.sample_generations(rng)
    rough3 = _rough_field_3d(shape, float(rng.uniform(2.0, 5.0)), rng)
    rough3 = rough3 / (rough3.std() + 1e-6)

    mineral_ids = {m: i + 1 for i, m in enumerate(phy.FILL_MINERALS)}
    per_gen = {}
    conj = phy.columnar_offset(rng=rng)
    conj_shear = phy.conjugate_offset(rng=rng)

    for gi, (gkey, g) in enumerate(gens.items()):
        n_seams = g["count"]
        stats = []
        for j in range(n_seams):
            # 2D side: the von Mises orientation field gives the dominant strike; 3D side: the Fisher dip gives the plane normal
            mu = g["mu_deg"]
            if g["conjugate"] and j % 2 == 1:
                mu = (mu + conj) % 180.0
            if gkey == "G2_tectonic" and j % 2 == 1:
                mu = (mu + conj_shear) % 180.0
            strike = float(vsc.von_mises_deg(mu, g["kappa"], rng)[0])
            strike_deg = math.degrees(strike) % 180.0
            dip_deg = float(rng.uniform(28.0, 88.0))
            nvec = _fisher_normal(strike_deg, dip_deg, rng, g["kappa"])
            L = vsc.power_law_length(rng, g["length_px"][0], g["length_px"][1], 2.1)
            a = phy.aperture_from_length(L, rng=rng)
            a = float(np.clip(a, g["aperture_px"][0], g["aperture_px"][1]))
            pol = bool(rng.random() < g["fill_prob"])
            mineral = int(rng.integers(0, len(phy.FILL_MINERALS)))
            center = (rng.uniform(0.15, 0.85) * size,
                      rng.uniform(0.15, 0.85) * size,
                      rng.uniform(0.10, 0.90) * depth)
            nv = _draw_plane(frac, gen, fill, ap, nvec, center, L * 0.55, a,
                             rough3, rng, gi, pol, mineral_ids[phy.FILL_MINERALS[mineral]])
            stats.append({"strike_deg": round(strike_deg, 2), "dip_deg": round(dip_deg, 2),
                          "length_px": round(L, 2), "aperture_px": round(a, 3),
                          "polarity": "filled" if pol else "open",
                          "mineral": phy.FILL_MINERALS[mineral] if pol else None,
                          "voxels": nv})
        per_gen[gkey] = {"params": g, "fractures": stats}

    ves, amyg = _vesicle_volume(shape, rng, banded=True)
    # Phenocrysts: high-density mineral clots, 3D ellipsoids
    pheno = np.zeros(shape, np.uint8)
    for _ in range(int(rng.integers(6, 18))):
        cy, cx, cz = int(rng.integers(0, size)), int(rng.integers(0, size)), int(rng.integers(0, depth))
        r = float(rng.uniform(2.0, 6.0))
        z0, z1 = max(0, int(cz - r)), min(depth, int(cz + r) + 1)
        y0, y1 = max(0, int(cy - r)), min(size, int(cy + r) + 1)
        x0, x1 = max(0, int(cx - r)), min(size, int(cx + r) + 1)
        if z0 >= z1 or y0 >= y1 or x0 >= x1:
            continue
        yy, xx, zz = np.ogrid[y0:y1, x0:x1, z0:z1]
        e = ((yy - cy) ** 2 + (xx - cx) ** 2 + (zz - cz) ** 2) / (r ** 2)
        psub = pheno[(slice(y0, y1), slice(x0, x1), slice(z0, z1))]
        psub[e < 1] = 1

    # Labels are frozen before imaging: linear discontinuities include open fractures and filled veins, not vesicles/phenocrysts
    mask3 = (frac > 0) & (ves == 0)
    lab, ncomp = ndi.label(mask3, structure=ndi.generate_binary_structure(3, 1))
    meta = {"seed": seed, "shape": list(shape), "generations": per_gen,
            "columnar_offset_deg": round(conj, 2), "shear_offset_deg": round(conj_shear, 2),
            "vol_components_3d": int(ncomp),
            "vol_fg_ratio": round(float(mask3.mean()), 6),
            "vesicle_ratio": round(float(ves.mean()), 6),
            "amygdale_ratio": round(float(amyg.mean()), 6),
            "phenocryst_ratio": round(float(pheno.mean()), 6),
            "filled_frac": round(float((fill > 0).sum() / max(mask3.sum(), 1)), 5)}
    return {"frac": frac, "gen": gen, "fill": fill, "ap": ap, "ves": ves,
            "amyg": amyg, "pheno": pheno, "mask3": mask3}, meta


# ---------------------------------------------------------------------------
# 2D slice refinement + Beer-Lambert imaging chain
# ---------------------------------------------------------------------------
def _perlin2(shape, rng, octaves=4):
    h, w = shape
    out = np.zeros((h, w), np.float32)
    amp, cell = 1.0, 8
    for _ in range(octaves):
        gh, gw = max(2, h // cell), max(2, w // cell)
        g = rng.normal(size=(gh, gw)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        amp *= 0.5
        cell *= 2
    return (out - out.mean()) / (out.std() + 1e-6)


def _sparsify_fr(fr, target_fg, rng, sigma=2.2):
    """Draw sparsity from the block-level foreground ratio of real W21 and dilute the fracture network with low-frequency irregular patches.

    Measured gap under the same 128x128 block definition: real-domain fg quantiles
    (0/25/50/75/90) are 0 / 0.0002 / 0.0026 / 0.0164 / 0.0404, and 45.7% of blocks have
    fg<0.002; the original fused data give 0 / 0.0209 / 0.0330 / 0.0481 / 0.0629, i.e.
    fractures fill almost every block uniformly. At the whole-image level both actually
    lie within the measured range (0.005, 0.0441); what mismatches is the **spatial
    distribution pattern**, not the total amount. This operator is therefore used only
    for falsifiable controlled experiments: reduce the whole image to the target ratio
    and observe whether real-domain metrics rise or fall, without presupposing the
    conclusion.

    Thresholding a low-frequency Gaussian field produces irregular enrichment zones, and
    bisection solves for the threshold at which the actual fg approaches the target. Both
    mask and gray levels are driven by the same fr, so after thinning the image and
    labels remain self-consistent and no contradictory supervision is created.

    sigma controls the "spatial aggregation pattern" variable: a small sigma (default
    2.2) produces fine fragmented patches, equivalent to diluting the whole image
    uniformly, so local density and percolation break up together; a large sigma (24)
    produces a few large enrichment zones in which fractures keep their original
    density, aperture and connectivity, while everything outside is empty, closer to the
    real-domain pattern "most blocks empty, a few blocks locally dense". Both settings
    are reduced to the same whole-image foreground ratio, so paired experiments can
    separate "total amount" from "spatial aggregation pattern".
    """
    if target_fg is None or float(fr.mean()) <= target_fg:
        return fr
    # Irregular low-frequency patches decide which fracture segments remain; bisection solves for the threshold at which the actual fg approaches the target.
    u = ndi.gaussian_filter(rng.random(fr.shape, np.float32), sigma=sigma)
    lo, hi = 0.0, 1.0
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        if float((fr & (u < mid)).mean()) < target_fg:
            lo = mid
        else:
            hi = mid
    return fr & (u < 0.5 * (lo + hi))


# Empirical fg quantiles of 2160 128x128 blocks on the real W21 training slice stacks (measured values)
REAL_FG_QUANTILES = np.array([0.0, 0.0002, 0.0026, 0.0164, 0.0404, 0.0472, 0.0561],
                             np.float64)


def render_slice(vol, z, rng, cdf, hist_strength=0.85, target_fg=None,
                 sparse_sigma=2.2):
    """Render slice z of the 3D volume into a CT grayscale image, binary label, aperture map and attenuation-coefficient map."""
    H, W, D = vol["frac"].shape
    fr = _sparsify_fr(vol["frac"][:, :, z] > 0, target_fg, rng, sigma=sparse_sigma)
    ves = vol["ves"][:, :, z] > 0
    amyg = vol["amyg"][:, :, z] > 0
    pheno = vol["pheno"][:, :, z] > 0
    fill = vol["fill"][:, :, z]
    ap = vol["ap"][:, :, z].astype(np.float32)

    # 2D refinement: GRF perturbation of the fracture wall (inherits the GeoSyn roughness operator), applied only at edges
    edge = fr & ~ndi.binary_erosion(fr, iterations=1)
    if edge.any():
        r = rng.normal(0, 0.22, (H, W)).astype(np.float32)
        r = ndi.gaussian_filter(r, 0.8)
        ap = np.where(edge, np.clip(ap + r, 0.6, 7.0), ap).astype(np.float32)

    # Label: linear discontinuities (dark fractures and bright veins); vesicles are not labels
    mask = (fr & ~ves & ~pheno).astype(np.uint8)
    # Binary split into open fractures (fill==0, dark, low attenuation) and filled veins (fill>0, bright, mineral-sealed):
    # both are linear structures geometrically, but their hydraulic behaviour is opposite, so they must get separate ground truth.
    open_mask = (mask & (fill == 0)).astype(np.uint8)
    filled_mask = (mask & (fill > 0)).astype(np.uint8)
    fill_frac = np.where(mask > 0, np.where(fill > 0, 1.0, 0.0), 0.0).astype(np.float32)
    # The 2D expression of generation cross-cutting: small gaps left where older fractures are offset by newer ones, brought directly by the 3D volume

    # Linear attenuation coefficient field (reconstruction-domain CT; larger mu is brighter)
    mu = np.full((H, W), phy.MINERAL_MU["matrix"], np.float64)
    mu += vsc.INTENSITY["matrix_perlin_amp"] / 255.0 * _perlin2((H, W), rng) * 2.0
    mu += ndi.gaussian_filter(rng.normal(0, 0.012, (H, W)), 1.2)
    mu[ves] = phy.MINERAL_MU["vesicle"]
    mu[amyg] = phy.MINERAL_MU["calcite"]
    mu[pheno] = phy.MINERAL_MU["pyroxene"] if rng.random() < 0.6 else phy.MINERAL_MU["magnetite"]
    mu[fr & (fill == 0)] = phy.MINERAL_MU["open"]
    for i, name in enumerate(phy.FILL_MINERALS, start=1):
        mu[fr & (fill == i)] = phy.MINERAL_MU[name]

    # Beer-Lambert projection -> Poisson count noise -> -log reconstruction; the physical chain is closed
    trans = phy.beer_lambert(mu, I0=255.0,
                             beam_hardening=float(rng.uniform(0.03, 0.10)), path=1.0)
    trans = phy.poisson_noise(trans, rng, photons=float(rng.uniform(600, 1400)))
    recon = -np.log(np.clip(trans / 255.0, 1e-4, 1.0))
    recon = recon * (255.0 / max(np.percentile(recon, 99.5), 1e-6))

    # Ring artifacts + PSF
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.sqrt((xx - W / 2) ** 2 + (yy - H / 2) ** 2)
    recon += float(rng.uniform(0.5, 3.0)) * np.sin(2 * np.pi * rr / rng.uniform(9, 22))
    recon = cv2.GaussianBlur(recon.astype(np.float32), (0, 0), float(rng.uniform(0.4, 1.1)))
    lo, hi = np.percentile(recon, [0.5, 99.5])
    base = np.clip((recon - lo) / max(hi - lo, 1e-6) * 255.0, 0, 255).astype(np.uint8)
    gray = vsc.match_gray_to_real(base, cdf, strength=hist_strength)

    # Amygdale dark rim: density transition at the edge of mineral filling, the main source of rounded false positives
    rim = ndi.binary_dilation(amyg, iterations=1) & ~amyg & ves
    gray[rim] = np.clip(gray[rim].astype(np.int16) - 25, 0, 255).astype(np.uint8)

    aperture = np.where(mask > 0, np.maximum(ap, 0.8), 0.0).astype(np.float32)
    return gray, mask, aperture, mu.astype(np.float32), open_mask, filled_mask, fill_frac


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------
def make_slices(seed, cdf, n_slices=None, max_tries=3, size=None, depth=None,
                fg_profile=None, sparse_sigma=None, hist_strength=None):
    """Export several consecutive slices from one 3D volume and pass each through the physics gate.

    Adjacent slices of the same volume share the same set of fracture planes, so labels
    are continuous along depth -- a property the 2D generator cannot provide and the
    permeability line of work requires.
    """
    n_slices = SLICES_PER_VOLUME if n_slices is None else int(n_slices)
    size = SIZE if size is None else int(size)
    depth = DEPTH if depth is None else int(depth)
    hist_strength = HIST_STRENGTH if hist_strength is None else float(hist_strength)
    for t in range(max_tries):
        s = seed + t * 100003
        vol, vmeta = make_volume(s, size, depth)
        rng = np.random.default_rng(s + 7777)
        zs = np.linspace(int(depth * 0.15), int(depth * 0.85), n_slices).astype(int)
        sigma = 24.0 if fg_profile == "real_cluster" else (
            float(sparse_sigma) if sparse_sigma else 2.2)
        out = []
        for z in zs:
            target_fg = None
            if fg_profile in ("real", "real_cluster"):
                target_fg = float(np.quantile(REAL_FG_QUANTILES, float(rng.uniform())))
                target_fg = float(np.clip(target_fg, 0.0, TARGET_FG[1]))
            gray, mask, aperture, mu, open_mask, filled_mask, fill_frac = render_slice(
                vol, int(z), rng, cdf,
                hist_strength=hist_strength,
                target_fg=target_fg,
                sparse_sigma=sigma)
            # Nearly half of the real-domain blocks contain no spanning fracture at all, so the percolation condition is no longer forced on low-density samples;
            # the original setting (target_fg=None) is completely unchanged, guaranteeing that earlier datasets remain reproducible.
            req_span = (target_fg is None) or (target_fg >= 0.010)
            fg_lo = 0.0002 if target_fg is not None else TARGET_FG[0]
            ok, rep = phy.physical_gate(mask, aperture, gray,
                                        fg_range=(fg_lo, TARGET_FG[1]),
                                        require_spanning=req_span)
            if not ok:
                continue
            extra = {"volume_seed": int(s), "seed": int(seed), "retry": t, "slice_z": int(z),
                     "fg_profile": fg_profile,
                     "sparse_sigma": (round(float(sigma), 2) if target_fg is not None else None),
                     "target_fg": (round(target_fg, 6) if target_fg is not None else None),
                     "require_spanning": bool(req_span),
                     "polarity_filled_frac": round(float((mu[mask > 0] > 1.2).mean()), 5),
                     "volume": {k: v for k, v in vmeta.items() if k != "generations"},
                     "generation_params": {k: v["params"] for k, v in vmeta["generations"].items()},
                     "physics": rep}
            rec = vsc.summarize(gray, mask, extra)
            out.append((gray, mask, aperture, mu, open_mask, filled_mask, fill_frac, rec))
        if out:
            return out
    return []


def save_preview(items, path):
    from PIL import ImageDraw
    n = min(6, len(items))
    thumb = 220
    canvas = Image.new("RGB", (thumb * 4, thumb * n), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for i, (g, m, ap, mu, open_mask, filled_mask, fill_frac, rec) in enumerate(items[:n]):
        im = Image.fromarray(g).convert("RGB").resize((thumb, thumb))
        mk = Image.fromarray((m * 255).astype(np.uint8)).convert("RGB").resize((thumb, thumb))
        ov = np.dstack([g, g, g]).copy()
        ov[m > 0] = [255, 40, 40]
        ovi = Image.fromarray(ov).resize((thumb, thumb))
        a = np.clip(ap / max(ap.max(), 1e-6) * 255, 0, 255).astype(np.uint8)
        api = Image.fromarray(a).convert("RGB").resize((thumb, thumb))
        for j, pic in enumerate((im, mk, ovi, api)):
            canvas.paste(pic, (j * thumb, i * thumb))
        d.text((4, i * thumb + 4),
               "fg %.3f K %.2f k %.1f mu %.0f" %
               (rec["fg_ratio"], rec["physics"]["K_mean"],
                rec["orientation"]["kappa"], rec["orientation"]["mu_deg"]),
               fill=(255, 255, 0))
    canvas.save(path)


VERSION = "1.0.0"

# ---------------------------------------------------------------------------
# Configuration: built-in defaults -> JSON overrides -> command-line overrides
# ---------------------------------------------------------------------------
def default_config():
    """All tunable parameters used for the paper's production synthetic dataset, as the single source of truth."""
    return copy.deepcopy({
        "size": SIZE,
        "depth": DEPTH,
        "slices_per_volume": SLICES_PER_VOLUME,
        "seed_offset_train": SEED_OFFSET_TRAIN,
        "seed_offset_val": SEED_OFFSET_VAL,
        "hist_strength": HIST_STRENGTH,
        "fg_profile": "flat",
        "sparse_sigma": None,
        "target_fg_range": list(TARGET_FG),
        "real_fg_quantiles": REAL_FG_QUANTILES.tolist(),
        "generations": vsc.GENERATIONS,
        "intensity": vsc.INTENSITY,
        "mineral_mu": phy.MINERAL_MU,
    })


# Command-line argument -> configuration key (a value of None means "not specified; use the configuration file / default")
_CLI_TO_CFG = (
    ("size", "size"), ("depth", "depth"),
    ("slices_per_volume", "slices_per_volume"),
    ("seed_offset", "seed_offset_train"),
    ("hist_strength", "hist_strength"),
    ("fg_profile", "fg_profile"),
    ("sparse_sigma", "sparse_sigma"),
)


def resolve_config(opts):
    """Resolve the final configuration from the config file and the command line, with bounds validation."""
    cfg = default_config()
    path = getattr(opts, "config", None)
    if path:
        with open(path, encoding="utf-8") as f:
            user = json.load(f)
        unknown = sorted(set(user) - set(cfg))
        if unknown:
            raise KeyError("Configuration file contains unknown keys: %s" % unknown)
        cfg.update(user)
    for attr, key in _CLI_TO_CFG:
        v = getattr(opts, attr, None)
        if v is not None:
            cfg[key] = v
    if int(cfg["size"]) < 64 or int(cfg["depth"]) < 2:
        raise ValueError("size must be >= 64 and depth must be >= 2")
    if int(cfg["slices_per_volume"]) < 1:
        raise ValueError("slices_per_volume must be >= 1")
    if not 0.0 <= float(cfg["hist_strength"]) <= 1.0:
        raise ValueError("hist_strength must lie in [0, 1]")
    if cfg["fg_profile"] not in ("flat", "real", "real_cluster"):
        raise ValueError("fg_profile must be one of flat / real / real_cluster")
    if cfg["sparse_sigma"] is not None and float(cfg["sparse_sigma"]) <= 0:
        raise ValueError("sparse_sigma must be positive")
    if len(cfg["target_fg_range"]) != 2:
        raise ValueError("target_fg_range must be [lo, hi]")
    if len(cfg["real_fg_quantiles"]) < 2:
        raise ValueError("real_fg_quantiles must contain at least two quantiles")
    for key in ("matrix", "open", "calcite", "quartz", "chlorite"):
        if key not in cfg["mineral_mu"]:
            raise ValueError("mineral_mu is missing %s" % key)
    return cfg


def apply_config(cfg):
    """Write a resolved configuration back to the module-level constants (generator functions read the module-level values)."""
    global SIZE, DEPTH, SLICES_PER_VOLUME, HIST_STRENGTH, TARGET_FG
    global REAL_FG_QUANTILES, SEED_OFFSET_TRAIN, SEED_OFFSET_VAL
    SIZE = int(cfg["size"])
    DEPTH = int(cfg["depth"])
    SLICES_PER_VOLUME = int(cfg["slices_per_volume"])
    HIST_STRENGTH = float(cfg["hist_strength"])
    TARGET_FG = tuple(float(x) for x in cfg["target_fg_range"])
    REAL_FG_QUANTILES = np.asarray(cfg["real_fg_quantiles"], np.float64)
    SEED_OFFSET_TRAIN = int(cfg["seed_offset_train"])
    SEED_OFFSET_VAL = int(cfg["seed_offset_val"])
    vsc.GENERATIONS = cfg["generations"]
    vsc.INTENSITY = cfg["intensity"]
    phy.MINERAL_MU = cfg["mineral_mu"]


def add_arguments(ap, include_common=True):
    """Register arguments on an argparse parser; generate.py reuses the same definitions to avoid drift."""
    if include_common:
        ap.add_argument("--n-train", type=int, default=240,
                        help="number of training slices (240 for the paper dataset)")
        ap.add_argument("--n-val", type=int, default=60,
                        help="number of validation slices (60 for the paper dataset); 0 means none")
        ap.add_argument("--out", default=os.path.join("data", "synthetic_volc"),
                        help="output root directory")
    ap.add_argument("--config", default=None,
                    help="JSON configuration overriding the built-in defaults (see configs/fused_default.json)")
    ap.add_argument("--cdf", default=None,
                    help="real-domain gray-level CDF JSON; defaults to configs/gray_cdf_w21.json")
    ap.add_argument("--size", type=int, default=None, help="slice side length, default 256")
    ap.add_argument("--depth", type=int, default=None, help="3D volume depth, default 40")
    ap.add_argument("--slices-per-volume", type=int, default=None,
                    help="number of cross-sections taken per 3D volume, default 5")
    ap.add_argument("--seed-offset", type=int, default=None,
                    help="starting volume seed of the training set, default 0; changing it changes the dataset")
    ap.add_argument("--hist-strength", type=float, default=None,
                    help="gray-level histogram matching strength, default 0.85")
    ap.add_argument("--fg-profile", default=None,
                    choices=["flat", "real", "real_cluster"],
                    help="real=dilute according to the real block-level foreground ratio; real_cluster=preserve local clustering")
    ap.add_argument("--sparse-sigma", type=float, default=None,
                    help="scale of the low-frequency enrichment field, default 2.2 for real and 24 for real_cluster")
    ap.add_argument("--no-preview", action="store_true", help="do not generate preview.png")
    ap.add_argument("--print-config", action="store_true",
                    help="only print the resolved full configuration and exit")
    return ap


def run(opts):
    """Generate one synthetic dataset; returns the list of written records."""
    cfg = resolve_config(opts)
    if getattr(opts, "print_config", False):
        print(json.dumps(cfg, ensure_ascii=False, indent=2))
        return []
    apply_config(cfg)
    cdf = vsc.load_cdf(getattr(opts, "cdf", None))
    print("[fused] gray CDF loaded (median=%d)" % int(np.searchsorted(cdf, 0.5)),
          flush=True)
    out = opts.out
    os.makedirs(out, exist_ok=True)
    records, preview, t0 = [], [], time.time()
    splits = (("train", int(opts.n_train), SEED_OFFSET_TRAIN),
              ("val", int(opts.n_val), SEED_OFFSET_VAL))
    for split, n, off in splits:
        if n <= 0:
            continue
        for sub in ("images", "masks", "adm", "masks_open", "masks_filled", "fill"):
            os.makedirs(os.path.join(out, split, sub), exist_ok=True)
        i, vi = 0, 0
        while i < n:
            samples = make_slices(
                off + vi, cdf, n_slices=SLICES_PER_VOLUME,
                size=SIZE, depth=DEPTH,
                fg_profile=(None if cfg["fg_profile"] == "flat" else cfg["fg_profile"]),
                sparse_sigma=cfg["sparse_sigma"],
                hist_strength=HIST_STRENGTH)
            vi += 1
            for g, m, aperture, mu, open_mask, filled_mask, fill_frac, rec in samples:
                if i >= n:
                    break
                name = "%05d.png" % i
                Image.fromarray(g).save(os.path.join(out, split, "images", name))
                Image.fromarray((m * 255).astype(np.uint8)).save(
                    os.path.join(out, split, "masks", name))
                Image.fromarray((open_mask * 255).astype(np.uint8)).save(
                    os.path.join(out, split, "masks_open", name))
                Image.fromarray((filled_mask * 255).astype(np.uint8)).save(
                    os.path.join(out, split, "masks_filled", name))
                np.save(os.path.join(out, split, "adm", "%05d.npy" % i), aperture)
                np.save(os.path.join(out, split, "fill", "%05d.npy" % i), fill_frac)
                rec["split"] = split
                rec["file"] = name
                records.append(rec)
                if len(preview) < 6 and split == "train":
                    preview.append((g, m, aperture, mu, open_mask,
                                    filled_mask, fill_frac, rec))
                i += 1
            if (i // 50) > ((i - len(samples)) // 50) and i:
                print("[fused] %s %d/%d  %.1fs" % (split, i, n, time.time() - t0),
                      flush=True)
            if vi > n * 3:
                print("[fused] WARNING: too many volumes, stop early", flush=True)
                break
        print("[fused]", split, "kept",
              sum(1 for r in records if r["split"] == split), flush=True)

    params = {
        "name": "GeoSyn-Volc Fused", "generator_version": VERSION,
        "note": "3D Fisher fracture planes + 2D von Mises/GRF refinement + physics gate",
        "config": cfg,
        "cli": {"n_train": int(opts.n_train), "n_val": int(opts.n_val),
                "out": out, "cdf": getattr(opts, "cdf", None) or vsc.DEFAULT_CDF,
                "config_file": getattr(opts, "config", None)},
    }
    with open(os.path.join(out, "params.json"), "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"n": len(records), "generator_version": VERSION,
                   "records": records}, f, ensure_ascii=False)
    if preview and not getattr(opts, "no_preview", False):
        save_preview(preview, os.path.join(out, "preview.png"))
    print("[done] n=%d -> %s (%.1fs)" % (len(records), out, time.time() - t0),
          flush=True)
    return records


def main(argv=None):
    ap_ = argparse.ArgumentParser(description="GeoSyn-Volc Fused 3D+2D synthetic data generator")
    add_arguments(ap_)
    return run(ap_.parse_args(argv))


if __name__ == "__main__":
    main()
