# -*- coding: utf-8 -*-
"""legacy2d.py -- legacy 2D GeoSyn-2D baseline generator (used only for comparison and reproducing earlier experiments).

Key differences from the 3D+2D fused version (geosyn/fused.py): a single von Mises
orientation field, a single dark polarity, no 3D plane volume or inter-slice
connectivity, no physics gate, and no aperture/filling channels. Labels are given
directly by the construction process (not pseudo-labels) and are used only for
pretraining, never for evaluation.

Run (from the repository root):
  python -m geosyn.generate legacy --n-train 240 --n-val 60 --out data/synthetic_2d
"""
import os, json, math
import numpy as np
import cv2
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join("data", "synthetic_2d")
SIZE = 256
N_TRAIN, N_VAL = 2400, 300

PARAMS = {
    "size": SIZE, "n_train": N_TRAIN, "n_val": N_VAL,
    "fracture": {"orientation": "von Mises (2D Fisher analogue)", "mu_deg_range": [0, 180],
                 "kappa_range": [1.5, 12.0], "n_main_range": [1, 3], "n_branch_range": [3, 9],
                 "n_micro_range": [6, 25], "aperture_px_lognormal": [0.30, 0.35],
                 "roughness_grf_corr_len_px": [12, 40], "edge_attenuation": True},
    "pores": {"vesicle_n_range": [20, 90], "vesicle_radius_px": [2, 13],
              "layered_gaussian_sigma": [0.12, 0.30], "directional_growth": True},
    "matrix": {"perlin_octaves": 4, "mineral_bright_fraction": [0.01, 0.05],
               "mineral_dark_fraction": [0.01, 0.05]},
    "ct_degradation": {"gaussian_blur_sigma": [0.4, 1.2], "gaussian_noise_sigma": [2, 9],
                       "salt_pepper_p": [0.0005, 0.004], "ring_artifact_amplitude": [0.5, 3.0],
                       "gray_clip_percentiles": [1.0, 99.0]},
    "intensity": {"matrix": 165, "pore": 45, "fracture": 55, "bright_mineral": 225, "dark_mineral": 95}
}


def von_mises(mu, kappa, rng, n=1):
    # Best-Fisher / von Mises sampling (2D orientation angle, period pi)
    out = np.empty(n)
    for i in range(n):
        # Rejection sampling: stable and requires no special functions
        for _ in range(200):
            x = rng.uniform(-np.pi, np.pi)
            if rng.random() < np.exp(kappa * (np.cos(2 * (x - mu)) - 1)):
                out[i] = x
                break
        else:
            out[i] = mu
    return out


def grf(shape, corr, rng):
    # Gaussian random field: white noise low-pass filtered with a Gaussian (equivalent to the spectral method)
    h, w = shape
    n = rng.normal(size=(h, w)).astype(np.float32)
    k = max(3, int(corr * 2) | 1)
    f = cv2.GaussianBlur(n, (k, k), corr / 2.0)
    s = f.std()
    return (f - f.mean()) / (s + 1e-6)


def perlin(shape, rng, octaves=4):
    h, w = shape
    out = np.zeros((h, w), np.float32)
    amp, cell = 1.0, 8
    for _ in range(octaves):
        gh, gw = max(2, h // cell), max(2, w // cell)
        g = rng.normal(size=(gh, gw)).astype(np.float32)
        out += amp * cv2.resize(g, (w, h), interpolation=cv2.INTER_CUBIC)
        amp *= 0.5; cell *= 2
    return (out - out.mean()) / (out.std() + 1e-6)


def draw_fracture(mask, rng, theta, length, app, corr):
    h, w = mask.shape
    dx, dy = np.cos(theta), np.sin(theta)
    # Start point: random within the image, direction along the dominant orientation
    cx, cy = rng.uniform(-0.1 * w, 1.1 * w), rng.uniform(-0.1 * h, 1.1 * h)
    n = max(8, int(length / 3))
    t = np.linspace(-0.5, 0.5, n) * length
    rough = grf((n, 1), max(1.0, corr / n), rng)[:, 0] * app * 1.6
    # Edge attenuation: roughness vanishes at the endpoints (fracture pinch-out)
    rough *= np.hanning(n) ** 0.4
    nx, ny = -dy, dx
    xs = cx + t * dx + rough * nx
    ys = cy + t * dy + rough * ny
    pts = np.stack([xs, ys], 1).astype(np.float32)
    a = max(1, int(round(app)))
    cv2.polylines(mask, [np.round(pts).astype(np.int32)], False, 1, thickness=a, lineType=cv2.LINE_AA)
    # Pinch-out: local thinning at the endpoints
    return mask


def make_one(seed):
    rng = np.random.default_rng(seed)
    H = W = SIZE
    P = PARAMS
    mu = np.deg2rad(rng.uniform(*P["fracture"]["mu_deg_range"]) / 2.0)
    kappa = rng.uniform(*P["fracture"]["kappa_range"])
    corr = rng.uniform(*P["fracture"]["roughness_grf_corr_len_px"])

    frac = np.zeros((H, W), np.uint8)
    pore = np.zeros((H, W), np.uint8)
    # Section 3.2, hierarchical fractures: main (spanning) -> branch -> micro
    groups = [("main", P["fracture"]["n_main_range"], (160, 330), (2.0, 5.5), 0.0),
              ("branch", P["fracture"]["n_branch_range"], (45, 150), (1.3, 3.2), 0.20),
              ("micro", P["fracture"]["n_micro_range"], (12, 55), (0.8, 2.0), 0.55)]
    for _, nr, lr, ar, spread in groups:
        cnt = int(rng.integers(nr[0], nr[1] + 1))
        for _ in range(cnt):
            th = von_mises(mu + rng.normal(0, spread), kappa, rng)[0]
            L = float(rng.uniform(*lr))
            ap = float(np.exp(rng.normal(*P["fracture"]["aperture_px_lognormal"])))
            ap = float(np.clip(ap, ar[0], ar[1]))
            draw_fracture(frac, rng, th, L, ap, corr)
    # Morphological closing fills holes inside fractures to obtain the binary ground truth
    frac = cv2.morphologyEx(frac, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    frac = (frac > 0).astype(np.uint8)

    # Section 3.4, pores/vesicles: layered Gaussian probability + directional growth (lava-flow direction) + polydisperse disks
    sigma = rng.uniform(*P["pores"]["layered_gaussian_sigma"])
    zz = np.linspace(0, 1, H)[:, None]
    pz = np.exp(-0.5 * ((zz - rng.uniform(0.25, 0.75)) / sigma) ** 2)
    nv = int(rng.integers(*P["pores"]["vesicle_n_range"]))
    for _ in range(nv):
        y = int(np.clip(rng.choice(H, p=pz[:, 0] / pz.sum()), 0, H - 1))
        x = int(rng.integers(0, W))
        rv = float(rng.uniform(*P["pores"]["vesicle_radius_px"]))
        ax, ay = rv * rng.uniform(1.0, 2.1), rv * rng.uniform(0.6, 1.2)
        ang = float(np.rad2deg(mu + rng.normal(0, 0.25)))
        cv2.ellipse(pore, (x, y), (max(1, int(ax)), max(1, int(ay))), ang, 0, 360, 1, -1, lineType=cv2.LINE_AA)
    for _ in range(int(rng.integers(10, 45))):
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        cv2.circle(pore, (x, y), int(rng.integers(1, 4)), 1, -1, lineType=cv2.LINE_AA)
    pore = (pore > 0).astype(np.uint8)
    # Pores and fractures may intersect geometrically, but labels contain only fractures (pores are low-gray-level confusers)
    frac_only = (frac & (1 - pore)).astype(np.uint8)

    # Section 3.3, matrix and mineral texture
    fab = perlin((H, W), rng, P["matrix"]["perlin_octaves"])
    g = grf((H, W), corr * 1.5, rng)
    I = np.full((H, W), P["intensity"]["matrix"], np.float32) + 12 * fab + 7 * g
    bright = np.zeros((H, W), np.uint8); dark = np.zeros((H, W), np.uint8)
    for M, frac_range, val in [(bright, P["matrix"]["mineral_bright_fraction"], P["intensity"]["bright_mineral"]),
                              (dark, P["matrix"]["mineral_dark_fraction"], P["intensity"]["dark_mineral"])]:
        n = int(rng.integers(6, 30))
        for _ in range(n):
            x, y, r = int(rng.integers(0, W)), int(rng.integers(0, H)), int(rng.integers(1, 5))
            cv2.circle(M, (x, y), r, 1, -1)
        M = cv2.GaussianBlur(M.astype(np.float32), (0, 0), 1.2)
        I += (val - P["intensity"]["matrix"]) * np.clip(M, 0, 1)
    I[pore > 0] = P["intensity"]["pore"] + rng.normal(0, 4, size=(H, W))[pore > 0]
    I[frac > 0] = P["intensity"]["fracture"] + rng.normal(0, 4, size=(H, W))[frac > 0]

    # Section 3.5, CT-like degradation: PSF blur -> Gaussian noise -> salt-and-pepper -> ring artifacts
    C = P["ct_degradation"]
    sig = float(rng.uniform(*C["gaussian_blur_sigma"]))
    I = cv2.GaussianBlur(I, (0, 0), sig)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr = np.sqrt((xx - W / 2) ** 2 + (yy - H / 2) ** 2)
    amp = float(rng.uniform(*C["ring_artifact_amplitude"]))
    I += amp * np.sin(2 * np.pi * rr / rng.uniform(9, 22))
    I += rng.normal(0, float(rng.uniform(*C["gaussian_noise_sigma"])), (H, W))
    sp = float(rng.uniform(*C["salt_pepper_p"]))
    spm = rng.random((H, W))
    I[spm < sp / 2] = 255; I[spm > 1 - sp / 2] = 0
    lo, hi = np.percentile(I, C["gray_clip_percentiles"])
    I = np.clip((I - lo) / (hi - lo) * 255, 0, 255).astype(np.uint8)
    return I, frac_only, {"seed": seed, "mu_deg": round(float(np.rad2deg(mu) * 2), 2),
                          "kappa": round(float(kappa), 3), "corr_len_px": round(float(corr), 2)}


def main_legacy(n_train=N_TRAIN, n_val=N_VAL, out=OUT):
    """Original GeoSyn-2D, kept for reproduction and comparison; the algorithm itself is unchanged."""
    meta = []
    for sp, n, off in [("train", n_train, 0), ("val", n_val, 100000)]:
        if n <= 0:
            continue
        di = os.path.join(out, sp, "images"); dm = os.path.join(out, sp, "masks")
        os.makedirs(di, exist_ok=True); os.makedirs(dm, exist_ok=True)
        for i in range(n):
            I, M, m = make_one(off + i)
            Image.fromarray(I).save(os.path.join(di, "%05d.png" % i))
            Image.fromarray((M * 255).astype(np.uint8)).save(os.path.join(dm, "%05d.png" % i))
            m["split"] = sp; m["file"] = "%05d.png" % i
            m["fg_ratio"] = round(float(M.mean()), 6)
            meta.append(m)
        print("[synthetic/legacy]", sp, n, "done")
    os.makedirs(out, exist_ok=True)
    mean_fg = round(float(np.mean([m["fg_ratio"] for m in meta])), 6) if meta else 0.0
    with open(os.path.join(out, "params.json"), "w", encoding="utf-8") as f:
        json.dump(PARAMS, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "metadata.json"), "w", encoding="utf-8") as f:
        json.dump({"n": len(meta), "mean_fg_ratio": mean_fg,
                   "records": meta}, f, ensure_ascii=False)
    print("DONE legacy synthetic, mean fg =", mean_fg)


def add_arguments(ap):
    """The 2D baseline uses only the three common arguments and has no extra configuration options."""
    return ap


def run(opts):
    """Generate the 2D baseline dataset according to the command-line arguments."""
    return main_legacy(int(opts.n_train), int(opts.n_val), opts.out)


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="GeoSyn-2D legacy 2D baseline generator")
    ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-val", type=int, default=300)
    ap.add_argument("--out", default=OUT)
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    main()
