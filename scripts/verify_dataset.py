# -*- coding: utf-8 -*-
"""Check that a dataset produced by ``geosyn.generate fused`` is self-consistent.

    python scripts/verify_dataset.py --root data/synthetic_volc --strict

Checks: all six channel directories are present with equal file counts, images and
labels have the same size, labels are binary, open|filled == mask, the shapes of the
aperture/filling maps are correct, the physics report exists and is accepted, the
foreground ratio and equivalent admittance are finite, and metadata corresponds
one-to-one with the files on disk.
"""
import os
import sys
import json
import argparse

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

CHANNELS = ("images", "masks", "masks_open", "masks_filled", "adm", "fill")
SPLITS = ("train", "val")


def check_one(root, split, errors, minimal=False):
    base = os.path.join(root, split)
    if not os.path.isdir(base):
        return 0
    need = ("images", "masks") if minimal else CHANNELS
    present = {}
    for sub in need:
        d = os.path.join(base, sub)
        if not os.path.isdir(d):
            errors.append("%s/%s directory is missing" % (split, sub))
            present[sub] = []
            continue
        ext = ".npy" if sub in ("adm", "fill") else ".png"
        present[sub] = sorted(f for f in os.listdir(d) if f.endswith(ext))
    counts = {k: len(v) for k, v in present.items()}
    if len(set(counts.values())) > 1:
        errors.append("%s: channel file counts differ: %s" % (split, counts))
    n = min(counts.values()) if counts else 0
    for i in range(n):
        stem = "%05d" % i
        try:
            g = np.asarray(Image.open(os.path.join(base, "images", stem + ".png")).convert("L"))
            m = np.asarray(Image.open(os.path.join(base, "masks", stem + ".png")).convert("L")) > 127
        except Exception as e:
            errors.append("%s/%s failed to read image or mask: %s" % (split, stem, e))
            continue
        if g.shape != m.shape:
            errors.append("%s/%s image and mask sizes differ" % (split, stem))
        vals = np.unique(np.asarray(Image.open(
            os.path.join(base, "masks", stem + ".png")).convert("L")))
        if not set(vals.tolist()).issubset({0, 255}):
            errors.append("%s/%s mask is not binary 0/255: %s" % (split, stem, vals[:6]))
        if not minimal:
            o = np.asarray(Image.open(os.path.join(
                base, "masks_open", stem + ".png")).convert("L")) > 127
            f = np.asarray(Image.open(os.path.join(
                base, "masks_filled", stem + ".png")).convert("L")) > 127
            if not np.array_equal(m, o | f):
                errors.append("%s/%s open|filled does not equal mask" % (split, stem))
            if np.any(o & f):
                errors.append("%s/%s open and filled overlap" % (split, stem))
            ap = np.load(os.path.join(base, "adm", stem + ".npy"))
            fl = np.load(os.path.join(base, "fill", stem + ".npy"))
            if ap.shape != m.shape or fl.shape != m.shape:
                errors.append("%s/%s physics channel shapes differ" % (split, stem))
            elif np.any(ap[~m] != 0):
                errors.append("%s/%s non-zero aperture in the matrix" % (split, stem))
    return n


def main(argv=None):
    ap = argparse.ArgumentParser(description="Validate a GeoSyn-Volc synthetic dataset")
    ap.add_argument("--root", required=True, help="dataset root directory")
    ap.add_argument("--strict", action="store_true", help="exit with a non-zero code if problems are found")
    ap.add_argument("--minimal", action="store_true",
                    help="only require the images/masks channels (for the legacy 2D baseline)")
    ap.add_argument("--json", default=None, help="write the report as JSON")
    a = ap.parse_args(argv)
    root = a.root
    errors = []
    if not os.path.isdir(root):
        errors.append("dataset root directory does not exist: %s" % root)
    counts = {s: check_one(root, s, errors, a.minimal) for s in SPLITS}
    params, meta = {}, {}
    for name, holder in (("params.json", params), ("metadata.json", meta)):
        p = os.path.join(root, name)
        if not os.path.isfile(p):
            errors.append("missing %s" % name)
            continue
        holder.update(json.load(open(p, encoding="utf-8")))
    records = meta.get("records", [])
    if records and meta.get("n") != len(records):
        errors.append("metadata.n does not match the number of records: %s vs %s" % (meta.get("n"), len(records)))
    total = sum(counts.values())
    if records and len(records) != total:
        errors.append("metadata record count does not match slices on disk: %s vs %s" % (len(records), total))
    bad_phys, bad_fg = [], []
    for r in records:
        if not a.minimal:               # the legacy 2D baseline has no physics-gate report
            ph = r.get("physics")
            if not isinstance(ph, dict) or ph.get("accepted") is not True:
                bad_phys.append(r.get("file"))
                continue
            k = ph.get("K_mean")
            if not isinstance(k, (int, float)) or not np.isfinite(k) or k <= 0:
                bad_phys.append(r.get("file"))
        fg = r.get("fg_ratio")
        if not isinstance(fg, (int, float)) or not np.isfinite(fg) or fg < 0 or fg > 0.5:
            bad_fg.append(r.get("file"))
    if bad_phys:
        errors.append("records with a missing/invalid physics report or invalid K: %s" % bad_phys[:5])
    if bad_fg:
        errors.append("records with an invalid foreground ratio: %s" % bad_fg[:5])
    fg_all = [r["fg_ratio"] for r in records if isinstance(r.get("fg_ratio"), (int, float))]
    k_all = [r["physics"]["K_mean"] for r in records
             if isinstance(r.get("physics"), dict) and isinstance(r["physics"].get("K_mean"), (int, float))]
    report = {
        "root": os.path.abspath(root),
        "splits": counts, "n_slices": total, "n_records": len(records),
        "fg_ratio_min_max": [min(fg_all), max(fg_all)] if fg_all else None,
        "K_mean_min_max": [min(k_all), max(k_all)] if k_all else None,
        "generator_version": meta.get("generator_version") or params.get("generator_version"),
        "n_errors": len(errors), "errors": errors,
    }
    print("[verify] root=%s" % report["root"])
    print("[verify] splits=%s  n_slices=%d  n_records=%d" % (counts, total, len(records)))
    if fg_all:
        print("[verify] fg_ratio %.6f .. %.6f" % (min(fg_all), max(fg_all)))
    if k_all:
        print("[verify] K_mean   %.4f .. %.4f" % (min(k_all), max(k_all)))
    print("[verify] errors=%d" % len(errors))
    for e in errors[:20]:
        print("   -", e)
    if a.json:
        with open(a.json, "w", encoding="utf-8") as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
    if errors and a.strict:
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
