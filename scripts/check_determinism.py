# -*- coding: utf-8 -*-
"""Byte-level consistency check of two generations with the same seed.

    python scripts/check_determinism.py --n 2

Two levels of checks:
  1. make_volume / render_slice return element-wise identical arrays for the same seed;
  2. generating the same configuration twice into two datasets and comparing SHA-256
     file by file (params.json is excluded because the output path differs, and
     preview.png is disabled with --no-preview).
"""
import os
import sys
import shutil
import hashlib
import tempfile
import argparse
from types import SimpleNamespace

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from geosyn import fused, core  # noqa: E402


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_map(root, skip=("params.json", "preview.png")):
    out = {}
    for dp, _, fns in os.walk(root):
        for fn in fns:
            rel = os.path.relpath(os.path.join(dp, fn), root).replace("\\", "/")
            if rel in skip:
                continue
            out[rel] = sha(os.path.join(dp, fn))
    return out


def opts_for(out, n):
    return SimpleNamespace(
        n_train=n, n_val=0, out=out,
        config=None, cdf=None, size=None, depth=None,
        slices_per_volume=None, seed_offset=None, hist_strength=None,
        fg_profile=None, sparse_sigma=None,
        no_preview=True, print_config=False,
    )


def array_check():
    """Compare the 3D volume and a single rendered slice directly, without writing to disk."""
    vol_a, meta_a = fused.make_volume(12345)
    vol_b, meta_b = fused.make_volume(12345)
    errs = []
    for k in vol_a:
        if not np.array_equal(vol_a[k], vol_b[k]):
            errs.append("make_volume: %s differs" % k)
    if meta_a != meta_b:
        errs.append("make_volume: geology meta differs")
    cdf = core.load_cdf()
    ra = fused.render_slice(vol_a, 20, np.random.default_rng(999), cdf)
    rb = fused.render_slice(vol_b, 20, np.random.default_rng(999), cdf)
    for i, (x, y) in enumerate(zip(ra, rb)):
        if isinstance(x, np.ndarray) and not np.array_equal(x, y):
            errs.append("render_slice: returned array %d differs" % i)
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser(description="Check determinism of the 3D+2D generator")
    ap.add_argument("--n", type=int, default=2, help="number of slices to generate each time")
    a = ap.parse_args(argv)
    errs = array_check()
    print("[det] array check:", "OK" if not errs else errs)
    tmp = tempfile.mkdtemp(prefix="geosyn_det_")
    try:
        d1, d2 = os.path.join(tmp, "a"), os.path.join(tmp, "b")
        fused.run(opts_for(d1, a.n))
        fused.run(opts_for(d2, a.n))
        m1, m2 = file_map(d1), file_map(d2)
        if set(m1) != set(m2):
            errs.append("the two generations produced different file sets: only in A %s / only in B %s" %
                        (sorted(set(m1) - set(m2))[:3], sorted(set(m2) - set(m1))[:3]))
        for k in sorted(set(m1) & set(m2)):
            if m1[k] != m2[k]:
                errs.append("file bytes differ: %s" % k)
        print("[det] dataset check: %d files compared, %d mismatches" %
              (len(m1), len([e for e in errs if e.startswith("file bytes")])))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("[det] verdict:", "DETERMINISTIC" if not errs else "FAILED")
    for e in errs[:20]:
        print("   -", e)
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())
