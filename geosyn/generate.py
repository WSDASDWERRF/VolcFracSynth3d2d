# -*- coding: utf-8 -*-
"""generate.py -- unified command-line entry point.

    python -m geosyn.generate fused  --n-train 240 --n-val 60 --out data/synthetic_volc
    python -m geosyn.generate legacy --n-train 240 --n-val 60 --out data/synthetic_2d
    python -m geosyn.generate fused --print-config     # export the editable default configuration

After installation, the equivalent ``geosyn-volc`` command is also available
(see pyproject.toml).
"""
import argparse

from . import fused, legacy2d


def build_parser():
    ap = argparse.ArgumentParser(
        prog="geosyn-volc",
        description="GeoSyn-Volc: physics-gated 3D+2D synthetic data generator for volcanic-rock micro-CT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=("Examples:\n"
                "  python -m geosyn.generate fused --n-train 10 --n-val 0 --out data/smoke\n"
                "  python -m geosyn.generate fused --config configs/fused_default.json "
                "--n-train 240 --n-val 60 --out data/synthetic_volc\n"))
    ap.add_argument("profile", nargs="?", choices=["fused", "legacy"],
                    default="fused",
                    help="fused=3D+2D production pipeline (default); legacy=legacy 2D baseline")
    ap.add_argument("--n-train", type=int, default=240,
                    help="number of training slices (240 in the paper dataset)")
    ap.add_argument("--n-val", type=int, default=60,
                    help="number of validation slices (60 in the paper dataset); 0 means none")
    ap.add_argument("--out", default="data/synthetic_volc",
                    help="output root directory")
    fused.add_arguments(ap, include_common=False)
    legacy2d.add_arguments(ap)
    return ap


def main(argv=None):
    ap = build_parser()
    a = ap.parse_args(argv)
    if a.profile == "fused":
        return fused.run(a)
    return legacy2d.run(a)


if __name__ == "__main__":
    main()
