# -*- coding: utf-8 -*-
"""GeoSyn-Volc 3D+2D: physics-gated synthetic data generator for fracture
segmentation in volcanic-rock micro-CT images.

3D Fisher fracture planes -> cross-sections along z -> 2D orientation/roughness
refinement -> Beer-Lambert imaging -> CT degradation -> gray-level histogram
alignment to the real domain -> cubic-law/Darcy/percolation/REV physics gate.

Submodules:
    core        geological prior, three-generation orientation field, circular statistics, gray-level CDF alignment
    physics     physics gate: cubic law, percolation, REV, Beer-Lambert imaging chain
    darcy       steady single-phase Darcy finite-volume solver (pure numpy/scipy)
    fused       3D+2D fused generator (production dataset)
    legacy2d    legacy 2D GeoSyn-2D baseline (for comparison)
    admittance  admittance field distinguishing open fractures from filled veins (numpy + optional torch)
    generate    command-line entry point

Boundaries: the admittance K is relative to the matrix unit and is not a measured
core permeability; labels come from the construction process and contain no manual
gold standard.
"""
__version__ = "1.0.0"
__all__ = ["core", "physics", "darcy", "fused", "legacy2d", "admittance", "generate"]
