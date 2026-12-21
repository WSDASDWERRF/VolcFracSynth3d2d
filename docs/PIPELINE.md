# 3D+2D fused generation pipeline

This document follows the order of code execution and explains what each step does, which function implements it, and why it is needed. All randomness is controlled by `numpy.random.default_rng(seed)`, and labels are frozen before imaging degradation.

## 1. Overall flow

1. `fused.make_volume(seed)`: builds a 3D volume of shape `(H, W, D) = (256, 256, 40)` with a fixed array axis order `(y, x, z)`, producing seven volume arrays: fractures `frac`, generation `gen`, filling mineral `fill`, aperture `ap`, vesicles `ves`, amygdales `amyg`, and phenocrysts `pheno`.
2. `core.sample_generations()`: samples the orientation-field parameters of the three generations (dominant orientation μ, concentration κ, weight, fracture count, trace-length and aperture ranges, filling probability).
3. `fused.make_slices()`: takes 5 cross-sections at `z = linspace(0.15D, 0.85D, 5)`, calls `render_slice()` on each, then applies `physics.physical_gate()` rejection sampling per slice; at most 3 volumes are retried per seed.
4. `fused.render_slice()`: 2D edge-roughness refinement → label and physical channels → mineral attenuation-coefficient field → Beer–Lambert projection → CT degradation → gray-level histogram matching to the real domain.
5. Samples that pass the gate are written to the six channels plus `metadata.json`; `params.json` records the complete configuration for auditing.

## 2. The 3D part

**Fracture-plane normals.** Given strike `s` and dip `d`:

$$n=(\sin d\sin s,\ \sin d\cos s,\ -\cos d)$$

A Fisher-type spherical perturbation is then applied: a normal perturbation `N(0, 0.35/sqrt(κ))` in the tangent plane, projected back onto the unit sphere. Larger κ makes fractures of the same generation more nearly parallel.

**Rough surfaces.** `_rough_field_3d()` applies a Gaussian filter to 3D white noise to obtain low-frequency undulation. The inclusion criterion is `|n·(p−c) + rough·aperture·0.9| < max(0.55, aperture/2)`, and an ellipsoidal window controls trace length: extended along the two in-plane directions and very thin in the normal direction.

**Generation cross-cutting.** A new generation overwrites an older one at intersections, and older fractures are offset (zeroed) outside the intersection where `gen < gen_id` and the point is farther from the plane. Labels therefore naturally carry the topology "later fractures cut earlier ones".

**Mechanical consistency.** `physics.columnar_offset()` gives the near-orthogonal columnar-joint angle (90°±6°), while `physics.conjugate_offset()` derives the conjugate shear-fracture angle from the internal friction angle (60°±4°).

**Lithofacies distractors.** Banded vesicles follow a two-sided Gaussian distribution along depth, concentrated at the top and bottom of the lava flow; 35% of vesicle cores are mineral-filled to form amygdales. In addition, 6–18 high-density phenocryst ellipsoids are added. They are **deliberately excluded from labels** and are the main source of rounded false positives.

**Aperture–length scaling.** `a = a0 (L/L0)^0.62 · exp(N(0, 0.22))`, clipped to `[0.6, 7.0]`, avoiding the physical mismatch caused by sampling long fractures and apertures independently.

## 3. Slicing and 2D refinement

`_sparsify_fr(target_fg)` is enabled only when `fg_profile=real/real_cluster`: it thresholds a low-frequency Gaussian field to drive the whole-image foreground ratio down to the empirical quantiles of the real W21 block level, solving for the threshold with 14 bisection steps; `sigma=2.2` produces fine-grained dilution, while `sigma=24` preserves local clustering. The default `flat` performs no sparsification and matches the paper's production dataset.

`render_slice()` applies only a GRF perturbation to fracture edge pixels and clips it to `[0.6, 7.0]`. Labels are defined as

```
mask        = frac & ~ves & ~pheno         # linear discontinuities
open_mask   = mask & (fill == 0)           # dark open fractures
filled_mask = mask & (fill > 0)            # bright mineral-filled veins
```

The three satisfy `mask = open_mask | filled_mask`. The aperture map and filling-fraction map are likewise frozen here.

## 4. Imaging chain

Each pixel is assigned a relative linear attenuation coefficient from `physics.MINERAL_MU` (matrix 1.00, air fracture 0.02, calcite 1.66, quartz 1.41, chlorite 1.55, pyroxene 1.96, magnetite 2.62), with multi-octave Perlin texture and low-frequency noise added. Then, in order:

1. `I = 255·exp(−μ_eff·path)`, with first-order beam-hardening correction `μ_eff = μ(1 − c·max(μ−1,0))`;
2. Poisson count noise, `photons ∈ [600, 1400]`;
3. Reconstruction of `−ln(I/255)` and normalization at the 99.5th percentile;
4. Ring artifacts `A·sin(2πr/λ)` and the PSF from `cv2.GaussianBlur`;
5. 0.5/99.5 percentile stretch to 8 bits;
6. `core.match_gray_to_real()`: maps gray-level ranks to the empirical CDF of the real W21 data, default strength 0.85;
7. Subtract 25 gray levels from the outer rim of amygdales to form a dark ring.

## 5. Physics gate

`physics.physical_gate(mask, aperture, gray)` computes the following quantities for each slice and writes them to `metadata.json`:

| Quantity | Definition | Purpose |
|---|---|---|
| Foreground ratio `fg_ratio` | `mean(mask>0)` | Must lie in `[0.005, 0.0441]` |
| Spanning `spanning` | A single 8-connected cluster touches both left and right or both top and bottom boundaries | Necessary condition for macroscopic flow |
| Cubic-law admittance | `k = 1 + (κ−1)·clip((a/a_ref)^3, 0, 1)`, κ=1000 | Aperture error enters flow capacity cubically |
| Darcy equivalent K | Two-point flux solution on a 50×50 grid, `K = Q/Q0` averaged over both axes | Must be finite and positive |
| Anisotropy / sensitivity | `|ln(K_x/K_y)|`; `dQ/dk_i` | Records the hydraulic control structure of the sample |
| REV coefficient of variation | Standard deviation / mean of the 4×4 sub-block mean apertures | Must be ≤ 2.0 |

If any condition fails, the seed is resampled. Note that `K` is relative to a matrix admittance of 1 and is not a measured core permeability.

## 6. Differences from the legacy 2D baseline

| Aspect | `legacy2d.py` | `fused.py` |
|---|---|---|
| Fracture geometry | 2D polylines + a single von Mises field | 3D Fisher plane volume + three-generation mixed orientations |
| Inter-slice continuity | None | 5 cross-sections from the same volume share fracture planes |
| Polarity | Dark fractures only | Dark fractures + bright filled veins, with separate ground truth |
| Aperture | No continuous aperture map | `adm` and `fill` channels |
| Imaging | Noise added directly | Beer–Lambert + Poisson + PSF + ring artifacts |
| Domain alignment | None | Gray-level CDF matching to the real domain |
| Physics gate | None | Foreground ratio / percolation / REV / Darcy |
