# -*- coding: utf-8 -*-
"""admittance.py -- physically grounded admittance field: cubic law + filling state.

Response to a reviewer concern (an experimental correction, not a writing change):
  (1) The earlier hydraulic model treated both "dark open fractures" and "bright filled
      veins" as binary foreground and assigned both a high admittance
      k = 1 + (kappa-1)*phi. However, mineral filling seals the original conduit, so the
      two have fundamentally opposite conductive behaviour. Geometric detection may group
      both as linear structures, but the hydraulic model must distinguish them.
  (2) The earlier model mapped grid foreground fraction to admittance, which is not in
      itself the cubic law of aperture. Aperture enters flow capacity cubically
      (parallel-plate laminar flow: discharge per unit width ∝ a^3, hence hydraulic
      conductance K ∝ a^3).

This module provides two implementations of the same physical quantity:
  * admittance_np    : numpy version, used on the evaluation side by darcy_solve to
                       compute the reference ("ground truth") field;
  * admittance_torch : differentiable version, used on the training side so that the
                       physics loss can propagate gradients back to the segmentation
                       output (torch is imported only when this function is called;
                       the numpy version works without torch installed).

Physical model (per pixel):
  a_eff = aperture * (1 - fill)            # filling reduces the effective aperture to 0
  h     = k_ratio * (a_eff / a_ref)^3      # cubic law; h is the excess admittance over matrix
  k     = 1 + pool(h)                      # nodal admittance (matrix=1)

Open fracture : fill=0, aperture≈a_ref  -> h≈k_ratio (high conductance)
Filled vein   : fill=1                  -> a_eff=0  -> h=0 (sealed, matrix level)
Matrix        : aperture=0              -> h=0       (matrix level)

Prediction side (uses only the segmentation output, without regressing aperture
separately; the first version focuses on getting "open vs. sealed" right):
  a_eff = a_ref * p_open * (1 - p_filled)  # probability-weighted effective aperture
  h     = k_ratio * (a_eff / a_ref)^3 = k_ratio * (p_open*(1-p_filled))^3

This way the cubic law naturally appears as (·)^3 and the filling state as
(1-p_filled), with no extra regression head, which also makes controlled comparison
against the earlier "binary uniform admittance" straightforward.
"""
import numpy as np

A_REF = 1.0          # reference aperture (synthetic pixel units); open fractures have aperture≈A_REF
K_RATIO = 1000.0     # open-fracture-to-matrix admittance ratio (physical reading of the earlier kappa)


# ---------------------------------------------------------------------------
# Deterministic non-overlapping mean coarsening (numpy / torch versions agree)
# ---------------------------------------------------------------------------
def _pool_np(field, grid):
    field = np.asarray(field, np.float64)
    h, w = field.shape[-2:]
    kh, kw = h // grid, w // grid
    if kh < 1 or kw < 1:
        return field
    # Truncate to an exact multiple to avoid non-deterministic padding
    field = field[..., :kh * grid, :kw * grid]
    lead = field.shape[:-2]
    blk = field.reshape(*lead, grid, kh, grid, kw)
    return blk.mean(axis=(-3, -1))


def _pool_torch(field, grid):
    import torch
    import torch.nn.functional as F
    field = field.float()
    h, w = field.shape[-2:]
    kh, kw = h // grid, w // grid
    if kh < 1 or kw < 1:
        return field
    field = field[..., :kh * grid, :kw * grid]
    # Non-overlapping mean pooling over the last two dimensions, consistent with _pool_np
    return F.avg_pool2d(field, (kh, kw))


# ---------------------------------------------------------------------------
# Ground truth / reference field (numpy)
# ---------------------------------------------------------------------------
def eff_aperture(mask, aperture, fill, a_ref=A_REF):
    """Effective aperture per pixel: a_eff = aperture*(1-fill).

    mask      : (H,W) bool or 0/1, binary foreground (open fractures ∪ filled veins)
    aperture  : (H,W) float, raw aperture a; if omitted, any foreground pixel gets a_ref
    fill      : (H,W) float∈[0,1], filling fraction; if omitted, all zeros inside foreground
                (treated as fully open)
    Returns a_eff (H,W)
    """
    mask = np.asarray(mask, np.float64)
    if aperture is None:
        aperture = np.where(mask > 0, a_ref, 0.0)
    else:
        aperture = np.asarray(aperture, np.float64) * (mask > 0)
    if fill is None:
        fill = np.zeros_like(mask)
    else:
        fill = np.clip(np.asarray(fill, np.float64), 0.0, 1.0) * (mask > 0)
    return aperture * (1.0 - fill)


def admittance_np(mask, aperture=None, fill=None, grid=100,
                  k_ratio=K_RATIO, a_ref=A_REF):
    """Return the (grid x grid) nodal admittance field k, consumed directly by darcy_solve."""
    a_eff = eff_aperture(mask, aperture, fill, a_ref)
    h = k_ratio * (a_eff / a_ref) ** 3
    h = np.clip(h, 0.0, None)
    hp = _pool_np(h, grid)
    return 1.0 + hp


def admittance_from_openfill(open_map, filled_map, grid=100,
                             k_ratio=K_RATIO, a_ref=A_REF):
    """Build the reference field when only binary "open / filled" maps are available
    (no continuous aperture): open fractures get a_ref, filled veins get 0, matrix gets 0.
    Equivalent to eff_aperture(aperture=a_ref*mask, fill=filled_map)."""
    mask = ((open_map > 0) | (filled_map > 0)).astype(np.float64)
    aperture = np.where(mask > 0, a_ref, 0.0)
    fill = (filled_map > 0).astype(np.float64)
    return admittance_np(mask, aperture, fill, grid, k_ratio, a_ref)


# ---------------------------------------------------------------------------
# Prediction field (torch, differentiable)
# ---------------------------------------------------------------------------
def admittance_torch(open_p, filled_p, grid=16, k_ratio=K_RATIO, a_ref=A_REF):
    """open_p, filled_p : (B,1,H,W) probabilities (after sigmoid). Returns (B,1,grid,grid) k.

    a_eff = a_ref * p_open * (1 - p_filled)
    h     = k_ratio * (a_eff/a_ref)^3 = k_ratio*(p_open*(1-p_filled))^3
    """
    open_p = open_p.float()
    filled_p = filled_p.float()
    a_eff = a_ref * open_p * (1.0 - filled_p)
    h = k_ratio * (a_eff / a_ref) ** 3
    hp = _pool_torch(h, grid)
    return 1.0 + hp


if __name__ == "__main__":
    # Self-consistency check: open fractures are highly conductive, filled veins return to matrix
    g = 4
    mask = np.zeros((g * 10, g * 10))
    mask[5:15, 5:15] = 1          # one open block
    k_open = admittance_np(mask, aperture=np.ones_like(mask) * A_REF,
                           fill=np.zeros_like(mask), grid=g)
    print("open block mean k =", round(float(k_open.mean()), 3),
          "(should be close to the pooled value of 1+k_ratio)")

    filled = mask.copy()
    k_filled = admittance_np(mask, aperture=np.ones_like(mask) * A_REF,
                             fill=filled, grid=g)
    print("fully-filled block mean k =", round(float(k_filled.mean()), 4),
          "(should be ≈1, sealed)")
