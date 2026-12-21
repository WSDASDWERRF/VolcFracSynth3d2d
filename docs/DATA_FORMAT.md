# Dataset format

Each split (`train` / `val`) contains six channel directories of the same name. Files share the naming pattern `%05d.png` or `%05d.npy` and correspond one-to-one by index.

| Directory | File | Type | Meaning |
|---|---|---|---|
| `images` | `.png` | uint8 grayscale `H×W` | Synthetic micro-CT image after CT degradation and gray-level alignment |
| `masks` | `.png` | uint8 `0/255` | Linear-discontinuity label; `>127` is treated as foreground |
| `masks_open` | `.png` | uint8 `0/255` | Open fractures (low density, dark, permeable) |
| `masks_filled` | `.png` | uint8 `0/255` | Mineral-filled veins (high density, bright, sealed) |
| `adm` | `.npy` | float32 `H×W` | Per-pixel aperture; zero in the matrix |
| `fill` | `.npy` | float32 `H×W` | Per-pixel filling fraction, ∈[0,1] |

Invariants: `masks = masks_open | masks_filled`, and the two do not overlap; vesicles, amygdales and phenocrysts are not in `masks`; `adm` is non-zero only where `masks>0`.

## Root-level files

- `params.json`: `generator_version`, `config` (fully resolved configuration) and `cli` (sample counts, output directory, CDF path, config-file path). Together they fully reconstruct a generation run.
- `metadata.json`: `n`, `generator_version`, `records`. Each `record` contains:
  - `split`, `file`, `seed`, `volume_seed`, `retry`, `slice_z`: reproducible provenance information;
  - `fg_ratio`, `gray_mean`, `gray_std`: image quality control;
  - `orientation`: `mu_deg`, `kappa`, `R`, `n`, consistent with GOP circular statistics;
  - `connectivity`: `components`, `largest_frac`, `branch_points`;
  - `physics`: `fg_ratio`, `spanning`, `largest_cluster_frac`, `spanning_frac`, `components`, `K_mean`, `K_x`, `K_y`, `aniso`, `rev_cv`, `gray_mean`, `accepted`;
  - `volume`: shape of the 3D volume, generation cross-cutting angle, voxel porosity, vesicle/amygdale/phenocryst fractions, filling fraction;
  - `generation_params`: the parameters actually sampled for the three generations in this run;
  - `fg_profile`, `target_fg`, `sparse_sigma`, `require_spanning`, `polarity_filled_frac`: auditable switches for sparsification and gating.
- `preview.png`: four-column montage of the first six training samples (gray / mask / red overlay / aperture).

## Reading example

```python
import json
import numpy as np
from PIL import Image

root = "data/synthetic_volc/train"
i = 0
gray = np.asarray(Image.open(f"{root}/images/{i:05d}.png").convert("L"))
mask = np.asarray(Image.open(f"{root}/masks/{i:05d}.png").convert("L")) > 127
open_m = np.asarray(Image.open(f"{root}/masks_open/{i:05d}.png").convert("L")) > 127
filled_m = np.asarray(Image.open(f"{root}/masks_filled/{i:05d}.png").convert("L")) > 127
aperture = np.load(f"{root}/adm/{i:05d}.npy")
fill = np.load(f"{root}/fill/{i:05d}.npy")
assert np.array_equal(mask, open_m | filled_m)

meta = json.load(open("data/synthetic_volc/metadata.json", encoding="utf-8"))
print(meta["records"][i]["physics"]["K_mean"])
```

To convert "open fracture / filled vein" maps into a computable admittance field, use `geosyn.admittance.admittance_np(mask, aperture, fill, grid=100)` and pass the result to `geosyn.darcy.darcy_solve` to obtain the equivalent K.
