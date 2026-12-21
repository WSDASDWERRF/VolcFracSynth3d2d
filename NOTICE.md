# Third-party attribution and usage boundaries

The `geosyn/`, `scripts/`, `tests/`, `configs/` and `docs/` directories in this repository are original implementations released under the [MIT license](LICENSE). **This repository does not copy source code, weights, data or annotations from any third-party project.**

## Upstream projects referenced (without copying source code)

| Project | Relationship | License status |
|---|---|---|
| Ct-Synthesis-Pipeline | Only the idea of "generating labels from the construction process" was referenced | No LICENSE statement found upstream; therefore this repository does not copy or redistribute any of its source code |
| pySimFrac | Only the concepts of fracture-plane volumes and aperture modelling were referenced | BSD-3-Clause (as stated by the official project); this repository does not copy its source code |

If these implementations are to be merged in the future, please first confirm the licensing terms with the respective rights holders; do not copy source code directly into this repository.

## Data boundaries

- `configs/gray_cdf_w21.json` publishes only **256 aggregated gray-level quantiles** computed from 40 real CT slices of the W21 training block; it contains no raw pixels, slices or annotation files.
- The samples under `data/` are synthetic slices produced by the generator itself and are unrelated to real cores; `data/` is listed in `.gitignore` and is not committed.
- Real CT slices and the reference segmentation from the Fiji/ImageJ TWS software are not part of this repository and are not covered by its license.

## Runtime dependencies

The generation stage in `geosyn/` depends on NumPy, SciPy and Pillow (license terms as stated by each project). PyTorch (BSD-3-Clause) is imported on demand only when `admittance_torch()` is called. CI and tests additionally require pytest.
