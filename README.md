# VolcFracSynth 3D+2D

A **physics-gated synthetic data generator** for fracture segmentation in micro-CT images of volcanic rocks. A 3D volume of Fisher-distributed fracture planes provides cross-slice connectivity, dip and generation cross-cutting; 2D operators provide the orientation field, fracture-wall roughness, aperture spectrum and CT imaging degradation; finally, the cubic law, Darcy flow, percolating clusters and REV analysis act as rejection-sampling gates.

> A physics-gated 3D+2D synthetic data generator for volcanic-rock micro-CT fracture segmentation. Labels come from the construction process; no manual gold standard and no real CT slices are shipped.

This repository is a **standalone, reproducible code extract** from a full paper project: it retains only synthetic data generation, physics gating, the Darcy solver and validation tools. Training, evaluation, plotting and manuscript scripts have been removed, and no paths or data from the original project are required.

---

## 1. What this code provides

Annotating fractures in real volcanic-rock micro-CT volumes is costly, multiple fracture generations are mixed together, and dark open fractures and bright mineral-filled veins have opposite gray-level polarity. Pretraining directly on natural-image crack datasets would import a "bright background + thick crack" prior. This generator produces pretraining samples through an auditable construction process:

| Stage | 3D plane volume | 2D operators | Physics gate |
|---|---|---|---|
| Geometry | 3D rough fracture planes, dip, generation cross-cutting, inter-slice continuity | von Mises orientation field, GRF wall perturbation, power-law trace length, log-normal aperture | foreground-ratio range, spanning cluster |
| Lithofacies | banded vesicles, amygdales, phenocryst ellipsoids | multi-octave Perlin matrix texture, dark amygdale rims | REV coefficient of variation |
| Imaging | multi-mineral linear attenuation coefficient field | Beer–Lambert projection, Poisson count noise, PSF, ring artifacts | cubic-law admittance + Darcy equivalent K |
| Domain alignment | — | empirical gray-level CDF histogram matching to the real domain | — |

Three fracture generations: G1 cooling-contraction joints (near-conjugate, high concentration), G2 tectonic fractures (single dominant orientation, longest traces, highest filling ratio), and G3 weathering micro-fractures (near-isotropic, short and dense).

Generated examples (gray level / label / red overlay / aperture map, two rows of two slices):

![Generated examples](docs/assets/pipeline_preview.png)

---

## 2. Installation

```bash
git clone https://github.com/WSDASDWERRF/VolcFracSynth3d2d
cd VolcFracSynth3d2d
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Python 3.9 or newer is required. A CPU is sufficient for generation; **no GPU and no torch are needed**. For byte-level reproduction of the paper dataset, use the pinned versions in `requirements-lock.txt` instead. RAM and disk requirements depend on the chosen `--size`, `--depth` and number of slices and have not been benchmarked separately; no additional hardware is required beyond a standard desktop machine.

## 3. Quick start

```bash
# Smoke test: 5 slices, about 30 seconds on CPU
python -m geosyn.generate fused --n-train 5 --n-val 0 --out data/smoke

# Paper dataset: 240 train + 60 validation, 300 slices in total
python -m geosyn.generate fused --n-train 240 --n-val 60 --out data/synthetic_volc

# Export the editable default configuration, then pass it back with --config
python -m geosyn.generate fused --print-config > my_config.json
python -m geosyn.generate fused --config my_config.json --n-train 240 --n-val 60 --out data/custom

# Legacy 2D GeoSyn-2D baseline (for comparison only; no 3D connectivity or physics gate)
python -m geosyn.generate legacy --n-train 240 --n-val 60 --out data/synthetic_2d
```

`python -m geosyn.fused --help` and `python -m geosyn.generate --help` both list all options; after installation, the equivalent `geosyn-volc` command is also available.

## 4. Output format

```
data/synthetic_volc/
├── params.json        # full configuration + command-line arguments, auditable
├── metadata.json      # per-slice quality-control and physics report
├── preview.png        # four-column preview: gray / mask / overlay / aperture
├── train/  └── val/
│   ├── images/        # 00000.png  uint8 grayscale CT
│   ├── masks/         # 00000.png  uint8 0/255, linear discontinuities
│   ├── masks_open/    # 00000.png  open fractures (dark, permeable)
│   ├── masks_filled/  # 00000.png  mineral-filled veins (bright, sealed)
│   ├── adm/           # 00000.npy  float32 aperture map
│   └── fill/          # 00000.npy  float32 filling-fraction map
```

`masks = masks_open | masks_filled`; vesicles and phenocrysts are **not** labels. See [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md) for details.

## 5. Reproducibility (verified)

Samples from the open-source release were compared byte-for-byte against the paper's archived synthetic dataset:

| Channel | First 5 training slices | First 3 validation slices |
|---|---:|---:|
| `images` | 5 / 5 | 3 / 3 |
| `masks` | 5 / 5 | 3 / 3 |
| `adm` | 5 / 5 | 3 / 3 |
| `metadata.json`: `physics`, `orientation`, foreground ratio, mean gray level | all identical | — |

The open-source release additionally writes the three physical channels `masks_open`, `masks_filled` and `fill`; the paper archive keeps only `images`/`masks`/`adm`, and the shared channels are identical. All randomness is controlled by `numpy.random.default_rng(seed)`, so the same seed reproduces the same output exactly; `scripts/check_determinism.py` generates the data twice and compares the results byte-for-byte.

The gray-level CDF is derived from 40 real CT slices from the W21 training block, but the repository ships only **256 aggregated quantiles** (`configs/gray_cdf_w21.json`) and no raw pixels. To substitute your own core, recompute it with `core.cdf_from_images()`. Version and numeric details are given in [docs/REPRODUCE.md](docs/REPRODUCE.md) and [docs/PIPELINE.md](docs/PIPELINE.md).

## 6. Validation and tests

```bash
python scripts/verify_dataset.py --root data/smoke --strict
python scripts/check_determinism.py --n 2
python -m pytest -q
```

`verify_dataset.py` checks directory completeness, image/mask size and binarity, `open|filled == mask`, aperture and filling-fraction map shapes, the foreground-ratio interval, the physics gate report for every record, and finiteness of K. CI runs the full unit-test suite on Ubuntu with Python 3.10, 3.11 and 3.12 (`.github/workflows/ci.yml`).

## 7. Scope and boundaries (do not misinterpret)

- `K_mean` is a **relative equivalent admittance** obtained from a two-point finite-volume flux solution (matrix = 1). It is not a core-flooding permeability measurement and cannot be converted to an absolute permeability.
- Labels come from the construction process, not from a manual gold standard; the reference segmentation used to evaluate real cores comes from the Fiji/ImageJ TWS software and is not part of this repository.
- This repository releases only the generator; it does not release real CT data, model weights, training code or the paper's result tables.
- Claims that this generator outperforms other synthetic generators have been verified only in a head-to-head comparison with the legacy 2D GeoSyn-2D under the same protocol; no superiority is claimed over external generators that have not been compared under that protocol.

## 8. Repository layout

```
geosyn/
  core.py         three-generation geological prior, circular statistics, gray-level CDF alignment
  physics.py      cubic law / percolation / REV / Beer-Lambert / rejection-sampling gate
  darcy.py        steady single-phase Darcy finite-volume solver (pure numpy + scipy)
  fused.py        3D+2D production generator and configuration system
  legacy2d.py     legacy 2D baseline
  admittance.py   admittance field distinguishing open fractures from filled veins
  generate.py     command-line entry point
configs/          default parameters and real-domain gray-level CDF
scripts/          dataset validation, determinism check
tests/            unit tests
docs/             algorithm, data format and reproduction notes
```

## 9. Paper, data, and code availability

- **Paper**: "Digital Characterization of Multiscale Microfracture Networks in Volcanic Rocks under Few-Shot and Limited-Annotation Conditions: Physics-Informed Synthesis and Admittance Consistency Assessment"
- **Companion model repository**: https://github.com/WSDASDWERRF/GeoTopoNet
- **Synthetic dataset archive**: https://doi.org/10.6084/m9.figshare.35013475
- **Contact**: yuyunliang@jlu.edu.cn, College of Earth Sciences, Jilin University

## 10. License

Code in this repository is released under the [MIT license](LICENSE). Attribution and restrictions for third-party references are described in [NOTICE.md](NOTICE.md).
