import numpy as np

from geosyn import core


def test_bundled_cdf_is_valid():
    cdf = core.load_cdf()
    assert cdf.shape == (256,)
    assert np.all(np.diff(cdf) >= 0)
    assert cdf[0] >= 0 and abs(cdf[-1] - 1.0) < 1e-12


def test_cdf_from_images_roundtrip(tmp_path):
    rng = np.random.default_rng(1)
    imgs = [rng.integers(0, 256, (64, 64), dtype=np.uint8) for _ in range(3)]
    obj = core.cdf_from_images(imgs, source="synthetic test")
    assert obj["n_slices"] == 3 and len(obj["cdf"]) == 256
    p = core.save_cdf(obj, str(tmp_path / "cdf.json"))
    assert np.allclose(core.load_cdf(p), np.asarray(obj["cdf"]))


def test_gray_match_identity_and_range():
    rng = np.random.default_rng(2)
    I = rng.integers(0, 256, (64, 64), dtype=np.uint8)
    cdf = core.load_cdf()
    assert np.array_equal(core.match_gray_to_real(I, cdf, strength=0.0), I)
    out = core.match_gray_to_real(I, cdf, strength=1.0)
    assert out.dtype == np.uint8 and out.shape == I.shape
    assert out.min() >= 0 and out.max() <= 255
    assert core.js_divergence(I, I) == 0.0


def test_generation_prior_is_seed_reproducible():
    a = core.sample_generations(np.random.default_rng(7))
    b = core.sample_generations(np.random.default_rng(7))
    assert a == b
    assert set(a) == {"G1_cooling", "G2_tectonic", "G3_weathering"}
    assert abs(sum(v["weight"] for v in a.values()) - 1.0) < 1e-4


def test_orientation_prior_on_diagonal_line():
    m = np.zeros((128, 128), np.uint8)
    for i in range(10, 118):
        m[i, i] = 1
        m[i, i + 1] = 1
    o = core.orientation_prior(m)
    assert o["n"] >= 10 and o["kappa"] > 0 and 0 <= o["mu_deg"] <= 180
    c = core.connectivity_stats(m)
    assert c["components"] == 1 and 0 < c["largest_frac"] <= 1
