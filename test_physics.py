import numpy as np

from geosyn import physics


def _spanning_case(H=256, kappa=1000.0):
    mask = np.zeros((H, H), np.uint8)
    mask[H // 2 - 1:H // 2 + 1, :] = 1
    ap = np.where(mask > 0, 1.0, 0.0).astype(np.float32)
    gray = np.full((H, H), 120, np.uint8)
    return mask, ap, gray


def test_cubic_law_scaling():
    a = np.full((8, 8), 0.5)
    s = 1.5
    k0 = physics.cubic_law_admittance(a, kappa=1000.0)
    k1 = physics.cubic_law_admittance(a * s, kappa=1000.0)
    assert np.allclose((k1 - 1.0) / (k0 - 1.0), s ** 3)


def test_percolation_detects_spanning_cluster():
    m = np.zeros((100, 100), np.uint8)
    m[50, :] = 1
    span, largest, span_frac, ncomp = physics.percolation(m)
    assert span and ncomp == 1 and abs(span_frac - 1.0) < 1e-9
    m2 = np.zeros((100, 100), np.uint8)
    m2[40:45, 40:45] = 1
    assert physics.percolation(m2)[0] is False


def test_physical_gate_accepts_and_rejects():
    mask, ap, gray = _spanning_case()
    ok, rep = physics.physical_gate(mask, ap, gray)
    assert ok is True and rep["accepted"] is True
    assert rep["spanning"] is True and rep["K_mean"] > 0
    blank = np.zeros_like(mask)
    ok2, rep2 = physics.physical_gate(blank, ap * 0, gray)
    assert ok2 is False and rep2["accepted"] is False


def test_beer_lambert_and_poisson_are_deterministic():
    mu = np.ones((32, 32))
    assert np.allclose(physics.beer_lambert(mu * 0), 255.0)
    assert np.all(physics.beer_lambert(mu) < 255.0)
    I = np.full((32, 32), 128.0)
    a = physics.poisson_noise(I, np.random.default_rng(3), photons=800)
    b = physics.poisson_noise(I, np.random.default_rng(3), photons=800)
    assert np.array_equal(a, b)


def test_aperture_length_scaling_is_sublinear():
    rng = np.random.default_rng(0)
    short = physics.aperture_from_length(30.0, rng=None)
    long = physics.aperture_from_length(300.0, rng=None)
    assert 0.6 <= short < long <= 7.0
    assert physics.aperture_from_length(100.0, rng=rng) > 0.6
