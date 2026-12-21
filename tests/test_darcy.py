import numpy as np

from geosyn import darcy


def test_uniform_medium_has_unit_permeability():
    k = np.ones((24, 24), np.float64)
    for ax in (0, 1):
        q, _ = darcy.darcy_solve(k, ax, False)
        assert abs(q / darcy.q0_uniform(24, ax) - 1.0) < 1e-10


def test_sensitivity_is_finite_and_nontrivial():
    rng = np.random.default_rng(0)
    k = 1.0 + rng.random((20, 20))
    q, s = darcy.darcy_solve(k, 0, True)
    assert np.isfinite(q) and q > 0
    assert s.shape == k.shape and np.isfinite(s).all()
    assert float(s.sum()) > 0


def test_binary_permeability_ordering():
    blank = np.zeros((100, 100), np.uint8)
    stripe = blank.copy()
    stripe[48:52, :] = 1          # x-spanning fracture
    k0 = darcy.permeability(blank, grid=50, kappa=1000)
    k1 = darcy.permeability(stripe, grid=50, kappa=1000)
    assert np.allclose(k0, 1.0, atol=1e-10)
    assert k1[0] > k0[0] + 1.0    # flow along the fracture direction increases markedly


def test_pool_volume_conservation():
    a = np.arange(100 * 100, dtype=np.float64).reshape(100, 100)
    p = darcy.pool(a, 50, "mean")
    assert p.shape == (50, 50)
    assert abs(float(p.mean()) - float(a.mean())) < 1e-9
