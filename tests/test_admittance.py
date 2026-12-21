import numpy as np

from geosyn import admittance


def _stripe():
    m = np.zeros((100, 100), np.float64)
    m[45:55, :] = 1.0
    return m


def test_open_vein_is_high_conductance_but_filled_is_not():
    m = _stripe()
    ap = np.where(m > 0, admittance.A_REF, 0.0)
    k_open = admittance.admittance_np(m, ap, np.zeros_like(m), grid=50)
    k_filled = admittance.admittance_np(m, ap, m.copy(), grid=50)
    assert float(k_open[25, :].mean()) > 1.0
    assert np.allclose(k_filled, 1.0)


def test_cubic_law_in_admittance():
    m = _stripe()
    ap = np.where(m > 0, 0.5, 0.0)
    k_half = admittance.admittance_np(m, ap, None, grid=50)
    k_full = admittance.admittance_np(m, ap * 2.0, None, grid=50)
    good = (k_half - 1.0) > 1e-6
    assert good.any()
    assert np.allclose(((k_full - 1.0)[good] / (k_half - 1.0)[good]), 8.0)


def test_admittance_from_openfill_equals_numpy_path():
    op = _stripe()
    fi = np.zeros_like(op)
    a = admittance.admittance_from_openfill(op, fi, grid=50)
    b = admittance.admittance_np(op, np.where(op > 0, 1.0, 0.0), fi, grid=50)
    assert np.allclose(a, b)


def test_torch_path_is_optional_but_consistent():
    torch = pytest_import_torch()
    if torch is None:
        return
    op = torch.zeros(1, 1, 100, 100)
    op[0, 0, 45:55, :] = 1.0
    fi = torch.zeros_like(op)
    k = admittance.admittance_torch(op, fi, grid=50)
    assert k.shape == (1, 1, 50, 50)
    assert float(k[0, 0, 25, :].mean()) > 1.0


def pytest_import_torch():
    try:
        import torch
        return torch
    except ImportError:
        return None
