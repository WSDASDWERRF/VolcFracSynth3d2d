import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from geosyn import fused, core

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))


def test_shipped_config_matches_default_config():
    with open(os.path.join(ROOT, "configs", "fused_default.json"), encoding="utf-8") as f:
        shipped = json.load(f)
    # Built-in constants contain tuples while JSON stores lists; compare after normalising through JSON
    normalized = json.loads(json.dumps(fused.default_config(), ensure_ascii=False))
    assert shipped == normalized


def test_config_resolution_and_validation(tmp_path):
    o = SimpleNamespace(config=None, cdf=None, size=None, depth=None,
                        slices_per_volume=None, seed_offset=None,
                        hist_strength=None, fg_profile=None, sparse_sigma=None,
                        print_config=False, no_preview=True)
    cfg = fused.resolve_config(o)
    assert cfg["size"] == 256 and cfg["fg_profile"] == "flat"
    o.size = 128
    assert fused.resolve_config(o)["size"] == 128
    bad = os.path.join(str(tmp_path), "bad.json")
    with open(bad, "w", encoding="utf-8") as f:
        json.dump({"unknown_key": 1}, f)
    o.config, o.size = bad, None
    with pytest.raises(KeyError):
        fused.resolve_config(o)


def test_volume_and_render_are_deterministic():
    vol1, meta1 = fused.make_volume(2024, size=128, depth=8)
    vol2, meta2 = fused.make_volume(2024, size=128, depth=8)
    assert meta1 == meta2
    for k in vol1:
        assert np.array_equal(vol1[k], vol2[k]), k
    cdf = core.load_cdf()
    r1 = fused.render_slice(vol1, 4, np.random.default_rng(17), cdf)
    r2 = fused.render_slice(vol2, 4, np.random.default_rng(17), cdf)
    for i, (x, y) in enumerate(zip(r1, r2)):
        if isinstance(x, np.ndarray):
            assert np.array_equal(x, y), "render output %d" % i


def test_render_invariants():
    vol, _ = fused.make_volume(9, size=128, depth=8)
    g, m, ap, mu, mo, mf, ff, = fused.render_slice(
        vol, 4, np.random.default_rng(5), core.load_cdf())
    assert g.dtype == np.uint8 and g.shape == (128, 128)
    assert np.array_equal(m > 0, (mo > 0) | (mf > 0))
    assert not np.any((mo > 0) & (mf > 0))
    assert np.all(ap[m == 0] == 0)
    assert np.all((ff >= 0) & (ff <= 1))


def test_small_dataset_generation(tmp_path):
    saved = fused.default_config()
    try:
        out = str(tmp_path / "ds")
        o = SimpleNamespace(n_train=1, n_val=0, out=out,
                            config=None, cdf=None, size=None, depth=None,
                            slices_per_volume=None, seed_offset=None,
                            hist_strength=None, fg_profile=None,
                            sparse_sigma=None, no_preview=True,
                            print_config=False)
        records = fused.run(o)
        assert len(records) == 1
        assert os.path.isfile(os.path.join(out, "train", "images", "00000.png"))
        assert os.path.isfile(os.path.join(out, "metadata.json"))
        import verify_dataset as V
        errs = []
        assert V.check_one(out, "train", errs) == 1
        assert errs == [], errs
    finally:
        fused.apply_config(saved)
