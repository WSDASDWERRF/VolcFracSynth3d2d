import json

import numpy as np

from geosyn import generate, legacy2d


def test_print_config_emits_valid_json(capsys):
    assert generate.main(["fused", "--print-config"]) == []
    out = capsys.readouterr().out
    cfg = json.loads(out)
    assert cfg["size"] == 256 and cfg["fg_profile"] == "flat"
    assert set(cfg["generations"]) == {"G1_cooling", "G2_tectonic", "G3_weathering"}


def test_cli_config_override_reaches_generator(capsys):
    assert generate.main(["fused", "--print-config", "--size", "128"]) == []
    cfg = json.loads(capsys.readouterr().out)
    assert cfg["size"] == 128


def test_legacy2d_is_seed_reproducible():
    i1, m1, meta1 = legacy2d.make_one(0)
    i2, m2, meta2 = legacy2d.make_one(0)
    assert np.array_equal(i1, i2) and np.array_equal(m1, m2)
    assert meta1 == meta2
    assert i1.dtype == np.uint8 and set(np.unique(m1).tolist()).issubset({0, 1})
