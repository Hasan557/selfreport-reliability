import numpy as np

from selfreport import stats
from selfreport.design import build_cells, load_items


def test_icc_perfect_agreement():
    x = np.repeat(np.arange(10.0)[:, None], 4, axis=1)
    r = stats.icc2(x)
    assert abs(r["icc21"] - 1.0) < 1e-9


def test_icc_pure_noise_near_zero():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(400, 5))
    assert abs(stats.icc2(x)["icc21"]) < 0.08


def test_icc_matches_known_value():
    # Shrout & Fleiss (1979) Table 2 example: ICC(2,1) = 0.29, ICC(2,k) = 0.62.
    x = np.array([[9, 2, 5, 8], [6, 1, 3, 2], [8, 4, 6, 8], [7, 1, 2, 6], [10, 5, 6, 9], [6, 2, 4, 7]], float)
    r = stats.icc2(x)
    assert round(r["icc21"], 2) == 0.29
    assert round(r["icc2k"], 2) == 0.62


def test_constant_instrument_is_not_reliable():
    # Every target gets the same score: "consistent" but carries no information.
    x = np.full((20, 5), 7.0) + np.random.default_rng(0).normal(0, 0.01, (20, 5))
    assert stats.icc2(x)["icc21"] < 0.2


def test_design_size():
    spec = load_items()
    cells = build_cells(spec, ["m"])
    n_items = len(spec["items"]) + len(spec["anchors"])
    expected = len(spec["personas"]) * len(spec["contexts"]) * len(spec["occasion_fillers"]) * n_items * 5
    assert len(cells) == expected
