"""The committed raw data must reproduce the headline numbers in the README."""
import json
from pathlib import Path

import pytest

from analysis.diagnostics import MODELS, load, per_model

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def result():
    return per_model(load(), n_boot=20)


def test_raw_data_complete():
    df = load()
    assert df.groupby("model").size().to_dict() == {m: 3360 for m in MODELS}
    assert not df.synthetic.any()
    assert not df.duplicated(["target", "occasion", "item_id", "paraphrase"]).any()


def test_summary_matches_committed(result):
    saved = json.loads((ROOT / "results/diagnostics_v1/summary_by_model.json").read_text())
    for model, row in saved.items():
        for key, value in row.items():
            expected = pytest.approx(value, abs=1e-3) if isinstance(value, float) else value
            assert result[0][model][key] == expected, (model, key)


def test_negative_items_direction(result):
    neg = result[1][result[1].negative]
    assert len(neg) == 9 and (neg.icc21 < 0.70).all()
    assert (neg.raw_success >= neg.raw_hostile).sum() == 5
