import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
import xgboost as xgb

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _needs(p):
    full = os.path.join(ROOT, p)
    if not os.path.exists(full):
        pytest.skip(f"missing {p} (run `make all`)")
    return full


def test_bip_parquet():
    df = pd.read_parquet(_needs("data/bip.parquet"))
    assert len(df) > 50_000
    assert df["is_hit"].isin([0, 1]).all()
    assert 0.25 < df["is_hit"].mean() < 0.40
    assert df["launch_speed"].between(0, 130).all()


def test_model_predicts_in_range():
    clf = xgb.XGBClassifier()
    clf.load_model(_needs("models/xgboost.json"))
    # weak grounder, low expectation
    p = clf.predict_proba(np.array([[75, -10, 0, 0]], dtype=float))[0, 1]
    assert 0 < p < 0.4
    # frozen rope line drive, high expectation
    p = clf.predict_proba(np.array([[105, 12, 0, 0]], dtype=float))[0, 1]
    assert p > 0.7


def test_homer_zone_is_high():
    """A 105-mph ball at 28 degrees is a no-doubt homer."""
    clf = xgb.XGBClassifier()
    clf.load_model(_needs("models/xgboost.json"))
    p = clf.predict_proba(np.array([[108, 28, 10, 0]], dtype=float))[0, 1]
    assert p > 0.85


def test_metrics():
    with open(_needs("models/report.json")) as f:
        rep = json.load(f)
    xgb_row = next(m for m in rep["metrics"] if m["model"] == "xgboost")
    assert xgb_row["auc"] > 0.85
    assert xgb_row["log_loss"] < 0.45


def test_predict_cli_rejects_bad_ev():
    """A 200 mph EV is impossible; the CLI should reject it."""
    script = os.path.join(ROOT, "scripts", "predict.py")
    result = subprocess.run(
        [sys.executable, script, "--ev", "200", "--la", "10"],
        capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "ev" in result.stderr.lower()
