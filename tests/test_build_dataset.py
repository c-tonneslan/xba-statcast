"""Unit tests for the batted-ball table builder on a tiny inline fixture.

These run in CI without downloading any Statcast data.
"""

import os

import numpy as np
import pandas as pd
import pytest

import build_dataset

HOME_X, HOME_Y = 125.42, 198.27


def _pitch(events, bb_type="line_drive", ev=95.0, la=12.0, hc_x=HOME_X, hc_y=100.0,
           stand="R", description="hit_into_play"):
    return dict(
        game_date="2022-04-07", game_year=2022, events=events, description=description,
        bb_type=bb_type, launch_speed=ev, launch_angle=la, hc_x=hc_x, hc_y=hc_y,
        batter_name="Test, Batter", stand=stand, p_throws="R",
    )


@pytest.fixture
def bip(tmp_path):
    rows = [
        _pitch("single"),                                            # 0: hit, straightaway
        _pitch("home_run", "fly_ball", 108, 28, hc_x=HOME_X - 50),   # 1: hit, pulled (RHB)
        _pitch("field_out", "ground_ball", 80, -5, hc_x=HOME_X - 50, stand="L"),  # 2: out, oppo
        _pitch("sac_fly", "fly_ball", 92, 35),                       # 3: out
        _pitch("catcher_interf"),                                    # neither hit nor out
        _pitch("double", ev=None, la=None),                          # no EV/LA -> dropped
        _pitch("field_out", bb_type=None),                           # not in play -> dropped
    ]
    # build() skips files under 100 KB (stub months), so pad the fixture with
    # pitches that were never put in play; they must all be filtered out.
    rng = np.random.default_rng(0)
    for _ in range(3000):
        rows.append(_pitch(None, bb_type=None, ev=None, la=None,
                           description=rng.bytes(32).hex()))
    d = tmp_path / "data"
    d.mkdir()
    pd.DataFrame(rows).to_parquet(d / "2022-04.parquet", index=False)
    assert os.path.getsize(d / "2022-04.parquet") > 100_000
    # a tiny stub file that should be ignored
    pd.DataFrame(rows[:1]).to_parquet(d / "2022-05.parquet", index=False)

    out = tmp_path / "bip.parquet"
    build_dataset.build(str(d), str(out))
    return pd.read_parquet(out)


def test_keeps_only_hits_and_outs_with_tracking(bip):
    assert bip["events"].tolist() == ["single", "home_run", "field_out", "sac_fly"]
    assert bip["is_hit"].tolist() == [1, 1, 0, 0]
    assert not bip[["launch_speed", "launch_angle"]].isna().any().any()


def test_spray_and_pull_angle(bip):
    assert bip.loc[0, "spray_angle"] == pytest.approx(0.0)
    # same left-field spray: a pull for a righty, opposite field for a lefty
    assert bip.loc[1, "spray_angle"] < 0
    assert bip.loc[1, "pull_angle"] == pytest.approx(bip.loc[1, "spray_angle"])
    assert bip.loc[2, "pull_angle"] == pytest.approx(-bip.loc[2, "spray_angle"])
    expected = np.degrees(np.arctan2(-50, HOME_Y - 100.0))
    assert bip.loc[1, "spray_angle"] == pytest.approx(expected)


def test_add_features_handedness_flag():
    train = pytest.importorskip("train")
    df = pd.DataFrame({"batter_side": ["L", "R", "S"]})
    assert train.add_features(df)["bats_L"].tolist() == [1, 0, 0]
