"""Roll all the monthly Statcast parquets into a single batted-ball table.

A batted ball is any pitch where `bb_type` is not null (i.e. the ball was put
in play). For modeling we want the physics features that describe how the ball
left the bat: launch speed, launch angle, and the horizontal spray angle.

Target: was the at-bat a hit? (single, double, triple, home_run).
"""

import argparse
import glob
import os

import numpy as np
import pandas as pd

HIT_EVENTS = {"single", "double", "triple", "home_run"}
OUT_EVENTS = {
    "field_out", "grounded_into_double_play", "force_out", "double_play",
    "field_error", "fielders_choice", "fielders_choice_out", "sac_fly",
    "sac_bunt", "triple_play", "sac_fly_double_play", "sac_bunt_double_play",
}


def build(data_dir, out_path):
    files = sorted(glob.glob(os.path.join(data_dir, "*.parquet")))
    files = [f for f in files if os.path.getsize(f) > 100_000]
    if not files:
        raise SystemExit(f"no parquet files in {data_dir}")
    print(f"reading {len(files)} parquet files")

    frames = []
    for f in files:
        df = pd.read_parquet(
            f,
            columns=[
                "game_date", "game_year", "events", "description", "bb_type",
                "launch_speed", "launch_angle", "hc_x", "hc_y",
                "batter_name", "stand", "p_throws",
            ],
        )
        frames.append(df)
    raw = pd.concat(frames, ignore_index=True)
    print(f"  raw rows: {len(raw):,}")

    bip = raw[raw["bb_type"].notna()].copy()
    bip = bip[bip["events"].notna()]
    print(f"  balls in play: {len(bip):,}")

    bip = bip[bip["events"].isin(HIT_EVENTS | OUT_EVENTS)]
    bip["is_hit"] = bip["events"].isin(HIT_EVENTS).astype(int)
    print(f"  hits-or-outs: {len(bip):,}  hit rate: {bip['is_hit'].mean():.3f}")

    bip = bip.dropna(subset=["launch_speed", "launch_angle"])
    print(f"  with EV+LA: {len(bip):,}")

    # spray angle in degrees from hc_x/hc_y (home plate ~ (125.42, 198.27))
    # convention: -45 = pulled to LF for RHB, +45 = opposite field
    dx = bip["hc_x"] - 125.42
    dy = 198.27 - bip["hc_y"]
    bip["spray_angle"] = np.degrees(np.arctan2(dx, dy))
    bip["batter_side"] = bip["stand"].fillna("R")
    bip["pitcher_side"] = bip["p_throws"].fillna("R")
    bip["pull_angle"] = np.where(
        bip["batter_side"] == "L", -bip["spray_angle"], bip["spray_angle"]
    )

    keep = [
        "game_date", "game_year", "events", "is_hit",
        "launch_speed", "launch_angle", "spray_angle", "pull_angle",
        "batter_name", "batter_side", "pitcher_side", "bb_type",
    ]
    out = bip[keep].reset_index(drop=True)
    print(f"  final rows: {len(out):,}")

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    out.to_parquet(out_path, index=False)
    print(f"  wrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="data/bip.parquet")
    args = ap.parse_args()
    build(args.data, args.out)


if __name__ == "__main__":
    main()
