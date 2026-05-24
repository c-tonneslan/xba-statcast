"""Score a single batted ball.

  $ python scripts/predict.py --ev 105 --la 14 --pull 8
  xba = 0.812
"""

import argparse

import numpy as np
import xgboost as xgb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ev", type=float, required=True,
                    help="exit velocity in mph")
    ap.add_argument("--la", type=float, required=True,
                    help="launch angle in degrees (-90 to 90)")
    ap.add_argument("--pull", type=float, default=0.0,
                    help="pull angle in degrees; 0 = straight away")
    ap.add_argument("--bats", choices=["L", "R"], default="R",
                    help="batter side")
    ap.add_argument("--model", default="models/xgboost.json")
    args = ap.parse_args()

    if not 0 <= args.ev <= 130:
        raise SystemExit("ev must be 0-130 mph")
    if not -90 <= args.la <= 90:
        raise SystemExit("la must be between -90 and 90 degrees")
    if not -90 <= args.pull <= 90:
        raise SystemExit("pull must be between -90 and 90 degrees")

    row = np.array([[args.ev, args.la, args.pull, 1 if args.bats == "L" else 0]],
                   dtype=float)
    clf = xgb.XGBClassifier()
    clf.load_model(args.model)
    p = clf.predict_proba(row)[0, 1]
    print(f"xba = {p:.3f}")


if __name__ == "__main__":
    main()
