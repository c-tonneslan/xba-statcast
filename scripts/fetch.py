"""Pull Statcast parquet files from the sportsdataverse/baseballr-data repo.

Each file is one month of pitch-level data. We grab a season (March-October)
at a time. Files are deterministic per (year, month) so we only download
what's missing.
"""

import argparse
import os
import urllib.request

BASE = (
    "https://raw.githubusercontent.com/sportsdataverse/"
    "baseballr-data/main/statcast/{year}-{month}-StatcastData.parquet"
)

MONTHS = ["March", "April", "May", "June", "July", "August", "September", "October"]


def fetch(year, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for m in MONTHS:
        path = os.path.join(out_dir, f"{year}-{m}.parquet")
        if os.path.exists(path):
            print(f"  have {year}-{m}")
            continue
        url = BASE.format(year=year, month=m)
        try:
            urllib.request.urlretrieve(url, path)
            sz = os.path.getsize(path) / 1e6
            print(f"  wrote {year}-{m} ({sz:.1f} MB)")
        except Exception as e:
            print(f"  skip {year}-{m}: {e}")
            if os.path.exists(path):
                os.remove(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2022)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    fetch(args.year, args.out)


if __name__ == "__main__":
    main()
