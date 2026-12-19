# xba-statcast

[![CI](https://github.com/c-tonneslan/xba-statcast/actions/workflows/ci.yml/badge.svg)](https://github.com/c-tonneslan/xba-statcast/actions/workflows/ci.yml)

An expected-batting-average (xBA) model trained on Statcast batted-ball data. Same idea as the public xBA stat on Baseball Savant: given how the ball came off the bat (exit velocity, launch angle, spray), what was the probability it ends up a hit?

Trained on 130k batted balls from 2021 (10% of which is held back as an early-stopping validation set for XGBoost), tested on 98k from 2022 (the mirror stops in August). Statcast parquet files come from the [sportsdataverse/baseballr-data](https://github.com/sportsdataverse/baseballr-data) mirror.

## Headline numbers (held-out 2022 batted balls)

| model            | log loss | brier  | auc    |
|------------------|----------|--------|--------|
| league hit rate  | 0.6269   | 0.2176 | 0.500  |
| logistic         | 0.5952   | 0.2018 | 0.673  |
| random forest    | 0.3692   | 0.1165 | 0.900  |
| **xgboost**      | **0.3552** | **0.1121** | **0.905** |

Big takeaway: four features get you to AUC 0.90. Launch angle alone (the trees can carve up the grounder/line drive/fly ball boundary) gets you most of the way there. Logistic regression badly underfits because the relationship between launch angle and hit probability is sharply non-linear, it spikes at line-drive angles and crashes elsewhere.

## What predicts a hit?

![feature importance](charts/importance.png)

Launch angle ranks above launch speed, which surprises people. The reason is that exit velocity mostly raises the ceiling of an outcome (a hard grounder still gets gloved 95% of the time) while launch angle decides which bucket the outcome lives in. The bats-handedness flag picks up a small platoon effect via spray angle.

## The barrel zone

![xba over EV/LA](charts/launch_grid.png)

This is the model evaluating xBA across the full EV x LA plane, with pull angle pinned to zero. The yellow band around 10-15 degrees is the line drive zone (Statcast's "barrel" definition lives here). The second yellow shelf at 25-35 degrees and 100+ mph is home-run territory.

## Calibration

![calibration](charts/calibration.png)

XGBoost and random forest both hug the diagonal across the full 0-1 range. Logistic regression is hopeless because, as the grid above shows, the boundary is nonlinear in both EV and LA.

## Hitter-level luck (BA - xBA, min 200 balls in play)

The correlation between BA and xBA at the hitter level is 0.749. Mean absolute deviation is 19 points of average. That gap is what people call "luck" or "regression to the mean", which is really just the residual after you've accounted for batted-ball quality.

![luck scatter](charts/luck_scatter.png)

Top 5 luckiest in 2022 to date:
- Michael A. Taylor: .360 BA vs .294 xBA (+66 points)
- Gavin Lux: .375 vs .316 (+59)
- Xander Bogaerts: .373 vs .322 (+51)
- Paul Goldschmidt: .434 vs .386 (+47)
- Starling Marte: .378 vs .331 (+47)

Top 5 unluckiest:
- Giancarlo Stanton: .340 BA vs .408 xBA (-69 points)
- Carlos Santana: .233 vs .292 (-59)
- Marcell Ozuna: .282 vs .339 (-58)
- Kole Calhoun: .310 vs .362 (-52)
- Jesse Winker: .284 vs .328 (-44)

Stanton being the most "unlucky" makes sense if you've watched him: the man hits the ball as hard as anyone alive but he's a station-to-station baserunner, so a lot of his blasts are run down by outfielders that wouldn't catch them off a faster hitter. Sprint speed is the obvious next feature to add.

## How it works

Each row in the modeling table is a batted ball with:

- `launch_speed` (exit velocity in mph)
- `launch_angle` (vertical angle in degrees)
- `pull_angle` (spray angle adjusted to be negative-pull, positive-oppo for either handedness)
- `bats_L` (one-hot for left-handed batters)

Target is whether the at-bat ended in a hit (single, double, triple, home run). Sac flies and errors count as outs. The train/test split is by year so the model never sees a 2022 ball during training.

XGBoost is capped at 1,200 trees (depth 5, learning rate 0.05, `hist` tree method, 0.85 row/column subsampling) with early stopping after 30 rounds without improvement on a seeded 10% validation slice carved out of the 2021 training data; on the current data it stops around iteration 936. The 2022 test set is never used for fitting or stopping. Random forest is 400 trees, max depth 12, min leaf of 50.

## Reproducing

```
pip install -r requirements.txt
make all     # pulls ~190 MB of parquet, trains, charts in ~2 min
make test
```

Or step by step:

```
python scripts/fetch.py --year 2021
python scripts/fetch.py --year 2022
python scripts/build_dataset.py
python scripts/train.py
python scripts/charts.py
```

## Caveats

The published Savant xBA also has sprint speed as a feature and uses a few seasons of training data instead of one. Mine misses about 0.04 in AUC versus the public version (theirs sits around 0.94 on similar holdouts). Sprint speed would close most of that gap. We also don't have the very last months of 2022 in the mirror, so the player-level numbers are a partial season.

## License

MIT
