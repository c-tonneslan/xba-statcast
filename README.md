# xba-statcast

An expected-batting-average (xBA) model trained on Statcast batted-ball data. Same idea as the public xBA stat on Baseball Savant: given how the ball came off the bat (exit velocity, launch angle, spray), what was the probability it ends up a hit?

Trained on 130k batted balls from 2021, tested on 98k from the first half of 2022. Statcast parquet files come from the [sportsdataverse/baseballr-data](https://github.com/sportsdataverse/baseballr-data) mirror.

## Headline numbers (held-out 2022 batted balls)

| model            | log loss | brier  | auc    |
|------------------|----------|--------|--------|
| league hit rate  | 0.6269   | 0.2176 | 0.500  |
| logistic         | 0.5952   | 0.2018 | 0.673  |
| random forest    | 0.3684   | 0.1163 | 0.900  |
| **xgboost**      | **0.3573** | **0.1128** | **0.904** |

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
- Michael A. Taylor: .360 BA vs .295 xBA (+66 points)
- Gavin Lux: .375 vs .318 (+57)
- Paul Goldschmidt: .434 vs .384 (+50)
- Xander Bogaerts: .373 vs .324 (+49)
- Michael Harris II: .393 vs .346 (+47)

Top 5 unluckiest:
- Giancarlo Stanton: .340 BA vs .408 xBA (-69 points)
- Carlos Santana: .233 vs .294 (-61)
- Marcell Ozuna: .282 vs .336 (-54)
- Kole Calhoun: .310 vs .364 (-54)
- Jesse Winker: .284 vs .331 (-46)

Stanton being the most "unlucky" makes sense if you've watched him: the man hits the ball as hard as anyone alive but he's a station-to-station baserunner, so a lot of his blasts are run down by outfielders that wouldn't catch them off a faster hitter. Sprint speed is the obvious next feature to add.

## How it works

Each row in the modeling table is a batted ball with:

- `launch_speed` (exit velocity in mph)
- `launch_angle` (vertical angle in degrees)
- `pull_angle` (spray angle adjusted to be negative-pull, positive-oppo for either handedness)
- `bats_L` (one-hot for left-handed batters)

Target is whether the at-bat ended in a hit (single, double, triple, home run). Sac flies and errors count as outs. The train/test split is by year so the model never sees a 2022 ball during training.

XGBoost uses 600 trees at depth 5, learning rate 0.05, `hist` tree method. Random forest is 400 trees deep with a min leaf of 50.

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
