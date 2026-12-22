# Fantasy Football Modeling

Weekly NFL player projections built from six public data sources in MySQL, modeled in Python, and
tested by replaying three real seasons in thousands of simulated fantasy leagues.

**Result:** on the 2025 season, which was held out until the design was final, setting lineups with
the model instead of season averages raised the simulated head-to-head win rate from 42% to 56%.

![Win rate by policy](reports/win_rate_by_policy.png)

## The question

Most managers start whoever has the best season average. How many more games would they win with a
proper projection, and does a model add anything over free expert rankings?

## What I found

| 2025 holdout, mixed-skill opponents | Season average | Expert consensus | Model |
|---|---|---|---|
| Win rate over ten weeks | 42.3% | 57.5% | 56.3% |
| Points per week | 92.4 | 104.9 | 103.5 |
| Finished as the league's top scorer | 3.0% | 16.7% | 14.4% |
| Projection error (RMSE, PPR points) | 8.11 | 7.48 | 7.47 |

- **Season averages are a poor way to set a lineup.** The model beat them in all three seasons and
  against every type of opponent.
- **The model matches expert consensus; it does not beat it.** It was slightly ahead in 2024, level
  in 2023 and slightly behind in 2025. Expert rank is also its most important input.
- **Without expert ranks, the model closes about three quarters of the gap** between season averages
  and experts (RMSE 7.58, against 7.97 and 7.46, in 2023-2024). Reproduce this with
  `model.walk_forward(df, [2023, 2024], extras=True)`.
- **One season is mostly noise.** Even a 56% team often has a losing ten-week record. The example
  league in `reports/weekly` finished 5-5 and eighth in scoring. It is league number 0, not one picked
  for its result.

The full tables are in [reports/results.md](reports/results.md).

## Data

Five regular seasons, 2021-2025. Nothing is committed to the repo; `extract` downloads it.

| # | Source | Provides |
|---|---|---|
| 1 | [nflverse](https://github.com/nflverse/nflverse-data) player stats | Weekly box scores and PPR points |
| 2 | Pro-Football-Reference, via nflverse | Snap counts |
| 3 | NFL injury reports, via nflverse | Game status and practice participation |
| 4 | [ffopportunity](https://github.com/ffverse/ffopportunity) | Expected points from each player's usage |
| 5 | [nfldata](https://github.com/nflverse/nfldata) | Schedule, point spreads, game totals |
| 6 | FantasyPros, via [DynastyProcess](https://github.com/dynastyprocess/data) | Weekly and preseason expert rankings |

The sources use three different player ids. They are matched to the NFL's GSIS id through the
DynastyProcess crosswalk, which covers 99.6% of the weekly expert rankings.

## How it works

```
extract  ->  load (MySQL)  ->  model  ->  simulate  ->  report
```

1. **Load.** A player table, seven source tables and two output tables. Nine SQL quality checks
   stop the pipeline if anything is wrong. A SQL view joins the sources into one row per player per
   scheduled game, and keeps weeks a player missed.
2. **Model.** Gradient boosting on 28 inputs: recent form, usage, injuries, matchup, betting lines and
   expert ranks. It is refit before every week using only earlier games. Two more models estimate the
   20th to 80th percentile range.
3. **Simulate.** 1,000 ten-team leagues per season, drafted from the real preseason consensus and
   scored with real results over weeks 5-14. Each league is replayed with the same draft, schedule
   and opponents, changing only the projection our team uses for lineups and waivers.
4. **Report.** Season charts and a one-page summary for each week.

![Week 8 summary](reports/weekly/week_08.png)

### Guarding against leakage

- History features use strictly earlier games. A unit test changes future scores and checks that past
  features do not move.
- Ranking snapshots taken on a Sunday or Monday are rejected.
- Model choices were made on 2023-2024. No model setting was
  chosen using 2025. After the first 2025 score, the only changes were a fix to the range model (tuned
  on 2023-2024), rounded inputs and pinned package versions. The 2025 win rate stayed within 56-57%.

## Run it

Needs Python 3.12+ and Docker (or any MySQL 8 server).

```bash
docker compose up -d --wait
pip install -e .
python -m ffmodel all      # about 10 minutes, downloads about 120 MB
pytest
```

To use another database, set `FF_DB_URL`, for example `mysql+pymysql://user:pass@host:3306/fantasy`.
[sql/04_analysis.sql](sql/04_analysis.sql) has further queries: players due to regress, weekly
consistency, the effect of injury tags, and betting totals against fantasy output.

## Limits

- Win rates come from simulations, not from a league I played in. The 1,000 leagues in a season share
  the same real games, so there are effectively three independent tests, not 3,000.
- Most snapshots are from Fridays, so some Thursday players were ranked after their game. Their ranks
  were no more accurate than Sunday players' ranks, which suggests no leakage.
- Betting lines are closing lines, a little newer than the Friday rankings.
- Opponents follow simple rules, there are no trades, and kickers and defenses are left out.

## Layout

```
sql/            schema, views, quality checks, analysis queries
src/ffmodel/    extract, load, features, model, league, report
tests/          unit tests, no database needed
reports/        charts, weekly pages, results.md
```

Data belongs to its original providers. Code is under the MIT license.
