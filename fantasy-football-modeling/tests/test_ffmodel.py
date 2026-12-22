"""Unit tests on small synthetic inputs. No database or downloads needed."""
import numpy as np
import pandas as pd

from ffmodel import league
from ffmodel.features import ROLLED, add_defense, add_player_history
from ffmodel.load import snapshot_week
from ffmodel.model import apply_rank_curve, fit_rank_curve


def panel(points, played=None, season=2024):
    n = len(points)
    df = pd.DataFrame({"player_id": "a", "season": season, "week": range(1, n + 1),
                       "played": played or [1] * n, "ppr_points": points})
    for c in ROLLED:
        if c != "ppr_points":
            df[c] = 1.0
    return df


def test_history_only_uses_earlier_weeks():
    out = add_player_history(panel([10.0, 20.0, 30.0]))
    assert np.isnan(out.season_ppg[0])
    assert out.season_ppg[1:].tolist() == [10, 15]


def test_changing_the_future_does_not_change_the_past():
    a = add_player_history(panel([10.0, 20.0, 30.0, 40.0]))
    b = add_player_history(panel([10.0, 20.0, 99.0, 0.0]))
    cols = ["season_ppg", "last3_ppg", "ppr_points_ewm", "games_played"]
    pd.testing.assert_frame_equal(a.loc[:2, cols], b.loc[:2, cols])


def test_missed_week_does_not_lower_the_average():
    out = add_player_history(panel([10.0, 0.0, 30.0], played=[1, 0, 1]))
    assert out.season_ppg[2] == 10
    assert out.weeks_since_played[2] == 2


def test_defense_rating_excludes_current_week():
    d = pd.DataFrame([(2024, w, t, "RB", v) for w in range(1, 5) for t, v in [("X", 30.0), ("Y", 10.0)]],
                     columns=["season", "week", "defense", "position", "points_allowed"])
    d.loc[(d.week == 4) & (d.defense == "X"), "points_allowed"] = 500
    df = pd.DataFrame({"season": 2024, "week": [4], "opponent": "X", "position": "RB"})
    assert add_defense(df, d).opp_allowed[0] == 10


def test_sunday_snapshots_are_rejected():
    games = pd.DataFrame({"season": 2024, "week": 5,
                          "game_date": pd.to_datetime(["2024-10-03", "2024-10-06", "2024-10-07"])})
    dates = pd.Series(pd.to_datetime(["2024-10-04", "2024-10-06", "2024-10-07"]))
    assert snapshot_week(dates, games).scrape_date.dt.day.tolist() == [4]


def test_rank_curve_falls_with_rank_and_zeroes_unranked():
    rng = np.random.default_rng(0)
    r = np.tile(np.arange(1, 41), 20)
    train = pd.DataFrame({"position": "WR", "pos_rank": r, "ppr_points": 20 - r / 3 + rng.normal(0, 3, len(r))})
    test = pd.DataFrame({"position": "WR", "pos_rank": [1, 10, 40, np.nan]})
    p = apply_rank_curve(fit_rank_curve(train), test)
    assert p[0] > p[1] > p[2] > 0 and p[3] == 0


def test_lineup_is_legal_and_optimal():
    #      QB  QB  RB  RB  RB  WR  WR  WR  TE  TE
    pos = [0, 0, 1, 1, 1, 2, 2, 2, 3, 3]
    proj = [20, 25, 10, 9, 8, 12, 11, 7, 6, 5]
    ids, total = league.best_lineup(range(10), pos, proj)
    assert sorted(ids) == [1, 2, 3, 4, 5, 6, 8]    # RB3 beats WR3 for the flex
    assert total == 81


def test_schedule_is_a_round_robin():
    fx = league.schedule(np.random.default_rng(1), 9)
    assert all(sorted(sum(wk, ())) == list(range(10)) for wk in fx)
    assert len({frozenset(g) for wk in fx for g in wk}) == 45


def test_draft_gives_every_team_a_legal_unique_roster():
    pos = [i % 4 for i in range(400)]
    rosters = league.snake_draft(np.arange(400.0), np.ones(400), pos, np.random.default_rng(2))
    picked = [i for r in rosters for i in r]
    assert len(set(picked)) == len(picked) == 130
    for r in rosters:
        n = [sum(pos[i] == k for i in r) for k in range(4)]
        assert all(n[k] >= league.SLOTS[k] and n[k] <= league.DRAFT_MAX[k] for k in range(4))
