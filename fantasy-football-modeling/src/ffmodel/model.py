"""Weekly projections: two baselines and a gradient boosting model, scored walk-forward."""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .config import SEED
from .features import EXPERT_FEATURES, FEATURES

# Fantasy-relevant ranks for scoring accuracy, set by the pre-game expert rank
STARTABLE = {"QB": 24, "RB": 48, "WR": 60, "TE": 24}
NO_EXPERT = [f for f in FEATURES if f not in EXPERT_FEATURES]


def gbm(**kw):
    p = dict(max_iter=250, learning_rate=0.03, max_leaf_nodes=15, min_samples_leaf=80,
             l2_regularization=5.0, max_features=0.5, early_stopping=False, random_state=SEED)
    return HistGradientBoostingRegressor(**{**p, **kw})


def ridge():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), RidgeCV(np.logspace(0, 4, 9)))


def fit_rank_curve(train: pd.DataFrame) -> dict:
    """Average points scored at each weekly expert rank, forced to fall as rank gets worse."""
    ranked = train[train.pos_rank.notna()]
    return {pos: IsotonicRegression(increasing=False, out_of_bounds="clip").fit(g.pos_rank, g.ppr_points)
            for pos, g in ranked.groupby("position")}


def apply_rank_curve(curve: dict, df: pd.DataFrame) -> pd.Series:
    out = pd.Series(0.0, index=df.index)       # unranked = experts expect nothing
    for pos, iso in curve.items():
        m = (df.position == pos) & df.pos_rank.notna()
        if m.any():
            # a sliver of raw rank keeps the order inside flat isotonic steps
            out[m] = iso.predict(df.loc[m, "pos_rank"]) - 1e-3 * df.loc[m, "pos_rank"]
    return out


def walk_forward(df: pd.DataFrame, seasons: list[int], extras: bool = False) -> pd.DataFrame:
    """Refit before every week on everything that had already happened, then predict that week."""
    t = df.season * 100 + df.week
    out = []
    for now in sorted(t[df.season.isin(seasons)].unique()):
        train, test = df[t < now], df[t == now]
        p = test[["player_id", "full_name", "position", "team", "opponent", "season", "week",
                  "ppr_points", "played", "report_status", "pos_rank"]].copy()
        X, y, Z = train[FEATURES], train.ppr_points, test[FEATURES]
        p["proj_season_avg"] = test.season_ppg.fillna(0)
        p["proj_last3"] = test.last3_ppg.fillna(0)
        p["proj_expert"] = apply_rank_curve(fit_rank_curve(train), test)
        p["proj_model"] = gbm().fit(X, y).predict(Z)
        # quantile loss needs a faster schedule: gradients are tiny, so slow settings underfit
        low, high = (gbm(loss="quantile", quantile=q, max_iter=300, learning_rate=0.1).fit(X, y).predict(Z)
                     for q in (0.2, 0.8))
        p["proj_low"], p["proj_high"] = np.minimum(low, high), np.maximum(low, high)
        if extras:
            p["proj_ridge"] = ridge().fit(X, y).predict(Z)
            p["proj_no_expert"] = gbm().fit(train[NO_EXPERT], y).predict(test[NO_EXPERT])
        out.append(p)
    return pd.concat(out, ignore_index=True)


def startable(p: pd.DataFrame) -> pd.DataFrame:
    """Players a manager would actually consider, chosen before kickoff."""
    return p[(p.pos_rank <= p.position.map(STARTABLE)) & ~p.report_status.isin(["Out", "Doubtful"])]


def accuracy(p: pd.DataFrame) -> pd.DataFrame:
    s = startable(p)
    rows = []
    for c in [c for c in p if c.startswith("proj_") and c not in ("proj_low", "proj_high")]:
        err = s[c] - s.ppr_points
        rho = s.groupby(["season", "week", "position"]).apply(
            lambda g, c=c: g[c].corr(g.ppr_points, method="spearman"), include_groups=False).mean()
        rows.append({"projection": c[5:], "mae": err.abs().mean(), "rmse": (err ** 2).mean() ** 0.5,
                     "rank_corr": rho, "n": len(s)})
    return pd.DataFrame(rows)


def interval_coverage(p: pd.DataFrame) -> float:
    s = startable(p)
    return s.ppr_points.between(s.proj_low, s.proj_high).mean()
