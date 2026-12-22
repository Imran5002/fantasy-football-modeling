"""Turn v_player_week into a model matrix that only uses information available before kickoff."""
import numpy as np
import pandas as pd

from .config import POSITIONS, engine

KEYS = ["player_id", "season", "week"]
ROLLED = ["ppr_points", "xppr_points", "snap_pct", "target_share", "targets", "carries", "pass_attempts"]
STATUS = {"Questionable": 1, "Doubtful": 2, "Out": 3}

FEATURES = (
    ["pos_code", "week", "is_home", "team_spread", "total_line", "implied_points", "opp_allowed",
     "age", "draft_overall", "preseason_ecr", "ecr", "ecr_sd", "pos_rank",
     "status_code", "practice_code", "weeks_since_played", "games_played",
     "season_ppg", "prev_season_ppg", "last3_ppg", "points_sd"]
    + [f"{c}_ewm" for c in ROLLED]
)
EXPERT_FEATURES = ["ecr", "ecr_sd", "pos_rank", "preseason_ecr"]


def practice_code(s: pd.Series) -> pd.Series:
    low = s.fillna("").str.lower()
    return pd.Series(np.select([low.str.startswith("did not"), low.str.startswith("limited"),
                                low.str.startswith("full")], [3, 2, 1], 0), index=s.index)


def add_player_history(df: pd.DataFrame) -> pd.DataFrame:
    """Per-player history, always shifted so week w sees weeks < w only.

    Rolling form counts games played, so a bye or an injury week does not drag the average down.
    """
    df = df.sort_values(KEYS).reset_index(drop=True)
    played = df[df.played == 1].copy()
    by_player = played.groupby("player_id")
    # Values *including* the game on that row. They are shifted onto later weeks below.
    for c in ROLLED:
        filled = played[c].fillna(0)
        played[f"{c}_ewm"] = filled.groupby(played.player_id).transform(
            lambda s: s.ewm(halflife=4, min_periods=1).mean())
    played["last3_ppg"] = by_player.ppr_points.transform(lambda s: s.rolling(3, min_periods=1).mean())
    played["points_sd"] = by_player.ppr_points.transform(lambda s: s.rolling(12, min_periods=4).std())
    in_season = played.groupby(["player_id", "season"]).ppr_points
    played["season_ppg"] = in_season.transform(lambda s: s.expanding().mean())
    played["games_played"] = in_season.cumcount() + 1
    played["t"] = played.season * 100 + played.week

    hist = [f"{c}_ewm" for c in ROLLED] + ["last3_ppg", "points_sd"]
    left = df.assign(t=df.season * 100 + df.week).sort_values("t")
    right = played.sort_values("t")
    # allow_exact_matches=False is the leakage guard: strictly earlier games only
    left = pd.merge_asof(left, right[["player_id", "t"] + hist], on="t", by="player_id",
                         allow_exact_matches=False)
    left = pd.merge_asof(
        left, right[["player_id", "season", "t", "season_ppg", "games_played"]].assign(last_week=right.week),
        on="t", by=["player_id", "season"], allow_exact_matches=False)
    left["weeks_since_played"] = left.week - left.last_week
    left["games_played"] = left.games_played.fillna(0)

    prev = played.groupby(["player_id", "season"]).ppr_points.mean().rename("prev_season_ppg").reset_index()
    prev["season"] += 1
    return left.merge(prev, on=["player_id", "season"], how="left").drop(columns=["t", "last_week"])


def add_defense(df: pd.DataFrame, defense: pd.DataFrame) -> pd.DataFrame:
    """Points the opponent has allowed to the position, relative to league average, last 8 games."""
    d = defense.sort_values(["defense", "position", "season", "week"]).copy()
    league = d.groupby(["season", "week", "position"]).points_allowed.transform("mean")
    d["rel"] = d.points_allowed - league
    d["opp_allowed"] = d.groupby(["defense", "position"]).rel.transform(
        lambda s: s.rolling(8, min_periods=3).mean())
    d["t"] = d.season * 100 + d.week
    left = df.assign(t=df.season * 100 + df.week).sort_values("t")
    out = pd.merge_asof(left, d.sort_values("t")[["t", "defense", "position", "opp_allowed"]], on="t",
                        left_by=["opponent", "position"], right_by=["defense", "position"],
                        allow_exact_matches=False)
    return out.drop(columns=["t", "defense"])


def build(df: pd.DataFrame, defense: pd.DataFrame) -> pd.DataFrame:
    df = add_defense(add_player_history(df), defense)
    df["pos_code"] = df.position.map({p: i for i, p in enumerate(POSITIONS)})
    df["status_code"] = df.report_status.map(STATUS).fillna(0)
    df["practice_code"] = practice_code(df.practice_status)
    df["age"] = (pd.to_datetime(df.game_date) - pd.to_datetime(df.birthdate)).dt.days / 365.25
    # rounding removes floating-point noise that could otherwise flip a tree split between runs
    df[FEATURES] = df[FEATURES].astype(float).round(6)
    # Relevant pool: ranked by experts this week, or on the field in the last three weeks
    keep = df.ecr.notna() | (df.weeks_since_played <= 3)
    return df[keep].sort_values(KEYS).reset_index(drop=True)


def load() -> pd.DataFrame:
    eng = engine()
    df = pd.read_sql("SELECT * FROM v_player_week", eng)
    num = df.columns.difference(["player_id", "full_name", "position", "birthdate", "team", "opponent",
                                 "game_date", "report_status", "practice_status"])
    df[num] = df[num].apply(pd.to_numeric)
    defense = pd.read_sql("SELECT * FROM v_defense_week", eng)
    defense["points_allowed"] = pd.to_numeric(defense.points_allowed)
    return build(df, defense)
