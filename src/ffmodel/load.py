"""Clean the raw files, map every source to one player id, and load MySQL."""
import pandas as pd
from sqlalchemy import text

from .config import POSITIONS, RAW, SEASONS, SQL, engine

# FantasyPros and older files use different team codes from nflverse
TEAM_FIX = {"JAC": "JAX", "LAR": "LA", "GBP": "GB", "KCC": "KC", "LVR": "LV", "NEP": "NE",
            "NOS": "NO", "SFO": "SF", "TBB": "TB", "FA": None, "OAK": "LV", "SD": "LAC", "STL": "LA"}
WEEKLY_PAGES = {"/nfl/rankings/qb.php": "QB", "/nfl/rankings/ppr-rb.php": "RB",
                "/nfl/rankings/ppr-wr.php": "WR", "/nfl/rankings/ppr-te.php": "TE"}
PRESEASON_PAGE = "/nfl/rankings/ppr-cheatsheets.php"


def read_years(prefix: str, **kw) -> pd.DataFrame:
    return pd.concat([pd.read_csv(RAW / f"{prefix}_{y}.csv", low_memory=False, **kw) for y in SEASONS],
                     ignore_index=True)


def clean_games() -> pd.DataFrame:
    g = pd.read_csv(RAW / "games.csv")
    g = g[g.season.isin(SEASONS) & (g.game_type == "REG")]
    sides = []
    for side, other, sign in [("home", "away", 1), ("away", "home", -1)]:
        sides.append(pd.DataFrame({
            "season": g.season, "week": g.week, "team": g[f"{side}_team"], "opponent": g[f"{other}_team"],
            "game_date": pd.to_datetime(g.gameday), "is_home": side == "home",
            # spread_line is quoted as "home team favored by"
            "team_spread": sign * g.spread_line, "total_line": g.total_line,
        }))
    out = pd.concat(sides, ignore_index=True)
    out["implied_points"] = (out.total_line + out.team_spread) / 2
    return out


def clean_players(ids: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Players from the id crosswalk, plus anyone with a box score the crosswalk has missed."""
    a = ids[ids.gsis_id.notna() & ids.position.isin(POSITIONS)].drop_duplicates("gsis_id")
    a = pd.DataFrame({"player_id": a.gsis_id, "pfr_id": a.pfr_id, "fantasypros_id": a.fantasypros_id,
                      "full_name": a.name, "position": a.position, "birthdate": a.birthdate,
                      "draft_overall": pd.to_numeric(a.draft_ovr, errors="coerce")})
    b = stats[~stats.player_id.isin(a.player_id)].drop_duplicates("player_id")
    b = pd.DataFrame({"player_id": b.player_id, "full_name": b.player_display_name, "position": b.position})
    out = pd.concat([a, b], ignore_index=True)
    out.loc[out.fantasypros_id.duplicated(), "fantasypros_id"] = None
    out.loc[out.pfr_id.duplicated(), "pfr_id"] = None
    return out


def clean_stats(raw: pd.DataFrame) -> pd.DataFrame:
    out = raw.rename(columns={"opponent_team": "opponent", "attempts": "pass_attempts",
                              "passing_interceptions": "interceptions", "fantasy_points_ppr": "ppr_points"})
    lost = out[["rushing_fumbles_lost", "receiving_fumbles_lost", "sack_fumbles_lost"]].sum(axis=1)
    cols = ["player_id", "season", "week", "team", "opponent", "pass_attempts", "passing_yards", "passing_tds",
            "interceptions", "carries", "rushing_yards", "rushing_tds", "targets", "receptions",
            "receiving_yards", "receiving_tds", "fumbles_lost", "target_share", "air_yards_share", "ppr_points"]
    return out.assign(fumbles_lost=lost)[cols]


def snapshot_week(dates: pd.Series, games: pd.DataFrame) -> pd.DataFrame:
    """Match each ranking snapshot to the week it was published for.

    A snapshot belongs to the first week whose last game is on or after it, and must fall within
    three days of that week's opener. Sunday and Monday snapshots are rejected as post-kickoff.
    """
    wk = games.groupby(["season", "week"]).game_date.agg(["min", "max"]).reset_index().sort_values("max")
    d = pd.DataFrame({"scrape_date": sorted(dates.unique())})
    d["scrape_date"] = pd.to_datetime(d.scrape_date).astype(wk["max"].dtype)
    d = pd.merge_asof(d, wk, left_on="scrape_date", right_on="max", direction="forward").dropna(subset=["week"])
    ok = (d.scrape_date >= d["min"] - pd.Timedelta(days=3)) & ~d.scrape_date.dt.dayofweek.isin([6, 0])
    return d.loc[ok, ["scrape_date", "season", "week"]].astype({"season": int, "week": int})


def clean_ranks(players: pd.DataFrame, games: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    r = pd.read_parquet(RAW / "expert_ranks.parquet",
                        columns=["fp_page", "id", "pos", "tm", "ecr", "sd", "scrape_date"])
    r["scrape_date"] = pd.to_datetime(r.scrape_date).astype(games.game_date.dtype)
    r["team"] = r.tm.replace(TEAM_FIX)
    r = r.merge(players[["fantasypros_id", "player_id"]].dropna(), left_on="id", right_on="fantasypros_id")
    r = r.rename(columns={"sd": "ecr_sd"})

    w = r[r.fp_page.isin(WEEKLY_PAGES)]
    w = w.merge(snapshot_week(w.scrape_date, games), on="scrape_date")
    w = w.sort_values("scrape_date").drop_duplicates(["player_id", "season", "week"], keep="last")
    w["pos_rank"] = w.groupby(["season", "week", "fp_page"]).ecr.rank(method="first").astype(int)
    weekly = w[["player_id", "season", "week", "team", "scrape_date", "ecr", "ecr_sd", "pos_rank"]]

    p = r[(r.fp_page == PRESEASON_PAGE) & r.pos.isin(POSITIONS)]
    kept = []
    for season, kickoff in games.groupby("season").game_date.min().items():
        s = p[(p.scrape_date < kickoff) & (p.scrape_date > kickoff - pd.Timedelta(days=21))]
        kept.append(s[s.scrape_date == s.scrape_date.max()].assign(season=season))
    pre = pd.concat(kept).drop_duplicates(["player_id", "season"]).rename(columns={"ecr": "overall_ecr"})
    return weekly, pre[["player_id", "season", "team", "scrape_date", "overall_ecr", "ecr_sd"]]


def run_script(conn, name: str) -> None:
    lines = [ln.split("-- ")[0] for ln in (SQL / name).read_text().splitlines()]
    for stmt in "\n".join(lines).split(";"):
        if stmt.strip():
            conn.execute(text(stmt))


def quality_checks(conn) -> pd.DataFrame:
    lines = [ln.split("-- ")[0] for ln in (SQL / "03_quality_checks.sql").read_text().splitlines()]
    rows = [conn.execute(text(s)).one() for s in "\n".join(lines).split(";") if s.strip()]
    return pd.DataFrame(rows, columns=["check", "bad_rows"]).astype({"bad_rows": int})


def run() -> None:
    games = clean_games()
    raw = read_years("stats")
    raw = raw[(raw.season_type == "REG") & raw.position.isin(POSITIONS + ["FB"])]
    raw = raw.assign(position=raw.position.replace("FB", "RB"))
    players = clean_players(pd.read_csv(RAW / "player_ids.csv", dtype=str), raw)
    known = set(players.player_id)
    stats = clean_stats(raw)

    snaps = read_years("snaps")
    snaps = snaps[snaps.game_type == "REG"].merge(
        players[["pfr_id", "player_id"]].dropna(), left_on="pfr_player_id", right_on="pfr_id")
    snaps = snaps.rename(columns={"offense_snaps": "snaps", "offense_pct": "snap_pct"})
    snaps = snaps[["player_id", "season", "week", "snaps", "snap_pct"]].drop_duplicates(["player_id", "season", "week"])

    inj = read_years("injuries")
    inj = inj[(inj.game_type == "REG") & inj.gsis_id.isin(known)].rename(
        columns={"gsis_id": "player_id", "report_primary_injury": "injury"})
    inj["injury"] = inj.injury.fillna(inj.practice_primary_injury).str.strip().str.lower().str[:60]
    inj["report_status"] = inj.report_status.where(inj.report_status.isin(["Out", "Doubtful", "Questionable"]))
    inj["practice_status"] = inj.practice_status.str.strip().str[:60]
    inj = inj[["player_id", "season", "week", "injury", "report_status", "practice_status"]]
    inj = inj.drop_duplicates(["player_id", "season", "week"], keep="last")

    xp = read_years("expected")
    xp = xp[xp.player_id.isin(known) & (xp.week <= 18)].rename(columns={"total_fantasy_points_exp": "xppr_points"})
    xp = xp[["player_id", "season", "week", "xppr_points"]].drop_duplicates(["player_id", "season", "week"])

    weekly, pre = clean_ranks(players, games)

    tables = {"players": players, "games": games, "player_stats": stats, "snap_counts": snaps,
              "injuries": inj, "expected_points": xp, "expert_ranks": weekly, "preseason_ranks": pre}
    eng = engine()
    with eng.begin() as conn:
        run_script(conn, "01_schema.sql")
        for name, df in tables.items():
            df.astype(object).where(df.notna(), None).to_sql(
                name, conn, if_exists="append", index=False, chunksize=5000, method="multi")
            print(f"  {name:<16}{len(df):>8,} rows")
        run_script(conn, "02_views.sql")
    with eng.connect() as conn:
        checks = quality_checks(conn)
    print(checks.to_string(index=False))
    if (checks.bad_rows != 0).any():
        raise SystemExit("Data quality checks failed")
