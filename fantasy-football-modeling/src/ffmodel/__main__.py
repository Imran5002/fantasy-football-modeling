"""Command line entry point: python -m ffmodel [extract|load|model|simulate|report|all]"""
import argparse

import pandas as pd
from sqlalchemy import text

from . import extract, features, league, load, model, report
from .config import DEV_SEASONS, HOLDOUT_SEASON, ROOT, engine

CACHE = ROOT / "data" / "processed"
STEPS = ["extract", "load", "model", "simulate", "report"]


def replace_table(name: str, df: pd.DataFrame) -> None:
    with engine().begin() as conn:
        conn.execute(text(f"DELETE FROM {name}"))
        df.astype(object).where(df.notna(), None).to_sql(name, conn, if_exists="append", index=False,
                                                         chunksize=5000, method="multi")


def main() -> None:
    ap = argparse.ArgumentParser(prog="ffmodel", description=__doc__)
    ap.add_argument("step", choices=STEPS + ["all"])
    ap.add_argument("--leagues", type=int, default=1000, help="simulated leagues per season")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    todo = STEPS if args.step == "all" else [args.step]
    seasons = DEV_SEASONS + [HOLDOUT_SEASON]

    if "extract" in todo:
        print("Extract")
        extract.run()
    if "load" in todo:
        print("Load")
        load.run()
    if "model" in todo:
        print("Model (refits before every week; takes a few minutes)")
        df = features.load()
        proj = model.walk_forward(df, seasons)
        df.to_parquet(CACHE / "features.parquet")
        proj.to_parquet(CACHE / "projections.parquet")
        replace_table("projections", proj[["player_id", "season", "week", "proj_season_avg", "proj_expert",
                                           "proj_model", "proj_low", "proj_high"]].round(2))
        print(model.accuracy(proj).round(3).to_string(index=False))
    if "simulate" in todo:
        print("Simulate")
        pre = pd.read_sql("SELECT * FROM preseason_ranks", engine())
        res = league.simulate(pd.read_parquet(CACHE / "projections.parquet"), pre, seasons, args.leagues)
        replace_table("league_results", res)
        print(league.summarise(res).round(1).to_string(index=False))
    if "report" in todo:
        print("Report")
        eng = engine()
        res = pd.read_sql("SELECT * FROM league_results", eng)
        report.run(pd.read_parquet(CACHE / "features.parquet"), pd.read_parquet(CACHE / "projections.parquet"),
                   pd.read_sql("SELECT * FROM preseason_ranks", eng), res)


if __name__ == "__main__":
    main()
