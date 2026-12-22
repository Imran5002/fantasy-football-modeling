"""Paths, database URL and the few constants shared between modules."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
SQL = ROOT / "sql"
REPORTS = ROOT / "reports"

SEASONS = [2021, 2022, 2023, 2024, 2025]
DEV_SEASONS = [2023, 2024]   # model design decisions were made on these
HOLDOUT_SEASON = 2025        # scored once, after the design was fixed
POSITIONS = ["QB", "RB", "WR", "TE"]
SIM_WEEKS = list(range(5, 15))  # ten head-to-head weeks; expert ranks exist for all of them
SEED = 2026

DB_URL = os.environ.get("FF_DB_URL", "mysql+pymysql://ff:ff@127.0.0.1:3306/fantasy")


def engine():
    from sqlalchemy import create_engine

    return create_engine(DB_URL)
