"""Download the raw files. Existing files are kept, so re-runs are free."""
import shutil
import urllib.request

from .config import RAW, SEASONS

NFLVERSE = "https://github.com/nflverse/nflverse-data/releases/download"
FFOPP = "https://github.com/ffverse/ffopportunity/releases/download/latest-data"
GITHUB_RAW = "https://raw.githubusercontent.com"


def sources() -> dict[str, str]:
    """Local file name -> URL."""
    files = {}
    for y in SEASONS:
        files[f"stats_{y}.csv"] = f"{NFLVERSE}/stats_player/stats_player_week_{y}.csv"
        files[f"snaps_{y}.csv"] = f"{NFLVERSE}/snap_counts/snap_counts_{y}.csv"
        files[f"injuries_{y}.csv"] = f"{NFLVERSE}/injuries/injuries_{y}.csv"
        files[f"expected_{y}.csv"] = f"{FFOPP}/ep_weekly_{y}.csv"
    files["games.csv"] = f"{GITHUB_RAW}/nflverse/nfldata/master/data/games.csv"
    dp = f"{GITHUB_RAW}/dynastyprocess/data/master/files"
    files["player_ids.csv"] = f"{dp}/db_playerids.csv"
    files["expert_ranks.parquet"] = f"{dp}/db_fpecr.parquet"
    return files


def run() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in sources().items():
        path = RAW / name
        if path.exists():
            continue
        print(f"  downloading {name}")
        tmp = path.with_suffix(".part")
        with urllib.request.urlopen(url, timeout=300) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        tmp.rename(path)
