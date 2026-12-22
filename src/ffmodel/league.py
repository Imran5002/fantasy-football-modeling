"""Simulated head-to-head leagues played with real results.

Ten teams draft from the real preseason consensus, then play ten weekly matchups scored with what
players actually did. One team is ours. The same league (draft, schedule, opponents) is replayed
once per policy, so the only thing that changes is which projection sets our lineup and picks up
free agents. Every team uses the same lineup and waiver rules.
"""
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .config import POSITIONS, SEED, SIM_WEEKS

TEAMS, ROSTER = 10, 13
SLOTS = {0: 1, 1: 2, 2: 2, 3: 1}          # QB, 2 RB, 2 WR, TE (plus one RB/WR/TE flex)
DRAFT_MAX = {0: 2, 1: 6, 2: 6, 3: 2}
MIN_GAIN = 1.0                            # projected points a waiver add must be worth
POLICIES = ["season_avg", "expert", "model"]
OPPONENTS = {"casual": ["season_avg"], "mixed": ["season_avg", "expert"], "expert": ["expert"]}


def best_lineup(ids, pos, proj) -> tuple[list[int], float]:
    """Highest-projected legal lineup. Greedy is optimal with a single flex slot."""
    order = sorted(ids, key=lambda i: -proj[i])
    left, flex, chosen, total = dict(SLOTS), 1, [], 0.0
    for i in order:
        k = pos[i]
        if left[k]:
            left[k] -= 1
        elif flex and k != 0:
            flex -= 1
        else:
            continue
        chosen.append(i)
        total += proj[i]
    return chosen, total


def snake_draft(ecr, sd, pos, rng) -> list[list[int]]:
    """Each team drafts off its own noisy copy of the consensus board."""
    n = len(ecr)
    boards = [list(np.argsort(ecr + rng.normal(0, 0.5 * sd + 0.5, n))) for _ in range(TEAMS)]
    taken, rosters = set(), [[] for _ in range(TEAMS)]
    counts = [dict.fromkeys(SLOTS, 0) for _ in range(TEAMS)]
    for rnd in range(ROSTER):
        for t in range(TEAMS) if rnd % 2 == 0 else reversed(range(TEAMS)):
            need = {k for k, v in SLOTS.items() if counts[t][k] < v}
            missing = sum(SLOTS[k] - counts[t][k] for k in need)
            forced = ROSTER - rnd <= missing       # only starter holes left to fill
            for i in boards[t]:
                k = pos[i]
                if i not in taken and counts[t][k] < DRAFT_MAX[k] and (not forced or k in need):
                    break
            taken.add(i)
            rosters[t].append(int(i))
            counts[t][k] += 1
    return rosters


def schedule(rng, weeks: int) -> list[list[tuple[int, int]]]:
    """Round robin, repeated if there are more weeks than opponents."""
    teams = list(rng.permutation(TEAMS))
    rounds = []
    for _ in range(TEAMS - 1):
        rounds.append([(int(teams[i]), int(teams[-1 - i])) for i in range(TEAMS // 2)])
        teams = [teams[0], teams[-1]] + teams[1:-1]
    return [rounds[w % len(rounds)] for w in range(weeks)]


def waiver_move(roster, rostered, pos, proj, hold, ranked) -> tuple[int, int] | None:
    """Best single add for this week's lineup; drops the bench player with the lowest season average."""
    starters, base = best_lineup(roster, pos, proj)
    bench = [i for i in roster if i not in starters]
    drop = min(bench, key=lambda i: hold[i])
    kept = [i for i in roster if i != drop]
    best, gain = None, MIN_GAIN
    for k in SLOTS:
        add = next((i for i in ranked[k] if i not in rostered), None)
        if add is None:
            continue
        g = best_lineup(kept + [add], pos, proj)[1] - base
        if g >= gain:
            best, gain = add, g
    return None if best is None else (best, drop)


def play(data, policies, rosters, fixtures, log=None) -> tuple[np.ndarray, np.ndarray]:
    """Play one league. `policies[t]` names the projection team t uses. Returns wins and points."""
    rosters = [list(r) for r in rosters]
    rostered = {i for r in rosters for i in r}
    wins, points = np.zeros(TEAMS), np.zeros(TEAMS)
    pos = data["pos"]
    for w, games in enumerate(fixtures):
        hold, actual = data["hold"][w], data["actual"][w]
        # worst record picks first, as in most leagues
        for t in sorted(range(TEAMS), key=lambda t: (wins[t], points[t])):
            move = waiver_move(rosters[t], rostered, pos, data["proj"][policies[t]][w], hold,
                               data["ranked"][policies[t]][w])
            if move:
                add, drop = move
                rosters[t][rosters[t].index(drop)] = add
                rostered.add(add)
                rostered.remove(drop)
            if log is not None:
                log.append((w, t, move, list(rosters[t]),
                            best_lineup(rosters[t], pos, data["proj"][policies[t]][w])[0]))
        score = [sum(actual[i] for i in best_lineup(rosters[t], pos, data["proj"][policies[t]][w])[0])
                 for t in range(TEAMS)]
        points += score
        for a, b in games:
            wins[a] += 0.5 if score[a] == score[b] else score[a] > score[b]
            wins[b] += 0.5 if score[a] == score[b] else score[b] > score[a]
    return wins, points


def season_data(proj: pd.DataFrame, preseason: pd.DataFrame, season: int) -> dict:
    """Dense week-by-player arrays (as lists, which are faster than numpy for scalar access)."""
    p = proj[proj.season == season]
    names = p.drop_duplicates("player_id").set_index("player_id")
    ids = list(names.index)
    pos = [POSITIONS.index(x) for x in names.position]
    out_status = p.report_status.isin(["Out", "Doubtful"])

    def grid(col, zero_out=False):
        v = p.assign(v=p[col].where(~out_status, 0) if zero_out else p[col])
        return v.pivot(index="week", columns="player_id", values="v").reindex(columns=ids)

    data = {"ids": ids, "names": names.full_name.tolist(), "pos": pos, "proj": {}, "ranked": {},
            "last_team": p.sort_values("week").groupby("player_id").team.last().reindex(ids).tolist()}
    data["actual"] = grid("ppr_points").reindex(SIM_WEEKS).fillna(0).values.tolist()
    data["hold"] = grid("proj_season_avg").ffill().reindex(SIM_WEEKS).fillna(0).values.tolist()
    for pol in POLICIES:
        # no row = bye week; ruled-out players are public knowledge, so every policy benches them
        a = grid(f"proj_{pol}", zero_out=True).reindex(SIM_WEEKS).fillna(0).values
        data["proj"][pol] = a.tolist()
        data["ranked"][pol] = [{k: [int(i) for i in np.argsort(-row) if pos[i] == k and row[i] > 0]
                                for k in SLOTS} for row in a]
    pre = preseason[preseason.season == season].set_index("player_id").reindex(ids)
    data["ecr"] = pre.overall_ecr.fillna(9999).to_numpy(float)
    data["ecr_sd"] = pre.ecr_sd.fillna(0).to_numpy(float)
    return data


def make_league(data, season: int, league_no: int):
    rng = np.random.default_rng([SEED, season, league_no])
    rosters = snake_draft(data["ecr"], data["ecr_sd"], data["pos"], rng)
    return rng, rosters, schedule(rng, len(SIM_WEEKS)), int(rng.integers(TEAMS))


def _season(args) -> list[tuple]:
    data, season, league_nos = args
    rows = []
    for no in league_nos:
        rng, rosters, fixtures, me = make_league(data, season, no)
        picks = rng.integers(0, 1000, TEAMS)
        for opp, choices in OPPONENTS.items():
            field = [choices[x % len(choices)] for x in picks]
            for pol in POLICIES:
                wins, pts = play(data, field[:me] + [pol] + field[me + 1:], rosters, fixtures)
                rows.append((season, opp, pol, no, me + 1, wins[me], len(SIM_WEEKS), round(pts[me], 2),
                             int((pts > pts[me]).sum()) + 1))
    return rows


def simulate(proj: pd.DataFrame, preseason: pd.DataFrame, seasons, leagues: int = 1000) -> pd.DataFrame:
    jobs = []
    for s in seasons:
        data = season_data(proj, preseason, s)
        jobs += [(data, s, list(range(leagues))[k::4]) for k in range(4)]
    with ProcessPoolExecutor() as ex:
        rows = [r for part in ex.map(_season, jobs) for r in part]
    return pd.DataFrame(rows, columns=["season", "opponents", "policy", "league_no", "draft_slot", "wins",
                                       "games", "points_for", "points_rank"])


def summarise(res: pd.DataFrame) -> pd.DataFrame:
    g = res.groupby(["season", "opponents", "policy"])
    return pd.DataFrame({"win_pct": 100 * g.wins.sum() / g.games.sum(),
                         "points_per_week": g.points_for.sum() / g.games.sum(),
                         "pct_league_high_points": 100 * g.points_rank.apply(lambda s: (s == 1).mean()),
                         "leagues": g.size()}).reset_index()
