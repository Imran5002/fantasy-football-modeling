"""Matplotlib output: season-level results and a one-page summary for each week."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance

from . import league
from .config import DEV_SEASONS, HOLDOUT_SEASON, REPORTS, SIM_WEEKS
from .features import FEATURES
from .model import accuracy, gbm, startable

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
COLOR = {"model": "#257de0", "expert": "#f47230", "season_avg": "#00b894"}
LABEL = {"model": "Model", "expert": "Expert consensus", "season_avg": "Season average"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
    "axes.edgecolor": GRID, "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "xtick.major.size": 0, "ytick.major.size": 0, "axes.axisbelow": True,
    "legend.frameon": False, "figure.dpi": 100, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def heading(fig, title, sub, y=0.98, x=0.02):
    fig.text(x, y, title, fontsize=14, fontweight="bold", va="top")
    fig.text(x, y - 0.32 / fig.get_figheight(), sub, fontsize=10, color=MUTED, va="top")


def win_rate_chart(summary: pd.DataFrame) -> None:
    s = summary[summary.opponents == "mixed"].pivot(index="season", columns="policy", values="win_pct")
    fig, ax = plt.subplots(figsize=(9, 4.6))
    w = 0.26
    for j, pol in enumerate(league.POLICIES):
        x = np.arange(len(s)) + (j - 1) * (w + 0.02)
        ax.bar(x, s[pol], w, color=COLOR[pol], label=LABEL[pol])
        for xi, v in zip(x, s[pol]):
            ax.text(xi, v + 0.8, f"{v:.0f}%", ha="center", fontsize=9)
    ax.axhline(50, color=MUTED, lw=1, ls=(0, (4, 3)))
    ax.set_xticks(range(len(s)), [f"{y} holdout" if y == HOLDOUT_SEASON else str(y) for y in s.index])
    ax.set_ylim(0, 75)
    ax.yaxis.set_visible(False)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(-0.01, 1.04))
    heading(fig, "Head-to-head win rate by how the lineup was chosen",
            f"{int(summary.leagues.iloc[0]):,} simulated ten-team leagues per season, ten weeks each, "
            "mixed-skill opponents. Dashed line = 50%.", y=1.02)
    fig.subplots_adjust(top=0.86)
    fig.savefig(REPORTS / "win_rate_by_policy.png")
    plt.close(fig)


def accuracy_chart(proj: pd.DataFrame) -> None:
    p = proj[proj.season == HOLDOUT_SEASON]
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.9), sharex=True)
    for ax, pos in zip(axes, ["QB", "RB", "WR", "TE"]):
        a = accuracy(p[p.position == pos]).set_index("projection").rmse
        for i, pol in enumerate(league.POLICIES):
            ax.barh(i, a[pol], 0.62, color=COLOR[pol])
            ax.text(a[pol] + 0.15, i, f"{a[pol]:.1f}", va="center", fontsize=9)
        ax.set_yticks(range(3), [LABEL[x] for x in league.POLICIES] if pos == "QB" else [""] * 3)
        ax.tick_params(axis="y", colors=INK)
        ax.xaxis.set_visible(False)
        ax.set_xlim(0, 10)
        ax.set_title(pos)
    heading(fig, f"Projection error by position, {HOLDOUT_SEASON} holdout",
            "Typical miss in PPR points (RMSE, lower is better) for startable players", y=1.12)
    fig.subplots_adjust(top=0.82, wspace=0.12)
    fig.savefig(REPORTS / "projection_error.png")
    plt.close(fig)


NAMES = {"ecr": "Expert rank (average)", "pos_rank": "Expert rank (order)", "ecr_sd": "Expert disagreement",
         "preseason_ecr": "Preseason rank", "xppr_points_ewm": "Recent expected points",
         "ppr_points_ewm": "Recent points", "snap_pct_ewm": "Recent snap share",
         "season_ppg": "Season points per game", "implied_points": "Vegas implied team points",
         "target_share_ewm": "Recent target share", "targets_ewm": "Recent targets",
         "carries_ewm": "Recent carries", "pass_attempts_ewm": "Recent pass attempts",
         "last3_ppg": "Last three games", "prev_season_ppg": "Last season points per game",
         "opp_allowed": "Opponent vs position", "total_line": "Vegas game total",
         "practice_code": "Practice participation", "status_code": "Injury status", "week": "Week",
         "points_sd": "Week-to-week volatility", "age": "Age", "draft_overall": "Draft pick",
         "pos_code": "Position", "team_spread": "Point spread", "is_home": "Home game",
         "games_played": "Games played", "weeks_since_played": "Weeks since last game"}


def importance_chart(df: pd.DataFrame) -> pd.Series:
    train, test = df[df.season < HOLDOUT_SEASON], startable(df[df.season == HOLDOUT_SEASON])
    m = gbm().fit(train[FEATURES], train.ppr_points)
    r = permutation_importance(m, test[FEATURES], test.ppr_points, n_repeats=10, random_state=0,
                               scoring="neg_root_mean_squared_error")
    imp = pd.Series(r.importances_mean, FEATURES).sort_values()
    top = imp.tail(10)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh([NAMES[i] for i in top.index], top, 0.62, color=COLOR["model"])
    for i, v in enumerate(top):
        ax.text(v + top.max() * 0.01, i, f"{v:.3f}", va="center", fontsize=9)
    ax.tick_params(axis="y", colors=INK)
    ax.xaxis.set_visible(False)
    heading(fig, "What the model relies on",
            f"Increase in RMSE when each input is shuffled, {HOLDOUT_SEASON} startable players", y=1.02)
    fig.subplots_adjust(top=0.88)
    fig.savefig(REPORTS / "feature_importance.png")
    plt.close(fig)
    return imp


def matchup(ax, x, ours, theirs):
    ax.plot(x, theirs, color=COLOR["season_avg"], lw=2, marker="o", ms=5, label="League average")
    ax.plot(x, ours, color=COLOR["model"], lw=2, marker="o", ms=5, label="Our team")


def weekly_reports(proj: pd.DataFrame, preseason: pd.DataFrame, league_no: int = 0) -> str:
    """One page per week for a single league. League 0 is used as drawn, not picked for its result."""
    season = HOLDOUT_SEASON
    data = league.season_data(proj, preseason, season)
    rng, rosters, fixtures, me = league.make_league(data, season, league_no)
    picks = rng.integers(0, 1000, league.TEAMS)
    field = [league.OPPONENTS["mixed"][x % 2] for x in picks]
    field[me] = "model"
    log = []
    league.play(data, field, rosters, fixtures, log)
    log = {(w, t): rest for w, t, *rest in log}
    actual = np.array(data["actual"])
    scores = np.array([[actual[w][log[w, t][2]].sum() for t in range(league.TEAMS)]
                       for w in range(len(SIM_WEEKS))])
    out = REPORTS / "weekly"
    out.mkdir(exist_ok=True)
    record = [0, 0, 0]

    for w, week in enumerate(SIM_WEEKS):
        move, roster, lineup = log[w, me]
        opp = next(b if a == me else a for a, b in fixtures[w] if me in (a, b))
        wk = proj[(proj.season == season) & (proj.week == week)].set_index("player_id")
        active = set(wk.team)
        fig = plt.figure(figsize=(12, 7.2))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.35, 1], hspace=0.45, wspace=0.42,
                              top=0.84, left=0.2, right=0.98, bottom=0.07)

        # Left: lineup decision, projection with its 20th-80th percentile range
        ax = fig.add_subplot(gs[:, 0])
        value = data["proj"]["model"][w]
        starters = sorted(lineup, key=lambda i: (data["pos"][i], -value[i]))
        bench = sorted(set(roster) - set(lineup), key=lambda i: -value[i])
        labels = []
        for row, i in enumerate(starters + bench):
            y = -row - (0.9 if row >= len(starters) else 0)
            start = row < len(starters)
            c = COLOR["model"] if start else "#a8a8a8"
            pid, name = data["ids"][i], data["names"][i]
            info = ["QB", "RB", "WR", "TE"][data["pos"][i]]
            if pid not in wk.index:
                info += ", bye" if data["last_team"][i] not in active else ", inactive"
            else:
                r = wk.loc[pid]
                info += f", {r.team} v {r.opponent}"
                if r.report_status in ("Out", "Doubtful"):
                    info += f", {r.report_status.lower()}"
                else:
                    if r.report_status == "Questionable":
                        info += ", quest."
                    ax.plot([r.proj_low, r.proj_high], [y, y], color=c, lw=5, alpha=0.3, solid_capstyle="round")
            ax.plot(value[i], y, "o", color=c, ms=9, mec="white", mew=1.5)
            ax.text(36, y, f"{value[i]:.1f}", va="center", ha="right", fontsize=10,
                    fontweight="bold" if start else "normal")
            labels.append((y, f"{name}\n{info}"))
        ax.axhline(-len(starters) + 0.05, color=GRID, lw=1)
        ax.set_yticks([y for y, _ in labels], [t for _, t in labels], fontsize=8.5)
        ax.tick_params(axis="y", colors=INK)
        ax.set_xlim(-1, 36.5)
        ax.set_xticks(range(0, 31, 10))
        ax.grid(axis="x", color=GRID)
        ax.set_title("Start (blue) and bench (gray): projected points and likely range")

        # Top right: where the model disagrees most with the experts
        ax = fig.add_subplot(gs[0, 1])
        s = startable(wk.reset_index()).copy()
        s["gap"] = s.proj_model - s.proj_expert
        s = s.sort_values("gap")
        s = pd.concat([s.head(4), s.tail(4)])
        ax.barh(range(8), s.gap, 0.62, color=[COLOR["model"] if g > 0 else COLOR["expert"] for g in s.gap])
        for k, g in enumerate(s.gap):
            ax.text(g + (0.12 if g > 0 else -0.12), k, f"{g:+.1f}", va="center", fontsize=9,
                    ha="left" if g > 0 else "right")
        ax.set_yticks(range(8), [f"{n} ({p})" for n, p in zip(s.full_name, s.position)], fontsize=9)
        ax.tick_params(axis="y", colors=INK)
        lim = s.gap.abs().max() * 1.35
        ax.set_xlim(-lim, lim)
        ax.axvline(0, color=MUTED, lw=1)
        ax.xaxis.set_visible(False)
        ax.set_title("Model higher or lower than experts (points)")

        # Bottom right: season so far
        ax = fig.add_subplot(gs[1, 1])
        if w == 0:
            ax.axis("off")
            ax.set_title("Season so far")
            ax.text(0, 0.8, "First week. Results appear here from next week.", color=MUTED,
                    transform=ax.transAxes)
        else:
            matchup(ax, SIM_WEEKS[:w], scores[:w, me], scores[:w].mean(axis=1))
            ax.set_xlim(SIM_WEEKS[0] - 0.3, SIM_WEEKS[-1] + 0.3)
            ax.set_xticks(SIM_WEEKS)
            ax.set_ylim(40, max(160, scores[:, me].max() + 10))
            ax.grid(axis="y", color=GRID)
            ax.legend(ncol=2, loc="lower left", fontsize=9)
            ax.set_title("Points scored by week, season so far")
            ax.set_xlabel("NFL week")

        proj_us = sum(value[i] for i in lineup)
        proj_them = sum(value[i] for i in log[w, opp][2])
        add = (f"Add {data['names'][move[0]]}, drop {data['names'][move[1]]}".rstrip(".") + "." if move
               else "No waiver move worth making.")
        heading(fig, f"Week {week}, {season}: {'favored' if proj_us >= proj_them else 'underdog'} "
                     f"{proj_us:.0f} to {proj_them:.0f} against Team {opp + 1}",
                f"{add}  Record so far: {record[0]}-{record[1]}" + (f"-{record[2]}" if record[2] else "")
                + ".  Simulated league, real players and results.")
        fig.savefig(out / f"week_{week:02d}.png")
        plt.close(fig)
        d = scores[w, me] - scores[w, opp]
        record[0 if d > 0 else 1 if d < 0 else 2] += 1
    totals = scores.sum(axis=0)
    rank = int((totals > totals[me]).sum()) + 1
    return (f"Example league {league_no}: finished {record[0]}-{record[1]}, "
            f"{totals[me]:.0f} points, ranked {rank} of {league.TEAMS} in scoring.")


def results_md(acc: dict, cover: float, summary: pd.DataFrame, example: str) -> None:
    def table(df):
        head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns)
        return head + "".join("\n| " + " | ".join(str(v) for v in r) + " |" for r in df.values)

    lines = ["# Results", "", "Generated by `python -m ffmodel report`. Do not edit by hand.", ""]
    for name, a in acc.items():
        a = a.round({"mae": 2, "rmse": 2, "rank_corr": 3})
        lines += [f"## Projection accuracy, {name}", "", table(a), ""]
    lines += [f"Actual scores inside the 20th-80th percentile range on the holdout: {cover:.1%} (target 60%).", ""]
    lines += ["## Simulated leagues", "", table(summary.round(1)), "", example, ""]
    (REPORTS / "results.md").write_text("\n".join(lines))


def run(df, proj, preseason, results) -> None:
    from .model import interval_coverage
    REPORTS.mkdir(exist_ok=True)
    summary = league.summarise(results)
    win_rate_chart(summary)
    accuracy_chart(proj)
    importance_chart(df)
    example = weekly_reports(proj, preseason)
    dev, hold = proj[proj.season.isin(DEV_SEASONS)], proj[proj.season == HOLDOUT_SEASON]
    results_md({"2023-2024 (development)": accuracy(dev), f"{HOLDOUT_SEASON} (holdout)": accuracy(hold)},
               interval_coverage(hold), summary, example)
    print(example)
