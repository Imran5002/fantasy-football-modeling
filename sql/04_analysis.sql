-- Analyst queries. Run any of them with:  mysql fantasy < sql/04_analysis.sql

-- 1. Which players earned more or less than their usage was worth in 2025? (regression candidates)
SELECT p.full_name, p.position, COUNT(*) AS games,
       ROUND(AVG(s.ppr_points), 1) AS ppg,
       ROUND(AVG(x.xppr_points), 1) AS expected_ppg,
       ROUND(AVG(s.ppr_points - x.xppr_points), 1) AS over_expected
FROM player_stats s
JOIN expected_points x USING (player_id, season, week)
JOIN players p USING (player_id)
WHERE s.season = 2025
GROUP BY p.player_id, p.full_name, p.position
HAVING games >= 10 AND ppg >= 8
ORDER BY over_expected DESC
LIMIT 10;

-- 2. Consistency: weekly finish inside the starting tier at each position (2025)
WITH ranked AS (
    SELECT s.player_id, p.full_name, p.position, s.ppr_points,
           RANK() OVER (PARTITION BY s.season, s.week, p.position ORDER BY s.ppr_points DESC) AS wk_rank
    FROM player_stats s JOIN players p USING (player_id)
    WHERE s.season = 2025)
SELECT full_name, position, COUNT(*) AS games, ROUND(AVG(ppr_points), 1) AS ppg,
       ROUND(STDDEV_SAMP(ppr_points), 1) AS sd,
       ROUND(100 * AVG(wk_rank <= IF(position IN ('RB', 'WR'), 24, 12)), 0) AS pct_starter_weeks
FROM ranked
GROUP BY player_id, full_name, position
HAVING games >= 10
ORDER BY pct_starter_weeks DESC, ppg DESC
LIMIT 10;

-- 3. Does the injury tag matter? Points relative to a player's own season average
WITH avg_pts AS (
    SELECT player_id, season, AVG(ppr_points) AS ppg
    FROM player_stats GROUP BY player_id, season HAVING COUNT(*) >= 8)
SELECT COALESCE(v.report_status, 'No tag') AS tag, COUNT(*) AS player_weeks,
       ROUND(100 * AVG(v.played), 1) AS pct_played,
       ROUND(AVG(v.ppr_points - a.ppg), 2) AS pts_vs_own_avg
FROM v_player_week v JOIN avg_pts a USING (player_id, season)
WHERE a.ppg >= 8
GROUP BY tag ORDER BY pct_played DESC;

-- 4. Vegas implied team total against fantasy output
SELECT CONCAT(FLOOR(implied_points / 4) * 4, '-', FLOOR(implied_points / 4) * 4 + 4) AS implied_total,
       COUNT(*) AS team_games, ROUND(AVG(team_pts), 1) AS avg_team_ppr
FROM (SELECT g.implied_points, SUM(s.ppr_points) AS team_pts
      FROM games g JOIN player_stats s USING (season, week, team)
      GROUP BY g.season, g.week, g.team, g.implied_points) t
GROUP BY FLOOR(implied_points / 4), implied_total ORDER BY FLOOR(implied_points / 4);

-- 5. Backtest summary
SELECT season, opponents, policy, COUNT(*) AS leagues,
       ROUND(100 * SUM(wins) / SUM(games), 1) AS win_pct,
       ROUND(AVG(points_for / games), 1) AS points_per_week,
       ROUND(100 * AVG(points_rank = 1), 1) AS pct_league_high_points
FROM league_results GROUP BY season, opponents, policy ORDER BY season, opponents, win_pct DESC;
