-- v_player_week: one row per player per scheduled game, with all six sources joined.
-- The grid runs from a player's first sighting in a season (box score, expert rank or
-- preseason rank), so weeks missed through injury appear as rows with 0 points instead of
-- vanishing. Dropping them would teach the model that every ranked player always plays.
CREATE OR REPLACE VIEW v_sightings AS
SELECT player_id, season, week, team, 1 AS src FROM player_stats
UNION ALL
SELECT player_id, season, week, team, 2 FROM expert_ranks WHERE team IS NOT NULL
UNION ALL
SELECT player_id, season, 0, team, 3 FROM preseason_ranks WHERE team IS NOT NULL;

DROP TABLE IF EXISTS player_week_grid;
CREATE TABLE player_week_grid AS
WITH weeks AS (SELECT DISTINCT season, week FROM games),
     ordered AS (                       -- best source per player-week
         SELECT *, ROW_NUMBER() OVER (PARTITION BY player_id, season, week ORDER BY src) AS rn
         FROM v_sightings),
     spans AS (                         -- carry each team forward until the next sighting
         SELECT player_id, season, team, week AS from_week,
                LEAD(week, 1, 99) OVER (PARTITION BY player_id, season ORDER BY week) AS to_week
         FROM ordered WHERE rn = 1)
SELECT s.player_id, w.season, w.week, s.team
FROM spans s
JOIN weeks w ON w.season = s.season AND w.week >= s.from_week AND w.week < s.to_week;
ALTER TABLE player_week_grid ADD PRIMARY KEY (player_id, season, week);

CREATE OR REPLACE VIEW v_player_week AS
SELECT g.player_id, p.full_name, p.position, p.birthdate, p.draft_overall,
       g.season, g.week, g.team,
       gm.opponent, gm.game_date, gm.is_home, gm.team_spread, gm.total_line, gm.implied_points,
       (ps.player_id IS NOT NULL)      AS played,
       COALESCE(ps.ppr_points, 0)      AS ppr_points,
       ps.pass_attempts, ps.carries, ps.targets, ps.target_share, ps.air_yards_share,
       sc.snap_pct,
       xp.xppr_points,
       i.report_status, i.practice_status,
       er.ecr, er.ecr_sd, er.pos_rank,
       pr.overall_ecr AS preseason_ecr
FROM player_week_grid g
JOIN players p              ON p.player_id = g.player_id
JOIN games gm               ON gm.season = g.season AND gm.week = g.week AND gm.team = g.team
LEFT JOIN player_stats ps   ON ps.player_id = g.player_id AND ps.season = g.season AND ps.week = g.week
LEFT JOIN snap_counts sc    ON sc.player_id = g.player_id AND sc.season = g.season AND sc.week = g.week
LEFT JOIN expected_points xp ON xp.player_id = g.player_id AND xp.season = g.season AND xp.week = g.week
LEFT JOIN injuries i        ON i.player_id = g.player_id AND i.season = g.season AND i.week = g.week
LEFT JOIN expert_ranks er   ON er.player_id = g.player_id AND er.season = g.season AND er.week = g.week
LEFT JOIN preseason_ranks pr ON pr.player_id = g.player_id AND pr.season = g.season;

-- Fantasy points allowed by each defense to each position, per week
CREATE OR REPLACE VIEW v_defense_week AS
SELECT s.season, s.week, s.opponent AS defense, p.position, SUM(s.ppr_points) AS points_allowed
FROM player_stats s JOIN players p USING (player_id)
GROUP BY s.season, s.week, s.opponent, p.position;
