-- Each query returns one row: check_name, bad_rows. The pipeline stops if any bad_rows > 0.
SELECT 'seasons_missing' AS check_name, 5 - COUNT(DISTINCT season) AS bad_rows FROM player_stats;
SELECT 'weeks_without_32_or_bye_teams' AS check_name, COUNT(*) AS bad_rows FROM
  (SELECT season, week FROM games GROUP BY season, week HAVING COUNT(*) < 26 OR COUNT(*) > 32) t;
SELECT 'stats_without_a_game' AS check_name, COUNT(*) AS bad_rows
  FROM player_stats s LEFT JOIN games g USING (season, week, team) WHERE g.team IS NULL;
SELECT 'points_out_of_range' AS check_name, COUNT(*) AS bad_rows
  FROM player_stats WHERE ppr_points NOT BETWEEN -10 AND 70;
SELECT 'points_do_not_match_box_score' AS check_name, COUNT(*) AS bad_rows FROM player_stats
  -- 2-pt conversions, return TDs and sack fumbles explain gaps of up to 12 points
  WHERE ABS(ppr_points - (0.04*passing_yards + 4*passing_tds - 2*interceptions
        + 0.1*(rushing_yards + receiving_yards) + 6*(rushing_tds + receiving_tds)
        + receptions - 2*fumbles_lost)) > 12.01;
SELECT 'snap_pct_out_of_range' AS check_name, COUNT(*) AS bad_rows
  FROM snap_counts WHERE snap_pct NOT BETWEEN 0 AND 1;
SELECT 'ranks_scraped_on_or_after_sunday' AS check_name, COUNT(*) AS bad_rows
  FROM expert_ranks e
  JOIN (SELECT season, week, MAX(game_date) AS last_game FROM games GROUP BY season, week) g
       USING (season, week)
  WHERE e.scrape_date > g.last_game OR DAYOFWEEK(e.scrape_date) IN (1, 2);
SELECT 'preseason_ranks_after_kickoff' AS check_name, COUNT(*) AS bad_rows
  FROM preseason_ranks r
  JOIN (SELECT season, MIN(game_date) AS kickoff FROM games GROUP BY season) g USING (season)
  WHERE r.scrape_date >= g.kickoff;
SELECT 'played_player_missing_from_grid' AS check_name, COUNT(*) AS bad_rows
  FROM player_stats s LEFT JOIN player_week_grid g USING (player_id, season, week)
  WHERE g.player_id IS NULL;
