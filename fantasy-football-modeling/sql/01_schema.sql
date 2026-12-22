-- Fantasy football warehouse: two dimensions, six source fact tables, two output tables.
-- Loads are full-refresh, so the script drops and recreates everything.
SET FOREIGN_KEY_CHECKS = 0;
DROP TABLE IF EXISTS league_results, projections, player_stats, snap_counts, injuries,
                     expected_points, expert_ranks, preseason_ranks, games, players;
SET FOREIGN_KEY_CHECKS = 1;

CREATE TABLE players (
    player_id        VARCHAR(12) PRIMARY KEY COMMENT 'NFL GSIS id, the project-wide key',
    pfr_id           VARCHAR(12) NULL        COMMENT 'Pro-Football-Reference id',
    fantasypros_id   VARCHAR(12) NULL,
    full_name        VARCHAR(80) NOT NULL,
    position         ENUM('QB','RB','WR','TE') NOT NULL,
    birthdate        DATE NULL,
    draft_overall    SMALLINT NULL,
    INDEX ix_pfr (pfr_id),
    INDEX ix_fp (fantasypros_id)
) COMMENT 'Conformed player dimension';

-- Source 5: schedule and betting lines. One row per team per game.
CREATE TABLE games (
    season         SMALLINT NOT NULL,
    week           TINYINT  NOT NULL,
    team           VARCHAR(3) NOT NULL,
    opponent       VARCHAR(3) NOT NULL,
    game_date      DATE NOT NULL,
    is_home        BOOLEAN NOT NULL,
    team_spread    DECIMAL(4,1) NULL COMMENT 'Positive = favored by this many points',
    total_line     DECIMAL(4,1) NULL,
    implied_points DECIMAL(5,2) NULL COMMENT '(total + spread) / 2',
    PRIMARY KEY (season, week, team)
);

-- Source 1: nflverse weekly box scores
CREATE TABLE player_stats (
    player_id       VARCHAR(12) NOT NULL,
    season          SMALLINT NOT NULL,
    week            TINYINT NOT NULL,
    team            VARCHAR(3) NOT NULL,
    opponent        VARCHAR(3) NOT NULL,
    pass_attempts   SMALLINT, passing_yards SMALLINT, passing_tds TINYINT, interceptions TINYINT,
    carries         SMALLINT, rushing_yards SMALLINT, rushing_tds TINYINT,
    targets         SMALLINT, receptions SMALLINT, receiving_yards SMALLINT, receiving_tds TINYINT,
    fumbles_lost    TINYINT,
    target_share    DECIMAL(6,4),
    air_yards_share DECIMAL(6,4),
    ppr_points      DECIMAL(6,2) NOT NULL,
    PRIMARY KEY (player_id, season, week),
    INDEX ix_opp (season, week, opponent),
    FOREIGN KEY (player_id) REFERENCES players(player_id)
);

-- Source 2: Pro-Football-Reference snap counts
CREATE TABLE snap_counts (
    player_id   VARCHAR(12) NOT NULL,
    season      SMALLINT NOT NULL,
    week        TINYINT NOT NULL,
    snaps       SMALLINT,
    snap_pct    DECIMAL(5,4),
    PRIMARY KEY (player_id, season, week),
    FOREIGN KEY (player_id) REFERENCES players(player_id)
);

-- Source 3: official NFL injury reports
CREATE TABLE injuries (
    player_id       VARCHAR(12) NOT NULL,
    season          SMALLINT NOT NULL,
    week            TINYINT NOT NULL,
    injury          VARCHAR(60),
    report_status   VARCHAR(20) COMMENT 'Out / Doubtful / Questionable / NULL',
    practice_status VARCHAR(60),
    PRIMARY KEY (player_id, season, week),
    FOREIGN KEY (player_id) REFERENCES players(player_id)
);

-- Source 4: ffopportunity expected fantasy points (value of the usage, not the result)
CREATE TABLE expected_points (
    player_id   VARCHAR(12) NOT NULL,
    season      SMALLINT NOT NULL,
    week        TINYINT NOT NULL,
    xppr_points DECIMAL(6,2),
    PRIMARY KEY (player_id, season, week),
    FOREIGN KEY (player_id) REFERENCES players(player_id)
);

-- Source 6: FantasyPros expert consensus rankings, last snapshot before each week's Sunday
CREATE TABLE expert_ranks (
    player_id   VARCHAR(12) NOT NULL,
    season      SMALLINT NOT NULL,
    week        TINYINT NOT NULL,
    team        VARCHAR(3),
    scrape_date DATE NOT NULL,
    ecr         DECIMAL(6,2) NOT NULL COMMENT 'Average expert rank within position',
    ecr_sd      DECIMAL(6,2),
    pos_rank    SMALLINT NOT NULL,
    PRIMARY KEY (player_id, season, week),
    FOREIGN KEY (player_id) REFERENCES players(player_id)
);

-- Source 6b: preseason overall ranking, used to draft the simulated leagues
CREATE TABLE preseason_ranks (
    player_id   VARCHAR(12) NOT NULL,
    season      SMALLINT NOT NULL,
    team        VARCHAR(3),
    scrape_date DATE NOT NULL,
    overall_ecr DECIMAL(6,2) NOT NULL,
    ecr_sd      DECIMAL(6,2),
    PRIMARY KEY (player_id, season),
    FOREIGN KEY (player_id) REFERENCES players(player_id)
);

-- Model outputs
CREATE TABLE projections (
    player_id    VARCHAR(12) NOT NULL,
    season       SMALLINT NOT NULL,
    week         TINYINT NOT NULL,
    proj_season_avg DECIMAL(6,2) COMMENT 'Baseline: season points per game',
    proj_expert     DECIMAL(6,2) COMMENT 'Baseline: expert rank converted to points',
    proj_model      DECIMAL(6,2) COMMENT 'Gradient boosting model',
    proj_low        DECIMAL(6,2) COMMENT '20th percentile',
    proj_high       DECIMAL(6,2) COMMENT '80th percentile',
    PRIMARY KEY (player_id, season, week),
    FOREIGN KEY (player_id) REFERENCES players(player_id)
);

CREATE TABLE league_results (
    season        SMALLINT NOT NULL,
    opponents     VARCHAR(12) NOT NULL,
    policy        VARCHAR(12) NOT NULL,
    league_no     SMALLINT NOT NULL,
    draft_slot    TINYINT NOT NULL,
    wins          DECIMAL(3,1) NOT NULL,
    games         TINYINT NOT NULL,
    points_for    DECIMAL(7,2) NOT NULL,
    points_rank   TINYINT NOT NULL,
    PRIMARY KEY (season, opponents, policy, league_no)
);
