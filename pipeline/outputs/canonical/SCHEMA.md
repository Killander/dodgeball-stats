# Canonical Raw Dataset Schema — `wc2026_sweden.sqlite` / `csv/`

Built by `export_canonical_dataset.py` from DodgeballVision v2.3+ outputs. Designed so coaches and analysts can build arbitrary team analytics, on/off splits, heatmaps, and ball-control models directly in SQL, Python, or Excel without re-running computer vision.

## Tables

### 1. `matches`
One row per processed match.
- `match_id` (PK), `tournament`, `division`, `ruleset` (`foam`/`cloth`), `date` (`YYYY-MM-DD`), `time_bkk` (`HH:MM`), `court`, `video_source`, `video_filename`, `team_a`, `team_b`, `official_result` (`W`/`L`/`D`), `official_score`, `sets_processed`, `pipeline_version`, `review_level` (`auto_raw` / `lineups_verified` / `partial_reviewed` / `full_reviewed`).

### 2. `sets`
One row per played set.
- `set_id` (PK), `match_id` (FK), `set_num`, `half`, `near_team`, `far_team`, `start_sec`, `init_sec`, `rush_sec`, `end_sec`, `duration_sec`, `winner_team`, `final_alive_near`, `final_alive_far`, `review_level`, `viterbi_matched_ratio`.

### 3. `players`
Canonical player registry across matches.
- `player_id` (PK), `team`, `division`, `name`, `surname`, `jersey`, `is_sweden` (`1`/`0`).

### 4. `events`
One row per throw attempt, with ground-plane foot-homography coordinates (zero 3D shoulder-height parallax).
- `event_id` (PK), `match_id`, `set_id`, `set_num`, `time_sec`, `clip_sec`, `end_t`, `team`, `thrower_id`, `thrower_name`, `target_id`, `target_name`, `result` (`Hit`/`Miss`/`Block`/`Catch`), `is_block` (`1`/`0`), `is_floor_bounce` (`1`/`0`), `peak_speed_mps`, `start_x_m`, `start_y_m`, `end_x_m`, `end_y_m`.
- `norm_start_x_m`, `norm_start_y_m`: Attacking-direction normalized origin (`x in [0, 9]` attacking toward `x in [9, 18]`; `y in [0, 3]` Left Wing, `[3, 6]` Middle, `[6, 9]` Right Wing).
- `is_multi_ball_sync` (`1` if another same-team throw starts within `<= 0.7 s`), `multi_ball_group_size`, `alive_throwing_team`, `alive_defending_team`, `confidence` (`0..1`), `verified_by_human` (`1`/`0`), `notes`.

### 5. `player_stints`
Blink-merged (`<= 8 s` gap) active court-time & survival record per player-slot per set (`12` rows per set).
- `stint_id` (PK), `match_id`, `set_id`, `set_num`, `team`, `side` (`near`/`far`), `slot_id` (`N1..N6`/`F1..F6`), `player_id`, `player_name`, `entry_sec`, `exit_sec`, `duration_sec`, `set_duration_sec`, `survival_pct`, `survived` (`1`/`0`), `reentered` (`1`/`0`), `exit_reason`.

### 6. `court_samples` (`1 Hz` snapshots from `rush_sec` to `end_sec`)
Enables ball-control studies, possession timelines, and positioning heatmaps with zero extra CV.
- `match_id`, `set_id`, `set_num`, `t_sec`, `clip_sec`, `alive_near`, `alive_far`, `balls_near_court`, `balls_far_court`, `balls_in_flight` (speed `>= 6.0 m/s`), `balls_total_detected`, `sweden_ball_share` (`balls_sweden / (balls_near + balls_far)`), `near_positions_json`, `far_positions_json`.
  - *Perspective caveat:* On angled cameras, near-court balls are larger and less occluded than far-court balls (causing raw near-side share to skew ~60–75% even in balanced play; compare `Sweden` Half 1 [far] vs Half 2 [near] carefully or adjust for side bias when analyzing ball control).

---

## Ready-to-Run Coach SQL Queries

### A. Single vs. Multi-Ball Hit Rate (Emmy)
```sql
SELECT team, is_multi_ball_sync,
       COUNT(*) AS throws,
       SUM(CASE WHEN result = 'Hit' THEN 1 ELSE 0 END) AS hits,
       ROUND(100.0 * SUM(CASE WHEN result = 'Hit' THEN 1 ELSE 0 END) / COUNT(*), 1) AS hit_pct
FROM events
GROUP BY team, is_multi_ball_sync;
```

### B. Ball Control % vs. Set Winner (Edmund)
```sql
SELECT s.set_num, s.winner_team,
       ROUND(100.0 * AVG(c.sweden_ball_share), 1) AS sweden_ball_ctrl_pct
FROM sets s
JOIN court_samples c ON c.set_id = s.set_id
WHERE c.sweden_ball_share IS NOT NULL
GROUP BY s.set_id
ORDER BY s.set_num;
```

### C. Hit-Origin Zone Heatmap: Left / Middle / Right Wing (Edmund)
```sql
SELECT team,
       CASE
         WHEN norm_start_y_m < 3.0 THEN 'Left Wing'
         WHEN norm_start_y_m < 6.0 THEN 'Middle'
         ELSE 'Right Wing'
       END AS lane,
       COUNT(*) AS throws,
       SUM(CASE WHEN result = 'Hit' THEN 1 ELSE 0 END) AS hits,
       ROUND(100.0 * SUM(CASE WHEN result = 'Hit' THEN 1 ELSE 0 END) / COUNT(*), 1) AS hit_pct
FROM events
GROUP BY team, lane
ORDER BY team, lane;
```

### D. Player On/Off Set Win Rate (Edmund — meaningful once >= 3 matches indexed)
```sql
SELECT p.name, p.jersey,
       COUNT(DISTINCT ps.set_id) AS sets_played,
       SUM(CASE WHEN s.winner_team = 'Sweden' THEN 1 ELSE 0 END) AS sets_won,
       ROUND(100.0 * SUM(CASE WHEN s.winner_team = 'Sweden' THEN 1 ELSE 0 END) / COUNT(DISTINCT ps.set_id), 1) AS win_pct
FROM player_stints ps
JOIN players p ON p.player_id = ps.player_id
JOIN sets s ON s.set_id = ps.set_id
WHERE p.is_sweden = 1
GROUP BY p.player_id
ORDER BY sets_played DESC, win_pct DESC;
```
