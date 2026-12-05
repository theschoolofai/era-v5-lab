-- ERA V5 Team 08: trainer attempts and rollbacks (#847, the Team 8 part of C13 in #819).
-- One row per attempt, written by `watch_jsonl.py` when it starts on a tagged `g8/metrics.jsonl` (see its docstring).
-- `attempt` is the attempt folder (`<job>.<restart>`), `rollback_count` the entries in the trainer manifest's
-- `rollback_events`, `rollback_step` the newest event's step (NULL with none), and `new_rollback` 1 when this
-- attempt's count is higher than any earlier attempt's: this attempt is the rollback.

CREATE TABLE IF NOT EXISTS run_attempts
(
    run_id         LowCardinality(String),
    attempt        String,
    rollback_count UInt32,
    rollback_step  Nullable(UInt64),
    new_rollback   UInt8,
    source_file    String,
    first_seen     DateTime64(3, 'UTC')
)
ENGINE = MergeTree
ORDER BY (run_id, attempt);

-- `metrics_raw` with an `abandoned` flag. A row is abandoned when a later rollback cut it off: a rollback with a
-- higher count than the row's branch, to a step below the row's step. Example: attempt 1 (branch 0) trains to
-- step 1000 and the run rolls back to 500 (count 1): branch 0 rows above step 500 are abandoned, attempt 2's rows
-- (branch 1) are not. Grafana shows `abandoned = 0` for the run as it is, and the rest on request.
CREATE OR REPLACE VIEW metrics_branches AS
SELECT
    m.run_id AS run_id,
    m.step AS step,
    m.time AS time,
    m.name AS name,
    m.value AS value,
    m.rank AS rank,
    m.attempt AS attempt,
    m.branch AS branch,
    toUInt8(c.has_cut = 1 AND m.step > c.cut_step) AS abandoned
FROM metrics_raw AS m
LEFT JOIN
(
    SELECT run_id, b AS branch, min(rollback_step) AS cut_step, toUInt8(1) AS has_cut
    FROM run_attempts
    ARRAY JOIN range(rollback_count) AS b
    WHERE new_rollback = 1
    GROUP BY run_id, branch
) AS c ON m.run_id = c.run_id AND m.branch = c.branch;
