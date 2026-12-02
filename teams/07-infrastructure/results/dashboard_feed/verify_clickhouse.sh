#!/bin/bash
# Checks on one system run after watch_jsonl.py loaded it into ClickHouse.
#   bash verify_clickhouse.sh dryrun5-sys        (the run id of the system rows, <run>-sys)
# ClickHouse runs in the Docker container `era-v5-clickhouse` (override with CH_CONTAINER).
c(){ docker exec "${CH_CONTAINER:-era-v5-clickhouse}" clickhouse-client --format PrettyCompactMonoBlock --query "$1"; }
R="${1:-dryrun5-sys}"

echo "== rows per metric"
c "SELECT name, count() rows, uniqExact(rank) ranks, round(min(value),2) min, round(max(value),2) max FROM metrics_raw WHERE run_id='$R' GROUP BY name ORDER BY name"

echo "== spacing of the 10 s samples (s), first sample excluded"
c "SELECT round(min(d),1) min_s, round(median(d),1) median_s, round(max(d),1) max_s, count()+1 samples FROM (SELECT toUnixTimestamp64Milli(time)/1000 - lagInFrame(toUnixTimestamp64Milli(time)/1000) OVER (ORDER BY time) d, row_number() OVER (ORDER BY time) n FROM metrics_raw WHERE run_id='$R' AND name='power_w') WHERE n > 1"

echo "== checkpoint and restore rows (training step in ckpt_step / restore_step)"
c "SELECT toUnixTimestamp64Milli(time) AS key_ms, name, round(value,4) value FROM metrics_raw WHERE run_id='$R' AND name IN ('ckpt_step','ckpt_duration_s','ckpt_stall_s','ckpt_bytes','ckpt_loss','ckpt_loss_step','restart_count','restore_step') ORDER BY time, name"

echo "== duplicate (step, name, rank): must be 0"
c "SELECT count() FROM (SELECT step,name,rank FROM metrics_raw WHERE run_id='$R' GROUP BY step,name,rank HAVING count()>1)"

echo "== checkpoint and restore rows that share a (step, rank) with another such row: must be 0"
c "SELECT count() FROM (SELECT step,rank FROM metrics_raw WHERE run_id='$R' AND name IN ('ckpt_step','restart_count') GROUP BY step,rank HAVING count()>1)"

echo "== lag from sample time to ClickHouse insert (s)"
c "SELECT round(quantile(0.5)(l),1) p50, round(quantile(0.95)(l),1) p95, round(max(l),1) max, count() n FROM (SELECT dateDiff('millisecond', m.time, b.inserted_at)/1000 l FROM (SELECT run_id, time FROM metrics_raw WHERE run_id='$R' AND name='power_w') m ASOF JOIN (SELECT run_id, inserted_at FROM ingest_batches WHERE run_id='$R') b ON m.run_id = b.run_id AND m.time <= b.inserted_at)"

echo "== watcher totals"
c "SELECT count() batches, sum(lines) lines, sum(rows) rows, sum(skipped_lines) skipped FROM ingest_batches WHERE run_id='$R'"
