#!/usr/bin/env bash
# Snapshot of vacuum, analyze and checkpoint activity for the benchmark table,
# so a latency stall can be lined up with database maintenance.
set -euo pipefail
label="${1:-snapshot}"
url="${DATABASE_URL/postgresql+asyncpg:/postgresql:}"
echo "== ${label}"
psql "$url" -X -q -P pager=off <<'SQL'
SELECT now() AS captured_at;
SELECT relname, n_live_tup, n_dead_tup, last_vacuum, last_autovacuum,
       last_analyze, last_autoanalyze, vacuum_count, autovacuum_count,
       autoanalyze_count
FROM pg_stat_user_tables WHERE relname = 'raw_kafka_price_events';
SELECT checkpoints_timed, checkpoints_req, checkpoint_write_time,
       checkpoint_sync_time, buffers_checkpoint, buffers_backend
FROM pg_stat_bgwriter;
SELECT blks_read, blks_hit, xact_commit, temp_files
FROM pg_stat_database WHERE datname = current_database();
SQL
