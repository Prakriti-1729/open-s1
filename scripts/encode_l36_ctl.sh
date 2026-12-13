#!/bin/bash
# Pause/resume control for the 3M-pair layer-36 encoding (encode_l36_3m.py), with a GPU-hours ledger.
#
#   scripts/encode_l36_ctl.sh start    # launch 4 shards (2 per GPU); finished chunks are skipped, so this also resumes
#   scripts/encode_l36_ctl.sh pause    # stop the shards and free both GPUs; nothing finished is lost
#   scripts/encode_l36_ctl.sh status   # running or not, chunk counts
#   scripts/encode_l36_ctl.sh hours    # GPU-hours ledger and total
#
# Chunks are written to a .tmp file and renamed, so a stop can only lose the chunks in progress.
# Ledger (logs/gpu_hours_l36.tsv): one line per session, GPU-hours = wall-clock x GPUs occupied (2).
# The GPUs are shared with another user, so this is the time our jobs held them, not exclusive use.
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python}
LEDGER=logs/gpu_hours_l36.tsv
PIDS=logs/encode_l36.pids
SUP=logs/encode_l36.supervisor.pid
GPUS=2

count() { echo $(( $(ls stage1_cache_L36/chunk_*.pt 2>/dev/null | wc -l) + $(ls stage1_cache_extra_2m_L36/chunk_*.pt 2>/dev/null | wc -l) )); }
running() { [ -f "$SUP" ] && kill -0 "$(cat "$SUP")" 2>/dev/null; }

case "$1" in
start)
  running && { echo "already running (supervisor $(cat $SUP))"; exit 1; }
  nohup "$SELF" _run >> logs/encode_l36_ctl.log 2>&1 &
  echo $! > "$SUP"
  echo "started supervisor $!; chunks done: $(count)/1466"
  ;;
_run)
  t0=$(date +%s); before=$(count)
  : > "$PIDS"
  for s in 0 1 2 3; do
    nohup $PY -I encode_l36_3m.py --shard $s/4 --device cuda:$((s % 2)) >> logs/encode_l36_3m_shard$s.log 2>&1 &
    echo $! >> "$PIDS"
  done
  wait
  t1=$(date +%s); after=$(count)
  rm -f stage1_cache_L36/*.tmp stage1_cache_extra_2m_L36/*.tmp
  [ -f "$LEDGER" ] || printf "session\tstart\tend\tgpus\twall_s\tgpu_h\tchunks_before\tchunks_after\tnote\n" > "$LEDGER"
  n=$(( $(wc -l < "$LEDGER") ))
  [ "$after" -ge 1466 ] && note="finished" || note="paused/stopped"
  printf "%s\t%s\t%s\t%s\t%s\t%.2f\t%s\t%s\t%s\n" "$n" "$(date -d @$t0 '+%F %T')" "$(date -d @$t1 '+%F %T')" \
    $GPUS $((t1 - t0)) "$(echo "($t1 - $t0) * $GPUS / 3600" | bc -l)" "$before" "$after" "$note" >> "$LEDGER"
  rm -f "$PIDS" "$SUP"
  ;;
pause)
  running || { echo "not running"; exit 0; }
  kill -TERM $(cat "$PIDS")
  while running; do sleep 1; done
  echo "paused; chunks done: $(count)/1466"; tail -n 1 "$LEDGER"
  ;;
status)
  running && echo "running (shards $(tr '\n' ' ' < $PIDS))" || echo "not running"
  echo "stage1_cache_L36 $(ls stage1_cache_L36/chunk_*.pt | wc -l)/489, stage1_cache_extra_2m_L36 $(ls stage1_cache_extra_2m_L36/chunk_*.pt 2>/dev/null | wc -l)/977"
  ;;
hours)
  column -t -s $'\t' "$LEDGER"
  awk -F'\t' 'NR > 1 { h += $6 } END { printf "total: %.2f GPU-hours\n", h }' "$LEDGER"
  ;;
*) sed -n '2,10p' "$SELF" ;;
esac
