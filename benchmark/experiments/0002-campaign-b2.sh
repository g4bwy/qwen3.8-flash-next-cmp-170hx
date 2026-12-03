#!/usr/bin/env bash
# 0002 n7 diagnostic, campaign b2: box-resident orchestrator (OPS-AGENT THE RULE 5).
#
# Arm rule (SPEC 4 P3): start the profiler only once the prompt-token delta is 0,
# the expected stream count is resident and generation is running.
#
# max_iterations is sent in the request body: the boot default of 150 steps costs
# about 110 s of chrome-trace export per rank, the four ranks export serialized,
# and VLLM_EXECUTE_MODEL_TIMEOUT_SECONDS=300 kills the engine partway through.

set -uo pipefail
PATH=/usr/local/bin:/usr/bin:/bin:$PATH

V=/home/vllm/stacks/qwen38-fn
PY=$V/vllm/.venv/bin/python
BENCH=$V/patchset/benchmark/bench.py
CLI=$V/bin/qwen38-fn
BASE=http://127.0.0.1:8000
SLOG=$V/logs/current.log
PROF_DIR=$V/logs/prof
OUT=$V/logs/campaign-b2
STATUS=$OUT/STATUS.log
PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f

S_N7=167201
S_N7_RETRY=167202
S_CAL=180701
S_CAL_RETRY=180702
S_C2=167203

DEC_WINDOW=4096
DEC_CONTROL=1024
MAX_ITERS=45
ARM_CAP=620
FLUSH_CAP=420
GATE_CAP=150
RETRY_DEADLINE=1700
CAMPAIGN_T0=$(date +%s)

mkdir -p "$OUT"

now() { date -u +%FT%TZ; }
elapsed() { echo $(( $(date +%s) - CAMPAIGN_T0 )); }
st() { printf 'STATUS|%s|%s|ts=%s el=%ss %s\n' "$1" "$2" "$(now)" "$(elapsed)" "$3" | tee -a "$STATUS"; }

bootmark() {
  printf 'mainpid=%s boot=%s %s' \
    "$(systemctl --user show --value -p MainPID qwen38-fn.service)" \
    "$(systemctl --user show --value -p ActiveEnterTimestamp qwen38-fn.service)" \
    "$(curl -s -m 8 "$BASE/metrics" | grep -oE 'kv_cache_size_tokens="[0-9]+"' | head -1)"
}

# running waiting gen prompt usage preempt
snap() {
  curl -s -m 8 "$BASE/metrics" | awk '
    /^vllm:num_requests_running\{/   { r = $2 + 0 }
    /^vllm:num_requests_waiting\{/   { w = $2 + 0 }
    /^vllm:generation_tokens_total\{/{ g = $2 + 0 }
    /^vllm:prompt_tokens_total\{/    { p = $2 + 0 }
    /^vllm:kv_cache_usage_perc\{/    { u = $2 + 0 }
    /^vllm:num_preemptions_total\{/  { e = $2 + 0 }
    END { printf "%d %d %d %d %.4f %d\n", r, w, g, p, u, e }'
}
fmt() { printf 'run=%s wait=%s gen=%s prompt=%s usage=%s preempt=%s' $1 $2 $3 $4 $5 $6; }

idle_gate() {
  local label=$1 cap=${2:-$GATE_CAP} t0 quiet r w g p u e s
  t0=$(date +%s); quiet=0
  while (( $(date +%s) - t0 < cap )); do
    s=$(snap)
    [[ -z $s ]] && { sleep 3; continue; }
    read -r r w g p u e <<< "$s"
    if (( r == 0 && w == 0 )); then
      quiet=$(( quiet + 3 ))
      if (( quiet >= 10 )); then
        st GATE-$label 0 "held=${quiet}s t=$(( $(date +%s) - t0 ))s $(fmt $s)"
        return 0
      fi
    else
      quiet=0
    fi
    sleep 3
  done
  st GATE-$label 1 "CAP=${cap}s last=$(fmt $s)"
  return 1
}

trace_files() {
  find "$PROF_DIR" -maxdepth 1 -name '*rank*.pt.trace.json*' -printf '%f\n' 2>/dev/null | sort
}
newest_trace_age() {
  local n
  n=$(find "$PROF_DIR" -maxdepth 1 -name '*rank*.pt.trace.json*' -printf '%T@\n' 2>/dev/null | sort -n | tail -1)
  [[ -z $n ]] && { echo 999999; return; }
  awk -v n="$n" 'BEGIN { printf "%d", systime() - n }'
}

TRC_BEFORE=0
mark_traces() {
  trace_files > "$OUT/traces-before-$1.txt"
  TRC_BEFORE=$(wc -l < "$OUT/traces-before-$1.txt")
}
wait_flush() {
  local label=$1 t0 cnt
  t0=$(date +%s)
  while (( $(date +%s) - t0 < FLUSH_CAP )); do
    cnt=$(trace_files | wc -l)
    if (( cnt >= TRC_BEFORE + 4 )) && (( $(newest_trace_age) >= 45 )); then
      st FLUSH-$label 0 "t=$(( $(date +%s) - t0 ))s new=$(( cnt - TRC_BEFORE )) before=$TRC_BEFORE"
      comm -13 "$OUT/traces-before-$1.txt" <(trace_files) > "$OUT/traces-new-$label.txt"
      return 0
    fi
    sleep 15
  done
  cnt=$(trace_files | wc -l)
  if (( cnt == TRC_BEFORE )); then
    st PROFILER-EXHAUSTED $label 1 "start accepted but no new trace in ${FLUSH_CAP}s (before=$TRC_BEFORE)"
  else
    st FLUSH-$label 1 "CAP=${FLUSH_CAP}s new=$(( cnt - TRC_BEFORE )) before=$TRC_BEFORE"
  fi
  comm -13 "$OUT/traces-before-$1.txt" <(trace_files) > "$OUT/traces-new-$label.txt"
  return 1
}

grab_probe() {
  local label=$1 logstart=$2 d rc
  d=$OUT/probe-after-$label
  mkdir -p "$d"
  cp -f /tmp/moe-union-rank*.json "$d"/ 2>/dev/null
  rc=$?
  awk -v a="$logstart" '/MOE-UNION|union probe/ { if (NR >= a) print }' "$SLOG" > "$d/probe-slice.log"
  st DUMPS-$label $rc "copies=$(ls -1 "$d"/moe-union-rank*.json 2>/dev/null | wc -l) loglines=$(wc -l < "$d/probe-slice.log")"
}

CELL_PID=0
LAST_TRIGGER=0
# _watch <label> <need_running> <min_gen_delta> <profile 0|1>
_watch() {
  local label=$1 need=$2 minrate=$3 doprof=$4
  local t0 pg=-1 pp=-1 dt=0 s="" r w g p u e dg dp http rc
  t0=$(date +%s)
  while (( $(date +%s) - t0 < ARM_CAP )); do
    if ! kill -0 "$CELL_PID" 2>/dev/null; then
      st NO-ARM $label 2 "cell-exit t=${dt}s last=$(fmt $s)"
      return 2
    fi
    sleep 1
    s=$(snap)
    [[ -z $s ]] && continue
    read -r r w g p u e <<< "$s"
    dt=$(( $(date +%s) - t0 ))
    if (( pg >= 0 )); then
      dg=$(( g - pg )); dp=$(( p - pp ))
      if (( dp == 0 && dg > minrate && r == need )); then
        LAST_TRIGGER=1
        st TRIGGER-$label 0 "t=${dt}s need=$need dgen=$dg dprompt=$dp $(fmt $s)"
        if (( doprof == 1 )); then
          mark_traces "$label"
          http=$(curl -s -o "$OUT/arm-$label.json" -w '%{http_code}' -m 25 -X POST \
                 "$BASE/start_profile" -H 'Content-Type: application/json' \
                 -d "{\"max_iterations\":${MAX_ITERS}}")
          rc=1
          [[ $http == 200 ]] && rc=0
          st WINDOW-ARMED $label $rc "http=$http max_iterations=$MAX_ITERS traces_before=$TRC_BEFORE body=$(tr -d '\n' < "$OUT/arm-$label.json" 2>/dev/null | head -c 140)"
        else
          st WINDOW-SKIP $label 0 "profile=0 for $label"
        fi
        return 0
      fi
    fi
    pg=$g; pp=$p
    if (( dt > 60 && dt % 30 == 0 )); then st WATCH-$label 0 "t=${dt}s $(fmt $s)"; fi
  done
  st NO-ARM $label 1 "CAP=${ARM_CAP}s last=$(fmt $s)"
  return 1
}

# _cell <label> <salt> <fills> <conc> <decode> <need_running> <min_rate> <profile>
_cell() {
  local label=$1 salt=$2 fills=$3 conc=$4 dec=$5 need=$6 minrate=$7 doprof=$8
  local rc row tel a t0 clog=$OUT/$label-$salt.log
  a=$(wc -l < "$SLOG")
  LAST_TRIGGER=0
  st CELL-START $label 0 "$(bootmark) prof=$doprof fills=$fills conc=$conc dec=$dec log=$clog"
  t0=$(date +%s)
  timeout -k 60 1700 "$PY" "$BENCH" --base-url "$BASE" --ctx 1000000 \
    --fills "$fills" --concurrency "$conc" --decode "$dec" --salt "$salt" \
    --json "$OUT/cell-$salt.json" > "$clog" 2>&1 &
  CELL_PID=$!
  _watch "$label" "$need" "$minrate" "$doprof"
  wait "$CELL_PID"; rc=$?
  CELL_PID=0
  row=$(grep -E '^\| *[0-9.]+ *\| *[0-9]+ *\|' "$clog" | tail -1)
  tel=$(grep -m1 'tel=' "$clog" | tr -s ' ')
  st CELL-END $label $rc "t=$(( $(date +%s) - t0 ))s json=$([[ -s $OUT/cell-$salt.json ]] && echo yes || echo no) trigger=$LAST_TRIGGER row=${row:-NONE} ${tel:-no-tel}"
  if (( doprof == 1 )); then wait_flush "$label"; fi
  grab_probe "$label" "$a"
  [[ -n $row ]] && (( LAST_TRIGGER == 1 ))
}

run_n7() {
  local salt=$1 doprof=${2:-1} dec=${3:-$DEC_WINDOW}
  _cell n7 "$salt" 67 7 "$dec" 7 30 "$doprof"
}

run_c1cal() {
  local salt=$1 doprof=${2:-1} http
  if (( doprof == 1 )); then
    http=$(curl -s -o /dev/null -w '%{http_code}' -m 25 -X POST "$BASE/stop_profile")
    st REARM-RESET cal-$salt 0 "http=$http (async_llm keeps _profile_session_active until a stop call)"
  fi
  _cell c1cal "$salt" 100 1 "$DEC_WINDOW" 1 100 "$doprof"
}

post_banner_slice() {
  local n
  n=$(grep -n 'non-default args:' "$SLOG" | tail -1 | cut -d: -f1)
  awk -v a="${n:-1}" 'NR >= a' "$SLOG"
}

boot_check() {
  local out=$1 slice
  slice=$(post_banner_slice)
  pick() {
    local v
    v=$(printf '%s\n' "$slice" | grep -m1 -oE "$1")
    printf '%s\n' "${v:-$2}"
  }
  {
    echo "# boot check $(now) $(bootmark)"
    pick 'V1 LLM engine \([^)]*\)' BANNER-MISSING
    pick "max_num_batched_tokens': 9728" MAX-BATCHED-TOKENS-MISSING
    pick 'Setting attention block size to [0-9]+' BLOCK-SIZE-MISSING
    pick 'kv cache group sizes \([0-9, ]+\)' GROUP-SIZES-MISSING
    pick 'GPU KV cache size: [0-9,]+ tokens' POOL-MISSING
    pick 'Maximum concurrency for [0-9,]+ tokens per request: [0-9.]+x' MAXCONC-MISSING
    pick "speculative_config=SpeculativeConfig\(method=[a-z']+" SPEC-MISSING
    pick 'Route: /start_profile' PROFILE-ROUTE-ABSENT
    printf 'error_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c ' ERROR ')"
    printf 'probe_active_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c 'union probe ACTIVE')"
    echo "last_good=$(cat "$V/state/last_good" 2>/dev/null)"
    curl -s -m 8 "$BASE/metrics" | grep -m1 -oE 'kv_cache_size_tokens="[0-9]+"' || echo "POOL-METRIC-MISSING"
    curl -s -m 8 -o /dev/null -w 'health_http=%{http_code}\n' "$BASE/health"
  } > "$out" 2>&1
  st BOOT-CHECK $? 0 "file=$out"
}

RESTORED=0
restore() {
  local rc
  rm -rf /home/vllm/.config/systemd/user/qwen38-fn.service.d
  rc=$?
  st DROPIN-REMOVE $rc "experiment env must not ride into the restored boot"
  systemctl --user daemon-reload
  st DAEMON-RELOAD $? 0 "unit env back to shipped"
  "$CLI" deploy "$PROD_SHA" --timeout 900 >> "$OUT/restore.log" 2>&1
  rc=$?
  st RESTORE-$rc $rc "sha=$PROD_SHA log=$OUT/restore.log"
  sleep 20
  boot_check "$OUT/restore-check.txt"
  {
    echo "# deploy markers"
    grep -hE 'SUCCESS:|DEPLOY FAILED:|ROLLED-BACK-OK:|ABORT-NEEDS-HUMAN:|^HEAD |^tree |HEAD is now' "$OUT/restore.log" | tail -10
    echo "# deploy log tail"
    tail -4 "$OUT/restore.log"
  } >> "$OUT/restore-check.txt"
  RESTORED=1
}

on_exit() {
  local rc=$?
  st EXIT $rc "campaign-b2 left off here; see $STATUS"
  if (( RESTORED == 0 )); then
    st TRAP-RESTORE 0 "exited before the restore phase; restoring the shipped tree now"
    restore
  fi
}
if [[ ${1:-} == --selftest ]]; then
  st SELFTEST 0 "$(bootmark)"
  idle_gate selftest 30
  boot_check "$OUT/selftest-boot.txt"
  cat "$OUT/selftest-boot.txt"
  mark_traces selftest
  echo "traces_before=$TRC_BEFORE newest_trace_age=$(newest_trace_age)"
  grab_probe selftest 1
  exit 0
fi

trap on_exit EXIT
trap 'exit 143' INT TERM

st START 0 "host=$(hostname) out=$OUT prod=$PROD_SHA max_iters=$MAX_ITERS dec_window=$DEC_WINDOW"
boot_check "$OUT/candidate-boot.txt"
st CANDIDATE-BOOT 0 "$(tr '\n' ' ' < "$OUT/candidate-boot.txt" | head -c 500)"

idle_gate pre-n7
if ! run_n7 "$S_N7" 1; then
  st RETRY n7-$S_N7_RETRY 0 "primary n7 incomplete"
  if (( $(elapsed) < RETRY_DEADLINE )); then
    idle_gate pre-n7b 60
    run_n7 "$S_N7_RETRY" 1 || true
  else
    st RETRY-SKIPPED n7 1 "elapsed=$(elapsed)s past ${RETRY_DEADLINE}s"
  fi
fi

idle_gate pre-cal
if ! run_c1cal "$S_CAL" 1; then
  st RETRY cal-$S_CAL_RETRY 0 "primary cal window incomplete"
  if (( $(elapsed) < RETRY_DEADLINE )); then
    idle_gate pre-calb 60
    run_c1cal "$S_CAL_RETRY" 1 || true
  else
    st RETRY-SKIPPED cal 1 "elapsed=$(elapsed)s past ${RETRY_DEADLINE}s"
  fi
fi
st WINDOWS 0 "n7=$S_N7 cal=$S_CAL"

restore
idle_gate pre-c2

run_n7 "$S_C2" 0 || true
st DONE 0 "campaign-complete"
exit 0
