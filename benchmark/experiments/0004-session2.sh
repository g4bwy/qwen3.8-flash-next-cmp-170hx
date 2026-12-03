#!/usr/bin/env bash
# 0004 session 2: arm E' (probe re-drawn at dec 4096, the shape that produced the
# -5.5%, with one CUPTI window) + arm A (async-scheduling-depth 3) + the zero-token
# call counter of FINDINGS 2.4. Box-resident: the sequence lives on the box and the
# exit trap leaves production on the shipped tree (OPS-AGENT RULE 5).
#
# Boots, one timing draw each, every shipped control on a boot of its own:
#   B1 control  bb199515da                   n7 167310  dec 4096
#   B2 control  bb199515da                   n7 167311  dec 4096
#        B1+B2 = validity pair: win avg and in-rate within 2%, else the session is
#        marked VOID-FOR-TIMING and B3/B4 stand on census and counter evidence.
#   B3 arm A    55caef5ca1 counter   depth 3 n7 167312  dec 4096, profiler OFF
#   B4 arm E'   b879aacebe probe+counter     n7 167313  dec 4096 + one window
#   B5 restore  bb199515da                   n7 167314  dec 4096
#
# sicko:keep Depth cannot ride a drop-in: systemd Environment= adds no argv,
# sicko:keep run-server.sh passes serve-4x-1m.sh only --max-num-batched-tokens 9728,
# sicko:keep and serve-4x-1m.sh expands its PROF_ARGS array only when PROF=1. So a
# sicko:keep clean copy of run-server.sh is saved, the flag is appended for B3, and
# sicko:keep the trap that removes the drop-in restores the file (SPEC 2 arm A
# sicko:keep rollback: remove the appended flag from the launcher line).
# sicko:keep async_scheduling_depth reaches the boot log only when it differs from
# sicko:keep the default 2, so its presence there plus MainPID argv is the proof.
#
# sicko:keep The arm A census gate is the counter, not CUPTI:
# sicko:keep vllm:zero_token_steps_total over the cell and in the plateau sample,
# sicko:keep against vllm:iteration_tokens_total, is the no-op share of engine
# sicko:keep calls on a profiler-free boot. B4's window cross-checks the instrument.
#
# Run: /home/gab/.local/share/toolsmith/tools/bin/ssh-detached-run \
#        --target vllm@10.0.3.245 --log <driver log> --timeout 4500 \
#        -- 'bash /home/vllm/stacks/qwen38-fn/benchmark-run/0004-session2.sh'
# Modes: --selftest (read-only look at the current boot), --cellstub (cell, watch,
# counter math and row parse, no endpoint contact).

set -uo pipefail
PATH=/usr/local/bin:/usr/bin:/bin:$PATH

V=/home/vllm/stacks/qwen38-fn
PY=$V/vllm/.venv/bin/python
BENCH=$V/patchset/benchmark/bench.py
ACCW=$V/patchset/benchmark/accept_window.py
CLI=$V/bin/qwen38-fn
BASE=http://127.0.0.1:8000
SLOG=$V/logs/current.log
LAUNCH=$V/bin/run-server.sh
DROPIN=/home/vllm/.config/systemd/user/qwen38-fn.service.d
PROF_DIR=$V/logs/prof
OUT=$V/logs/session2
STATUS=$OUT/STATUS.log
ROWS=$OUT/rows.tsv
BUNDLE_A=/tmp/0004-unsplit-lab.bundle
BUNDLE_E=/tmp/0004-unsplit-probe-lab.bundle

PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f
PROD_TREE=c76a5004b934ce65f77c42d2b7506f3047f755ca
A_SHA=55caef5ca1239c1db87d42cf2cf589ac7f2900f1
A_TREE=2245512fb58d04b6872d1a8eddb1ae04ddd5a1e4
E_SHA=b879aacebe4cd4ecf01aedbef1db2bea0ba25e1b
E_TREE=ecd55ff7ce12fa68ca5631d66055952a325d708f
DEPTH=3

CTX=1000000
FILLS=67
CONC=7
DEC=4096
CELL_CAP=1700
GATE_CAP=150
ARM_CAP=620
FLUSH_CAP=420
ACC_CAP=600
MAX_ITERS=45
PAIR_GATE=2.0

mkdir -p "$OUT"
LAUNCH_BAK=$OUT/run-server.sh.orig

CAMPAIGN_T0=$(date +%s)
now() { date -u +%FT%TZ; }
elapsed() { echo $(( $(date +%s) - CAMPAIGN_T0 )); }
st() { printf 'STATUS|%s|%s|ts=%s el=%ss %s\n' "$1" "$2" "$(now)" "$(elapsed)" "$3" | tee -a "$STATUS"; }

bootmark() {
  printf 'mainpid=%s boot=%s %s' \
    "$(systemctl --user show --value -p MainPID qwen38-fn.service)" \
    "$(systemctl --user show --value -p ActiveEnterTimestamp qwen38-fn.service)" \
    "$(curl -s -m 8 "$BASE/metrics" | grep -oE 'kv_cache_size_tokens="[0-9]+"' | head -1)"
}

# sicko:keep snap order: running waiting gen prompt usage preempt cached
# sicko:keep iter_count iter_sum zero_steps
snap() {
  curl -s -m 8 "$BASE/metrics" | awk '
    /^vllm:num_requests_running\{/         { r = $2 + 0 }
    /^vllm:num_requests_waiting\{/         { w = $2 + 0 }
    /^vllm:generation_tokens_total\{/      { g = $2 + 0 }
    /^vllm:prompt_tokens_total\{/          { p = $2 + 0 }
    /^vllm:kv_cache_usage_perc\{/          { u = $2 + 0 }
    /^vllm:num_preemptions_total\{/        { e = $2 + 0 }
    /^vllm:prompt_tokens_cached_total\{/   { c = $2 + 0 }
    /^vllm:iteration_tokens_total_count\{/ { ic = $2 + 0 }
    /^vllm:iteration_tokens_total_sum\{/   { is = $2 + 0 }
    /^vllm:zero_token_steps_total\{/       { z = $2 + 0 }
    END { printf "%d %d %d %d %.4f %d %d %d %d %d\n", r, w, g, p, u, e, c, ic, is, z }'
}
fmt() {
  printf 'run=%s wait=%s gen=%s prompt=%s usage=%s preempt=%s cached=%s iters=%s iter_tok=%s zero=%s' "$@"
}

counter_metric_lines() {
  curl -s -m 8 "$BASE/metrics" | grep -c '^vllm:zero_token_steps_total{'
}

idle_gate() {
  local label=$1 cap=${2:-$GATE_CAP} t0 quiet r w g p u e c ic is z s
  t0=$(date +%s); quiet=0
  while (( $(date +%s) - t0 < cap )); do
    s=$(snap)
    [[ -z $s ]] && { sleep 3; continue; }
    read -r r w g p u e c ic is z <<< "$s"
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

post_banner_slice() {
  local n
  n=$(grep -n 'non-default args:' "$SLOG" | tail -1 | cut -d: -f1)
  awk -v a="${n:-1}" 'NR >= a' "$SLOG"
}

# boot_check <out-file> <mode: prod|counter|probe> <depth 0|1> <profile 0|1>
boot_check() {
  local out=$1 mode=$2 want_depth=$3 doprof=$4
  local slice probe prof_route depth_seen zero_lines argv_depth
  slice=$(post_banner_slice)
  pick() {
    local v
    v=$(printf '%s\n' "$slice" | grep -m1 -oE "$1")
    printf '%s\n' "${v:-$2}"
  }
  probe=$(printf '%s\n' "$slice" | grep -c 'union probe ACTIVE')
  prof_route=$(printf '%s\n' "$slice" | grep -c 'Route: /start_profile')
  depth_seen=$(printf '%s\n' "$slice" \
    | grep -m1 -oE "async_scheduling_depth['\":= ]+[0-9]+" | grep -oE '[0-9]+$')
  zero_lines=$(counter_metric_lines)
  argv_depth=$(tr '\0' '\n' < "/proc/$(systemctl --user show --value -p MainPID qwen38-fn.service)/cmdline" 2>/dev/null \
    | grep -A1 -m1 -- '--async-scheduling-depth' | tr '\n' ' ')
  {
    echo "# session2 boot check $(now) mode=$mode depth_want=$want_depth profile=$doprof $(bootmark)"
    pick 'V1 LLM engine \([^)]*\)' BANNER-MISSING
    pick "max_num_batched_tokens': 9728" MAX-BATCHED-TOKENS-MISSING
    pick 'Setting attention block size to [0-9]+' BLOCK-SIZE-MISSING
    pick 'kv cache group sizes \([0-9, ]+\)' GROUP-SIZES-MISSING
    pick 'GPU KV cache size: [0-9,]+ tokens' POOL-MISSING
    pick "speculative_config=SpeculativeConfig\(method=[a-z']+" SPEC-MISSING
    printf 'probe_active_lines=%s (mode=%s)\n' "$probe" "$mode"
    printf 'profile_route_lines=%s profiler_config_present=%s profiler_env_lines=%s (profile=%s)\n' \
      "$prof_route" "$(printf '%s\n' "$slice" | grep -c "'profiler': 'torch'")" \
      "$(printf '%s\n' "$slice" | grep -c 'VLLM_CUSTOM_SCOPES_FOR_PROFILING')" "$doprof"
    printf 'depth_seen=%s depth_want=%s argv_depth=[%s]\n' "${depth_seen:-ABSENT}" "$want_depth" "$argv_depth"
    printf 'zero_token_metric_lines=%s (counter tree wants >=1, shipped wants 0)\n' "$zero_lines"
    printf 'error_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c ' ERROR ')"
    printf 'traceback_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c 'Traceback')"
    echo "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')"
    echo "last_good=$(cat "$V/state/last_good" 2>/dev/null)"
    echo "unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
    echo "launcher_tail=$(tail -1 "$LAUNCH")"
    curl -s -m 8 -o /dev/null -w 'health_http=%{http_code}\n' "$BASE/health"
  } > "$out" 2>&1
  st BOOT-CHECK-$(basename "$out" .txt) 0 "file=$out $(grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' "$out") probe=$probe route=$prof_route depth=${depth_seen:-ABSENT} zero_lines=$zero_lines"
}

# gate <boot-file> <mode> <depth 0|1> <profile 0|1>: hard conditions per boot
gate() {
  local f=$1 mode=$2 want_depth=$3 doprof=$4
  local pr pn zl dp errs
  pr=$(grep -oE 'probe_active_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pn=$(grep -oE 'profile_route_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  zl=$(grep -oE 'zero_token_metric_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  dp=$(grep -oE 'depth_seen=[0-9A-Za-z]+' "$f" | head -1 | cut -d= -f2)
  errs=$(grep -oE 'error_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  if [[ $mode == probe ]]; then
    (( ${pr:-0} >= 1 )) || { st GATE-FAIL 1 "$f: probe did not print its ACTIVE line"; return 1; }
  elif (( ${pr:-0} != 0 )); then
    st GATE-FAIL 1 "$f: probe ACTIVE on a non-probe boot"; return 1
  fi
  if [[ $mode == prod ]]; then
    (( ${zl:-0} == 0 )) || { st GATE-FAIL 1 "$f: counter metric present on the shipped tree"; return 1; }
  else
    (( ${zl:-0} >= 1 )) || { st GATE-FAIL 1 "$f: counter metric absent on the $mode tree"; return 1; }
  fi
  if (( doprof == 1 )); then
    (( ${pn:-0} >= 1 )) || { st GATE-FAIL 1 "$f: profiler route absent, this boot needs it armed"; return 1; }
  elif (( ${pn:-0} != 0 )); then
    st GATE-FAIL 1 "$f: profiler route armed on a profiler-free boot"; return 1
  fi
  if (( want_depth == 1 )); then
    [[ $dp == "$DEPTH" ]] || { st GATE-FAIL 1 "$f: depth_seen=$dp, want $DEPTH in the engine args"; return 1; }
  elif [[ $dp != ABSENT && $dp != 2 ]]; then
    st GATE-FAIL 1 "$f: depth_seen=$dp on a default-depth boot"; return 1
  fi
  (( ${errs:-0} == 0 )) || st GATE-WARN 1 "$f: $errs ERROR lines after the banner"
  st GATE-OK 0 "$f: mode=$mode depth=$dp probe=$pr route=$pn zero_lines=$zl"
  return 0
}

# deploy <sha> <expect-tree> <label> <mode> <depth> <profile>
deploy() {
  local sha=$1 tree=$2 label=$3 mode=$4 depth=$5 doprof=$6
  local rc head now_tree dlog
  dlog=$OUT/deploy-$label.log
  st DEPLOY-START-$label 0 "sha=$sha log=$dlog launcher=$(tail -1 "$LAUNCH")"
  "$CLI" deploy "$sha" --timeout 900 >> "$dlog" 2>&1
  rc=$?
  {
    echo "# deploy markers $label rc=$rc"
    grep -hE 'SUCCESS:|DEPLOY FAILED:|ROLLED-BACK-OK:|ABORT-NEEDS-HUMAN:|^HEAD |^tree |HEAD is now|^checkout:' \
      "$dlog" | tail -12
  } >> "$dlog"
  head=$(git -C "$V/vllm" rev-parse HEAD)
  now_tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')
  st DEPLOY-END-$label $rc "head=$head want=$sha tree=$now_tree want=$tree $(tail -3 "$dlog" | tr '\n' ' ' | head -c 240)"
  sleep 20
  boot_check "$OUT/boot-$label.txt" "$mode" "$depth" "$doprof"
  if [[ -n $tree && ( $head != "$sha" || $now_tree != "$tree" ) ]]; then
    st DEPLOY-PROVENANCE-$label 1 "head/tree mismatch; see $dlog"
    return 1
  fi
  gate "$OUT/boot-$label.txt" "$mode" "$depth" "$doprof" || return 1
  return $rc
}

launcher_backup() {
  if grep -q -- '--async-scheduling-depth' "$LAUNCH"; then
    [[ -f $LAUNCH_BAK ]] || { st LAUNCHER-DIRTY 1 "flag present, no backup in $OUT; needs a human"; return 1; }
    cp -a "$LAUNCH_BAK" "$LAUNCH" || return 1
    st LAUNCHER-RECOVERED 0 "flag was present, restored from $LAUNCH_BAK"
  else
    cp -a "$LAUNCH" "$LAUNCH_BAK" || return 1
    st LAUNCHER-BACKUP 0 "clean copy saved to $LAUNCH_BAK"
  fi
  return 0
}

launcher_depth_on() {
  grep -q -- "--async-scheduling-depth $DEPTH" "$LAUNCH" && { st DEPTH-ON 0 "already appended"; return 0; }
  sed -i "s|--max-num-batched-tokens 9728\$|--max-num-batched-tokens 9728 --async-scheduling-depth $DEPTH|" "$LAUNCH"
  if grep -q -- "--async-scheduling-depth $DEPTH" "$LAUNCH"; then
    st DEPTH-ON 0 "launcher tail=$(tail -1 "$LAUNCH")"
    return 0
  fi
  st DEPTH-ON 1 "sed found no anchor; launcher tail=$(tail -1 "$LAUNCH")"
  return 1
}

launcher_depth_off() {
  [[ -f $LAUNCH_BAK ]] || { st DEPTH-OFF 0 "no backup yet, launcher untouched"; return 0; }
  if cmp -s "$LAUNCH_BAK" "$LAUNCH"; then
    return 0
  fi
  cp -a "$LAUNCH_BAK" "$LAUNCH"
  st DEPTH-OFF $? "launcher restored; tail=$(tail -1 "$LAUNCH")"
}

# dropin_write <probe 0|1> <profile 0|1>: unit env, never argv
dropin_write() {
  local probe=$1 doprof=$2 body='[Service]'
  rm -rf "$DROPIN"
  mkdir -p "$DROPIN" || { st DROPIN 1 "mkdir failed"; return 1; }
  (( probe == 1 )) && body="$body"$'\n'"Environment=\"VLLM_MOE_UNION_PROBE=1\""
  if (( doprof == 1 )); then
    body="$body"$'\n'"Environment=\"PROF=1\""
    body="$body"$'\n'"Environment=\"PROF_DIR=$PROF_DIR\""
  fi
  if [[ $body == '[Service]' ]]; then
    rmdir "$DROPIN" 2>/dev/null
    systemctl --user daemon-reload
    st DROPIN 0 "none; unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
    return 0
  fi
  printf '%s\n' "$body" > "$DROPIN/session2.conf"
  st DROPIN 0 "file=$DROPIN/session2.conf body=$(tr '\n' ' ' < "$DROPIN/session2.conf")"
  systemctl --user daemon-reload
  st DAEMON-RELOAD $? "unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
}

dropin_remove() {
  if [[ -d $DROPIN ]]; then
    rm -rf "$DROPIN"
    st DROPIN-REMOVE $? "rm -rf $DROPIN; experiment env must not ride into the next boot"
    systemctl --user daemon-reload
    st DAEMON-RELOAD $? "unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
  else
    st DROPIN-REMOVE 0 "no drop-in dir"
  fi
}

SAMPLER_PID=0
CELL_PID=0
POOL_CSV=
pool_watch() {
  local mode=$1 cell_pid=${3:-0}
  if [[ $mode == start ]]; then
    POOL_CSV=$2
    printf 'time,running,waiting,gen_tokens,prompt_tokens,usage,preempt,cached_prompt,iter_count,iter_sum,zero_steps\n' > "$POOL_CSV"
    (
      while kill -0 "$cell_pid" 2>/dev/null; do
        printf '%s,%s\n' "$(date +%s.%N)" "$(snap | tr ' ' ',')" >> "$POOL_CSV"
        sleep 5
      done
    ) &
    SAMPLER_PID=$!
    st SAMPLER 0 "pid=$SAMPLER_PID csv=$POOL_CSV cell_pid=$cell_pid"
  else
    if (( SAMPLER_PID != 0 )) && kill -0 "$SAMPLER_PID" 2>/dev/null; then
      kill "$SAMPLER_PID" 2>/dev/null
      wait "$SAMPLER_PID" 2>/dev/null
    fi
    st SAMPLER-STOP 0 "rows=$(( $(wc -l < "$POOL_CSV") - 1 )) csv=$POOL_CSV"
    SAMPLER_PID=0
  fi
}

# the all-decode plateau: row pair with the highest gen rate, prompt flat, all
# streams resident. dz is no-op calls, di steps that delivered outputs.
plateau_read() {
  awk -F, 'NR > 1 {
      if (hast) {
        dt = $1 - pt
        if (dt > 0) {
          dg = $4 - pg; dp = $5 - pp; di = $9 - pi; dz = $11 - pz
          if (dp == 0 && $2 == 7 && dz + di > 0 && dg / dt > best) {
            best = dg / dt; bc = (dz + di) / dt; bz = dz / dt; bf = di / dt
          }
        }
      }
      pt = $1; pg = $4; pp = $5; pi = $9; pz = $11; hast = 1
    }
    END {
      if (best > 0) printf "gen=%.1f calls=%.1f noop=%.1f fwd=%.1f noop_share=%.3f", best, bc, bz, bf, bz / bc
      else printf "no-plateau-sample"
    }' "$1"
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
post_start_profile() {
  local http
  http=$(curl -s -o "$OUT/arm-$1.json" -w '%{http_code}' -m 25 -X POST \
         "$BASE/start_profile" -H 'Content-Type: application/json' \
         -d "{\"max_iterations\":${MAX_ITERS}}")
  [[ $http == 200 ]]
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
    st PROFILER-EXHAUSTED-$label 1 "start accepted but no new trace in ${FLUSH_CAP}s (before=$TRC_BEFORE)"
  else
    st FLUSH-$label 1 "CAP=${FLUSH_CAP}s new=$(( cnt - TRC_BEFORE )) before=$TRC_BEFORE"
  fi
  comm -13 "$OUT/traces-before-$1.txt" <(trace_files) > "$OUT/traces-new-$label.txt"
  return 1
}

LAST_TRIGGER=0
# _watch <label> <profile 0|1>: arm the single window of this boot at steady decode
_watch() {
  local label=$1 doprof=$2
  local t0 pg=-1 pp=-1 dt=0 s="" r w g p u e c ic is z rc
  t0=$(date +%s)
  while (( $(date +%s) - t0 < ARM_CAP )); do
    if ! kill -0 "$CELL_PID" 2>/dev/null; then
      st NO-ARM-$label 2 "cell-exit t=${dt}s last=$(fmt $s)"
      return 2
    fi
    sleep 1
    s=$(snap)
    [[ -z $s ]] && continue
    read -r r w g p u e c ic is z <<< "$s"
    dt=$(( $(date +%s) - t0 ))
    if (( pg >= 0 )) && (( p == pp && g > pg + 30 && r == CONC )); then
      LAST_TRIGGER=1
      st TRIGGER-$label 0 "t=${dt}s need=$CONC dgen=$(( g - pg )) dprompt=0 $(fmt $s)"
      if (( doprof == 1 )); then
        mark_traces "$label"
        post_start_profile "$label" && rc=0 || rc=1
        st WINDOW-ARMED-$label $rc "body=$(tr -d '\n' < "$OUT/arm-$label.json" 2>/dev/null | head -c 120) max_iterations=$MAX_ITERS traces_before=$TRC_BEFORE"
      else
        st WINDOW-SKIP-$label 0 "profile=0 on this boot"
      fi
      return 0
    fi
    pg=$g; pp=$p
    if (( dt > 60 && dt % 30 == 0 )); then st WATCH-$label 0 "t=${dt}s $(fmt $s)"; fi
  done
  st NO-ARM-$label 1 "CAP=${ARM_CAP}s last=$(fmt $s)"
  return 1
}

# sicko:keep bench.py table row, 15 columns: fill conc each ttft ttft95 wall in
# sicko:keep out win sust acc preempt match accwin bg
emit_row() {
  local label=$1 salt=$2 mode=$3 depth=$4 doprof=$5 clog=$6 extra=$7 line
  line=$(grep -E '^\| *[0-9.]+ *\| *[0-9]+ *\|' "$clog" | tail -1)
  [[ -z $line ]] && { st ROW-MISSING-$label 1 "no table row in $clog"; return 1; }
  {
    printf '%s\t%s\t%s\t%s\t%s\t' "$label" "$salt" "$mode" "$depth" "$doprof"
    printf '%s\n' "$line" | tr -d '|' | awk '{ for (i = 1; i <= 15; i++) printf "%s\t", $i }'
    printf '%s\n' "$extra"
  } >> "$ROWS"
  st ROW-$label 0 "$line"
}

# _cell <label> <salt> <mode> <depth> <profile 0|1>
_cell() {
  local label=$1 salt=$2 mode=$3 depth=$4 doprof=$5
  local rc a t0 dt clog=$OUT/n7-$salt.log jlog=$OUT/cell-$salt.json
  local csv=$OUT/pool-$salt.csv maxrun nsamp f
  local r0 w0 g0 p0 u0 e0 c0 i0 s0 z0 r1 w1 g1 p1 u1 e1 c1 ic1 is1 z1
  local dzero diters dgen dprompt dcached dpreempt cps share rows_per_fwd plat
  a=$(wc -l < "$SLOG")
  read -r r0 w0 g0 p0 u0 e0 c0 i0 s0 z0 <<< "$(snap)"
  st CELL-START-$salt 0 "$(bootmark) mode=$mode depth=$depth prof=$doprof fills=$FILLS conc=$CONC dec=$DEC iters0=$i0 zero0=$z0 log=$clog"
  LAST_TRIGGER=0
  t0=$(date +%s)
  timeout -k 60 "$CELL_CAP" "$PY" "$BENCH" --base-url "$BASE" --ctx "$CTX" \
    --fills "$FILLS" --concurrency "$CONC" --decode "$DEC" --salt "$salt" \
    --json "$jlog" > "$clog" 2>&1 &
  CELL_PID=$!
  pool_watch start "$csv" "$CELL_PID"
  _watch "$label" "$doprof"
  wait "$CELL_PID"; rc=$?
  pool_watch stop
  CELL_PID=0
  if (( doprof == 1 )); then
    wait_flush "$label"
    mkdir -p "$OUT/traces"
    while read -r f; do cp -a "$PROF_DIR/$f" "$OUT/traces/" 2>/dev/null; done < "$OUT/traces-new-$label.txt"
    st TRACES-$label 0 "new=$(wc -l < "$OUT/traces-new-$label.txt") copied=$(ls "$OUT/traces" 2>/dev/null | wc -l) size=$(du -sh "$OUT/traces" 2>/dev/null | cut -f1)"
  fi
  maxrun=$(awk -F, 'NR>1 && $2>m {m=$2} END {print m+0}' "$csv")
  nsamp=$(awk 'END {print NR-1}' "$csv")
  read -r r1 w1 g1 p1 u1 e1 c1 ic1 is1 z1 <<< "$(snap)"
  dt=$(( $(date +%s) - t0 ))
  dzero=$(( z1 - z0 )); diters=$(( ic1 - i0 )); dgen=$(( g1 - g0 )); dprompt=$(( p1 - p0 ))
  dcached=$(( c1 - c0 )); dpreempt=$(( e1 - e0 ))
  if (( dzero + diters > 0 )); then
    cps=$(awk -v a="$(( dzero + diters ))" -v b="$dt" 'BEGIN{printf "%.1f", a/b}')
    share=$(awk -v a="$dzero" -v b="$(( dzero + diters ))" 'BEGIN{printf "%.3f", a/b}')
    rows_per_fwd=$(awk -v a="$(( is1 - s0 ))" -v b="$diters" 'BEGIN{printf "%.2f", (b>0)? a/b : 0}')
  else
    cps=NA; share=NA; rows_per_fwd=NA
  fi
  plat=$(plateau_read "$csv")
  st CELL-END-$salt $rc "t=${dt}s json=$([[ -s $jlog ]] && echo yes || echo no) trigger=$LAST_TRIGGER maxrun=$maxrun nsamp=$nsamp dzero=$dzero dforwards=$diters calls_per_s=$cps noop_share=$share rows_per_fwd=$rows_per_fwd dgen=$dgen dprompt=$dprompt dcached=$dcached dpreempt=$dpreempt usage1=$u1 plateau[$plat]"
  st TEL-$salt 0 "$(grep -m1 'tel=' "$clog" | tr -s ' ')"
  if [[ $mode == probe ]]; then
    awk -v a="$a" '/MOE-UNION rank=/ { if (NR >= a) print }' "$SLOG" > "$OUT/drains-$salt.log"
    st DRAINS-$salt 0 "accepted=$(grep -c 'accepted=1' "$OUT/drains-$salt.log") rejected=$(grep -c 'accepted=0' "$OUT/drains-$salt.log") byrank=$(grep -oE 'rank=[0-9]+' "$OUT/drains-$salt.log" | sort | uniq -c | tr '\n' ' ')"
  fi
  emit_row "$label" "$salt" "$mode" "$depth" "$doprof" "$clog" \
    "$(printf 'dzero\t%s\tdforwards\t%s\tcalls_per_s\t%s\tnoop_share\t%s\tplateau\t%s' \
       "$dzero" "$diters" "$cps" "$share" "$plat")"
  return $rc
}

# sicko:keep accept_window parks a ~1M-token prompt in the prefix cache, so it
# sicko:keep runs after the timing draw of its boot, never before it.
accept_window() {
  local label=$1 salt=$2 rc log=$OUT/accwin-$label.log
  idle_gate pre-accwin-$label 60 || st GATE-WARN 1 "not idle before accept_window $label"
  timeout -k 30 "$ACC_CAP" "$PY" "$ACCW" --base-url "$BASE" --salt "$salt" --trials 3 \
    > "$log" 2>&1
  rc=$?
  st ACCWIN-$label $rc "$(grep -E '^MEAN|^warm' "$log" | tr '\n' ' ') trials=$(grep -c '^trial' "$log")"
}

fetch_bundle() {
  local f=$1 sha=$2 tree=$3 ref=$4 got_head got_tree
  [[ -f $f ]] || { st BUNDLE-MISSING 1 "$f not on the box"; return 1; }
  git -C "$V/vllm" fetch -q "$f" "refs/heads/$ref:refs/heads/$ref" >> "$OUT/fetch.log" 2>&1
  got_head=$(git -C "$V/vllm" rev-parse "$ref" 2>/dev/null)
  got_tree=$(git -C "$V/vllm" rev-parse "$ref^{tree}" 2>/dev/null)
  st BUNDLE-$ref "$([[ $got_head == $sha && $got_tree == $tree ]] && echo 0 || echo 1)" \
    "head=$got_head want=$sha tree=$got_tree want=$tree"
  [[ $got_head == $sha && $got_tree == $tree ]]
}

pair_check() {
  local res win in verdict cols
  res=$(awk -F'\t' -v gate="$PAIR_GATE" '
      function num(x) { gsub(/,/, "", x); return x + 0 }
      $1 == "B1" { b1w = num($14); b1i = num($12) }
      $1 == "B2" { b2w = num($14); b2i = num($12) }
      END {
        if (!b1w || !b2w) { print "MISSING - -"; exit }
        wd = (b1w > b2w ? b1w - b2w : b2w - b1w) * 100 / ((b1w + b2w) / 2)
        id = (b2i > b1i ? b2i - b1i : b1i - b2i) * 100 / ((b1i + b2i) / 2)
        printf "%.2f %.2f %s", wd, id, (wd < gate && id < gate ? "VALID" : "VOID-FOR-TIMING")
      }' "$ROWS" 2>/dev/null)
  read -r win in verdict <<< "$res"
  cols=$(awk -F'\t' '$1 ~ /^B[12]$/ { print $1 ": win=" $14 " in=" $12 " sust=" $15 " acc=" $16 " match=" $18 }' "$ROWS" | tr '\n' ' ')
  st PAIR-CHECK 0 "win_drift=${win}% in_drift=${in}% gate=${PAIR_GATE}% $cols"
  if [[ $verdict == VOID-FOR-TIMING ]]; then
    VOID_TIMING=1
    st SESSION-VOID-FOR-TIMING 1 "control pair drifted ${win}%/${in}%; B3/B4 stand on census and counter evidence only"
  else
    VOID_TIMING=0
    st SESSION-VALID 0 "control pair inside ${PAIR_GATE}%; the timing arms of this session stand"
  fi
}

VOID_TIMING=0
RESTORED=0
DEPLOYING=0
restore() {
  launcher_depth_off
  dropin_remove
  DEPLOYING=1
  deploy "$PROD_SHA" "$PROD_TREE" restore prod 0 0
  DEPLOYING=0
  RESTORED=1
}
on_exit() {
  local rc=$?
  (( SAMPLER_PID != 0 )) && kill "$SAMPLER_PID" 2>/dev/null
  (( CELL_PID != 0 )) && kill "$CELL_PID" 2>/dev/null
  st EXIT $rc "session2 left off here; see $STATUS"
  if (( RESTORED == 0 )); then
    launcher_depth_off
    dropin_remove
    if (( DEPLOYING == 1 )); then
      st TRAP-PARTIAL 1 "deploy in flight: env reverted, its own health poll and rollback own the service"
    else
      st TRAP-RESTORE 0 "exited before the restore phase; restoring the shipped tree now"
      restore
    fi
  fi
}

# run_boot <label> <sha> <tree> <mode> <depth 0|1> <profile 0|1> <salt> <accsalt>
run_boot() {
  local label=$1 sha=$2 tree=$3 mode=$4 depth=$5 doprof=$6 salt=$7 accsalt=$8
  st BOOT-START-$label 0 "sha=$sha mode=$mode depth=$depth profile=$doprof salt=$salt dec=$DEC void=$VOID_TIMING"
  launcher_depth_off
  if (( depth == 1 )); then
    launcher_depth_on || { st BOOT-ABORT-$label 1 "could not set the depth flag"; return 1; }
  fi
  if [[ $mode == probe ]]; then dropin_write 1 "$doprof"; else dropin_write 0 "$doprof"; fi
  DEPLOYING=1
  if ! deploy "$sha" "$tree" "$label" "$mode" "$depth" "$doprof"; then
    DEPLOYING=0
    st BOOT-DEPLOY-FAILED-$label 1 "see $OUT/deploy-$label.log and $OUT/boot-$label.txt"
    return 1
  fi
  DEPLOYING=0
  idle_gate pre-$salt || { st BOOT-ABORT-$label 1 "endpoint not idle before $salt"; return 1; }
  _cell "$label" "$salt" "$mode" "$depth" "$doprof"
  accept_window "$label" "$accsalt"
  st BOOT-END-$label 0 "el=$(elapsed)s"
}

if [[ ${1:-} == --cellstub ]]; then
  OUT=$(mktemp -d); STATUS=$OUT/STATUS.log; ROWS=$OUT/rows.tsv
  SLOG=$OUT/fake.log; : > "$SLOG"; LAUNCH_BAK=$OUT/run-server.sh.orig
  PROF_DIR=$OUT/prof; mkdir -p "$PROF_DIR"
  printf 'label\tsalt\tmode\tdepth\tprofile\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tdzero\tdforwards\tcalls_per_s\tnoop_share\tplateau\n' > "$ROWS"
  echo 0 > "$OUT/snapn"
  snap() {
    local n
    n=$(cat "$OUT/snapn"); n=$(( n + 1 )); echo "$n" > "$OUT/snapn"
    echo "$CONC 0 $(( 800000 + n * 4000 )) 4640000 0.8900 0 $(( n * 10 )) $(( 900 + n * 95 )) $(( 4000 + n * 470 )) $(( 300 + n * 47 ))"
  }
  bootmark() { echo "mainpid=1 boot=stub"; }
  counter_metric_lines() { echo 4; }
  idle_gate() { st GATE-"$1" 0 "stub"; return 0; }
  accept_window() { st ACCWIN-"$1" 0 "MEAN 4.970 n=3 (stub)"; }
  post_start_profile() { echo '{"ok":true}' > "$OUT/arm-$1.json"; return 0; }
  mark_traces() { TRC_BEFORE=0; : > "$OUT/traces-before-$1.txt"; }
  wait_flush() {
    local lab=$1 i
    : > "$OUT/traces-new-$lab.txt"
    for i in 0 1 2 3; do
      echo "dp0_pp${i}_tp0_pcp0_dcp0_ep0_rank${i}.stub.json.gz" >> "$OUT/traces-new-$lab.txt"
      : > "$PROF_DIR/dp0_pp${i}_tp0_pcp0_dcp0_ep0_rank${i}.stub.json.gz"
    done
    st FLUSH-$lab 0 "new=4 (stub)"
  }
  timeout() {
    sleep 14
    printf '| 67.0 | 7 | 1000000 | 264.0 | 270.0 | 470.0 | 14,500 | 210 | 43.2 | 905.5 | 4.90 | 0 | 100%% | 4.95 | 0 |\n'
    printf 'tel= stub in=14500 out=210\n'
    printf 'MOE-UNION rank=0 step=32 rows=5 accepted=1 distinct_total=38\n'
  }
  st STUB 0 "out=$OUT cell+watch+counter-math+row-parse, no endpoint contact"
  _cell stubA 999 prod 0 0
  _cell stubB 998 probe 0 1
  emit_row B1 1 prod 0 0 "$OUT/n7-999.log" "dzero	9000	dforwards	8000	calls_per_s	90.0	noop_share	0.529	plateau	gen=800"
  emit_row B2 2 prod 0 0 "$OUT/n7-999.log" "dzero	9000	dforwards	8000	calls_per_s	90.0	noop_share	0.529	plateau	gen=800"
  pair_check
  echo "VOID_TIMING=$VOID_TIMING (expects 1: B2 win 43.2 vs a 42.2 draw would be 2.4%)"
  printf 'B2\t3\tprod\t0\t0\t67.0\t7\t1000000\t264.0\t270.0\t460.0\t14,200\t210\t42.2\t890.0\t4.90\t0\t100%%\t4.95\t0\tdzero\t9000\tdforwards\t8000\tcalls_per_s\t90.0\tnoop_share\t0.529\tplateau\tgen=800\n' >> "$ROWS"
  pair_check
  echo "--- STATUS.log ---"; grep -E 'PAIR-CHECK|SESSION|CELL-END|WINDOW-ARMED|TRIGGER|FLUSH|DRAINS|VOID' "$STATUS"
  echo "--- rows.tsv ---"; cat "$ROWS"
  echo "--- pool csv ---"; head -4 "$OUT/pool-999.csv"
  rm -rf "$OUT"; exit 0
fi

if [[ ${1:-} == --selftest ]]; then
  st SELFTEST 0 "$(bootmark) zero_lines=$(counter_metric_lines)"
  boot_check "$OUT/selftest-boot.txt" prod 0 0
  cat "$OUT/selftest-boot.txt"
  idle_gate selftest 30
  pool_watch start "$OUT/selftest-pool.csv" $$
  sleep 12
  pool_watch stop
  echo "plateau: $(plateau_read "$OUT/selftest-pool.csv")"
  exit 0
fi

trap on_exit EXIT
trap 'exit 143' INT TERM

st START 0 "host=$(hostname) out=$OUT prod=$PROD_SHA armA=$A_SHA armE=$E_SHA dec=$DEC max_iters=$MAX_ITERS boots=5"
[[ -f $ROWS ]] && mv "$ROWS" "$ROWS.$(date -u +%Y%m%dT%H%M%SZ)"
printf 'label\tsalt\tmode\tdepth\tprofile\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tdzero\tdforwards\tcalls_per_s\tnoop_share\tplateau\n' > "$ROWS"

cat "$V/state/last_good" > "$OUT/pre.txt" 2>&1
{
  echo "# preflight $(now)"
  systemctl --user is-active qwen38-fn.service
  git -C "$V/vllm" rev-parse HEAD 'HEAD^{tree}'
  ls -d "$DROPIN" 2>/dev/null && echo "PREFLIGHT: drop-in dir already present"
  echo "launcher_tail=$(tail -1 "$LAUNCH")"
  bootmark
} >> "$OUT/pre.txt" 2>&1
HEAD_SHA=$(git -C "$V/vllm" rev-parse HEAD)
HC=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$BASE/health")
st PREFLIGHT 0 "unit=$(systemctl --user is-active qwen38-fn.service) health=$HC head=$HEAD_SHA last_good=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null)"
if [[ $HEAD_SHA != "$PROD_SHA" || $HC != 200 ]]; then
  st PREFLIGHT-ABORT 1 "head=$HEAD_SHA health=$HC; expected $PROD_SHA and 200"
  exit 1
fi
launcher_backup || exit 1
idle_gate preflight || { st PREFLIGHT-ABORT 1 "endpoint not idle at preflight: another tenant"; exit 1; }
fetch_bundle "$BUNDLE_A" "$A_SHA" "$A_TREE" unsplit-lab || exit 1
fetch_bundle "$BUNDLE_E" "$E_SHA" "$E_TREE" unsplit-probe-lab || exit 1

run_boot B1 "$PROD_SHA" "$PROD_TREE" prod 0 0 167310 181001
run_boot B2 "$PROD_SHA" "$PROD_TREE" prod 0 0 167311 181002
pair_check
run_boot B3 "$A_SHA" "$A_TREE" counter 1 0 167312 181003
run_boot B4 "$E_SHA" "$E_TREE" probe 0 1 167313 181004
restore
run_boot B5 "$PROD_SHA" "$PROD_TREE" prod 0 0 167314 181005

st DONE 0 "head=$(git -C "$V/vllm" rev-parse HEAD) last_good=$(cut -d' ' -f1 "$V/state/last_good") void_timing=$VOID_TIMING rows=$ROWS"
tar czf "$OUT/session2.tgz" -C "$OUT" . 2>/dev/null
st TAR 0 "artifacts=$OUT/session2.tgz size=$(du -h "$OUT/session2.tgz" | cut -f1)"
exit 0
