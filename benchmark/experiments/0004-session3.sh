#!/usr/bin/env bash
# 0004 session 3: arm C, the cadence phase-align patch (SPEC 2 arm C, promoted to
# night 3 by session 2 7). Box-resident: the sequence lives on the box and the exit
# trap leaves production on the shipped tree (OPS-AGENT THE RULE 5).
#
# Boots, one n7 timing draw each at dec 4096, every shipped control on its own boot:
#   S1 control  bb199515da                 n7 167320
#   S2 control  bb199515da                 n7 167321
#        S1+S2 = validity pair: win avg and in-rate within 2%, else the session is
#        VOID-FOR-TIMING and S3/S4 stand on census and correctness evidence only.
#   S3 arm C    bfb6702ead counter+align   n7 167322, then the correctness triple on
#        the same boot: accept_window, needles, one cold c1 cell at salt 180802.
#   S4 arm C+p  932c00e1a3 probe+align     n7 167323, probe drain period 31 (odd)
#   restore     bb199515da
#   S5 control  bb199515da                 n7 167324
#
# sicko:keep Arm C needs no launcher edit: the gate is the unit env drop-in
# sicko:keep VLLM_PP_PHASE_ALIGN=1, and systemd Environment= carries env, not argv.
# sicko:keep This script reads run-server.sh's tail at preflight and never writes it.
# sicko:keep No CUPTI window on any boot: session 2 measured the torch profiler at
# sicko:keep +8.6% on the cycle wall and an export stall inside the cell, so the
# sicko:keep census comes from vllm:zero_token_steps_total and the probe drains.
#
# sicko:keep Census arithmetic: a cycle is pp_size = 4 dispatched calls. The shipped
# sicko:keep cadence fills two of them (25 rows then 10), so the no-op share is 0.500
# sicko:keep and the real-call share 0.500. One merged 35-row call gives 0.750 no-op
# sicko:keep and 0.250 real. The cycle wall therefore has to come from the dispatched
# sicko:keep call rate (4000/calls), not from the forward rate (2000/fwd), which is
# sicko:keep only equivalent while the split stands.
#
# Run: /home/gab/.local/share/toolsmith/tools/bin/ssh-detached-run \
#        --target vllm@10.0.3.245 --log <driver log> --timeout 5400 \
#        -- 'bash /home/vllm/stacks/qwen38-fn/benchmark-run/0004-session3.sh'
# Modes: --selftest (read-only look at the current boot), --cellstub (cell, watch,
# counter and census math, row parse, pair gate, correctness parses, no endpoint).
# sicko:keep --boots <comma list of S1,S2,S3,S4,restore,S5> re-runs part of the night; a
# sicko:keep prod-only list leaves the shipped tree deployed and skips the restore phase.

set -uo pipefail
PATH=/usr/local/bin:/usr/bin:/bin:$PATH

V=/home/vllm/stacks/qwen38-fn
PY=$V/vllm/.venv/bin/python
BENCH=$V/patchset/benchmark/bench.py
ACCW=$V/patchset/benchmark/accept_window.py
NEEDLES=$V/patchset/benchmark/prefix_state_check.py
CLI=$V/bin/qwen38-fn
BASE=http://127.0.0.1:8000
SLOG=$V/logs/current.log
LAUNCH=$V/bin/run-server.sh
DROPIN=/home/vllm/.config/systemd/user/qwen38-fn.service.d
OUT=$V/logs/session3
STATUS=$OUT/STATUS.log
ROWS=$OUT/rows.tsv
BUNDLE_C=/tmp/0004-armc-lab.bundle
BUNDLE_CP=/tmp/0004-armc-probe-lab.bundle

PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f
PROD_TREE=c76a5004b934ce65f77c42d2b7506f3047f755ca
C_SHA=bfb6702ead6f30b7e7dfe8ae5aa239cb5745bf78
C_TREE=b433b5912d1732a81321522b93cfa7f60c4d5977
CP_SHA=932c00e1a31f990f7f4f3d08b237ac01cbe36577
CP_TREE=08df253ab8142fe0587dcc69eae7e88c873f2d1b

CTX=1000000
N7_FILLS=67
N7_CONC=7
DEC=4096
C1_FILLS=100
C1_CONC=1
C1_DEC=4096
C1_SALT=180802
PP_CALLS=4
CELL_CAP=1700
GATE_CAP=150
ARM_CAP=620
ACC_CAP=600
NEEDLE_CAP=900
DUMP_GLOB=/tmp/moe-union-rank*.json
PAIR_GATE=2.0
MERGE_SHARE=0.70
SPLIT_SHARE=0.55
# sicko:keep session 2's three shipped controls at this shape, for the sanity band.
ANCHOR_WIN=62.0
ANCHOR_SUST=871

mkdir -p "$OUT"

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

# snap order: running waiting gen prompt usage preempt cached
# iter_count iter_sum zero_steps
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

align_env_lines() {
  local pid
  pid=$(systemctl --user show --value -p MainPID qwen38-fn.service)
  tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -c '^VLLM_PP_PHASE_ALIGN=1$'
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

# boot_check <out-file> <mode: prod|align|align-probe>
boot_check() {
  local out=$1 mode=$2
  local slice probe prof_route zero_lines align_lines
  slice=$(post_banner_slice)
  pick() {
    local v
    v=$(printf '%s\n' "$slice" | grep -m1 -oE "$1")
    printf '%s\n' "${v:-$2}"
  }
  probe=$(printf '%s\n' "$slice" | grep -c 'union probe ACTIVE')
  prof_route=$(printf '%s\n' "$slice" | grep -c 'Route: /start_profile')
  zero_lines=$(counter_metric_lines)
  align_lines=$(align_env_lines)
  {
    echo "# session3 boot check $(now) mode=$mode $(bootmark)"
    pick 'V1 LLM engine \([^)]*\)' BANNER-MISSING
    pick "max_num_batched_tokens': 9728" MAX-BATCHED-TOKENS-MISSING
    pick 'Setting attention block size to [0-9]+' BLOCK-SIZE-MISSING
    pick 'kv cache group sizes \([0-9, ]+\)' GROUP-SIZES-MISSING
    pick 'GPU KV cache size: [0-9,]+ tokens' POOL-MISSING
    pick "speculative_config=SpeculativeConfig\(method=[a-z']+" SPEC-MISSING
    printf 'probe_active_lines=%s (mode=%s)\n' "$probe" "$mode"
    printf 'profile_route_lines=%s (session 3 arms no CUPTI window, wants 0)\n' "$prof_route"
    printf 'zero_token_metric_lines=%s (counter tree wants >=1, shipped wants 0)\n' "$zero_lines"
    printf 'align_env_lines=%s (align tree wants 1, shipped wants 0)\n' "$align_lines"
    echo 'banner_caveat=the banner moves only on a wheel install, so provenance is the head/tree pair below plus the deploy log'
    printf 'error_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c ' ERROR ')"
    printf 'traceback_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c 'Traceback')"
    echo "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')"
    echo "last_good=$(cat "$V/state/last_good" 2>/dev/null)"
    echo "unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
    echo "launcher_tail=$(tail -1 "$LAUNCH")"
    curl -s -m 8 -o /dev/null -w 'health_http=%{http_code}\n' "$BASE/health"
  } > "$out" 2>&1
  st BOOT-CHECK-$(basename "$out" .txt) 0 "file=$out $(grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' "$out") probe=$probe route=$prof_route zero_lines=$zero_lines align_env=$align_lines"
}

# gate <boot-file> <mode>: hard conditions per boot
gate() {
  local f=$1 mode=$2
  local pr pn zl al errs
  pr=$(grep -oE 'probe_active_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pn=$(grep -oE 'profile_route_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  zl=$(grep -oE 'zero_token_metric_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  al=$(grep -oE 'align_env_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  errs=$(grep -oE 'error_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  if [[ $mode == align-probe ]]; then
    (( ${pr:-0} >= 1 )) || { st GATE-FAIL 1 "$f: probe did not print its ACTIVE line"; return 1; }
  elif (( ${pr:-0} != 0 )); then
    st GATE-FAIL 1 "$f: probe ACTIVE on a non-probe boot"; return 1
  fi
  if [[ $mode == prod ]]; then
    (( ${zl:-0} == 0 )) || { st GATE-FAIL 1 "$f: counter metric present on the shipped tree"; return 1; }
    (( ${al:-0} == 0 )) || { st GATE-FAIL 1 "$f: VLLM_PP_PHASE_ALIGN in the unit env of a shipped boot"; return 1; }
  else
    (( ${zl:-0} >= 1 )) || { st GATE-FAIL 1 "$f: counter metric absent on the $mode tree"; return 1; }
    (( ${al:-0} >= 1 )) || { st GATE-FAIL 1 "$f: VLLM_PP_PHASE_ALIGN=1 not in the serving process env"; return 1; }
  fi
  (( ${pn:-0} == 0 )) || { st GATE-FAIL 1 "$f: profiler route armed, session 3 forbids a CUPTI window"; return 1; }
  (( ${errs:-0} == 0 )) || st GATE-WARN 1 "$f: $errs ERROR lines after the banner"
  st GATE-OK 0 "$f: mode=$mode probe=$pr route=$pn zero_lines=$zl align_env=$al"
  return 0
}

# deploy <sha> <expect-tree> <label> <mode>
deploy() {
  local sha=$1 tree=$2 label=$3 mode=$4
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
  boot_check "$OUT/boot-$label.txt" "$mode"
  if [[ -n $tree && ( $head != "$sha" || $now_tree != "$tree" ) ]]; then
    st DEPLOY-PROVENANCE-$label 1 "head/tree mismatch; see $dlog"
    return 1
  fi
  gate "$OUT/boot-$label.txt" "$mode" || return 1
  return $rc
}

# dropin_write <align 0|1> <probe 0|1>: unit env only, never argv
dropin_write() {
  local align=$1 probe=$2 body='[Service]'
  rm -rf "$DROPIN"
  mkdir -p "$DROPIN" || { st DROPIN 1 "mkdir failed"; return 1; }
  (( align == 1 )) && body="$body"$'\n'"Environment=\"VLLM_PP_PHASE_ALIGN=1\""
  (( probe == 1 )) && body="$body"$'\n'"Environment=\"VLLM_MOE_UNION_PROBE=1\""
  if [[ $body == '[Service]' ]]; then
    rmdir "$DROPIN" 2>/dev/null
    systemctl --user daemon-reload
    st DROPIN 0 "none; unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
    return 0
  fi
  printf '%s\n' "$body" > "$DROPIN/session3.conf"
  st DROPIN 0 "file=$DROPIN/session3.conf body=$(tr '\n' ' ' < "$DROPIN/session3.conf")"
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

# sicko:keep plateau_read <csv> <running-target> <counter 0|1>: the all-decode
# sicko:keep sample with the highest generation rate, prompt flat. dz counts no-op
# sicko:keep calls and di the steps that delivered outputs. cycleC is pp_size calls
# sicko:keep per cycle and exists only where the call counter lives; cycle2 assumes
# sicko:keep the split's two forwards per cycle, which is how a shipped control boot
# sicko:keep reads its cycle wall.
plateau_read() {
  awk -F, -v want="$2" -v hasz="$3" -v ncalls="$PP_CALLS" 'NR > 1 {
      if (hast) {
        dt = $1 - pt
        if (dt > 0) {
          dg = $4 - pg; dp = $5 - pp; di = $9 - pi; dz = $11 - pz
          if (dp == 0 && $2 == want && dz + di > 0 && dg / dt > best) {
            best = dg / dt; bc = (dz + di) / dt; bz = dz / dt; bf = di / dt
          }
        }
      }
      pt = $1; pg = $4; pp = $5; pi = $9; pz = $11; hast = 1
    }
    END {
      if (best <= 0 || bf <= 0) { printf "no-plateau-sample"; exit }
      printf "gen=%.1f fwd=%.1f", best, bf
      if (hasz + 0 >= 1)
        printf " noop=%.1f calls=%.1f noop_share=%.3f real_share=%.3f cycleC=%.2f", bz, bc, bz / bc, 1 - bz / bc, 1000 * ncalls / bc
      else
        printf " noop=absent calls=absent noop_share=absent real_share=absent cycleC=absent"
      if (hasz + 0 >= 1) printf " cycle2=%.2f tok_per_cycle=%.1f", 2000 / bf, best * ncalls / bc
      else printf " cycle2=%.2f tok_per_cycle=%.1f", 2000 / bf, best * 2 / bf
    }' "$1"
}

# _watch <label> <conc-target>: record the moment the cell reaches steady decode.
_watch() {
  local label=$1 want=$2
  local t0 pg=-1 pp=-1 dt=0 s="" r w g p u e c ic is z
  t0=$(date +%s)
  while (( $(date +%s) - t0 < ARM_CAP )); do
    if ! kill -0 "$CELL_PID" 2>/dev/null; then
      st NO-TRIGGER-$label 2 "cell-exit t=${dt}s last=$(fmt $s)"
      return 2
    fi
    sleep 1
    s=$(snap)
    [[ -z $s ]] && continue
    read -r r w g p u e c ic is z <<< "$s"
    dt=$(( $(date +%s) - t0 ))
    if (( pg >= 0 )) && (( p == pp && g > pg + 30 && r == want )); then
      st TRIGGER-$label 0 "t=${dt}s need=$want dgen=$(( g - pg )) dprompt=0 $(fmt $s)"
      return 0
    fi
    pg=$g; pp=$p
    if (( dt > 60 && dt % 60 == 0 )); then st WATCH-$label 0 "t=${dt}s $(fmt $s)"; fi
  done
  st NO-TRIGGER-$label 1 "CAP=${ARM_CAP}s last=$(fmt $s)"
  return 1
}

# census <label> <plateau-string> <drains-file>: arm C's gate, read on the same
# boot as its timing draw (session 2 7.1).
census() {
  local label=$1 plat=$2 drains=$3
  local share classes n35 verdict
  share=$(printf '%s' "$plat" | grep -oE 'noop_share=[0-9.]+' | cut -d= -f2)
  verdict=UNKNOWN
  if [[ -n $share ]]; then
    verdict=$(awk -v s="$share" -v hi="$MERGE_SHARE" -v lo="$SPLIT_SHARE" \
      'BEGIN { if (s >= hi) print "MERGED-ONE-CLASS"; else if (s <= lo) print "SPLIT-STANDS"; else print "PARTIAL" }')
  fi
  if [[ -n $drains && -f $drains ]]; then
    classes=$(grep -oE 'rows=[0-9]+' "$drains" | sort | uniq -c | tr -s ' \n' ' ')
    n35=$(grep 'accepted=1' "$drains" | grep -c 'rows=35')
    st CENSUS-$label 0 "noop_share=${share:-absent} verdict=$verdict rows35_drains=$n35 drain_classes[$classes]"
  else
    st CENSUS-$label 0 "noop_share=${share:-absent} verdict=$verdict"
  fi
}

# sicko:keep bench.py table row, 15 columns: fill conc each ttft ttft95 wall in
# sicko:keep out win sust acc preempt match accwin bg
emit_row() {
  local label=$1 salt=$2 mode=$3 shape=$4 clog=$5 extra=$6 line
  line=$(grep -E '^\| *[0-9.]+ *\| *[0-9]+ *\|' "$clog" | tail -1)
  [[ -z $line ]] && { st ROW-MISSING-$label 1 "no table row in $clog"; return 1; }
  {
    printf '%s\t%s\t%s\t%s\t' "$label" "$salt" "$mode" "$shape"
    printf '%s\n' "$line" | tr -d '|' | awk '{ for (i = 1; i <= 15; i++) printf "%s\t", $i }'
    printf '%s\n' "$extra"
  } >> "$ROWS"
  st ROW-$label 0 "$line"
}

# _cell <label> <salt> <mode> <shape> <fills> <conc> <dec>
_cell() {
  local label=$1 salt=$2 mode=$3 shape=$4 fills=$5 conc=$6 dec=$7
  local rc=0 a clog jlog csv maxrun nsamp bmsame t0 dt
  local r0 w0 g0 p0 u0 e0 c0 i0 s0 z0 r1 w1 g1 p1 u1 e1 c1 ic1 is1 z1
  local dzero diters dgen dprompt dcached dpreempt cps share real cycle plat
  local hasz=0
  [[ $mode == prod ]] || hasz=1
  clog=$OUT/$shape-$salt.log
  jlog=$OUT/cell-$salt.json
  csv=$OUT/pool-$salt.csv
  a=$(wc -l < "$SLOG")
  read -r r0 w0 g0 p0 u0 e0 c0 i0 s0 z0 <<< "$(snap)"
  bmsame=$(bootmark)
  st CELL-START-$salt 0 "$bmsame mode=$mode shape=$shape fills=$fills conc=$conc dec=$dec iters0=$i0 zero0=$z0 log=$clog"
  t0=$(date +%s)
  timeout -k 60 "$CELL_CAP" "$PY" "$BENCH" --base-url "$BASE" --ctx "$CTX" \
    --fills "$fills" --concurrency "$conc" --decode "$dec" --salt "$salt" \
    --json "$jlog" > "$clog" 2>&1 &
  CELL_PID=$!
  pool_watch start "$csv" "$CELL_PID"
  _watch "$label" "$conc"
  wait "$CELL_PID"; rc=$?
  pool_watch stop
  CELL_PID=0
  maxrun=$(awk -F, 'NR>1 && $2>m {m=$2} END {print m+0}' "$csv")
  nsamp=$(awk 'END {print NR-1}' "$csv")
  read -r r1 w1 g1 p1 u1 e1 c1 ic1 is1 z1 <<< "$(snap)"
  dt=$(( $(date +%s) - t0 ))
  dzero=$(( z1 - z0 )); diters=$(( ic1 - i0 )); dgen=$(( g1 - g0 )); dprompt=$(( p1 - p0 ))
  dcached=$(( c1 - c0 )); dpreempt=$(( e1 - e0 ))
  if (( hasz == 1 && dzero + diters > 0 )); then
    cps=$(awk -v a="$(( dzero + diters ))" -v b="$dt" 'BEGIN{printf "%.1f", a/b}')
    share=$(awk -v a="$dzero" -v b="$(( dzero + diters ))" 'BEGIN{printf "%.3f", a/b}')
    real=$(awk -v a="$diters" -v b="$(( dzero + diters ))" 'BEGIN{printf "%.3f", a/b}')
    cycle=$(awk -v a="$(( dzero + diters ))" -v b="$dt" -v n="$PP_CALLS" \
      'BEGIN{printf "%.2f", (a>0)? 1000*n*b/a : 0}')
  else
    dzero=absent; cps=absent; share=absent; real=absent; cycle=absent
  fi
  plat=$(plateau_read "$csv" "$conc" "$hasz")
  if [[ $bmsame == "$(bootmark)" ]]; then bmsame=yes; else bmsame=NO-RESTARTED; fi
  st CELL-END-$salt $rc "t=${dt}s json=$([[ -s $jlog ]] && echo yes || echo no) maxrun=$maxrun nsamp=$nsamp bootmark_same=$bmsame dzero=$dzero dforwards=$diters whole_cell_calls_per_s=$cps noop_share=$share real_share=$real cycle_cell=$cycle dgen=$dgen dprompt=$dprompt dcached=$dcached dpreempt=$dpreempt usage1=$u1 plateau[$plat]"
  st TEL-$salt 0 "$(grep -m1 'tel=' "$clog" | tr -s ' ')"
  if [[ $mode == align-probe ]]; then
    awk -v a="$a" '/MOE-UNION rank=/ { if (NR >= a) print }' "$SLOG" > "$OUT/drains-$salt.log"
    st DRAINS-$salt 0 "accepted=$(grep -c 'accepted=1' "$OUT/drains-$salt.log") rejected=$(grep -c 'accepted=0' "$OUT/drains-$salt.log") byrank=$(grep -oE 'rank=[0-9]+' "$OUT/drains-$salt.log" | sort | uniq -c | tr '\n' ' ')"
    fetch_probe_dumps "$label"
    census "$label" "$plat" "$OUT/drains-$salt.log"
  elif [[ $mode == align ]]; then
    census "$label" "$plat" ""
  fi
  emit_row "$label" "$salt" "$mode" "$shape" "$clog" \
    "$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' \
        "$dzero" "$diters" "$cps" "$share" "$real" "$cycle" "$maxrun" "$bmsame" "$plat")"
  return $rc
}

# sicko:keep accept_window parks a ~1M-token prompt in the prefix cache, so it
# sicko:keep runs after the timing draw of its boot, never before it.
accept_window() {
  local label=$1
  local salt=$2 rc log
  log=$OUT/accwin-$label.log
  idle_gate pre-accwin-$label 60 || st GATE-WARN 1 "not idle before accept_window $label"
  timeout -k 30 "$ACC_CAP" "$PY" "$ACCW" --base-url "$BASE" --salt "$salt" --trials 3 \
    > "$log" 2>&1
  rc=$?
  st ACCWIN-$label $rc "$(grep -E '^MEAN|^warm' "$log" | tr '\n' ' ') trials=$(grep -c '^trial' "$log")"
}

# sicko:keep needles (prefix_state_check) asks the model to repeat two random hex
# sicko:keep codes it cannot guess, cold, warm from the cache, and after one grown
# sicko:keep turn: 9 serial checks plus a concurrent round. A cadence change moves
# sicko:keep when sampled tokens reach the engine, so a wrong ring slot shows up
# sicko:keep here as a lost needle rather than as a slower cell.
needles() {
  local label=$1
  local rc log
  log=$OUT/needles-$label.log
  idle_gate pre-needles-$label 120 || st GATE-WARN 1 "not idle before needles $label"
  timeout -k 30 "$NEEDLE_CAP" "$PY" "$NEEDLES" --base-url "$BASE" \
    --depth 20000 --trials 3 --sessions 4 > "$log" 2>&1
  rc=$?
  st NEEDLES-$label $rc "ok=$(grep -c 'needles_ok=True' "$log") bad=$(grep -c 'needles_ok=False' "$log") baseline=$(grep -m1 -oE 'cold baseline: [0-9]+/[0-9]+' "$log") verdict=$(grep -m1 'VERDICT' "$log" | sed 's/^ *//')"
  return $rc
}

# correctness <label>: arm C's non-timing gates, after the timing cell of the boot.
correctness() {
  local label=$1 rcn=0 c1rc=0 n7row c1row
  needles "$label"; rcn=$?
  idle_gate pre-c1-$label || st GATE-WARN 1 "not idle before the cold c1 cell"
  _cell "$label-c1" "$C1_SALT" align c1 "$C1_FILLS" "$C1_CONC" "$C1_DEC"
  c1rc=$?
  n7row=$(awk -F'\t' -v l="$label" '$1==l {print "acc="$15 " match="$17 " preempt="$16}' "$ROWS" | tail -1)
  c1row=$(awk -F'\t' -v l="$label-c1" '$1==l {print "acc="$15 " match="$17 " preempt="$16}' "$ROWS" | tail -1)
  st GATES-$label "$(( rcn != 0 || c1rc != 0 ))" "needles_rc=$rcn c1_cell_rc=$c1rc n7[$n7row] c1[$c1row]"
}

fetch_probe_dumps() {
  local tag=$1
  local f dir
  dir=$OUT/probe-dumps-$tag
  mkdir -p "$dir"
  for f in $DUMP_GLOB; do
    [[ -f $f ]] && cp -a "$f" "$dir/" 2>/dev/null
  done
  st PROBE-DUMPS-$tag 0 "dir=$dir files=$(ls "$dir" 2>/dev/null | wc -l) src=$(stat -c '%y %s %n' $DUMP_GLOB 2>/dev/null | tr '\n' ';')"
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
      $1 == "S1" { s1w = num($13); s1i = num($11) }
      $1 == "S2" { s2w = num($13); s2i = num($11) }
      END {
        if (!s1w || !s2w) { print "MISSING - -"; exit }
        wd = (s1w > s2w ? s1w - s2w : s2w - s1w) * 100 / ((s1w + s2w) / 2)
        id = (s2i > s1i ? s2i - s1i : s1i - s2i) * 100 / ((s1i + s2i) / 2)
        printf "%.2f %.2f %s", wd, id, (wd < gate && id < gate ? "VALID" : "VOID-FOR-TIMING")
      }' "$ROWS" 2>/dev/null)
  read -r win in verdict <<< "$res"
  if [[ $win == MISSING ]]; then
    VOID_TIMING=1
    st PAIR-MISSING 1 "no S1/S2 n7 rows in $ROWS; this run carries no timing claim"
    return 1
  fi
  cols=$(awk -F'\t' '$1 ~ /^S[125]$/ { print $1 ": win=" $13 " in=" $11 " sust=" $14 " acc=" $15 " match=" $17 }' "$ROWS" | tr '\n' ' ')
  st PAIR-CHECK 0 "win_drift=${win}% in_drift=${in}% gate=${PAIR_GATE}% $cols"
  if [[ $verdict == VOID-FOR-TIMING ]]; then
    VOID_TIMING=1
    st SESSION-VOID-FOR-TIMING 1 "control pair drifted ${win}%/${in}%; S3/S4 stand on census and correctness evidence only"
  else
    VOID_TIMING=0
    st SESSION-VALID 0 "control pair inside ${PAIR_GATE}%; the timing arms of this session stand"
  fi
  local sanity
  sanity=$(awk -F'\t' -v a="$ANCHOR_WIN" -v s="$ANCHOR_SUST" '
      function num(x) { gsub(/,/, "", x); return x + 0 }
      $1 ~ /^S[12]$/ && $4 == "n7" { w = num($13); u = num($14); n++; sw += w; su += u }
      END {
        if (!n) exit
        printf "mean_win=%.2f anchor=%s mean_sust=%.0f anchor=%s", sw / n, a, su / n, s
      }' "$ROWS" 2>/dev/null)
  [[ -n $sanity ]] && st SANITY-CONTROLS 0 "$sanity"
}

VOID_TIMING=0
RESTORED=0
DEPLOYING=0
restore() {
  dropin_remove
  DEPLOYING=1
  deploy "$PROD_SHA" "$PROD_TREE" restore prod
  DEPLOYING=0
  fetch_probe_dumps s4-exit
  RESTORED=1
}
on_exit() {
  local rc=$?
  (( SAMPLER_PID != 0 )) && kill "$SAMPLER_PID" 2>/dev/null
  (( CELL_PID != 0 )) && kill "$CELL_PID" 2>/dev/null
  st EXIT $rc "session3 left off here; see $STATUS"
  if (( RESTORED == 0 )); then
    dropin_remove
    if (( DEPLOYING == 1 )); then
      st TRAP-PARTIAL 1 "deploy in flight: env reverted, its own health poll and rollback own the service"
    else
      st TRAP-RESTORE 0 "exited before the restore phase; restoring the shipped tree now"
      restore
    fi
  fi
}

# run_boot <label> <sha> <tree> <mode> <align 0|1> <probe 0|1> <salt> <accsalt> [triple]
run_boot() {
  local label=$1 sha=$2 tree=$3 mode=$4 align=$5 probe=$6 salt=$7 accsalt=$8 triple=${9:-}
  local rc=0
  st BOOT-START-$label 0 "sha=$sha mode=$mode align=$align probe=$probe salt=$salt dec=$DEC void=$VOID_TIMING"
  dropin_write "$align" "$probe"
  DEPLOYING=1
  if ! deploy "$sha" "$tree" "$label" "$mode"; then
    DEPLOYING=0
    st BOOT-DEPLOY-FAILED-$label 1 "see $OUT/deploy-$label.log and $OUT/boot-$label.txt"
    return 1
  fi
  DEPLOYING=0
  idle_gate pre-$salt || { st BOOT-ABORT-$label 1 "endpoint not idle before $salt"; return 1; }
  _cell "$label" "$salt" "$mode" n7 "$N7_FILLS" "$N7_CONC" "$DEC"
  rc=$?
  accept_window "$label" "$accsalt"
  if [[ $triple == triple ]]; then
    idle_gate pre-triple-$label || { st BOOT-ABORT-$label 1 "endpoint not idle before the correctness triple"; return 1; }
    correctness "$label"
  fi
  st BOOT-END-$label $rc "el=$(elapsed)s cell_rc=$rc"
  return $rc
}

if [[ ${1:-} == --cellstub ]]; then
  OUT=$(mktemp -d); STATUS=$OUT/STATUS.log; ROWS=$OUT/rows.tsv
  SLOG=$OUT/fake.log; : > "$SLOG"
  DUMP_GLOB="$OUT/fake-dump-rank*.json"
  for n in 0 1 2 3; do echo '{}' > "$OUT/fake-dump-rank$n.json"; done
  printf 'label\tsalt\tmode\tshape\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tdzero\tdforwards\tcalls_per_s\tnoop_share\treal_share\tcycle_cell\tmaxrun\tbmsame\tplateau\n' > "$ROWS"
  echo 0 > "$OUT/snapn"
  snap() {
    local n
    n=$(cat "$OUT/snapn"); n=$(( n + 1 )); echo "$n" > "$OUT/snapn"
    echo "$N7_CONC 0 $(( 800000 + n * 4000 )) 4640000 0.8900 0 $(( n * 10 )) $(( 900 + n * 47 )) $(( 4000 + n * 235 )) $(( 300 + n * 141 ))"
  }
  bootmark() { echo "mainpid=1 boot=stub"; }
  counter_metric_lines() { echo 4; }
  align_env_lines() { echo 1; }
  idle_gate() { st GATE-"$1" 0 "stub"; return 0; }
  accept_window() { st ACCWIN-"$1" 0 "MEAN 4.970 n=3 (stub)"; }
  needles() {
    printf '    cold    needles_ok=True\n    warm    needles_ok=True\n  cold baseline: 3/3 recovered both needles\nVERDICT: cache hits and grown turns resume the same state as cold runs\n' > "$OUT/needles-$1.log"
    st NEEDLES-"$1" 0 "ok=$(grep -c 'needles_ok=True' "$OUT/needles-$1.log") baseline=$(grep -m1 -oE 'cold baseline: [0-9]+/[0-9]+' "$OUT/needles-$1.log") (stub)"
    return 0
  }
  timeout() {
    sleep 12
    printf '| 67.0 | 7 | 1000000 | 264.0 | 270.0 | 470.0 | 13,322 | 210 | 62.0 | 871.0 | 4.90 | 0 | 100%% | 4.95 | 0 |\n'
    printf 'tel= stub in=13322 out=210\n'
    printf 'MOE-UNION rank=0 step=31 rows=35 accepted=1 distinct_total=2990\n' >> "$SLOG"
    printf 'MOE-UNION rank=1 step=62 rows=35 accepted=1 distinct_total=3010\n' >> "$SLOG"
    printf 'MOE-UNION rank=0 step=93 rows=35 accepted=0 distinct_total=0\n' >> "$SLOG"
  }
  st STUB 0 "out=$OUT cell+watch+counter-math+census+row-parse, no endpoint contact"
  _cell S1 1 prod n7 "$N7_FILLS" "$N7_CONC" "$DEC"
  _cell S4 4 align-probe n7 "$N7_FILLS" "$N7_CONC" "$DEC"
  correctness S4
  printf 'S1\t1\tprod\tn7\t67.0\t7\t1000000\t264.0\t270.0\t470.0\t13,322\t210\t62.0\t871.0\t4.90\t0\t100%%\t4.95\t0\tabsent\tabsent\tabsent\tabsent\tabsent\tabsent\t7\tyes\tgen=814.0 fwd=46.5 noop=absent cycle2=42.96\n' >> "$ROWS"
  printf 'S2\t2\tprod\tn7\t67.0\t7\t1000000\t263.0\t270.0\t469.0\t13,294\t210\t61.8\t870.0\t4.90\t0\t100%%\t4.95\t0\tabsent\tabsent\tabsent\tabsent\tabsent\tabsent\t7\tyes\tgen=813.0 fwd=46.4 noop=absent cycle2=43.06\n' >> "$ROWS"
  pair_check
  echo "--- expect: S1 noop=absent, S4 noop_share=0.750 CENSUS MERGED-ONE-CLASS with rows=35 drains counted, pair VALID ---"
  census S3 "gen=1030.0 fwd=25.8 noop=77.4 calls=103.2 noop_share=0.750 real_share=0.250 cycleC=38.76 cycle2=77.52 tok_per_cycle=40.0" ""
  census S2 "gen=814.0 fwd=46.5 noop=46.5 calls=93.0 noop_share=0.500 real_share=0.500 cycleC=43.01 cycle2=42.96 tok_per_cycle=35.0" ""
  census S9 "gen=900.0 fwd=40.0 noop=44.0 calls=84.0 noop_share=0.524 real_share=0.476 cycleC=47.62 cycle2=50.00 tok_per_cycle=45.0" ""
  grep -E 'CENSUS|PAIR-CHECK|SESSION|SANITY|CELL-END|DRAINS|GATES|NEEDLES' "$STATUS"
  echo "--- rows.tsv ---"; cat "$ROWS"
  echo "--- pool csv ---"; head -3 "$OUT/pool-1.csv"
  rm -rf "$OUT"; exit 0
fi

if [[ ${1:-} == --selftest ]]; then
  st SELFTEST 0 "$(bootmark) zero_lines=$(counter_metric_lines) align_env=$(align_env_lines)"
  boot_check "$OUT/selftest-boot.txt" prod
  cat "$OUT/selftest-boot.txt"
  idle_gate selftest 30
  pool_watch start "$OUT/selftest-pool.csv" $$
  sleep 12
  pool_watch stop
  plateau=$(plateau_read "$OUT/selftest-pool.csv" 7 "$(counter_metric_lines)")
  echo "plateau: $plateau"
  census selftest "$plateau" ""
  exit 0
fi

trap on_exit EXIT
trap 'exit 143' INT TERM

st START 0 "host=$(hostname) out=$OUT prod=$PROD_SHA armC=$C_SHA armCprobe=$CP_SHA dec=$DEC c1_salt=$C1_SALT boots=5"
[[ -f $ROWS ]] && mv "$ROWS" "$ROWS.$(date -u +%Y%m%dT%H%M%SZ)"
printf 'label\tsalt\tmode\tshape\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tdzero\tdforwards\tcalls_per_s\tnoop_share\treal_share\tcycle_cell\tmaxrun\tbmsame\tplateau\n' > "$ROWS"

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
if grep -qE -- '--async-scheduling-depth|VLLM_PP_PHASE_ALIGN|VLLM_MOE_UNION_PROBE' "$LAUNCH"; then
  st PREFLIGHT-ABORT 1 "launcher line carries a leftover experiment flag; clean $LAUNCH first"
  exit 1
fi
idle_gate preflight || { st PREFLIGHT-ABORT 1 "endpoint not idle at preflight: another tenant"; exit 1; }
fetch_bundle "$BUNDLE_C" "$C_SHA" "$C_TREE" armC-lab || exit 1
fetch_bundle "$BUNDLE_CP" "$CP_SHA" "$CP_TREE" armC-probe-lab || exit 1

BOOTS=${2:-S1,S2,S3,S4,restore,S5}
want() { [[ ",$BOOTS," == *",$1,"* ]]; }
st BOOT-LIST 0 "boots=$BOOTS"
WANT_RESTORE=1
if ! want S3 && ! want S4 && ! want restore; then
  WANT_RESTORE=0
  RESTORED=1
  st RESTORE-SKIP 0 "prod-only partial run: the shipped tree stays deployed, so the trap has nothing to undo"
fi

if want S1; then run_boot S1 "$PROD_SHA" "$PROD_TREE" prod 0 0 167320 181021; fi
if want S2; then run_boot S2 "$PROD_SHA" "$PROD_TREE" prod 0 0 167321 181022; fi
pair_check
if want S3; then
  if run_boot S3 "$C_SHA" "$C_TREE" align 1 0 167322 181023 triple; then
    run_boot S4 "$CP_SHA" "$CP_TREE" align-probe 1 1 167323 181024
  else
    st BOOT-SKIP-S4 1 "S3 did not finish clean; going straight to the restore"
  fi
fi
if (( WANT_RESTORE )); then restore; fi
if want S5; then run_boot S5 "$PROD_SHA" "$PROD_TREE" prod 0 0 167324 181025; fi

st DONE 0 "head=$(git -C "$V/vllm" rev-parse HEAD) last_good=$(cut -d' ' -f1 "$V/state/last_good") void_timing=$VOID_TIMING rows=$ROWS"
tar czf "$OUT/session3.tgz" -C "$OUT" . 2>/dev/null
st TAR 0 "artifacts=$OUT/session3.tgz size=$(du -h "$OUT/session3.tgz" | cut -f1)"
exit 0
