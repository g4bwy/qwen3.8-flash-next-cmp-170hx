#!/usr/bin/env bash
# 0004 session 4: arm D1 (the no-op sleep) and the U census on the shipped
# cadence. The SPEC 4 tree handed the night to D after arm C read "census yes,
# timing flat", and session 3 8 set this order. Box-resident: the sequence lives
# on the box and the exit trap leaves production on the shipped tree (OPS-AGENT
# THE RULE 5).
#
# Boots, one n7 timing draw each at dec 4096, every shipped control on its own
# boot (prefix cache only a fresh boot clears, session 1 3):
#   T1 T2 T3  control bb199515da           n7 167330/167331/167332
#        Validity is on the target column, ms per emitted token, not on win avg:
#        session 3 saw one tree span 9% of cycle ms on a salt alone. All three
#        inside 2% makes the session VALID for timing; otherwise the night is
#        flagged and still judged on the median of the three.
#   T4 arm D1 447e106941 counter, no probe n7 167333, then needles on the same
#        boot. The patch skips the 1 ms sleep of _process_engine_step whenever
#        the batch queue holds an in-flight batch. Acceptance >= 2% on the target
#        column against the control median, no plateau regression, and no other
#        timing column off by more than 3%.
#   T5 census 32bad2c0d5 probe+counter     n7 167334, then one cold c1 cell at
#        salt 180812 to add rows=5 and rows=9-class drains in the same boot.
#        VLLM_MOE_UNION_PROBE=1 only. DUMP_EVERY is 16 here, so the probe writes
#        /tmp/moe-union-rank*.json during the cell instead of only at exit.
#   restore   bb199515da, drop-ins removed, full boot verify
#   T6 control bb199515da                  n7 167335, the fourth control, which
#        ties the morning-to-night drift picture for the target column.
#
# sicko:keep Arm C is CLOSED. No boot of this session sets VLLM_PP_PHASE_ALIGN,
# sicko:keep and boot_check reads the serving process env and FAILS if it appears.
# sicko:keep T5 reuses the arm C probe tree only as a carrier for the probe and
# sicko:keep the odd drain period; with the gate unset its cadence is the shipped
# sicko:keep one, which is the point: U(25) and U(10) are the split's own numbers.
# sicko:keep No launcher edit: systemd Environment= carries env, not argv, and
# sicko:keep this script reads run-server.sh's tail at preflight, never writes it.
# sicko:keep No CUPTI window on any boot: session 2 measured the torch profiler at
# sicko:keep +8.6% on the cycle wall and an export stall inside the cell, so the
# sicko:keep census comes from vllm:zero_token_steps_total and the probe drains.
#
# sicko:keep Census arithmetic: a cycle is pp_size = 4 dispatched calls. The shipped
# sicko:keep cadence fills two of them (25 rows then 10), so the no-op share is 0.500
# sicko:keep and the real-call share 0.500. D1 does not touch the cadence: the share
# sicko:keep has to stay 0.500 on T4, and only the wall can move. The cycle wall
# sicko:keep comes from the dispatched call rate (4000/calls) on a counter boot and
# sicko:keep from two forwards per cycle (2000/fwd) on a shipped boot, which is the
# sicko:keep same number while the split stands. ms per emitted token is that cycle
# sicko:keep wall over the tokens the same plateau sample emits, 1000/gen either way.
#
# Run: /home/gab/.local/share/toolsmith/tools/bin/ssh-detached-run \
#        --target vllm@10.0.3.245 --log <driver log> --timeout 7200 \
#        -- 'bash /home/vllm/stacks/qwen38-fn/benchmark-run/0004-session4.sh'
# Modes: --selftest (read-only look at the current boot), --cellstub (cell, watch,
# counter and census math, row parse, target column, validity and verdict code,
# no endpoint).
# sicko:keep --boots <comma list of T1,T2,T3,T4,T5,restore,T6> re-runs part of the
# sicko:keep night; a prod-only list leaves the shipped tree deployed and skips the
# sicko:keep restore phase.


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
OUT=$V/logs/session4
STATUS=$OUT/STATUS.log
ROWS=$OUT/rows.tsv
BUNDLE_D=/tmp/0004-armd1-lab.bundle
BUNDLE_PC=/tmp/0004-probe-census-lab.bundle

PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f
PROD_TREE=c76a5004b934ce65f77c42d2b7506f3047f755ca
D_SHA=447e106941665b941b8ddd1f809b5791d76fd70f
D_TREE=7d1a55146b2ebf23d253a56dc87c8e5ef2edb461
PC_SHA=32bad2c0d5fd273fd9f572f54f540674828a55e9
PC_TREE=7bcea80ed29bb77f754f50b4a9f7e829f8c5e591

CTX=1000000
N7_FILLS=67
N7_CONC=7
DEC=4096
C1_FILLS=100
C1_CONC=1
C1_DEC=4096
C1_SALT=180812
C1_SALT_SPARE=180813
PP_CALLS=4
CELL_CAP=1700
GATE_CAP=150
ARM_CAP=620
ACC_CAP=600
NEEDLE_CAP=900
DUMP_GLOB=/tmp/moe-union-rank*.json
N_RANKS=4
PAIR_GATE=2.0
D1_GATE=2.0
OTHER_GATE=3.0
# Session 3's census read 0.500 on the shipped cadence and 0.750 with the fence
# merged; anything between the two bands means this boot changed cadence by accident.
MERGE_SHARE=0.70
SPLIT_SHARE=0.55
# sicko:keep session 2 2 and session 3 2 controls at this shape, for the sanity band.
ANCHOR_MSPT=1.363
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

# sicko:keep The env of the serving process, not of the unit file: a drop-in that
# sicko:keep daemon-reload did not pick up, or one left behind, shows up here only.
probe_env_lines() {
  local pid
  pid=$(systemctl --user show --value -p MainPID qwen38-fn.service)
  tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null | grep -c '^VLLM_MOE_UNION_PROBE=1$'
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

# boot_check <out-file> <mode: prod|counter|probe>
boot_check() {
  local out=$1 mode=$2
  local slice probe prof_route zero_lines align_lines probe_env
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
  probe_env=$(probe_env_lines)
  {
    echo "# session4 boot check $(now) mode=$mode $(bootmark)"
    pick 'V1 LLM engine \([^)]*\)' BANNER-MISSING
    pick "max_num_batched_tokens': 9728" MAX-BATCHED-TOKENS-MISSING
    pick 'Setting attention block size to [0-9]+' BLOCK-SIZE-MISSING
    pick 'kv cache group sizes \([0-9, ]+\)' GROUP-SIZES-MISSING
    pick 'GPU KV cache size: [0-9,]+ tokens' POOL-MISSING
    pick "speculative_config=SpeculativeConfig\(method=[a-z']+" SPEC-MISSING
    printf 'probe_active_lines=%s (mode=%s)\n' "$probe" "$mode"
    printf 'profile_route_lines=%s (session 4 arms no CUPTI window, wants 0)\n' "$prof_route"
    printf 'zero_token_metric_lines=%s (counter and probe trees want >=1, shipped wants 0)\n' "$zero_lines"
    printf 'align_env_lines=%s (arm C is closed: every boot of this session wants 0)\n' "$align_lines"
    printf 'probe_env_lines=%s (probe boot wants 1, every other boot wants 0)\n' "$probe_env"
    echo 'banner_caveat=the banner moves only on a wheel install, so provenance is the head/tree pair below plus the deploy log'
    printf 'error_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c ' ERROR ')"
    printf 'traceback_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c 'Traceback')"
    echo "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')"
    echo "last_good=$(cat "$V/state/last_good" 2>/dev/null)"
    echo "unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
    echo "launcher_tail=$(tail -1 "$LAUNCH")"
    curl -s -m 8 -o /dev/null -w 'health_http=%{http_code}\n' "$BASE/health"
  } > "$out" 2>&1
  st BOOT-CHECK-$(basename "$out" .txt) 0 "file=$out $(grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' "$out") probe=$probe probe_env=$probe_env route=$prof_route zero_lines=$zero_lines align_env=$align_lines"
}

# gate <boot-file> <mode>: hard conditions per boot
gate() {
  local f=$1 mode=$2
  local pr pn zl al pe errs
  pr=$(grep -oE 'probe_active_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pn=$(grep -oE 'profile_route_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  zl=$(grep -oE 'zero_token_metric_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  al=$(grep -oE 'align_env_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pe=$(grep -oE 'probe_env_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  errs=$(grep -oE 'error_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  if [[ $mode == probe ]]; then
    (( ${pr:-0} >= 1 )) || { st GATE-FAIL 1 "$f: probe did not print its ACTIVE line"; return 1; }
    (( ${pe:-0} == 1 )) || { st GATE-FAIL 1 "$f: VLLM_MOE_UNION_PROBE=1 not in the serving process env"; return 1; }
  else
    (( ${pr:-0} == 0 )) || { st GATE-FAIL 1 "$f: probe ACTIVE on a non-probe boot"; return 1; }
    (( ${pe:-0} == 0 )) || { st GATE-FAIL 1 "$f: probe env on a non-probe boot"; return 1; }
  fi
  if [[ $mode == prod ]]; then
    (( ${zl:-0} == 0 )) || { st GATE-FAIL 1 "$f: counter metric present on the shipped tree"; return 1; }
  else
    (( ${zl:-0} >= 1 )) || { st GATE-FAIL 1 "$f: counter metric absent on the $mode tree"; return 1; }
  fi
  (( ${al:-0} == 0 )) || { st GATE-FAIL 1 "$f: VLLM_PP_PHASE_ALIGN=1 in the env of a $mode boot; arm C is closed"; return 1; }
  (( ${pn:-0} == 0 )) || { st GATE-FAIL 1 "$f: profiler route armed, session 4 forbids a CUPTI window"; return 1; }
  (( ${errs:-0} == 0 )) || st GATE-WARN 1 "$f: $errs ERROR lines after the banner"
  st GATE-OK 0 "$f: mode=$mode probe=${pr:-0} env=${pe:-0} route=$pn zero_lines=$zl align_env=$al"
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

# dropin_write <probe 0|1>: unit env only, never argv, and never the align gate
dropin_write() {
  local probe=$1 body='[Service]'
  rm -rf "$DROPIN"
  mkdir -p "$DROPIN" || { st DROPIN 1 "mkdir failed"; return 1; }
  (( probe == 1 )) && body="$body"$'\n'"Environment=\"VLLM_MOE_UNION_PROBE=1\""
  if [[ $body == '[Service]' ]]; then
    rmdir "$DROPIN" 2>/dev/null
    systemctl --user daemon-reload
    st DROPIN 0 "none; unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
    return 0
  fi
  printf '%s\n' "$body" > "$DROPIN/session4.conf"
  st DROPIN 0 "file=$DROPIN/session4.conf body=$(tr '\n' ' ' < "$DROPIN/session4.conf")"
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

# sicko:keep census <label> <plateau-string> <drains-file> [shape]: the cadence read
# sicko:keep on the same boot as its timing draw (session 2 7.1). Session 4 expects the
# sicko:keep split on every C7 boot: T4 must not move it and T5 rides it, since U(25)
# sicko:keep and U(10) are the split's own classes. A single stream is 3 empties in
# sicko:keep every 4 calls, so 0.750 is its correct share and only a C7 boot can show
# sicko:keep a merge.
census() {
  local label=$1 plat=$2 drains=$3 shape=${4:-n7}
  local share classes n5 n10 n25 n35 verdict
  share=$(printf '%s' "$plat" | grep -oE 'noop_share=[0-9.]+' | cut -d= -f2)
  verdict=UNKNOWN
  if [[ -n $share ]]; then
    verdict=$(awk -v s="$share" -v hi="$MERGE_SHARE" -v lo="$SPLIT_SHARE" -v shape="$shape" \
      'BEGIN {
        if (shape == "c1") { print (s >= hi ? "ONE-STREAM-AS-EXPECTED" : "UNEXPECTED-1STREAM"); exit }
        if (s >= hi) print "MERGED-ONE-CLASS"
        else if (s <= lo) print "SPLIT-STANDS"
        else print "PARTIAL"
      }')
  fi
  if [[ $verdict == MERGED-ONE-CLASS ]]; then
    st CENSUS-$label 1 "noop_share=$share: cadence merged on a C7 boot that must keep the split"
  else
    st CENSUS-$label 0 "noop_share=${share:-absent} verdict=$verdict shape=$shape"
  fi
  [[ -z $drains || ! -f $drains ]] && return 0
  classes=$(grep -oE 'rows=[0-9]+' "$drains" | sort | uniq -c | tr -s ' \n' ' ')
  n5=$(grep 'accepted=1' "$drains" | grep -c 'rows=5')
  n10=$(grep 'accepted=1' "$drains" | grep -c 'rows=10')
  n25=$(grep 'accepted=1' "$drains" | grep -c 'rows=25')
  n35=$(grep 'accepted=1' "$drains" | grep -c 'rows=35')
  st CENSUS-CLASSES-$label 0 "drains5=$n5 drains10=$n10 drains25=$n25 drains35=$n35 classes[$classes]"
  (( n10 + n25 > 0 )) || st CENSUS-CLASSES-$label 1 "no rows=10 or rows=25 drain: the split census has no input"
}

# plat_val <key> <plateau-string>: one field of the plateau sample.
plat_val() {
  printf '%s' "$2" | grep -oE "$1=[0-9.]+" | head -1 | cut -d= -f2
}

# sicko:keep cycle_ms <plateau-string> <counter 0|1>: the cycle wall on the basis
# sicko:keep this boot supports. cycleC counts dispatched calls and exists only with
# sicko:keep the counter tree; cycle2 assumes two forwards per cycle, the shipped read.
cycle_ms() {
  local plat=$1 hasz=$2 c
  if (( hasz == 1 )); then
    c=$(plat_val cycleC "$plat")
    [[ -n $c ]] && { printf '%s' "$c"; return; }
  fi
  plat_val cycle2 "$plat"
}

# ms_per_tok <plateau-string>: wall per emitted token, the target column of this
# session. 1000 over the generation rate of one plateau sample is that sample's
# cycle wall over the tokens the same cycle emits.
ms_per_tok() {
  local gen
  gen=$(plat_val gen "$1")
  awk -v g="$gen" 'BEGIN { if (g + 0 > 0) printf "%.3f", 1000 / g; else printf "absent" }'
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
  cms=$(cycle_ms "$plat" "$hasz")
  mspt=$(ms_per_tok "$plat")
  if [[ $bmsame == "$(bootmark)" ]]; then bmsame=yes; else bmsame=NO-RESTARTED; fi
  st CELL-END-$salt $rc "t=${dt}s json=$([[ -s $jlog ]] && echo yes || echo no) maxrun=$maxrun nsamp=$nsamp bootmark_same=$bmsame dzero=$dzero dforwards=$diters whole_cell_calls_per_s=$cps noop_share=$share real_share=$real cycle_cell=$cycle cycle_ms=${cms:-absent} ms_per_tok=${mspt:-absent} dgen=$dgen dprompt=$dprompt dcached=$dcached dpreempt=$dpreempt usage1=$u1 plateau[$plat]"
  st TEL-$salt 0 "$(grep -m1 'tel=' "$clog" | tr -s ' ')"
  if [[ $mode == probe ]]; then
    awk -v a="$a" '/MOE-UNION rank=/ { if (NR >= a) print }' "$SLOG" > "$OUT/drains-$salt.log"
    st DRAINS-$salt 0 "accepted=$(grep -c 'accepted=1' "$OUT/drains-$salt.log") rejected=$(grep -c 'accepted=0' "$OUT/drains-$salt.log") byrank=$(grep -oE 'rank=[0-9]+' "$OUT/drains-$salt.log" | sort | uniq -c | tr '\n' ' ')"
    fetch_probe_dumps "$label-$salt"
    census "$label" "$plat" "$OUT/drains-$salt.log" "$shape"
  elif [[ $mode == counter ]]; then
    census "$label" "$plat" "" "$shape"
  fi
  emit_row "$label" "$salt" "$mode" "$shape" "$clog" \
    "$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' \
        "$dzero" "$diters" "$cps" "$share" "$real" "$cycle" "$maxrun" "$bmsame" \
        "${cms:-absent}" "${mspt:-absent}" "$plat")"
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

# sicko:keep Session 3 lost its census to two things: a DUMP_EVERY the cell never
# sicko:keep reached, and files an older boot had left in /tmp. So clear the path at
# sicko:keep boot time (archiving whatever was there) and only trust a file whose
# sicko:keep mtime is newer than the boot.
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

probe_dumps_clear() {
  local tag=$1
  local f
  fetch_probe_dumps "pre-$tag"
  for f in $DUMP_GLOB; do
    [[ -f $f ]] && rm -f "$f"
  done
  st DUMPS-CLEARED-$tag 0 "remaining=$(ls $DUMP_GLOB 2>/dev/null | wc -l) glob=$DUMP_GLOB"
}

# dumps_ready <since-epoch>: count the dump files written after that moment.
dumps_ready() {
  local since=$1
  local f n=0 newest=0 m
  for f in $DUMP_GLOB; do
    [[ -f $f ]] || continue
    m=$(stat -c %Y "$f" 2>/dev/null) || continue
    (( m > newest )) && newest=$m
    (( m >= since )) && n=$(( n + 1 ))
  done
  printf '%s %s' "$n" "$newest"
}

# sicko:keep The c1 leg of the census boot: a cold single-stream cell adds the
# sicko:keep rows=5 and the short-context classes to the same boot, and it is the
# sicko:keep last chance to collect dumps, since the deploy that follows wipes /tmp.
census_c1() {
  local label=$1 since=$2
  local rc=0 salt=$C1_SALT tries=0 n newest
  idle_gate pre-c1-$label || st GATE-WARN 1 "not idle before the cold c1 cell"
  _cell "$label-c1" "$salt" probe c1 "$C1_FILLS" "$C1_CONC" "$C1_DEC"
  rc=$?
  read -r n newest <<< "$(dumps_ready "$since")"
  while (( n < N_RANKS && tries < 2 )); do
    tries=$(( tries + 1 ))
    st DUMPS-SHORT-$label 1 "fresh=$n want=$N_RANKS newest=$newest since=$since; extending with c1 salt $(( salt + 1 ))"
    _cell "$label-c1b$tries" "$(( ++salt ))" probe c1 "$C1_FILLS" "$C1_CONC" "$C1_DEC"
    read -r n newest <<< "$(dumps_ready "$since")"
  done
  st DUMPS-READY-$label "$(( n >= N_RANKS ? 0 : 1 ))" "fresh_dumps=$n of $N_RANKS ranks newest=$newest since=$since cell_rc=$rc"
  return $rc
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

# sicko:keep control_cloud <tag> <comma list of shipped-control labels>: dispersion
# sicko:keep of the target column. Session 3 judged the night on ms per emitted
# sicko:keep token because win avg and acc follow the prompt seed, not the machine:
# sicko:keep one tree spanned 9% of cycle ms and 10.8% of win avg that night, while
# sicko:keep TTFT held to 0.9%. This is the measurement that decides whether that
# sicko:keep column is fit to become the protocol's primary n7 number, so the
# sicko:keep spread is reported for every pair, not only the worst one.
control_cloud() {
  local tag=$1 labels=$2
  local out
  out=$(awk -F'\t' -v labels="$labels" -v anchor="$ANCHOR_MSPT" -v awin="$ANCHOR_WIN" -v asust="$ANCHOR_SUST" -v gate="$PAIR_GATE" '
      function num(x) { gsub(/,/, "", x); gsub(/%/, "", x); return x + 0 }
      function med(a, n,   i, j, t, b) {
        for (i = 1; i <= n; i++) b[i] = a[i]
        for (i = 2; i <= n; i++) { t = b[i]; for (j = i - 1; j >= 1 && b[j] > t; j--) b[j + 1] = b[j]; b[j + 1] = t }
        return n % 2 ? b[(n + 1) / 2] : (b[n / 2] + b[n / 2 + 1]) / 2
      }
      BEGIN { k = split(labels, L, ","); for (i = 1; i <= k; i++) want[L[i]] = 1 }
      $4 == "n7" && want[$1] && num($29) > 0 { v[$1] = num($29); seen[$1] = 1; winv[$1] = num($13); sustv[$1] = num($14) }
      END {
        for (i = 1; i <= k; i++) if (seen[L[i]]) { n++; lab[n] = L[i]; a[n] = v[L[i]]; lo = (n == 1 || v[L[i]] < lo) ? v[L[i]] : lo; hi = (n == 1 || v[L[i]] > hi) ? v[L[i]] : hi; sw += winv[L[i]]; su += sustv[L[i]]; line[n] = sprintf("%s=%.3f", L[i], v[L[i]]) }
        if (n == 0) { print "MISSING"; exit }
        for (i = 1; i <= n; i++) for (j = i + 1; j <= n; j++)
          printf "pair %s-%s %.2f%% ", lab[i], lab[j], (v[lab[i]] > v[lab[j]] ? v[lab[i]] - v[lab[j]] : v[lab[j]] - v[lab[i]]) * 100 / ((v[lab[i]] + v[lab[j]]) / 2)
        m = med(a, n)
        printf "values[%s] median=%.3f spread=%.2f%% gate=%s%% vs_anchor=%+.2f%% mean_win=%.2f/%s mean_sust=%.0f/%s",
          join(line, n), m, (hi - lo) * 100 / m, gate, (m - anchor) * 100 / anchor, sw / n, awin, su / n, asust
        printf " verdict=%s", ((hi - lo) * 100 / m < gate ? "WITHIN-GATE" : "OVER-GATE")
      }
      function join(l, n,   i, s) { for (i = 1; i <= n; i++) s = s (i > 1 ? " " : "") l[i]; return s }
    ' "$ROWS" 2>/dev/null)
  if [[ $out == MISSING || -z $out ]]; then
    st CLOUD-$tag 1 "no shipped-control n7 rows in $ROWS; this run carries no timing claim"
    return 1
  fi
  st CLOUD-$tag 0 "$out"
  printf '%s' "$out"
}

# session_validity: the three shipped controls decide whether this night can carry
# a timing claim. Over the gate the run continues, the median still anchors it, and
# VOID_TIMING stands so the FINDINGS word the arm as a falsification.
session_validity() {
  local out
  out=$(control_cloud controls T1,T2,T3) || { VOID_TIMING=1; return 1; }
  if [[ $out == *"verdict=OVER-GATE"* ]]; then
    VOID_TIMING=1
    st SESSION-VOID-FOR-TIMING 1 "control cloud wider than ${PAIR_GATE}% on ms per emitted token; arms stand on census and correctness evidence only"
  else
    VOID_TIMING=0
    st SESSION-VALID 0 "three shipped controls inside ${PAIR_GATE}% on the target column; the timing arms of this session stand"
  fi
  return 0
}

# sicko:keep d1_verdict: arm D1 against the control median on the three-part
# sicko:keep acceptance the session brief pre-registered: 2% on the target column, no
# sicko:keep plateau regression, and no other timing column 3% WORSE. A genuine D1
# sicko:keep win moves cycle ms in the good direction by more than 3%, so the drift
# sicko:keep gate reads the adverse direction only, from the DIR map in BEGIN.
d1_verdict() {
  local out
  out=$(awk -F'\t' -v gate="$D1_GATE" -v ogate="$OTHER_GATE" '
      function num(x) { gsub(/,/, "", x); gsub(/%/, "", x); return x + 0 }
      function med(name,   i, j, t, n, b) {
        n = CN[name]
        if (n == 0) return 0
        for (i = 1; i <= n; i++) b[i] = M[name, i]
        for (i = 2; i <= n; i++) { t = b[i]; for (j = i - 1; j >= 1 && b[j] > t; j--) b[j + 1] = b[j]; b[j + 1] = t }
        return n % 2 ? b[(n + 1) / 2] : (b[n / 2] + b[n / 2 + 1]) / 2
      }
      function put(name, val) { CN[name]++; M[name, CN[name]] = val }
      function genof(row) { if (match(row, /gen=[0-9.]+/)) return substr(row, RSTART + 4, RLENGTH - 4) + 0; return 0 }
      function adverse(name,   mv, d) {
        mv = med(name)
        if (mv == 0) return 0
        d = (T4[name] - mv) * 100 / mv * DIR[name]
        return d
      }
      BEGIN {
        nH = split("wall:1 ttft:1 cycle:1 in:-1 gen:-1", H, " ")
        nS = split("win:-1 sust:-1 acc:-1 match:-1", S, " ")
        for (i = 1; i <= nH; i++) { split(H[i], p, ":"); HARD[i] = p[1]; DIR[p[1]] = p[2] + 0 }
        for (i = 1; i <= nS; i++) { split(S[i], p, ":"); SOFT[i] = p[1]; DIR[p[1]] = p[2] + 0 }
      }
      $4 == "n7" && num($29) > 0 {
        if ($1 == "T1" || $1 == "T2" || $1 == "T3") {
          put("mspt", num($29)); put("cycle", num($28)); put("wall", num($10))
          put("in", num($11)); put("ttft", num($8)); put("win", num($13))
          put("sust", num($14)); put("acc", num($15)); put("match", num($17))
          put("gen", genof($30))
        } else if ($1 == "T4") {
          split("", T4)
          T4["mspt"] = num($29); T4["cycle"] = num($28); T4["wall"] = num($10)
          T4["in"] = num($11); T4["ttft"] = num($8); T4["win"] = num($13)
          T4["sust"] = num($14); T4["acc"] = num($15); T4["match"] = num($17)
          T4["gen"] = genof($30); t4share = $23; t4cps = $22
        }
      }
      END {
        if (!CN["mspt"] || !("mspt" in T4)) { print "MISSING"; exit }
        m = med("mspt")
        impr = (m - T4["mspt"]) * 100 / m
        printf "target median_mspt=%.3f t4_mspt=%.3f improve=%.2f%% gate=%.1f%% %s",
          m, T4["mspt"], impr, gate, (impr >= gate ? "target:PASS" : "target:FAIL")
        gm = med("gen")
        printf " | plateau t4_gen=%.1f med_gen=%.1f %s", T4["gen"], gm,
          (T4["gen"] >= gm ? "no-regression" : "REGRESSION")
        printf " | cycle_ms t4=%.2f med=%.2f noop_share=%s calls_per_s=%s",
          T4["cycle"], med("cycle"), t4share, t4cps
        drift = ""
        for (i = 1; i <= nH; i++) if (adverse(HARD[i]) > ogate)
          drift = drift sprintf(" %s+%.1f%%", HARD[i], adverse(HARD[i]))
        content = ""
        for (i = 1; i <= nS; i++) if (adverse(SOFT[i]) > ogate)
          content = content sprintf(" %s+%.1f%%", SOFT[i], adverse(SOFT[i]))
        printf " | hard_worse_over_%g%%%s", ogate, (drift == "" ? " none" : drift)
        printf " | content_worse(salt,%%):%s", (content == "" ? " none" : content)
        printf " | verdict=%s", (impr >= gate && T4["gen"] >= gm && drift == "" ? "D1-PASS" : "D1-FAIL")
      }
    ' "$ROWS" 2>/dev/null)
  if [[ $out == MISSING || -z $out ]]; then
    st D1-VERDICT 1 "missing T4 or control n7 rows in $ROWS; no verdict"
    return 1
  fi
  if (( VOID_TIMING == 1 )); then
    st D1-VERDICT 1 "the shipped control cloud is over ${PAIR_GATE}% on the target column, so no arm can pass this night; read: $out"
    return 1
  fi
  st D1-VERDICT "$([[ $out == *D1-PASS* ]] && echo 0 || echo 1)" "$out"
  [[ $out == *D1-PASS* ]]
}

VOID_TIMING=0
RESTORED=0
DEPLOYING=0
restore() {
  dropin_remove
  DEPLOYING=1
  deploy "$PROD_SHA" "$PROD_TREE" restore prod
  DEPLOYING=0
  fetch_probe_dumps restore-exit
  RESTORED=1
}
on_exit() {
  local rc=$?
  (( SAMPLER_PID != 0 )) && kill "$SAMPLER_PID" 2>/dev/null
  (( CELL_PID != 0 )) && kill "$CELL_PID" 2>/dev/null
  st EXIT $rc "session4 left off here; see $STATUS"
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

# run_boot <label> <sha> <tree> <mode> <probe 0|1> <salt> <accsalt> [post steps]
# Post steps, in order: needles (correctness of the loop change), c1 (the cold
# census cell, probe boots only), accwin (acceptance window, after the timing draw).
run_boot() {
  local label=$1 sha=$2 tree=$3 mode=$4 probe=$5 salt=$6 accsalt=$7 post=${8:-}
  local rc=0 step
  st BOOT-START-$label 0 "sha=$sha mode=$mode probe=$probe salt=$salt dec=$DEC void=$VOID_TIMING"
  dropin_write "$probe"
  DEPLOYING=1
  if ! deploy "$sha" "$tree" "$label" "$mode"; then
    DEPLOYING=0
    st BOOT-DEPLOY-FAILED-$label 1 "see $OUT/deploy-$label.log and $OUT/boot-$label.txt"
    return 1
  fi
  DEPLOYING=0
  BOOT_T0=$(date +%s)
  [[ $mode == probe ]] && probe_dumps_clear "$label"
  idle_gate pre-$salt || { st BOOT-ABORT-$label 1 "endpoint not idle before $salt"; return 1; }
  _cell "$label" "$salt" "$mode" n7 "$N7_FILLS" "$N7_CONC" "$DEC"
  rc=$?
  for step in ${post//,/ }; do
    case $step in
      needles) needles "$label" ;;
      accwin) accept_window "$label" "$accsalt" ;;
      c1) census_c1 "$label" "$BOOT_T0" ;;
      *) st BOOT-STEP-UNKNOWN-$label 1 "$step" ;;
    esac
  done
  st BOOT-END-$label $rc "el=$(elapsed)s cell_rc=$rc post=[$post]"
  return $rc
}

if [[ ${1:-} == --cellstub ]]; then
  OUT=$(mktemp -d); STATUS=$OUT/STATUS.log; ROWS=$OUT/rows.tsv
  SLOG=$OUT/fake.log; : > "$SLOG"
  DUMP_GLOB="$OUT/fake-dump-rank*.json"
  for n in 0 1 2 3; do echo '{}' > "$OUT/fake-dump-rank$n.json"; done
  printf 'label\tsalt\tmode\tshape\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tdzero\tdforwards\tcalls_per_s\tnoop_share\treal_share\tcycle_cell\tmaxrun\tbmsame\tcycle_ms\tms_per_tok\tplateau\n' > "$ROWS"
  echo 0 > "$OUT/snapn"
  STUB_RUN=$N7_CONC
  snap() {
    local n
    n=$(cat "$OUT/snapn"); n=$(( n + 1 )); echo "$n" > "$OUT/snapn"
    echo "$STUB_RUN 0 $(( 800000 + n * 4000 )) 4640000 0.8900 0 $(( n * 10 )) $(( 900 + n * 47 )) $(( 4000 + n * 235 )) $(( 300 + n * 47 ))"
  }
  bootmark() { echo "mainpid=1 boot=stub"; }
  counter_metric_lines() { echo 4; }
  align_env_lines() { echo 0; }
  probe_env_lines() { echo 0; }
  idle_gate() { st GATE-"$1" 0 "stub"; return 0; }
  _watch() { st TRIGGER-"$1" 0 "stub want=$2"; return 0; }
  accept_window() { st ACCWIN-"$1" 0 "MEAN 4.970 n=3 (stub)"; }
  needles() {
    printf '    cold    needles_ok=True\n    warm    needles_ok=True\n  cold baseline: 3/3 recovered both needles\nVERDICT: cache hits and grown turns resume the same state as cold runs\n' > "$OUT/needles-$1.log"
    st NEEDLES-"$1" 0 "ok=$(grep -c 'needles_ok=True' "$OUT/needles-$1.log") baseline=$(grep -m1 -oE 'cold baseline: [0-9]+/[0-9]+' "$OUT/needles-$1.log") (stub)"
    return 0
  }
  timeout() {
    sleep 7
    printf '| 67.0 | 7 | 1000000 | 264.0 | 270.0 | 470.0 | 13,322 | 210 | 62.0 | 871.0 | 4.90 | 0 | 100%% | 4.95 | 0 |\n'
    printf 'tel= stub in=13322 out=210\n'
    printf 'MOE-UNION rank=0 step=31 rows=25 accepted=1 distinct_total=2990\n' >> "$SLOG"
    printf 'MOE-UNION rank=1 step=62 rows=10 accepted=1 distinct_total=3010\n' >> "$SLOG"
    printf 'MOE-UNION rank=2 step=93 rows=25 accepted=1 distinct_total=3010\n' >> "$SLOG"
    printf 'MOE-UNION rank=3 step=124 rows=5 accepted=1 distinct_total=3010\n' >> "$SLOG"
    printf 'MOE-UNION rank=0 step=155 rows=5 accepted=0 distinct_total=0\n' >> "$SLOG"
  }
  stub_row() {
    printf '%s\t167330\tprod\tn7\t67.0\t7\t1000000\t264.0\t270.0\t%s\t13,322\t210\t%s\t%s\t%s\t0\t%s\t4.95\t0\tabsent\t2200\tabsent\tabsent\tabsent\t43.00\t7\tyes\t%s\t%s\tgen=%s fwd=46.5 noop=absent calls=absent noop_share=absent real_share=absent cycleC=absent cycle2=%s tok_per_cycle=32.0\n' \
      "$1" "$9" "$5" "$6" "$7" "$8" "$3" "$2" "$4" "$3" >> "$ROWS"
  }
  st STUB 0 "out=$OUT cell+counter-math+census+dump-freshness+target column+verdicts, no endpoint"
  _cell T1 1 prod n7 "$N7_FILLS" "$N7_CONC" "$DEC"
  _cell T4 4 counter n7 "$N7_FILLS" "$N7_CONC" "$DEC"
  STUB_RUN=$C1_CONC
  BOOT_T0=$(( $(date +%s) - 60 ))
  census_c1 T5 "$BOOT_T0"
  STUB_RUN=$N7_CONC
  printf 'label\tsalt\tmode\tshape\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tdzero\tdforwards\tcalls_per_s\tnoop_share\treal_share\tcycle_cell\tmaxrun\tbmsame\tcycle_ms\tms_per_tok\tplateau\n' > "$ROWS"
  echo "--- expect fresh=0 for a future since: $(dumps_ready $(( $(date +%s) + 600 )))"
  probe_dumps_clear t5
  echo "--- expect DUMPS-SHORT twice then DUMPS-READY rc=1, files now gone ---"
  STUB_RUN=$C1_CONC
  census_c1 T5b "$BOOT_T0"
  STUB_RUN=$N7_CONC
  for n in 0 1 2 3; do echo '{}' > "$OUT/fake-dump-rank$n.json"; done
  printf 'probe_active_lines=0\nprofile_route_lines=0\nzero_token_metric_lines=1\nalign_env_lines=1\nprobe_env_lines=0\nerror_lines=0\n' > "$OUT/fake-align.txt"
  printf 'probe_active_lines=1\nprofile_route_lines=0\nzero_token_metric_lines=1\nalign_env_lines=0\nprobe_env_lines=1\nerror_lines=0\n' > "$OUT/fake-probeboot.txt"
  gate "$OUT/fake-align.txt" counter && echo "BUG: an align leak passed the gate" || echo "OK: align leak caught on a counter boot"
  gate "$OUT/fake-probeboot.txt" probe && echo "OK: probe boot accepted" || echo "BUG: probe boot rejected"
  printf 'probe_active_lines=1\nprofile_route_lines=0\nzero_token_metric_lines=1\nalign_env_lines=0\nprobe_env_lines=0\nerror_lines=0\n' > "$OUT/fake-envgap.txt"
  gate "$OUT/fake-envgap.txt" probe && echo "BUG: probe ACTIVE with no env accepted" || echo "OK: env/read mismatch caught"
  stub_row T1 1.363 44.69 733.0 62.0 871 4.90 100% 470.0
  stub_row T2 1.375 45.00 727.0 61.0 860 4.88 98% 471.0
  stub_row T3 1.350 43.80 741.0 62.5 880 4.92 100% 469.0
  control_cloud within T1,T2,T3
  session_validity
  stub_row T4 1.300 41.00 780.0 61.0 860 4.85 98% 470.0
  d1_verdict || echo "(stub: expected PASS above; rc shown in STATUS)"
  stub_row T6 1.450 46.50 690.0 60.0 840 4.80 96% 480.0
  control_cloud over T1,T2,T3,T6
  VOID_TIMING=1
  d1_verdict || echo "(stub: void guard, no arm passes on an over-gate night)"
  VOID_TIMING=0
  stub_row T4 1.355 44.00 730.0 62.0 871 4.90 100% 520.0
  d1_verdict || echo "(stub: expected FAIL: 0.6% target gain and wall 10% worse)"
  echo "--- expect: T1 noop absent + cycle2 basis; T4 noop_share 0.500 SPLIT-STANDS; T5-c1 rows=25/10 classes and 4 fresh dumps ---"
  grep -E 'CENSUS|SESSION|CLOUD|D1-VERDICT|GATE|DUMPS|CELL-END|DRAINS|ROW-' "$STATUS"
  echo "--- target column as emitted (label shape cycle_ms ms_per_tok) ---"
  awk -F'\t' 'NR>1 { print $1, $4, $28, $29 }' "$ROWS"
  rm -rf "$OUT"; exit 0
fi

if [[ ${1:-} == --selftest ]]; then
  st SELFTEST 0 "$(bootmark) zero_lines=$(counter_metric_lines) align_env=$(align_env_lines) probe_env=$(probe_env_lines)"
  boot_check "$OUT/selftest-boot.txt" prod
  cat "$OUT/selftest-boot.txt"
  idle_gate selftest 30
  pool_watch start "$OUT/selftest-pool.csv" $$
  sleep 12
  pool_watch stop
  plateau=$(plateau_read "$OUT/selftest-pool.csv" 7 "$(counter_metric_lines)")
  echo "plateau: $plateau"
  echo "target: cycle_ms=$(cycle_ms "$plateau" "$(counter_metric_lines)") ms_per_tok=$(ms_per_tok "$plateau")"
  census selftest "$plateau" ""
  exit 0
fi

trap on_exit EXIT
trap 'exit 143' INT TERM

st START 0 "host=$(hostname) out=$OUT prod=$PROD_SHA armD1=$D_SHA probe-census=$PC_SHA dec=$DEC c1_salt=$C1_SALT boots=7"
[[ -f $ROWS ]] && mv "$ROWS" "$ROWS.$(date -u +%Y%m%dT%H%M%SZ)"
printf 'label\tsalt\tmode\tshape\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tdzero\tdforwards\tcalls_per_s\tnoop_share\treal_share\tcycle_cell\tmaxrun\tbmsame\tcycle_ms\tms_per_tok\tplateau\n' > "$ROWS"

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
fetch_bundle "$BUNDLE_D" "$D_SHA" "$D_TREE" armD1-lab || exit 1
fetch_bundle "$BUNDLE_PC" "$PC_SHA" "$PC_TREE" probe-census-lab || exit 1

BOOTS=${2:-T1,T2,T3,T4,T5,restore,T6}
want() { [[ ",$BOOTS," == *",$1,"* ]]; }
st BOOT-LIST 0 "boots=$BOOTS"
WANT_RESTORE=1
if ! want T4 && ! want T5 && ! want restore; then
  WANT_RESTORE=0
  RESTORED=1
  st RESTORE-SKIP 0 "prod-only partial run: the shipped tree stays deployed, so the trap has nothing to undo"
fi

st PHASE 0 "controls: three shipped boots, own boot each, target column ms per emitted token"
if want T1; then run_boot T1 "$PROD_SHA" "$PROD_TREE" prod 0 167330 -; fi
if want T2; then run_boot T2 "$PROD_SHA" "$PROD_TREE" prod 0 167331 -; fi
if want T3; then run_boot T3 "$PROD_SHA" "$PROD_TREE" prod 0 167332 -; fi
session_validity

st PHASE 0 "arm D1: counter tree with the in-flight sleep skipped, no probe, no align"
if want T4; then
  run_boot T4 "$D_SHA" "$D_TREE" counter 0 167333 181031 needles,accwin
  d1_verdict
fi

st PHASE 0 "census: probe on the shipped cadence, n7 then a cold c1, dumps before the restore"
if want T5; then run_boot T5 "$PC_SHA" "$PC_TREE" probe 1 167334 181032 c1,accwin; fi

if (( WANT_RESTORE )); then
  st PHASE 0 "restore shipped tree and full boot verify"
  restore
fi

st PHASE 0 "closing control, the fourth shipped boot of the day"
if want T6; then run_boot T6 "$PROD_SHA" "$PROD_TREE" prod 0 167335 -; fi
control_cloud cloud4 T1,T2,T3,T6

st DONE 0 "head=$(git -C "$V/vllm" rev-parse HEAD) last_good=$(cut -d' ' -f1 "$V/state/last_good") void_timing=$VOID_TIMING rows=$ROWS"
tar czf "$OUT/session4.tgz" -C "$OUT" . 2>/dev/null
st TAR 0 "artifacts=$OUT/session4.tgz size=$(du -h "$OUT/session4.tgz" | cut -f1)"
exit 0
