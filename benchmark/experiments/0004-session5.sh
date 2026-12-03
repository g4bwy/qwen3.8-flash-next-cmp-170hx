#!/usr/bin/env bash
# sicko:keep 0004 session 5: arm B, C11 leg, judged on counts only. Session 4 9 left two
# sicko:keep ways to spend the night and named arm B at C11 as the last box option of the
# sicko:keep SPEC 4 tree. Session 4 6 proved a single n7 draw resolves nothing below ~7%
# sicko:keep (four shipped boots of one tree spanned 20.74% of ms per emitted token), so
# sicko:keep this script makes NO timing claim: it reads residents, preempts, TTFT (0.49%
# sicko:keep spread over four same-tree boots), calls/s, no-op share, pool and boot cost,
# sicko:keep plus the needles and accept_window correctness gates.
# sicko:keep There is no control pair and no session_validity gate: with no timing verdict
# sicko:keep to protect, the count gates stand on their own.
#
# sicko:keep Boots:
# sicko:keep   U1 shipped bb199515da        n7 167340 at dec 4096: the C7 counts baseline
# sicko:keep      (preempts 0, TTFT ~264 s) and needles on the same boot. The shipped tree
# sicko:keep      cannot serve C11: max_num_seqs is 8 and the decode grid stops at 8.
# sicko:keep   U2 arm B   f2139a137f (counter tree + the two CPU grid tests) with the
# sicko:keep      launcher config raised to --max-num-seqs 12 and 55 added to the decode
# sicko:keep      lattice. n7 167341 first (the C7 regression gate: the grid change must
# sicko:keep      cost the shipped shape nothing), then C11 167342 at --fills 40
# sicko:keep      --concurrency 11 --decode 4096 (SPEC 2 arm B), then accept_window and
# sicko:keep      needles on the same boot.
# sicko:keep   U3 restore shipped: config edits reverted, drop-in gone, full boot verify.
# sicko:keep      The C11 cell is skipped here on purpose, and the skip is recorded.
#
# sicko:keep Grid facts (tests/compile/test_config.py on the armB-lab tree, CPU-measured):
# sicko:keep   mns 8 + lattice          decode requests [1..8]            23 graphs
# sicko:keep   mns 8 + lattice + 55     decode requests [1..8]            24 graphs
# sicko:keep   mns 12 + lattice         decode requests [1..8,10,12]      26 graphs
# sicko:keep   mns 12 + lattice + 55    decode requests [1..8,10,11,12]   27 graphs
# sicko:keep So 11 requests need BOTH edits, and the lattice entry alone is inert on the
# sicko:keep decode side of the shipped config.
#
# sicko:keep C11 fills math: bench.py depth = (ctx - decode) * pct/100 * 0.99, so fills 40
# sicko:keep is 394,378 tokens each and 11 of them are 4.34 M = 0.81 of the 5.34 M pool.
# sicko:keep That fits: the preemption regime the session brief sketched (11 x 662 k =
# sicko:keep 7.28 M > pool) is the fills 67 size, not the SPEC recipe. The gate therefore
# sicko:keep reads whether 11 stay resident with preempts 0, not whether the pool thrashes.
#
# sicko:keep argv cannot ride a systemd drop-in (Environment= adds env, never argv), so the
# sicko:keep two edits go into patchset/serve-4x-1m.sh, the file that holds both the flag
# sicko:keep and the lattice. One file, one backup, restored by the exit trap as well as by
# sicko:keep the U3 phase. run-server.sh is read, never written.
#
# Run: /home/gab/.local/share/toolsmith/tools/bin/ssh-detached-run \
#        --target vllm@10.0.3.245 --log <driver log> --timeout 4200 \
#        -- 'bash /home/vllm/stacks/qwen38-fn/benchmark-run/0004-session5.sh'
# Modes: --selftest (read-only look at the current boot), --cellstub (cell, watch, counter,
# residency, row parse and both verdict functions, no endpoint), --boots <U1,U2,U3 list>.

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
SERVE=$V/patchset/serve-4x-1m.sh
DROPIN=/home/vllm/.config/systemd/user/qwen38-fn.service.d
OUT=$V/logs/session5
STATUS=$OUT/STATUS.log
ROWS=$OUT/rows.tsv
SERVE_BAK=$OUT/serve-4x-1m.sh.orig
BUNDLE=/tmp/0004-armB-lab.bundle

PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f
PROD_TREE=c76a5004b934ce65f77c42d2b7506f3047f755ca
B_SHA=f2139a137f67274fc4214a8fc1952faea049b06f
B_TREE=5a4394f039660f3690ddb8b43b1f00574bd68185

CTX=1000000
N7_FILLS=67
N7_CONC=7
C11_FILLS=40
C11_CONC=11
DEC=4096
PP_CALLS=4
CELL_CAP=1700
GATE_CAP=150
ARM_CAP=620
ACC_CAP=600
NEEDLE_CAP=900
BOOT_CAP=400
S1_SALT=167340
S2_SALT=167341
S3_SALT=167342
ACCW_SALT=181041

MNS_WANT=12
GRID_WANT='[1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]'
POOL_WANT=5340298
POOL_BAND=0.3
SHIPPED_GROUPS='kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)'
C7_TTFT_LO=263
C7_TTFT_HI=266
C7_TTFT_PAIR_GATE=2.0
C11_RESIDENT_GATE=9
C11_PREEMPT_GATE=2
C11_TTFT_RATIO_GATE=2.5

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

# snap order: running waiting gen prompt usage preempt cached iter_count iter_sum zero_steps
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

num() { printf '%s' "$1" | tr -d ',%'; }

# boot_check <out-file> <mode: prod|armB>
boot_check() {
  local out=$1 mode=$2
  local slice zero_lines align_lines probe_env grid mns groups pool capture
  slice=$(post_banner_slice)
  pick() {
    local v
    v=$(printf '%s\n' "$slice" | grep -m1 -oE "$1")
    printf '%s\n' "${v:-$2}"
  }
  zero_lines=$(counter_metric_lines)
  align_lines=$(align_env_lines)
  probe_env=$(probe_env_lines)
  grid=$(printf '%s\n' "$slice" | grep -oE "decode_cudagraph_capture_request_sizes': \[[0-9, ]+\]" | tail -1)
  mns=$(printf '%s\n' "$slice" | grep -oE "'max_num_seqs': [0-9]+" | tail -1)
  capture=$(tr '\r' '\n' <<<"$slice" \
    | grep -oE 'graphs \((FULL|PIECEWISE)\): 100%\|[^|]*\| [0-9]+/[0-9]+' \
    | sed -E 's/graphs \(([A-Z]+)\): 100%\|[^|]*\| /\1=/' | sort -u | tr '\n' ' ')
  groups=$(printf '%s\n' "$slice" | grep -m1 -oE 'kv cache group sizes \([0-9, ]+\)')
  pool=$(printf '%s\n' "$slice" | grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' | grep -oE '[0-9,]+')
  {
    echo "# session5 boot check $(now) mode=$mode $(bootmark)"
    pick 'V1 LLM engine \([^)]*\)' BANNER-MISSING
    pick "max_num_batched_tokens': 9728" MAX-BATCHED-TOKENS-MISSING
    pick 'Setting attention block size to [0-9]+' BLOCK-SIZE-MISSING
    echo "group_sizes=${groups:-GROUP-SIZES-MISSING}"
    echo "pool_tokens=${pool:-POOL-MISSING}"
    echo "max_num_seqs_line=${mns:-MAX-NUM-SEQS-MISSING}"
    echo "decode_grid_line=${grid:-DECODE-GRID-MISSING}"
    echo "capture_counts=${capture:-CAPTURE-COUNTS-MISSING}"
    echo "cmdline_max_num_seqs=$(tr '\0' ' ' < "/proc/$(systemctl --user show --value -p MainPID qwen38-fn.service)/cmdline" 2>/dev/null | grep -oE -- '--max-num-seqs [0-9]+')"
    echo "serve_sha256=$(sha256sum "$SERVE" | cut -c1-16)"
    pick "speculative_config=SpeculativeConfig\(method=[a-z']+" SPEC-MISSING
    printf 'probe_active_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c 'union probe ACTIVE')"
    printf 'profile_route_lines=%s (session 5 runs no CUPTI window, wants 0)\n' \
      "$(printf '%s\n' "$slice" | grep -c 'Route: /start_profile')"
    printf 'zero_token_metric_lines=%s (armB boot wants >=1, shipped wants 0)\n' "$zero_lines"
    printf 'align_env_lines=%s (arm C is closed: every boot of this session wants 0)\n' "$align_lines"
    printf 'probe_env_lines=%s (no boot of this session arms the probe)\n' "$probe_env"
    printf 'error_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c ' ERROR ')"
    printf 'traceback_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c 'Traceback')"
    echo "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')"
    echo "last_good=$(cat "$V/state/last_good" 2>/dev/null)"
    echo "patchset_head=$(git -C "$V/patchset" rev-parse HEAD 2>/dev/null) patchset_dirty=$(git -C "$V/patchset" status --porcelain serve-4x-1m.sh 2>/dev/null | wc -l)"
    echo "unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
    echo "launcher_tail=$(tail -1 "$LAUNCH")"
    curl -s -m 8 -o /dev/null -w 'health_http=%{http_code}\n' "$BASE/health"
  } > "$out" 2>&1
  st BOOT-CHECK-$(basename "$out" .txt) 0 "file=$out pool=${pool:-?} mns=${mns:-?} groups=${groups:-?} capture=[${capture:-?}] zero=$zero_lines align=$align_lines probe=$probe_env"
}

# gate <boot-file> <mode> [reference-boot-file for the shipped comparison]
gate() {
  local f=$1 mode=$2 ref=${3:-}
  local zl al pe pn errs pool mns grid groups rc=0
  zl=$(grep -oE 'zero_token_metric_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  al=$(grep -oE 'align_env_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pe=$(grep -oE 'probe_env_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pn=$(grep -oE 'profile_route_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  errs=$(grep -oE 'error_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pool=$(num "$(grep -m1 -oE 'pool_tokens=[0-9,]+' "$f" | cut -d= -f2)")
  mns=$(grep -m1 -oE 'max_num_seqs_line=.*' "$f" | grep -oE '[0-9]+$')
  grid=$(grep -m1 -oE 'decode_grid_line=.*' "$f" | sed -E "s/.*: (\[[0-9, ]+\]).*/\1/")
  groups=$(grep -m1 -oE 'group_sizes=.*' "$f" | sed 's/^group_sizes=//')
  (( ${al:-0} == 0 )) || { st GATE-FAIL 1 "$f: VLLM_PP_PHASE_ALIGN=1 in the env; arm C is closed"; return 1; }
  (( ${pe:-0} == 0 )) || { st GATE-FAIL 1 "$f: probe env on a boot that must not arm it"; return 1; }
  (( ${pn:-0} == 0 )) || { st GATE-FAIL 1 "$f: profiler route armed; session 5 forbids a CUPTI window"; return 1; }
  if [[ $mode == prod ]]; then
    (( ${zl:-0} == 0 )) || { st GATE-FAIL 1 "$f: counter metric present on the shipped tree"; return 1; }
    [[ $mns == 8 ]] || { st GATE-FAIL 1 "$f: shipped boot reads max_num_seqs=$mns, wants 8"; return 1; }
    [[ $grid == '[1, 2, 3, 4, 5, 6, 7, 8]' ]] || st GATE-WARN 1 "$f: shipped decode grid is $grid"
  else
    (( ${zl:-0} >= 1 )) || { st GATE-FAIL 1 "$f: counter metric absent on the armB tree"; return 1; }
    [[ $mns == $MNS_WANT ]] || { st GATE-FAIL 1 "$f: armB boot reads max_num_seqs=$mns, wants $MNS_WANT: the config edit did not land"; return 1; }
    [[ $grid == "$GRID_WANT" ]] || { st GATE-FAIL 1 "$f: armB decode grid is $grid, wants $GRID_WANT"; return 1; }
    grep -qE "^cmdline_max_num_seqs=--max-num-seqs $MNS_WANT( |\$)" "$f" || { st GATE-FAIL 1 "$f: the serving argv has no --max-num-seqs $MNS_WANT: $(grep -m1 cmdline_max_num_seqs "$f")"; return 1; }
  fi
  [[ -n $pool ]] || { st GATE-FAIL 1 "$f: no pool line"; return 1; }
  pool_move=$(awk -v p="$pool" -v w="$POOL_WANT" -v b="$POOL_BAND" \
    'BEGIN { m = (p - w) * 100 / w; printf "%.3f %s", m, (m < -b || m > 0.05 ? "OUT" : "IN") }')
  st POOL-$mode 0 "pool=$pool move_vs_recorded=$(printf '%s' "$pool_move" | cut -d' ' -f1)% band=$POOL_BAND% verdict=$(printf '%s' "$pool_move" | cut -d' ' -f2)"
  [[ ${pool_move##* } == IN ]] || st GATE-WARN 1 "$f: pool moved $(printf '%s' "$pool_move" | cut -d' ' -f1)% (R5: a groups-line move would explain it)"
  if [[ -n $ref && -f $ref ]]; then
    local rgroups rpool
    rgroups=$(grep -m1 -oE 'group_sizes=.*' "$ref" | sed 's/^group_sizes=//')
    rpool=$(num "$(grep -m1 -oE 'pool_tokens=[0-9,]+' "$ref" | cut -d= -f2)")
    if [[ $groups == "$rgroups" ]]; then
      st R5-GROUPS 0 "groups identical to $ref: [$groups]; pool $rpool -> $pool (R5 answered: the 8 in the groups line is not max_num_seqs)"
    else
      st R5-GROUPS 1 "groups line moved: $rgroups -> $groups; max_num_seqs is NOT batch-only geometry"
      rc=1
    fi
  fi
  (( ${errs:-0} == 0 )) || { st GATE-FAIL 1 "$f: $errs ERROR lines after the banner"; return 1; }
  st GATE-OK 0 "$f: mode=$mode mns=${mns:-?} grid=$grid pool=$pool groups=[$groups] zero_lines=${zl:-0} err=${errs:-0}"
  return $rc
}

# serve_backup: one file holds both arm B edits, so one clean copy guards both.
serve_backup() {
  if grep -qE -- '--max-num-seqs 12|48, 55, 56, 64, 72, 80' "$SERVE"; then
    [[ -f $SERVE_BAK ]] || { st SERVE-DIRTY 1 "arm B edit present with no backup in $OUT; needs a human"; return 1; }
    cp -a "$SERVE_BAK" "$SERVE" || return 1
    st SERVE-RECOVERED 0 "arm B edit was present, restored from $SERVE_BAK"
  else
    cp -a "$SERVE" "$SERVE_BAK" || return 1
    st SERVE-BACKUP 0 "clean copy=$SERVE_BAK sha256=$(sha256sum "$SERVE" | cut -c1-16)"
  fi
  grep -qE -- '--max-num-seqs 8' "$SERVE" || { st SERVE-ANCHOR 1 "no --max-num-seqs 8 anchor in $SERVE"; return 1; }
  grep -qE -- '48, 56, 64, 72, 80\]' "$SERVE" || { st SERVE-ANCHOR 1 "no lattice anchor in $SERVE"; return 1; }
  st SERVE-ANCHORS 0 "both anchors present"
  return 0
}

serve_armB_on() {
  grep -qE -- '--max-num-seqs 12' "$SERVE" && { st SERVE-ON 0 "already applied"; return 0; }
  sed -i 's/--max-num-seqs 8/--max-num-seqs 12/; s/48, 56, 64, 72, 80\]/48, 55, 56, 64, 72, 80]/' "$SERVE"
  if grep -qE -- '--max-num-seqs 12' "$SERVE" && grep -qE -- '48, 55, 56, 64, 72, 80\]' "$SERVE"; then
    st SERVE-ON 0 "sha256=$(sha256sum "$SERVE" | cut -c1-16) lines=$(grep -nE -- '--max-num-seqs 12|48, 55, 56' "$SERVE" | cut -d: -f1 | tr '\n' ',')"
    return 0
  fi
  st SERVE-ON 1 "sed left $SERVE without both edits"
  return 1
}

serve_restore() {
  [[ -f $SERVE_BAK ]] || { st SERVE-OFF 0 "no backup yet, $SERVE untouched"; return 0; }
  if cmp -s "$SERVE_BAK" "$SERVE"; then
    st SERVE-OFF 0 "already identical to $SERVE_BAK"
    return 0
  fi
  cp -a "$SERVE_BAK" "$SERVE"
  st SERVE-OFF $? "restored; cmp=$(cmp -s "$SERVE_BAK" "$SERVE" && echo same || echo DIFFERENT) sha256=$(sha256sum "$SERVE" | cut -c1-16)"
}

# dropin_remove: no session-5 boot needs unit env, and a leftover would ride the restore.
dropin_remove() {
  if [[ -d $DROPIN ]]; then
    rm -rf "$DROPIN"
    st DROPIN-REMOVE $? "rm -rf $DROPIN"
    systemctl --user daemon-reload
    st DAEMON-RELOAD $? "unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
  else
    st DROPIN-REMOVE 0 "no drop-in dir"
  fi
}

# deploy <sha> <expect-tree> <label> <mode> [reference-boot-file]
deploy() {
  local sha=$1 tree=$2 label=$3 mode=$4 ref=${5:-}
  local rc head now_tree dlog t0 dt
  dlog=$OUT/deploy-$label.log
  st DEPLOY-START-$label 0 "sha=$sha log=$dlog serve_sha256=$(sha256sum "$SERVE" | cut -c1-16) launcher=$(tail -1 "$LAUNCH")"
  t0=$(date +%s)
  "$CLI" deploy "$sha" --timeout 900 >> "$dlog" 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  {
    echo "# deploy markers $label rc=$rc seconds=$dt"
    grep -hE 'SUCCESS:|DEPLOY FAILED:|ROLLED-BACK-OK:|ABORT-NEEDS-HUMAN:|^HEAD |^tree |HEAD is now|^checkout:' \
      "$dlog" | tail -12
  } >> "$dlog"
  head=$(git -C "$V/vllm" rev-parse HEAD)
  now_tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')
  st DEPLOY-END-$label $rc "seconds=$dt cap=$BOOT_CAP head=$head want=$sha tree=$now_tree want=$tree $(tail -3 "$dlog" | tr '\n' ' ' | head -c 200)"
  (( dt <= BOOT_CAP )) || st BOOT-TIME-$label 1 "boot took ${dt}s over the ${BOOT_CAP}s gate"
  sleep 20
  boot_check "$OUT/boot-$label.txt" "$mode"
  if [[ -n $tree && ( $head != "$sha" || $now_tree != "$tree" ) ]]; then
    st DEPLOY-PROVENANCE-$label 1 "head/tree mismatch; see $dlog"
    return 1
  fi
  gate "$OUT/boot-$label.txt" "$mode" "$ref" || return 1
  return $rc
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

# sicko:keep plateau_read <csv> <running-target> <counter 0|1>: the all-decode sample
# sicko:keep with the highest generation rate. cycleC counts dispatched calls and needs
# sicko:keep the counter tree; cycle2 assumes the split's two forwards per cycle and is
# sicko:keep the shipped-tree read of the same wall.
plateau_read() {
  awk -F, -v want="$2" -v hasz="$3" -v ncalls="$PP_CALLS" 'NR > 1 {
      if (have) {
        dt = $1 - pt
        if (dt > 0) {
          dg = $4 - pg; dp = $5 - pp; di = $9 - pi; dz = $11 - pz
          if (dp == 0 && $2 == want && dz + di > 0 && dg / dt > best) {
            best = dg / dt; bc = (dz + di) / dt; bz = dz / dt; bf = di / dt
          }
        }
      }
      pt = $1; pg = $4; pp = $5; pi = $9; pz = $11; have = 1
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

# sicko:keep residency <csv> <want>: the count readout of this session. Histogram of the
# sicko:keep running count over every all-decode sample plus the counter rates at each
# sicko:keep count, so a C11 boot that parks below 11 says so in the same line.
residency() {
  local csv=$1 want=$2
  awk -F, -v want="$want" 'NR > 1 {
      if (have) {
        dt = $1 - pt; dp = $5 - pp; dg = $4 - pg; di = $9 - pi; dz = $11 - pz
        if (dp == 0 && dt > 0 && dg > 0) {
          dec[$2]++; dtot[$2] += dt; dgen[$2] += dg; dfor[$2] += di; dzer[$2] += dz
          if ($2 + 0 > maxr + 0) maxr = $2 + 0
        }
        if ($6+0 > peaku+0) peaku = $6
        if ($7+0 > peake+0) peake = $7
      }
      pt = $1; pg = $4; pp = $5; pi = $9; pz = $11; have = 1
    }
    END {
      if (!maxr) { printf "residency=no-decode-sample"; exit }
      n = 0
      for (r in dec) v[++n] = r + 0
      for (i = 2; i <= n; i++) { t = v[i]; for (j = i - 1; j >= 1 && v[j] > t; j--) v[j + 1] = v[j]; v[j + 1] = t }
      mode = v[1]; bestn = dec[v[1]]
      for (i = 2; i <= n; i++) if (dec[v[i]] > bestn) { bestn = dec[v[i]]; mode = v[i] }
      printf "maxrun=%s mode_run=%s peak_usage=%.4f preempt_counter_max=%d hist[", maxr, mode, peaku + 0, peake + 0
      for (i = 1; i <= n; i++) {
        r = v[i]
        printf "%d:%d ", r, dec[r]
        if (r >= (want - 2))
          printf "at%d[samples=%d gen/s=%.0f fwd/s=%.1f noop_share=%.3f calls/s=%.1f]", \
            r, dec[r], dgen[r] / dtot[r], dfor[r] / dtot[r], \
            (dfor[r] + dzer[r] > 0 ? dzer[r] / (dfor[r] + dzer[r]) : 0), (dfor[r] + dzer[r]) / dtot[r]
      }
      printf "]"
    }' "$csv"
}

# sicko:keep _watch <label> <conc-target>: the moment the cell reaches steady decode. A
# sicko:keep C11 boot that never holds 11 falls through to NO-TRIGGER and the residency
# sicko:keep read carries the verdict, so this line is a marker, not a gate.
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

plat_val() {
  printf '%s' "$2" | grep -oE "$1=[0-9.]+" | head -1 | cut -d= -f2
}

cycle_ms() {
  local plat=$1 hasz=$2 c
  if (( hasz == 1 )); then
    c=$(plat_val cycleC "$plat")
    [[ -n $c ]] && { printf '%s' "$c"; return; }
  fi
  plat_val cycle2 "$plat"
}

# sicko:keep cadence_note <label> <plateau> <shape>: the no-op share against the 0.500
# sicko:keep every counter boot has read at C7. At C11 there is no reference draw, so the
# sicko:keep share is recorded for THEORY.md and read against 0.500 only.
cadence_note() {
  local label=$1 plat=$2 shape=$3 share cps
  share=$(plat_val noop_share "$plat")
  cps=$(plat_val calls "$plat")
  if [[ -z $share ]]; then
    st CADENCE-$label 0 "noop_share=absent shape=$shape: the shipped tree carries no call counter"
    return 0
  fi
  st CADENCE-$label 0 "noop_share=$share calls_per_s=${cps:-absent} shape=$shape against 0.500 on every shipped C7 counter boot"
}

# sicko:keep bench.py prints 15 table columns: fill conc each ttft ttft95 wall in out win
# sicko:keep sust acc preempt match accwin bg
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

# _cell <label> <salt> <mode> <shape> <fills> <conc> <dec> <counter 0|1>
_cell() {
  local label=$1 salt=$2 mode=$3 shape=$4 fills=$5 conc=$6 dec=$7 hasz=$8
  local rc=0 clog jlog csv maxrun nsamp bmsame t0 dt peaku
  local r0 w0 g0 p0 u0 e0 c0 i0 s0 z0 r1 w1 g1 p1 u1 e1 c1 ic1 is1 z1
  local dzero diters dgen dprompt dcached dpreempt cps share real cycle plat cms res
  clog=$OUT/$shape-$salt.log
  jlog=$OUT/cell-$salt.json
  csv=$OUT/pool-$salt.csv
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
  peaku=$(awk -F, 'NR>1 && $6>u {u=$6} END {printf "%.4f", u+0}' "$csv")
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
  res=$(residency "$csv" "$conc")
  if [[ $bmsame == "$(bootmark)" ]]; then bmsame=yes; else bmsame=NO-RESTARTED; fi
  st CELL-END-$salt $rc "t=${dt}s json=$([[ -s $jlog ]] && echo yes || echo no) maxrun=$maxrun peak_usage=$peaku nsamp=$nsamp bootmark_same=$bmsame dzero=$dzero dforwards=$diters whole_cell_calls_per_s=$cps noop_share=$share real_share=$real cycle_cell=$cycle cycle_ms=${cms:-absent} dgen=$dgen dprompt=$dprompt dcached=$dcached dpreempt=$dpreempt usage1=$u1 plateau[$plat]"
  st TEL-$salt 0 "$(grep -m1 'tel=' "$clog" | tr -s ' ')"
  cadence_note "$label" "$plat" "$shape"
  emit_row "$label" "$salt" "$mode" "$shape" "$clog" \
    "$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' \
        "$dzero" "$diters" "$cps" "$share" "$real" "$cycle" "$maxrun" "$bmsame" \
        "${cms:-absent}" "$res" "$plat")"
  return $rc
}

# sicko:keep accept_window parks a ~1M-token prompt in the prefix cache, so it runs after
# sicko:keep the cells of its boot, never before them.
accept_window() {
  local label=$1 salt=$2 rc log
  log=$OUT/accwin-$label.log
  idle_gate pre-accwin-$label 60 || st GATE-WARN 1 "not idle before accept_window $label"
  timeout -k 30 "$ACC_CAP" "$PY" "$ACCW" --base-url "$BASE" --salt "$salt" --trials 3 \
    > "$log" 2>&1
  rc=$?
  st ACCWIN-$label $rc "$(grep -E '^MEAN|^warm' "$log" | tr '\n' ' ') trials=$(grep -c '^trial' "$log")"
}

# sicko:keep needles (prefix_state_check) asks for two random hex codes the model cannot
# sicko:keep guess, cold, warm from cache, and after one grown turn. A wrong ring slot
# sicko:keep shows up here as a lost needle rather than as a slower cell.
needles() {
  local label=$1 rc log
  log=$OUT/needles-$label.log
  idle_gate pre-needles-$label 120 || st GATE-WARN 1 "not idle before needles $label"
  timeout -k 30 "$NEEDLE_CAP" "$PY" "$NEEDLES" --base-url "$BASE" \
    --depth 20000 --trials 3 --sessions 4 > "$log" 2>&1
  rc=$?
  st NEEDLES-$label $rc "ok=$(grep -c 'needles_ok=True' "$log") bad=$(grep -c 'needles_ok=False' "$log") baseline=$(grep -m1 -oE 'cold baseline: [0-9]+/[0-9]+' "$log") verdict=$(grep -m1 'VERDICT' "$log" | sed 's/^ *//')"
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

# sicko:keep c7_gate: verdict (i), the cost of the grid change at the shipped shape.
# sicko:keep Counts only: preempts, the pool, TTFT (0.49% spread over four same-tree
# sicko:keep boots, so a 2% move is a real move), and the correctness columns. It makes no
# sicko:keep rate claim, and the row's rate columns are read nowhere in this verdict.
c7_gate() {
  local out
  out=$(awk -F'\t' -v lo="$C7_TTFT_LO" -v hi="$C7_TTFT_HI" -v pair="$C7_TTFT_PAIR_GATE" \
    -v band="$POOL_BAND" '
      function num(x) { gsub(/,/, "", x); gsub(/%/, "", x); return x + 0 }
      function field(row, key,   m) { if (match(row, key "=[0-9.]+")) { m = substr(row, RSTART + length(key) + 1, RLENGTH - length(key) - 1) + 0; return m } return -1 }
      $4 == "n7" && $1 == "U1" { s["preempt"] = num($16); s["ttft"] = num($8); s["match"] = num($17); s["acc"] = num($15); s["bg"] = num($19); s["each"] = num($7); s["usage"] = field($29, "peak_usage"); s["bmsame"] = $27; have_s = 1 }
      $4 == "n7" && $1 == "U2" { a["preempt"] = num($16); a["ttft"] = num($8); a["match"] = num($17); a["acc"] = num($15); a["bg"] = num($19); a["each"] = num($7); a["usage"] = field($29, "peak_usage"); a["bmsame"] = $27; a["share"] = $23; a["cps"] = $22; have_a = 1 }
      END {
        if (!have_s || !have_a) { print "MISSING"; exit }
        d = (a["ttft"] - s["ttft"]) * 100 / s["ttft"]
        ad = d < 0 ? -d : d
        printf "shipped[preempt=%d ttft=%.1f match=%d acc=%.2f bg=%d usage=%.4f] armB[preempt=%d ttft=%.1f match=%d acc=%.2f bg=%d usage=%.4f noop_share=%s calls_per_s=%s]",
          s["preempt"], s["ttft"], s["match"], s["acc"], s["bg"], s["usage"], a["preempt"], a["ttft"], a["match"], a["acc"], a["bg"], a["usage"], a["share"], a["cps"]
        printf " | same_shape=%s (each %s vs %s, tolerance 0.1%%)", (s["each"] * 1.001 > a["each"] && a["each"] * 1.001 > s["each"] ? "yes" : "NO"), s["each"], a["each"]
        printf " | ttft_delta=%+.2f%% gate=%s%% band=[%s,%s] in_band=%s", d, pair, lo, hi, (a["ttft"] >= lo && a["ttft"] <= hi ? "yes" : "no")
        printf " | preempts=%d (wants 0) correctness=%s", a["preempt"], (a["match"] >= 100 && a["acc"] >= 4.6 && a["bg"] == 0 && a["usage"] < 0.98 ? "ok" : "BAD")
        bad = ""
        if (a["preempt"] != 0) bad = bad " preempts"
        if (s["preempt"] != 0) bad = bad " control_preempts"
        if (ad > pair) bad = bad " ttft_move"
        if (a["ttft"] < lo || a["ttft"] > hi) bad = bad " ttft_out_of_band"
        if (a["match"] < 100 || a["acc"] < 4.6 || a["bg"] != 0 || a["usage"] >= 0.98) bad = bad " correctness"
        if (a["bmsame"] != "yes") bad = bad " bootmark"
        printf " | verdict=%s", (bad == "" ? "C7-UNCHANGED:arm-B-costs-nothing-at-the-shipped-shape" : "C7-REGRESSION:" bad)
      }' "$ROWS" 2>/dev/null)
  if [[ $out == MISSING || -z $out ]]; then
    st C7-GATE 1 "missing the U1 or U2 n7 row in $ROWS; verdict (i) has no read"
    return 1
  fi
  [[ $out == *C7-UNCHANGED* ]] && { st C7-GATE 0 "$out"; return 0; }
  st C7-GATE 1 "$out"
  return 1
}

# sicko:keep c11_gate: verdict (ii). SPEC 2 arm B promised agg 1000-1120 at C11, which is
# sicko:keep a rate claim this session does not read. The count form of the same promise
# sicko:keep is whether the scheduler keeps 11 resident without preempt collapse:
# sicko:keep mode_run >= 9, preempts <= 2, usage under the gate, TTFT p95 within
# sicko:keep ttft_ratio of the mean (the 11 prefill chunks queue serially).
c11_gate() {
  local out
  out=$(awk -F'\t' -v want="$C11_CONC" -v resident="$C11_RESIDENT_GATE" -v pgate="$C11_PREEMPT_GATE" \
    -v TTFT_GATE="$C11_TTFT_RATIO_GATE" '
      function num(x) { gsub(/,/, "", x); gsub(/%/, "", x); return x + 0 }
      function field(row, key,   m) { if (match(row, key "=[0-9.]+")) { m = substr(row, RSTART + length(key) + 1, RLENGTH - length(key) - 1) + 0; return m } return -1 }
      $4 == "c11" { c["preempt"] = num($16); c["ttft"] = num($8); c["ttft95"] = num($9); c["match"] = num($17); c["acc"] = num($15); c["bg"] = num($19); c["each"] = num($7); c["bmsame"] = $27; c["mode_run"] = field($29, "mode_run"); c["peak_run"] = field($29, "maxrun"); c["usage"] = field($29, "peak_usage"); c["share"] = $23; c["cps"] = $22; c["fwd"] = field($30, "fwd"); c["hist"] = $29; have = 1 }
      $4 == "c11" { if (c["ttft"] > 0) ratio = c["ttft95"] / c["ttft"]; else ratio = 0 }
      END {
        if (!have) { print "MISSING"; exit }
        printf "residents[max_seen=%s plateau_mode=%s want=%s] %s", c["peak_run"], c["mode_run"], want, c["hist"]
        printf " | preempts=%d gate<=%d", c["preempt"], pgate
        printf " | ttft_mean=%.1f ttft_p95=%.1f p95/mean=%.2f gate<=%s", c["ttft"], c["ttft95"], ratio, TTFT_GATE
        printf " | usage=%.4f correctness[match=%d acc=%.2f bg=%d] each=%s", c["usage"], c["match"], c["acc"], c["bg"], c["each"]
        printf " | cadence[noop_share=%s calls_per_s=%s fwd_per_s=%s]", c["share"], c["cps"], c["fwd"]
        bad = ""
        if (c["mode_run"] < resident) bad = bad " residents_below_" resident
        if (c["preempt"] > pgate) bad = bad " preempts"
        if (c["usage"] >= 0.98) bad = bad " usage"
        if (c["match"] < 100 || c["acc"] < 4.6 || c["bg"] != 0) bad = bad " correctness"
        if (ratio > TTFT_GATE) bad = bad " ttft_p95"
        if (c["bmsame"] != "yes") bad = bad " bootmark"
        printf " | verdict=%s", (bad == "" ? "C11-KEEPS-11:arm-B-admits-the-shape" : "C11-COLLAPSE:" bad)
      }' "$ROWS" 2>/dev/null)
  if [[ $out == MISSING || -z $out ]]; then
    st C11-GATE 1 "no c11 row in $ROWS; verdict (ii) has no read"
    return 1
  fi
  st C11-GATE "$([[ $out == *C11-KEEPS-11* ]] && echo 0 || echo 1)" "$out"
  st C11-NOTE 0 "SPEC 2 arm B acceptance is agg >= +3% over a same-shape shipped draw; the shipped tree cannot serve this shape, and session 4 6 voids any single-draw rate below ~7%, so this session reads no rate"
  [[ $out == *C11-KEEPS-11* ]]
}

RESTORED=0
DEPLOYING=0
SERVE_EDITED=0
restore() {
  local rc=0
  dropin_remove
  serve_restore
  SERVE_EDITED=0
  DEPLOYING=1
  deploy "$PROD_SHA" "$PROD_TREE" restore prod "$OUT/boot-U1.txt" || rc=1
  DEPLOYING=0
  st RESTORE-SKIP-C11 0 "the shipped tree cannot run a C11 cell: max_num_seqs 8 caps admission and the decode grid stops at 8 requests, so U3 boots and verifies only"
  RESTORED=1
  return $rc
}
on_exit() {
  local rc=$?
  (( SAMPLER_PID != 0 )) && kill "$SAMPLER_PID" 2>/dev/null
  (( CELL_PID != 0 )) && kill "$CELL_PID" 2>/dev/null
  st EXIT $rc "session5 left off here; see $STATUS"
  if (( RESTORED == 0 )); then
    dropin_remove
    if (( DEPLOYING == 1 )); then
      st TRAP-PARTIAL 1 "deploy in flight: config reverted, its own health poll and rollback own the service"
    else
      st TRAP-RESTORE 0 "exited before the restore phase; restoring shipped tree and launcher config now"
      serve_restore
      deploy "$PROD_SHA" "$PROD_TREE" trap-restore prod ""
    fi
  fi
}

run_armB_boot() {
  local label=$1 rc=0
  st BOOT-START-$label 0 "sha=$B_SHA tree=$B_TREE mode=armB mns=$MNS_WANT lattice=+55"
  serve_armB_on || { st BOOT-ABORT-$label 1 "could not apply the arm B config edit"; return 1; }
  SERVE_EDITED=1
  DEPLOYING=1
  if ! deploy "$B_SHA" "$B_TREE" "$label" armB "$OUT/boot-U1.txt"; then
    DEPLOYING=0
    st BOOT-DEPLOY-FAILED-$label 1 "see $OUT/deploy-$label.log and $OUT/boot-$label.txt"
    return 1
  fi
  DEPLOYING=0
  idle_gate pre-$S2_SALT || { st BOOT-ABORT-$label 1 "endpoint not idle before $S2_SALT"; return 1; }
  _cell "$label" "$S2_SALT" armB n7 "$N7_FILLS" "$N7_CONC" "$DEC" 1
  rc=$?
  c7_gate
  idle_gate pre-$S3_SALT || st GATE-WARN 1 "not idle before the C11 cell"
  _cell "$label-c11" "$S3_SALT" armB c11 "$C11_FILLS" "$C11_CONC" "$DEC" 1
  rc=$(( rc + $? ))
  c11_gate
  accept_window "$label" "$ACCW_SALT"
  needles "$label"
  st BOOT-END-$label $rc "el=$(elapsed)s cell_rc_sum=$rc"
  return $rc
}

rows_header() {
  printf 'label\tsalt\tmode\tshape\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tdzero\tdforwards\tcalls_per_s\tnoop_share\treal_share\tcycle_cell\tmaxrun\tbmsame\tcycle_ms\tresidency\tplateau\n'
}

# sicko:keep stub_row writes one rows.tsv line by column number, so the verdict
# sicko:keep functions are read from the same fields the box run produces.
stub_row() {
  local label=$1 shape=$2 ttft=$3 ttft95=$4 preempt=$5 match=$6 acc=$7 bg=$8 share=$9 cps=${10} resid=${11}
  local plat=${12}
  printf '%s\t167340\tarmB\t%s\t67\t7\t660,315\t%s\t%s\t470.0\t13,322\t210\t62.0\t871\t%s\t%s\t%s\t4.95\t%s\t1670\t1780\t%s\t%s\t0.500\t43.00\t7\tyes\t43.00\t%s\t%s\n' \
    "$label" "$shape" "$ttft" "$ttft95" "$acc" "$preempt" "$match" "$bg" "$cps" "$share" "$resid" "$plat" >> "$ROWS"
}

if [[ ${1:-} == --cellstub ]]; then
  OUT=$(mktemp -d); STATUS=$OUT/STATUS.log; ROWS=$OUT/rows.tsv
  SERVE=$OUT/serve-4x-1m.sh; SERVE_BAK=$OUT/serve-4x-1m.sh.orig
  printf 'vllm serve ...\n    --max-num-seqs 8 \\\n' > "$SERVE"
  printf 'CC_JSON+=%s\n' ', "cudagraph_capture_sizes": [1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 16, 20, 24, 25, 30, 32, 35, 40, 48, 56, 64, 72, 80]' >> "$SERVE"
  printf 'label\tsalt\tmode\tshape\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tdzero\tdforwards\tcalls_per_s\tnoop_share\treal_share\tcycle_cell\tmaxrun\tbmsame\tcycle_ms\tresidency\tplateau\n' > "$ROWS"
  echo 0 > "$OUT/snapn"
  STUB_RUN=7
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
  }
  st STUB 0 "out=$OUT cell+residency+config-edit+gate+both verdicts, no endpoint"
  _cell U1 1 prod n7 "$N7_FILLS" "$N7_CONC" "$DEC" 0
  STUB_RUN=$C11_CONC
  _cell U2-c11 2 armB c11 "$C11_FILLS" "$C11_CONC" "$DEC" 1
  STUB_RUN=$N7_CONC
  _cell U2 3 armB n7 "$N7_FILLS" "$N7_CONC" "$DEC" 1
  echo "--- residency on a synthetic 11-resident plateau (expect maxrun=11 mode_run=11) ---"
  printf 'time,running,waiting,gen_tokens,prompt_tokens,usage,preempt,cached_prompt,iter_count,iter_sum,zero_steps\n' > "$OUT/syn.csv"
  for n in 1 2 3 4 5 6 7 8; do printf '%s,11,0,%s,4337000,0.8200,0,0,%s,%s,%s\n' "$(( 1000 + n * 5 ))" "$(( 800000 + n * 4700 ))" "$(( n * 240 ))" "$(( n * 8400 ))" "$(( n * 240 ))" >> "$OUT/syn.csv"; done
  echo "$(residency "$OUT/syn.csv" 11)"
  printf 'time,running,waiting,gen_tokens,prompt_tokens,usage,preempt,cached_prompt,iter_count,iter_sum,zero_steps\n' > "$OUT/syn2.csv"
  for n in 1 2 3 4 5 6 7 8 9 10 11 12; do printf '%s,%s,0,%s,4337000,0.8200,0,0,%s,%s,%s\n' "$(( 2000 + n * 5 ))" "$(( n <= 3 ? 9 : 11 ))" "$(( 800000 + n * 4700 ))" "$(( n * 240 ))" "$(( n * 8400 ))" "$(( n * 240 ))" >> "$OUT/syn2.csv"; done
  resid_check=$(residency "$OUT/syn2.csv" 11)
  [[ $resid_check == *"mode_run=11"* && $resid_check == *"hist[9:2"* ]] && echo "OK: residency mode is the argmax and the histogram ascends" || echo "BUG: residency printed $resid_check"
  echo "--- config edit cycle on a copy of the real serve lines ---"
  serve_backup && serve_armB_on && serve_restore
  grep -qE -- '--max-num-seqs 12|48, 55, 56' "$SERVE" && echo "BUG: edit survived the restore" || echo "OK: serve file back to shipped"
  echo "--- boot gates ---"
  printf 'pool_tokens=5,340,298\nmax_num_seqs_line=\x27max_num_seqs\x27: 8\ndecode_grid_line=decode_cudagraph_capture_request_sizes\x27: [1, 2, 3, 4, 5, 6, 7, 8]\ngroup_sizes=kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)\nzero_token_metric_lines=0\nalign_env_lines=0\nprobe_env_lines=0\nprofile_route_lines=0\nerror_lines=0\n' > "$OUT/boot-prod.txt"
  printf 'pool_tokens=5,337,900\nmax_num_seqs_line=\x27max_num_seqs\x27: 12\ndecode_grid_line=decode_cudagraph_capture_request_sizes\x27: [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]\ngroup_sizes=kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)\nzero_token_metric_lines=4\nalign_env_lines=0\nprobe_env_lines=0\nprofile_route_lines=0\nerror_lines=0\ncmdline_max_num_seqs=--max-num-seqs 12\n' > "$OUT/boot-armB.txt"
  gate "$OUT/boot-prod.txt" prod && echo "OK: shipped boot accepted" || echo "BUG: shipped boot rejected"
  gate "$OUT/boot-armB.txt" armB "$OUT/boot-prod.txt" && echo "OK: armB boot accepted, R5 compared" || echo "BUG: armB boot rejected"
  sed 's/\[1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12\]/[1, 2, 3, 4, 5, 6, 7, 8, 10, 12]/' "$OUT/boot-armB.txt" > "$OUT/boot-nogrid.txt"
  gate "$OUT/boot-nogrid.txt" armB && echo "BUG: the 11-request grid was not required" || echo "OK: missing 11 in the grid rejected"
  sed "s/max_num_seqs': 12/max_num_seqs': 8/" "$OUT/boot-armB.txt" > "$OUT/boot-nomns.txt"
  gate "$OUT/boot-nomns.txt" armB && echo "BUG: max_num_seqs 8 accepted on an armB boot" || echo "OK: flag-not-landed rejected"
  sed 's/group sizes (3232, 3232, 3232, 3232, 8, 3232)/group sizes (3232, 3232, 3232, 3232, 12, 3232)/' "$OUT/boot-armB.txt" > "$OUT/boot-groups.txt"
  gate "$OUT/boot-groups.txt" armB "$OUT/boot-prod.txt" && echo "BUG: a groups-line move passed R5" || echo "OK: R5 catches a groups-line move"
  sed 's/align_env_lines=0/align_env_lines=1/' "$OUT/boot-armB.txt" > "$OUT/boot-align.txt"
  gate "$OUT/boot-align.txt" armB && echo "BUG: align leak accepted" || echo "OK: align leak caught"
  echo "--- verdict functions ---"
  rows_header > "$ROWS"
  stub_row U1 n7 264.0 270.0 0 100 4.90 0 absent absent "maxrun=7 mode_run=7 peak_usage=0.8900 preempt_counter_max=0 hist[7:70]" "gen=754.5 fwd=47.0 noop=absent calls=absent noop_share=absent real_share=absent cycleC=absent cycle2=42.58 tok_per_cycle=32.1"
  stub_row U2 n7 264.4 271.0 0 100 4.92 0 0.500 93.1 "maxrun=7 mode_run=7 peak_usage=0.8900 preempt_counter_max=0 hist[7:70]" "gen=760.0 fwd=46.5 noop=46.5 calls=93.1 noop_share=0.500 real_share=0.500 cycleC=42.98 cycle2=42.98 tok_per_cycle=35.0"
  c7_gate && echo "OK: C7 gate passes a matched pair" || echo "BUG: good pair rejected"
  rows_header > "$ROWS"
  stub_row U1 n7 264.0 270.0 0 100 4.90 0 absent absent "maxrun=7 mode_run=7 peak_usage=0.8900" "gen=754.5 fwd=47.0"
  stub_row U2 n7 271.0 280.0 3 100 4.92 0 0.500 93.1 "maxrun=7 mode_run=7 peak_usage=0.9900" "gen=700.0 fwd=44.0"
  c7_gate || echo "OK: a 2.7% TTFT move with 3 preempts fails the C7 gate"
  rows_header > "$ROWS"
  stub_row U1 n7 264.0 270.0 0 100 4.90 0 absent absent "maxrun=7 mode_run=7 peak_usage=0.8900" "gen=754.5 fwd=47.0"
  stub_row U2 n7 264.0 270.0 0 100 4.90 0 0.500 93.1 "maxrun=7 mode_run=7 peak_usage=0.8900" "gen=754.5 fwd=47.0"
  stub_row U2-c11 c11 168.0 318.0 0 100 4.94 0 0.500 96.0 "maxrun=11 mode_run=11 peak_usage=0.8400 preempt_counter_max=0 hist[1:2 3:1 7:6 11:44 at9[..] at11[samples=44 gen/s=980 fwd/s=52.0 noop_share=0.500 calls/s=104.0]]" "gen=980.0 fwd=52.0 noop=52.0 calls=104.0 noop_share=0.500 real_share=0.500 cycleC=38.46 cycle2=38.46 tok_per_cycle=45.0"
  c11_gate && echo "OK: C11 keeps 11 resident" || echo "BUG: 11-resident row rejected"
  rows_header > "$ROWS"
  stub_row U1 n7 264.0 270.0 0 100 4.90 0 absent absent "maxrun=7 mode_run=7 peak_usage=0.8900" "gen=754.5 fwd=47.0"
  stub_row U2 n7 264.0 270.0 0 100 4.90 0 0.500 93.1 "maxrun=7 mode_run=7 peak_usage=0.8900" "gen=754.5 fwd=47.0"
  stub_row U2-c11 c11 168.0 318.0 5 100 4.94 0 0.500 96.0 "maxrun=11 mode_run=6 peak_usage=0.9900 preempt_counter_max=5 hist[1:2 7:6 11:20 at11[samples=20 gen/s=980 fwd/s=52.0 noop_share=0.500 calls/s=104.0]]" "gen=900.0 fwd=50.0 noop=50.0 calls=100.0 noop_share=0.500 real_share=0.500 cycleC=40.00 cycle2=40.00 tok_per_cycle=45.0"
  c11_gate || echo "OK: a 6-resident plateau with 5 preempts fails the C11 gate"
  rows_header > "$ROWS"
  stub_row U1 n7 264.0 270.0 0 100 4.90 0 absent absent "x" "y"
  c11_gate || echo "OK: no c11 row means no verdict (ii) read"
  c7_gate || echo "OK: no U2 n7 row means no verdict (i) read"
  echo "--- STATUS lines ---"
  grep -E 'CELL-END|CADENCE|GATE-|POOL-|R5-|SERVE-|C7-GATE|C11-GATE|ROW-' "$STATUS" | tail -30
  rm -rf "$OUT"; exit 0
fi

if [[ ${1:-} == --selftest ]]; then
  st SELFTEST 0 "$(bootmark) zero_lines=$(counter_metric_lines) align_env=$(align_env_lines) probe_env=$(probe_env_lines) serve_sha256=$(sha256sum "$SERVE" | cut -c1-16)"
  boot_check "$OUT/selftest-boot.txt" prod
  cat "$OUT/selftest-boot.txt"
  idle_gate selftest 30
  pool_watch start "$OUT/selftest-pool.csv" $$
  sleep 12
  pool_watch stop
  echo "residency: $(residency "$OUT/selftest-pool.csv" 7)"
  echo "plateau: $(plateau_read "$OUT/selftest-pool.csv" 7 "$(counter_metric_lines)")"
  exit 0
fi

trap on_exit EXIT
trap 'exit 143' INT TERM

st START 0 "host=$(hostname) out=$OUT prod=$PROD_SHA armB=$B_SHA dec=$DEC c11=fills$C11_FILLS/conc$C11_CONC timing_claim=none(OPS-AGENT RULE 3, session 4 6) judged=counts"
[[ -f $ROWS ]] && mv "$ROWS" "$ROWS.$(date -u +%Y%m%dT%H%M%SZ)"
rows_header > "$ROWS"

cat "$V/state/last_good" > "$OUT/pre.txt" 2>&1
{
  echo "# preflight $(now)"
  systemctl --user is-active qwen38-fn.service
  git -C "$V/vllm" rev-parse HEAD 'HEAD^{tree}'
  ls -d "$DROPIN" 2>/dev/null && echo "PREFLIGHT: drop-in dir already present"
  echo "launcher_tail=$(tail -1 "$LAUNCH")"
  echo "serve_sha256=$(sha256sum "$SERVE" | cut -c1-16)"
  grep -nE -- '--max-num-seqs|cudagraph_capture_sizes' "$SERVE"
  echo "$(bootmark)"
  fmt "$(snap)"
} >> "$OUT/pre.txt" 2>&1
HEAD_SHA=$(git -C "$V/vllm" rev-parse HEAD)
HC=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$BASE/health")
st PREFLIGHT 0 "unit=$(systemctl --user is-active qwen38-fn.service) health=$HC head=$HEAD_SHA last_good=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null) serve_sha256=$(sha256sum "$SERVE" | cut -c1-16)"
if [[ $HEAD_SHA != "$PROD_SHA" || $HC != 200 ]]; then
  st PREFLIGHT-ABORT 1 "head=$HEAD_SHA health=$HC; expected $PROD_SHA and 200"
  exit 1
fi
if grep -qE -- '--async-scheduling-depth|VLLM_PP_PHASE_ALIGN|VLLM_MOE_UNION_PROBE' "$LAUNCH" "$SERVE"; then
  st PREFLIGHT-ABORT 1 "a leftover experiment flag sits in $LAUNCH or $SERVE; clean it first"
  exit 1
fi
serve_backup || exit 1
idle_gate preflight || { st PREFLIGHT-ABORT 1 "endpoint not idle at preflight: another tenant"; exit 1; }
fetch_bundle "$BUNDLE" "$B_SHA" "$B_TREE" armB-lab || exit 1

BOOTS=${2:-U1,U2,U3}
want() { [[ ",$BOOTS," == *",$1,"* ]]; }
st BOOT-LIST 0 "boots=$BOOTS"
WANT_RESTORE=1
if ! want U2 && ! want U3; then
  WANT_RESTORE=0
  RESTORED=1
  st RESTORE-SKIP 0 "shipped-only partial run: the shipped tree stays deployed, so the trap has nothing to undo"
fi

st PHASE 0 "U1: shipped counts baseline, n7 167340 then needles; C11 is not runnable here"
if want U1; then
  st BOOT-START-U1 0 "sha=$PROD_SHA mode=prod"
  DEPLOYING=1
  if deploy "$PROD_SHA" "$PROD_TREE" U1 prod ""; then
    DEPLOYING=0
    idle_gate pre-$S1_SALT && _cell U1 "$S1_SALT" prod n7 "$N7_FILLS" "$N7_CONC" "$DEC" 0
    needles U1
  else
    DEPLOYING=0
    st BOOT-DEPLOY-FAILED-U1 1 "see $OUT/deploy-U1.log; arm B cannot be judged without the shipped baseline"
    BOOTS=${BOOTS//U2,/}
    st BOOT-LIST 1 "U2 dropped from the run: $BOOTS"
  fi
fi

st PHASE 0 "U2: arm B (mns 12 + lattice 55) C7 regression gate then the C11 count cell"
if want U2; then run_armB_boot U2; fi

if (( WANT_RESTORE )); then
  st PHASE 0 "U3: restore shipped config and tree, full boot verify"
  restore
fi

st PROD-HEALTH 0 "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}') unit=$(systemctl --user is-active qwen38-fn.service) health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$BASE/health") serve_matches_backup=$(cmp -s "$SERVE" "$SERVE_BAK" && echo yes || echo NO) dropin=$(ls -d "$DROPIN" 2>/dev/null || echo none) last_good=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null) $(fmt "$(snap)")"
st DONE 0 "rows=$ROWS verdict_i_pass=$(grep -cF '|C7-GATE|0|' "$STATUS") verdict_ii_pass=$(grep -cF '|C11-GATE|0|' "$STATUS")"
tar czf "$OUT/session5.tgz" -C "$OUT" . 2>/dev/null
st TAR 0 "artifacts=$OUT/session5.tgz size=$(du -h "$OUT/session5.tgz" | cut -f1)"
exit 0
