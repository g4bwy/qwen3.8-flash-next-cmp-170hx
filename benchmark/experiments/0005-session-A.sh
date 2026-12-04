#!/usr/bin/env bash
# 0005 session A: the R005-A pre-anchor and the arm 0 kernel pricing.
#
# Two phases, one boot list, one exit trap that always leaves production on
# shipped bb199515da with no drop-in.
#
# PHASE R005-A (SPEC 3.1, ~62 box-min + the shipped reference boot):
#   B1..B6  counter tip 55caef5ca1, shipped launch config (mns 8, no drop-in,
#           no probe, no profiler), one n7 C7 draw each at salt 167401 with
#           --decode 4096, and a cold C1 draw at salt 180901 on B1, B3, B5.
#   B7      shipped bb199515da plain, the same C7 167401 cell once: the 7th
#           sample, uncountered, read for TTFT and the count columns only.
#   No timing claim is made from a single boot, and no CUPTI window opens on
#   any boot of this session (SPEC 4.0b).
# sicko:keep Salt is REUSED on every boot by design: the same content on every
# sicko:keep boot cancels the draw and leaves the machine. A fresh boot is a cold
# sicko:keep pool, so the 0002 prefix-cache trap (seeds salt..salt+6 sharing 6 of
# sicko:keep 7 prompts) needs a warm pool to bite and cannot fire here.
#
# PHASE ARM0 (SPEC 1.1 scope row 0, 5.2, and the two section 7 deltas):
#   A1      arm1-lab tip 79ed7854fd with all three int8 envs OFF: the identity
#           boot. The claim line must be ABSENT and the counters normal; one
#           n7 cell at salt 167402 is the regression canary against the anchor
#           cloud.
# sicko:keep   A2      the same tree with VLLM_QWEN4EXP_DENSE_W8A8=1 _MIN_M=1 _TWIN=1 in a
# sicko:keep           systemd drop-in, restarted through `qwen38-fn deploy <same sha>`
# sicko:keep           (the checkout is a no-op and the restart picks up the env; the
# sicko:keep           promote writes the sha that is already the experiment sha, and
# sicko:keep           the trap puts last_good back on shipped). Boot gates: the claim
# sicko:keep           line family, the tier T2 wired line, and the AC5 engine-level
# sicko:keep           census (calls/s and no-op share against the anchor medians) on
# sicko:keep           one n7 cell at salt 167403.
# sicko:keep   MICRO   on A2, endpoint idle and outside any cell: 0005-arm0-microbench.py
# sicko:keep           prices cutlass int8 vs the served bf16 GEMM at the claimed
# sicko:keep           shapes and the served row classes, hc_gate_mix EMIT_INT8 on
# sicko:keep           versus off, and the fused gated norm with twin versus today's
# sicko:keep           RMSNormGated. CUDA graph replay only, median of 11 rounds.
#
# sicko:keep The C11 leg of SPEC 3.3 is R005-B, a separate session on the arm-B launcher
# sicko:keep config (mns 12 plus the 55 lattice entry), and the G3-G8 shipped quality
# sicko:keep reference is R005-A2, a separate fire. Neither is in this script and
# sicko:keep neither is run here.
#
# Run: /home/gab/.local/share/toolsmith/tools/bin/ssh-detached-run \
#        --target vllm@10.0.3.245 --log <driver log> --timeout 7200 \
#        -- 'bash /home/vllm/stacks/qwen38-fn/benchmark-run/0005-session-A.sh \
#             --boots B1,B2,B3,B4,B5,B6,B7'
# Modes: --selftest (read-only look at the current boot), --cellstub (cell,
# counter, plateau, row parse, census and kill-switch math on fake data, no
# endpoint), --boots <list>.

set -uo pipefail
PATH=/usr/local/bin:/usr/bin:/bin:$PATH

V=/home/vllm/stacks/qwen38-fn
PY=$V/vllm/.venv/bin/python
BENCH=$V/patchset/benchmark/bench.py
CLI=$V/bin/qwen38-fn
BASE=http://127.0.0.1:8000
SLOG=$V/logs/current.log
LAUNCH=$V/bin/run-server.sh
SERVE=$V/patchset/serve-4x-1m.sh
RUNDIR=${RUNDIR:-$V/benchmark-run}
DROPIN=/home/vllm/.config/systemd/user/qwen38-fn.service.d
OUT=$V/logs/0005A
STATUS=$OUT/STATUS.log
ROWS=$OUT/rows.tsv
BUNDLE=/tmp/0005-arm1-lab.bundle
MICRO=$RUNDIR/0005-arm0-microbench.py

PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f
PROD_TREE=c76a5004b934ce65f77c42d2b7506f3047f755ca
CT_SHA=55caef5ca1239c1db87d42cf2cf589ac7f2900f1
CT_TREE=2245512fb58d04b6872d1a8eddb1ae04ddd5a1e4
A1_SHA=79ed7854fd65f240fd4c714036d607f4064292c5
A1_TREE=3b647f6c8b3e7ddf0ac64a071cee5d6be99c7289

CTX=1000000
N7_FILLS=67
N7_CONC=7
C1_FILLS=100
C1_CONC=1
DEC=4096
PP_CALLS=4
CELL_CAP=1700
GATE_CAP=150
ARM_CAP=620
BOOT_CAP=400
MICRO_CAP=2400

SALT_C7=167401
SALT_C1=180901
SALT_CANARY=167402
SALT_CENSUS=167403
NOOP_BASELINE=0.500
POOL_WANT=5340298
POOL_BAND=0.5
KILL_SWITCH_PCT=4.0
TOK_CYCLE_MATCH_PCT=5.0
M_CLASSES="5,10,25,35,128,512,2048,9728"

[[ ${1:-} == --cellstub ]] || mkdir -p "$OUT"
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

# sicko:keep quant_env_state reads the three int8 variables of SPEC 6.3. The
# sicko:keep launcher serve-4x-1m.sh exports DENSE_W8A8=0 and
# sicko:keep DENSE_W8A8_MIN_M=1 with :- defaults on every boot, production
# sicko:keep included, so the presence of an environment line says nothing and
# sicko:keep only its value does. Canonical keys: arm, min_m, twin.
# sicko:keep QUANT_ENV_SRC redirects the read to a file of NUL-separated lines,
# sicko:keep which is how --cellstub covers this mapping with no service.
quant_env_state() {
  local src=${QUANT_ENV_SRC:-} pid
  if [[ -z $src ]]; then
    pid=$(systemctl --user show --value -p MainPID qwen38-fn.service)
    src=/proc/$pid/environ
  fi
  tr '\0' '\n' < "$src" 2>/dev/null \
    | grep -oE '^VLLM_QWEN4EXP_(DENSE_W8A8|DENSE_W8A8_MIN_M|DENSE_W8A8_TWIN)=[0-9a-zA-Z]+' \
    | sed -E 's/^VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=/min_m=/; s/^VLLM_QWEN4EXP_DENSE_W8A8_TWIN=/twin=/; s/^VLLM_QWEN4EXP_DENSE_W8A8=/arm=/' \
    | sort -u | tr '\n' ' '
}

env_value() {
  printf '%s' "$1" | tr ' ' '\n' | grep -m1 -oE "^$2=[0-9a-zA-Z]+" | cut -d= -f2
}

env_on() {
  local v
  v=$(env_value "$1" "$2")
  [[ $v == 1 || $v == true ]] && printf 1 || printf 0
}

foreign_env_lines() {
  local pid
  pid=$(systemctl --user show --value -p MainPID qwen38-fn.service)
  tr '\0' '\n' < "/proc/$pid/environ" 2>/dev/null \
    | grep -cE '^(VLLM_PP_PHASE_ALIGN|VLLM_MOE_UNION_PROBE|VLLM_QWEN4EXP_DRAFT_W8A8|VLLM_QWEN4EXP_LMHEAD_W8A8)=1$'
}

t2_lines() {
  post_banner_slice | grep -m1 -oE 'tier T2: producer-emitted twins wired for [0-9]+ of [0-9]+ claimed linears; [0-9]+ claimed linears keep bf16'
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

# boot_check <out-file> <mode: prod|counter|arm1-off|arm1-t2>
boot_check() {
  local out=$1 mode=$2
  local slice zero_lines qenv foreign grid mns groups pool capture pn errs
  slice=$(post_banner_slice)
  pick() {
    local v
    v=$(printf '%s\n' "$slice" | grep -m1 -oE "$1")
    printf '%s\n' "${v:-$2}"
  }
  zero_lines=$(counter_metric_lines)
  qenv=$(quant_env_state)
  foreign=$(foreign_env_lines)
  grid=$(printf '%s\n' "$slice" | grep -oE "decode_cudagraph_capture_request_sizes': \[[0-9, ]+\]" | tail -1)
  mns=$(printf '%s\n' "$slice" | grep -oE "'max_num_seqs': [0-9]+" | tail -1)
  capture=$(tr '\r' '\n' <<<"$slice" \
    | grep -oE 'graphs \((FULL|PIECEWISE)\): 100%\|[^|]*\| [0-9]+/[0-9]+' \
    | sed -E 's/graphs \(([A-Z]+)\): 100%\|[^|]*\| /\1=/' | sort -u | tr '\n' ' ')
  groups=$(printf '%s\n' "$slice" | grep -m1 -oE 'kv cache group sizes \([0-9, ]+\)')
  pool=$(printf '%s\n' "$slice" | grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' | grep -oE '[0-9,]+')
  pn=$(printf '%s\n' "$slice" | grep -c 'Route: /start_profile')
  errs=$(printf '%s\n' "$slice" | grep -c ' ERROR ')
  {
    echo "# session-A boot check $(now) mode=$mode $(bootmark)"
    pick 'V1 LLM engine \([^)]*\)' BANNER-MISSING
    echo "banner_caveat=the version banner is the installed wheel's, not the tree's; provenance is the head/tree pair below and the deploy log"
    pick "max_num_batched_tokens': 9728" MAX-BATCHED-TOKENS-MISSING
    pick 'Setting attention block size to [0-9]+' BLOCK-SIZE-MISSING
    echo "group_sizes=${groups:-GROUP-SIZES-MISSING}"
    echo "pool_tokens=${pool:-POOL-MISSING}"
    echo "max_num_seqs_line=${mns:-MAX-NUM-SEQS-MISSING}"
    echo "decode_grid_line=${grid:-DECODE-GRID-MISSING}"
    echo "capture_counts=${capture:-CAPTURE-COUNTS-MISSING}"
    pick "speculative_config=SpeculativeConfig\(method=[a-z']+" SPEC-MISSING
    printf 'probe_active_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c 'union probe ACTIVE')"
    printf 'profile_route_lines=%s (this session runs no CUPTI window, wants 0)\n' "$pn"
    printf 'zero_token_metric_lines=%s (counter and arm1 boots want >=1, shipped wants 0)\n' "$zero_lines"
    printf 'quant_env_state=%s\n' "$qenv"
    printf 'quant_arm_on=%s (the launcher pins arm=0 on every boot; arm1-t2 wants 1, every other mode wants 0)\n' "$(env_on "$qenv" arm)"
    printf 'quant_twin_on=%s (arm1-t2 wants 1, every other mode wants 0)\n' "$(env_on "$qenv" twin)"
    printf 'quant_min_m=%s (arm1-t2 wants 1)\n' "$(env_value "$qenv" min_m)"
    printf 'foreign_env_lines=%s (every boot of this session wants 0)\n' "$foreign"
    printf 'claim_line_lines=%s (arm1-t2 wants >=1, every other mode wants 0)\n' "$(printf '%s\n' "$slice" | grep -c 'Dense bf16 linears scored as W8A8 int8')"
    printf 'tier_t2_line=%s\n' "$(t2_lines)"
    printf 'tier_t2_all=%s\n' "$(tr '\r' '\n' <<<"$slice" | grep -oE 'wired for [0-9]+ of [0-9]+ claimed' | sed -E 's/wired for ([0-9]+) of ([0-9]+) claimed/\1:\2/' | paste -sd, -)"
    printf 'draft_t2_line=%s\n' "$(tr '\r' '\n' <<<"$slice" | grep -oE 'tier T2: producer-emitted twins wired for 2 of 3 claimed linears' | head -1)"
    printf 'claim_counts=%s\n' "$(printf '%s\n' "$slice" | grep -oE 'W8A8 int8 via CUTLASS from batch M=[0-9]+: [0-9]+ of [0-9]+ layers' | sed -E 's/.*M=([0-9]+): ([0-9]+) of ([0-9]+).*/M\1:\2of\3/' | sort | uniq -c | tr '\n' ';')"
    printf 'error_lines=%s\n' "$errs"
    printf 'traceback_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c 'Traceback')"
    echo "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')"
    echo "last_good=$(cat "$V/state/last_good" 2>/dev/null)"
    echo "unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
    echo "serve_sha256=$(sha256sum "$SERVE" | cut -c1-16) launcher_tail=$(tail -1 "$LAUNCH")"
    curl -s -m 8 -o /dev/null -w 'health_http=%{http_code}\n' "$BASE/health"
  } > "$out" 2>&1
  st BOOT-CHECK-$(basename "$out" .txt) 0 "file=$out pool=${pool:-?} mns=${mns:-?} groups=${groups:-?} capture=[${capture:-?}] zero=$zero_lines qenv=$qenv profile=$pn err=$errs t2=$(grep -m1 tier_t2_line "$out" | cut -c1-60)"
}

# gate <boot-file> <mode>
gate() {
  local f=$1 mode=$2
  local zl qenv armf twinf foreign pn errs tb pool mns grid groups arm_want twin_want claim_want
  zl=$(grep -oE 'zero_token_metric_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  qenv=$(grep -m1 -oE 'quant_env_state=.*' "$f" | sed 's/^quant_env_state=//')
  armf=$(grep -m1 -oE 'quant_arm_on=[0-9]+' "$f" | cut -d= -f2)
  twinf=$(grep -m1 -oE 'quant_twin_on=[0-9]+' "$f" | cut -d= -f2)
  foreign=$(grep -oE 'foreign_env_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pn=$(grep -oE 'profile_route_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  errs=$(grep -oE 'error_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  tb=$(grep -oE 'traceback_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pool=$(num "$(grep -m1 -oE 'pool_tokens=[0-9,]+' "$f" | cut -d= -f2)")
  mns=$(grep -m1 -oE 'max_num_seqs_line=.*' "$f" | grep -oE '[0-9]+$')
  grid=$(grep -m1 -oE 'decode_grid_line=.*' "$f" | sed -E "s/.*: (\[[0-9, ]+\]).*/\1/")
  groups=$(grep -m1 -oE 'group_sizes=.*' "$f" | sed 's/^group_sizes=//')
  claim_want=0
  case $mode in
    prod)     arm_want=0; twin_want=0 ;;
    counter)  arm_want=0; twin_want=0 ;;
    arm1-off) arm_want=0; twin_want=0 ;;
    arm1-t2)  arm_want=1; twin_want=1; claim_want=1 ;;
    *) st GATE-FAIL 1 "$f: unknown mode=$mode"; return 1 ;;
  esac
  if (( ${foreign:-0} != 0 )); then
    st GATE-FAIL 1 "$f: a foreign experiment env is set (align/probe/draft/lmhead)"; return 1
  fi
  if (( ${pn:-0} != 0 )); then
    st GATE-FAIL 1 "$f: profiler route armed; SPEC 4.0b forbids a CUPTI window on a timing boot"; return 1
  fi
  if (( ${errs:-0} != 0 || ${tb:-0} != 0 )); then
    st GATE-FAIL 1 "$f: $errs ERROR and $tb Traceback lines after the banner"; return 1
  fi
  if [[ $mode == prod ]]; then
    if (( ${zl:-0} != 0 )); then
      st GATE-FAIL 1 "$f: counter metric present on the shipped tree"; return 1
    fi
  elif (( ${zl:-0} < 1 )); then
    st GATE-FAIL 1 "$f: counter metric absent on $mode"; return 1
  fi
  if (( ${armf:-0} != arm_want || ${twinf:-0} != twin_want )); then
    st GATE-FAIL 1 "$f: $mode boot reads [$qenv], wants arm=$arm_want twin=$twin_want"; return 1
  fi
  if (( ${claim_want:-0} == 0 )) && (( $(grep -m1 -oE 'claim_line_lines=[0-9]+' "$f" | cut -d= -f2) != 0 )); then
    st GATE-FAIL 1 "$f: $mode must not print a W8A8 claim line"; return 1
  fi
  if [[ ${mns:-none} != 8 ]]; then
    st GATE-FAIL 1 "$f: $mode boot reads max_num_seqs=$mns, wants 8 (shipped launch config)"; return 1
  fi
  if [[ $grid != '[1, 2, 3, 4, 5, 6, 7, 8]' ]]; then
    st GATE-WARN 1 "$f: decode grid is $grid, wants the shipped [1..8]"
  fi
  if [[ -z $pool ]]; then
    st GATE-FAIL 1 "$f: no pool line"; return 1
  fi
  if ! grep -q "method='mtp'" "$f"; then
    st GATE-FAIL 1 "$f: speculative method is not mtp: $(grep -m1 speculative "$f")"; return 1
  fi
  local pool_move
  pool_move=$(awk -v p="$pool" -v w="$POOL_WANT" -v b="$POOL_BAND" \
    'BEGIN { m = (p - w) * 100 / w; printf "%.3f %s", m, (m < -b ? "OUT" : "IN") }')
  st POOL-$mode 0 "pool=$pool move_vs_recorded=$(printf '%s' "$pool_move" | cut -d' ' -f1)% band=-$POOL_BAND% verdict=$(printf '%s' "$pool_move" | cut -d' ' -f2) groups=[$groups]"
  [[ ${pool_move##* } == IN ]] || st GATE-WARN 1 "$f: pool moved $(printf '%s' "$pool_move" | cut -d' ' -f1)% (SPEC 5.9 gate)"
  if (( claim_want == 1 )); then
    local cov
    cov=$(coverage "$f")
    st CLAIM-T2 0 "$cov claim=$(grep -m1 claim_counts "$f" | cut -c1-90) draft=$(grep -m1 draft_t2_line "$f" | cut -c1-70)"
    [[ $cov == COVERAGE-OK* ]] || st GATE-FAIL 1 "$f: $cov (SPEC 4.3 step 3 and section 7: a moved count means the arm is not the arm)"
    [[ $cov == COVERAGE-OK* ]] || return 1
  fi
  st GATE-OK 0 "$f: mode=$mode mns=$mns grid=$grid pool=$pool zero_lines=${zl:-0} qenv=[${qenv:-}] err=0"
  return 0
}

DEPLOYING=0
RESTORED=0

# dropin_write: unit env is the only sanctioned way to move these three
# variables, and the dir must be gone before any restore deploy.
dropin_write() {
  mkdir -p "$DROPIN" || return 1
  cat > "$DROPIN/0005-arm0-t2.conf" <<'CONF'
[Service]
Environment=VLLM_QWEN4EXP_DENSE_W8A8=1
Environment=VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=1
Environment=VLLM_QWEN4EXP_DENSE_W8A8_TWIN=1
CONF
  systemctl --user daemon-reload
  st DROPIN-WRITE $? "file=$DROPIN/0005-arm0-t2.conf unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
}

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

# deploy <sha> <expect-tree> <label> <mode>
deploy() {
  local sha=$1 tree=$2 label=$3 mode=$4
  local rc head now_tree dlog t0 dt
  dlog=$OUT/deploy-$label.log
  st DEPLOY-START-$label 0 "sha=$sha log=$dlog serve_sha256=$(sha256sum "$SERVE" | cut -c1-16) dropin=$(ls "$DROPIN" 2>/dev/null | tr '\n' ',' || echo none)"
  t0=$(date +%s)
  "$CLI" deploy "$sha" --timeout 900 >> "$dlog" 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  {
    echo "# deploy markers $label rc=$rc seconds=$dt"
    grep -hE 'SUCCESS:|DEPLOY FAILED:|ROLLED-BACK-OK:|ABORT-NEEDS-HUMAN:|^HEAD |^tree |HEAD is now|^checkout:|promoted:' \
      "$dlog" | tail -12
  } >> "$dlog"
  head=$(git -C "$V/vllm" rev-parse HEAD)
  now_tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')
  st DEPLOY-END-$label $rc "seconds=$dt cap=$BOOT_CAP head=$head want=$sha tree=$now_tree want=$tree $(tail -3 "$dlog" | tr '\n' ' ' | head -c 200)"
  (( dt <= BOOT_CAP )) || st BOOT-TIME-$label 1 "boot took ${dt}s over the ${BOOT_CAP}s gate (SPEC 4.3 abort rule)"
  sleep 20
  boot_check "$OUT/boot-$label.txt" "$mode"
  if [[ -n $tree && ( $head != "$sha" || $now_tree != "$tree" ) ]]; then
    st DEPLOY-PROVENANCE-$label 1 "head/tree mismatch; see $dlog"
    return 1
  fi
  gate "$OUT/boot-$label.txt" "$mode" || return 1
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

# plateau_read <csv> <running-target> <counter 0|1>: the all-decode sample with
# the highest generation rate. cycleC counts dispatched calls and needs the
# counter tree; cycle2 assumes the split's two forwards per cycle.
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
        if (r == want)
          printf "at%d[samples=%d gen/s=%.0f fwd/s=%.1f noop_share=%.3f calls/s=%.1f]", \
            r, dec[r], dgen[r] / dtot[r], dfor[r] / dtot[r], \
            (dfor[r] + dzer[r] > 0 ? dzer[r] / (dfor[r] + dzer[r]) : 0), (dfor[r] + dzer[r]) / dtot[r]
      }
      printf "]"
    }' "$csv"
}

# _watch <label> <conc-target>: the moment the cell reaches steady decode.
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

cadence_note() {
  local label=$1 plat=$2 shape=$3 share cps
  share=$(plat_val noop_share "$plat")
  cps=$(plat_val calls "$plat")
  if [[ -z $share ]]; then
    st CADENCE-$label 0 "noop_share=absent shape=$shape: this tree carries no call counter"
    return 0
  fi
  st CADENCE-$label 0 "noop_share=$share calls_per_s=${cps:-absent} shape=$shape against $NOOP_BASELINE on every shipped C7 counter boot"
}

# bench.py prints 15 table columns: fill conc each ttft ttft95 wall in out win
# sust acc preempt match accwin bg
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

# cell_flags <bench-log> <bootmark-same> <plateau>: the SPEC 4.3 abort rules
# readable from a cell, plus bg and preempts from the bench row.
cell_flags() {
  local clog=$1 bmsame=$2 plat=$3
  local row bg preempt acc out=""
  row=$(grep -E '^\| *[0-9.]+ *\| *[0-9]+ *\|' "$clog" | tail -1 | tr -d '|')
  bg=$(awk '{print $15+0}' <<<"$row")
  preempt=$(awk '{print $12+0}' <<<"$row")
  acc=$(awk '{print $11+0}' <<<"$row")
  [[ ${bg:-x} == 0 ]] || out="$out bg=$bg"
  [[ ${preempt:-x} == 0 ]] || out="$out preempt=$preempt"
  awk -v a="${acc:-0}" 'BEGIN { exit !(a < 4.6) }' && out="$out acc_len=$acc"
  [[ $bmsame == yes ]] || out="$out bootmark=$bmsame"
  [[ -n ${plat// } && $plat != *no-plateau-sample* ]] || out="$out no-plateau"
  printf '%s' "${out:-ok}"
}

# _cell <label> <salt> <mode> <shape> <fills> <conc> <dec> <counter 0|1>
_cell() {
  local label=$1 salt=$2 mode=$3 shape=$4 fills=$5 conc=$6 dec=$7 hasz=$8
  local rc=0 clog jlog csv maxrun nsamp bmsame t0 dt peaku flags
  local r0 w0 g0 p0 u0 e0 c0 i0 s0 z0 r1 w1 g1 p1 u1 e1 c1 ic1 is1 z1
  local dzero diters dgen dprompt dcached dpreempt cps share real cycle plat cms res
  clog=$OUT/$shape-$label-$salt.log
  jlog=$OUT/cell-$label-$salt.json
  csv=$OUT/pool-$label-$salt.csv
  read -r r0 w0 g0 p0 u0 e0 c0 i0 s0 z0 <<< "$(snap)"
  bmsame=$(bootmark)
  st CELL-START-$label-$salt 0 "$bmsame mode=$mode shape=$shape fills=$fills conc=$conc dec=$dec iters0=$i0 zero0=$z0 log=$clog"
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
  flags=$(cell_flags "$clog" "$bmsame" "$plat")
  [[ $flags == ok ]] || st CELL-VOID-$label-$salt 1 "$flags (SPEC 4.3: the row stays in rows.tsv, marked)"
  st CELL-END-$label-$salt $rc "t=${dt}s json=$([[ -s $jlog ]] && echo yes || echo no) maxrun=$maxrun peak_usage=$peaku nsamp=$nsamp bootmark_same=$bmsame dzero=$dzero dforwards=$diters whole_cell_calls_per_s=$cps noop_share=$share real_share=$real cycle_cell=$cycle cycle_ms=${cms:-absent} dgen=$dgen dprompt=$dprompt dcached=$dcached dpreempt=$dpreempt usage1=$u1 flags=$flags plateau[$plat]"
  st TEL-$label-$salt 0 "$(grep -m1 'tel=' "$clog" | tr -s ' ')"
  cadence_note "$label" "$plat" "$shape"
  emit_row "$label" "$salt" "$mode" "$shape" "$clog" \
    "$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' \
        "$dzero" "$diters" "$cps" "$share" "$real" "$cycle" "$maxrun" "$bmsame" \
        "${cms:-absent}" "$(plat_val tok_per_cycle "$plat")" "$(plat_val gen "$plat")" \
        "$(grep -m1 -oE 'pool_tokens=[0-9,]+' "$OUT/boot-$label.txt" 2>/dev/null | cut -d= -f2)" \
        "$flags" "$res" "$plat")"
  return $rc
}

row_plateau() {
  awk -F'\t' -v l="$1" 'NR > 1 && $1 == l { p = $34 } END { printf "%s", p }' "$ROWS"
}

# coverage <boot-file>: SPEC 4.3 step 3 and section 7 coverage, from the
# tier T2 lines of all five enable sites (four target engines plus the draft
# module) that boot_check stored in tier_t2_all. Expected: 147 claimed, 134
# wired, 13 unproduced, of which 12 are the target QSA o_proj and 1 is the draft
# o_proj ("2 of 3").
coverage() {
  local f=$1 pairs
  pairs=$(grep -m1 -oE 'tier_t2_all=.*' "$f" | sed 's/^tier_t2_all=//')
  [[ -n $pairs ]] || { printf 'COVERAGE-NOLINES'; return; }
  printf '%s' "$pairs" | tr ',' '\n' | awk -F: '{ w += $1; c += $2; n++ }
    END { if (n == 0) { print "COVERAGE-NOLINES"; exit }
      up = c - w
      if (c != 147 || w != 134 || up != 13) { printf "COVERAGE-BAD sites=%d wired=%d claimed=%d unproduced=%d (want 134 of 147, 13 unproduced)", n, w, c, up; exit }
      printf "COVERAGE-OK sites=%d wired=%d claimed=%d unproduced=%d", n, w, c, up }'
}

# census <label> <counter 0|1>: AC5 read at engine level with CUPTI off, so it
# prices launches by their effect instead of counting them. The counter gives
# the no-op share (the cadence test against 0.500) and calls/s. A launch added
# behind every call shows up as calls/s falling at matched tok/cycle; calls/s
# rising at matched tok/cycle is the prize, not a census miss. AC1 (zero added
# launches by construction) is pinned by the CPU launch-budget test in
# e59cf85029 and by the arm 0 twin costs, not here.
census() {
  local label=$1 hasz=$2
  local plat share cps fwd tpc base_cps base_tpc dtps verdict
  if (( hasz == 0 )); then
    st CENSUS-$label 0 "absent: this tree carries no call counter"
    return 0
  fi
  plat=$(row_plateau "$label")
  share=$(plat_val noop_share "$plat")
  cps=$(plat_val calls "$plat")
  fwd=$(plat_val fwd "$plat")
  tpc=$(plat_val tok_per_cycle "$plat")
  base_cps=$(anchor_median calls_per_s n7)
  base_tpc=$(anchor_median tok_per_cycle n7)
  if [[ -z $share || -z $cps ]]; then
    st CENSUS-$label 1 "no counter plateau read for $label"
    return 1
  fi
  verdict=$(awk -v s="$share" -v b="$NOOP_BASELINE" -v c="$cps" -v cb="$base_cps" \
    -v t="${tpc:-0}" -v tb="${base_tpc:-0}" 'BEGIN {
      ds = (s - b) * 100
      if (ds < -2.0 || ds > 2.0) { printf "CENSUS-FAIL noop_share=%s moved %+0.2f%% against the %0.3f baseline: the cadence moved", s, ds, b; exit }
      dc = -999; if (cb + 0 > 0) dc = (c - cb) * 100 / cb
      dt = -999; if (tb + 0 > 0) dt = (t - tb) * 100 / tb
      if (dt == -999 || (dt > -5 && dt < 5)) {
        if (dc < -6) { printf "CENSUS-FAIL calls_per_s=%s is %+.2f%% against the anchor median at matched tok/cycle=%s: added launches per call", c, dc, t; exit }
      }
      if (dt != -999 && (dt <= -5 || dt >= 5)) { printf "CENSUS-WARN tok_per_cycle=%s is %+.2f%% against the anchor median (content mismatch: read the row as a count) calls_per_s=%s (%+.2f%% vs anchor)", t, dt, c, dc; exit }
      printf "CENSUS-OK noop_share=%s (%+0.2f%% vs %0.3f) calls_per_s=%s (%+.2f%% vs anchor median) tok_per_cycle=%s (%+.2f%% vs anchor)", s, ds, b, c, dc, t, dt
    }')
  st AC5-$label "$([[ $verdict == CENSUS-FAIL* ]] && echo 1 || echo 0)" "$verdict fwd_per_s=$fwd plateau[$plat]"
  [[ $verdict != CENSUS-FAIL* ]]
}

# anchor_median <column-name> <shape>: median over the B1..B6 rows already in
# rows.tsv, so the arm 0 census compares against this session's own cloud. The
# cadence columns come out of the plateau string, because the whole-cell column
# of the same name is dominated by the fill phase.
anchor_median() {
  local key=$1 shape=$2 col
  case $key in
    calls_per_s) key=calls ;;
    noop_share) key=noop_share ;;
    cycle_ms) key=cycleC ;;
    tok_per_cycle) key=tok_per_cycle ;;
  esac
  awk -F'\t' -v k="$key" -v sh="$shape" '
    function pval(s, key2,  m) {
      if (match(s, key2 "=[0-9.]+")) return substr(s, RSTART + length(key2) + 1, RLENGTH - length(key2) - 1) + 0
      return ""
    }
    NR > 1 && $1 ~ /^B[1-6]$/ && $4 == sh && $32 == "ok" {
      v = pval($34, k)
      if (v != "") a[++n] = v
    }
    END {
      if (n == 0) { print "NaN"; exit }
      for (i = 2; i <= n; i++) { t = a[i]; for (j = i - 1; j >= 1 && a[j] > t; j--) a[j+1] = a[j]; a[j+1] = t }
      if (n % 2) printf "%.4f", a[(n+1)/2]; else printf "%.4f", (a[n/2] + a[n/2+1]) / 2
    }' "$ROWS" 2>/dev/null
}

# kill_switch: SPEC 6.4 last paragraph. The control cloud is the spread of the
# six same-salt counter boots on plateau cycle ms, restricted to the draws
# whose tok/cycle sits within TOK_CYCLE_MATCH_PCT of the cloud median (SPEC
# 3.2 rule 1: an unmatched draw is content, not cadence, and reads as a count).
kill_switch() {
  local out
  out=$(awk -F'\t' -v keep="$TOK_CYCLE_MATCH_PCT" -v gate="$KILL_SWITCH_PCT" '
    function median(a, n,  i, j, t, v, k) {
      k = 0; for (i = 1; i <= n; i++) v[++k] = a[i]
      for (i = 2; i <= k; i++) { t = v[i]; for (j = i - 1; j >= 1 && v[j] > t; j--) v[j+1] = v[j]; v[j+1] = t }
      return (k % 2) ? v[(k+1)/2] : (v[k/2] + v[k/2+1]) / 2
    }
    NR > 1 && $1 ~ /^B[1-6]$/ && $4 == "n7" && $28 + 0 > 0 && $29 + 0 > 0 {
      n++; cyc[n] = $28 + 0; tpc[n] = $29 + 0
    }
    END {
      if (n < 2) { print "MISSING"; exit }
      tm = median(tpc, n)
      m = 0
      for (i = 1; i <= n; i++) if (tm > 0 && (tpc[i] - tm) * 100 / tm > -keep && (tpc[i] - tm) * 100 / tm < keep) cm[++m] = cyc[i]
      if (m < 2) { printf "NO-MATCHED-CLASS n=%d tok_per_cycle_median=%.1f keep=+-%d%%: every draw is content-mismatched\n", n, tm, keep; exit }
      lo = cm[1]; hi = cm[1]; med = median(cm, m)
      for (i = 1; i <= m; i++) { if (cm[i] < lo) lo = cm[i]; if (cm[i] > hi) hi = cm[i] }
      spread = (hi - lo) * 100 / med
      printf "n_all=%d n_matched=%d tok_cycle_median=%.1f cycle_ms[median=%.2f lo=%.2f hi=%.2f] spread=%.2f%% gate=%.1f%% verdict=%s",
        n, m, tm, med, lo, hi, spread, gate, (spread <= gate ? "PASS" : "STOP-NOTICE")
    }' "$ROWS" 2>/dev/null)
  if [[ -z $out || $out == MISSING ]]; then
    st KILL-SWITCH 1 "no B1..B6 n7 rows in $ROWS; the cloud cannot be measured"
    return 1
  fi
  st KILL-SWITCH "$([[ $out == *PASS* ]] && echo 0 || echo 1)" "$out"
  [[ $out == *PASS* ]]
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

microbench() {
  local label=$1 kind=${2:-full} gpu log rc t0 dt extra="" rounds=11 replays=20 mlist="$M_CLASSES"
  if [[ $kind == smoke ]]; then
    extra=--smoke
    rounds=3
    replays=5
    mlist="5,9728"
  fi
  gpu=$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader,nounits \
    | sort -t, -k2 -nr | head -1 | cut -d, -f1 | tr -d ' ')
  log=$OUT/microbench-$label.log
  idle_gate pre-micro-$label || { st MICROBENCH-$label 1 "endpoint not idle; kernel pricing would read contention"; return 1; }
  st MICROBENCH-START-$label 0 "card=$gpu kind=$kind script=$MICRO rounds=$rounds replays=$replays m=$mlist cap=${MICRO_CAP}s"
  t0=$(date +%s)
  CUDA_VISIBLE_DEVICES="${gpu:-0}" timeout -k 60 "$MICRO_CAP" "$PY" "$MICRO" \
    --out "$OUT" --rounds "$rounds" --replays "$replays" --m-classes "$mlist" \
    --label "$label" $extra > "$log" 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  st MICROBENCH-END-$label $rc "seconds=$dt log=$log json=$(ls -1t "$OUT"/$label-*.json 2>/dev/null | head -1) $(grep -m1 '^#' "$log")"
  idle_gate post-micro-$label 60 || st GATE-WARN 1 "endpoint not idle after the $label microbench"
  return $rc
}

restore() {
  local rc=0 head lg
  head=$(git -C "$V/vllm" rev-parse HEAD)
  lg=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null)
  dropin_remove
  if [[ $head == "$PROD_SHA" && $lg == "$PROD_SHA" && ! -d $DROPIN \
        && $(curl -s -m 8 -o /dev/null -w '%{http_code}' "$BASE/health") == 200 ]]; then
    boot_check "$OUT/boot-restore.txt" prod
    gate "$OUT/boot-restore.txt" prod || rc=1
    RESTORED=1
    st RESTORE-SKIP $rc "already on shipped and last_good agrees; verified without a redundant boot"
    return $rc
  fi
  DEPLOYING=1
  deploy "$PROD_SHA" "$PROD_TREE" restore prod || rc=1
  DEPLOYING=0
  RESTORED=1
  lg=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null)
  [[ $lg == "$PROD_SHA" ]] || st LAST-GOOD-TRAP 1 "last_good=$lg is not shipped: never use rollback to return here, deploy $PROD_SHA by sha (OPS-AGENT promotion trap)"
  st RESTORE-DONE $rc "head=$(git -C "$V/vllm" rev-parse HEAD) last_good=$lg want=$PROD_SHA"
  return $rc
}

ARM1_DEPLOYED=0
on_exit() {
  local rc=$?
  (( SAMPLER_PID != 0 )) && kill "$SAMPLER_PID" 2>/dev/null
  (( CELL_PID != 0 )) && kill "$CELL_PID" 2>/dev/null
  st EXIT $rc "session-A left off here; see $STATUS"
  if (( RESTORED == 0 )); then
    dropin_remove
    if (( DEPLOYING == 1 )); then
      st TRAP-PARTIAL 1 "deploy in flight: its own health poll and rollback own the service"
    elif [[ $(git -C "$V/vllm" rev-parse HEAD) != "$PROD_SHA" ]] || [[ $(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null) != "$PROD_SHA" ]]; then
      st TRAP-RESTORE 0 "exited before the restore phase; restoring shipped now"
      deploy "$PROD_SHA" "$PROD_TREE" trap-restore prod
      st TRAP-LAST-GOOD "$([[ $(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null) == "$PROD_SHA" ]] && echo 0 || echo 1)" "last_good=$(cat "$V/state/last_good" 2>/dev/null)"
    else
      st TRAP-NOTHING 0 "the tree and last_good are already shipped; nothing to undo"
    fi
  fi
}

rows_header() {
  printf 'label\tsalt\tmode\tshape\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tdzero\tdforwards\tcalls_per_s\tnoop_share\treal_share\tcycle_cell\tmaxrun\tbmsame\tcycle_ms\ttok_per_cycle\tgen_per_s\tpool_tokens\tflags\tresidency\tplateau\n'
}

if [[ ${1:-} == --cellstub ]]; then
  OUT=$(mktemp -d); STATUS=$OUT/STATUS.log; ROWS=$OUT/rows.tsv
  SERVE=$OUT/serve-4x-1m.sh
  printf 'vllm serve --max-num-seqs 8\n' > "$SERVE"
  rows_header > "$ROWS"
  echo 0 > "$OUT/snapn"
  snap() {
    local n
    n=$(cat "$OUT/snapn"); n=$(( n + 1 )); echo "$n" > "$OUT/snapn"
    echo "7 0 $(( 800000 + n * 3760 )) 4640000 0.8900 0 $(( n * 10 )) $(( 900 + n * 232 )) $(( 4000 + n * 7500 )) $(( 300 + n * 232 ))"
  }
  bootmark() { echo "mainpid=1 boot=stub"; }
  counter_metric_lines() { echo 4; }
  foreign_env_lines() { echo 0; }
  idle_gate() { st GATE-"$1" 0 "stub"; return 0; }
  _watch() { st TRIGGER-"$1" 0 "stub want=$2"; return 0; }
  timeout() {
    sleep 6
    printf '| 67 | 7 | 660,223 | 264.0 | 312.0 | 350.0 | 13,208 | 82 | 59.7 | 819 | 4.92 | 0 | 97 | 4.95 | 0 |\n'
    printf 'tel= stub in=13208 out=82\n'
  }
  st STUB 0 "out=$OUT: cell + plateau + flags + coverage + census + kill_switch, no endpoint"
  _cell B1 1 counter n7 "$N7_FILLS" "$N7_CONC" "$DEC" 1
  cloud() {
    rows_header > "$ROWS"
    local i cyc tpc
    for i in 1 2 3 4 5 6; do
      cyc=$(awk -v i="$i" -v w="$1" 'BEGIN{printf "%.2f", 42.4 + w * i}')
      tpc=$(awk -v i="$i" -v w="$2" 'BEGIN{printf "%.1f", 32.4 + w * i}')
      printf 'B%s\t167401\tcounter\tn7\t67\t7\t660,223\t264\t312\t350\t13,208\t82\t59.7\t819\t4.92\t0\t97\t4.95\t0\t1670\t1780\t93.1\t0.500\t0.500\t42.98\t7\tyes\t%s\t%s\t760.0\t5,340,298\tok\thist[7:70]\tgen=760 fwd=46.5 noop=46.5 calls=93.1 noop_share=0.500 real_share=0.500 cycleC=%s cycle2=42.98 tok_per_cycle=%s\n' \
        "$i" "$cyc" "$tpc" "$cyc" "$tpc" >> "$ROWS"
    done
  }
  echo "--- kill switch: a tight cloud passes ---"
  cloud 0.1 0
  kill_switch && echo "OK: a 1.2% cloud passes the 4% kill switch" || echo "BUG: a tight cloud was stopped"
  echo "--- kill switch: same content, wide cycle cloud ---"
  cloud 1.6 0
  kill_switch || echo "OK: a 17% cloud at one tok/cycle trips the kill switch"
  echo "--- kill switch: one content-mismatched draw leaves the class ---"
  cloud 0.1 0
  sed -i '2s/\t32\.4\t/\t38.9\t/; 2s/cycleC=42\.50/cycleC=61.00/; 2s/tok_per_cycle=32\.4/tok_per_cycle=38.9/' "$ROWS"
  kill_switch && echo "OK: the 38.9-token draw is dropped and the tight class passes"
  echo "--- kill switch: no matched class ---"
  cloud 1.6 8
  kill_switch || echo "OK: tok/cycle values 8 apart leave no class and stop the run"
  echo "--- census: anchor cloud is calls/s=93.1 noop_share=0.500 tok/cycle=32.4 ---"
  anchor_rows() {
    rows_header > "$ROWS"
    local i
    for i in 1 2 3 4 5 6; do
      printf 'B%s\t167401\tcounter\tn7\t67\t7\t660,223\t264\t312\t350\t13,208\t82\t59.7\t819\t4.92\t0\t97\t4.95\t0\t1670\t1780\t93.1\t0.500\t0.500\t42.98\t7\tyes\t42.98\t32.4\t760.0\t5,340,298\tok\thist[7:70]\tgen=760.0 fwd=46.5 noop=46.5 calls=93.1 noop_share=0.500 real_share=0.500 cycleC=42.98 cycle2=42.98 tok_per_cycle=32.4\n' "$i" >> "$ROWS"
    done
  }
  mk_a2_row() {
    printf 'A2\t167403\tarm1-t2\tn7\t67\t7\t660,223\t264\t312\t350\t13,208\t82\t59.7\t819\t4.92\t0\t97\t4.95\t0\t1670\t1780\t%s\t%s\t0.500\t42.98\t7\tyes\t%s\t%s\t760.0\t5,340,298\tok\thist[7:70]\tgen=760.0 fwd=%s noop=%s calls=%s noop_share=%s real_share=0.500 cycleC=%s tok_per_cycle=%s\n' \
      "$3" "$1" "$4" "$2" "$5" "$6" "$3" "$1" "$4" "$2"
  }
  anchor_rows; mk_a2_row 0.500 32.4 93.0 43.02 46.5 46.5 >> "$ROWS"
  census A2 1 && echo "OK: a 0.500 share and a matched call rate pass AC5"
  anchor_rows; mk_a2_row 0.600 32.4 100.0 40.00 40.0 60.0 >> "$ROWS"
  census A2 1 || echo "OK: a no-op share that moved 20% fails the cadence test"
  anchor_rows; mk_a2_row 0.501 32.2 80.0 50.00 40.0 40.0 >> "$ROWS"
  census A2 1 || echo "OK: matched content with a 14% slower call rate fails AC5 (added launches)"
  anchor_rows; mk_a2_row 0.501 28.0 99.0 41.41 49.5 49.5 >> "$ROWS"
  census A2 1 && echo "OK: a content-mismatched census warns instead of failing"
  echo "--- the env reader maps the values the launcher pins ---"
  printf 'VLLM_QWEN4EXP_DENSE_W8A8=0\0VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=1\0VLLM_QWEN4EXP_PP_INT8_HOP=1\0VLLM_QWEN4EXP_DRAFT_W8A8=0\0' > "$OUT/env-off"
  printf 'VLLM_QWEN4EXP_DENSE_W8A8=1\0VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=1\0VLLM_QWEN4EXP_DENSE_W8A8_TWIN=1\0' > "$OUT/env-t2"
  q_off=$(QUANT_ENV_SRC=$OUT/env-off quant_env_state)
  q_t2=$(QUANT_ENV_SRC=$OUT/env-t2 quant_env_state)
  [[ $(env_on "$q_off" arm) == 0 && $(env_on "$q_off" twin) == 0 && $(env_value "$q_off" min_m) == 1 ]] \
    && echo "OK: the shipped env [$q_off] reads arm=0 twin=0 min_m=1" \
    || echo "BUG: the shipped env [$q_off] mis-maps"
  [[ $(env_on "$q_t2" arm) == 1 && $(env_on "$q_t2" twin) == 1 && $(env_value "$q_t2" min_m) == 1 ]] \
    && echo "OK: the drop-in env [$q_t2] reads arm=1 twin=1 min_m=1" \
    || echo "BUG: the T2 env [$q_t2] mis-maps"
  [[ -z $(QUANT_ENV_SRC=/dev/null quant_env_state) ]] \
    && echo "OK: an environ without the three variables maps to no flags" \
    || echo "BUG: a foreign environ leaked a flag"
  echo "--- boot gates ---"
  printf 'pool_tokens=5,340,298\nmax_num_seqs_line=\x27max_num_seqs\x27: 8\ndecode_grid_line=decode_cudagraph_capture_request_sizes\x27: [1, 2, 3, 4, 5, 6, 7, 8]\ngroup_sizes=kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)\nzero_token_metric_lines=0\nquant_env_state=arm=0 min_m=1\nquant_arm_on=0\nquant_twin_on=0\nquant_min_m=1\nforeign_env_lines=0\nprofile_route_lines=0\nerror_lines=0\ntraceback_lines=0\nclaim_line_lines=0\nspeculative_config=SpeculativeConfig(method=\x27mtp\x27\n' > "$OUT/boot-prod.txt"
  sed 's/zero_token_metric_lines=0/zero_token_metric_lines=4/' "$OUT/boot-prod.txt" > "$OUT/boot-counter.txt"
  sed 's/zero_token_metric_lines=0/zero_token_metric_lines=4/; s/quant_env_state=arm=0 min_m=1/quant_env_state=arm=1 min_m=1 twin=1/; s/quant_arm_on=0/quant_arm_on=1/; s/quant_twin_on=0/quant_twin_on=1/; s/claim_line_lines=0/claim_line_lines=5/' "$OUT/boot-prod.txt" > "$OUT/boot-t2.txt"
  cat >> "$OUT/boot-t2.txt" <<'T2'
tier_t2_all=36:39,33:36,33:36,30:33,2:3
Dense W8A8 int8 tier T2: producer-emitted twins wired for 36 of 39 claimed linears; 3 claimed linears keep bf16
T2
  sed 's/tier_t2_all=36:39,33:36,33:36,30:33,2:3/tier_t2_all=0:33,0:36,0:36,0:39,0:3/' "$OUT/boot-t2.txt" > "$OUT/boot-t2-nowiring.txt"
  gate "$OUT/boot-t2-nowiring.txt" arm1-t2 || echo "OK: the box read of arm 1 (0 wired of 147) is rejected"
  gate "$OUT/boot-prod.txt" prod && echo "OK: shipped boot accepted" || echo "BUG: shipped boot rejected"
  gate "$OUT/boot-counter.txt" counter && echo "OK: counter boot accepted" || echo "BUG: counter boot rejected"
  gate "$OUT/boot-t2.txt" arm1-t2 && echo "OK: T2 boot accepted (134 wired of 147 claimed, 13 unproduced)" || echo "BUG: T2 boot rejected"
  grep -v 'tier_t2_all' "$OUT/boot-t2.txt" | sed 's/wired for 30 of 33/wired for 33 of 33/' > "$OUT/boot-t2-badcov.txt"
  gate "$OUT/boot-t2-badcov.txt" arm1-t2 || echo "OK: moved coverage counts are rejected (SPEC 4.3 step 3)"
  sed 's/quant_arm_on=1/quant_arm_on=0/; s/quant_twin_on=1/quant_twin_on=0/' "$OUT/boot-t2.txt" > "$OUT/boot-t2-noenv.txt"
  gate "$OUT/boot-t2-noenv.txt" arm1-t2 || echo "OK: a T2 boot whose drop-in did not land is rejected"
  sed 's/zero_token_metric_lines=4/zero_token_metric_lines=0/' "$OUT/boot-counter.txt" > "$OUT/boot-counter-nozero.txt"
  gate "$OUT/boot-counter-nozero.txt" counter || echo "OK: a counter tree without the metric is rejected"
  sed 's/pool_tokens=5,340,298/pool_tokens=5,200,000/' "$OUT/boot-counter.txt" > "$OUT/boot-pool.txt"
  gate "$OUT/boot-pool.txt" counter | grep -q GATE-WARN && echo "OK: a 2.6% pool move warns (SPEC 5.9)"
  sed 's/claim_line_lines=0/claim_line_lines=1/' "$OUT/boot-counter.txt" > "$OUT/boot-claim.txt"
  gate "$OUT/boot-claim.txt" counter || echo "OK: a claim line on a control boot is rejected"
  sed 's/quant_arm_on=0/quant_arm_on=1/' "$OUT/boot-counter.txt" > "$OUT/boot-envleak.txt"
  gate "$OUT/boot-envleak.txt" counter || echo "OK: one int8 env line on a control boot is rejected"
  sed 's/profile_route_lines=0/profile_route_lines=1/' "$OUT/boot-counter.txt" > "$OUT/boot-prof.txt"
  gate "$OUT/boot-prof.txt" counter || echo "OK: a CUPTI route on a timing boot is rejected"
  echo "--- cell flags ---"
  printf '| 67 | 7 | 660,223 | 264.0 | 312.0 | 350.0 | 13,208 | 82 | 59.7 | 819 | 4.92 | 0 | 97 | 4.95 | 0 |\n' > "$OUT/clean.log"
  printf '| 67 | 7 | 660,223 | 264.0 | 312.0 | 350.0 | 13,208 | 82 | 59.7 | 819 | 4.92 | 0 | 97 | 4.95 | 3 |\n' > "$OUT/dirty.log"
  printf '| 67 | 7 | 660,223 | 264.0 | 312.0 | 350.0 | 13,208 | 82 | 59.7 | 819 | 4.41 | 0 | 97 | 4.95 | 0 |\n' > "$OUT/lowacc.log"
  echo "clean=$(cell_flags "$OUT/clean.log" yes 'cycleC=42.98 tok_per_cycle=32.4')"
  echo "dirty=$(cell_flags "$OUT/dirty.log" yes 'cycleC=42.98 tok_per_cycle=32.4')"
  echo "lowacc=$(cell_flags "$OUT/lowacc.log" yes 'cycleC=42.98 tok_per_cycle=32.4')"
  echo "restart=$(cell_flags "$OUT/clean.log" NO-RESTARTED 'cycleC=42.98 tok_per_cycle=32.4')"
  echo "noPlateau=$(cell_flags "$OUT/clean.log" yes 'no-plateau-sample')"
  echo "--- analyzer reads the stub rows and a stub arm0 json ---"
  cat > "$OUT/arm0-t2-stub.json" <<'JSON'
{"gemms": [
{"site": "in_proj_qkvz", "wired_t2": true, "m": 5, "r_t2": 1.41, "r_t0": 1.12, "input_contiguous": true, "bf16_us": {"us_median": 54.0}, "t2_int8_us": {"us_median": 38.3}, "t0_quant_plus_gemm_us": {"us_median": 68.0}, "quant_pass_us": {"us_median": 21.0}, "quant_share_of_t0_pct": 30.9, "bf16_weight_stream_gbps": 780, "int8_weight_stream_gbps": 1100, "bf16_tflops": 6.3, "int8_tflops": 7.5},
{"site": "out_proj", "wired_t2": true, "m": 5, "r_t2": 1.22, "r_t0": 0.98, "input_contiguous": true, "bf16_us": {"us_median": 22.0}, "t2_int8_us": {"us_median": 18.0}, "t0_quant_plus_gemm_us": {"us_median": 30.0}, "quant_pass_us": {"us_median": 12.0}, "quant_share_of_t0_pct": 40.0, "bf16_weight_stream_gbps": 1750, "int8_weight_stream_gbps": 2140, "bf16_tflops": 6.3, "int8_tflops": 7.5},
{"site": "gate_up_proj", "wired_t2": true, "m": 5, "r_t2": 1.05, "r_t0": 0.72, "input_contiguous": true, "bf16_us": {"us_median": 6.0}, "t2_int8_us": {"us_median": 5.7}, "t0_quant_plus_gemm_us": {"us_median": 8.3}, "quant_pass_us": {"us_median": 2.3}, "quant_share_of_t0_pct": 27.7, "bf16_weight_stream_gbps": 1100, "int8_weight_stream_gbps": 1150, "bf16_tflops": 6.3, "int8_tflops": 7.5},
{"site": "o_proj", "wired_t2": false, "m": 5, "r_t2": 1.18, "r_t0": 0.95, "input_contiguous": true, "bf16_us": {"us_median": 21.0}, "t2_int8_us": {"us_median": 17.8}, "t0_quant_plus_gemm_us": {"us_median": 29.0}, "quant_pass_us": {"us_median": 11.5}, "quant_share_of_t0_pct": 39.7, "bf16_weight_stream_gbps": 1730, "int8_weight_stream_gbps": 2040, "bf16_tflops": 6.3, "int8_tflops": 7.5},
{"site": "in_proj_qkvz", "wired_t2": true, "m": 9728, "r_t2": 1.52, "r_t0": 1.44, "input_contiguous": true, "bf16_us": {"us_median": 1500.0}, "t2_int8_us": {"us_median": 987.0}, "t0_quant_plus_gemm_us": {"us_median": 1040.0}, "quant_pass_us": {"us_median": 55.0}, "quant_share_of_t0_pct": 5.3, "bf16_weight_stream_gbps": 1500, "int8_weight_stream_gbps": 2280, "bf16_tflops": 6.3, "int8_tflops": 7.5}],
 "hc_gate_mix": [
{"m": 5, "plain_us": {"us_median": 4.2}, "emit_int8_us": {"us_median": 4.9}, "standalone_quant_us": {"us_median": 3.1}, "delta_emit_vs_plain_us": 0.7, "out_contiguous": true, "twin_contiguous": true},
{"m": 9728, "plain_us": {"us_median": 120.0}, "emit_int8_us": {"us_median": 126.0}, "standalone_quant_us": {"us_median": 44.0}, "delta_emit_vs_plain_us": 6.0, "out_contiguous": true, "twin_contiguous": true}],
 "gated_norm": [
{"m": 5, "rmsnormgated_us": {"us_median": 3.4}, "rmsnormgated_plus_quant_us": {"us_median": 6.2}, "twin_us": {"us_median": 4.6}, "delta_twin_vs_norm_us": 1.2, "delta_twin_vs_norm_plus_quant_us": -1.6, "twin_beats_the_pair_it_replaces": true},
{"m": 9728, "rmsnormgated_us": {"us_median": 62.0}, "rmsnormgated_plus_quant_us": {"us_median": 104.0}, "twin_us": {"us_median": 78.0}, "delta_twin_vs_norm_us": 16.0, "delta_twin_vs_norm_plus_quant_us": -26.0, "twin_beats_the_pair_it_replaces": true}]}
JSON
  APY=${ANALYZE_PY:-$(command -v python3 || echo "$PY")}
  if [[ -f $RUNDIR/0005-session-A-analyze.py && -x $APY ]]; then
    "$APY" "$RUNDIR/0005-session-A-analyze.py" "$OUT" --arm0 "$OUT/arm0-t2-stub.json" \
      --out "$OUT/sigma.json" > "$OUT/analyzer-stub.txt" 2>&1 \
      && echo "OK: analyzer wrote sigma.json kill=$(grep -m1 -oE '\"verdict\": \"[A-Z-]+' "$OUT/sigma.json" | sed 's/.*: \"//') nogo=$(grep -m1 -oE '\"triggered\": (true|false)' "$OUT/sigma.json" | sed 's/.*: //')" \
      || { echo "BUG: the analyzer rejected the stub data"; cat "$OUT/analyzer-stub.txt"; }
    grep -E 'predicted_dw_pct_at_C7|r_measured_wired_decode|beats controls needs|kill switch:' \
      "$OUT/analyzer-stub.txt" | head -6
  else
    echo "SKIP: analyzer self-test needs $RUNDIR/0005-session-A-analyze.py and a python3"
  fi
  echo "--- STATUS lines ---"
  grep -E 'CELL-END|CADENCE|GATE-|POOL-|AC5-|KILL-|ROW-|CENSUS' "$STATUS" | tail -26
  rm -rf "$OUT"; exit 0
fi

if [[ ${1:-} == --selftest ]]; then
  st SELFTEST 0 "$(bootmark) zero_lines=$(counter_metric_lines) quant_env=[$(quant_env_state)] foreign_env=$(foreign_env_lines) serve_sha256=$(sha256sum "$SERVE" | cut -c1-16) micro=$( [[ -f $MICRO ]] && echo present || echo MISSING )"
  boot_check "$OUT/selftest-boot.txt" "$( [[ $(counter_metric_lines) -ge 1 ]] && echo counter || echo prod )"
  cat "$OUT/selftest-boot.txt"
  idle_gate selftest 30 && echo "idle: yes" || echo "idle: NO"
  pool_watch start "$OUT/selftest-pool.csv" $$
  sleep 12
  pool_watch stop
  echo "residency: $(residency "$OUT/selftest-pool.csv" 7)"
  echo "plateau: $(plateau_read "$OUT/selftest-pool.csv" 7 "$(counter_metric_lines)")"
  echo "anchor medians with no rows yet: calls_per_s=$(anchor_median calls_per_s n7) cycle_ms=$(anchor_median cycle_ms n7)"
  exit 0
fi

trap on_exit EXIT
trap 'exit 143' INT TERM

BOOTS=B1,B2,B3,B4,B5,B6,B7,A1,A2
if [[ ${1:-} == --boots ]]; then BOOTS=${2:-}; fi
want() { [[ ",$BOOTS," == *",$1,"* ]]; }
st BOOT-LIST 0 "boots=$BOOTS"

st START 0 "host=$(hostname) out=$OUT prod=$PROD_SHA counter=$CT_SHA arm1=$A1_SHA dec=$DEC salt_c7=$SALT_C7 salt_c1=$SALT_C1 timing_claim=per-SPEC-3.2-cloud judged=plateau_cycle_ms_at_matched_tok_per_cycle cupti=off"
[[ -f $ROWS ]] && mv "$ROWS" "$ROWS.$(date -u +%Y%m%dT%H%M%SZ)"
rows_header > "$ROWS"
if ! want B1; then
  PREV_ROWS=$(ls -1t "$ROWS".2* 2>/dev/null | head -1)
  if [[ -n ${PREV_ROWS:-} ]] && grep -qE '^B1[[:space:]]' "$PREV_ROWS"; then
    grep -E '^B[1-6]([[:space:]]|-c1[[:space:]])' "$PREV_ROWS" >> "$ROWS"
    st SEED-CLOUD 0 "carried the R005-A rows from $PREV_ROWS so this fire has the anchor cloud"
  else
    st SEED-CLOUD 1 "no earlier R005-A rows on disk: the census has no cloud to compare against"
  fi
fi

st RUNCARD 0 "SPEC 3.1 R005-A: 6 boots of the counter tip at the shipped launch config, one n7 C7 draw each at salt $SALT_C7, cold C1 at salt $SALT_C1 on B1,B3,B5, plus B7 shipped for cross-tree sanity. Salt reuse on every boot is the design, per SPEC 3.1: fixed content cancels the draw and leaves the machine. The across-boot prefix-cache trap does not apply here because every fire is a fresh boot with a cold pool. Kill switch (SPEC 6.4): the spread of the 6 counter boots on plateau cycle ms at matched tok/cycle must be <= ${KILL_SWITCH_PCT}%, else the campaign has no test at any arm count and stops."

cat "$V/state/last_good" > "$OUT/pre.txt" 2>&1
{
  echo "# preflight $(now)"
  systemctl --user is-active qwen38-fn.service
  git -C "$V/vllm" rev-parse HEAD 'HEAD^{tree}'
  ls -d "$DROPIN" 2>/dev/null && echo "PREFLIGHT: drop-in dir already present"
  echo "launcher_tail=$(tail -1 "$LAUNCH")"
  echo "serve_sha256=$(sha256sum "$SERVE" | cut -c1-16)"
  grep -nE -- '--max-num-seqs|--max-num-batched-tokens' "$SERVE" "$LAUNCH"
  echo "$(bootmark)"
  fmt "$(snap)"
} >> "$OUT/pre.txt" 2>&1
HEAD_SHA=$(git -C "$V/vllm" rev-parse HEAD)
HC=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$BASE/health")
st PREFLIGHT 0 "unit=$(systemctl --user is-active qwen38-fn.service) health=$HC head=$HEAD_SHA tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}') last_good=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null) prod=$PROD_SHA"
if [[ $HC != 200 ]]; then
  st PREFLIGHT-ABORT 1 "health=$HC; the box must be up before this session"
  exit 1
fi
if [[ $HEAD_SHA != "$PROD_SHA" ]] || [[ -d $DROPIN ]]; then
  st PREFLIGHT-RESTORE 0 "head=$HEAD_SHA is not shipped or a drop-in is present; restoring first"
  deploy "$PROD_SHA" "$PROD_TREE" preflight-restore prod || { st PREFLIGHT-ABORT 1 "could not get back to shipped before starting"; exit 1; }
fi
if grep -qE -- 'VLLM_PP_PHASE_ALIGN|VLLM_MOE_UNION_PROBE|--max-num-seqs 12|48, 55, 56' "$LAUNCH" "$SERVE"; then
  st PREFLIGHT-ABORT 1 "a leftover experiment flag or the arm-B launcher config sits in $LAUNCH or $SERVE; this session needs the shipped launch config"
  exit 1
fi
[[ -f $MICRO ]] || st PREFLIGHT-WARN 1 "the arm 0 harness is not at $MICRO; the ARM0 microbench will fail"
idle_gate preflight || { st PREFLIGHT-ABORT 1 "endpoint not idle at preflight: another tenant"; exit 1; }

verify_ref() {
  local ref=$1 sha=$2 tree=$3 got_head got_tree
  got_head=$(git -C "$V/vllm" rev-parse -q --verify "$ref^{commit}" 2>/dev/null)
  got_tree=$(git -C "$V/vllm" rev-parse -q --verify "$ref^{tree}" 2>/dev/null)
  st REF-$ref "$([[ $got_head == $sha && $got_tree == $tree ]] && echo 0 || echo 1)" \
    "head=$got_head want=$sha tree=$got_tree want=$tree"
  [[ $got_head == $sha && $got_tree == $tree ]]
}

st REF-shipped "$([[ $(git -C "$V/vllm" rev-parse -q --verify "$PROD_SHA^{tree}") == "$PROD_TREE" ]] && echo 0 || echo 1)" \
  "sha=$PROD_SHA tree=$(git -C "$V/vllm" rev-parse -q --verify "$PROD_SHA^{tree}") want=$PROD_TREE"
verify_ref "$CT_SHA" "$CT_SHA" "$CT_TREE" || {
  st FETCH-COUNTER 0 "counter tip absent; fetching /tmp/0005-unsplit-lab.bundle"
  fetch_bundle /tmp/0005-unsplit-lab.bundle "$CT_SHA" "$CT_TREE" unsplit-lab || exit 1
}
verify_ref "$A1_SHA" "$A1_SHA" "$A1_TREE" || {
  fetch_bundle "$BUNDLE" "$A1_SHA" "$A1_TREE" arm1-lab || exit 1
}
verify_ref arm1-lab "$A1_SHA" "$A1_TREE" || exit 1

boot_counter() {
  local label=$1 do_c1=$2 salt=$3
  st BOOT-START-$label 0 "sha=$CT_SHA tree=$CT_TREE mode=counter tree-only no-drop-in"
  DEPLOYING=1
  if ! deploy "$CT_SHA" "$CT_TREE" "$label" counter; then
    DEPLOYING=0
    st BOOT-DEPLOY-FAILED-$label 1 "see $OUT/deploy-$label.log and $OUT/boot-$label.txt"
    return 1
  fi
  DEPLOYING=0
  idle_gate pre-$salt || { st BOOT-ABORT-$label 1 "endpoint not idle before $salt"; return 1; }
  _cell "$label" "$salt" counter n7 "$N7_FILLS" "$N7_CONC" "$DEC" 1
  if [[ $do_c1 == c1 ]]; then
    idle_gate pre-$SALT_C1-$label || st GATE-WARN 1 "not idle before the cold C1 cell on $label"
    _cell "$label-c1" "$SALT_C1" counter c1 "$C1_FILLS" "$C1_CONC" "$DEC" 1
  fi
  st BOOT-END-$label 0 "el=$(elapsed)s head=$(git -C "$V/vllm" rev-parse HEAD | cut -c1-10)"
}

for b in B1 B2 B3 B4 B5 B6; do
  want $b || continue
  st PHASE 0 "$b: counter tip, shipped launch config, one n7 C7 draw at salt $SALT_C7$([[ $b == B1 || $b == B3 || $b == B5 ]] && echo " plus a cold C1 at salt $SALT_C1")"
  case $b in
    B1|B3|B5) boot_counter $b c1 "$SALT_C7" ;;
    *)        boot_counter $b no "$SALT_C7" ;;
  esac
done

if want B7; then
  st PHASE 0 "B7: shipped bb199515da plain, the same C7 $SALT_C7 cell once, as the 7th sample (uncountered: read TTFT and the count columns, not the rate)"
  DEPLOYING=1
  if deploy "$PROD_SHA" "$PROD_TREE" B7 prod; then
    DEPLOYING=0
    idle_gate pre-B7 && _cell B7 "$SALT_C7" prod n7 "$N7_FILLS" "$N7_CONC" "$DEC" 0
  else
    DEPLOYING=0
    st BOOT-DEPLOY-FAILED-B7 1 "see $OUT/deploy-B7.log"
  fi
fi

st CLOUD 0 "anchor medians over B1..B6: cycle_ms=$(anchor_median cycle_ms n7) calls_per_s=$(anchor_median calls_per_s n7) noop_share=$(anchor_median noop_share n7) tok_per_cycle=$(anchor_median tok_per_cycle n7)"
if kill_switch; then
  st ANCHOR-PASS 0 "control cloud within ${KILL_SWITCH_PCT}%: sigma.json is the campaign threshold source and arm 0 may be interpreted as a cell number"
else
  st ANCHOR-STOP 1 "SPEC 6.4: the control cloud exceeds ${KILL_SWITCH_PCT}%. No arm may be judged on cell timing until the instrument is fixed. The arm 0 kernel pricing is unaffected (kernel time, not cell noise) and runs if it is in the boot list."
fi

if want A1 || want A2 || want P; then
  st PHASE 0 "ARM0: arm1-lab $A1_SHA identity boot with the env off, then the same tree with the three int8 envs in a drop-in, then the microbench"
  verify_ref "$A1_SHA" "$A1_SHA" "$A1_TREE" || st ARM0-ABORT 1 "arm1 ref missing"
fi

if want A1; then
  st BOOT-START-A1 0 "sha=$A1_SHA tree=$A1_TREE mode=arm1-off (identity: claim line absent, counters normal)"
  DEPLOYING=1
  if deploy "$A1_SHA" "$A1_TREE" A1 arm1-off; then
    DEPLOYING=0
    ARM1_DEPLOYED=1
    idle_gate pre-$SALT_CANARY || st GATE-WARN 1 "not idle before the canary cell"
    _cell A1 "$SALT_CANARY" arm1-off n7 "$N7_FILLS" "$N7_CONC" "$DEC" 1
    census A1 1
  if want P; then
    microbench arm0-smoke smoke || st ARM0-SMOKE 1 "the harness failed on this tree; the pricing run is at risk"
  fi
  else
    DEPLOYING=0
    st BOOT-DEPLOY-FAILED-A1 1 "see $OUT/deploy-A1.log; the arm1 tree does not boot clean and arm 0 stops here"
    BOOTS=${BOOTS//A2,/}
    BOOTS=${BOOTS/,A2/}
    st BOOT-LIST 1 "A2 dropped: $BOOTS"
  fi
fi

if want P; then
  st BOOT-START-P 0 "sha=$A1_SHA tree=$A1_TREE mode=arm1-off, pricing only: the harness imports the kernels from the checked-out tree, so the env state does not matter and no cell runs"
  DEPLOYING=1
  if deploy "$A1_SHA" "$A1_TREE" P arm1-off; then
    DEPLOYING=0
    ARM1_DEPLOYED=1
    microbench arm0-t2 full
  else
    DEPLOYING=0
    st BOOT-DEPLOY-FAILED-P 1 "see $OUT/deploy-P.log; arm 0 has no pricing read"
  fi
fi

if want A2; then
  st BOOT-START-A2 0 "sha=$A1_SHA tree=$A1_TREE mode=arm1-t2 (drop-in, restarted through the same-sha deploy)"
  dropin_write || st ARM0-ABORT 1 "could not write the drop-in"
  DEPLOYING=1
  if deploy "$A1_SHA" "$A1_TREE" A2 arm1-t2; then
    DEPLOYING=0
    ARM1_DEPLOYED=1
    idle_gate pre-$SALT_CENSUS || st GATE-WARN 1 "not idle before the census cell"
    _cell A2 "$SALT_CENSUS" arm1-t2 n7 "$N7_FILLS" "$N7_CONC" "$DEC" 1
    census A2 1
    microbench arm0-t2 full
  else
    DEPLOYING=0
    st BOOT-DEPLOY-FAILED-A2 1 "the T2 boot did not come up clean; see $OUT/deploy-A2.log and $OUT/boot-A2.txt"
  fi
fi

st PHASE 0 "restore shipped"
restore

st PROD-HEALTH 0 "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}') unit=$(systemctl --user is-active qwen38-fn.service) health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$BASE/health") dropin=$(ls -d "$DROPIN" 2>/dev/null || echo none) last_good=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null) zero_lines=$(counter_metric_lines) quant_env=[$(quant_env_state)] $(fmt "$(snap)")"
st DONE 0 "rows=$ROWS boots=$BOOTS anchor_pass=$(grep -cE '\|ANCHOR-PASS\|0\|' "$STATUS") anchor_stop=$(grep -cE '\|ANCHOR-STOP\|1\|' "$STATUS") micro_json=$(ls -1 "$OUT"/arm0-*.json 2>/dev/null | wc -l)"
tar czf "$OUT/sessionA.tgz" -C "$OUT" . 2>/dev/null
st TAR 0 "artifacts=$OUT/sessionA.tgz size=$(du -h "$OUT/sessionA.tgz" | cut -f1)"
exit 0
