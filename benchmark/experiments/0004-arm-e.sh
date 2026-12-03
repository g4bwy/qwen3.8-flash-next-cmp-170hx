#!/usr/bin/env bash
# 0004 arm E: probe-only boot, no profiler. Box-resident orchestrator (OPS-AGENT
# THE RULE 5: the sequence lives on the box, so an endpoint restart cannot orphan
# it). Closes 0002-n7-diagnostic-FINDINGS.md open Q3: the b2 candidate read -5.5%
# against its control with the probe AND the profiler window on one boot, so the
# probe was never indicted on its own.
#
# Arm E turns the profiler OFF (no PROF, no PROF_DIR, no --profiler-config), so
# the unit env carries only VLLM_MOE_UNION_PROBE=1, and the three n7 draws are
# candidate(probe, dec 1024) -> control(shipped) -> control(shipped) on one night.
# R2 (0004 SPEC 5) rides along free: the pool sampler records the
# vllm:iteration_tokens_total count and sum, so the call rate and tokens-per-call
# are read without CUPTI.
#
# Run with:  ssh-detached-run --target vllm@10.0.3.245 --log <remote driver log>
#            --timeout 3000 -- 'bash /home/vllm/stacks/qwen38-fn/benchmark-run/0004-arm-e.sh'

set -uo pipefail
PATH=/usr/local/bin:/usr/bin:/bin:$PATH

V=/home/vllm/stacks/qwen38-fn
PY=$V/vllm/.venv/bin/python
BENCH=$V/patchset/benchmark/bench.py
CLI=$V/bin/qwen38-fn
BASE=http://127.0.0.1:8000
SLOG=$V/logs/current.log
OUT=$V/logs/arm-e
STATUS=$OUT/STATUS.log
PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f
CAND_SHA=eb63822b560cc1d155647f384385e6547d0b1a7d
DROPIN=/home/vllm/.config/systemd/user/qwen38-fn.service.d

S_E=167301
S_C1=167302
S_C2=167303

CTX=1000000
FILLS=67
CONC=7
DEC=1024
CELL_CAP=1700
GATE_CAP=150

mkdir -p "$OUT"

now() { date -u +%FT%TZ; }
elapsed() { echo $(( $(date +%s) - CAMPAIGN_T0 )); }
CAMPAIGN_T0=$(date +%s)
st() { printf 'STATUS|%s|%s|ts=%s el=%ss %s\n' "$1" "$2" "$(now)" "$(elapsed)" "$3" | tee -a "$STATUS"; }

bootmark() {
  printf 'mainpid=%s boot=%s %s' \
    "$(systemctl --user show --value -p MainPID qwen38-fn.service)" \
    "$(systemctl --user show --value -p ActiveEnterTimestamp qwen38-fn.service)" \
    "$(curl -s -m 8 "$BASE/metrics" | grep -oE 'kv_cache_size_tokens="[0-9]+"' | head -1)"
}

# running waiting gen prompt usage preempt cached_prompt iter_count iter_sum
snap() {
  curl -s -m 8 "$BASE/metrics" | awk '
    /^vllm:num_requests_running\{/    { r = $2 + 0 }
    /^vllm:num_requests_waiting\{/    { w = $2 + 0 }
    /^vllm:generation_tokens_total\{/{ g = $2 + 0 }
    /^vllm:prompt_tokens_total\{/    { p = $2 + 0 }
    /^vllm:kv_cache_usage_perc\{/    { u = $2 + 0 }
    /^vllm:num_preemptions_total\{/  { e = $2 + 0 }
    /^vllm:prompt_tokens_cached_total\{/ { c = $2 + 0 }
    /^vllm:iteration_tokens_total_count\{/ { ic = $2 + 0 }
    /^vllm:iteration_tokens_total_sum\{/   { is = $2 + 0 }
    END { printf "%d %d %d %d %.4f %d %d %d %d\n", r, w, g, p, u, e, c, ic, is }'
}
fmt() { printf 'run=%s wait=%s gen=%s prompt=%s usage=%s preempt=%s cached=%s iters=%s iter_tok=%s' "$@"; }

idle_gate() {
  local label=$1 cap=${2:-$GATE_CAP} t0 quiet r w g p u e c ic is s
  t0=$(date +%s); quiet=0
  while (( $(date +%s) - t0 < cap )); do
    s=$(snap)
    [[ -z $s ]] && { sleep 3; continue; }
    read -r r w g p u e c ic is <<< "$s"
    if (( r == 0 && w == 0 )); then
      quiet=$(( quiet + 3 ))
      if (( quiet >= 10 )); then
        st GATE-$label 0 "held=${quiet}s t=$(( $(date +%s) - t0 ))s"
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

# boot_check <file> <expect: probe|noprobe>
boot_check() {
  local out=$1 expect=$2 slice probe prof_route
  slice=$(post_banner_slice)
  pick() {
    local v
    v=$(printf '%s\n' "$slice" | grep -m1 -oE "$1")
    printf '%s\n' "${v:-$2}"
  }
  probe=$(printf '%s\n' "$slice" | grep -c 'union probe ACTIVE')
  prof_route=$(printf '%s\n' "$slice" | grep -c 'Route: /start_profile')
  {
    echo "# arm-e boot check $(now) expect=$expect $(bootmark)"
    pick 'V1 LLM engine \([^)]*\)' BANNER-MISSING
    pick "max_num_batched_tokens': 9728" MAX-BATCHED-TOKENS-MISSING
    pick 'Setting attention block size to [0-9]+' BLOCK-SIZE-MISSING
    pick 'kv cache group sizes \([0-9, ]+\)' GROUP-SIZES-MISSING
    pick 'GPU KV cache size: [0-9,]+ tokens' POOL-MISSING
    pick "speculative_config=SpeculativeConfig\(method=[a-z']+" SPEC-MISSING
    printf 'probe_active_lines=%s (expect %s)\n' "$probe" "$expect"
    printf 'profile_route_lines=%s profiler_env_lines=%s (arm E expects 0 and 0)\n' \
      "$prof_route" "$(printf '%s\n' "$slice" | grep -c 'VLLM_CUSTOM_SCOPES_FOR_PROFILING')"
    printf 'profiler_config_present=%s\n' \
      "$(printf '%s\n' "$slice" | grep -c "'profiler': 'torch'")"
    printf 'error_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c ' ERROR ')"
    printf 'traceback_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c 'Traceback')"
    echo "last_good=$(cat "$V/state/last_good" 2>/dev/null)"
    echo "unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
    curl -s -m 8 -o /dev/null -w 'health_http=%{http_code}\n' "$BASE/health"
  } > "$out" 2>&1
  st BOOT-CHECK-$expect 0 "file=$out probe_lines=$probe profile_route=$prof_route $(grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' "$out")"
  if [[ $expect == probe ]]; then
    (( probe >= 1 )) || st BOOT-GATE 1 "probe ACTIVE line missing on the candidate boot"
  else
    (( probe == 0 )) || st BOOT-GATE 1 "probe ACTIVE line present on a shipped boot"
  fi
  (( prof_route == 0 )) || st BOOT-GATE 1 "the /start_profile route is armed: PROF leaked into this boot"
}

# gate <boot-file> <probe|noprobe> : the two arm E conditions, hard-stopped
gate() {
  local f=$1 expect=$2 pr pn
  pr=$(grep -oE 'probe_active_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pn=$(grep -oE 'profile_route_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  if [[ $expect == probe ]]; then
    if [[ ${pr:-0} == 0 ]]; then
      st GATE-FAIL 1 "$f: the probe did not print its ACTIVE line (probe_active_lines=$pr)"
      return 1
    fi
  elif [[ ${pr:-0} != 0 ]]; then
    st GATE-FAIL 1 "$f: probe ACTIVE on a shipped boot (probe_active_lines=$pr)"
    return 1
  fi
  if [[ ${pn:-1} != 0 ]]; then
    st GATE-FAIL 1 "$f: the torch profiler is armed (profile_route_lines=$pn), arm E needs it OFF"
    return 1
  fi
  st GATE-OK 0 "$f: probe_active_lines=$pr profile_route_lines=$pn"
  return 0
}

# deploy <sha> <label> <expect>  -- qwen38-fn owns stop/start/health/rollback
deploy() {
  local sha=$1 label=$2 expect=$3 rc
  local dlog=$OUT/deploy-$label.log
  [[ $label == candidate ]] && dlog=$OUT/deploy.log
  st DEPLOY-START-$label 0 "sha=$sha log=$dlog"
  "$CLI" deploy "$sha" --timeout 900 >> "$dlog" 2>&1
  rc=$?
  {
    echo "# deploy markers $label rc=$rc"
    grep -hE 'SUCCESS:|DEPLOY FAILED:|ROLLED-BACK-OK:|ABORT-NEEDS-HUMAN:|^HEAD |^tree |HEAD is now|^checkout:' \
      "$dlog" | tail -12
  } >> "$dlog"
  st DEPLOY-END-$label $rc "sha=$sha $(tail -3 "$dlog" | tr '\n' ' ' | head -c 300)"
  sleep 20
  boot_check "$OUT/boot-$label.txt" "$expect"
  return $rc
}

SAMPLER_PID=0
POOL_CSV=
# pool_watch <start|stop> [csv] [cell_pid]: 5 s samples while the recorded pid lives
pool_watch() {
  local mode=$1 cell_pid=${3:-0}
  if [[ $mode == start ]]; then
    POOL_CSV=$2
    printf 'time,running,waiting,gen_tokens,prompt_tokens,usage,preempt,cached_prompt,iter_count,iter_sum\n' > "$POOL_CSV"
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

# _cell <salt>: one n7 draw, no profiler window
_cell() {
  local salt=$1 rc a t0
  local clog=$OUT/n7-$salt.log jlog=$OUT/cell-$salt.json
  local r0 w0 g0 p0 u0 e0 c0 i0 t0b r1 w1 g1 p1 u1 e1 c1 ic1 is1
  local csv=$OUT/pool-$salt.csv maxrun nsamp rows_per_call cps dt ic is
  a=$(wc -l < "$SLOG")
  read -r r0 w0 g0 p0 u0 e0 c0 i0 t0b <<< "$(snap)"
  st CELL-START-$salt 0 "$(bootmark) prof=0 fills=$FILLS conc=$CONC dec=$DEC cached0=$c0 iters0=$i0 log=$clog"
  t0=$(date +%s)
  timeout -k 60 "$CELL_CAP" "$PY" "$BENCH" --base-url "$BASE" --ctx "$CTX" \
    --fills "$FILLS" --concurrency "$CONC" --decode "$DEC" --salt "$salt" \
    --json "$jlog" > "$clog" 2>&1 &
  CELL_PID=$!
  pool_watch start "$csv" "$CELL_PID"
  wait "$CELL_PID"; rc=$?
  pool_watch stop
  CELL_PID=0
  maxrun=$(awk -F, 'NR>1 && $2>m {m=$2} END {print m+0}' "$csv")
  nsamp=$(awk 'END {print NR-1}' "$csv")
  read -r r1 w1 g1 p1 u1 e1 c1 ic1 is1 <<< "$(snap)"
  dt=$(( $(date +%s) - t0 ))
  ic=$(( ic1 - i0 )); is=$(( is1 - t0b ))
  if (( ic > 0 )); then
    rows_per_call=$(awk -v a="$is" -v b="$ic" 'BEGIN{printf "%.2f", a/b}')
    cps=$(awk -v a="$ic" -v b="$dt" 'BEGIN{printf "%.1f", a/b}')
  else
    rows_per_call=NA; cps=NA
  fi
  st CELL-END-$salt $rc "t=${dt}s json=$([[ -s $jlog ]] && echo yes || echo no) maxrun=$maxrun nsamp=$nsamp iters=$ic iter_tok=$is rows_per_call=$rows_per_call calls_per_s=$cps dgen=$(( g1 - g0 )) dprompt=$(( p1 - p0 )) dcached=$(( c1 - c0 )) dpreempt=$(( e1 - e0 )) usage1=$u1"
  st ROW-$salt 0 "$(grep -E '^\| *[0-9.]+ *\| *[0-9]+ *\|' "$clog" | tail -1)"
  st TEL-$salt 0 "$(grep -m1 'tel=' "$clog" | tr -s ' ')"
  # R2 of 0004 SPEC 5: the accepted drains prove the probe ran and worked on this boot
  awk -v a="$a" '/MOE-UNION rank=/ { if (NR >= a) print }' "$SLOG" > "$OUT/drains-$salt.log"
  st DRAINS-$salt 0 "accepted=$(grep -c 'accepted=1' "$OUT/drains-$salt.log") rejected=$(grep -c 'accepted=0' "$OUT/drains-$salt.log") lines=$(wc -l < "$OUT/drains-$salt.log") byrank=$(grep -oE 'rank=[0-9]+' "$OUT/drains-$salt.log" | sort | uniq -c | tr '\n' ' ')"
  return $rc
}

CELL_PID=0
RESTORED=0
restore() {
  local rc
  rm -rf "$DROPIN"
  rc=$?
  st DROPIN-REMOVE $rc "rm -rf $DROPIN; experiment env must not ride into the restored boot"
  systemctl --user daemon-reload
  st DAEMON-RELOAD $? "unit env back to shipped: $(systemctl --user show --value -p Environment qwen38-fn.service)"
  deploy "$PROD_SHA" restore noprobe
  RESTORED=1
}

on_exit() {
  local rc=$?
  (( SAMPLER_PID != 0 )) && kill "$SAMPLER_PID" 2>/dev/null
  st EXIT $rc "arm-e left off here; see $STATUS"
  if (( RESTORED == 0 )); then
    st TRAP-RESTORE 0 "exited before the restore phase; restoring the shipped tree now"
    restore
  fi
}

if [[ ${1:-} == --cellstub ]]; then
  OUT=$(mktemp -d); STATUS=$OUT/STATUS.log; SLOG=$OUT/fake.log; : > "$SLOG"
  snap() { echo "7 0 1000 4000000 0.8800 0 1000 20000 900000"; }
  bootmark() { echo "mainpid=1 boot=stub"; }
  timeout() {
    sleep 6
    printf '| 67.0 | 7 | 1024 | 3.0 | 3.1 | 40.0 | 12000 | 200 | 900.0 | 905.5 | 4.90 | 0 | 100%% | 4.9 | 0 |\n'
    printf 'tel= stub in=12000 out=200\n'
    printf 'MOE-UNION rank=0 step=32 rows=10 accepted=1\n'
  }
  st STUB 0 "out=$OUT"
  _cell 999
  echo "--- STATUS.log ---"; cat "$STATUS"
  echo "--- pool csv ---"; cat "$OUT/pool-999.csv"
  rm -rf "$OUT"; exit 0
fi

if [[ ${1:-} == --selftest ]]; then
  st SELFTEST 0 "$(bootmark)"
  boot_check "$OUT/selftest-boot.txt" noprobe
  cat "$OUT/selftest-boot.txt"
  idle_gate selftest 30
  sleep 6
  pool_watch start "$OUT/selftest-pool.csv" $$
  pool_watch stop
  exit 0
fi

trap on_exit EXIT
trap 'exit 143' INT TERM

st START 0 "host=$(hostname) out=$OUT prod=$PROD_SHA cand=$CAND_SHA salts=$S_E,$S_C1,$S_C2 ctx=$CTX fills=$FILLS conc=$CONC dec=$DEC profiler=OFF boots=3"

# 1. PREFLIGHT: the box must be the shipped tree, healthy, and nobody else's
cat "$V/state/last_good" > "$OUT/pre.txt" 2>&1
{
  echo "# preflight $(now)"
  systemctl --user is-active qwen38-fn.service
  curl -s -m 8 -o /dev/null -w 'health_http=%{http_code}\n' "$BASE/health"
  git -C "$V/vllm" rev-parse HEAD
  ls -d "$DROPIN" 2>/dev/null && echo "PREFLIGHT-FAIL: drop-in dir already present"
  bootmark
} >> "$OUT/pre.txt" 2>&1
HEAD_SHA=$(git -C "$V/vllm" rev-parse HEAD)
HC=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$BASE/health")
st PREFLIGHT 0 "unit=$(systemctl --user is-active qwen38-fn.service) health=$HC head=$HEAD_SHA last_good=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null)"
if [[ $HEAD_SHA != "$PROD_SHA" || $HC != 200 ]]; then
  st PREFLIGHT-ABORT 1 "head=$HEAD_SHA health=$HC; expected $PROD_SHA and 200"
  exit 1
fi
boot_check "$OUT/boot-preflight.txt" noprobe

# 2. drop-in: the probe env only
mkdir -p "$DROPIN"
printf '[Service]\nEnvironment="VLLM_MOE_UNION_PROBE=1"\n' > "$DROPIN/arm-e.conf"
st DROPIN 0 "file=$DROPIN/arm-e.conf body=$(tr '\n' ' ' < "$DROPIN/arm-e.conf")"
systemctl --user daemon-reload
st DAEMON-RELOAD $? "unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"

# 3. candidate boot: probe ON, profiler OFF
if ! deploy "$CAND_SHA" candidate probe; then
  st CANDIDATE-DEPLOY-FAILED 1 "see $OUT/deploy.log; aborting before any cell"
  exit 1
fi
if ! gate "$OUT/boot-candidate.txt" probe; then
  st CANDIDATE-GATE-FAILED 1 "the candidate boot is not probe-ON profiler-OFF; aborting"
  exit 1
fi

# 4. the arm E draw
idle_gate pre-$S_E
_cell "$S_E"

# 5. restore, then the same-day shipped pair.
# Both controls need their own boot: the seeds salt..salt+6 of 167302 and
# 167303 share 6 of 7 prompts, and --enable-prefix-caching is on, so a second
# draw on one boot would be the documented repeat-draw overlap trap (the void
# lesson of 0002 control 167118). A redeploy of the same shipped sha is the
# proven way to get a clean process and an empty prefix cache.
restore
gate "$OUT/boot-restore.txt" noprobe || st GATE-SKIP 1 "restore boot gate failed; continuing"
idle_gate pre-$S_C1
_cell "$S_C1"

deploy "$PROD_SHA" control2 noprobe
gate "$OUT/boot-control2.txt" noprobe || st GATE-SKIP 1 "control2 boot gate failed; continuing for the pair"
idle_gate pre-$S_C2
_cell "$S_C2"

st DONE 0 "arm-e-complete head=$(git -C "$V/vllm" rev-parse HEAD) last_good=$(cut -d' ' -f1 "$V/state/last_good")"
tar czf "$OUT/arm-e.tgz" -C "$OUT" . 2>/dev/null
st TAR 0 "artifacts=$OUT/arm-e.tgz size=$(du -h "$OUT/arm-e.tgz" | cut -f1)"
exit 0
