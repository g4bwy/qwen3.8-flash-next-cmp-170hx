#!/usr/bin/env bash
# 0042 E1: re-test the extensible KV cache on the shipped lane. Owner fires it.
# sicko:keep Multi-phase sequences that touch the service live on the box and are
# sicko:keep fired through ssh-detached-run, so this script is nobody's child:
#   ssh-detached-run --host vllm@10.0.3.245 -- bash /home/vllm/stacks/qwen38-fn/logs/0042-extensible-kv.sh
# Re-running skips phases marked DONE.
#   bash 0042-extensible-kv.sh --plan     print the plan, change nothing
#   bash 0042-extensible-kv.sh --control  phase A only: two cells on the live boot
# sicko:keep Reboots here are `deploy <head> --no-git` only. The live boot runs the
# sicko:keep Rust frontend, which holds vllm/vllm/vllm-rs open, so a --wheel install
# sicko:keep from a running boot dies on Text file busy.
# sicko:keep No qwen38-fn stop, start, or rollback. systemctl verbs are read-only show
# sicko:keep plus the daemon-reload the OPS-AGENT drop-in rule requires. A genuine need
# sicko:keep for a standalone stop becomes an OWNER ACTION line and a halt.
set -uo pipefail

ROOT=/home/vllm/stacks/qwen38-fn
BENCH=$ROOT/patchset/benchmark
VENV_PY=$ROOT/vllm/.venv/bin/python
GATE=$ROOT/benchmark-run/vllm-cell-gate
URL=http://127.0.0.1:8000
LOG=$ROOT/logs/current.log
CLI=$ROOT/bin/qwen38-fn
SERVE=$ROOT/patchset/serve-4x-1m.sh
DROPIN_DIR=/home/vllm/.config/systemd/user/qwen38-fn.service.d
DROPIN=$DROPIN_DIR/0042-extkv.conf

OUT=$ROOT/logs/0042-extkv
RESULT=$OUT/RESULT.txt
STATUS=$OUT/STATUS.tsv

EXP_HEAD=e814cd0a264efc1124a80013251a5fcece042fda
EXP_TREE=286b4172a7afe016e34016b4c63a45f29b679549
EXP_BANNER='version 0.36.0rc1.dev331+ge814cd0a2'
EXP_SERVE_SHA=82d9ff4fdf713ae3f4b11d9d411a6c983adbb9a9e22ad511049401445460a2e0
# sicko:keep E2 swaps the box serve copy for the reviewed repo copy inside its own
# sicko:keep window, and the owner may ship that reviewed copy for real, so a clean
# sicko:keep lane legitimately carries either sha. E1 writes no serve file, so it takes
# sicko:keep either value.
REPO_SERVE_SHA=81cb90fdb4d40d8edf2a3097fd270d5e902eebbdfaec452b88d807ac46ad0741
serve_sha_accepted() {
  case "$(sha256sum "$SERVE" | cut -d' ' -f1)" in
    "$EXP_SERVE_SHA"|"$REPO_SERVE_SHA") return 0 ;;
    *) return 1 ;;
  esac
}

POOL_BAR=5426865          # 5373134 * 1.01
SUST_FLOOR=220.8          # 225.3 * 0.98
TTFT_CEIL=62.12           # 60.90 * 1.02
TPC_LO=34.0
TPC_HI=34.9

SALT_COLD=301101
SALT_COLD_X=301201
SALT_N7=301401
SALT_N7_X=301501

if [ "${1:-}" = "--plan" ]; then
  echo "E1 extensible KV cache, plan only, nothing fired."
  echo "  phase 0  identity gate + bootmark + shipped-state record on the live boot"
  echo "  phase A  control cells on the live boot, shipped config, no reboot:"
  echo "           cold 988k salt $SALT_COLD, n7 salt $SALT_N7"
  echo "  phase 1  drop-in $DROPIN with EXT_KV=1, daemon-reload"
  echo "  phase 2  deploy $EXP_HEAD --no-git --timeout 900, boot gates, boot-time reads"
  echo "  phase 3  same two cells, same salts, on the extensible boot"
  echo "  phase 4  remove drop-in, daemon-reload, deploy --no-git back, shipped assert"
  echo "  bars     pool >= $POOL_BAR tokens, cold sust >= $SUST_FLOOR, TTFT <= $TTFT_CEIL,"
  echo "           cycle ms within 2% of control at matched tok/cycle $TPC_LO-$TPC_HI"
  echo "  boots    2.  minutes about 21 after phase A."
  for f in "$GATE" "$VENV_PY" "$BENCH/bench.py" "$CLI" "$SERVE"; do
    [ -e "$f" ] && echo "  OK   $f" || echo "  MISS $f"
  done
  exit 0
fi

mkdir -p "$OUT"
now() { date -u +%Y%m%dT%H%M%SZ; }
epoch() { date -u +%s; }
log() { printf '%s %s\n' "$(now)" "$*" | tee -a "$OUT/campaign.log"; }
st() { printf '%s\t%s\t%s\n' "$1" "$2" "${3:-}" >> "$STATUS"; log "STATUS $1 rc=$2 ${3:-}"; }
donep() { [ -f "$OUT/DONE-$1" ]; }
markdone() { sync; : > "$OUT/DONE-$1"; }
boot_pid() { systemctl --user show --value -p MainPID qwen38-fn.service; }
banner_line() { grep -n 'startup.py:38].*version 0\.' "$LOG" | sed -n '$p'; }
snapshot_bootmark() {
  { banner_line; echo "MAINPID=$(boot_pid)"; } > "$OUT/bootmark.txt" 2>/dev/null
}
check_bootmark() {
  local cur
  cur=$({ banner_line; echo "MAINPID=$(boot_pid)"; } 2>/dev/null)
  if [ ! -f "$OUT/bootmark.txt" ] || [ "$cur" != "$(cat "$OUT/bootmark.txt")" ]; then
    {
      echo "ABORTED-RESTART $(now)"
      echo "saved: $(cat "$OUT/bootmark.txt" 2>/dev/null)"
      echo "now:   $cur"
      echo "A cell measured across a restart is void. Remaining cells not run."
      echo "OWNER ACTION: re-run phase 0 on the new boot, then re-fire this script."
    } > "$OUT/ABORTED.txt"
    st ABORTED-RESTART 3 "bootmark changed"
    exit 3
  fi
}

# worker_env PATTERN lists matching environ entries of the serving worker processes.
worker_env() {
  local pat=$1 main kids k k2 w
  main=$(boot_pid)
  kids=$(cat /proc/"$main"/task/*/"children" 2>/dev/null | tr ' ' '\n')
  for k in $kids; do
    k2=$(cat /proc/"$k"/task/*/"children" 2>/dev/null | tr ' ' '\n')
    for w in $k2; do
      tr '\0' '\n' < "/proc/$w/environ" 2>/dev/null | grep -E "$pat" | sed "s|^|pid=$w |"
    done
  done
  return 0
}

envsig() { worker_env "$1" | sed 's/^pid=[0-9]* //' | sort -u | tr '\n' ' '; }

# gate_run NAME TIMEOUT CMD...  idle gate, snapshot, child, snapshot, SUMMARY.
gate_run() {
  local name=$1 tmo=$2
  shift 2
  local clog=$OUT/$name.log
  check_bootmark
  "$VENV_PY" "$GATE" --base-url "$URL" --attempts 10 --pre-label "$name" -- \
    timeout "$tmo" "$@" > "$clog" 2>&1
  local rc=$?
  grep -E '^(SUMMARY|BOOTMARK_DIFF|GATE_FAIL)' "$clog" >> "$OUT/gates.log" 2>/dev/null
  if grep -q 'BOOTMARK-SAME=no' "$clog"; then
    {
      echo "ABORTED-RESTART $(now) during cell $name"
      grep 'BOOTMARK_DIFF' "$clog" | sed -n '$p'
      echo "OWNER ACTION: boot changed mid-cell. This campaign is void. Re-anchor."
    } > "$OUT/ABORTED.txt"
    st "$name-BOOTMARK" 3 "restart under cell"
    exit 3
  fi
  return $rc
}

run_cold() {
  local salt=$1 tag=$2
  gate_run "$tag-cold-$salt" 900 "$VENV_PY" "$BENCH/bench.py" --base-url "$URL" \
    --ctx 1000000 --fills 100 --concurrency 1 --decode 4096 \
    --cooldown 60 --warmup --salt "$salt" --label "$tag-cold988-$salt" \
    --json "$OUT/$tag-cold-$salt.json"
  local rc=$?
  {
    echo
    echo "===== $tag COLD 988k salt $salt (rc $rc) ====="
    grep -E '^\| 100|cycle_int|WARNING' "$OUT/$tag-cold-$salt.log" 2>/dev/null
    grep -E '^SUMMARY' "$OUT/$tag-cold-$salt.log" 2>/dev/null
  } >> "$RESULT"
  st "$tag-COLD-$salt" $rc "see RESULT"
  return $rc
}

run_n7() {
  local salt=$1 tag=$2
  gate_run "$tag-n7-$salt" 1200 "$VENV_PY" "$BENCH/bench.py" --base-url "$URL" \
    --ctx 1000000 --fills 67 --concurrency 7 --decode 4096 \
    --cooldown 60 --warmup --salt "$salt" --label "$tag-n7-$salt" \
    --json "$OUT/$tag-n7-$salt.json"
  local rc=$?
  {
    echo
    echo "===== $tag N7 salt $salt (rc $rc), rate columns report-only ====="
    grep -E '^\| 67|cycle_int|WARNING' "$OUT/$tag-n7-$salt.log" 2>/dev/null
    grep -E '^SUMMARY' "$OUT/$tag-n7-$salt.log" 2>/dev/null
  } >> "$RESULT"
  st "$tag-N7-$salt" $rc "see RESULT"
  return $rc
}

[ -x "$VENV_PY" ] || { echo "no venv python at $VENV_PY"; exit 4; }
[ -f "$GATE" ] || {
  echo "OWNER ACTION: scp the idle gate tool to the box first:"
  echo "  scp ~/.local/share/toolsmith/tools/bin/vllm-cell-gate vllm@10.0.3.245:$GATE"
  exit 4; }
[ -x "$CLI" ] || { echo "no CLI at $CLI"; exit 4; }

identity_fail=""
[ "$(git -C "$ROOT/vllm" rev-parse HEAD)" = "$EXP_HEAD" ] || identity_fail="$identity_fail HEAD"
[ "$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')" = "$EXP_TREE" ] || identity_fail="$identity_fail TREE"
banner_line | grep -q "$EXP_BANNER" || identity_fail="$identity_fail BANNER"
[ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")" = 200 ] || identity_fail="$identity_fail HEALTH"

{
  echo "===== 0.1 IDENTITY (literal) ====="
  echo "TS=$(now)"
  echo "HEAD=$(git -C "$ROOT/vllm" rev-parse HEAD)"
  echo "TREE=$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')"
  echo "DIRTY=$(git -C "$ROOT/vllm" status --porcelain | wc -l)"
  echo "LAST_GOOD=$(cat "$ROOT/state/last_good" 2>/dev/null)"
  echo "BANNER=$(banner_line)"
  echo "MAINPID=$(boot_pid)"
  echo "SERVE_SHA=$(sha256sum "$SERVE" | cut -d' ' -f1)"
  echo "UNIT_ENV=$(systemctl --user show -p Environment qwen38-fn.service)"
  echo "DROPIN_PRESENT=$([ -e "$DROPIN_DIR" ] && echo yes || echo no)"
  "$CLI" status 2>&1
  /home/vllm/.local/bin/stack-switch --status 2>&1 | sed -n '1,12p'
} > "$OUT/IDENTITY.txt" 2>&1

serve_sha_accepted || identity_fail="$identity_fail SERVE_SHA"
if [ -e "$DROPIN_DIR" ]; then
  echo "PREFLIGHT-FAIL: drop-in dir already present: $(ls -l "$DROPIN_DIR")" >> "$OUT/IDENTITY.txt"
  identity_fail="$identity_fail DROPIN_DIR_PRESENT"
fi

if [ -n "$identity_fail" ]; then
  {
    echo "IDENTITY-GATE FAIL:$identity_fail"
    echo "Seen:  $(banner_line)"
    echo "Wanted: *$EXP_BANNER  HEAD $EXP_HEAD  TREE $EXP_TREE"
    echo "This script refuses to reboot anything on a lane it cannot identify."
    echo "OWNER ACTION: reconcile the lane with the shipped state, then re-fire phase 0."
  } >> "$OUT/IDENTITY.txt"
  log "IDENTITY-GATE FAIL:$identity_fail"
  st IDENTITY-FAIL 2 "gate"
  exit 2
fi

N=$(banner_line | cut -d: -f1)
sed -n "${N},\$p" "$LOG" > "$OUT/boot-window-control.log" 2>/dev/null
cp "$OUT/IDENTITY.txt" "$RESULT" 2>/dev/null
{
  echo "===== 0.2 BOOT GATES, live boot (banner line $N) ====="
  echo "BLOCK3232_COUNT=$(grep -c 'Setting attention block size to 3232' "$OUT/boot-window-control.log")"
  echo "GROUPS=$(grep -m1 -o 'kv cache group sizes ([0-9, ]*)' "$OUT/boot-window-control.log")"
  echo "LCM=$(grep -m1 -o 'kv lcm block sizes [0-9]*' "$OUT/boot-window-control.log")"
  grep -m1 -o "max_num_batched_tokens[^0-9]\{0,4\}9728" "$OUT/boot-window-control.log" || echo "MAXBATCH=ABSENT"
  grep -m1 -o "'num_speculative_tokens': 4" "$OUT/boot-window-control.log" || echo "SPEC=ABSENT"
  grep -m1 -o "'prefix_cache_retention_interval': 0" "$OUT/boot-window-control.log" || echo "RETENTION=ABSENT"
  echo "POOL=$(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$OUT/boot-window-control.log")"
  echo "CONC=$(grep -m1 -o 'Maximum concurrency for [0-9,]* tokens per request: [0-9.]*x' "$OUT/boot-window-control.log")"
  echo "AVAIL_KV=$(grep -o 'Available KV cache memory: [0-9.]* GiB' "$OUT/boot-window-control.log")"
  echo "EXTENDED_LINES=$(grep -c 'Extended KV cache' "$OUT/boot-window-control.log")"
  echo "ERROR_COUNT=$(grep -c ERROR "$OUT/boot-window-control.log")"
  echo "ARM_LINES=$(grep -c 'as W8A8 int8' "$OUT/boot-window-control.log")"
  echo "--- per-stage load, rank labelled ---"
  grep -o 'Model loading took [0-9.]* GiB memory and [0-9.]* seconds' "$OUT/boot-window-control.log"
  echo "--- device memory per card, and which pid holds which card ---"
  nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader
  nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
} >> "$RESULT" 2>&1
{
echo "TS=$(now)"
echo "RUST=$(envsig 'VLLM_USE_RUST_FRONTEND=')"
echo "ARMS=$(envsig 'VLLM_QWEN4EXP_(DRAFT|DENSE)_W8A8=')"
echo "EXTKV=$(envsig '^EXT_KV=')"
} > "$OUT/env-baseline.txt" 2>&1
cat "$OUT/env-baseline.txt" >> "$RESULT" 2>&1
snapshot_bootmark
st PHASE0 0 "identity+bootgates+bootmark"
markdone phase0

if ! donep control; then
  run_cold "$SALT_COLD" ctl || log "control cold rc=$?"
  run_n7 "$SALT_N7" ctl || log "control n7 rc=$?"
  st PHASE-A 0 "control cells on live boot"
  markdone control
fi
if [ "${1:-}" = "--control" ]; then
  log "control-only run complete; no reboot issued, lane untouched"
  st CAMPAIGN-END 0 "control only"
  exit 0
fi

DROPIN_LIVE=0
RESTORED=0
cleanup() {
  local rc=$?
  [ "$DROPIN_LIVE" = 1 ] || return 0
  [ "$RESTORED" = 1 ] && return 0
  log "TRAP: removing experiment drop-in after rc=$rc"
  RESTORED=1
  rm -f "$DROPIN" 2>/dev/null
  rmdir "$DROPIN_DIR" 2>/dev/null
  systemctl --user daemon-reload
  "$CLI" deploy "$EXP_HEAD" --no-git --timeout 900 > "$OUT/deploy-trap.log" 2>&1
  log "TRAP restore deploy rc=$?"
  echo "OWNER ACTION: the campaign died with the drop-in live. The trap removed it and" >> "$OUT/ABORTED.txt"
  echo "re-deployed the shipped config. Verify the boot before serving traffic." >> "$OUT/ABORTED.txt"
  return $rc
}
trap cleanup EXIT INT TERM ERR

if ! donep dropin; then
  mkdir -p "$DROPIN_DIR"
  {
    echo "[Service]"
    echo 'Environment="EXT_KV=1"'
  } > "$DROPIN"
  DROPIN_LIVE=1
  systemctl --user daemon-reload
  {
    echo "===== 1 DROP-IN ====="
    echo "TS=$(now)"
    cat "$DROPIN"
    systemctl --user show -p Environment qwen38-fn.service
  } >> "$RESULT" 2>&1
  st DROPIN 0 "$DROPIN"
  markdone dropin
fi

# reboot LABEL: deploy --no-git, then re-assert HEAD, tree, banner, and boot gates.
reboot() {
  local label=$1 t0 t1 rc N2 W ok=1
  t0=$(epoch)
  "$CLI" deploy "$EXP_HEAD" --no-git --timeout 900 > "$OUT/deploy-$label.log" 2>&1
  rc=$?
  t1=$(epoch)
  {
    echo "===== REBOOT $label ====="
    echo "deploy rc=$rc wall=$((t1 - t0))s ts=$(now)"
    echo "HEAD=$(git -C "$ROOT/vllm" rev-parse HEAD)"
    echo "TREE=$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')"
    echo "DIRTY=$(git -C "$ROOT/vllm" status --porcelain | wc -l)"
    echo "BANNER=$(banner_line)"
    echo "MAINPID=$(boot_pid)"
    echo "SERVE_SHA=$(sha256sum "$SERVE" | cut -d' ' -f1)"
    echo "HEALTH=$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")"
  } >> "$RESULT" 2>&1
  if [ "$rc" -ne 0 ]; then
    st DEPLOY-$label $rc "deploy failed, auto-rollback may have fired"
    return 1
  fi
  N2=$(banner_line | cut -d: -f1)
  W=$OUT/boot-window-$label.log
  sed -n "${N2},\$p" "$LOG" > "$W" 2>/dev/null
  [ "$(git -C "$ROOT/vllm" rev-parse HEAD)" = "$EXP_HEAD" ] || { ok=0; echo "GATE-FAIL HEAD" >> "$RESULT"; }
  [ "$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')" = "$EXP_TREE" ] || { ok=0; echo "GATE-FAIL TREE" >> "$RESULT"; }
  banner_line | grep -q "$EXP_BANNER" || { ok=0; echo "GATE-FAIL BANNER" >> "$RESULT"; }
  [ "$(grep -c 'Setting attention block size to 3232' "$W")" -ge 4 ] || { ok=0; echo "GATE-FAIL BLOCK3232" >> "$RESULT"; }
  grep -q "max_num_batched_tokens[^0-9]\{0,4\}9728" "$W" || { ok=0; echo "GATE-FAIL MAXBATCH" >> "$RESULT"; }
  grep -q "'num_speculative_tokens': 4" "$W" || { ok=0; echo "GATE-FAIL MTP4" >> "$RESULT"; }
  grep -q "'prefix_cache_retention_interval': 0" "$W" || { ok=0; echo "GATE-FAIL RETENTION" >> "$RESULT"; }
  grep -q 'kv lcm block sizes 3232' "$W" || { ok=0; echo "GATE-FAIL LCM" >> "$RESULT"; }
  grep -q 'kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)' "$W" || { ok=0; echo "WARN GROUPS-MOVED" >> "$RESULT"; }
  [ "$(grep -c ERROR "$W")" = 0 ] || { ok=0; echo "GATE-FAIL ERRORS" >> "$RESULT"; }
  [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")" = 200 ] || { ok=0; echo "GATE-FAIL HEALTH" >> "$RESULT"; }
  if [ "$ok" != 1 ]; then
    st BOOTGATE-$label 4 "gates off, do not measure"
    return 1
  fi
  snapshot_bootmark
  st BOOT-$label 0 "wall=$((t1 - t0))s"
  return 0
}

if ! donep boot-extkv; then
  if ! reboot extkv; then
    {
      echo "OWNER ACTION: the extensible boot did not pass its gates. The trap has"
      echo "restored the shipped config. Read $OUT/deploy-extkv.log and"
      echo "$ROOT/logs/failed-*.log before concluding anything from this campaign."
    } >> "$RESULT"
    st CAMPAIGN-END 4 "candidate boot failed gates"
    exit 4
  fi
  {
    echo "===== 2 EXTENSIBLE BOOT READS ====="
    echo "--- allocator lines; presence and absence both matter ---"
    grep -o 'Extended KV cache to [0-9]* blocks[^)]*)\|Extensible KV cache off[^.]*\|Remapping the KV cache from [0-9]* to [0-9]* blocks\|KV cache sizing keeps [0-9.]* GiB free for serving transients\|withholds memory[^.]*\|IMEX[^.]*\|granule[^,]*\|VMM[^.]*' "$OUT/boot-window-extkv.log" | sed -n '1,20p'
    echo "AVAIL_KV=$(grep -o 'Available KV cache memory: [0-9.]* GiB' "$OUT/boot-window-extkv.log")"
    echo "--- per-stage load ---"
    grep -o 'Model loading took [0-9.]* GiB memory and [0-9.]* seconds' "$OUT/boot-window-extkv.log"
    echo "--- device memory per card ---"
    nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader
    echo "--- metrics labels ---"
    curl -s "$URL/metrics" | grep -m1 -o 'enable_extensible_kv_cache="[A-Za-z]*"\|num_gpu_blocks="[0-9]*"\|kv_cache_size_tokens="[0-9]*"\|kv_cache_max_concurrency="[0-9.]*"\|gpu_memory_utilization="[0-9.]*"\|kv_cache_layout="[A-Z]*"'
    echo "--- draft head claim, must still read 49508 ---"
    grep -m1 -o 'MTP drafter scores a [0-9]*-token draft vocabulary' "$OUT/boot-window-extkv.log"
  } >> "$RESULT" 2>&1
  markdone boot-extkv
fi

if ! donep cells-extkv; then
  rc=0
  run_cold "$SALT_COLD" exkv || rc=$?
  if [ ! -f "$OUT/exkv-cold-$SALT_COLD.json" ]; then
    log "cold redraw at $SALT_COLD_X, first draw produced no json"
    run_cold "$SALT_COLD_X" exkv || rc=$?
  fi
  run_n7 "$SALT_N7" exkv || rc=$?
  if [ ! -f "$OUT/exkv-n7-$SALT_N7.json" ]; then
    log "n7 redraw at $SALT_N7_X, first draw produced no json"
    run_n7 "$SALT_N7_X" exkv || rc=$?
  fi
  st CELLS-EXKV $rc "cold+n7 on extensible boot"
  markdone cells-extkv
fi

if ! donep restore; then
  rm -f "$DROPIN"
  rmdir "$DROPIN_DIR" 2>/dev/null
  systemctl --user daemon-reload
  {
    echo "===== 4 DROP-IN REMOVED ====="
    echo "TS=$(now)"
    echo "DROPIN_DIR_PRESENT=$([ -e "$DROPIN_DIR" ] && echo yes || echo no)"
    systemctl --user show -p Environment qwen38-fn.service
  } >> "$RESULT" 2>&1
  if ! reboot shipped; then
    {
      echo "OWNER ACTION: the restore boot failed its gates. The drop-in is gone and the"
      echo "serve script was never written, so the unit env is clean, but the lane is not"
      echo "proven healthy. Read $OUT/deploy-shipped.log and $ROOT/logs/failed-*.log now."
    } >> "$RESULT"
    DROPIN_LIVE=0
    RESTORED=1
    st CAMPAIGN-END 5 "restore boot failed gates"
    exit 5
  fi
  W=$OUT/boot-window-shipped.log
  {
    echo "===== 5 SHIPPED-STATE ASSERTIONS, final boot ====="
    echo "HEAD=$(git -C "$ROOT/vllm" rev-parse HEAD)"
    echo "TREE=$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')"
    echo "SERVE_SHA=$(sha256sum "$SERVE" | cut -d' ' -f1)"
    echo "EXPECT_SERVE_SHA=$EXP_SERVE_SHA or $REPO_SERVE_SHA"
    echo "DROPIN_DIR_PRESENT=$([ -e "$DROPIN_DIR" ] && echo yes || echo no)"
    echo "LAST_GOOD=$(cat "$ROOT/state/last_good" 2>/dev/null)"
    echo "EXTENSIBLE_METRIC=$(curl -s "$URL/metrics" | grep -m1 -o 'enable_extensible_kv_cache="[A-Za-z]*"')"
    echo "EXTENDED_LINES=$(grep -c 'Extended KV cache' "$W") (must be 0)"
    echo "AVAIL_KV=$(grep -o 'Available KV cache memory: [0-9.]* GiB' "$W")"
    echo "POOL=$(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$W")"
    echo "ERROR_COUNT=$(grep -c ERROR "$W")"
    echo "ARM_LINES=$(grep -c 'as W8A8 int8' "$W") (must be 0)"
    echo "DRAFT_HEAD=$(grep -m1 -o 'MTP drafter scores a [0-9]*-token draft vocabulary' "$W")"
    echo "UNIT_ENV=$(systemctl --user show -p Environment qwen38-fn.service)"
    echo "RUST_ENV_IN_WORKERS=$(worker_env 'VLLM_USE_RUST_FRONTEND=' | tr '\n' ' ')"
    echo "ARMS_IN_WORKERS=$(worker_env 'VLLM_QWEN4EXP_(DRAFT|DENSE)_W8A8=' | sort -u | tr '\n' ' ')"
    echo "EXTKV_IN_WORKERS=$(worker_env '^EXT_KV=' | tr '\n' ' ')"
    echo "FRONTEND_LINE=$(grep -m1 -o 'Launching Rust frontend:[^{]*' "$W")"
    "$CLI" status 2>&1
  } >> "$RESULT" 2>&1
  final_fail=""
  serve_sha_accepted || final_fail="$final_fail SERVE_SHA"
  [ -e "$DROPIN_DIR" ] && final_fail="$final_fail DROPIN_DIR"
  curl -s "$URL/metrics" | grep -m1 -q 'enable_extensible_kv_cache="False"' || final_fail="$final_fail EXTENSIBLE_STILL_ON"
  [ "$(grep -c 'Extended KV cache' "$W")" = 0 ] || final_fail="$final_fail EXTENDED_LINES"
  [ "$(grep -c 'as W8A8 int8' "$W")" = 0 ] || final_fail="$final_fail ARMS_ON"
  [ -z "$(envsig 'VLLM_QWEN4EXP_(DRAFT|DENSE)_W8A8=1')" ] || final_fail="$final_fail ARM_ON_IN_WORKERS"
  [ -z "$(envsig '^EXT_KV=1')" ] || final_fail="$final_fail EXT_KV_STILL_SET"
  [ "$(envsig 'VLLM_USE_RUST_FRONTEND=')" = "$(sed -n 's/^RUST=//p' "$OUT/env-baseline.txt")" ] \
    || final_fail="$final_fail RUST_ENV_CHANGED_FROM_BASELINE"
  [ "$(envsig 'VLLM_QWEN4EXP_(DRAFT|DENSE)_W8A8=')" = "$(sed -n 's/^ARMS=//p' "$OUT/env-baseline.txt")" ] \
    || final_fail="$final_fail ARM_ENV_CHANGED_FROM_BASELINE"
  if [ -n "$final_fail" ]; then
    {
      echo "FINAL-ASSERT FAIL:$final_fail"
      echo "OWNER ACTION: the lane did not return to the shipped state. Reconcile by"
      echo "hand before serving traffic. See $RESULT."
    } >> "$RESULT"
    DROPIN_LIVE=0
    RESTORED=1
    st FINAL-ASSERT 6 "$final_fail"
    exit 6
  fi
  DROPIN_LIVE=0
  RESTORED=1
  st PHASE-4 0 "shipped state restored and asserted"
  markdone restore
fi

"$VENV_PY" - "$OUT" >> "$RESULT" <<'PYEOF'
import glob, json, os, re, statistics, sys
out = sys.argv[1]
POOL_BAR = 5426865
SUST_FLOOR = 220.8
TTFT_CEIL = 62.12
TPC_LO, TPC_HI = 34.0, 34.9


def load(tag, kind):
    rows = []
    for f in sorted(glob.glob(os.path.join(out, "%s-%s-*.json" % (tag, kind)))):
        try:
            d = json.load(open(f))
            if d.get("rows"):
                rows.append((os.path.basename(f), d["rows"][0]))
        except Exception:
            pass
    return rows


def med(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def plateau(row):
    ticks = [(x, v) for x, v in row.get("samples", [])
             if row.get("ttft_max_s", 0) <= x <= row.get("wall_s", 0) and v > 0]
    if len(ticks) < 3:
        return None, None
    seed = max(range(len(ticks)), key=lambda k: ticks[k][1])
    keep = 0.7 * ticks[seed][1]
    i = seed
    while i - 1 >= 0 and ticks[i - 1][1] >= keep:
        i -= 1
    j = seed
    while j + 1 < len(ticks) and ticks[j + 1][1] >= keep:
        j += 1
    win = ticks[i:j + 1]
    return 1000.0 / statistics.median([v for _, v in win]), win[-1][0] - win[0][0]


def pool_of(window):
    if not os.path.exists(window):
        return None
    m = re.search(r"GPU KV cache size: ([0-9,]+) tokens",
                  open(window, errors="ignore").read())
    return int(m.group(1).replace(",", "")) if m else None


res = ["", "===== E1 VERDICT: extensible KV cache ====="]
p_ctl = pool_of(os.path.join(out, "boot-window-control.log"))
p_arm = pool_of(os.path.join(out, "boot-window-extkv.log"))
if p_ctl and p_arm:
    res.append("POOL control=%d arm=%d delta=%+.2f%%  bar=%d tokens (+1%%)"
               % (p_ctl, p_arm, 100.0 * (p_arm - p_ctl) / p_ctl, POOL_BAR))
    res.append("  capacity verdict: %s" % ("PASSES bar" if p_arm >= POOL_BAR else "FAILS bar"))
else:
    res.append("POOL: missing a boot window -> NO-READ (control=%s arm=%s)" % (p_ctl, p_arm))

for kind in ("cold", "n7"):
    c, e = load("ctl", kind), load("exkv", kind)
    if not c or not e:
        res.append("%s: missing control or arm draw -> NO-READ" % kind)
        continue
    if kind == "cold":
        cs = med([r[1].get("sustained_agg_tps") for r in c])
        es = med([r[1].get("sustained_agg_tps") for r in e])
        ct = med([r[1].get("ttft_mean_s") for r in c])
        et = med([r[1].get("ttft_mean_s") for r in e])
        if cs and es:
            res.append("COLD SUST control=%.1f arm=%.1f delta=%+.2f%% bar: arm >= %.1f"
                       % (cs, es, 100.0 * (es - cs) / cs, SUST_FLOOR))
        if ct and et:
            res.append("COLD TTFT control=%.2f s arm=%.2f s bar: arm <= %.2f s"
                       % (ct, et, TTFT_CEIL))
    else:
        ca = med([r[1].get("acc_window_len") for r in c])
        ea = med([r[1].get("acc_window_len") for r in e])
        res.append("N7 acceptance control=%s arm=%s: judge cycle ms only at matched"
                   " tok/cycle %.1f-%.1f" % (ca, ea, TPC_LO, TPC_HI))
        for lbl, draws in (("control", c), ("arm", e)):
            for name, row in draws:
                acc = row.get("acc_window_len")
                cyc, span = plateau(row)
                if cyc:
                    tpc = 7 * acc if acc else None
                    note = "" if (tpc and TPC_LO <= tpc <= TPC_HI) else " (off control band, report only)"
                    res.append("  n7 %s %s: cycle %.2f ms over %.1fs at %s tok/cycle%s"
                               % (lbl, name, cyc, span,
                                  "%.1f" % tpc if tpc else "NA", note))
                else:
                    res.append("  n7 %s %s: no qualifying plateau -> NO-READ" % (lbl, name))
    for lbl, draws in (("control", c), ("arm", e)):
        for name, row in draws:
            bg = (row.get("bg_drafts_pre") or 0) + (row.get("bg_drafts_post") or 0)
            res.append("  %s %s %s: match=%s bg=%.0f preempts=%.0f accwin=%s"
                       % (kind, lbl, name, row.get("tail_match_frac"), bg,
                          row.get("preemptions") or 0, row.get("acc_window_len")))
res.append("Guards: any draw with bg>0, preempts>0, or match below 1.0 is not a read.")
res.append("Gate snapshots are in gates.log; BOOTMARK-SAME=no voids the campaign.")
print("\n".join(res))
print("This compares a candidate boot against a same-tree control. It certifies")
print("nothing and changes no shipped default. That call is the owner's.")
PYEOF
st VERDICT 0 "written"

{
  echo
  echo "===== 9.x FINAL STATUS, read-only ====="
  "$CLI" status 2>&1
  echo "TS=$(now)"
} >> "$RESULT" 2>&1
st CAMPAIGN-END 0 "ok"
log "campaign complete"
