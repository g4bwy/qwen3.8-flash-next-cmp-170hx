#!/usr/bin/env bash
# 0042 E2: does PP partition 13,12,12,11 still deserve to be the value. Owner fires it.
# sicko:keep Multi-phase sequences that touch the service live on the box and are
# sicko:keep fired through ssh-detached-run, so this script is nobody's child. The -l is
# sicko:keep required, because a non-login shell on this box lacks PATH for git, curl,
# sicko:keep systemctl, sha256sum, realpath, timeout and nvidia-smi (OPS-AGENT Access):
# sicko:keep   ssh-detached-run --host vllm@10.0.3.245 -- \
# sicko:keep     bash -lc /home/vllm/stacks/qwen38-fn/logs/0042-pp-partition.sh
# Re-running skips phases marked DONE.
#   bash 0042-pp-partition.sh --plan                 print the plan, change nothing
#   bash 0042-pp-partition.sh --control              record the live boot split, no reboot
#   bash 0042-pp-partition.sh                        the campaign: candidate boot, back
#   bash 0042-pp-partition.sh 11,13,12,12            candidate partition, default 12,12,12,12
# sicko:keep Reboots here are `deploy <head> --no-git` only. The live boot runs the
# sicko:keep Rust frontend, which holds vllm/vllm/vllm-rs open, so a --wheel install
# sicko:keep from a running boot dies on Text file busy.
# sicko:keep No qwen38-fn stop, start, or rollback, and no systemctl unit control verb.
# sicko:keep Change surface: the box serve script and one systemd user drop-in. The
# sicko:keep repo serve script now exports VLLM_PP_LAYER_PARTITION in the ${VAR:-default}
# sicko:keep form, so a preset in the unit environment wins and the shipped default holds
# sicko:keep when nothing is set. The box copy still carries the old unconditional line,
# sicko:keep so phase 1 syncs it from the reviewed repo copy and phase 2 carries the
# sicko:keep candidate in the drop-in. The sync also closes the existing comment-only
# sicko:keep drift between box and repo for the campaign window. Keeping it closed after
# sicko:keep the campaign is a separate owner call, since the trap restores the box bytes.
# sicko:keep OPS-AGENT drop-in rule: a leftover drop-in means the next boot carries
# sicko:keep experiment flags. Both the drop-in file and the directory this run created
# sicko:keep are removed with a daemon-reload before the restore deploy, and the end of
# sicko:keep the run asserts the directory holds nothing it left behind. Both changed
# sicko:keep files are backed up whole, sha256-checked before and after, and restored in
# sicko:keep the trap on EXIT and ERR; INT, TERM and HUP rescue then exit 143; and in the
# sicko:keep planned cleanup path. A --control run installs no trap at all.
# sicko:keep systemctl verbs here are read-only show plus the daemon-reload the drop-in
# sicko:keep rule requires.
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
DROPIN=$DROPIN_DIR/0042-partition.conf

OUT=$ROOT/logs/0042-ppart
RESULT=$OUT/RESULT.txt
STATUS=$OUT/STATUS.tsv

EXP_HEAD=e814cd0a264efc1124a80013251a5fcece042fda
EXP_TREE=286b4172a7afe016e34016b4c63a45f29b679549
EXP_BANNER='version 0.36.0rc1.dev331+ge814cd0a2'
# sicko:keep E2 changes the serve sha from EXP_SERVE_SHA to REPO_SERVE_SHA for its
# sicko:keep window, so a clean lane can legitimately carry either one, and the restore
# sicko:keep target is the bytes this run found, recorded at sync time.
EXP_SERVE_SHA=82d9ff4fdf713ae3f4b11d9d411a6c983adbb9a9e22ad511049401445460a2e0
REPO_SERVE_SHA=56aaa82a710d9e14b39f102feee3e0893e1420542a0acdc9ca9519b5fa402d57
SHIPPED_PARTITION=13,12,12,11
EXP_RETENTION=0
LAYER_TOTAL=48
REQUIRED_BINS='git curl systemctl sha256sum realpath timeout nvidia-smi'
ALLOWED_OLD='export VLLM_PP_LAYER_PARTITION=13,12,12,11'
ALLOWED_NEW='export VLLM_PP_LAYER_PARTITION="${VLLM_PP_LAYER_PARTITION:-13,12,12,11}"'
CLAIM_SHIPPED='MTP drafter scores a 49508-token draft vocabulary'
CANDIDATE=${1:-12,12,12,12}

POOL_SHIPPED=5373134
POOL_BAR=5426865           # POOL_SHIPPED * 1.01
POOL_RESIDENT6=6000000     # a sixth 1M resident is +11.67%
# sicko:keep E1 holds 3011xx-3015xx and E3 owns 302101 and 302201. A 100-fill draw at
# sicko:keep 303101 seeds up to 303201, so the redraw slot sits a further 100 above it.
SALT_COLD=303101
SALT_COLD_X=303301
BACKUP=$OUT/serve-4x-1m.sh.shipped
SERVE_SHA_RECORD=$OUT/serve-sha.found
REPO_SERVE=${REPO_SERVE:-$ROOT/logs/0042-serve-4x-1m.sh.repo}
# sicko:keep E3's artifact paths, read from 0042-draft-head-ab.sh ARTIFACT and OFFNAME.
ENVFILE=$ROOT/env
E3_ARTIFACT=mtp_draft_vocab_ids.pt
E3_OFFNAME=mtp_draft_vocab_ids.pt.0042-off

case "$CANDIDATE" in
  --plan|--control) CANDIDATE=12,12,12,12 ;;
esac
CONTROL=0
if [ "${1:-}" = "--control" ]; then CONTROL=1; fi
IFS=',' read -r -a PF <<< "$CANDIDATE"
psum=0
pf_ok=1
[ "${#PF[@]}" = 4 ] || pf_ok=0
for p in "${PF[@]}"; do
  case "$p" in
    ''|*[!0-9]*) pf_ok=0 ;;
    *) psum=$((psum + p)) ;;
  esac
done
if [ "$pf_ok" != 1 ] || [ "$psum" != "$LAYER_TOTAL" ]; then
  echo "partition must be four comma-separated counts summing to $LAYER_TOTAL layers"
  echo "  got '$CANDIDATE': ${#PF[@]} fields summing to $psum"
  echo "  A candidate with the wrong shape dies inside the engine and costs a reboot."
  exit 1
fi

if [ "${1:-}" = "--plan" ]; then
  echo "E2 PP partition, plan only, nothing fired. Candidate: $CANDIDATE"
  echo "  phase 0  identity gate (both serve shas, drop-in ownership, live partition in"
  echo "           /proc, arm A claim line) + bootmark + the shipped split reads"
  echo "  phase 1  sync $SERVE from $REPO_SERVE: whole-file backup, sha256 and line"
  echo "           counts before and after, and a diff limited to comment lines plus the"
  echo "           one partition line, so a surprise stops it before any reboot"
  echo "  phase 2  drop-in $DROPIN with Environment=VLLM_PP_LAYER_PARTITION=$CANDIDATE,"
  echo "           directory created only if absent, systemctl --user daemon-reload"
  echo "  phase 3  deploy $EXP_HEAD --no-git --timeout 900, boot gates, split reads,"
  echo "           partition proven from /proc of the four workers"
  echo "  phase 4  one cold 988k sanity draw at salt $SALT_COLD (report only),"
  echo "           redraw slot $SALT_COLD_X"
  echo "  reads    one boot gives one pool figure, four per-rank weight lines, one"
  echo "           rank's Available KV cache memory line, and the per-card nvidia-smi"
  echo "           used figures. Per-stage available memory is not observable at INFO."
  echo "  phase 5  drop-in removed and reloaded, serve script restored from backup and"
  echo "           sha-asserted, one more --no-git boot, shipped assertions with the"
  echo "           worker env compared to the phase 0 baseline, pool back at $POOL_SHIPPED"
  echo "  bars     pool >= $POOL_BAR tokens to be interesting,"
  echo "           pool >= $POOL_RESIDENT6 to admit a sixth 1M resident"
  echo "  falsifier of the PP0-binds model: pool within 1% while the binding stage's"
  echo "           used-minus-weights gap over the slackest stage does not narrow"
  echo "  boots    2.  minutes about 25."
  for f in "$GATE" "$VENV_PY" "$BENCH/bench.py" "$CLI" "$SERVE" "$REPO_SERVE"; do
    [ -e "$f" ] && echo "  OK   $f" || echo "  MISS $f"
  done
  if [ -s "$REPO_SERVE" ]; then
    echo "  REPO_STAGE_SHA=$(sha256sum "$REPO_SERVE" | cut -d' ' -f1)"
    echo "  REPO_STAGE_WANT=$REPO_SERVE_SHA"
  else
    echo "  stage the reviewed copy first:"
    echo "    scp patchset-qwen38-pp/serve-4x-1m.sh vllm@10.0.3.245:$REPO_SERVE"
  fi
  exit 0
fi

mkdir -p "$OUT"
now() { date -u +%Y%m%dT%H%M%SZ; }
epoch() { date -u +%s; }
log() { printf '%s %s\n' "$(now)" "$*" | tee -a "$OUT/campaign.log"; }
st() { printf '%s\t%s\t%s\n' "$1" "$2" "${3:-}" >> "$STATUS"; log "STATUS $1 rc=$2 ${3:-}"; }
donep() { [ -f "$OUT/DONE-$1" ]; }
markdone() { sync; : > "$OUT/DONE-$1"; }
serve_sha() { sha256sum "$SERVE" | cut -d' ' -f1; }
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
      echo "OWNER ACTION: the drop-in and the synced serve script may still be in place."
      echo "Compare $(serve_sha) with $EXP_SERVE_SHA or $REPO_SERVE_SHA before doing anything else."
    } > "$OUT/ABORTED.txt"
    st ABORTED-RESTART 3 "bootmark changed"
    exit 3
  fi
}

# tree_env PATTERN lists matching environ entries of the MainPID and its direct children,
# the level that carries the serving environment; the depth-2 workers run on a scrubbed
# environment and carry none of the campaign keys (read from /proc on the live tree).
tree_env() {
  local pat=$1
  local p
  for p in "$(boot_pid)" $(proc_children "$(boot_pid)"); do
    tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -E "$pat" | sed "s|^|pid=$p |"
  done
  return 0
}

envsig() { tree_env "$1" | sed 's/^pid=[0-9]* //' | sort -u | tr '\n' ' '; }

# keysig KEY... prints KEY=value once per named key from the serving tree, KEY=<absent>
# when no process carries it and KEY=<conflict> when the carriers disagree, so an absent
# key is a defined string that an empty read can never match.
keysig() {
  local k vals
  for k in "$@"; do
    vals=$(tree_env "^$k=" | sed "s/^[^ ]* $k=//" | sort -u)
    case $vals in
      '') printf '%s=<absent> ' "$k" ;;
      *$'\n'*) printf '%s=<conflict> ' "$k" ;;
      *) printf '%s=%s ' "$k" "$vals" ;;
    esac
  done
}

# proc_comm PID prints the kernel comm of PID.
# sicko:keep The kernel caps comm at 15 characters, so a worker reads VLLM::Worker_PP with
# sicko:keep its rank digit cut off, which is why the rank id is taken from cmdline.
proc_comm() { sed -n 's/^[0-9]* (\([^)]*\)).*/\1/p' "/proc/$1/stat" 2>/dev/null; }

# proc_children PID prints the child pids of PID, gathered across its threads.
proc_children() { cat /proc/"$1"/task/*/"children" 2>/dev/null | tr ' ' '\n'; }

# serving_workers prints one "pid rank" line per live pipeline-parallel worker. The
# serving pid spawns VLLM::EngineCore and EngineCore spawns the workers, so a worker sits
# two levels down and a VLLM:: process with no rank id is not counted.
serving_workers() {
  local k w rk
  for k in $(proc_children "$(boot_pid)"); do
    for w in $(proc_children "$k"); do
      case "$(proc_comm "$w")" in
        VLLM::Worker*) ;;
        *) continue ;;
      esac
      rk=$(tr '\0' '\n' < "/proc/$w/cmdline" 2>/dev/null | sed -n '1p' \
           | sed -n 's/^VLLM::Worker_PP\([0-9][0-9]*\).*/\1/p')
      [ -n "$rk" ] && echo "$w $rk"
    done
  done
  return 0
}

# worker_pid_count prints how many distinct worker pids are running.
worker_pid_count() { serving_workers | sed -n 's/ .*//p' | sort -u | wc -l | tr -d ' '; }

# worker_rank_count prints how many distinct rank numbers the running workers carry.
worker_rank_count() { serving_workers | sed -n 's/^[0-9]* //p' | sort -nu | wc -l | tr -d ' '; }

# worker_rank_ids prints the distinct rank numbers of the running workers on one line.
worker_rank_ids() {
  serving_workers | sed -n 's/^[0-9]* //p' | sort -nu | tr '\n' ',' | sed 's/,$//'
}

# partition_env prints one "pid value" line per serving-tree process carrying
# VLLM_PP_LAYER_PARTITION. The workers do not inherit it: EngineCore starts from a
# scrubbed environment and the workers are its children. The serving pid and its direct
# children do carry it, so that is where the live geometry is readable.
partition_env() { tree_env '^VLLM_PP_LAYER_PARTITION=' | sed 's/^pid=\([0-9]*\) VLLM_PP_LAYER_PARTITION=/\1 /'; }

# partition_values_live prints the distinct partition values in the serving tree joined by
# spaces. Two values on one line means the tree disagrees with itself.
partition_values_live() {
  partition_env | sed -n 's/^[0-9]* //p' | sort -u | tr '\n' ' ' | sed 's/ $//'
}

# retention_live prints the running engine's prefix_cache_retention_interval.
# sicko:keep This base logs that key nowhere: the serve script passes 0, 0 is the vLLM
# sicko:keep default, and the non-default args dump skips defaults, so the only observable
# sicko:keep is the cache_config_info label on /metrics.
retention_live() {
  timeout 60 curl -s "$URL/metrics" \
    | grep -m1 -o 'prefix_cache_retention_interval="[0-9]*"' \
    | sed -n 's/.*"\([0-9]*\)"/\1/p' || true
}

# extensible_live prints the running engine's enable_extensible_kv_cache label value.
extensible_live() {
  timeout 60 curl -s "$URL/metrics" \
    | grep -m1 -o 'enable_extensible_kv_cache="[A-Za-z]*"' \
    | sed -n 's/.*"\([A-Za-z]*\)"/\1/p' || true
}

partition_in_effect() { partition_env; }

# sicko:keep The workers carry no copy of the variable, so this is one test with two
# sicko:keep readings: the split as the serving tree holds it, and the worker count as the
# sicko:keep process table proves it.
# partition_rank_count VALUE prints the number of distinct serving worker pids when the
# partition the serving tree carries is exactly VALUE, and 0 otherwise.
partition_rank_count() {
  local want=$1 n v
  n=$(worker_pid_count)
  v=$(partition_values_live)
  if [ "$v" = "$want" ] && [ "$n" != 0 ]; then
    printf '%s' "$n"
  else
    printf '0'
  fi
}

sha_of() { sha256sum "$1" | cut -d' ' -f1; }
lines_of() { wc -l < "$1" | tr -d ' '; }
# parse_model_dir ENVFILE prints MODEL without the export keyword or the quotes.
parse_model_dir() {
  sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}MODEL=//p' "$1" 2>/dev/null | sed -n '$p' | tr -d "\"'"
}

# sicko:keep Two shas are accepted as the shipped serve script: the box copy
# sicko:keep EXP_SERVE_SHA and the reviewed repo copy REPO_SERVE_SHA. E2 swaps one for
# sicko:keep the other inside its own window, and the owner may ship the reviewed copy
# sicko:keep for real, which leaves the lane on it. Every pin below takes either value.
serve_sha_accepted() {
  case "$1" in
    "$EXP_SERVE_SHA"|"$REPO_SERVE_SHA") return 0 ;;
    *) return 1 ;;
  esac
}

# restore_serve_sha prints the serve sha the restore has to put back.
restore_serve_sha() {
  if [ -s "$SERVE_SHA_RECORD" ]; then
    cat "$SERVE_SHA_RECORD"
  else
    printf '%s' "$EXP_SERVE_SHA"
  fi
}

# sicko:keep code_stage drops comment and blank lines, so the sync gate compares code
# sicko:keep only. The reviewed drift between the two serve copies is comment-only.
code_stage() { grep -vE '^[[:space:]]*(#|$)' "$1"; }

# split_reads LABEL WANT writes the split evidence for one boot window and prints the
# partition the serving tree holds, which is the only live proof of the split.
split_reads() {
  local label=$1 want=$2 W=$OUT/boot-window-"$1".log ranks n_workers n_rids n_rid_list
  ranks=$(partition_rank_count "$want")
  n_workers=$(worker_pid_count)
  n_rids=$(worker_rank_count)
  n_rid_list=$(worker_rank_ids)
  {
    echo "===== SPLIT $label (the pool figure is the result, the layer split is the explanation) ====="
    echo "POOL=$(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$W")"
    echo "CONC=$(grep -m1 -o 'Maximum concurrency for [0-9,]* tokens per request: [0-9.]*x' "$W")"
    echo "BLOCKS=$(curl -s "$URL/metrics" | grep -m1 -o 'num_gpu_blocks="[0-9]*"')"
    echo "TOKENS=$(curl -s "$URL/metrics" | grep -m1 -o 'kv_cache_size_tokens="[0-9]*"')"
    echo "CONCXLABEL=$(curl -s "$URL/metrics" | grep -m1 -o 'kv_cache_max_concurrency="[0-9.]*"')"
    echo "UTIL=$(curl -s "$URL/metrics" | grep -m1 -o 'gpu_memory_utilization="[0-9.]*"')"
    echo "EXTENSIBLE=$(extensible_live)"
    echo "GROUPS=$(grep -m1 -o 'kv cache group sizes ([0-9, ]*)' "$W")"
    echo "LCM=$(grep -m1 -o 'kv lcm block sizes [0-9]*' "$W")"
    echo "AVAIL_KV=$(grep -o 'Available KV cache memory: [0-9.]* GiB' "$W")"
    echo "AVAIL_KV_LINES=$(grep -c 'Available KV cache memory' "$W") (one rank's number)"
    # sicko:keep gpu_worker.py logs that line with info_once, so one boot yields one
    # sicko:keep rank's available memory, not four. The per-stage profile detail is
    # sicko:keep DEBUG-only, and the transient-floor line is not logged at INFO on
    # sicko:keep this base, so no such record line is printed here.
    # sicko:keep What one boot does give at INFO is the pool figure, the four
    # sicko:keep per-rank weight lines, and the per-card used figures from nvidia-smi.
    echo "--- per-rank weights, rank label is the Worker_PP prefix ---"
    grep -oE '\(Worker_PP[0-9][^)]*\)[^(]*Model loading took [0-9.]+ GiB memory and [0-9.]+ seconds' "$W"
    grep -o 'Model loading took [0-9.]* GiB memory and [0-9.]* seconds' "$W"
    echo "--- device memory per card, and the pid on each card ---"
    nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
    echo "--- the split the serving tree carries, and the workers the engine spawned ---"
    partition_env
    echo "WORKER_PIDS_ON_$label=$n_workers DISTINCT_RANK_IDS=$n_rids [$n_rid_list]"
    echo "PARTITION_RANKS_ON_$label=$ranks of 4 want $want"
    if [ "$ranks" != 4 ]; then
      echo "SPLIT-UNPROVEN $label: $ranks of 4 serving workers are running, or the"
      echo "SPLIT-UNPROVEN $label: serving tree does not carry $want. See the reads above."
    fi
  } >> "$RESULT" 2>&1
  return 0
}

[ -x "$VENV_PY" ] || { echo "no venv python at $VENV_PY"; exit 4; }
[ -f "$GATE" ] || {
  echo "OWNER ACTION: scp the idle gate tool to the box first:"
  echo "  scp ~/.local/share/toolsmith/tools/bin/vllm-cell-gate vllm@10.0.3.245:$GATE"
  exit 4; }
[ -x "$CLI" ] || { echo "no CLI at $CLI"; exit 4; }

identity_fail=""
SYNCED=0
RESTORED=0
DROPIN_ACTIVE=0
DROPIN_CREATED=0
RESCUED=0     # the rescue has acted, so a second trap must not act again

# reload_unit WHY runs the daemon-reload and records how the unit sees itself.
reload_unit() {
  local why=$1 rc
  systemctl --user daemon-reload > "$OUT/daemon-reload-$why-$(now).log" 2>&1
  rc=$?
  {
    echo "TS=$(now) DAEMON-RELOAD($why) rc=$rc"
    echo "UNIT_ENV=$(systemctl --user show -p Environment qwen38-fn.service)"
    echo "UNIT_DROPIN_PATHS=$(systemctl --user show -p DropInPaths qwen38-fn.service)"
  } >> "$RESULT" 2>&1
  st RELOAD-$why "$rc" ""
  return "$rc"
}

# remove_dropin takes back this run's drop-in and the directory it created, reloads,
# and keeps the conf as an artifact instead of deleting it outright.
remove_dropin() {
  local touched=0
  if [ -e "$DROPIN" ]; then
    if [ "$DROPIN_ACTIVE" != 1 ] && [ "$DROPIN_CREATED" != 1 ]; then
      echo "OWNER ACTION: CRITICAL, $DROPIN exists and this run did not create it. Left alone." >> "$OUT/ABORTED.txt"
      return 1
    fi
    mv "$DROPIN" "$OUT/$(basename "$DROPIN").removed-$(now)" \
      || { echo "OWNER ACTION: CRITICAL, $DROPIN could not be moved out." >> "$OUT/ABORTED.txt"; return 1; }
    touched=1
    log "cleanup: drop-in removed"
  fi
  if [ "$DROPIN_CREATED" = 1 ] && [ -d "$DROPIN_DIR" ]; then
    rmdir "$DROPIN_DIR" 2>/dev/null \
      || log "cleanup: rmdir refused, dir holds $(ls -A "$DROPIN_DIR" | tr '\n' ' ')"
    touched=1
  fi
  DROPIN_ACTIVE=0
  if [ "$touched" = 1 ]; then
    reload_unit remove
  fi
  return 0
}

restore_serve() {
  [ "$SYNCED" = 1 ] || return 0
  [ "$RESTORED" = 1 ] && return 0
  if [ ! -s "$BACKUP" ]; then
    echo "OWNER ACTION: CRITICAL, there is no backup at $BACKUP to restore from." >> "$OUT/ABORTED.txt"
    return 1
  fi
  cat "$BACKUP" > "$SERVE"
  if [ "$(serve_sha)" != "$(restore_serve_sha)" ]; then
    {
      echo "OWNER ACTION: CRITICAL, the restore copy does not match the sha found at start."
      echo "  seen  $(serve_sha)"
      echo "  want  $(restore_serve_sha)"
      echo "  backup $BACKUP"
      echo "  record $SERVE_SHA_RECORD"
    } >> "$OUT/ABORTED.txt"
    return 1
  fi
  RESTORED=1
  SYNCED=0
  log "cleanup: serve script restored to the bytes found at start, sha=$(serve_sha)"
  return 0
}

restore_all() {
  if [ "$SYNCED" != 1 ] && [ "$DROPIN_ACTIVE" != 1 ] && [ ! -e "$DROPIN" ]; then
    return 0
  fi
  # Armed here, not in the caller, so an inert call leaves a later rescue possible.
  RESCUED=1
  if ! remove_dropin; then
    return 1
  fi
  if ! restore_serve; then
    return 1
  fi
  rm -f "$OUT/DONE-sync" "$OUT/DONE-dropin" "$OUT/DONE-boot-candidate" "$OUT/DONE-cell" "$OUT/DONE-restore"
  "$CLI" deploy "$EXP_HEAD" --no-git --timeout 900 > "$OUT/deploy-trap.log" 2>&1
  log "TRAP return deploy rc=$?"
  {
    echo "OWNER ACTION: the campaign died after changing box state. The trap removed the"
    echo "drop-in, restored the shipped serve script, and re-deployed it with --no-git."
    echo "Verify the boot before traffic: pool $POOL_SHIPPED and four ranks carrying"
    echo "$SHIPPED_PARTITION in its environment and four distinct VLLM::Worker_PP ranks."
  } >> "$OUT/ABORTED.txt"
  return 0
}

cleanup() {
  local rc=$?
  # A signal handler rescues then exits, so the EXIT trap reaches cleanup a second time.
  [ "$RESCUED" = 1 ] && return $rc
  restore_all >/dev/null 2>&1
  return $rc
}

# The rescue has to cover the resume flags and the identity gate below it.
rearm_rescue() { RESCUED=0; }
if [ "$CONTROL" != 1 ]; then
  # sicko:keep A read must never be able to reboot the box, so --control gets no trap.
  trap cleanup EXIT
  trap 'cleanup; rearm_rescue' ERR
  trap 'cleanup; exit 143' INT TERM HUP
fi

# sicko:keep A finished run clears every marker below, so markers alongside a finished
# sicko:keep verdict belong to an earlier campaign. Phase 0 overwrites $RESULT, so a
# sicko:keep resume there would publish that campaign's verdict as this run's.
if ls "$OUT"/DONE-* >/dev/null 2>&1 \
   && grep -q '===== 7 FINAL STATUS' "$RESULT" 2>/dev/null \
   && [ "$(grep -F CAMPAIGN-END "$STATUS" 2>/dev/null | tail -n1 | cut -f1,2)" = "$(printf 'CAMPAIGN-END\t0')" ]; then
  {
    echo "OWNER ACTION: this directory holds DONE markers from a finished campaign."
    echo "  markers $(ls "$OUT"/DONE-* | tr '\n' ' ')"
    echo "  phase 0 overwrites $RESULT, so that verdict would read as this run's."
    echo "Re-fire into a clean directory:"
    echo "  mv $OUT $OUT.archived-$(now)"
  } >> "$RESULT"
  log "ABORT: markers from a finished campaign in $OUT"
  st ABORT 2 "dirty dir from a finished run"
  exit 2
fi

CN=$(banner_line | cut -d: -f1)
sed -n "${CN},\$p" "$LOG" > "$OUT/boot-window-control.log" 2>/dev/null

# A resumed run already moved box state, so the phase it stopped in decides which
# serve-script content is legitimate and whose drop-in the directory may hold.
SERVE_WANT="shipped $EXP_SERVE_SHA or reviewed $REPO_SERVE_SHA"
if donep sync; then
  SERVE_WANT="$REPO_SERVE_SHA"
  SYNCED=1
fi
DROPIN_OURS=0
if donep dropin; then
  if [ "$(ls -A "$DROPIN_DIR" 2>/dev/null | tr '\n' ' ')" = "$(basename "$DROPIN") " ]; then
    DROPIN_OURS=1
    DROPIN_ACTIVE=1
    DROPIN_CREATED=1
  fi
fi

if [ "$SYNCED" = 1 ]; then
  [ "$(serve_sha)" = "$REPO_SERVE_SHA" ] || identity_fail="$identity_fail SERVE_SHA"
else
  serve_sha_accepted "$(serve_sha)" || identity_fail="$identity_fail SERVE_SHA"
fi
[ "$(git -C "$ROOT/vllm" rev-parse HEAD)" = "$EXP_HEAD" ] || identity_fail="$identity_fail HEAD"
[ "$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')" = "$EXP_TREE" ] || identity_fail="$identity_fail TREE"
banner_line | grep -q "$EXP_BANNER" || identity_fail="$identity_fail BANNER"
[ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")" = 200 ] || identity_fail="$identity_fail HEALTH"
# sicko:keep A boot with no arm A claim line is the draft-head campaign's arm B, so an
# interrupted 0042-draft-head run stops here instead of becoming this run's control.
[ "$(grep -cF "$CLAIM_SHIPPED" "$OUT/boot-window-control.log")" -ge 1 ] \
  || identity_fail="$identity_fail ARM_A_CLAIM_ABSENT"
LIVE_RANKS_WANT="$SHIPPED_PARTITION"
if donep boot-candidate; then
  LIVE_RANKS_WANT="$CANDIDATE"
fi
LIVE_RANKS=$(partition_rank_count "$LIVE_RANKS_WANT")
[ "$LIVE_RANKS" = 4 ] || identity_fail="$identity_fail PARTITION_RANKS_${LIVE_RANKS}_OF_4"
for b in $REQUIRED_BINS; do
  command -v "$b" >/dev/null || identity_fail="$identity_fail NO_BIN_$b"
done
if [ -e "$DROPIN_DIR" ] && [ "$DROPIN_OURS" != 1 ]; then
  echo "PREFLIGHT-FAIL: a drop-in dir is already present: $(ls -lA "$DROPIN_DIR")" >> "$OUT/IDENTITY.txt"
  identity_fail="$identity_fail DROPIN_DIR_PRESENT"
fi
# sicko:keep E3 renames its artifact on disk only, so the arm A claim line of this boot
# sicko:keep says nothing about it. That name present means E3 died between the rename and
# sicko:keep its return boot, so E2 must not read this lane as the shipped one.
E3_DIR=$(parse_model_dir "$ENVFILE")
if [ -z "$E3_DIR" ]; then
  identity_fail="$identity_fail E3_MODEL_DIR_UNREADABLE"
elif [ -e "$E3_DIR/$E3_OFFNAME" ]; then
  identity_fail="$identity_fail E3_ARTIFACT_RENAMED"
fi

{
  echo "===== 0.1 IDENTITY (literal) ====="
  echo "TS=$(now)"
  echo "HEAD=$(git -C "$ROOT/vllm" rev-parse HEAD)"
  echo "TREE=$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')"
  echo "DIRTY=$(git -C "$ROOT/vllm" status --porcelain | wc -l)"
  echo "LAST_GOOD=$(cat "$ROOT/state/last_good" 2>/dev/null)"
  echo "BANNER=$(banner_line)"
  echo "MAINPID=$(boot_pid)"
  echo "SERVE_SHA=$(serve_sha)"
  echo "SERVE_WANT=$SERVE_WANT"
  echo "SERVE_LINES=$(lines_of "$SERVE")"
  echo "REPO_STAGE=$REPO_SERVE"
  echo "REPO_STAGE_PRESENT=$([ -s "$REPO_SERVE" ] && echo yes || echo no)"
  echo "REPO_STAGE_SHA=$([ -s "$REPO_SERVE" ] && sha_of "$REPO_SERVE" || echo absent)"
  echo "REPO_STAGE_WANT=$REPO_SERVE_SHA"
  echo "REPO_STAGE_LINES=$([ -s "$REPO_SERVE" ] && lines_of "$REPO_SERVE" || echo 0)"
  echo "DROPIN_DIR_PRESENT=$([ -e "$DROPIN_DIR" ] && echo yes || echo no)"
  echo "DROPIN_DIR_CONTENTS=$(ls -A "$DROPIN_DIR" 2>/dev/null | tr '\n' ' ')"
  echo "UNIT_ENV=$(systemctl --user show -p Environment qwen38-fn.service)"
  echo "UNIT_DROPIN_PATHS=$(systemctl --user show -p DropInPaths qwen38-fn.service)"
  echo "PARTITION_RANKS_SEEN=$LIVE_RANKS want $LIVE_RANKS_WANT"
  echo "PARTITION_VALUES_LIVE=$(partition_values_live)"
  echo "WORKER_PIDS=$(worker_pid_count) DISTINCT_RANK_IDS=$(worker_rank_count) [$(worker_rank_ids)]"
  echo "PARTITION_LINE=$(grep -n 'VLLM_PP_LAYER_PARTITION' "$SERVE")"
  echo "BIN_PATHS=$(for b in $REQUIRED_BINS; do printf '%s=%s ' "$b" "$(command -v "$b" 2>/dev/null || echo MISSING)"; done)"
  echo "UTIL_LINE=$(grep -n 'gpu-memory-utilization' "$SERVE")"
  "$CLI" status 2>&1
  /home/vllm/.local/bin/stack-switch --status 2>&1 | sed -n '1,12p'
} >> "$OUT/IDENTITY.txt" 2>&1

if [ -n "$identity_fail" ]; then
  {
    echo "IDENTITY-GATE FAIL:$identity_fail"
    echo "Seen:  $(banner_line)"
    echo "Wanted: *$EXP_BANNER  HEAD $EXP_HEAD  TREE $EXP_TREE  SERVE $SERVE_WANT"
    echo "This script changes box state, so it refuses to start on a lane it cannot"
    echo "identify. OWNER ACTION: reconcile the lane, then re-fire phase 0."
    case "$identity_fail" in
      *E3_ARTIFACT_RENAMED*|*E3_MODEL_DIR_UNREADABLE*)
        echo "OWNER ACTION: 0042-draft-head (E3) renamed its draft-head artifact to"
        echo "$E3_OFFNAME and never brought the shipped arm back, or MODEL is unreadable"
        echo "in $ENVFILE and this run cannot tell which. Either way E2 stops before any"
        echo "boot. Finish E3, or move the name back and reboot it:"
        if [ -n "$E3_DIR" ]; then
          echo "  mv \"$E3_DIR/$E3_OFFNAME\" \"$E3_DIR/$E3_ARTIFACT\" && $CLI deploy $EXP_HEAD --no-git --timeout 900"
        fi
        ;;
    esac
  } >> "$OUT/IDENTITY.txt"
  log "IDENTITY-GATE FAIL:$identity_fail"
  st IDENTITY-FAIL 2 "gate"
  exit 2
fi

N=$CN
cp "$OUT/IDENTITY.txt" "$RESULT" 2>/dev/null
if ! donep phase0; then
  {
    echo "===== 0.2 BOOT GATES, live boot (banner line $N) ====="
    echo "BLOCK3232_COUNT=$(grep -c 'Setting attention block size to 3232' "$OUT/boot-window-control.log")"
    grep -m1 -o "max_num_batched_tokens[^0-9]\{0,4\}9728" "$OUT/boot-window-control.log" || echo "MAXBATCH=ABSENT"
    grep -m1 -o "'num_speculative_tokens': 4" "$OUT/boot-window-control.log" || echo "SPEC=ABSENT"
    echo "RETENTION_METRIC=$(retention_live) want $EXP_RETENTION"
    echo "RETENTION_SERVE_FLAG=$(grep -m1 -- '--prefix-cache-retention-interval' "$SERVE" || echo ABSENT)"
    echo "ERROR_COUNT=$(grep -c ERROR "$OUT/boot-window-control.log")"
    echo "ARMS_ENV=$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)  serving-tree read, report only"
  } >> "$RESULT" 2>&1
  {
    echo "TS=$(now)"
    echo "RUST=$(keysig VLLM_USE_RUST_FRONTEND)"
    echo "ARMS=$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)"
    echo "EXTKV=$(keysig EXT_KV)"
    echo "PARTITION=$(partition_values_live)"
    echo "POOL=$(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$OUT/boot-window-control.log")"
  } > "$OUT/env-baseline.txt" 2>&1
  split_reads control "$LIVE_RANKS_WANT"
  snapshot_bootmark
  st PHASE0 0 "identity+gates+control split"
  markdone phase0
fi
if [ "$CONTROL" = 1 ]; then
  log "control-only run complete; no trap, no drop-in, no sync, no deploy issued"
  st CAMPAIGN-END 0 "control only"
  exit 0
fi

if ! donep sync; then
  {
    echo "===== 1 SYNC SERVE SCRIPT, box copy from the reviewed repo copy ====="
    echo "TS=$(now)"
    echo "BOX_BEFORE_SHA=$(serve_sha) BOX_BEFORE_LINES=$(lines_of "$SERVE") BOX_BEFORE_STATE=$(stat -c '%a %s' "$SERVE")"
    echo "The bytes this run found live in $BACKUP, sha recorded in $SERVE_SHA_RECORD."
    echo "If this run dies during the copy below, cat that file back over $SERVE before"
    echo "any boot."
  } >> "$RESULT" 2>&1
  if [ ! -s "$REPO_SERVE" ]; then
    {
      echo "SYNC-ABORT: no reviewed repo copy at $REPO_SERVE."
      echo "OWNER ACTION: stage it, then re-fire. Nothing on the box was changed."
      echo "  scp patchset-qwen38-pp/serve-4x-1m.sh vllm@10.0.3.245:$REPO_SERVE"
    } >> "$RESULT"
    st SYNC-FAIL 2 "no staged repo copy"
    exit 2
  fi
  repo_sha=$(sha_of "$REPO_SERVE")
  if [ "$repo_sha" != "$REPO_SERVE_SHA" ]; then
    {
      echo "SYNC-ABORT: the staged repo copy is not the reviewed file."
      echo "  seen  $repo_sha"
      echo "  want  $REPO_SERVE_SHA"
      echo "OWNER ACTION: re-stage the reviewed copy. Nothing on the box was changed."
    } >> "$RESULT"
    st SYNC-FAIL 2 "staged sha"
    exit 2
  fi
  cp "$SERVE" "$BACKUP"
  found_serve=$(sha_of "$BACKUP")
  if ! serve_sha_accepted "$found_serve"; then
    {
      echo "BACKUP-SHA-MISMATCH: $(sha_of "$BACKUP")"
      echo "  want  $EXP_SERVE_SHA or $REPO_SERVE_SHA"
      echo "OWNER ACTION: the file that was copied is not one of the two reviewed"
      echo "copies. Stopping before any sync. Nothing on the box was changed."
    } >> "$RESULT"
    st BACKUP-FAIL 2 "sha"
    exit 2
  fi
  printf '%s\n' "$found_serve" > "$SERVE_SHA_RECORD"
  if [ "$found_serve" = "$REPO_SERVE_SHA" ]; then
    {
      echo "===== 1 SYNC skipped, $SERVE already holds the reviewed copy ====="
      echo "TS=$(now) FOUND_SHA=$found_serve RESTORE_TARGET=$found_serve"
      echo "The serve script was not written. The drop-in below carries the candidate,"
      echo "and the restore puts these same bytes back."
    } >> "$RESULT"
    SYNCED=1
    st SYNC 0 "box already on the reviewed copy"
    markdone sync
  fi
fi

if ! donep sync; then
  box_lines=$(lines_of "$BACKUP")
  repo_lines=$(lines_of "$REPO_SERVE")
  diff -u "$BACKUP" "$REPO_SERVE" > "$OUT/serve-sync.diff" || true
  diff -u <(code_stage "$BACKUP") <(code_stage "$REPO_SERVE") > "$OUT/serve-sync-code.diff" || true
  hunks=$(grep -c '^@@' "$OUT/serve-sync.diff" || true)
  code_hunks=$(grep -c '^@@' "$OUT/serve-sync-code.diff" || true)
  all_changed=$(grep -E '^[+-]' "$OUT/serve-sync.diff" | grep -vE '^([+][+][+]|-[-][-])' || true)
  comment_changed=$(printf '%s\n' "$all_changed" | grep -cE '^[+-][[:space:]]*(#|$)' || true)
  unexpected=$(awk -v old="$ALLOWED_OLD" -v new="$ALLOWED_NEW" '
    /^[+][+][+]/ || /^-[-][-]/ { next }
    /^[+-]/ {
      body = substr($0, 2)
      if (body ~ /^[[:space:]]*(#|$)/) next
      if (substr($0, 1, 1) == "-" && body == old) next
      if (substr($0, 1, 1) == "+" && body == new) next
      print
    }' "$OUT/serve-sync.diff")
  changed=$(grep -E '^[+-]' "$OUT/serve-sync-code.diff" | grep -vE '^([+][+][+]|-[-][-])' | sort || true)
  want=$(printf -- '-%s\n+%s\n' "$ALLOWED_OLD" "$ALLOWED_NEW" | sort)
  {
    echo "BOX_LINES=$box_lines REPO_LINES=$repo_lines LINE_DELTA=$((repo_lines - box_lines))"
    echo "DIFF_HUNKS=$hunks CODE_HUNKS=$code_hunks COMMENT_OR_BLANK_LINES_CHANGED=$comment_changed"
    echo "EXPECTED_CODE_DELTA:"
    printf -- '-%s\n+%s\n' "$ALLOWED_OLD" "$ALLOWED_NEW"
    if [ -n "$unexpected" ]; then
      echo "UNEXPECTED_CHANGED_LINES:"
      printf '%s\n' "$unexpected"
    fi
  } >> "$RESULT" 2>&1
  if [ -n "$unexpected" ] || [ "$changed" != "$want" ] || [ "$code_hunks" != 1 ]; then
    {
      echo "SYNC-ABORT: the box copy and the repo copy differ beyond the reviewed comment"
      echo "drift and the one partition line. The campaign stops before any reboot and"
      echo "before any drop-in. Read $OUT/serve-sync.diff and $OUT/serve-sync-code.diff."
      echo "OWNER ACTION: reconcile the two copies, then re-fire."
    } >> "$RESULT"
    st SYNC-FAIL 2 "diff h $hunks code $code_hunks"
    exit 2
  fi
  cat "$REPO_SERVE" > "$SERVE"
  if [ "$(serve_sha)" != "$repo_sha" ] || [ "$(lines_of "$SERVE")" != "$repo_lines" ]; then
    {
      echo "SYNC-CRITICAL: the installed copy does not match the staged one."
      echo "  seen sha=$(serve_sha) lines=$(lines_of "$SERVE")"
      echo "  want sha=$repo_sha lines=$repo_lines"
      echo "Restoring the box copy from $BACKUP and issuing no reboot."
    } >> "$RESULT"
    SYNCED=1
    restore_serve
    st SYNC-CRITICAL 6 "install mismatch"
    exit 6
  fi
  if ! bash -n "$SERVE"; then
    echo "SYNC-CRITICAL: the synced serve script fails bash -n. Restoring the box copy." >> "$RESULT"
    SYNCED=1
    restore_serve
    st SYNC-CRITICAL 6 "bash -n"
    exit 6
  fi
  SYNCED=1
  {
    echo "BOX_AFTER_SHA=$(serve_sha) BOX_AFTER_LINES=$(lines_of "$SERVE") BOX_AFTER_STATE=$(stat -c '%a %s' "$SERVE")"
    grep -n 'VLLM_PP_LAYER_PARTITION' "$SERVE" || true
  } >> "$RESULT" 2>&1
  echo "===== 1 SYNC ok: $BACKUP holds the shipped bytes, sha matches =====" >> "$RESULT"
  st SYNC 0 "$repo_sha"
  markdone sync
fi

if ! donep dropin; then
  {
    echo "===== 2 DROP-IN $DROPIN ====="
    echo "TS=$(now) candidate=$CANDIDATE"
  } >> "$RESULT" 2>&1
  if [ -d "$DROPIN_DIR" ]; then
    DROPIN_CREATED=0
    echo "DIR_PREEXISTING=yes contents=$(ls -A "$DROPIN_DIR" | tr '\n' ' ')" >> "$RESULT" 2>&1
  else
    if ! mkdir -p "$DROPIN_DIR"; then
      echo "OWNER ACTION: $DROPIN_DIR could not be created." >> "$RESULT"
      st DROPIN-FAIL 2 "mkdir"
      exit 2
    fi
    DROPIN_CREATED=1
    echo "DIR_PREEXISTING=no, this run created it and removes it at the end" >> "$RESULT"
  fi
  printf '[Service]\nEnvironment=VLLM_PP_LAYER_PARTITION=%s\n' "$CANDIDATE" > "$DROPIN"
  DROPIN_ACTIVE=1
  if ! grep -qxF "Environment=VLLM_PP_LAYER_PARTITION=$CANDIDATE" "$DROPIN"; then
    echo "DROPIN-FAIL: the file written is not the intended one." >> "$RESULT"
    st DROPIN-FAIL 2 "content"
    exit 2
  fi
  {
    cat "$DROPIN"
    echo "LIVE_RANKS_ON_CANDIDATE=$(partition_rank_count "$CANDIDATE") (0 is correct: the boot predates the drop-in)"
  } >> "$RESULT" 2>&1
  if ! reload_unit create; then
    echo "OWNER ACTION: daemon-reload failed after writing the drop-in." >> "$RESULT"
    st DROPIN-FAIL 2 "reload"
    exit 2
  fi
  st DROPIN 0 "$CANDIDATE"
  markdone dropin
fi

# reboot LABEL WANT: deploy --no-git, re-assert HEAD, tree, banner, the boot gates, and
# the partition the serving tree carries and the distinct worker pids, both read in /proc.
reboot() {
  local label=$1 want=$2 t0 t1 rc N2 W ok=1 ranks loads ret_live n_workers n_rid_list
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
    echo "SERVE_SHA=$(serve_sha)"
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
  ret_live=$(retention_live)
  [ "$ret_live" = "$EXP_RETENTION" ] \
    || { ok=0; echo "GATE-FAIL RETENTION_METRIC_${ret_live:-none}_WANT_$EXP_RETENTION" >> "$RESULT"; }
  grep -q 'kv lcm block sizes 3232' "$W" || { ok=0; echo "GATE-FAIL LCM" >> "$RESULT"; }
  grep -q 'kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)' "$W" || { ok=0; echo "WARN GROUPS-MOVED" >> "$RESULT"; }
  [ "$(grep -c ERROR "$W")" = 0 ] || { ok=0; echo "GATE-FAIL ERRORS" >> "$RESULT"; }
  [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")" = 200 ] || { ok=0; echo "GATE-FAIL HEALTH" >> "$RESULT"; }
  # sicko:keep A drop-in reaches the engine only if the serve script lets a preset through.
  # sicko:keep The environment of the live serving tree is the proof; the drop-in file is not.
  ranks=$(partition_rank_count "$want")
  n_workers=$(worker_pid_count)
  n_rid_list=$(worker_rank_ids)
  loads=$(grep -c 'Model loading took' "$W")
  {
    echo "PARTITION_RANKS_ON_$label=$ranks of 4 want $want"
    echo "WORKER_PIDS_ON_$label=$n_workers DISTINCT_RANK_IDS_ON_$label=[$n_rid_list]"
    echo "--- the split the serving tree carries, and which processes carry it ---"
    partition_env
    echo "LOAD_LINES_$label=$loads"
  } >> "$RESULT" 2>&1
  [ "$ranks" = 4 ] || { ok=0; echo "GATE-FAIL PARTITION_ENV $ranks of 4 want $want" >> "$RESULT"; }
  [ "$loads" = 4 ] || { ok=0; echo "GATE-FAIL LOADLINES $loads of 4" >> "$RESULT"; }
  # sicko:keep At 48 layers and PP=4 the engine's own default split is 12,12,12,12, which
  # sicko:keep is this campaign's usual candidate, so a pool gain cannot tell an applied
  # sicko:keep candidate from a dropped one. The serving tree environment read above is the
  # sicko:keep discriminator, and it is a gate, not a report line. It cannot catch a split
  # sicko:keep the engine computed after the workers started, so the default-split line
  # sicko:keep below stays a note, and LOADLINES is the per-rank cross-check.
  if grep -q 'Hidden layers were unevenly partitioned' "$W"; then
    echo "NOTE DEFAULT-SPLIT unproven literal, never seen on this lane: the engine logged its own default partition, so no explicit value reached it" >> "$RESULT"
  else
    echo "DEFAULT_SPLIT_LINE=absent, the expected reading when the preset is honoured; unproven on this lane, record only, never a gate" >> "$RESULT"
  fi
  if [ "$ok" != 1 ]; then
    st BOOTGATE-$label 4 "gates off, do not measure"
    return 1
  fi
  snapshot_bootmark
  st BOOT-$label 0 "wall=$((t1 - t0))s"
  return 0
}

if ! donep boot-candidate; then
  if ! reboot candidate "$CANDIDATE"; then
    {
      echo "OWNER ACTION: the candidate partition did not boot clean. The trap removed"
      echo "the drop-in, restored the shipped serve script, and re-deployed it. Read"
      echo "$OUT/deploy-candidate.log and $ROOT/logs/failed-*.log and classify the first"
      echo "traceback before retrying. Do not re-run the same candidate blind."
    } >> "$RESULT"
    st CAMPAIGN-END 4 "candidate boot failed"
    exit 4
  fi
  split_reads candidate "$CANDIDATE"
  markdone boot-candidate
fi

if ! donep cell; then
  gate_out=$OUT/gate-cand-cold-$SALT_COLD.log
  check_bootmark
  if ! "$VENV_PY" "$GATE" --base-url "$URL" --attempts 10 --pre-label "cand-cold-$SALT_COLD" -- \
    timeout 900 "$VENV_PY" "$BENCH/bench.py" --base-url "$URL" \
      --ctx 1000000 --fills 100 --concurrency 1 --decode 4096 \
      --cooldown 60 --warmup --salt "$SALT_COLD" --label "cand-cold988-$SALT_COLD" \
      --json "$OUT/cand-cold-$SALT_COLD.json" > "$gate_out" 2>&1
  then rc=1; else rc=0; fi
  grep -E '^(SUMMARY|BOOTMARK_DIFF|GATE_FAIL)' "$gate_out" >> "$OUT/gates.log" 2>/dev/null || true
  if grep -q 'BOOTMARK-SAME=no' "$gate_out"; then
    echo "OWNER ACTION: the boot changed under the sanity cell. The cell is void." >> "$OUT/ABORTED.txt"
    st CELL-BOOTMARK 3 "restart under cell"
  else
    {
      echo
      echo "===== 4 CANDIDATE COLD 988k salt $SALT_COLD (rc $rc), sanity only ====="
      echo "redraw slot on a fresh boot: $SALT_COLD_X"
      grep -E '^\| 100|cycle_int|WARNING' "$gate_out" 2>/dev/null || true
      grep -E '^SUMMARY' "$gate_out" 2>/dev/null || true
    } >> "$RESULT"
    st CELL-COLD $rc "report only"
  fi
  markdone cell
fi

if ! donep restore; then
  log "phase 5: drop-in out, box serve script back, one --no-git boot"
  rm -f "$OUT/DONE-boot-candidate" "$OUT/DONE-cell" "$OUT/DONE-restore"
  if ! remove_dropin; then
    {
      echo "OWNER ACTION: CRITICAL, $DROPIN is still in place. Do not boot on top of it."
      echo "Remove it by hand, run systemctl --user daemon-reload, then re-fire this"
      echo "phase so the restore boot and its assertions run."
    } >> "$RESULT"
    st RESTORE-DROPIN 6 "drop-in still present"
    exit 6
  fi
  if ! restore_serve; then
    {
      echo "OWNER ACTION: CRITICAL. The restore copy does not match the bytes found at start."
      echo "  seen  $(serve_sha)"
      echo "  want  $(restore_serve_sha), recorded in $SERVE_SHA_RECORD"
      echo "  backup $BACKUP"
      echo "No reboot was issued from a file of unknown content. Fix the file by hand."
    } >> "$RESULT"
    RESTORED=1
    SYNCED=0   # restore_all is inert with SYNCED cleared, so the trap issues no deploy here
    st RESTORE-SHA 6 "mismatch"
    exit 6
  fi
  {
    echo "===== 5 SERVE SCRIPT RESTORED AND DROP-IN REMOVED ====="
    echo "TS=$(now) sha=$(serve_sha)"
    grep -n "VLLM_PP_LAYER_PARTITION" "$SERVE"
    echo "DROPIN_PRESENT=$([ -e "$DROPIN" ] && echo yes || echo no)"
    echo "DAEMON_RELOAD_LOGS=$(ls "$OUT"/daemon-reload-*.log 2>/dev/null | wc -l)"
  } >> "$RESULT" 2>&1
  if ! reboot shipped "$SHIPPED_PARTITION"; then
    {
      echo "OWNER ACTION: the restore boot failed its gates, and the serve script on"
      echo "disk is the shipped one, asserted above, with no drop-in in place. Read"
      echo "$OUT/deploy-shipped.log and $ROOT/logs/failed-*.log now. The lane needs a"
      echo "healthy boot before traffic."
    } >> "$RESULT"
    st CAMPAIGN-END 5 "restore boot failed gates"
    exit 5
  fi
  split_reads shipped "$SHIPPED_PARTITION"
  W=$OUT/boot-window-shipped.log
  {
    echo "===== 6 SHIPPED-STATE ASSERTIONS, final boot ====="
    echo "HEAD=$(git -C "$ROOT/vllm" rev-parse HEAD)"
    echo "TREE=$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')"
    echo "SERVE_SHA=$(serve_sha)"
    echo "EXPECT_SERVE_SHA=$(restore_serve_sha)"
    echo "LAST_GOOD=$(cat "$ROOT/state/last_good" 2>/dev/null)"
    echo "DROPIN_DIR_PRESENT=$([ -e "$DROPIN_DIR" ] && echo yes || echo no)"
    echo "DROPIN_DIR_CONTENTS=$(ls -A "$DROPIN_DIR" 2>/dev/null | tr '\n' ' ')"
    echo "UNIT_DROPIN_PATHS=$(systemctl --user show -p DropInPaths qwen38-fn.service)"
    echo "PARTITION_IN_TREE=$(partition_in_effect | tr '\n' ' ')"
    echo "PARTITION_BASELINE=$(sed -n 's/^PARTITION=//p' "$OUT/env-baseline.txt")"
    echo "POOL=$(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$W")"
    echo "POOL_EXPECT=$POOL_SHIPPED"
    echo "BLOCKS=$(curl -s "$URL/metrics" | grep -m1 -o 'num_gpu_blocks="[0-9]*"')"
    echo "UTIL=$(curl -s "$URL/metrics" | grep -m1 -o 'gpu_memory_utilization="[0-9.]*"')"
    echo "EXTENSIBLE=$(extensible_live)"
    echo "ERROR_COUNT=$(grep -c ERROR "$W")"
    echo "ARMS_ENV=$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)  serving-tree read, gate ARMS_ON wants neither key at 1"
    echo "DRAFT_HEAD=$(grep -m1 -o 'MTP drafter scores a [0-9]*-token draft vocabulary' "$W")"
    echo "UNIT_ENV=$(systemctl --user show -p Environment qwen38-fn.service)"
    echo "RUST_ENV_IN_TREE=$(tree_env 'VLLM_USE_RUST_FRONTEND=' | tr '\n' ' ')"
    echo "ARMS_IN_TREE=$(tree_env 'VLLM_QWEN4EXP_(DRAFT|DENSE)_W8A8=' | sort -u | tr '\n' ' ')"
    echo "EXTKV_IN_TREE=$(tree_env '^EXT_KV=' | tr '\n' ' ')"
    "$CLI" status 2>&1
  } >> "$RESULT" 2>&1
  final_fail=""
  [ "$(serve_sha)" = "$(restore_serve_sha)" ] || final_fail="$final_fail SERVE_SHA"
  di_left=""
  if [ -e "$DROPIN_DIR" ]; then
    di_left=$(ls -A "$DROPIN_DIR" 2>/dev/null | tr '\n' ' ')
  fi
  [ -z "$di_left" ] || final_fail="$final_fail DROPIN_DIR_NOT_EMPTY"
  [ "$(systemctl --user show -p DropInPaths qwen38-fn.service)" = "DropInPaths=" ] \
    || final_fail="$final_fail UNIT_STILL_HAS_DROPINS"
  [ "$(partition_rank_count "$SHIPPED_PARTITION")" = 4 ] \
    || final_fail="$final_fail PARTITION_NOT_SHIPPED_ON_4_RANKS"
  part_base=$(sed -n 's/^PARTITION=//p' "$OUT/env-baseline.txt")
  [ -n "$part_base" ] || final_fail="$final_fail PARTITION_BASELINE_EMPTY"
  [ "$(partition_values_live)" = "$part_base" ] \
    || final_fail="$final_fail PARTITION_ENV_CHANGED_FROM_BASELINE"
  pool_back=$(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$W" | grep -o '[0-9][0-9,]*' | head -1 | tr -d ',' || true)
  [ "$pool_back" = "$POOL_SHIPPED" ] || final_fail="$final_fail POOL_NOT_HOME_SEES_${pool_back:-none}"
  [ "$(grep -cF "$CLAIM_SHIPPED" "$W")" -ge 1 ] || final_fail="$final_fail ARM_A_CLAIM_ABSENT"
  [ -z "$(tree_env 'VLLM_QWEN4EXP_(DRAFT|DENSE)_W8A8=1')" ] || final_fail="$final_fail ARMS_ON"
  ext_live=$(extensible_live)
  [ "$ext_live" = False ] || final_fail="$final_fail EXTENSIBLE_${ext_live:-unread}"
  [ -z "$(tree_env '^EXT_KV=1')" ] || final_fail="$final_fail EXT_KV_STILL_SET"
  rust_base=$(sed -n 's/^RUST=//p' "$OUT/env-baseline.txt")
  [ -n "$rust_base" ] || final_fail="$final_fail RUST_BASELINE_EMPTY"
  [ "$(keysig VLLM_USE_RUST_FRONTEND)" = "$rust_base" ] \
    || final_fail="$final_fail RUST_ENV_CHANGED_FROM_BASELINE"
  arms_base=$(sed -n 's/^ARMS=//p' "$OUT/env-baseline.txt")
  [ -n "$arms_base" ] || final_fail="$final_fail ARMS_BASELINE_EMPTY"
  [ "$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)" = "$arms_base" ] \
    || final_fail="$final_fail ARM_ENV_CHANGED_FROM_BASELINE"
  [ "$(grep -c 'Setting attention block size to 3232' "$W")" -ge 4 ] || final_fail="$final_fail BLOCK3232"
  if [ -n "$final_fail" ]; then
    {
      echo "FINAL-ASSERT FAIL:$final_fail"
      echo "OWNER ACTION: the lane did not return to the shipped configuration. Reconcile"
      echo "by hand before serving traffic. See $RESULT and $BACKUP."
    } >> "$RESULT"
    st FINAL-ASSERT 7 "$final_fail"
    exit 7
  fi
  rm -f "$OUT/DONE-sync" "$OUT/DONE-dropin"
  st PHASE-5 0 "shipped state restored and asserted"
  markdone restore
fi

"$VENV_PY" - "$OUT" >> "$RESULT" <<'PYEOF'
import glob, json, os, re, sys
out = sys.argv[1]
POOL_SHIPPED = 5373134
POOL_BAR = 5426865
POOL_RESIDENT6 = 6000000


def pool_of(window):
    if not os.path.exists(window):
        return None
    m = re.search(r"GPU KV cache size: ([0-9,]+) tokens",
                  open(window, errors="ignore").read())
    return int(m.group(1).replace(",", "")) if m else None


def weights(window):
    if not os.path.exists(window):
        return []
    txt = open(window, errors="ignore").read()
    return [float(n) for n in
            re.findall(r"Model loading took ([0-9.]+) GiB memory", txt)]


res = ["", "===== E2 VERDICT: PP partition candidate ====="]
p0 = pool_of(os.path.join(out, "boot-window-control.log"))
p1 = pool_of(os.path.join(out, "boot-window-candidate.log"))
p2 = pool_of(os.path.join(out, "boot-window-shipped.log"))
res.append("POOL control-boot=%s candidate-boot=%s restore-boot=%s" % (p0, p1, p2))
if p0 and p0 != POOL_SHIPPED:
    res.append("  NOTE the live control boot reads %d, not the number of record %d"
               % (p0, POOL_SHIPPED))
if p1 and p0:
    d = 100.0 * (p1 - p0) / p0
    res.append("  delta %+.2f%% = %+d tokens" % (d, p1 - p0))
    res.append("  interesting, bar +1%% at %d tokens: %s"
               % (POOL_BAR, "YES" if p1 >= POOL_BAR else "NO"))
    res.append("  sixth 1M resident, needs %d tokens: %s"
               % (POOL_RESIDENT6, "YES" if p1 >= POOL_RESIDENT6 else "NO"))
    res.append("  restore boot pool equals control boot pool: %s"
               % ("YES" if p2 == p0 else "NO, %s vs %s" % (p2, p0)))
else:
    res.append("  NO-READ: a pool line is missing. Do not conclude anything.")

for tag in ("control", "candidate", "shipped"):
    w = weights(os.path.join(out, "boot-window-%s.log" % tag))
    if w:
        res.append("weights GiB per rank %s: %s (spread %.2f)"
                   % (tag, " ".join("%.2f" % g for g in w), max(w) - min(w)))
res.append("Arithmetic on record: one layer is 512 experts x 4.9158 MB = 2.34 GiB fp8")
res.append("plus about 0.11 GiB of GDN matrices, so a one-layer move shifts roughly")
res.append("2.45 GiB of resident weights. Against the 23.08 GiB available reading that")
res.append("is +10.6%, which is 570,000 tokens, below the 626,866 a sixth resident")
res.append("needs. A larger gain must come from the bytes-per-block term. The per-rank")
res.append("weights above are the only per-stage evidence the INFO log carries, because")
res.append("gpu_worker.py logs the per-stage available and profile detail at DEBUG.")
cells = sorted(glob.glob(os.path.join(out, "cand-cold-*.json")))
res.append("Sanity cell files: %d. Report only. One draw supports no cadence claim."
           % len(cells))
print("\n".join(res))
print("This tests one candidate against one control boot. It certifies nothing and")
print("changes no shipped default. That call is the owner's.")
PYEOF
VERDICT_RC=$?
if [ "$VERDICT_RC" -ne 0 ]; then
  echo "VERDICT-FAIL: the verdict block exited $VERDICT_RC. The comparison above is"
  echo "incomplete and no figure from it should be read." >> "$RESULT"
fi
st VERDICT $VERDICT_RC "written"

{
  echo
  echo "===== 7 FINAL STATUS, read-only ====="
  "$CLI" status 2>&1
  echo "TS=$(now)"
} >> "$RESULT" 2>&1
st CAMPAIGN-END $VERDICT_RC "ok"
if [ "$VERDICT_RC" = 0 ]; then
  # Every marker this script owns, named so none can survive a clean end.
  rm -f "$OUT/DONE-phase0" "$OUT/DONE-sync" "$OUT/DONE-dropin" "$OUT/DONE-boot-candidate" "$OUT/DONE-cell" "$OUT/DONE-restore"
fi
log "campaign complete"
exit $VERDICT_RC
