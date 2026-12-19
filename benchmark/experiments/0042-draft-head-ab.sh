#!/usr/bin/env bash
# 0042 E3: what is patch 2 worth at 49,508 draft rows. Owner fires it.
# sicko:keep Multi-phase sequences that touch the service live on the box and are
# sicko:keep fired through ssh-detached-run, so this script is nobody's child:
# sicko:keep   ssh-detached-run --host vllm@10.0.3.245 -- \
# sicko:keep     bash -lc /home/vllm/stacks/qwen38-fn/logs/0042-draft-head-ab.sh
# sicko:keep The -l is required: a non-login shell on this box lacks PATH for git,
# sicko:keep curl, systemctl, realpath, sha256sum, timeout and nvidia-smi (OPS-AGENT).
# sicko:keep Re-running skips phases marked DONE and resumes from the artifact state on
# sicko:keep disk, onto a boot that still passes the identity gate. A lane that came up on
# sicko:keep arm B stops at that gate, and the trap is inert there because this run renamed
# sicko:keep nothing, so the mv-and-deploy command it prints is the only restore.
#   bash 0042-draft-head-ab.sh --plan    print the plan, change nothing
# sicko:keep bash 0042-draft-head-ab.sh --same-salt  n7 cell only on arm B, salt 300551
# sicko:keep then 301001; --same-salt --tag r2 names the run directory. --same-salt skips
# sicko:keep the cold cell and the accept-window phase and keeps every other phase.
# sicko:keep bash 0042-draft-head-ab.sh --crossed  the crossed read: five boots, four reboots,
# sicko:keep n7 at the two design salts on each of the first four boots, arms alternating
# sicko:keep A B A B A, the last boot running no cell and proving the shipped state only. The
# sicko:keep toggle is read at model init, so one boot cannot host both arms, and --same-salt
# sicko:keep aliased arm to boot because its arm A side is constants from another boot. The
# sicko:keep crossed read separates them. Every boot is placed on its arm by its own draft-claim
# sicko:keep line and its own pool line before any cell fires on it. Markers are per boot and per
# sicko:keep cell, and a cell marker names the pid of the boot that produced it, so a cell is
# sicko:keep never re-run into another boot. --plan prints the schedule, the budget, and the rule.
# sicko:keep Run tag: a run writes $ROOT/logs/0042-draft-head-<TAG>, TAG defaulting to the
# sicko:keep UTC start time, so a re-run cannot mix records with an earlier attempt. The
# sicko:keep 2026-12-18 17:21 run inherited an aborted attempt's STATUS.tsv line 1 this way.
# sicko:keep Resume needs the tag of the run that died: ls -d $ROOT/logs/0042-draft-head-*.
# sicko:keep A tagged directory holding DONE markers resumes; one holding records but no
# sicko:keep marker is refused as stale. Set the tag with --tag <name> or TAG=<name>.
# sicko:keep Reboots here are `deploy <head> --no-git` only. The live boot runs the
# sicko:keep Rust frontend, which holds vllm/vllm/vllm-rs open, so a --wheel install
# sicko:keep from a running boot dies on Text file busy, and the install decision is a
# sicko:keep string compare against state/installed_wheel that never inspects artifacts.
# sicko:keep No qwen38-fn stop, start, or rollback, and no systemctl control verb of
# sicko:keep any kind: systemctl is used for read-only show only. No drop-in is created
# sicko:keep here, so no daemon-reload is needed either.
# sicko:keep Change surface: one symlink rename inside the checkpoint directory, on the
# sicko:keep same filesystem, under its own name. Nothing is deleted, no chmod, and the
# sicko:keep draft head safetensors payload is never opened. Crossed mode repeats that same
# sicko:keep rename and its restore twice, and touches no other path. mtp.py:536-539 gates the
# sicko:keep whole arm on os.path.exists of that one path, and mtp.py:560 reads
# sicko:keep VLLM_QWEN4EXP_DRAFT_W8A8 inside the same block, so patch 6 disarms too.
set -uo pipefail

ROOT=/home/vllm/stacks/qwen38-fn
BENCH=$ROOT/patchset/benchmark
VENV_PY=$ROOT/vllm/.venv/bin/python
GATE=$ROOT/benchmark-run/vllm-cell-gate
URL=http://127.0.0.1:8000
LOG=$ROOT/logs/current.log
CLI=$ROOT/bin/qwen38-fn
SERVE=$ROOT/patchset/serve-4x-1m.sh
ENVFILE=$ROOT/env
DROPIN_DIR=/home/vllm/.config/systemd/user/qwen38-fn.service.d

OUT_BASE=$ROOT/logs/0042-draft-head

EXP_HEAD=e814cd0a264efc1124a80013251a5fcece042fda
EXP_TREE=286b4172a7afe016e34016b4c63a45f29b679549
EXP_BANNER='version 0.36.0rc1.dev331+ge814cd0a2'

ARTIFACT=mtp_draft_vocab_ids.pt
OFFNAME=mtp_draft_vocab_ids.pt.0042-off
CLAIM_SHIPPED='MTP drafter scores a 49508-token draft vocabulary'

# sicko:keep E2 changes the serve sha from the shipped to the reviewed copy for its
# sicko:keep window, so both values are accepted names of the shipped file here. E3
# sicko:keep records the sha and does not gate on it.
SERVE_SHA_SHIPPED=82d9ff4fdf713ae3f4b11d9d411a6c983adbb9a9e22ad511049401445460a2e0
SERVE_SHA_REVIEWED=81cb90fdb4d40d8edf2a3097fd270d5e902eebbdfaec452b88d807ac46ad0741

SALT_COLD=302101
SALT_N7=302201

# sicko:keep Arm A reference values. Same tree, a different boot, and different salts,
# sicko:keep taken from the 0039 cert artifacts when they are on disk. These literals are
# sicko:keep OPS-AGENT's numbers of record for the fallback path.
A_COLD_SUST=225.3
A_COLD_TTFT=60.90
A_POOL=5373134
A_ACC_MEAN=4.950
A_N7_CYCLE=40.38
A_N7_TPC=34.0

# sicko:keep Arm A n7 reference for the same-salt mode, already measured on this tree. The
# sicko:keep campaign cannot read the local files, so the verdict uses these as constants.
SALT_SS_1=300551
# sicko:keep salt 300551, arm A, tree 286b4172a7, boot MainPID 14347, n7a-300551.json
A_SS1_CYCLE=40.380
A_SS1_TPC=34.01
SALT_SS_2=301001
# sicko:keep salt 301001, arm A, tree 286b4172a7, boot MainPID 14347, n7b-301001.json
A_SS2_CYCLE=39.509
A_SS2_TPC=34.13

# sicko:keep Arm B pool, GPU KV cache tokens, read on both arm B boots of 2026-12-18 (MainPID
# sicko:keep 39903 of run 1 and MainPID 48667 of the same-salt run) against arm A's A_POOL. The
# sicko:keep two arms do not share a pool line on this tree, so the pool corroborates the
# sicko:keep draft-claim line when crossed mode places a boot on an arm.
B_POOL=5423880

# sicko:keep Crossed schedule, one entry per boot as boot:arm:n7-cells:boot-label. Arms
# sicko:keep alternate, so arm and boot cannot alias. The final boot runs no cell: it has to
# sicko:keep prove the shipped state, and its label is the one the shipped-state assertions
# sicko:keep read. boot0 is the live shipped boot, so it needs no reboot.
CROSSED_SCHEDULE="0:A:2:boot0 1:B:2:x1b 2:A:2:x2a 3:B:2:x3b 4:A:0:shipped"

# sicko:keep Walls measured on this tree 2026-12-18: reboots 143 s and 146 s, n7 cells 431 s and
# sicko:keep 433 s. Used for the time budget in --plan only.
CROSSED_BOOT_S=145
CROSSED_CELL_S=432

SHIPPED_PARTITION=13,12,12,11
EXP_RETENTION=0
E2_STAGED_SERVE=$ROOT/logs/0042-serve-4x-1m.sh.repo
REQUIRED_BINS='git curl systemctl realpath sha256sum timeout nvidia-smi'

# parse_model_dir ENVFILE prints MODEL without the export keyword or the quotes.
parse_model_dir() {
  local d
  d=$(sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}MODEL=//p' "$1" 2>/dev/null | sed -n '$p')
  d=${d%\"}
  d=${d#\"}
  d=${d#\'}
  d=${d%\'}
  printf '%s' "$d"
}

PLAN=0
RUN_MODE=full
TAG=${TAG:-}
while [ $# -gt 0 ]; do
  case $1 in
    --plan) PLAN=1 ;;
    --same-salt) RUN_MODE=same-salt ;;
    --crossed) RUN_MODE=crossed ;;
    --tag)
      shift
      if [ -z "${1:-}" ]; then echo "--tag needs a value"; exit 2; fi
      TAG=$1
      ;;
    --tag=*) TAG=${1#--tag=} ;;
    *) echo "unknown argument '$1': use --plan, --same-salt, --crossed or --tag <name>"; exit 2 ;;
  esac
  shift
done
[ -n "$TAG" ] || TAG=$(date -u +%Y%m%dT%H%M%SZ)
case $TAG in
  *[!A-Za-z0-9._-]*|'')
    echo "bad tag '$TAG': use letters, digits, dot, dash, underscore"; exit 2 ;;
esac
OUT=$OUT_BASE-$TAG
RESULT=$OUT/RESULT.txt
STATUS=$OUT/STATUS.tsv
A_REF=$OUT/A-ref

if [ "$PLAN" = 1 ]; then
  MD=$(parse_model_dir "$ENVFILE")
  if [ "$RUN_MODE" = crossed ]; then
    echo "E3 crossed A/B, plan only, nothing fired."
    echo "  mode     crossed: two arms on two boots each, plus a final shipped boot."
    echo "  run dir  $OUT  (tag $TAG; pass --tag $TAG again to resume this run)"
    echo "  why      mtp.py reads the artifact with os.path.exists at model init, so one boot"
    echo "           cannot host both arms. --same-salt measured arm B on one fresh boot"
    echo "           against arm A constants transcribed from another, which aliases arm to"
    echo "           boot and leaves that figure quotable only to plus or minus the 7.1"
    echo "           percent boot-to-boot cycle spread. Crossing the arms over boots separates"
    echo "           the two, and the spread becomes a measured term rather than a borrowed one."
    echo "  boot 0   arm A, the live shipped boot, no reboot: n7 at $SALT_SS_1 then $SALT_SS_2"
    echo "  boot 1   rename, reboot, arm B: the same two salts"
    echo "  boot 2   restore, reboot, arm A: the same two salts"
    echo "  boot 3   rename, reboot, arm B: the same two salts"
    echo "  boot 4   restore, reboot, arm A: no cell, shipped-state verification only"
    echo "  cells    8, four per arm, two per boot, all n7 in the cert shape:"
    echo "           --ctx 1000000 --fills 67 --concurrency 7 --decode 4096 --cooldown 60"
    echo "           --warmup. No cold cell and no accept-window phase, so the 4.90 acceptance"
    echo "           floor is not read here. This mode measures cadence only."
    echo "  reboots  4, each one deploy $EXP_HEAD --no-git --timeout 900, each one gated"
    echo "  boots    5. Every boot writes $OUT/boot-<n>-<arm>.txt with its number, its arm, its"
    echo "           pid, its banner line, its draft-claim count and its pool line."
    echo "  arms     arm A is the 49508-row truncated head, the shipped lane, pool $A_POOL."
    echo "           arm B is the 248320-row target head, pool $B_POOL. Before a cell fires on a"
    echo "           boot, that boot is placed on its arm by both readings, and the claim count"
    echo "           and the pool must name the same arm. A boot the two readings disagree"
    echo "           about, or that disagrees with the markers on disk, is refused."
    echo "  salts    $SALT_SS_1 then $SALT_SS_2, reused on every boot on purpose: OPS-AGENT's n7"
    echo "           column rule reads cycle ms against the same salt on another boot, and they"
    echo "           are 450 apart, so the same-boot spacing floor of 100 holds on each boot."
    echo "  minutes  about 80: 8 cells * $CROSSED_CELL_S s = $((8 * CROSSED_CELL_S)) s, and 4"
    echo "           reboots * $CROSSED_BOOT_S s = $((4 * CROSSED_BOOT_S)) s. Their sum"
    echo "           $((8 * CROSSED_CELL_S + 4 * CROSSED_BOOT_S)) s / 60 ="
    echo "           $(((8 * CROSSED_CELL_S + 4 * CROSSED_BOOT_S) / 60)) min. The identity gate,"
    echo "           the four boot gates and the artifact records take the rest."
    echo "  resume   markers DONE-boot-<n>-<arm> and DONE-cell-<n>-<arm>-<salt>-<pid>. A death"
    echo "           mid-sequence resumes at the right arm, and a cell is never re-run into a"
    echo "           boot other than the one that produced it, because its marker names that"
    echo "           boot's pid. Resume needs the tag: --tag $TAG"
    echo "  rescue   the restore trap stays armed on both arms. A death with the artifact"
    echo "           renamed restores it and reboots the shipped arm. A death on an arm A leg"
    echo "           renames nothing, and still reboots and asserts the shipped arm."
    echo "  verdict  per salt, the difference of arm B minus arm A over the arm A boot of the"
    echo "           same pair, in plateau cycle ms, twice because there are two such pairs."
    echo "           Then the mean of those four differences, the within-arm across-boot spread"
    echo "           of both arms, and an interval built from those two observed spreads."
    echo "           Every operand is printed with the figure it produces."
    echo "  rule     RESOLVED-FLAT when the mean plus the interval half-width stays under 7.1"
    echo "           percent, the boot spread of record, so the interval sits inside the noise."
    echo "           RESOLVED when all eight cells read, the two boot pairs agree in sign at"
    echo "           both salts, and the mean is larger than both the interval half-width and"
    echo "           the within-arm across-boot spread this run measures. Otherwise"
    echo "           NOT-DECIDABLE: an unread cell, two pairs in opposite directions, or an"
    echo "           effect inside its own interval."
    echo "  reach    four boots. The four differences carry three degrees of freedom, and the"
    echo "           boot term rests on two boots per arm, which is one degree each. So this"
    echo "           settles the sign and the size class of the head cost. It cannot support a"
    echo "           figure much tighter than about twice the observed boot spread, and the"
    echo "           plus or minus 3 percent hoped for at four boots in 0042-draft-head-ab.md"
    echo "           does not hold at three degrees."
  else
    echo "E3 draft head A/B, plan only, nothing fired."
    echo "  mode     $RUN_MODE"
    echo "  run dir  $OUT  (tag $TAG; pass --tag $TAG again to resume this run)"
    echo "  arm A  truncated 49508-row draft head. That is the shipped lane, already booted."
    echo "  arm B  the target 248320-row head, reached by renaming \$MODEL/$ARTIFACT"
    echo "  phase 0  identity gate, boot gates, bootmark, artifact record, A-arm harvest"
    echo "  phase 1  mv the symlink to $OFFNAME. The restore trap is installed before it"
    echo "  phase 2  deploy $EXP_HEAD --no-git --timeout 900, boot gates, absence proof"
    if [ "$RUN_MODE" = same-salt ]; then
      echo "  phase 3  n7 cell only on arm B, inside vllm-cell-gate, in this order:"
      echo "           salt $SALT_SS_1 then salt $SALT_SS_2. No cold cell, no accept-window"
      echo "           phase, so arm B acceptance at 4.90 is not read in this mode."
    else
      echo "  phase 3  cells on arm B inside vllm-cell-gate:"
      echo "           cold 988k salt $SALT_COLD, n7 salt $SALT_N7, one accept-window read"
    fi
    echo "  phase 4  mv back, deploy --no-git back, boot gates, claim line present again,"
    echo "           shipped-state assertions against the phase 0 baseline"
    echo "  phase 5  verdict: A and B side by side with the arithmetic. No decision."
    echo "  boots    2, or 4 when a gate fails and the extra boot is needed."
    if [ "$RUN_MODE" = same-salt ]; then
      echo "  minutes  about 26: two n7 cells of roughly 5.5 min plus two boots of 150 s"
      echo "           and the gates. Salts $SALT_SS_1 and $SALT_SS_2 are reused on"
      echo "           purpose: the same-salt pair is the OPS-AGENT n7 column rule."
    else
      echo "  minutes  about 36 on the cheap path. Three accept-window attempts at 900 s"
      echo "           and one failed gate boot reach about 90. Salts $SALT_COLD and"
      echo "           $SALT_N7 are reserved."
    fi
  fi
  echo "  noise    one draw resolves nothing below 7 percent (OPS-AGENT)."
  echo "  recovery if this script died after the rename and left the lane on arm B:"
  if [ -n "$MD" ]; then
    echo "    mv \"$MD/$OFFNAME\" \"$MD/$ARTIFACT\" && $CLI deploy $EXP_HEAD --no-git --timeout 900"
  else
    echo "    MODEL is unreadable in $ENVFILE, so neither path is known here."
  fi
  for f in "$GATE" "$VENV_PY" "$BENCH/bench.py" "$BENCH/accept_window.py" "$CLI" \
           "$SERVE" "$ENVFILE"; do
    [ -e "$f" ] && echo "  OK   $f" || echo "  MISS $f"
  done
  exit 0
fi

mkdir -p "$OUT"
mkdir -p "$A_REF"
now() { date -u +%Y%m%dT%H%M%SZ; }
epoch() { date -u +%s; }
log() { printf '%s %s\n' "$(now)" "$*" | tee -a "$OUT/campaign.log"; }
st() { printf '%s\t%s\t%s\n' "$1" "$2" "${3:-}" >> "$STATUS"; log "STATUS $1 rc=$2 ${3:-}"; }
donep() { [ -f "$OUT/DONE-$1" ]; }
markdone() { sync; : > "$OUT/DONE-$1"; }
boot_pid() { systemctl --user show --value -p MainPID qwen38-fn.service; }
banner_line() { grep -n 'startup.py:38].*version 0\.' "$LOG" | sed -n '$p'; }
claim_count() { grep -c 'MTP drafter scores a' "$1" 2>/dev/null; }
snapshot_bootmark() {
  { banner_line; echo "MAINPID=$(boot_pid)"; } > "$OUT/bootmark.txt" 2>/dev/null
}

owner_stop() {
  local reason=$1
  shift
  {
    echo "OWNER ACTION: $reason"
    local l
    for l in "$@"; do echo "  $l"; done
  } >> "$RESULT"
  log "OWNER ACTION: $reason"
  st ABORT 2 "$reason"
  exit 2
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
      echo "OWNER ACTION: the restore trap moves the symlink back and reboots the"
      echo "shipped arm. Check $OUT/artifact.txt against the checkpoint directory."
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

[ -x "$VENV_PY" ] || { echo "no venv python at $VENV_PY"; exit 4; }
[ -f "$GATE" ] || {
  echo "OWNER ACTION: scp the idle gate tool to the box first:"
  echo "  scp ~/.local/share/toolsmith/tools/bin/vllm-cell-gate vllm@10.0.3.245:$GATE"
  exit 4; }
[ -x "$CLI" ] || { echo "no CLI at $CLI"; exit 4; }
[ -f "$BENCH/accept_window.py" ] || { echo "no accept_window.py at $BENCH"; exit 4; }
[ -f "$ENVFILE" ] || { echo "no env file at $ENVFILE"; exit 4; }

# ---------- the toggle surface: one symlink inside the model directory ----------
MODELDIR=$(parse_model_dir "$ENVFILE")
if [ -z "$MODELDIR" ]; then
  owner_stop "MODEL is not readable from $ENVFILE, so the artifact path is unknown." \
    "Nothing on the box was changed by this run."
fi
LINK=$MODELDIR/$ARTIFACT
OFF=$MODELDIR/$OFFNAME

TOGGLED=0     # the arm B name is the one on disk
LINK_BACK=0   # the shipped name is a symlink on disk again
RESTORED=0    # a boot of the shipped arm completed and passed its assertions
HALTED=0      # an owner action was written and the trap must not boot on top of it
A_TARGET=""
A_REAL=""
A_INODE=""
A_SHA=""

record_artifact() {
  if [ -e "$OFF" ] && [ ! -e "$LINK" ]; then
    TOGGLED=1
    if [ -f "$OUT/artifact.txt" ]; then
      A_TARGET=$(sed -n 's/^TARGET=//p' "$OUT/artifact.txt")
      A_REAL=$(sed -n 's/^REALPATH=//p' "$OUT/artifact.txt")
      A_INODE=$(sed -n 's/^INODE=//p' "$OUT/artifact.txt")
      A_SHA=$(sed -n 's/^SHA256=//p' "$OUT/artifact.txt")
      {
        echo "===== 0.4 ARTIFACT, resumed with the arm B name live ====="
        echo "TS=$(now)"
        echo "MODE=already-toggled"
        ls -l "$OFF"
        cat "$OUT/artifact.txt"
      } >> "$RESULT"
      return 0
    fi
    owner_stop "the arm B name exists but the phase 0 record is missing." \
      "link path  $LINK" \
      "off path   $OFF" \
      "OWNER ACTION: move the off name back and reboot before reading any number."
  fi
  if [ -e "$OFF" ] && [ -e "$LINK" ]; then
    owner_stop "both the shipped and the arm B name exist, so a rename would clobber a copy." \
      "link      $LINK" \
      "off       $OFF" \
      "OWNER ACTION: reconcile the two names by hand. Nothing was changed by this run."
  fi
  if [ ! -L "$LINK" ]; then
    owner_stop "the toggle target is not a symlink, so the arm is unknown." \
      "looked at   $LINK in model dir $MODELDIR" \
      "ls -l says  $(ls -l "$LINK" 2>&1)" \
      "OWNER ACTION: nothing was changed. Reconcile the checkpoint with the plan."
  fi
  A_TARGET=$(readlink "$LINK")
  A_REAL=$(realpath "$LINK")
  case "$A_REAL" in
    "$MODELDIR"/*) : ;;
    *)
      owner_stop "the symlink resolves outside the model directory, so the plan is wrong." \
        "link      $LINK" \
        "resolves  $A_REAL"
      ;;
  esac
  A_INODE=$(stat -c %i "$LINK")
  A_SHA=$(sha256sum "$A_REAL" | cut -d' ' -f1)
  {
    echo "===== 0.4 ARTIFACT RECORD, arm A identity ====="
    echo "TS=$(now)"
    echo "MODELDIR=$MODELDIR"
    echo "LINK=$LINK"
    echo "OFF=$OFF"
    echo "TARGET=$A_TARGET"
    echo "REALPATH=$A_REAL"
    echo "INODE=$A_INODE"
    echo "MODE=$(stat -c %A "$LINK")"
    echo "SHA256=$A_SHA"
    echo "BYTES=$(stat -c %s "$A_REAL")"
    ls -l "$LINK" "$OFF" 2>&1
    echo "Only this .pt is hashed. The 253481064-byte draft head safetensors payload is"
    echo "never opened, moved, or chmod-ed by this campaign."
  } > "$OUT/artifact.txt" 2>&1
  cp "$OUT/artifact.txt" "$OUT/artifact.txt.baseline"
  cat "$OUT/artifact.txt" >> "$RESULT"
  return 0
}

restore_link() {
  [ "$TOGGLED" = 1 ] || return 0
  [ "$LINK_BACK" = 1 ] && return 0
  if [ -e "$OFF" ] && [ ! -e "$LINK" ]; then
    log "TRAP: moving the artifact back to $LINK"
    mv "$OFF" "$LINK"
    log "TRAP mv rc=$?"
  fi
  if [ -L "$LINK" ]; then
    LINK_BACK=1
  fi
  {
    echo "===== TRAP RESTORE, $(now) ====="
    ls -l "$LINK" "$OFF" 2>&1
    echo "SHA256_NOW=$(sha256sum "$LINK" 2>/dev/null | cut -d' ' -f1)"
    echo "SHA256_BASE=$A_SHA"
    echo "LINK_BACK=$LINK_BACK"
  } >> "$RESULT" 2>&1
  if [ "$LINK_BACK" != 1 ]; then
    echo "OWNER ACTION: CRITICAL. The restore left no symlink at $LINK." >> "$OUT/ABORTED.txt"
    echo "  off path still there: $([ -e "$OFF" ] && echo yes || echo no)" >> "$OUT/ABORTED.txt"
    echo "  baseline record:      $OUT/artifact.txt.baseline" >> "$OUT/ABORTED.txt"
    echo "  recovery: mv \"$OFF\" \"$LINK\" && $CLI deploy $EXP_HEAD --no-git --timeout 900" \
      >> "$OUT/ABORTED.txt"
  fi
  return 0
}

return_reboot_shipped() {
  local t0 rc cc N
  local cur=$OUT/boot-window-latest.log
  t0=$(epoch)
  log "TRAP: reboots the shipped arm so the lane cannot be left on arm B"
  "$CLI" deploy "$EXP_HEAD" --no-git --timeout 900 > "$OUT/deploy-trap.log" 2>&1
  rc=$?
  N=$(banner_line | cut -d: -f1)
  if [ -n "$N" ]; then
    sed -n "${N},\$p" "$LOG" > "$cur" 2>/dev/null
    cc=$(claim_count "$cur")
  else
    : > "$cur"
    cc=unknown
  fi
  {
    echo "===== TRAP RETURN REBOOT ====="
    echo "TS=$(now) rc=$rc wall=$((epoch() - t0))s"
    echo "BANNER=$(banner_line)"
    echo "MAINPID=$(boot_pid)"
    echo "HEALTH=$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")"
    echo "DRAFT_HEAD_COUNT=$cc  (last banner onwards, 1 means arm A is back, unknown"
    echo "means the log held no banner line to anchor the window on)"
    echo "OWNER ACTION: the campaign died after the toggle. The trap restored the"
    echo "symlink and re-deployed the shipped arm. Verify the claim line and the boot"
    echo "gates before serving traffic. Read $OUT/deploy-trap.log."
  } >> "$RESULT" 2>&1
  log "TRAP return deploy rc=$rc claim_count=$cc"
  return $rc
}

cleanup() {
  local rc=$?
  [ "$TOGGLED" = 1 ] || return 0
  [ "$RESTORED" = 1 ] && return 0
  [ "$HALTED" = 1 ] && return 0
  [ "$LINK_BACK" = 1 ] || restore_link
  if [ -L "$LINK" ]; then
    return_reboot_shipped
  else
    {
      echo "OWNER ACTION: the trap could not put the symlink back, so no boot was issued."
      echo "  recovery: mv \"$OFF\" \"$LINK\" && $CLI deploy $EXP_HEAD --no-git --timeout 900"
    } >> "$OUT/ABORTED.txt"
  fi
  HALTED=1
  return $rc
}

# The trap is inert while TOGGLED=0, so it is installed before any path can toggle.
trap cleanup EXIT
trap 'cleanup; exit 143' INT TERM HUP

# sicko:keep ---------- crossed mode: place every boot on its arm ----------
# sicko:keep The verdict rule for crossed mode, written down before any run so the arithmetic
# sicko:keep cannot be tuned afterwards. Let d be a boot-matched difference of plateau cycle ms at
# sicko:keep one salt, (B - A) / A * 100, where arm B is one boot and arm A is the boot that
# sicko:keep precedes it in the schedule. Four such differences exist: two salts on each of two
# sicko:keep boot pairs. Let E be their mean and H the interval half-width built from the spreads
# sicko:keep this run observes. Let R be the within-arm across-boot spread, and BOOT_SPREAD the
# sicko:keep 7.1 percent cycle spread documented across four shipped boots of one tree.
# sicko:keep   RESOLVED-FLAT when |E| + H is under BOOT_SPREAD. The interval sits inside the boot
# sicko:keep     noise, so the run claims no change in either direction.
# sicko:keep   RESOLVED when all eight cells read, both boot pairs agree in sign at both salts,
# sicko:keep     and |E| is over H and over R. The effect is larger than the noise the same arm
# sicko:keep     shows across its own two boots.
# sicko:keep   NOT-DECIDABLE otherwise: a cell unread, one salt with its two pairs in opposite
# sicko:keep     directions, or an effect inside its own interval.
# sicko:keep Four boots give the four differences three degrees of freedom, and R rests on two
# sicko:keep boots per arm, which is one degree each. The design settles the sign and the size
# sicko:keep class of the cost. It does not support a figure tighter than about twice R, and it
# sicko:keep cannot separate a boot term from a salt term, because each arm reads each salt once.

# sicko:keep pool_tokens WINDOW prints the KV pool token count of a boot window log, digits only.
pool_tokens() {
  grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$1" 2>/dev/null | sed -n 's/[^0-9]//gp'
}

# sicko:keep boot_arm WINDOW places a boot on an arm from two readings that have to agree. mtp.py
# sicko:keep writes the claim line inside the os.path.exists block, so its absence is arm B. The
# sicko:keep pool line follows the head the drafter scores: $A_POOL on arm A and $B_POOL on arm B
# sicko:keep on this tree. Prints A or B when both readings name one arm, DISAGREE when they name
# sicko:keep different arms, and UNKNOWN when either reading is missing or names no known pool, so
# sicko:keep an empty window can never look like an arm.
boot_arm() {
  local w=$1 cc pool ca= po=
  cc=$(claim_count "$w")
  pool=$(pool_tokens "$w")
  case $cc in
    ''|*[!0-9]*) : ;;
    *)
      if [ "$cc" -ge 1 ]; then ca=A; else ca=B; fi
      ;;
  esac
  case $pool in
    "$A_POOL") po=A ;;
    "$B_POOL") po=B ;;
  esac
  if [ -z "$ca" ] || [ -z "$po" ]; then echo UNKNOWN; return 0; fi
  if [ "$ca" != "$po" ]; then echo DISAGREE; return 0; fi
  echo "$ca"
}

# sicko:keep live_window TAG copies the current boot's log window to $OUT/live-TAG.log and prints
# sicko:keep the path. A log with no banner line to anchor on yields an empty window.
live_window() {
  local lw=$OUT/live-$1.log n
  n=$(banner_line | cut -d: -f1)
  if [ -n "$n" ]; then
    sed -n "${n},\$p" "$LOG" > "$lw" 2>/dev/null
  else
    : > "$lw"
  fi
  printf '%s\n' "$lw"
}

# sicko:keep crossed_disk_arm prints the arm the two artifact names on disk imply: A, B, BOTH or
# sicko:keep NEITHER.
crossed_disk_arm() {
  local lp=0 op=0
  [ -e "$LINK" ] && lp=1
  [ -e "$OFF" ] && op=1
  if [ "$lp" = 1 ] && [ "$op" = 1 ]; then echo BOTH; return 0; fi
  if [ "$lp" = 0 ] && [ "$op" = 0 ]; then echo NEITHER; return 0; fi
  if [ "$lp" = 1 ]; then echo A; return 0; fi
  echo B
}

# sicko:keep crossed_decide WANT LIVE_ARM DISK USED prints the action this invocation owes a boot:
# sicko:keep ADOPT the live boot, TRANSITION meaning rename or restore then reboot, or REFUSE and
# sicko:keep tell the owner. USED is yes when the live pid is already recorded under another boot
# sicko:keep number, so adopting it would measure one boot twice and lose the crossing. A live arm
# sicko:keep B boot is only transitioned from, never adopted: the phase 0 identity gate reads the
# sicko:keep shipped arm, so this run cannot prove an arm B boot it did not bring up, and
# sicko:keep crossed_preflight returns the lane to the shipped arm at entry for that reason. A
# sicko:keep live arm B boot whose pid belongs to no record of this run is therefore refused.
crossed_decide() {
  local want=$1 la=$2 disk=$3 used=$4
  case $la in
    A|B) : ;;
    *) echo REFUSE; return 0 ;;
  esac
  case $disk in
    A|B) : ;;
    *) echo REFUSE; return 0 ;;
  esac
  if [ "$la" = "$want" ]; then
    if [ "$disk" != "$want" ]; then echo REFUSE; return 0; fi
    if [ "$want" = B ]; then echo REFUSE; return 0; fi
    if [ "$used" = yes ]; then echo TRANSITION; return 0; fi
    echo ADOPT
    return 0
  fi
  if [ "$want" = B ] && [ "$la" = A ]; then echo TRANSITION; return 0; fi
  if [ "$want" = A ] && [ "$la" = B ] && [ "$used" = yes ]; then
    echo TRANSITION
    return 0
  fi
  echo REFUSE
}

# sicko:keep crossed_live_state BOOT WANT records every reading in $OUT/crossed-resume.log and
# sicko:keep prints the decision and the window path, tab separated.
crossed_live_state() {
  local boot=$1 want=$2
  local lw la disk live_pid rec rf used dec pw
  lw=$(live_window "boot$boot")
  la=$(boot_arm "$lw")
  disk=$(crossed_disk_arm)
  live_pid=$(boot_pid)
  if [ "$want" = A ]; then pw=$A_POOL; else pw=$B_POOL; fi
  rec=none
  if [ -f "$OUT/boot-$boot-$want.txt" ]; then
    if [ "$(sed -n 's/^MAINPID=//p' "$OUT/boot-$boot-$want.txt")" = "$live_pid" ]; then
      rec=same
    else
      rec=other
    fi
  fi
  used=no
  if [ -z "$live_pid" ] || [ "$live_pid" = 0 ]; then
    la=UNKNOWN
  else
    for rf in "$OUT"/boot-*-*.txt; do
      [ -e "$rf" ] || continue
      case $rf in
        "$OUT/boot-$boot-$want.txt") continue ;;
      esac
      [ "$(sed -n 's/^MAINPID=//p' "$rf")" = "$live_pid" ] && used=yes
    done
  fi
  dec=$(crossed_decide "$want" "$la" "$disk" "$used")
  {
    echo "===== CROSSED LIVE STATE, boot $boot wants arm $want, $(now) ====="
    echo "WINDOW=$lw"
    echo "BANNER=$(banner_line)"
    echo "MAINPID=$live_pid"
    echo "CLAIM_COUNT=$(claim_count "$lw")  POOL=$(pool_tokens "$lw")  WANT_POOL=$pw"
    echo "LIVE_ARM=$la  DISK_ARM=$disk  RECORD_FOR_THIS_BOOT=$rec  PID_USED_ELSEWHERE=$used"
    echo "LINK=$([ -e "$LINK" ] && echo present || echo absent)"
    echo "OFF=$([ -e "$OFF" ] && echo present || echo absent)"
    echo "DECISION=$dec"
  } >> "$OUT/crossed-resume.log" 2>&1
  printf '%s\t%s\n' "$dec" "$lw"
}

# sicko:keep crossed_arm_gate BOOT ARM WINDOW is the per-boot arm proof. No cell fires on a boot
# sicko:keep until the claim line and the pool line of that boot's own window name the arm the
# sicko:keep schedule is on.
crossed_arm_gate() {
  local boot=$1 arm=$2 w=$3 got pw_want
  got=$(boot_arm "$w")
  if [ "$arm" = A ]; then pw_want=$A_POOL; else pw_want=$B_POOL; fi
  if [ "$got" != "$arm" ]; then
    {
      echo "===== CROSSED ARM GATE FAIL, boot $boot, $(now) ====="
      echo "WANT_ARM=$arm  BOOT_READS=$got"
      echo "CLAIM_COUNT=$(claim_count "$w")  POOL=$(pool_tokens "$w")  WANT_POOL=$pw_want"
      echo "BANNER=$(banner_line)  MAINPID=$(boot_pid)  WINDOW=$w"
    } >> "$RESULT"
    return 1
  fi
  {
    echo "===== CROSSED ARM GATE, boot $boot arm $arm, $(now) ====="
    echo "CLAIM_COUNT=$(claim_count "$w")  POOL=$(pool_tokens "$w")  MAINPID=$(boot_pid)"
  } >> "$RESULT"
  return 0
}

# sicko:keep crossed_record_boot BOOT ARM WINDOW writes the per-boot identity record and rebuilds
# sicko:keep the table the verdict reads. Truncating the record means a re-booted logical boot
# sicko:keep cannot leave a stale pid or a duplicate line behind.
crossed_record_boot() {
  local boot=$1 arm=$2 w=$3 pw_want
  if [ "$arm" = A ]; then pw_want=$A_POOL; else pw_want=$B_POOL; fi
  {
    echo "===== CROSSED BOOT $boot, arm $arm ====="
    echo "TS=$(now)"
    echo "BOOT=$boot"
    echo "ARM=$arm"
    echo "MAINPID=$(boot_pid)"
    echo "BANNER=$(banner_line)"
    echo "CLAIM_COUNT=$(claim_count "$w")"
    echo "POOL=$(pool_tokens "$w") want $pw_want"
    echo "POOL_LINE=$(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$w")"
    echo "DRAFT_HEAD_LINE=$(grep -m1 -o "$CLAIM_SHIPPED" "$w")"
    echo "WINDOW=$w"
  } > "$OUT/boot-$boot-$arm.txt" 2>&1
  crossed_boots_tsv
}

# sicko:keep crossed_boots_tsv rebuilds $OUT/crossed-boots.tsv from the per-boot records, in
# sicko:keep schedule order. Columns: boot, arm, n7 cells owed, pid, claim count, pool, record.
crossed_boots_tsv() {
  local entry boot arm cells label f
  : > "$OUT/crossed-boots.tsv"
  for entry in $CROSSED_SCHEDULE; do
    IFS=: read -r boot arm cells label <<<"$entry"
    f=$OUT/boot-$boot-$arm.txt
    [ -f "$f" ] || continue
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$boot" "$arm" "$cells" \
      "$(sed -n 's/^MAINPID=//p' "$f")" \
      "$(sed -n 's/^CLAIM_COUNT=//p' "$f")" \
      "$(sed -n 's/^POOL=\([0-9]*\) .*/\1/p' "$f")" \
      "boot-$boot-$arm.txt" >> "$OUT/crossed-boots.tsv"
  done
}

# sicko:keep crossed_preflight puts the lane on the shipped arm before phase 0, whose identity gate
# sicko:keep reads the shipped arm's claim line. It reuses the trap's own restore and return
# sicko:keep reboot, so those records carry the TRAP prefix while the action here is a planned
# sicko:keep return after an earlier invocation died, and not a rescue from a live crash.
crossed_preflight() {
  local lw la disk
  lw=$(live_window preflight)
  la=$(boot_arm "$lw")
  disk=$(crossed_disk_arm)
  {
    echo "===== CROSSED PREFLIGHT, $(now) ====="
    echo "WINDOW=$lw  BANNER=$(banner_line)  MAINPID=$(boot_pid)"
    echo "CLAIM_COUNT=$(claim_count "$lw")  POOL=$(pool_tokens "$lw")"
    echo "LIVE_ARM=$la  DISK_ARM=$disk  LINK=$([ -e "$LINK" ] && echo present || echo absent)"
    echo "OFF=$([ -e "$OFF" ] && echo present || echo absent)"
  } >> "$OUT/crossed-resume.log" 2>&1
  if [ "$la" = DISAGREE ] || [ "$la" = UNKNOWN ]; then
    owner_stop "the live boot cannot be placed on an arm, so crossed mode refuses to start." \
      "seen  claim_count=$(claim_count "$lw") pool=$(pool_tokens "$lw") in $lw" \
      "want  the claim line present with pool $A_POOL, or absent with pool $B_POOL" \
      "OWNER ACTION: nothing was changed by this run." \
      "  read $lw and $OUT/crossed-resume.log."
  fi
  if [ "$la" = B ] && [ "$disk" != B ]; then
    owner_stop "the live boot is arm B while the artifact on disk reads arm $disk." \
      "seen  MAINPID=$(boot_pid) claim_count=$(claim_count "$lw") pool=$(pool_tokens "$lw")" \
      "link  $LINK  off  $OFF" \
      "A boot and a checkpoint that disagree about the arm cannot be labelled, so no cell fires." \
      "OWNER ACTION: reconcile them, then re-fire with --tag $TAG."
  fi
  if [ "$la" != B ]; then
    return 0
  fi
  log "PREFLIGHT: the live boot is arm B, returning the lane to the shipped arm first"
  TOGGLED=1
  LINK_BACK=0
  restore_link
  if [ ! -L "$LINK" ]; then
    owner_stop "the preflight restore left no symlink at $LINK." \
      "  off still present: $([ -e "$OFF" ] && echo yes || echo no)" \
      "OWNER ACTION: mv \"$OFF\" \"$LINK\" && $CLI deploy $EXP_HEAD --no-git --timeout 900"
  fi
  if ! return_reboot_shipped; then
    owner_stop "the preflight return reboot did not succeed." \
      "read $OUT/deploy-trap.log and $ROOT/logs/failed-*.log and classify the traceback" \
      "before re-firing. Do not re-run the same boot blind."
  fi
  lw=$(live_window preflight-return)
  la=$(boot_arm "$lw")
  {
    echo "===== CROSSED PREFLIGHT RETURN, $(now) ====="
    echo "WINDOW=$lw  MAINPID=$(boot_pid)  LIVE_ARM=$la"
    echo "CLAIM_COUNT=$(claim_count "$lw")  POOL=$(pool_tokens "$lw")"
  } >> "$OUT/crossed-resume.log" 2>&1
  if [ "$la" != A ]; then
    owner_stop "the preflight return left the lane reading arm $la, not the shipped arm." \
      "The artifact is back at $LINK, so the checkpoint is shipped, but the boot is not." \
      "OWNER ACTION: deploy once more and re-check:" \
      "  $CLI deploy $EXP_HEAD --no-git --timeout 900"
  fi
  TOGGLED=0
  LINK_BACK=0
  return 0
}

# ---------- phase 0: identity gate, boot gates, arm A snapshot ----------
# sicko:keep A finished run clears its markers, so markers alongside a finished RESULT and
# sicko:keep a clean CAMPAIGN-END belong to an earlier campaign, not to a resume. The three
# sicko:keep parts hold together: a resume truncates RESULT at phase 0, a refusal does not.
if ls "$OUT"/DONE-* >/dev/null 2>&1 \
   && grep -q '===== 9.x FINAL STATUS' "$RESULT" 2>/dev/null \
   && [ "$(grep -F CAMPAIGN-END "$STATUS" 2>/dev/null | tail -n1 | cut -f1,2)" = "$(printf 'CAMPAIGN-END\t0')" ]; then
  owner_stop "this directory holds DONE markers from a finished campaign." \
    "markers $(ls "$OUT"/DONE-* | tr '\n' ' ')" \
    "phase 0 truncates $RESULT, so that campaign's verdict would read as this run's." \
    "OWNER ACTION: archive the directory and re-fire into a clean one:" \
    "  mv $OUT $OUT.archived-$(now)"
fi

# sicko:keep A tag holding records but no DONE marker is an attempt that died before phase
# sicko:keep 0 finished: nothing there is resumable, and RESULT would be truncated while its
# sicko:keep STATUS.tsv lines survived underneath this run's.
if [ -f "$STATUS" ] && ! ls "$OUT"/DONE-* >/dev/null 2>&1; then
  owner_stop "tag $TAG names a directory with stale records and no DONE marker." \
    "stale STATUS lines: $(wc -l < "$STATUS")" \
    "OWNER ACTION: re-fire with a new tag, or archive this one:" \
    "  mv $OUT $OUT.archived-$(now)"
fi

log "campaign start tag=$TAG mode=$RUN_MODE out=$OUT"
if [ "$RUN_MODE" = crossed ]; then
  crossed_preflight
fi
N0=$(banner_line | cut -d: -f1)
sed -n "${N0},\$p" "$LOG" > "$OUT/A-boot-window.log" 2>/dev/null
W=$OUT/A-boot-window.log

identity_fail=""
[ "$(git -C "$ROOT/vllm" rev-parse HEAD)" = "$EXP_HEAD" ] || identity_fail="$identity_fail HEAD"
[ "$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')" = "$EXP_TREE" ] || identity_fail="$identity_fail TREE"
banner_line | grep -q "$EXP_BANNER" || identity_fail="$identity_fail BANNER"
[ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")" = 200 ] || identity_fail="$identity_fail HEALTH"
[ "$(grep -c 'Setting attention block size to 3232' "$W")" -ge 4 ] || identity_fail="$identity_fail BLOCK3232"
grep -q "max_num_batched_tokens[^0-9]\{0,4\}9728" "$W" || identity_fail="$identity_fail MAXBATCH"
grep -q "'num_speculative_tokens': 4" "$W" || identity_fail="$identity_fail MTP4"
RETENTION_LIVE=$(retention_live)
[ "$RETENTION_LIVE" = "$EXP_RETENTION" ] \
  || identity_fail="$identity_fail RETENTION_METRIC_${RETENTION_LIVE:-none}_WANT_$EXP_RETENTION"
[ "$(grep -c ERROR "$W")" = 0 ] || identity_fail="$identity_fail ERRORS"
[ "$(claim_count "$W")" -ge 1 ] || identity_fail="$identity_fail ARM_A_CLAIM_ABSENT"
[ -e "$DROPIN_DIR" ] && identity_fail="$identity_fail DROPIN_DIR_PRESENT"
[ "$(systemctl --user show -p DropInPaths qwen38-fn.service)" = "DropInPaths=" ] \
  || identity_fail="$identity_fail UNIT_HAS_DROPINS"
PART_RANKS=$(worker_pid_count)
PART_RIDS=$(worker_rank_count)
PART_RID_LIST=$(worker_rank_ids)
PART_LIVE=$(partition_values_live)
[ "$PART_RANKS" = 4 ] || identity_fail="$identity_fail PARTITION_RANKS_${PART_RANKS}_OF_4"
[ "$PART_RIDS" = 4 ] || identity_fail="$identity_fail PARTITION_DISTINCT_RANK_IDS_${PART_RIDS}_OF_4"
[ "$PART_LIVE" = "$SHIPPED_PARTITION" ] \
  || identity_fail="$identity_fail PARTITION_VALUE_MOVED_${PART_LIVE:-none}_WANT_$SHIPPED_PARTITION"
[ -e "$E2_STAGED_SERVE" ] && identity_fail="$identity_fail E2_STAGED_SERVE_PRESENT"
for b in $REQUIRED_BINS; do
  command -v "$b" >/dev/null || identity_fail="$identity_fail NO_BIN_$b"
done

{
  echo "===== 0.1 IDENTITY (literal) ====="
  echo "TS=$(now)"
  echo "RUNTAG=$TAG"
  echo "RUN_MODE=$RUN_MODE"
  echo "OUT=$OUT"
  echo "HEAD=$(git -C "$ROOT/vllm" rev-parse HEAD)"
  echo "TREE=$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')"
  echo "DIRTY=$(git -C "$ROOT/vllm" status --porcelain | wc -l)"
  echo "LAST_GOOD=$(cat "$ROOT/state/last_good" 2>/dev/null)"
  echo "INSTALLED_WHEEL=$(cat "$ROOT/state/installed_wheel" 2>/dev/null)"
  echo "BANNER=$(banner_line)"
  echo "MAINPID=$(boot_pid)"
  echo "SERVE_SHA=$(sha256sum "$SERVE" | cut -d' ' -f1)"
  echo "UNIT_ENV=$(systemctl --user show -p Environment qwen38-fn.service)"
  echo "UNIT_DROPIN_PATHS=$(systemctl --user show -p DropInPaths qwen38-fn.service)"
  echo "DROPIN_DIR_PRESENT=$([ -e "$DROPIN_DIR" ] && echo yes || echo no)"
  echo "PARTITION_RANKS_SEEN=$PART_RANKS of 4 want $SHIPPED_PARTITION"
  echo "PARTITION_DISTINCT_RANK_IDS=$PART_RIDS LIST=$PART_RID_LIST"
  echo "PARTITION_VALUES_LIVE=${PART_LIVE:-none}"
  echo "PARTITION_ENV=$(partition_env | tr '\n' ' ')"
  echo "E2_STAGED_SERVE_PRESENT=$([ -e "$E2_STAGED_SERVE" ] && echo yes || echo no)"
  echo "BIN_PATHS=$(for b in $REQUIRED_BINS; do printf '%s=%s ' "$b" "$(command -v "$b" 2>/dev/null || echo MISSING)"; done)"
  svsha=$(sha256sum "$SERVE" | cut -d' ' -f1)
  case "$svsha" in
    "$SERVE_SHA_SHIPPED") echo "SERVE_SHA_FORM=shipped" ;;
    "$SERVE_SHA_REVIEWED") echo "SERVE_SHA_FORM=reviewed, E2 sync still on disk" ;;
    *) echo "SERVE_SHA_FORM=unknown $svsha" ;;
  esac
  echo "MODEL_ENV=$MODELDIR"
  echo "LOG_MODEL=$(grep -m1 -o "'model': '[^']*'" "$W")"
  echo "BOOTMARK_LINE=$N0"
  echo "===== 0.2 BOOT GATES, live boot (banner line $N0) ====="
  echo "BLOCK3232_COUNT=$(grep -c 'Setting attention block size to 3232' "$W")"
  grep -m1 -o "max_num_batched_tokens[^0-9]\{0,4\}9728" "$W" || echo "MAXBATCH=ABSENT"
  grep -m1 -o "'num_speculative_tokens': 4" "$W" || echo "SPEC=ABSENT"
  echo "RETENTION_METRIC=$RETENTION_LIVE want $EXP_RETENTION"
  echo "RETENTION_SERVE_FLAG=$(grep -m1 -- '--prefix-cache-retention-interval' "$SERVE" || echo ABSENT)"
  echo "GROUPS=$(grep -m1 -o 'kv cache group sizes ([0-9, ]*)' "$W")"
  echo "LCM=$(grep -m1 -o 'kv lcm block sizes [0-9]*' "$W")"
  echo "POOL=$(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$W")"
  echo "CONC=$(grep -m1 -o 'Maximum concurrency for [0-9,]* tokens per request: [0-9.]*x' "$W")"
  echo "ERROR_COUNT=$(grep -c ERROR "$W")"
  echo "ARMS_ENV=$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)  serving-tree read, report only"
  echo "===== 0.3 ARM A PROOF, read from the live boot log ====="
  grep -o "$CLAIM_SHIPPED" "$W"
  echo "--- per-rank weights, the last stage holds the draft head ---"
  grep -o 'Model loading took [0-9.]* GiB memory and [0-9.]* seconds' "$W"
  "$CLI" status 2>&1
} > "$RESULT" 2>&1

if [ -n "$identity_fail" ]; then
  {
    echo "IDENTITY-GATE FAIL:$identity_fail"
    echo "Seen:   $(banner_line)"
    echo "Wanted: $EXP_BANNER  HEAD $EXP_HEAD  TREE $EXP_TREE  arm A claim line present"
    echo "This script reboots the lane twice. It refuses to start on a boot it cannot"
    echo "identify, and its own checks change nothing. If the artifact is renamed on"
    echo "disk, this run renamed nothing, so the trap is inert and the mv and deploy"
    echo "command printed below is the only restore."
    case "$identity_fail" in
      *ARM_A_CLAIM_ABSENT*)
        echo "The boot log has no draft-vocabulary line, so this boot scores the full"
        echo "248,320-row head. That is arm B, a performance state, and it is safe to"
        echo "serve. If a previous run of this script was killed before its trap, put the"
        echo "artifact back and reboot it:"
        echo "  mv \"$OFF\" \"$LINK\" && $CLI deploy $EXP_HEAD --no-git --timeout 900"
        ;;
      *RETENTION_METRIC_*)
        echo "The retention gate reads prefix_cache_retention_interval from the"
        echo "$URL/metrics cache_config_info label of the running engine."
        echo "Seen:    RETENTION_METRIC=${RETENTION_LIVE:-none}"
        echo "Want:    $EXP_RETENTION"
        echo "The boot log carries that key nowhere on this base, so an empty read here"
        echo "means the metrics endpoint did not answer, and a value that is not"
        echo "$EXP_RETENTION means the running engine was configured differently."
        echo "The serve script line this run recorded is RETENTION_SERVE_FLAG below."
        ;;
      *DROPIN*|*UNIT_HAS_DROPINS*|*PARTITION_*|*E2_STAGED_SERVE*)
        echo "The gate tested four facts on this lane. It read them, it changed nothing,"
        echo "and these are the readings, not a guess about who caused them."
        echo "Seen:    $PART_RANKS distinct worker pids, rank ids [$PART_RID_LIST],"
        echo "         partition in the serving tree [$PART_LIVE],"
        echo "         drop-in dir $([ -e "$DROPIN_DIR" ] && echo present || echo absent),"
        echo "         staged serve copy $([ -e "$E2_STAGED_SERVE" ] && echo present || echo absent)."
        echo "Want:    4 distinct worker pids, 4 distinct rank ids, partition"
        echo "         $SHIPPED_PARTITION, no drop-in dir, no DropInPaths on the unit,"
        echo "         no staged serve copy."
        echo "A worker count off 4 moves the pool under this run, and a partition value"
        echo "other than $SHIPPED_PARTITION moves the layer split, so it stops here."
        if [ -e "$ROOT/logs/0042-ppart" ]; then
          echo "The partition campaign (E2) has a log directory at"
          echo "$ROOT/logs/0042-ppart, so a leftover drop-in or staged serve copy from it"
          echo "is one candidate cause. Its RESULT.txt and ABORTED.txt are there."
        else
          echo "The partition campaign (E2) has no log directory at"
          echo "$ROOT/logs/0042-ppart. This run found no evidence E2 ever fired, so E2 is"
          echo "not a proven cause of this reading, and no cleanup of E2 state will"
          echo "necessarily change it."
        fi
        ;;
      *NO_BIN_*)
        echo "A binary this script needs is not on PATH, which is the non-login shell"
        echo "problem OPS-AGENT warns about. The identity record prints BIN_PATHS with"
        echo "what resolved. Fire it through a login shell:"
        echo "  bash -lc $ROOT/logs/0042-draft-head-ab.sh"
        ;;
    esac
    echo "OWNER ACTION: reconcile the lane, then re-fire phase 0."
  } >> "$RESULT"
  log "IDENTITY-GATE FAIL:$identity_fail"
  st IDENTITY-FAIL 2 "gate"
  exit 2
fi

record_artifact
LOG_MODEL=$(grep -m1 -o "'model': '[^']*'" "$W" | sed "s/'model': '//;s/'$//")
echo "LOG_MODEL_PATH=$LOG_MODEL" >> "$OUT/artifact.txt"
if [ -n "$LOG_MODEL" ] && [ "$LOG_MODEL" != "$MODELDIR" ]; then
  if [ "$(realpath "$LOG_MODEL" 2>/dev/null)" != "$MODELDIR" ]; then
    owner_stop "the model path in the boot log differs from MODEL in $ENVFILE." \
      "env        $MODELDIR" \
      "boot log   $LOG_MODEL" \
      "OWNER ACTION: the toggle could hit the wrong directory. Nothing was changed."
  fi
fi

{
  echo "TS=$(now)"
  echo "RUST=$(keysig VLLM_USE_RUST_FRONTEND)"
  echo "ARMS=$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)"
  echo "MODELVAR=$(keysig MODEL)"
  echo "EXTKV=$(keysig EXT_KV)"
  echo "VLLMKEYS=$(envsig '^VLLM_[A-Z0-9_]*=')"
} > "$OUT/env-baseline.txt" 2>&1
cat "$OUT/env-baseline.txt" >> "$RESULT"

if ! donep phase0; then
  {
    echo "===== 0.5 ARM A NUMBERS, same tree, a different boot and other salts ====="
    echo "The comparison borrows the 0039 cert cells on this tree. No fresh arm A cell"
    echo "is fired, because the shipped lane is already arm A."
    echo "literals used when no json is found: sust $A_COLD_SUST, TTFT $A_COLD_TTFT,"
    echo "  pool $A_POOL, window MEAN $A_ACC_MEAN, n7 cycle $A_N7_CYCLE at $A_N7_TPC tok/cycle"
  } >> "$RESULT"
  for f in "$ROOT"/logs/0039-cert/cold-*.json "$ROOT"/logs/0039-cert/n7-*.json; do
    [ -e "$f" ] || continue
    cp -f "$f" "$A_REF/" && echo "harvested $f" >> "$RESULT"
  done
  grep -hE '^\| (100|67)|cycle_int' "$ROOT"/logs/0039-cert/*.log > "$A_REF/cert-table.txt" 2>/dev/null
  echo "A_REF_JSON_COUNT=$(ls "$A_REF"/*.json 2>/dev/null | wc -l)" >> "$RESULT"
  snapshot_bootmark
  st PHASE0 0 "identity+gates+artifact+A harvest"
  markdone phase0
fi
snapshot_bootmark

# sicko:keep toggle_arm_b renames the symlink to the arm B name and proves the mv landed as a
# sicko:keep rename on the same inode. Phase 1 calls it once and crossed mode calls it before each
# sicko:keep arm B boot, so one set of checks covers both paths. Both refusals exit the run with
# sicko:keep the restore trap armed and nothing moved.
toggle_arm_b() {
  if [ -e "$OFF" ]; then
    {
      echo "OWNER ACTION: CRITICAL, $OFF already exists and this run has no record of"
      echo "renaming it, so the mv below would destroy that copy. One operator copy is"
      echo "not recoverable. Nothing was moved and no reboot was issued."
      echo "  link     $LINK"
      echo "  off      $OFF"
      echo "  ls -l    $(ls -l "$OFF" 2>&1)"
      echo "Reconcile the two names by hand, then re-fire."
    } >> "$RESULT"
    st TOGGLE-REFUSE 4 "pre-existing off name"
    exit 4
  fi
  mv "$LINK" "$OFF"
  mvrc=$?
  if [ "$mvrc" -ne 0 ] || [ ! -e "$OFF" ] || [ -e "$LINK" ]; then
    {
      echo "OWNER ACTION: CRITICAL, the mv did not land as a rename."
      echo "  link  $LINK exists: $([ -e "$LINK" ] && echo yes || echo no)"
      echo "  off   $OFF exists:  $([ -e "$OFF" ] && echo yes || echo no)"
      echo "  No reboot was issued. The lane still runs arm A. Fix by hand."
    } >> "$RESULT"
    TOGGLED=0
    st TOGGLE-FAIL 4 "mv rc=$mvrc"
    exit 4
  fi
  TOGGLED=1
  {
    echo "===== 1 TOGGLE ====="
    echo "TS=$(now)"
    echo "MOVED_FROM=$LINK"
    echo "MOVED_TO=$OFF"
    echo "SYMLINK_GONE=$([ -e "$LINK" ] && echo no || echo yes)"
    ls -l "$OFF"
    echo "The rename stays inside $MODELDIR, so it is one filesystem and keeps the"
    echo "inode. Nothing under vocab/ and no safetensors file was touched."
  } >> "$RESULT"
  st TOGGLE 0 "$OFF"
}

# ---------- phase 1: the toggle ----------
if [ "$RUN_MODE" != crossed ] && ! donep toggle; then
  if [ "$TOGGLED" = 1 ]; then
    log "toggle already in effect, resuming without a second mv"
  else
    toggle_arm_b
  fi
  markdone toggle
fi

# reboot LABEL EXPECT: deploy --no-git, then re-assert identity and the boot gates.
reboot() {
  local label=$1 expect=$2
  local t0 t1 rc N2 ok=1 cc ret_live
  local W2=$OUT/boot-window-$label.log
  t0=$(epoch)
  "$CLI" deploy "$EXP_HEAD" --no-git --timeout 900 > "$OUT/deploy-$label.log" 2>&1
  rc=$?
  t1=$(epoch)
  {
    echo "===== REBOOT $label (expect claim=$expect) ====="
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
  sed -n "${N2},\$p" "$LOG" > "$W2" 2>/dev/null
  [ "$(git -C "$ROOT/vllm" rev-parse HEAD)" = "$EXP_HEAD" ] || { ok=0; echo "GATE-FAIL HEAD" >> "$RESULT"; }
  [ "$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')" = "$EXP_TREE" ] || { ok=0; echo "GATE-FAIL TREE" >> "$RESULT"; }
  banner_line | grep -q "$EXP_BANNER" || { ok=0; echo "GATE-FAIL BANNER" >> "$RESULT"; }
  [ "$(grep -c 'Setting attention block size to 3232' "$W2")" -ge 4 ] || { ok=0; echo "GATE-FAIL BLOCK3232" >> "$RESULT"; }
  grep -q "max_num_batched_tokens[^0-9]\{0,4\}9728" "$W2" || { ok=0; echo "GATE-FAIL MAXBATCH" >> "$RESULT"; }
  grep -q "'num_speculative_tokens': 4" "$W2" || { ok=0; echo "GATE-FAIL MTP4" >> "$RESULT"; }
  ret_live=$(retention_live)
  [ "$ret_live" = "$EXP_RETENTION" ] \
    || { ok=0; echo "GATE-FAIL RETENTION_METRIC_${ret_live:-none}_WANT_$EXP_RETENTION" >> "$RESULT"; }
  grep -q 'kv lcm block sizes 3232' "$W2" || { ok=0; echo "GATE-FAIL LCM" >> "$RESULT"; }
  grep -q 'kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)' "$W2" || { ok=0; echo "GATE-FAIL GROUPS-MOVED" >> "$RESULT"; }
  [ "$(grep -c ERROR "$W2")" = 0 ] || { ok=0; echo "GATE-FAIL ERRORS" >> "$RESULT"; }
  [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")" = 200 ] || { ok=0; echo "GATE-FAIL HEALTH" >> "$RESULT"; }
  cc=$(claim_count "$W2")
  if [ "$expect" = yes ] && [ "$cc" -lt 1 ]; then ok=0; echo "GATE-FAIL CLAIM-ABSENT" >> "$RESULT"; fi
  if [ "$expect" = no ] && [ "$cc" -ne 0 ]; then ok=0; echo "GATE-FAIL CLAIM-PRESENT arm B did not take" >> "$RESULT"; fi
  {
    echo "CLAIM_COUNT=$cc (want $expect)"
    echo "POOL=$(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$W2")"
    echo "AVAIL_KV=$(grep -o 'Available KV cache memory: [0-9.]* GiB' "$W2")"
    echo "ARMS_ENV=$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)  serving-tree read, report only"
    echo "--- per-rank weights ---"
    grep -o 'Model loading took [0-9.]* GiB memory and [0-9.]* seconds' "$W2"
    echo "--- device memory per card ---"
    nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader
    echo "--- serving tree env on this boot ---"
    echo "ARMS=$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)"
    echo "MODELVAR=$(keysig MODEL)"
  } >> "$RESULT" 2>&1
  if [ "$ok" != 1 ]; then
    st BOOTGATE-$label 4 "gates off, do not measure"
    return 1
  fi
  snapshot_bootmark
  st BOOT-$label 0 "wall=$((t1 - t0))s claim=$cc"
  return 0
}

# ---------- phase 2: arm B boot ----------
if [ "$RUN_MODE" != crossed ] && ! donep boot-b; then
  if ! reboot armB no; then
    {
      echo "OWNER ACTION: the arm B boot did not pass its gates. The restore trap has"
      echo "moved the symlink back and re-deployed the shipped arm. Read"
      echo "$OUT/deploy-armB.log and $ROOT/logs/failed-*.log and classify the first"
      echo "traceback before re-firing. Do not re-run the same boot blind."
    } >> "$RESULT"
    st CAMPAIGN-END 4 "arm B boot failed gates"
    exit 4
  fi
  {
    echo "===== 2 ARM B PROOF, the full head path is live ====="
    echo "Absence of '$CLAIM_SHIPPED' is the proof. mtp.py:563 logs that line inside"
    echo "the os.path.exists block, and no other log statement on that path tells the"
    echo "two arms apart, so arm B has no positive line to assert."
    echo "DRAFT_HEAD_LINES=$(claim_count "$OUT/boot-window-armB.log") (must be 0)"
    echo "POOL_B=$(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$OUT/boot-window-armB.log")"
  } >> "$RESULT"
  markdone boot-b
fi

run_cold() {
  local salt=$1
  local rc
  gate_run "B-cold-$salt" 900 "$VENV_PY" "$BENCH/bench.py" --base-url "$URL" \
    --ctx 1000000 --fills 100 --concurrency 1 --decode 4096 \
    --cooldown 60 --warmup --salt "$salt" --label "B-cold988-$salt" \
    --json "$OUT/B-cold-$salt.json"
  rc=$?
  {
    echo
    echo "===== B COLD 988k salt $salt (rc $rc) ====="
    grep -E '^\| 100|cycle_int|WARNING|tel=' "$OUT/B-cold-$salt.log" 2>/dev/null
    grep -E '^SUMMARY' "$OUT/B-cold-$salt.log" 2>/dev/null
  } >> "$RESULT"
  st B-COLD-$salt $rc "see RESULT"
  return $rc
}

run_n7() {
  local salt=$1
  local pfx=${2:-B}
  local rc
  gate_run "$pfx-n7-$salt" 1200 "$VENV_PY" "$BENCH/bench.py" --base-url "$URL" \
    --ctx 1000000 --fills 67 --concurrency 7 --decode 4096 \
    --cooldown 60 --warmup --salt "$salt" --label "$pfx-n7-$salt" \
    --json "$OUT/$pfx-n7-$salt.json"
  rc=$?
  {
    echo
    echo "===== $pfx N7 salt $salt (rc $rc), rate columns report-only ====="
    grep -E '^\| 67|cycle_int|WARNING|tel=' "$OUT/$pfx-n7-$salt.log" 2>/dev/null
    grep -E '^SUMMARY' "$OUT/$pfx-n7-$salt.log" 2>/dev/null
  } >> "$RESULT"
  st "$pfx-N7-$salt" $rc "see RESULT"
  return $rc
}

# ---------- crossed mode: the boot legs, the cells, and the schedule ----------
# sicko:keep crossed_rename_leg puts the arm B name on disk before an arm B boot. A resume that
# sicko:keep finds the rename already in effect issues the boot it owes without a second mv, the
# sicko:keep same rule phase 1 uses. LINK_BACK and RESTORED go back to 0, so the trap is armed for
# sicko:keep this leg: a death from here on restores the artifact and reboots the shipped arm.
crossed_rename_leg() {
  local boot=$1
  {
    echo "===== CROSSED TOGGLE before boot $boot, arm B ====="
    echo "TS=$(now)"
  } >> "$RESULT"
  if [ -e "$OFF" ] && [ ! -e "$LINK" ]; then
    log "crossed boot $boot: the arm B name is already on disk, no second mv"
    TOGGLED=1
  else
    toggle_arm_b
  fi
  LINK_BACK=0
  RESTORED=0
  return 0
}

# sicko:keep crossed_restore_leg puts the shipped name back before an arm A boot and re-checks the
# sicko:keep bytes, the same two checks phase 4 makes. restore_link moves nothing when the shipped
# sicko:keep name is already live. RESTORED stays 0 on purpose: a death on an arm A leg must still
# sicko:keep leave the lane on the shipped arm with that state asserted, and the trap does that.
crossed_restore_leg() {
  local boot=$1 now_sha
  {
    echo "===== CROSSED RESTORE before boot $boot, arm A ====="
    echo "TS=$(now)"
  } >> "$RESULT"
  restore_link
  if [ ! -L "$LINK" ]; then
    owner_stop "the restore before crossed boot $boot left no symlink at $LINK." \
      "  baseline record: $OUT/artifact.txt.baseline" \
      "  off still present: $([ -e "$OFF" ] && echo yes || echo no)" \
      "OWNER ACTION: mv \"$OFF\" \"$LINK\" && $CLI deploy $EXP_HEAD --no-git --timeout 900"
  fi
  now_sha=$(sha256sum "$LINK" 2>/dev/null | cut -d' ' -f1)
  if [ -n "$A_SHA" ] && [ "$now_sha" != "$A_SHA" ]; then
    owner_stop "the artifact bytes changed across the campaign." \
      "  was  $A_SHA" \
      "  now  $now_sha" \
      "The shipped name is back at $LINK, so the checkpoint shape is shipped, but its bytes" \
      "are not the ones phase 0 recorded." \
      "OWNER ACTION: reconcile the checkpoint before this lane serves anything."
  fi
  return 0
}

# sicko:keep crossed_cells fires the n7 draws one boot owes. The two salts are reused on every
# sicko:keep boot on purpose: OPS-AGENT's n7 column rule reads cycle ms against the same salt on
# sicko:keep another boot, and the two are 450 apart, so the same-boot spacing floor of 100 holds
# sicko:keep on each boot. A cell is marked done whether or not it returned 0, because re-firing a
# sicko:keep salt on the boot that already served it reads warm: the draw stays unread and the
# sicko:keep verdict prints it that way. The marker names the pid, so a boot other than the one
# sicko:keep that produced a cell cannot claim that cell.
crossed_cells() {
  local boot=$1 arm=$2 cells=$3 pid=$4 salt
  if [ "$cells" = 0 ]; then
    log "crossed boot $boot arm $arm owes no cell: shipped-state verification only"
    return 0
  fi
  for salt in $SALT_SS_1 $SALT_SS_2; do
    if donep "cell-$boot-$arm-$salt-$pid"; then
      log "crossed boot $boot arm $arm salt $salt already read on pid $pid, skipped"
      continue
    fi
    run_n7 "$salt" "X$boot$arm" \
      || log "crossed boot $boot arm $arm salt $salt rc=$?, recorded as produced"
    markdone "cell-$boot-$arm-$salt-$pid"
  done
}

# sicko:keep crossed_boot_stop ends the run when a crossed boot fails its gates. The readings are
# sicko:keep in the reboot record of that label, and the restore trap does the rescue on the way
# sicko:keep out.
crossed_boot_stop() {
  local boot=$1 arm=$2 label=$3
  owner_stop "the arm $arm boot for crossed boot $boot failed its gates, label $label." \
    "read    $OUT/deploy-$label.log and $ROOT/logs/failed-*.log" \
    "Classify the first traceback before re-firing. Do not re-run the same boot blind." \
    "If the artifact was renamed, the restore trap moves it back and reboots the shipped arm."
}

# sicko:keep crossed_main walks the schedule. Every boot is placed on its arm by its own readings
# sicko:keep before a cell fires on it, and every artifact of that boot carries its number and arm.
crossed_main() {
  local entry boot arm cells label dec lw w pid rec_pid
  # sicko:keep Once one boot of the sequence is on disk, an earlier invocation already renamed
  # sicko:keep the artifact. The trap stays armed for the rest of the sequence, the arm A legs
  # sicko:keep included, so any death leaves the lane on the shipped arm with that state
  # sicko:keep asserted. restore_link still moves nothing while the shipped name is live.
  if ls "$OUT"/DONE-boot-* >/dev/null 2>&1 || [ -s "$OUT/crossed-boots.tsv" ]; then
    TOGGLED=1
  fi
  for entry in $CROSSED_SCHEDULE; do
    IFS=: read -r boot arm cells label <<<"$entry"
    if donep "boot-$boot-$arm"; then
      # sicko:keep The final boot is the boot the shipped-state assertions read. If the lane came
      # sicko:keep up on another pid since, the marker describes a boot that is gone, so it is
      # sicko:keep dropped and the shipped boot is issued again rather than end on a stale read.
      rec_pid=$(sed -n 's/^MAINPID=//p' "$OUT/boot-$boot-$arm.txt" 2>/dev/null)
      if [ "$cells" = 0 ] && [ "$rec_pid" != "$(boot_pid)" ]; then
        log "crossed boot $boot arm $arm names pid $rec_pid, not live, marker dropped"
        rm -f "$OUT/DONE-boot-$boot-$arm"
      else
        log "crossed boot $boot arm $arm is already done, skipped"
        continue
      fi
    fi
    IFS=$'\t' read -r dec lw <<<"$(crossed_live_state "$boot" "$arm")"
    log "crossed boot $boot arm $arm: the live boot reads $dec at pid $(boot_pid)"
    case $dec in
      ADOPT)
        w=$lw
        ;;
      TRANSITION)
        if [ "$arm" = B ]; then
          crossed_rename_leg "$boot"
          reboot "$label" no || crossed_boot_stop "$boot" "$arm" "$label"
        else
          crossed_restore_leg "$boot"
          reboot "$label" yes || crossed_boot_stop "$boot" "$arm" "$label"
        fi
        w=$OUT/boot-window-$label.log
        ;;
      *)
        owner_stop "crossed boot $boot owes arm $arm and the lane will not agree to it." \
          "live   reads $dec at pid $(boot_pid)" \
          "seen   claim=$(claim_count "$lw") pool=$(pool_tokens "$lw")" \
          "disk   reads $(crossed_disk_arm)" \
          "link   $LINK" \
          "off    $OFF" \
          "markers on disk: $(ls "$OUT"/DONE-boot-* 2>/dev/null | tr '\n' ' ')" \
          "A cell measured on a boot labelled with the wrong arm poisons every figure built" \
          "from it, so no cell was fired and no reboot was issued." \
          "OWNER ACTION: read $OUT/crossed-resume.log, put the artifact and the boot on one" \
          "arm, then re-fire with --tag $TAG, or archive this directory and start clean."
        ;;
    esac
    if ! crossed_arm_gate "$boot" "$arm" "$w"; then
      owner_stop "crossed boot $boot did not read as arm $arm after its own boot." \
        "seen   claim=$(claim_count "$w") pool=$(pool_tokens "$w") pid=$(boot_pid)" \
        "window $w, and the arm gate record in $RESULT" \
        "No cell fired on this boot."
    fi
    crossed_record_boot "$boot" "$arm" "$w"
    pid=$(sed -n 's/^MAINPID=//p' "$OUT/boot-$boot-$arm.txt")
    crossed_cells "$boot" "$arm" "$cells" "$pid"
    st CROSSED-BOOT-$boot-$arm 0 \
      "arm=$arm pid=$pid cells=$cells claim=$(claim_count "$w") pool=$(pool_tokens "$w")"
    markdone "boot-$boot-$arm"
  done
}

if [ "$RUN_MODE" = crossed ]; then
  log "crossed schedule: $CROSSED_SCHEDULE"
  crossed_main
fi

# ---------- arm B live check, before any cell ----------
# sicko:keep A resumed run can find DONE-boot-b on disk with the live boot back on the
# sicko:keep shipped arm. Cells taken from that boot would be published as arm B, so
# sicko:keep this gate reads the disk toggle and the live draft-claim count first.
if [ "$RUN_MODE" != crossed ] && ! donep cells; then
  NB=$(banner_line | cut -d: -f1)
  LIVE=$OUT/boot-window-precells.log
  if [ -n "$NB" ]; then
    sed -n "${NB},\$p" "$LOG" > "$LIVE" 2>/dev/null
    LIVE_CLAIM=$(claim_count "$LIVE")
  else
    : > "$LIVE"
    LIVE_CLAIM=unknown
  fi
  disk_arm_b=0
  if [ -e "$OFF" ] && [ ! -e "$LINK" ]; then disk_arm_b=1; fi
  live_arm_a=0
  case "$LIVE_CLAIM" in
    ''|*[!0-9]*) : ;;
    *) [ "$LIVE_CLAIM" -ge 1 ] && live_arm_a=1 ;;
  esac
  {
    echo "===== 3.0 ARM B LIVE CHECK, before any cell ====="
    echo "TS=$(now)  want disk arm B, live draft-claim count 0"
    echo "TOGGLED_FLAG=$TOGGLED  DISK_ARM_B=$disk_arm_b"
    echo "OFF=$([ -e "$OFF" ] && echo present || echo absent)  LINK=$([ -e "$LINK" ] && echo present || echo absent)"
    echo "LIVE_CLAIM_COUNT=$LIVE_CLAIM"
    echo "BANNER=$(banner_line)"
  } >> "$RESULT" 2>&1
  if [ "$TOGGLED" != 1 ] || [ "$disk_arm_b" != 1 ] || [ "$LIVE_CLAIM" != 0 ]; then
    {
      echo "OWNER ACTION: the toggle is not armed, or the live boot is not arm B, so no"
      echo "cell was fired and no arm B number was written."
      echo "  want  $OFF present, $LINK absent, and zero '$CLAIM_SHIPPED' lines"
      echo "  seen  disk arm B = $disk_arm_b, live claim count = $LIVE_CLAIM"
      echo "If the disk is still on arm B the restore trap puts it back and reboots."
      echo "Recovery from a shell:"
      echo "  mv \"$OFF\" \"$LINK\" && $CLI deploy $EXP_HEAD --no-git --timeout 900"
    } >> "$RESULT"
    if [ "$disk_arm_b" != 1 ] && [ "$live_arm_a" = 1 ]; then
      HALTED=1
    fi
    st PRE-CELLS 8 "arm B not live, no cell fired"
    exit 8
  fi
fi

# ---------- phase 3: cells on arm B, single tenant, one pass ----------
if [ "$RUN_MODE" != crossed ] && ! donep cells; then
  if [ "$RUN_MODE" = same-salt ]; then
    # sicko:keep The salts are reused on purpose: OPS-AGENT's n7 column rule says to read
    # sicko:keep cycle ms against the same salt on another boot. They are 450 apart, so the
    # sicko:keep same-boot spacing floor of 100 holds for the two draws on this one boot.
    run_n7 "$SALT_SS_1" || log "n7 draw rc=$?, recorded as produced"
    run_n7 "$SALT_SS_2" || log "n7 draw rc=$?, recorded as produced"
    st CELLS-B-SS 0 "n7 only on arm B, salts $SALT_SS_1 $SALT_SS_2"
  else
    run_cold "$SALT_COLD" || log "cold draw rc=$?, recorded as produced"
    run_n7 "$SALT_N7" || log "n7 draw rc=$?, recorded as produced"
    st CELLS-B 0 "cold+n7 on arm B"
  fi
  markdone cells
fi

if [ "$RUN_MODE" = full ] && ! donep window; then
  got=""
  for attempt in 1 2 3; do
    salt=$SALT_COLD
    [ "$attempt" = 3 ] && salt=$SALT_N7
    gate_run "B-aw-$salt-$attempt" 900 "$VENV_PY" "$BENCH/accept_window.py" \
      --base-url "$URL" --salt "$salt" --trials 3
    lg=$OUT/B-aw-$salt-$attempt.log
    {
      echo
      echo "===== B WINDOW attempt $attempt salt $salt ====="
      grep -E 'warm pass|trial[0-9]|MEAN' "$lg" 2>/dev/null
      grep -E '^SUMMARY' "$lg" 2>/dev/null
    } >> "$RESULT"
    if grep -qE 'MEAN [0-9.]+ +n=3' "$lg" 2>/dev/null; then got=$lg; break; fi
  done
  if [ -n "$got" ]; then
    grep -E '^MEAN' "$got" > "$OUT/window-B.txt"
    st B-WINDOW 0 "$(cat "$OUT/window-B.txt")"
  else
    : > "$OUT/window-B.txt"
    st B-WINDOW 5 "no n=3 read, attempts recorded"
  fi
  markdone window
fi

# ---------- phase 4: return to the shipped arm ----------
if [ "$RUN_MODE" != crossed ] && ! donep restore; then
  restore_link
  if [ ! -L "$LINK" ]; then
    {
      echo "OWNER ACTION: CRITICAL. The restore mv left no symlink at $LINK."
      echo "  baseline $OUT/artifact.txt.baseline"
      echo "  recovery mv \"$OFF\" \"$LINK\" && $CLI deploy $EXP_HEAD --no-git --timeout 900"
      echo "The lane may still be on arm B. Move it back, then deploy --no-git."
    } >> "$RESULT"
    st RESTORE-FAIL 6 "no symlink after restore"
    exit 6
  fi
  now_sha=$(sha256sum "$LINK" 2>/dev/null | cut -d' ' -f1)
  if [ -f "$OUT/DONE-toggle" ] && [ "$now_sha" != "$A_SHA" ]; then
    {
      echo "OWNER ACTION: CRITICAL. The artifact bytes changed across the campaign."
      echo "  was  $A_SHA"
      echo "  now  $now_sha"
      echo "The symlink is back on disk, so the restore trap re-deploys the shipped arm"
      echo "rather than leaving the lane on arm B in memory. Reconcile the checkpoint"
      echo "bytes before you trust this lane: $LINK resolves to $A_REAL."
    } >> "$RESULT"
    st RESTORE-SHA 6 "artifact sha mismatch"
    exit 6
  fi
  {
    echo "===== 4 ARTIFACT RESTORED ====="
    echo "TS=$(now)"
    ls -l "$LINK"
    echo "TARGET_NOW=$(readlink "$LINK")"
    echo "WANT_TARGET=$A_TARGET"
    echo "REALPATH_NOW=$(realpath "$LINK")"
    echo "WANT_REALPATH=$A_REAL"
    echo "INODE_NOW=$(stat -c %i "$LINK")"
    echo "WANT_INODE=$A_INODE"
    echo "OFF_PRESENT=$([ -e "$OFF" ] && echo yes || echo no)"
  } >> "$RESULT" 2>&1
  if ! reboot shipped yes; then
    {
      echo "OWNER ACTION: the return boot failed its gates. The artifact symlink is"
      echo "back on disk and asserted above, so the checkpoint is shipped. The lane"
      echo "itself needs a healthy boot, and no second boot was issued from here. Read"
      echo "$OUT/deploy-shipped.log and $ROOT/logs/failed-*.log now. Recovery from a"
      echo "shell, once the checkpoint is understood:"
      echo "  $CLI deploy $EXP_HEAD --no-git --timeout 900"
    } >> "$RESULT"
    LINK_BACK=1
    HALTED=1
    st CAMPAIGN-END 5 "return boot failed gates"
    exit 5
  fi
  RESTORED=1
  markdone restore
fi

W2=$OUT/boot-window-shipped.log
{
  echo "===== 5 SHIPPED-STATE ASSERTIONS, final boot ====="
  echo "TS=$(now)"
  echo "HEAD=$(git -C "$ROOT/vllm" rev-parse HEAD)"
  echo "TREE=$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')"
  echo "LAST_GOOD=$(cat "$ROOT/state/last_good" 2>/dev/null)"
  echo "INSTALLED_WHEEL=$(cat "$ROOT/state/installed_wheel" 2>/dev/null)"
  echo "DROPIN_DIR_PRESENT=$([ -e "$DROPIN_DIR" ] && echo yes || echo no)"
  echo "DRAFT_HEAD=$(grep -m1 -o "$CLAIM_SHIPPED" "$W2")"
  echo "DRAFT_HEAD_COUNT=$(claim_count "$W2")"
  echo "ARMS_ENV=$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)  serving-tree read, gate ARMS_ON wants neither key at 1"
  echo "POOL=$(grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$W2")"
  echo "ERROR_COUNT=$(grep -c ERROR "$W2")"
  echo "--- artifact, shipped form ---"
  ls -l "$LINK" "$OFF" 2>&1
  echo "TARGET_NOW=$(readlink "$LINK" 2>/dev/null)"
  echo "REALPATH_NOW=$(realpath "$LINK" 2>/dev/null)"
  echo "INODE_NOW=$(stat -c %i "$LINK" 2>/dev/null)"
  echo "SHA256_NOW=$(sha256sum "$LINK" 2>/dev/null | cut -d' ' -f1)"
  echo "--- per-rank weights on the return boot ---"
  grep -o 'Model loading took [0-9.]* GiB memory and [0-9.]* seconds' "$W2"
  "$CLI" status 2>&1
} >> "$RESULT" 2>&1

final_fail=""
[ -L "$LINK" ] || final_fail="$final_fail ARTIFACT_NOT_A_SYMLINK"
[ -e "$OFF" ] && final_fail="$final_fail OFF_NAME_STILL_PRESENT"
[ "$(readlink "$LINK" 2>/dev/null)" = "$A_TARGET" ] || final_fail="$final_fail ARTIFACT_TARGET_CHANGED"
[ "$(realpath "$LINK" 2>/dev/null)" = "$A_REAL" ] || final_fail="$final_fail ARTIFACT_REALPATH_CHANGED"
[ "$(stat -c %i "$LINK" 2>/dev/null)" = "$A_INODE" ] || final_fail="$final_fail ARTIFACT_INODE_CHANGED"
[ "$(sha256sum "$LINK" 2>/dev/null | cut -d' ' -f1)" = "$A_SHA" ] || final_fail="$final_fail ARTIFACT_SHA_CHANGED"
[ "$(claim_count "$W2")" -ge 1 ] || final_fail="$final_fail ARM_A_CLAIM_ABSENT"
[ -e "$DROPIN_DIR" ] && final_fail="$final_fail DROPIN_DIR"
[ -z "$(tree_env '^EXT_KV=1')" ] || final_fail="$final_fail EXT_KV_STILL_SET"
[ -z "$(tree_env 'VLLM_QWEN4EXP_(DRAFT|DENSE)_W8A8=1')" ] || final_fail="$final_fail ARMS_ON"
rust_base=$(sed -n 's/^RUST=//p' "$OUT/env-baseline.txt")
[ -n "$rust_base" ] || final_fail="$final_fail RUST_BASELINE_EMPTY"
[ "$(keysig VLLM_USE_RUST_FRONTEND)" = "$rust_base" ] \
  || final_fail="$final_fail RUST_ENV_CHANGED_FROM_BASELINE"
arms_base=$(sed -n 's/^ARMS=//p' "$OUT/env-baseline.txt")
[ -n "$arms_base" ] || final_fail="$final_fail ARMS_BASELINE_EMPTY"
[ "$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)" = "$arms_base" ] \
  || final_fail="$final_fail ARM_ENV_CHANGED_FROM_BASELINE"
model_base=$(sed -n 's/^MODELVAR=//p' "$OUT/env-baseline.txt")
[ -n "$model_base" ] || final_fail="$final_fail MODEL_BASELINE_EMPTY"
[ "$(keysig MODEL)" = "$model_base" ] \
  || final_fail="$final_fail MODEL_ENV_CHANGED_FROM_BASELINE"
vkeys_base=$(sed -n 's/^VLLMKEYS=//p' "$OUT/env-baseline.txt")
[ -n "$vkeys_base" ] || final_fail="$final_fail VLLMKEYS_BASELINE_EMPTY"
[ "$(envsig '^VLLM_[A-Z0-9_]*=')" = "$vkeys_base" ] \
  || final_fail="$final_fail VLLM_ENV_CHANGED_FROM_BASELINE"
if [ -n "$final_fail" ]; then
  {
    echo "FINAL-ASSERT FAIL:$final_fail"
    echo "  want target  $A_TARGET"
    echo "  want real    $A_REAL"
    echo "  want inode   $A_INODE"
    echo "  want sha     $A_SHA"
    echo "Recovery from a shell, if the symlink needs putting back by hand:"
    echo "  mv \"$OFF\" \"$LINK\" && $CLI deploy $EXP_HEAD --no-git --timeout 900"
    echo "OWNER ACTION: the lane did not return to the shipped state. Reconcile before"
    echo "serving traffic. See $RESULT and $OUT/artifact.txt.baseline."
  } >> "$RESULT"
  st FINAL-ASSERT 7 "$final_fail"
  exit 7
fi
st PHASE-4 0 "shipped arm restored and asserted"
# sicko:keep The shipped state is asserted above on the boot that this run left live, on both
# sicko:keep modes, so the restore trap must not boot the lane a second time on the way out.
RESTORED=1

# ---------- phase 5: verdict, comparison only ----------
"$VENV_PY" - "$OUT" "$RUN_MODE" "$SALT_SS_1" "$A_SS1_CYCLE" "$A_SS1_TPC" \
    "$SALT_SS_2" "$A_SS2_CYCLE" "$A_SS2_TPC" >> "$RESULT" <<'PYEOF'
import glob, json, os, re, statistics, sys

out = sys.argv[1]
mode = sys.argv[2] if len(sys.argv) > 2 else "full"
# sicko:keep Arm A n7 same-salt reference pairs, carried in as argv so the literals live
# sicko:keep once in the shell constants above: salt, cycle ms, tok/cycle.
SS_REF = [{"salt": sys.argv[i], "cycle": float(sys.argv[i + 1]),
           "tpc": float(sys.argv[i + 2])}
          for i in range(3, len(sys.argv) - 2, 3)]
LIT = {"sust": 225.3, "ttft": 60.90, "pool": 5373134, "acc": 4.950,
       "cycle": 40.38, "tpc": 34.0}
TPC_LO, TPC_HI = 34.0, 34.9
NOISE = 7.0
# sicko:keep Crossed mode terms. BOOT_SPREAD is the plateau cycle ms spread that OPS-AGENT
# sicko:keep records across four shipped boots of one tree (7.1 percent), the noise a cross-boot
# sicko:keep arm comparison is measured against. T_DF3_95 is the two sided 95 percent Student t
# sicko:keep multiplier at three degrees of freedom, the four boot-matched differences minus one.
# sicko:keep RANGE_SIGMA is the expected range of two normal draws as a multiple of sigma, which
# sicko:keep is 2 / sqrt(pi); it turns the observed two-boot range into a one-boot sigma. The
# sicko:keep floor terms are the draft head geometry: 248320 target rows minus 49508 shipped rows,
# sicko:keep 2560 columns, 2 bytes, read 4 times per decode step, at the 1330 GB/s pure read
# sicko:keep ceiling measured in experiments/0002-n7-diagnostic-SPEC.md.
BOOT_SPREAD = 7.1
T_DF3_95 = 3.182
RANGE_SIGMA = 1.128
FLOOR_ROWS_A, FLOOR_ROWS_B = 49508, 248320
FLOOR_COLS, FLOOR_BYTES, FLOOR_PASSES, FLOOR_GBPS = 2560, 2, 4, 1330.0
FLOOR_GBPS_SITU = 895.0
LIT_POOL_A, LIT_POOL_B = 5373134, 5423880
ACC_FLOOR = 4.90
PLATEAU_MIN_S = 10.0
COLLAPSE_MATCH = 0.0
TPC_MATCH_TOL = 1.0


def guards(r):
    # sicko:keep match is not a validity gate: no n7 draw on this tree has ever met 1.0.
    bg = (r.get("bg_drafts_pre") or 0) + (r.get("bg_drafts_post") or 0)
    return bg == 0 and (r.get("preemptions") or 0) == 0


def collapsed(r):
    """A matched-tail fraction of 0.0 is the acceptance collapse signature."""
    m = r.get("tail_match_frac")
    return m is not None and m <= COLLAPSE_MATCH


def plateau(r):
    """n7 plateau cycle ms for one row, the rule validated on this run's own JSONs."""
    acc = r.get("acc_window_len") or r.get("mean_acceptance_length")
    hi = r.get("wall_s") or 0.0
    lo = r.get("ttft_max_s") or 0.0
    ticks = [(x, v) for x, v in (r.get("samples") or []) if lo <= x <= hi and v > 0]
    if len(ticks) < 3 or not acc:
        return None
    seed = max(range(len(ticks)), key=lambda k: ticks[k][1])
    keep = 0.7 * ticks[seed][1]
    i = seed
    while i - 1 >= 0 and ticks[i - 1][1] >= keep:
        i -= 1
    j = seed
    while j + 1 < len(ticks) and ticks[j + 1][1] >= keep:
        j += 1
    win = ticks[i:j + 1]
    span = win[-1][0] - win[0][0]
    mrate = statistics.median([v for _, v in win])
    tpc = (r.get("concurrency") or 0) * acc
    return {"n": len(ticks), "span": span, "mrate": mrate, "tpc": tpc, "acc": acc,
            "cyc": 1000.0 * tpc / mrate, "ok": span >= PLATEAU_MIN_S}


def plateau_cyc(rs):
    """Median plateau cycle ms over the rows with a qualifying window, else None."""
    ps = [p for p in (plateau(r) for _, r in rs) if p and p["ok"]]
    if not ps:
        return None
    return {"cyc": statistics.median([p["cyc"] for p in ps]),
            "tpc": statistics.median([p["tpc"] for p in ps]),
            "span": statistics.median([p["span"] for p in ps]), "n": len(ps)}


# sicko:keep plateau_all is plateau_cyc plus the median window rate and acceptance. The rule that
# sicko:keep reproduces every published figure is plateau(), unchanged, and both readers share it.
def plateau_all(rs):
    """plateau_cyc plus the median window rate and acceptance, for the crossed table."""
    ps = [p for p in (plateau(r) for _, r in rs) if p and p["ok"]]
    if not ps:
        return None

    def md(k):
        return statistics.median([p[k] for p in ps])

    return {"cyc": md("cyc"), "tpc": md("tpc"), "span": md("span"), "n": len(ps),
            "rows": len(rs), "mrate": md("mrate"), "acc": md("acc")}


def crossed_boot_table():
    """The per-boot records the campaign wrote: boot, arm, cells owed, pid, claim, pool."""
    rows = []
    path = os.path.join(out, "crossed-boots.tsv")
    if not os.path.exists(path):
        return rows
    for line in open(path, errors="ignore"):
        p = line.rstrip("\n").split("\t")
        if len(p) < 6:
            continue
        rows.append({"boot": p[0], "arm": p[1], "cells": p[2], "pid": p[3], "claim": p[4],
                     "pool": p[5], "rec": p[6] if len(p) > 6 else ""})
    return rows


def crossed_cell_table():
    """Every X<boot><arm>-n7-<salt>.json, keyed (boot, arm, salt), read with plateau()."""
    cells, notes = {}, []
    for path in sorted(glob.glob(os.path.join(out, "X*-n7-*.json"))):
        m = re.match(r"^X(\d+)([AB])-n7-(\d+)\.json$", os.path.basename(path))
        if not m:
            continue
        boot, arm, salt = m.group(1), m.group(2), m.group(3)
        try:
            d = json.load(open(path))
        except Exception:
            notes.append("  UNREADABLE %s" % os.path.basename(path))
            continue
        rows = [(os.path.basename(path), r) for r in d.get("rows") or []]
        kept = [x for x in rows if guards(x[1])]
        dropped = [x for x in rows if not guards(x[1])]
        matches = [r.get("tail_match_frac") for _, r in kept]
        matches = [x for x in matches if x is not None]
        cells[(boot, arm, salt)] = {
            "p": plateau_all(kept), "kept": kept, "dropped": dropped,
            "file": os.path.basename(path),
            "match": statistics.median(matches) if matches else None}
    return cells, notes


def pct(new, old):
    """Percent change of new against old, with the division spelled out."""
    return 100.0 * (new - old) / old


def crossed_pairs(boots):
    """Boot pairs of the crossed schedule: each arm B boot with the arm A boot that precedes it.

    Returns [(round, arm A boot, arm B boot)] in schedule order, so pair 1 is the live boot
    against the first arm B boot and pair 2 the second arm A boot against the second arm B boot.
    """
    a = [b["boot"] for b in boots if b["arm"] == "A" and b["cells"] != "0"]
    bb = [b["boot"] for b in boots if b["arm"] == "B" and b["cells"] != "0"]
    return [(i + 1, a[i], bb[i]) for i in range(min(len(a), len(bb)))]


def crossed_math(boots, cells, salts, pairs):
    """The crossed arithmetic in one place, so every printed figure has one source.

    Returns (v, blockers). v holds the boot-matched differences, the within-arm across-boot
    spreads, their mean, the interval built from those observed spreads, and the verdict state.
    blockers lists what stopped a figure from being built; a non-empty list rules out RESOLVED.
    """
    v, blockers = {}, []
    v["state"] = "NOT-DECIDABLE"
    v["why"] = "no estimate could be built"

    def cy(boot, arm, salt):
        c = cells.get((boot, arm, salt))
        return c["p"]["cyc"] if c and c["p"] else None

    a_boots = [b["boot"] for b in boots if b["arm"] == "A" and b["cells"] != "0"]
    b_boots = [b["boot"] for b in boots if b["arm"] == "B" and b["cells"] != "0"]
    if len(pairs) < 2 or len(a_boots) < 2 or len(b_boots) < 2:
        blockers.append("the design needs two arm A boots with cells and two arm B boots with"
                        " cells; %d pair(s) are on disk" % len(pairs))
    diffs = {}
    for rn, ab, bb in pairs:
        if int(bb) < int(ab):
            blockers.append("pair %d is out of order: arm B boot %s precedes arm A boot %s"
                            % (rn, bb, ab))
            continue
        for salt in salts:
            a = cy(ab, "A", salt)
            b = cy(bb, "B", salt)
            if a is None:
                blockers.append("salt %s, arm A boot %s: no qualifying plateau" % (salt, ab))
            if b is None:
                blockers.append("salt %s, arm B boot %s: no qualifying plateau" % (salt, bb))
            if a is None or b is None:
                continue
            diffs[(rn, salt)] = {"rn": rn, "salt": salt, "a": a, "b": b, "ab": ab, "bb": bb,
                                 "d": 100.0 * (b - a) / a, "ms": b - a}
    v["diffs"] = diffs
    need = 2 * len(salts)
    if len(diffs) != need:
        blockers.append("%d of %d boot-matched differences could be built" % (len(diffs), need))

    spreads = {}
    for arm, blist in (("A", a_boots), ("B", b_boots)):
        if len(blist) != 2:
            continue
        for salt in salts:
            xs = [cy(blist[0], arm, salt), cy(blist[1], arm, salt)]
            if any(x is None for x in xs):
                continue
            mean = (xs[0] + xs[1]) / 2.0
            spreads[(arm, salt)] = {"x": xs, "boots": blist, "mean": mean,
                                    "pct": 100.0 * abs(xs[1] - xs[0]) / mean}
    v["spreads"] = spreads
    if len(spreads) != 2 * len(salts):
        blockers.append("the boot term needs both arms read on two boots at each salt; %d of %d"
                        " spreads are on disk" % (len(spreads), 2 * len(salts)))
    if not diffs or not spreads:
        if blockers:
            v["why"] = "; ".join(blockers)
        return v, blockers

    ds = [diffs[k]["d"] for k in sorted(diffs)]
    v["ds"] = ds
    v["E"] = sum(ds) / len(ds)
    v["ms_mean"] = sum(diffs[k]["ms"] for k in sorted(diffs)) / len(ds)
    rs = [spreads[k]["pct"] for k in sorted(spreads)]
    v["rs"] = rs
    v["R"] = sum(rs) / len(rs)
    if len(ds) < 2:
        blockers.append("the interval needs at least two differences")
        v["why"] = "; ".join(blockers)
        return v, blockers
    v["sd"] = statistics.stdev(ds)
    v["half_diff"] = T_DF3_95 * v["sd"] / (len(ds) ** 0.5)
    v["sigma"] = v["R"] / RANGE_SIGMA
    v["half_boot"] = 2.0 * v["sigma"]
    v["H"] = max(v["half_diff"], v["half_boot"])
    v["lo"] = v["E"] - v["H"]
    v["hi"] = v["E"] + v["H"]
    agree = []
    for salt in salts:
        vs = [diffs[(rn, salt)]["d"] for rn, _ab, _bb in pairs if (rn, salt) in diffs]
        agree.append((salt, len(vs) == 2 and vs[0] != 0 and vs[0] * vs[1] > 0))
    v["agree"] = agree
    if blockers:
        v["why"] = "; ".join(blockers)
        return v, blockers
    if not all(x[1] for x in agree):
        v["why"] = ("the two boot pairs run in opposite directions at salt %s, so averaging them"
                    " would cancel an effect against a noise draw"
                    % ", ".join(str(s) for s, ok in agree if not ok))
        return v, blockers
    if abs(v["E"]) + v["H"] < BOOT_SPREAD:
        v["state"] = "RESOLVED-FLAT"
        v["why"] = ("|%+.3f| + %.3f = %.3f stays under the %.1f percent boot spread, so the whole"
                    " interval sits inside the noise and this run claims no change in either"
                    " direction" % (v["E"], v["H"], abs(v["E"]) + v["H"], BOOT_SPREAD))
        return v, blockers
    if abs(v["E"]) > v["H"] and abs(v["E"]) > v["R"]:
        v["state"] = "RESOLVED"
        v["why"] = ("|%+.3f| is over the interval half-width %.3f and over the boot term %.3f,"
                    " with both boot pairs in the same direction at both salts, so arm B is %s"
                    " per decode cycle than arm A"
                    % (v["E"], v["H"], v["R"], "slower" if v["E"] > 0 else "faster"))
        return v, blockers
    v["why"] = ("|%+.3f| is not over both the half-width %.3f and the boot term %.3f, so the"
                " effect sits inside the noise this run measured" % (v["E"], v["H"], v["R"]))
    return v, blockers


def crossed_diff_lines(v, salts, pairs):
    """The four boot-matched differences, each with its two source cells."""
    L = ["", "BOOT-MATCHED DIFFERENCES, arm B minus arm A in plateau cycle ms"]
    if not pairs:
        L.append("  no boot pair is on disk, so there is no difference to print")
        return L
    for salt in salts:
        L.append("")
        L.append("  SALT %s" % salt)
        got = []
        for rn, ab, bb in pairs:
            d = v["diffs"].get((rn, salt))
            if not d:
                L.append("    pair %d (arm A boot %s, arm B boot %s): no read" % (rn, ab, bb))
                continue
            L.append("    pair %d: arm A boot %s %s ms, arm B boot %s %s ms"
                     % (rn, ab, f(d["a"], 3), bb, f(d["b"], 3)))
            L.append("      d%d = (B - A) / A * 100 = (%s - %s) / %s * 100 = %+.3f percent,"
                     " which is %+.3f ms"
                     % (rn, f(d["b"], 3), f(d["a"], 3), f(d["a"], 3), d["d"], d["ms"]))
            got.append(d["d"])
        if len(got) == 2:
            L.append("    pairs %s sign: %+.3f and %+.3f, %.3f points apart"
                     % ("agree in" if got[0] * got[1] > 0 else "DISAGREE in", got[0], got[1],
                        abs(got[0] - got[1])))
    return L


def crossed_spread_lines(v, salts):
    """The boot term: one arm, its two boots, the same salt."""
    L = ["", "BOOT TERM, the same arm on its own two boots"]
    keys = sorted(v["spreads"])
    if not keys:
        L.append("  no arm was read on two boots at both salts, so the boot term is unmeasured")
        return L
    for arm, salt in keys:
        s = v["spreads"][(arm, salt)]
        L.append("  arm %s salt %s: boot %s %s ms, boot %s %s ms"
                 % (arm, salt, s["boots"][0], f(s["x"][0], 3), s["boots"][1], f(s["x"][1], 3)))
        L.append("    spread = |%s - %s| / mean %s * 100 = %s / %s * 100 = %.3f percent"
                 % (f(s["x"][0], 3), f(s["x"][1], 3), f(s["mean"], 3),
                    f(abs(s["x"][1] - s["x"][0]), 3), f(s["mean"], 3), s["pct"]))
    if "R" in v:
        L.append("  R = (%s) / %d = %.3f percent"
                 % (" + ".join("%.3f" % x for x in v["rs"]), len(v["rs"]), v["R"]))
    return L


def crossed_estimate_lines(v):
    """The mean of the boot-matched differences and the interval from the observed spreads."""
    L = ["", "PRIMARY ESTIMATE, the mean of the boot-matched differences"]
    if "E" not in v:
        L.append("  no estimate: the verdict block lists what is missing")
        return L
    L.append("  E = (%s) / %d = %+.3f / %d = %+.3f percent"
             % (" + ".join("%+.3f" % x for x in v["ds"]), len(v["ds"]), sum(v["ds"]),
                len(v["ds"]), v["E"]))
    L.append("  sd of those %d differences = %.3f points, on %d - 1 = %d degrees of freedom"
             % (len(v["ds"]), v["sd"], len(v["ds"]), len(v["ds"]) - 1))
    L.append("  half-width from the differences = t * sd / sqrt(n) = %.3f * %.3f / %.3f ="
             " %.3f percent" % (T_DF3_95, v["sd"], len(v["ds"]) ** 0.5, v["half_diff"]))
    L.append("  one-boot sigma from the boot term = R / 1.128 = %.3f / 1.128 = %.3f percent"
             % (v["R"], v["sigma"]))
    L.append("  half-width from the boot term = 2 * sigma = 2 * %.3f = %.3f percent"
             % (v["sigma"], v["half_boot"]))
    L.append("  H = the wider of %.3f and %.3f = %.3f percent"
             % (v["half_diff"], v["half_boot"], v["H"]))
    L.append("  interval = E +/- H = %+.3f +/- %.3f = %+.3f to %+.3f percent"
             % (v["E"], v["H"], v["lo"], v["hi"]))
    L.append("  The interval rests on four boots in total, two per arm. It would widen with")
    L.append("  fewer, because the boot term it is built from is itself only two points per arm,")
    L.append("  one degree of freedom each.")
    return L


def crossed_noise_lines(v):
    """The same estimate against the documented boot spread, so a reader can place it."""
    L = ["", "AGAINST THE BOOT SPREAD OF RECORD, %.1f percent" % BOOT_SPREAD]
    L.append("OPS-AGENT records a %.1f percent plateau cycle ms spread across four shipped boots"
             % BOOT_SPREAD)
    L.append("of one tree, which is the noise a cross-boot arm comparison inherits.")
    if "E" not in v:
        L.append("  no estimate, so nothing to place")
        return L
    for tag, x in (("E", v["E"]), ("lo", v["lo"]), ("hi", v["hi"])):
        L.append("  %s / %.1f = %+.3f / %.1f = %s"
                 % (tag, BOOT_SPREAD, x, BOOT_SPREAD, f(x / BOOT_SPREAD, 3)))
    out = v["lo"] > BOOT_SPREAD or v["hi"] < -BOOT_SPREAD
    L.append("  the interval lies wholly outside the %.1f percent boot spread: %s, so the effect"
             " %s the" % (BOOT_SPREAD, "yes" if out else "no",
                          "clears" if out else "does not clear"))
    L.append("  noise it is measured against.")
    L.append("  this run's own boot term R = %s percent, against that documented %.1f percent"
             % (f(v.get("R"), 3), BOOT_SPREAD))
    return L


def crossed_rate_lines(cells, boots, salts):
    """The ms-per-emitted-token column, labelled for what it is: a rate ratio."""
    L = ["", "RATE RATIO, cycle ms divided by tok/cycle"]
    for b in boots:
        if b["cells"] == "0":
            continue
        for salt in salts:
            c = cells.get((b["boot"], b["arm"], salt))
            if not c or not c["p"]:
                continue
            p = c["p"]
            L.append("  boot %s arm %s salt %s: %s / %s = %s ms per emitted token, which is"
                     " 1000 / %s" % (b["boot"], b["arm"], salt, f(p["cyc"], 3), f(p["tpc"], 2),
                                     f(p["cyc"] / p["tpc"], 4), f(p["mrate"], 2)))
    L.append("  That column is algebraically 1000 / median_rate, because cycle ms is built from")
    L.append("  the same rate. It is a rate ratio that acceptance dominates, and it is not the")
    L.append("  head's cost. No figure above is built from it.")
    return L


def crossed_floor_lines(v, cells):
    """The read traffic the truncation skips, printed as a cross-check and nothing more."""
    rows = FLOOR_ROWS_B - FLOOR_ROWS_A
    total = rows * FLOOR_COLS * FLOOR_BYTES * FLOOR_PASSES
    ms = total / (FLOOR_GBPS * 1e9) * 1000.0
    situ = total / (FLOOR_GBPS_SITU * 1e9) * 1000.0
    L = ["", "GEOMETRIC FLOOR, a cross-check and nothing more"]
    L.append("  rows the truncation skips = %d - %d = %d" % (FLOOR_ROWS_B, FLOOR_ROWS_A, rows))
    L.append("  bytes per step = %d rows * %d cols * %d bytes * %d passes = %d bytes"
             % (rows, FLOOR_COLS, FLOOR_BYTES, FLOOR_PASSES, total))
    L.append("  floor = %d bytes / (%.0f * 1e9 bytes/s) * 1000 = %.3f ms per step"
             % (total, FLOOR_GBPS, ms))
    L.append("  at the %.0f GB/s pure-read ceiling of 0002-n7-diagnostic-SPEC.md" % FLOOR_GBPS)
    a_cyc = [c["p"]["cyc"] for (_b, arm, _s), c in cells.items() if arm == "A" and c["p"]]
    if a_cyc:
        am = sum(a_cyc) / len(a_cyc)
        L.append("  against this run's arm A cycle mean %s ms: %.3f / %s * 100 = %.2f percent"
                 % (f(am, 3), ms, f(am, 3), 100.0 * ms / am))
    if "ms_mean" in v:
        L.append("  this run's mean gap = %+.3f ms, so the measurement %s the floor"
                 % (v["ms_mean"], "clears" if v["ms_mean"] >= ms else "does not reach"))
    L.append("  %.0f GB/s is the in-situ rate in THEORY.md 3.3, which prices the same traffic at"
             % FLOOR_GBPS_SITU)
    L.append("  %.3f ms, so read %.3f ms as the optimistic end of the floor." % (situ, ms))
    return L


def crossed_verdict_lines(v, blockers, boots):
    """The verdict and the tests that produced it, each with its operands."""
    L = ["", "VERDICT"]
    for b in blockers:
        L.append("  BLOCKER: %s" % b)
    if "E" in v and "H" in v:
        L.append("  test, sign agreement at both salts: %s"
                 % ", ".join("salt %s %s" % (s, "agrees" if ok else "DISAGREES")
                             for s, ok in v["agree"]))
        L.append("  test, flat: |%+.3f| + %.3f = %.3f < %.1f is %s"
                 % (v["E"], v["H"], abs(v["E"]) + v["H"], BOOT_SPREAD,
                    "yes" if abs(v["E"]) + v["H"] < BOOT_SPREAD else "no"))
        L.append("  test, over its interval: %.3f > %.3f is %s"
                 % (abs(v["E"]), v["H"], "yes" if abs(v["E"]) > v["H"] else "no"))
        L.append("  test, over the boot term: %.3f > %.3f is %s"
                 % (abs(v["E"]), v["R"], "yes" if abs(v["E"]) > v["R"] else "no"))
    L.append("  %s" % v["state"])
    L.append("  because %s" % v["why"])
    nb = len(set(b["pid"] for b in boots if b["cells"] != "0"))
    nd = len(v.get("ds", []))
    L.append("  %d boots contributed cells, so the %d boot-matched differences carry"
             % (nb, nd))
    L.append("  %d - 1 = %d degrees of freedom, and the boot term rests on two boots per arm,"
             % (nd, max(nd - 1, 0)))
    L.append("  one degree each. This design settles the sign and the size class of the cost.")
    L.append("  A figure tighter than about twice the observed boot term is out of its reach,")
    L.append("  and fewer boots than four would widen it further.")
    return L


def crossed_cell_lines(boots, cells, salts):
    """The crossed cell table, one row per cell, guards beside it."""
    L = ["", "CELLS"]
    L.append("  boot arm        pid     salt      acc   match  med_rate  window_s"
             "  tok/cycle  cycle_ms  guards")
    read = 0
    for b in boots:
        if b["cells"] == "0":
            L.append("  %4s %3s %11s    --       --      --        --         --        --"
                     "        --      verification boot, no cell owed"
                     % (b["boot"], b["arm"], b["pid"]))
            continue
        for salt in salts:
            c = cells.get((b["boot"], b["arm"], salt))
            if not c:
                L.append("  %4s %3s %11s %7s  no draw file on disk"
                         % (b["boot"], b["arm"], b["pid"], salt))
                continue
            for _, r in c["dropped"]:
                L.append("      DROPPED %s: bg=%.0f preempts=%.0f match=%s"
                         % (c["file"], (r.get("bg_drafts_pre") or 0)
                            + (r.get("bg_drafts_post") or 0), r.get("preemptions") or 0,
                            r.get("tail_match_frac")))
            p = c["p"]
            if not p:
                why = "no row passed the guards" if not c["kept"] \
                    else "no window over %.1f s" % PLATEAU_MIN_S
                L.append("  %4s %3s %11s %7s  %8s %7s        --         --        --        --"
                         "      %s"
                         % (b["boot"], b["arm"], b["pid"], salt,
                            f(c["kept"][0][1].get("acc_window_len"), 4) if c["kept"] else "NA",
                            f(c["match"], 3) if c["match"] is not None else "NA", why))
                continue
            read += 1
            guard = "bg 0 preempts 0 rows %d" % p["n"]
            if any(collapsed(r) for _, r in c["kept"]):
                guard += " SUSPECT"
            L.append("  %4s %3s %11s %7s %8s %7s %9s %9s %10s %9s  %s"
                     % (b["boot"], b["arm"], b["pid"], salt, f(p["acc"], 4), f(c["match"], 3),
                        f(p["mrate"], 2), f(p["span"], 2), f(p["tpc"], 2), f(p["cyc"], 3),
                        guard))
    L.append("  %d of %d cells read." % (read, 4 * len(salts)))
    return L


def crossed_report():
    L = ["", "===== E3 CROSSED VERDICT: two arms on two boots each, the same two salts ====="]
    boots = crossed_boot_table()
    cells, notes = crossed_cell_table()
    salts = [x["salt"] for x in SS_REF]
    pairs = crossed_pairs(boots)
    v, blockers = crossed_math(boots, cells, salts, pairs)
    L.append("arm A = the truncated 49508-row draft head, the shipped lane")
    L.append("arm B = the target 248320-row head, artifact renamed away")
    L.append("The toggle is read at model init, so one boot cannot host both arms. --same-salt"
             " read arm B")
    L.append("on one boot against arm A constants from another, which aliased arm to boot. Here"
             " the arms")
    L.append("alternate over boots: a boot-matched difference compares the arms across adjacent")
    L.append("boots, and the boot term is measured on this run's own data rather than borrowed.")
    L.append("This mode fires the n7 cell only, with no cold cell and no accept-window phase, so"
             " the")
    L.append("%.2f acceptance floor is NOT READ by this run. Cadence only." % ACC_FLOOR)
    L.append("Plateau rule, the rule already in this block, which reproduces every published")
    L.append("figure: ticks are the samples with ttft_max_s <= x <= wall_s and rate above 0; the")
    L.append("window is the run of ticks around the fastest that stays at or above 70 percent of")
    L.append("it; tok/cycle = concurrency * acc_window_len; cycle ms = 1000 * tok/cycle / median")
    L.append("window rate; a window under %.1f s is not a read. Every percentage prints its"
             " operands" % PLATEAU_MIN_S)
    L.append("and divides by arm A. A positive figure means arm B, the full head, costs more per")
    L.append("decode cycle. Guards per row: bg drafts 0 before and after, preemptions 0.")
    L.append("gate_run aborts the run on BOOTMARK-SAME=no, so no cell spans a restart.")
    L.append("tail_match_frac prints on every row and never gates a row.")
    L.append("")
    L.append("BOOTS, one record per boot, read off that boot's own log window:")
    L.append("  boot arm cells        pid  claim     pool")
    for b in boots:
        L.append("  %4s %3s %5s %11s %5s %8s"
                 % (b["boot"], b["arm"], b["cells"], b["pid"], b["claim"], b["pool"]))
    if len(boots) < 5:
        L.append("  %d of 5 boot records on disk, so this schedule is incomplete" % len(boots))
    for n in notes:
        L.append(n)
    L.append("  The pool line corroborates the arm: %d on arm A, %d on arm B on this tree. A"
             % (LIT_POOL_A, LIT_POOL_B))
    L.append("  boot whose claim line and pool line name different arms never reaches a cell.")
    L.extend(crossed_cell_lines(boots, cells, salts))
    L.extend(crossed_diff_lines(v, salts, pairs))
    L.extend(crossed_spread_lines(v, salts))
    L.extend(crossed_estimate_lines(v))
    L.extend(crossed_noise_lines(v))
    L.extend(crossed_rate_lines(cells, boots, salts))
    L.extend(crossed_floor_lines(v, cells))
    L.extend(crossed_verdict_lines(v, blockers, boots))
    return L


def draws(pattern):
    """Split the rows in one file group into guard-passing and guard-failing."""
    kept, dropped = [], []
    for path in sorted(glob.glob(os.path.join(out, pattern))):
        try:
            d = json.load(open(path))
        except Exception:
            continue
        for r in d.get("rows") or []:
            row = (os.path.basename(path), r)
            (kept if guards(r) else dropped).append(row)
    return kept, dropped


def window_mean(path):
    """The arm B window MEAN, or None unless the read returned n=3."""
    if not os.path.exists(path):
        return None
    for line in open(path, errors="ignore"):
        m = re.match(r"^MEAN\s+([0-9.]+)\s+n=(\d+)", line)
        if m:
            return float(m.group(1)) if m.group(2) == "3" else None
    return None


def verdict(gain, blockers):
    if blockers:
        return ["  VERDICT: NO-READ, %s. No gain is claimed from this pair."
                % "; ".join(blockers)]
    return ["  %+.2f versus the %.0f percent floor: %s"
            % (gain, NOISE, "outside the floor" if abs(gain) >= NOISE
               else "inside the floor, so one draw carries no claim on its own")]


def in_band(tpc):
    """Band test at the printed precision, so the number and the verdict agree."""
    v = round(tpc, 1)
    return v, (TPC_LO <= v <= TPC_HI)


def med(rs, key):
    vals = [r[1].get(key) for r in rs]
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def pool_of(window):
    if not os.path.exists(window):
        return None
    txt = open(window, errors="ignore").read()
    m = re.search(r"GPU KV cache size: ([0-9,]+) tokens", txt)
    return int(m.group(1).replace(",", "")) if m else None


def f(x, nd=2):
    return "NA" if x is None else ("%.*f" % (nd, x))


def pair_lines(ref):
    """One salt: arm B's plateau read against arm A's constant, arithmetic and all."""
    salt, acyc, atpc = ref["salt"], ref["cycle"], ref["tpc"]
    L = ["", "SALT %s" % salt]
    L.append("  arm A is a constant in this script, not a draw of this run: cycle %s ms"
             " at %s tok/cycle" % (f(acyc, 3), f(atpc, 2)))
    L.append("  arm A provenance: tree 286b4172a7, boot MainPID 14347, salt %s" % salt)
    L.append("  arm A ms per token of cycle = %s / %s = %s"
             % (f(acyc, 3), f(atpc, 2), f(acyc / atpc, 4)))
    kept, dropped = draws("B-n7-%s.json" % salt)
    for name, r in dropped:
        bg = (r.get("bg_drafts_pre") or 0) + (r.get("bg_drafts_post") or 0)
        L.append("  DROPPED %s: bg=%.0f preemptions=%.0f match=%s"
                 % (name, bg, r.get("preemptions") or 0, r.get("tail_match_frac")))
    if not kept:
        L.append("  VERDICT: NOT-DECIDABLE, no arm B row at this salt passed the "
                 "guards")
        return L, None
    name, r = kept[0]
    bg = (r.get("bg_drafts_pre") or 0) + (r.get("bg_drafts_post") or 0)
    susp = collapsed(r)
    L.append("  kept %s: bg=%.0f preemptions=%.0f match=%s accwin=%s%s"
             % (name, bg, r.get("preemptions") or 0, r.get("tail_match_frac"),
                f(r.get("acc_window_len"), 4), " SUSPECT" if susp else ""))
    ps = [p for p in (plateau(row) for _, row in kept) if p]
    good = [p for p in ps if p["ok"]]
    if not good:
        why = ("no window of ticks at all" if not ps
               else "window %s s is under the %.1f s floor"
                    % (f(ps[0]["span"], 2), PLATEAU_MIN_S))
        L.append("  VERDICT: NOT-DECIDABLE, %s, so arm B has no qualifying plateau here"
                 % why)
        return L, None
    bcyc = statistics.median([p["cyc"] for p in good])
    btpc = statistics.median([p["tpc"] for p in good])
    bspan = statistics.median([p["span"] for p in good])
    brate = statistics.median([p["mrate"] for p in good])
    L.append("  B plateau: %d of %d row(s) qualify, window %s s (floor %.1f s),"
             " median rate %s tok/s"
             % (len(good), len(ps), f(bspan, 2), PLATEAU_MIN_S, f(brate, 2)))
    L.append("  B tok/cycle = concurrency %s * acc_window_len %s = %s"
             % (r.get("concurrency"), f(r.get("acc_window_len"), 4), f(btpc, 2)))
    L.append("  B cycle ms  = 1000 * %s / %s = %s"
             % (f(btpc, 2), f(brate, 2), f(bcyc, 3)))
    raw = 100.0 * (bcyc - acyc) / acyc
    L.append("  raw percent = (B - A) / A * 100 = (%s - %s) / %s * 100 = %+.2f"
             % (f(bcyc, 3), f(acyc, 3), f(acyc, 3), raw))
    amt = acyc / atpc
    bmt = bcyc / btpc
    norm = 100.0 * (bmt - amt) / amt
    L.append("  ms per token of cycle: A = %s / %s = %s   B = %s / %s = %s"
             % (f(acyc, 3), f(atpc, 2), f(amt, 4), f(bcyc, 3), f(btpc, 2), f(bmt, 4)))
    L.append("  normalised percent = (B - A) / A * 100 = (%s - %s) / %s * 100 = %+.2f"
             % (f(bmt, 4), f(amt, 4), f(amt, 4), norm))
    gap = atpc - btpc
    _, b_ok = in_band(btpc)
    L.append("  tok/cycle A=%s B=%s, gap %+.2f; arm B %s the %.1f to %.1f control band"
             % (f(atpc, 2), f(btpc, 2), gap, "in" if b_ok else "OFF", TPC_LO, TPC_HI))
    if abs(gap) > TPC_MATCH_TOL:
        L.append("  CAVEAT: %+.2f tok/cycle apart, so the raw figure is confounded and"
                 " the normalised figure carries the acceptance change too" % gap)
    if abs(norm) >= NOISE:
        state = "RESOLVED"
        L.append("  VERDICT: RESOLVED, %+.2f clears the %.0f percent floor, so arm B is"
                 " %s per token of cycle than arm A"
                 % (norm, NOISE, "slower" if norm > 0 else "faster"))
    else:
        state = "RESOLVED-FLAT"
        L.append("  VERDICT: RESOLVED-FLAT, %+.2f sits inside the %.0f percent floor,"
                 " so this pair claims no change in either direction" % (norm, NOISE))
    if susp:
        L.append("  SUSPECT: arm B matched 0.0 at this salt, so the read is suspect"
                 " even though the row passed the guards")
    return L, {"salt": salt, "norm": norm, "state": state, "susp": susp}


def combined_lines(recs, npairs):
    """The two-draw read, and the suspect downgrade that overrides it."""
    L = ["", "COMBINED READ, %d of %d salt pair(s) with a qualifying arm B plateau"
         % (len(recs), npairs)]
    if not recs or len(recs) < npairs:
        L.append("  COMBINED: NOT-DECIDABLE, every salt needs a read and one is "
                 "missing")
        return L
    norms = [x["norm"] for x in recs]
    if len(norms) < 2:
        L.append("  COMBINED: NOT-DECIDABLE, the read needs both salts")
        return L
    tot = sum(norms)
    comb = tot / len(norms)
    L.append("  combined = (%s) / %d = %+.2f / %d = %+.2f percent"
             % (" + ".join("%+.2f" % v for v in norms), len(norms), tot, len(norms),
                comb))
    states = {x["state"] for x in recs}
    dirs = {v > 0 for v in norms if abs(v) >= NOISE}
    if len(norms) == 2:
        L.append("  pair spread = |%+.2f - %+.2f| = %.2f points"
                 % (norms[0], norms[1], abs(norms[0] - norms[1])))
    if all(x["susp"] for x in recs):
        head = ("COMBINED: NOT-DECIDABLE, arm B acceptance collapsed on every salt, so")
        tail = "these values are suspect whatever the arithmetic says"
    elif states == {"RESOLVED"} and len(dirs) == 1:
        head = "COMBINED: RESOLVED, every pair clears the %.0f percent floor" % NOISE
        tail = "in the same direction"
    elif states == {"RESOLVED-FLAT"}:
        head = ("COMBINED: RESOLVED-FLAT, every pair sits inside the %.0f percent "
                "floor" % NOISE)
        tail = ""
    else:
        head = ("COMBINED: NOT-DECIDABLE, the pairs mix a read outside the floor with "
                "one")
        tail = "inside it, or run in opposite directions"
    L.append(("  %s %s" % (head, tail)).rstrip())
    return L


def same_salt_report():
    top = "===== E3 SAME-SALT VERDICT: arm B n7 against arm A at the same salt ====="
    L = ["", top]
    L.append("arm A = truncated draft head, 49508 rows, the shipped lane")
    L.append("arm B = the target head, 248320 rows, artifact renamed away")
    L.append("This mode fires the n7 cell only and skips the accept-window phase, so"
             " the %.2f acceptance floor is NOT READ by this run." % ACC_FLOOR)
    L.append("Plateau rule: ticks are the samples with ttft_max_s <= x <= wall_s and"
             " rate")
    L.append("above 0; the window is the run of ticks around the fastest that stays"
             " at or")
    L.append("above 70 percent of it; tok/cycle = concurrency * acc_window_len; cycle"
             " ms =")
    L.append("1000 * tok/cycle / median window rate; a window under %.1f s is not a"
             " read."
             % PLATEAU_MIN_S)
    L.append("Percentages divide by arm A, the shipped lane, and print with their"
             " operands.")
    L.append("A positive figure means arm B, the full head, costs more per emitted"
             " token.")
    L.append("Verdicts: RESOLVED is outside the %.0f percent floor in one direction,"
             % NOISE)
    L.append("RESOLVED-FLAT is a clean read inside it, NOT-DECIDABLE is no read at"
             " all.")
    L.append("Validity guards kept: bg drafts 0 before and after, preemptions 0, and")
    L.append("BOOTMARK-SAME=yes per cell, which gate_run enforces by aborting the run.")
    L.append("tail_match_frac prints on every row and never gates a row.")
    recs = []
    for ref in SS_REF:
        lines, rec = pair_lines(ref)
        L.extend(lines)
        if rec:
            recs.append(rec)
    L.extend(combined_lines(recs, len(SS_REF)))
    L.append("CAVEAT: the boot-to-boot spread of cycle ms at a matched salt is "
             "unmeasured")
    L.append("on this tree. The 7.1 percent spread of cycle ms across four shipped "
             "boots is")
    L.append("an unnormalised figure, so it bounds this pair from above rather than")
    L.append("describing it. Two draws are the smallest sample that can clear the "
             "floor,")
    L.append("and they cannot measure it. RESOLVED here means above the floor in both")
    L.append("pairs, not free of boot noise.")
    return L


if mode == "crossed":
    print("\n".join(crossed_report()))
    print("This block crossed the two arms over four boots of one tree and one boot number per")
    print("arm pair. It declares no decision. The README row, the table row, and the artifact")
    print("dependency are the owner's calls.")
    sys.exit(0)

if mode == "same-salt":
    print("\n".join(same_salt_report()))
    print("This block reads one arm B boot against the arm A boot of MainPID 14347 at "
          "the")
    print("same salts. It declares no decision. The README row, the table row, and the")
    print("artifact dependency are the owner's calls.")
    sys.exit(0)

a_cold, a_cold_x = draws("A-ref/cold-*.json")
b_cold, b_cold_x = draws("B-cold-*.json")
a_n7, a_n7_x = draws("A-ref/n7-*.json")
b_n7, b_n7_x = draws("B-n7-*.json")
a_same, a_same_x = draws("ctl-cold-*.json")
win_mean = window_mean(os.path.join(out, "window-B.txt"))
win_block = []
if win_mean is None:
    win_block = ["threshold 5: no arm B window read with n=3"]
elif win_mean < ACC_FLOOR:
    win_block = ["threshold 5: arm B window MEAN %.3f is below the %.2f floor"
                 % (win_mean, ACC_FLOOR)]
if LIT["acc"] < ACC_FLOOR:
    win_block.append("threshold 5: the arm A window literal %.3f is below the %.2f"
                     " floor"
                     % (LIT["acc"], ACC_FLOOR))

res = ["", "===== E3 VERDICT: what patch 2 is worth at 49,508 draft rows ====="]
res.append("arm A = truncated draft head, 49508 rows, the shipped lane")
res.append("arm B = the target head, 248320 rows, artifact renamed away")
res.append("A source: %d cert json draws on this tree, else OPS-AGENT numbers of record"
           % (len(a_cold) + len(a_n7)))
res.append("Noise floor: one draw resolves nothing below %.0f percent (OPS-AGENT n7"
           " column rule), so every figure below carries that floor." % NOISE)
res.append("Threshold 6 filter, bg drafts 0 and preemptions 0. tail_match_frac is"
           " printed on every row and is not a gate: the best match any n7 draw on this"
           " tree reaches is 0.857. Dropped:"
           " A cold %d, B cold %d, A n7 %d, B n7 %d, same-salt control %d. Only the"
           " kept rows feed a median."
           % (len(a_cold_x), len(b_cold_x), len(a_n7_x), len(b_n7_x), len(a_same_x)))
for lbl, xs in (("A cold", a_cold_x), ("B cold", b_cold_x), ("A n7", a_n7_x),
                ("B n7", b_n7_x), ("same-salt control", a_same_x)):
    for name, r in xs:
        res.append("  DROPPED %s %s: match=%s bg=%.0f preempts=%.0f"
                   % (lbl, name, r.get("tail_match_frac"),
                      (r.get("bg_drafts_pre") or 0) + (r.get("bg_drafts_post") or 0),
                      r.get("preemptions") or 0))
res.append("Threshold 5 guard, arm B window read: %s"
           % (win_block[0] if win_block
              else "MEAN %s n=3, at or above the %.2f floor"
                   % (f(win_mean, 3), ACC_FLOOR)))
for lbl, rs in (("A cold", a_cold), ("B cold", b_cold), ("A n7", a_n7),
                ("B n7", b_n7), ("same-salt control", a_same)):
    if rs and all(collapsed(r) for _, r in rs):
        res.append("  SUSPECT %s: tail match is 0.0 on all %d kept row(s), so"
                   " acceptance has collapsed on every salt and these values are"
                   " suspect. The rows are kept, because mid-range match is ordinary"
                   " content drift on this shape."
                   % (lbl, len(rs)))

asust = med(a_cold, "sustained_agg_tps") or LIT["sust"]
bsust = med(b_cold, "sustained_agg_tps")
if bsust:
    gain = 100.0 * (asust - bsust) / bsust
    res.append("COLD sust tok/s  A=%s B=%s" % (f(asust, 1), f(bsust, 1)))
    res.append("  R = A/B = %s/%s = %s" % (f(asust, 1), f(bsust, 1), f(asust / bsust, 4)))
    res.append("  patch 2 gain = (A-B)/B*100 = (%s-%s)/%s*100 = %+.2f percent"
               % (f(asust, 1), f(bsust, 1), f(bsust, 1), gain))
    res.append("  docs claim about 9 percent in the README and 8.7 percent in the table"
               " row, both measured on a 40000-row head")
    res.extend(verdict(gain, win_block))
else:
    res.append("COLD: no arm B cold draw survived threshold 6 -> NO-READ")

attft = med(a_cold, "ttft_mean_s") or LIT["ttft"]
bttft = med(b_cold, "ttft_mean_s")
if bttft:
    res.append("COLD TTFT s, report only: A=%s B=%s  (B-A)/A*100 = %+.2f percent"
               % (f(attft), f(bttft), 100.0 * (bttft - attft) / attft))
ain = med(a_cold, "in_tps")
bin_ = med(b_cold, "in_tps")
if ain and bin_:
    res.append("COLD in-rate tok/s, report only: A=%s B=%s  (B-A)/A*100 = %+.2f percent"
               % (f(ain, 0), f(bin_, 0), 100.0 * (bin_ - ain) / ain))

asame = med(a_same, "sustained_agg_tps")
if asame and bsust:
    g2 = 100.0 * (asame - bsust) / bsust
    res.append("COLD same-salt pair, optional pre-phase draw on the arm A boot")
    res.append("  A=%s B=%s  (A-B)/B*100 = (%s-%s)/%s*100 = %+.2f percent"
               % (f(asame, 1), f(bsust, 1), f(asame, 1), f(bsust, 1), f(bsust, 1), g2))
    res.append("  the only pair here that holds the prompt fixed across the two arms")
elif a_same and not bsust:
    res.append("COLD same-salt control present, no arm B cold draw to pair it with")

ap = plateau_cyc(a_n7)
bp = plateau_cyc(b_n7)
acyc = ap["cyc"] if ap else LIT["cycle"]
bcyc = bp["cyc"] if bp else None
aatpc = med(a_n7, "acc_window_len")
batpc = med(b_n7, "acc_window_len")
res.append("N7 plateau cycle ms is the deciding column, read only at matched tok/cycle")
res.append("  cycle source: the plateau window. cycle_int_ms reads null on every draw"
           " of this tree (basis %s), so it cannot carry this column."
           % (b_n7[0][1].get("cycle_int_basis") if b_n7 else "no kept arm B row"))
if ap or bp:
    res.append("  qualifying window(s): A %s row(s) at %s s, B %s row(s) at %s s,"
               " floor %.1f s"
               % (ap["n"] if ap else 0, f(ap["span"], 2) if ap else "NA",
                  bp["n"] if bp else 0, f(bp["span"], 2) if bp else "NA",
                  PLATEAU_MIN_S))
if bcyc:
    atpc = (7.0 * aatpc) if aatpc else LIT["tpc"]
    btpc = 7.0 * batpc if batpc else None
    res.append("  A cycle=%s ms at %s tok/cycle   B cycle=%s ms at %s tok/cycle"
               % (f(acyc), f(atpc, 1), f(bcyc), f(btpc, 1)))
    if btpc:
        am = acyc / atpc
        bm = bcyc / btpc
        gain = 100.0 * (bm - am) / bm
        atpc_p, a_ok = in_band(atpc)
        btpc_p, b_ok = in_band(btpc)
        res.append("  control band %.1f to %.1f tok/cycle: A %s (%s), B %s (%s)"
                   % (TPC_LO, TPC_HI, "in band" if a_ok else "OFF band", f(atpc_p, 1),
                      "in band" if b_ok else "OFF band", f(btpc_p, 1)))
        res.append("  normalised ms per token of cycle: A=%s/%s=%s  B=%s/%s=%s"
                   % (f(acyc), f(atpc, 1), f(am, 4), f(bcyc), f(btpc, 1), f(bm, 4)))
        res.append("  patch 2 gain = (B-A)/B*100 = (%s-%s)/%s*100 = %+.2f percent"
                   % (f(bm, 4), f(am, 4), f(bm, 4), gain))
        band_block = []
        for side, tpc_p, side_ok in (("A", atpc_p, a_ok), ("B", btpc_p, b_ok)):
            if not side_ok:
                band_block.append("threshold 4: arm %s at %s tok/cycle is off the %.1f"
                                  " to %.1f band"
                                  % (side, f(tpc_p, 1), TPC_LO, TPC_HI))
        res.extend(verdict(gain, band_block + win_block))
    else:
        res.append("  NO-READ: arm B has no acc_window_len, so its tokens per cycle are"
                   " unknown and the cadence pair cannot be matched")
else:
    res.append("  NO-READ: arm B has no n7 row with a plateau window of at least %.1f s"
               % PLATEAU_MIN_S)
bsu = med(b_n7, "sustained_agg_tps")
if bsu:
    res.append("N7 arm B sust %s, in-rate %s, TTFT %s: lottery dominated, report only"
               % (f(bsu, 1), f(med(b_n7, "in_tps"), 0), f(med(b_n7, "ttft_mean_s"), 1)))

wtxt = ""
wpath = os.path.join(out, "window-B.txt")
if os.path.exists(wpath):
    wtxt = open(wpath).read().strip()
res.append("ACCEPT WINDOW  A MEAN %s (cert, 3 trials)  B %s"
           % (f(LIT["acc"], 3), wtxt or "NO n=3 READ"))
res.append("  guard: acceptance at or above %s on both arms, else the pair is void"
           % ACC_FLOOR)
res.append("  read in code: with the artifact gone the drafter loses its 49508-id")
res.append("  proposal set and scores the target head, so acceptance can move on its own")

pa = pool_of(os.path.join(out, "A-boot-window.log"))
pb = pool_of(os.path.join(out, "boot-window-armB.log"))
psh = pool_of(os.path.join(out, "boot-window-shipped.log"))
res.append("POOL tokens  A-boot %s  B-boot %s  return-boot %s" % (pa, pb, psh))
if pa and pb:
    res.append("  B against A = (%s-%s)/%s*100 = %+.2f percent"
               % (pb, pa, pa, 100.0 * (pb - pa) / pa))
    res.append("  head bytes 248320x2560x2 - 49508x2560x2 = 1271398400-253480960 ="
               " 1017917440 B = 0.948 GiB extra on the stage that holds the drafter")
    res.append("  the pool moves with the drafter bytes: the pair moved it 50,746")
    res.append("  tokens, pricing KV space at 253,480,960 / 50,746 = 4,995 B per token.")
    res.append("  The binder reads as the last stage, not rank 0 (inference).")
for lbl, rs in (("A cold", a_cold), ("B cold", b_cold), ("A n7", a_n7), ("B n7", b_n7)):
    for name, r in rs:
        bg = (r.get("bg_drafts_pre") or 0) + (r.get("bg_drafts_post") or 0)
        res.append("  kept %s %s: match=%s bg=%.0f preempts=%.0f accwin=%s%s"
                   % (lbl, name, r.get("tail_match_frac"), bg,
                      r.get("preemptions") or 0, f(r.get("acc_window_len"), 2),
                      " SUSPECT" if collapsed(r) else ""))
res.append("Draws dropped by the threshold 6 guards print above as DROPPED and are")
res.append("never averaged in. A kept group whose rows all match at 0.0 prints as")
res.append("SUSPECT and stays in the read.")
res.append("BOOTMARK-SAME=no voids what it touched; see gates.log.")
print("\n".join(res))
print("This block compares one arm B boot against the shipped arm A boot of the same")
print("tree. It declares no decision. The README row, the table row, and the artifact")
print("dependency are the owner's calls.")
PYEOF
VERDICT_RC=$?
if [ "$VERDICT_RC" -ne 0 ]; then
  echo "VERDICT-FAIL: the verdict block exited $VERDICT_RC. The comparison above is"
  echo "incomplete and no figure from it should be read." >> "$RESULT"
fi
st VERDICT $VERDICT_RC "written"

{
  echo
  echo "===== 9.x FINAL STATUS, read-only ====="
  "$CLI" status 2>&1
  echo "TS=$(now)"
} >> "$RESULT" 2>&1
st CAMPAIGN-END $VERDICT_RC "ok"
if [ "$VERDICT_RC" = 0 ]; then
  rm -f "$OUT/DONE-phase0" "$OUT/DONE-toggle" "$OUT/DONE-boot-b" "$OUT/DONE-cells" "$OUT/DONE-window" "$OUT/DONE-restore"
  rm -f "$OUT"/DONE-boot-*-* "$OUT"/DONE-cell-*-*-*-*
fi
log "campaign complete"
exit $VERDICT_RC
