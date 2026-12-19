#!/usr/bin/env bash
# 0042 E1: re-test the extensible KV cache on the shipped lane. Owner fires it.
# sicko:keep Multi-phase sequences that touch the service live on the box and are fired
# sicko:keep through ssh-detached-run, so this script is nobody's child:
#   ssh-detached-run --host vllm@10.0.3.245 -- bash -lc \
#     /home/vllm/stacks/qwen38-fn/logs/0042-extensible-kv.sh
# sicko:keep The -l is required: a non-login shell on this box lacks PATH for git, curl,
# sicko:keep systemctl, sha256sum, timeout and nvidia-smi (OPS-AGENT).
#   bash 0042-extensible-kv.sh --plan          print the plan, change nothing
#   bash 0042-extensible-kv.sh --control       phase A only, no trap, no reboot
#   bash 0042-extensible-kv.sh --tag <name>    resume this run's directory
# sicko:keep Re-running skips phases marked DONE and resumes from the artifact state on
# sicko:keep disk, onto a boot that still passes the identity gate.
# sicko:keep Run tag: a run writes $ROOT/logs/0042-extkv-<TAG>, TAG defaulting to the UTC
# sicko:keep start time, so a re-run cannot mix records with an earlier attempt. Resume
# sicko:keep needs the tag: ls -d $ROOT/logs/0042-extkv-*.
# sicko:keep Reboots here are `deploy <head> --no-git` only, never `--wheel`. The live
# sicko:keep boot runs the Rust frontend, which holds vllm/vllm/vllm-rs open, so a wheel
# sicko:keep install from a running boot dies on Text file busy, and the install decision
# sicko:keep is a string compare against state/installed_wheel that never inspects an
# sicko:keep artifact.
# sicko:keep No qwen38-fn stop, start or rollback, and no systemctl control verb: systemctl
# sicko:keep is used for read-only show plus the daemon-reload the OPS-AGENT drop-in rule
# sicko:keep requires. A genuine need for a standalone stop becomes an OWNER ACTION line.
# sicko:keep Change surface: one drop-in file this run creates, its directory if it was
# sicko:keep absent, and two deploys of the shipped HEAD. No file under the stack is
# sicko:keep written, so no serve-script sha can drift here. EXT_KV=1 is a preset
# sicko:keep environment, not a file edit: serve line 152 omits
# sicko:keep --no-enable-extensible-kv-cache when EXT_KV is not 1.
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
DROPIN=$DROPIN_DIR/0042-extkv.conf
E2_STAGED_SERVE=$ROOT/logs/0042-serve-4x-1m.sh.repo
E3_ARTIFACT=mtp_draft_vocab_ids.pt
E3_OFFNAME=mtp_draft_vocab_ids.pt.0042-off

OUT_BASE=$ROOT/logs/0042-extkv

EXP_HEAD=e814cd0a264efc1124a80013251a5fcece042fda
EXP_TREE=286b4172a7afe016e34016b4c63a45f29b679549
EXP_BANNER='version 0.36.0rc1.dev331+ge814cd0a2'
EXP_SERVE_SHA=82d9ff4fdf713ae3f4b11d9d411a6c983adbb9a9e22ad511049401445460a2e0
# sicko:keep Three names the shipped serve file can legitimately carry: the box copy
# sicko:keep 82d9ff4f, the reviewed copy E2 staged at 81cb90fd, and today's repo copy at
# sicko:keep 56aaa82a. E1 writes no serve file, so it takes any of the three and records
# sicko:keep which one it found.
REVIEWED_SERVE_SHA=81cb90fdb4d40d8edf2a3097fd270d5e902eebbdfaec452b88d807ac46ad0741
REPO_SERVE_SHA=56aaa82a710d9e14b39f102feee3e0893e1420542a0acdc9ca9519b5fa402d57

SHIPPED_PARTITION=13,12,12,11
EXP_RETENTION=0
CLAIM_SHIPPED='MTP drafter scores a 49508-token draft vocabulary'
# sicko:keep The fallback line, executor/abstract.py:176 at this commit. Whether it appears
# sicko:keep is the answer to whether the CUDA VMM path works on these cards.
DISABLE_LINE='Disabling the extensible KV cache:'
REQUIRED_BINS='git curl systemctl sha256sum timeout nvidia-smi'

POOL_LIT=5373134
POOL_BAR=5426865           # 5373134 * 1.01, floored to a token
POOL_RESIDENT6=6000000     # a sixth 1M resident
COLD_SUST_REF=225.3
COLD_SUST_FLOOR=220.8      # 225.3 * 0.98
COLD_TTFT_REF=60.90
COLD_TTFT_CEIL=62.12       # 60.90 * 1.02
# sicko:keep Noise terms, all measured. BOOT_TERM is the crossed run's within-arm
# sicko:keep across-boot spread of plateau cycle ms, (0.545 + 2.129 + 4.401 + 1.637) / 4 =
# sicko:keep 8.712 / 4 = 2.178 percent. RESOLVE_FLOOR is OPS-AGENT's n7 column rule: one
# sicko:keep draw resolves nothing below about 7 percent. COLD_SPREAD is the
# sicko:keep acceptance-matched cold sustained spread of the captured draws, (227.95 -
# sicko:keep 222.15) / 225.71 * 100 = 5.80 / 225.71 = 2.57 percent. TTFT_SPREAD is
# sicko:keep (61.10 - 60.65) / 60.90 * 100 = 0.45 / 60.90 = 0.74 percent.
BOOT_TERM=2.178
RESOLVE_FLOOR=7.0
COLD_SPREAD=2.57
TTFT_SPREAD=0.74
TPC_LO=34.0
TPC_HI=34.9

# sicko:keep Spent ceiling is 303101, fired by E2, with 303301 held as E2's unused redraw
# sicko:keep slot. Every salt here is above both, and the two salts on one boot are 300
# sicko:keep apart, over the 100 same-boot spacing floor (OPS-AGENT).
SALT_COLD=303401
SALT_N7=303701
SALT_COLD_X=303501
SALT_N7_X=303801

RUN_MODE=full
CONTROL=0
TAG=${TAG:-}
while [ $# -gt 0 ]; do
  case $1 in
    --plan) RUN_MODE=plan ;;
    --control) RUN_MODE=control; CONTROL=1 ;;
    --tag)
      shift
      if [ -z "${1:-}" ]; then echo "--tag needs a value"; exit 2; fi
      TAG=$1
      ;;
    --tag=*) TAG=${1#--tag=} ;;
    *) echo "unknown argument '$1': use --plan, --control or --tag <name>"; exit 2 ;;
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

serve_sha() { sha256sum "$SERVE" | cut -d' ' -f1; }
serve_sha_form() {
  case "$(serve_sha)" in
    "$EXP_SERVE_SHA") echo shipped ;;
    "$REVIEWED_SERVE_SHA") echo reviewed ;;
    "$REPO_SERVE_SHA") echo repo ;;
    *) echo unknown ;;
  esac
}
serve_sha_accepted() {
  case "$1" in
    "$EXP_SERVE_SHA"|"$REVIEWED_SERVE_SHA"|"$REPO_SERVE_SHA") return 0 ;;
    *) return 1 ;;
  esac
}

# sicko:keep parse_model_dir ENVFILE prints MODEL without the export keyword or quotes.
parse_model_dir() {
  local d
  d=$(sed -n 's/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}MODEL=//p' "$1" 2>/dev/null | sed -n '$p')
  d=${d%\"}; d=${d#\"}; d=${d#\'}; d=${d%\'}
  printf '%s' "$d"
}

if [ "$RUN_MODE" = plan ]; then
  cat <<'PLAN'
E1 extensible KV cache, plan only, nothing fired.

  question  Two things, in this order. Does the CUDA virtual-memory driver path that
            the extensible KV cache needs work at all on these unlocked CMP 170HX
            cards, and if it does, what do the pool and decode cost.
  arm       EXT_KV=1 in a systemd user drop-in. Serve line 152 then omits
            --no-enable-extensible-kv-cache, the flag stays unset, and the engine
            resolves its own default. No file under the stack is written.
PLAN
  echo "  phases  0  identity gate, boot gates, shipped-arm proof, env baseline, bootmark."
  echo "            Refuses a leftover drop-in, a staged serve copy, a renamed E3 artifact,"
  echo "            a unit with DropInPaths, or a lane already on the arm."
  echo "          A  control cells on the live shipped boot: cold 988k salt $SALT_COLD,"
  echo "             n7 salt $SALT_N7, each inside vllm-cell-gate."
  echo "          1  drop-in $DROPIN with EXT_KV=1, daemon-reload. The rescue trap is"
  echo "             installed before this line can run, and is re-armed on a resume."
  echo "          2  deploy $EXP_HEAD --no-git --timeout 900, boot gates, then the arm"
  echo "             gate on the enable_extensible_kv_cache metric label of the live boot."
  echo "          3  the same two cells on that boot, only if it reads ON."
  echo "          4  drop-in out, daemon-reload, one --no-git boot back, shipped assert."
  echo "          5  verdict with every operand printed. No decision."
  echo "  arms    ON               label True. The cells fire."
  echo "          OFF_FORCED_VMM   label False with the fallback warning in the boot log."
  echo "                           The driver refused VMM and the reason is the product. No"
  echo "                           cell fires: that boot is the shipped configuration and a"
  echo "                           draw on it is a duplicate control."
  echo "          OFF_UNTOGGLED    label False, no warning, no EXT_KV in the serving tree."
  echo "                           The drop-in never reached the unit. Refused."
  echo "          OFF_SILENT       label False, no warning, EXT_KV=1 in the serving tree."
  echo "                           Config resolution turned it off without a word, which is"
  echo "                           the kv_cache_host_pinned path. Refused, with the reads."
  echo "  reads   pool tokens, Maximum concurrency, kv cache group sizes, kv lcm block"
  echo "          sizes, block size, per-rank model load GiB carrying its Worker_PP label,"
  echo "          Available KV cache memory, the num_gpu_blocks, kv_cache_size_tokens,"
  echo "          gpu_memory_utilization and kv_cache_layout metric labels, the allocator"
  echo "          and virtual-memory lines with their counts, Extended KV cache to N blocks,"
  echo "          Remapping the KV cache, Memory after warmup, the caps-this-instance"
  echo "          warning, the fallback warning, startup time to healthy, and the"
  echo "          host-pinned interplay from the serve file, the boot log and the metric"
  echo "          label if that label exists on this base."
  echo "  bars    Declared here and in the E1 section of 0042-followups-plan.md before the"
  echo "          run, so they cannot be tuned after the draw."
  echo "          capacity  the arm must beat $POOL_LIT by 1 percent: $POOL_LIT * 1.01 ="
  echo "                    $POOL_BAR tokens. $POOL_RESIDENT6 admits a sixth 1M resident."
  echo "          cold      sustained at or above $COLD_SUST_FLOOR ($COLD_SUST_REF * 0.98)"
  echo "                    and TTFT at or below $COLD_TTFT_CEIL s ($COLD_TTFT_REF * 1.02),"
  echo "                    both against the phase A control draw on the same salts."
  echo "          decode    a sustained gap under $RESOLVE_FLOOR percent is NOT-RESOLVED at"
  echo "                    one draw per arm and cannot support flipping a shipped default."
  echo "                    TTFT is the exception: measured draw-to-draw spread there is"
  echo "                    $TTFT_SPREAD percent, so a 2 percent TTFT bar clears the noise."
  echo "          cadence   n7 plateau cycle ms on this base is DERIVED, never measured:"
  echo "                    cycle_int_ms is null in every captured cell, basis"
  echo "                    no-cycle-interval. It prints as 1000 * tok-per-cycle / median"
  echo "                    window rate, and its per-token normalisation is the reciprocal"
  echo "                    of that rate, so it carries no cost the rate does not."
  echo "  boots   2, plus a rescue boot only if this run dies before its own restore."
  echo "  minutes about 46: two cold cells and two n7 cells of roughly 540 s and 435 s is"
  echo "          $((2 * 540 + 2 * 435)) s, two reboots of 145 s is $((2 * 145)) s, and"
  echo "          $((2 * 540 + 2 * 435 + 2 * 145)) / 60 = $(((2 * 540 + 2 * 435 + 2 * 145) / 60)) min,"
  echo "          plus the gate waits."
  echo "  noise   the measured boot term is $BOOT_TERM percent and one draw resolves nothing"
  echo "          below about $RESOLVE_FLOOR percent, so this run can decide a capacity case"
  echo "          and a gross decode regression and nothing finer."
  echo "  tenancy single tenant. No agent turn may land inside a cell (OPS-AGENT rule 7)."
  for f in "$GATE" "$VENV_PY" "$BENCH/bench.py" "$CLI" "$SERVE" "$ENVFILE"; do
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
claim_count() { grep -cF "$CLAIM_SHIPPED" "$1" 2>/dev/null || true; }
pool_line() { grep -m1 -o 'GPU KV cache size: [0-9,]* tokens' "$1" 2>/dev/null || true; }
pool_tokens() { pool_line "$1" | sed -n 's/[^0-9]//gp'; }
count_of() { grep -cF "$1" "$2" 2>/dev/null || true; }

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
      echo "OWNER ACTION: if the drop-in is still in place the rescue removed it and"
      echo "re-deployed the shipped config. Read $OUT/ABORTED.txt before anything."
    } > "$OUT/ABORTED.txt"
    st ABORTED-RESTART 3 "bootmark changed"
    exit 3
  fi
}

# sicko:keep The kernel caps comm at 15 characters, so a worker reads VLLM::Worker_PP with
# sicko:keep its rank digit cut off, which is why the rank id comes from cmdline.
proc_comm() { sed -n 's/^[0-9]* (\([^)]*\)).*/\1/p' "/proc/$1/stat" 2>/dev/null; }
proc_children() { cat /proc/"$1"/task/*/"children" 2>/dev/null | tr ' ' '\n'; }

# sicko:keep tree_env PATTERN lists matching environ entries of the MainPID and its direct
# sicko:keep children, the level that carries the serving environment. The depth-2 workers
# sicko:keep run on an environment the engine core scrubs and carry none of the campaign
# sicko:keep keys, so reading them gives an empty signature that matches any other empty
# sicko:keep read. Read from /proc on the live tree, 2026-12-18.
tree_env() {
  local pat=$1
  local p
  for p in "$(boot_pid)" $(proc_children "$(boot_pid)"); do
    tr '\0' '\n' < "/proc/$p/environ" 2>/dev/null | grep -E "$pat" | sed "s|^|pid=$p |"
  done
  return 0
}
envsig() { tree_env "$1" | sed 's/^pid=[0-9]* //' | sort -u | tr '\n' ' '; }

# sicko:keep keysig KEY... prints KEY=value per named key from the serving tree,
# sicko:keep KEY=<absent> when no process carries it and KEY=<conflict> when the carriers
# sicko:keep disagree, so absence is a token and an empty read cannot match it.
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

# sicko:keep serving_workers prints one "pid rank" line per live pipeline-parallel worker.
# sicko:keep The serving pid spawns VLLM::EngineCore and EngineCore spawns the workers, so a
# sicko:keep worker sits two levels down and a VLLM:: process with no rank id is not counted.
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
worker_pid_count() { serving_workers | sed -n 's/ .*//p' | sort -u | wc -l | tr -d ' '; }
worker_rank_count() { serving_workers | sed -n 's/^[0-9]* //p' | sort -nu | wc -l | tr -d ' '; }
worker_rank_ids() {
  serving_workers | sed -n 's/^[0-9]* //p' | sort -nu | tr '\n' ',' | sed 's/,$//'
}

# sicko:keep partition_values_live prints the distinct partition values in the serving
# sicko:keep tree. The workers do not inherit the variable, so this is a depth-0 and
# sicko:keep depth-1 read, and two values on one line means the tree disagrees with itself.
partition_values_live() {
  tree_env '^VLLM_PP_LAYER_PARTITION=' | sed 's/^pid=[0-9]* VLLM_PP_LAYER_PARTITION=//' \
    | sort -u | tr '\n' ' ' | sed 's/ $//'
}

# label_of KEY prints one cache_config_info label value from metrics text on stdin.
# sicko:keep The [,{] anchor stops block_size from matching
# sicko:keep effective_attention_block_size, mamba_block_size, hash_block_size and
# sicko:keep user_specified_block_size on the same line.
label_of() {
  grep -m1 -oE "[,{]$1=\"[^\"]*\"" 2>/dev/null | sed 's/^[,{]//; s/^[^=]*=//; s/"//g' || true
}
metrics_live() { timeout 60 curl -s "$URL/metrics"; }

# extensible_live prints the running engine's resolved True or False, or nothing.
# sicko:keep This is the arm proof. The boot log dumps 'enable_extensible_kv_cache': False
# sicko:keep only where it is non-default, so on the ON arm the key is absent from the dump
# sicko:keep and absence there is not proof. The label is present on both arms: verified
# sicko:keep against the 2026-12-18 cache_config_info capture and the verbatim /metrics
# sicko:keep dump in logs/smoke-container/n7-diag-c0-metrics-pre.txt.
extensible_live() { metrics_live | label_of enable_extensible_kv_cache; }
retention_live() { metrics_live | label_of prefix_cache_retention_interval; }

# arm_state WINDOW prints one token placing the live boot on an arm.
# sicko:keep Readings: the resolved metric label, the executor fallback warning, and the
# sicko:keep EXT_KV the serving tree carries. An unreadable input is a named token, never
# sicko:keep an empty string, and a False label needs the warning to be read as a refusal,
# sicko:keep because config resolution can also drop the feature with no log line at all
# sicko:keep when cache_config.kv_cache_host_pinned is set.
arm_state() {
  local w=$1 pid lab env warn
  pid=$(boot_pid)
  case $pid in
    ''|0|*[!0-9]*) echo NO_SERVICE; return 0 ;;
  esac
  if [ ! -s "$w" ]; then echo NO_WINDOW; return 0; fi
  lab=$(extensible_live)
  env=$(keysig EXT_KV | sed 's/^EXT_KV=//; s/ $//')
  warn=$(count_of "$DISABLE_LINE" "$w")
  if [ -z "$lab" ]; then echo UNKNOWN_METRICS; return 0; fi
  if [ "$lab" = True ]; then
    if [ "${warn:-0}" -ge 1 ]; then echo CONFLICT_LABEL_AND_WARNING; return 0; fi
    echo ON
    return 0
  fi
  if [ "$lab" != False ]; then echo UNKNOWN_LABEL_$lab; return 0; fi
  if [ "${warn:-0}" -ge 1 ]; then echo OFF_FORCED_VMM; return 0; fi
  case $env in
    '<absent>') echo OFF_UNTOGGLED ;;
    1) echo OFF_SILENT ;;
    *) echo UNKNOWN_ENV_$env ;;
  esac
}

# metrics_dump TAG saves one /metrics body and prints its path.
metrics_dump() {
  local f=$OUT/metrics-$1.txt
  metrics_live > "$f" 2>/dev/null || true
  printf '%s\n' "$f"
}

# window_for LABEL anchors the boot log window at the last banner line.
# sicko:keep A log with no banner line to anchor on yields an empty window, which every
# sicko:keep reader below reports as ABSENT or NO_WINDOW rather than as a match.
window_for() {
  local w=$OUT/boot-window-$1.log n
  n=$(banner_line | cut -d: -f1)
  if [ -n "$n" ]; then
    sed -n "${n},\$p" "$LOG" > "$w" 2>/dev/null
  else
    : > "$w"
  fi
  printf '%s\n' "$w"
}

# grep_lab KEY FILE prints the label value, or ABSENT_LABEL.
grep_lab() {
  local v
  v=$(label_of "$1" < "$2")
  [ -n "$v" ] && printf '%s=%s\n' "$1" "$v" || printf '%s=ABSENT_LABEL\n' "$1"
}

# grep_str LABEL PATTERN FILE prints LABEL=match with a line count, or LABEL=ABSENT.
grep_str() {
  local label=$1 pat=$2 f=$3 n s
  n=$(count_of "$pat" "$f")
  s=$(grep -m1 -oF "$pat" "$f" 2>/dev/null || true)
  if [ "${n:-0}" = 0 ]; then
    printf '%s=ABSENT count=0\n' "$label"
  else
    printf '%s=%s count=%s\n' "$label" "${s:-$pat}" "$n"
  fi
}

# boot_reads LABEL records every per-boot reading for one window.
# sicko:keep Presence and absence are both printed, because which allocator lines appear is
# sicko:keep the point of the extkv boot. The per-rank load lines keep their Worker_PP
# sicko:keep prefix so a stage can be named, and Available KV cache memory is info_once, so
# sicko:keep one boot yields one rank's figure, not four.
boot_reads() {
  local label=$1 W=$OUT/boot-window-"$1".log M
  M=$(metrics_dump "$label")
  {
    echo "===== BOOT READS $label, $(now) ====="
    echo "MAINPID=$(boot_pid) BANNER=$(banner_line)"
    echo "POOL_LINE=$(pool_line "$W")"
    echo "POOL=$(pool_tokens "$W")"
    echo "CONC=$(grep -m1 -o 'Maximum concurrency for [0-9,]* tokens per request: [0-9.]*x' "$W" || echo ABSENT)"
    echo "GROUPS=$(grep -m1 -o 'kv cache group sizes ([0-9, ]*)' "$W" || echo ABSENT)"
    echo "LCM=$(grep -m1 -o 'kv lcm block sizes [0-9]*' "$W" || echo ABSENT)"
    echo "BLOCK3232_COUNT=$(grep -cF 'Setting attention block size to 3232' "$W")"
    echo "BLOCK_SIZE_ARG=$(grep -m1 -o "'block_size': [0-9]*" "$W" || echo ABSENT)"
    echo "PREFIX_MATCH_UNIT=$(grep -m1 -o "'prefix_match_unit': [0-9]*" "$W" || echo ABSENT)"
    echo "--- metrics labels, one body at $M ---"
    grep_lab enable_extensible_kv_cache "$M"
    grep_lab _extensible_kv_cache_resolved "$M"
    grep_lab num_gpu_blocks "$M"
    grep_lab kv_cache_size_tokens "$M"
    grep_lab kv_cache_max_concurrency "$M"
    grep_lab gpu_memory_utilization "$M"
    grep_lab kv_cache_layout "$M"
    grep_lab block_size "$M"
    grep_lab prefix_cache_retention_interval "$M"
    grep_lab kv_cache_host_pinned "$M"
    echo "--- allocator and virtual-memory path ---"
    grep_str EXTENDED_TO 'Extended KV cache to ' "$W"
    grep_str REMAPPING 'Remapping the KV cache from ' "$W"
    grep_str MEM_AFTER_WARMUP 'Memory after warmup: ' "$W"
    grep_str CAPS_THIS_INSTANCE 'caps this instance at ' "$W"
    grep_str DISABLED_EXTENSIBLE "$DISABLE_LINE" "$W"
    grep_str OFF_IMEX 'Extensible KV cache off: ' "$W"
    grep_str NO_IMEX_CHANNEL 'No IMEX channel: ' "$W"
    grep_str FABRIC_DECLINE 'cannot allocate with a FABRIC handle' "$W"
    grep_str SIZING_KEEPS 'KV cache sizing keeps ' "$W"
    grep_str HOST_PINNED_LOG 'kv_cache_host_pinned' "$W"
    echo "HOST_PINNED_SERVE_FLAG_LINES=$(grep -c -- '--kv-cache-host-pinned' "$SERVE" 2>/dev/null || true) in $SERVE"
    echo "--- memory and weights ---"
    echo "AVAIL_KV=$(grep -m1 -oE '\(Worker_PP[0-9][^)]*\)[^(]*Available KV cache memory: [0-9.]+ GiB' "$W" || echo ABSENT)"
    echo "AVAIL_KV_LINES=$(grep -cF 'Available KV cache memory' "$W") (one rank, info_once)"
    echo "--- per-rank model load, Worker_PP prefix kept ---"
    grep -oE '\(Worker_PP[0-9][^)]*\)[^(]*Model loading took [0-9.]+ GiB memory and [0-9.]+ seconds' "$W" \
      | sed -n '1,8p' || echo "PER_RANK_LOAD=ABSENT"
    echo "PER_RANK_LOAD_LINES=$(grep -cF 'Model loading took ' "$W") want 4"
    echo "--- startup time ---"
    grep -oE '\(Worker_PP[0-9][^)]*\)[^(]*Worker startup took [0-9.]+s' "$W" \
      | sed -n '1,4p' || echo "WORKER_STARTUP=ABSENT"
    echo "INIT_ENGINE=$(grep -m1 -o 'init engine (profile, create kv cache, warmup model) took [0-9.]* s' "$W" || echo ABSENT)"
    echo "--- per-card memory and the pid on each card ---"
    nvidia-smi --query-gpu=index,memory.total,memory.used --format=csv,noheader
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader
    echo "--- geometry and shipped-state claims ---"
    echo "ERROR_COUNT=$(count_of ERROR "$W")"
    echo "ARM_A_CLAIM=$(claim_count "$W") want at least 1 on both arms"
    echo "PP_TRANSPORT=$(grep -m1 -o 'PP transport: [A-Z]*' "$W" || echo ABSENT)"
    echo "FRONTEND_LINE=$(grep -m1 -o 'Launching Rust frontend:' "$W" || echo ABSENT)"
    echo "FRONTEND_SELECTION_LINES=$(count_of 'Frontend selection:' "$W") want 0"
    echo "PARTITION_VALUES_LIVE=$(partition_values_live)"
    echo "EXTKV_ENV=$(keysig EXT_KV)  serving-tree read"
    echo "RUST_ENV=$(keysig VLLM_USE_RUST_FRONTEND)  serving-tree read"
    echo "ARMS_ENV=$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)  serving-tree read"
    echo "ARM_STATE=$(arm_state "$W")"
  } >> "$RESULT" 2>&1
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
  grep -E '^(SUMMARY|BOOTMARK_DIFF|GATE_FAIL)' "$clog" >> "$OUT/gates.log" 2>/dev/null || true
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
  local salt=$1 tag=$2 rc
  gate_run "$tag-cold-$salt" 900 "$VENV_PY" "$BENCH/bench.py" --base-url "$URL" \
    --ctx 1000000 --fills 100 --concurrency 1 --decode 4096 \
    --cooldown 60 --warmup --salt "$salt" --label "$tag-cold988-$salt" \
    --json "$OUT/$tag-cold-$salt.json"
  rc=$?
  {
    echo
    echo "===== $tag COLD 988k salt $salt (rc $rc), one draw, no repeat ====="
    grep -E '^\| 100|cycle_int|WARNING|^SUMMARY|tel=' "$OUT/$tag-cold-$salt.log" 2>/dev/null || true
  } >> "$RESULT"
  st "$tag-COLD-$salt" $rc "single draw, see RESULT"
  return $rc
}

run_n7() {
  local salt=$1 tag=$2 rc
  gate_run "$tag-n7-$salt" 1200 "$VENV_PY" "$BENCH/bench.py" --base-url "$URL" \
    --ctx 1000000 --fills 67 --concurrency 7 --decode 4096 \
    --cooldown 60 --warmup --salt "$salt" --label "$tag-n7-$salt" \
    --json "$OUT/$tag-n7-$salt.json"
  rc=$?
  {
    echo
    echo "===== $tag N7 salt $salt (rc $rc), one draw, rate columns report-only ====="
    grep -E '^\| 67|cycle_int|WARNING|^SUMMARY|tel=' "$OUT/$tag-n7-$salt.log" 2>/dev/null || true
  } >> "$RESULT"
  st "$tag-N7-$salt" $rc "single draw, see RESULT"
  return $rc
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

[ -x "$VENV_PY" ] || { echo "no venv python at $VENV_PY"; exit 4; }
[ -f "$GATE" ] || {
  echo "OWNER ACTION: scp the idle gate tool to the box first:"
  echo "  scp ~/.local/share/toolsmith/tools/bin/vllm-cell-gate vllm@10.0.3.245:$GATE"
  exit 4; }
[ -x "$CLI" ] || { echo "no CLI at $CLI"; exit 4; }
[ -f "$SERVE" ] || { echo "no serve script at $SERVE"; exit 4; }
[ -f "$ENVFILE" ] || { echo "no env file at $ENVFILE"; exit 4; }

# sicko:keep Markers alongside a finished verdict belong to an earlier campaign, and phase 0
# sicko:keep overwrites $RESULT. A tag with records and no marker is an attempt that died
# sicko:keep before phase 0 finished, where nothing is resumable.
if ls "$OUT"/DONE-* >/dev/null 2>&1 \
   && grep -q '===== 7 FINAL STATUS' "$RESULT" 2>/dev/null \
   && [ "$(grep -F CAMPAIGN-END "$STATUS" 2>/dev/null | tail -n1 | cut -f1,2)" = "$(printf 'CAMPAIGN-END\t0')" ]; then
  owner_stop "this directory holds DONE markers from a finished campaign." \
    "markers $(ls "$OUT"/DONE-* | tr '\n' ' ')" \
    "OWNER ACTION: archive it and re-fire into a clean one:" \
    "  mv $OUT $OUT.archived-$(now)"
fi
if [ -f "$STATUS" ] && ! ls "$OUT"/DONE-* >/dev/null 2>&1; then
  owner_stop "tag $TAG names a directory with stale records and no DONE marker." \
    "stale STATUS lines: $(wc -l < "$STATUS")" \
    "OWNER ACTION: re-fire with a new tag, or archive this one:" \
    "  mv $OUT $OUT.archived-$(now)"
fi

log "campaign start tag=$TAG mode=$RUN_MODE out=$OUT"
N0=$(banner_line | cut -d: -f1)
W0=$(window_for control)

DROPIN_LIVE=0
DROPIN_CREATED=0
RESTORED=0
RESCUED=0
# sicko:keep A resume that already installed the drop-in owes the same rescue as a run that
# sicko:keep installs it now. Without this re-derivation a death after a resumed phase 2
# sicko:keep leaves EXT_KV=1 on the unit with nothing to undo it.
if donep dropin; then
  if [ -f "$DROPIN" ] \
     && [ "$(ls -A "$DROPIN_DIR" 2>/dev/null | tr '\n' ' ')" = "$(basename "$DROPIN") " ] \
     && grep -qxF 'Environment=EXT_KV=1' "$DROPIN"; then
    DROPIN_LIVE=1
    DROPIN_CREATED=1
    log "resume: this run's drop-in is live at $DROPIN, the rescue is armed"
  fi
fi

# remove_dropin takes back this run's drop-in and its directory, then reloads.
remove_dropin() {
  local touched=0
  if [ -e "$DROPIN" ]; then
    if [ "$DROPIN_LIVE" != 1 ] && [ "$DROPIN_CREATED" != 1 ]; then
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
  if [ "$touched" = 1 ]; then
    systemctl --user daemon-reload > "$OUT/daemon-reload-remove-$(now).log" 2>&1
    log "cleanup: daemon-reload rc=$?"
  fi
  DROPIN_LIVE=0
  return 0
}

# rescue_once removes this run's drop-in and reboots the shipped HEAD once.
# sicko:keep RESCUED is armed before it acts, so a signal inside the rescue cannot start a
# sicko:keep second deploy, and the planned restore sets it too once the shipped state has
# sicko:keep been asserted. Nothing here calls stop, start or rollback.
rescue_once() {
  [ "$RESCUED" = 1 ] && return 0
  RESCUED=1
  if ! remove_dropin; then
    {
      echo "OWNER ACTION: CRITICAL. The drop-in is still in place and no boot was issued"
      echo "over it. Remove it, reload, then deploy the shipped HEAD:"
      echo "  rm $DROPIN; systemctl --user daemon-reload; $CLI deploy $EXP_HEAD --no-git --timeout 900"
    } >> "$OUT/ABORTED.txt"
    return 1
  fi
  rm -f "$OUT/DONE-dropin" "$OUT/DONE-boot-extkv" "$OUT"/DONE-boot-extkv-* \
        "$OUT/DONE-cells-extkv" "$OUT/DONE-restore"
  log "TRAP: one --no-git deploy of the shipped HEAD"
  "$CLI" deploy "$EXP_HEAD" --no-git --timeout 900 > "$OUT/deploy-trap.log" 2>&1
  log "TRAP deploy rc=$?"
  {
    echo "===== TRAP RESCUE, $(now) ====="
    echo "DROPIN_PRESENT=$([ -e "$DROPIN" ] && echo yes || echo no)"
    echo "UNIT_DROPIN_PATHS=$(systemctl --user show -p DropInPaths qwen38-fn.service)"
    echo "BANNER=$(banner_line)"
    echo "HEALTH=$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")"
    echo "ARM_STATE=$(arm_state "$(window_for trap)")"
    echo "OWNER ACTION: the campaign died with the drop-in live. The rescue removed it and"
    echo "re-deployed the shipped HEAD once. Verify the boot gates before serving traffic."
    echo "Read $OUT/deploy-trap.log."
  } >> "$RESULT" 2>&1
  return 0
}

cleanup() {
  local rc=$?
  [ "$DROPIN_LIVE" = 1 ] || return 0
  [ "$RESTORED" = 1 ] && return 0
  rescue_once
  return $rc
}

# sicko:keep The trap is inert while DROPIN_LIVE=0, so it is installed before any path can
# sicko:keep write the drop-in, and the re-derivation above sits below it. The signal
# sicko:keep handlers exit rather than fall through, so a rescue is never followed by more
# sicko:keep campaign. There is no ERR trap on purpose: without set -e a benign non-zero
# sicko:keep status such as a grep that found nothing would fire a rescue deploy in the
# sicko:keep middle of a live campaign.
if [ "$CONTROL" != 1 ]; then
  trap cleanup EXIT
  trap 'cleanup; exit 143' INT TERM HUP
fi

identity_fail=""
[ "$(git -C "$ROOT/vllm" rev-parse HEAD)" = "$EXP_HEAD" ] || identity_fail="$identity_fail HEAD"
[ "$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')" = "$EXP_TREE" ] || identity_fail="$identity_fail TREE"
banner_line | grep -qF "$EXP_BANNER" || identity_fail="$identity_fail BANNER"
[ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")" = 200 ] || identity_fail="$identity_fail HEALTH"
serve_sha_accepted "$(serve_sha)" || identity_fail="$identity_fail SERVE_SHA"
[ "$(grep -cF 'Setting attention block size to 3232' "$W0")" -ge 4 ] || identity_fail="$identity_fail BLOCK3232"
grep -qE "max_num_batched_tokens[^0-9]{0,4}9728" "$W0" || identity_fail="$identity_fail MAXBATCH"
grep -qF "'num_speculative_tokens': 4" "$W0" || identity_fail="$identity_fail MTP4"
grep -qF 'kv lcm block sizes 3232' "$W0" || identity_fail="$identity_fail LCM"
grep -qF 'kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)' "$W0" \
  || identity_fail="$identity_fail GROUPS_MOVED"
RETENTION_LIVE=$(retention_live)
# sicko:keep The retention gate reads the metric label. The boot log carries the key
# sicko:keep nowhere on this base: the serve script's 0 is the vLLM default and the
# sicko:keep non-default args dump skips defaults.
[ "$RETENTION_LIVE" = "$EXP_RETENTION" ] \
  || identity_fail="$identity_fail RETENTION_METRIC_${RETENTION_LIVE:-none}_WANT_$EXP_RETENTION"
[ "$(count_of ERROR "$W0")" = 0 ] || identity_fail="$identity_fail ERRORS"
[ "$(claim_count "$W0")" -ge 1 ] || identity_fail="$identity_fail ARM_A_CLAIM_ABSENT"
LAB0=$(extensible_live)
[ "$LAB0" = False ] || identity_fail="$identity_fail SHIPPED_ARM_EXTENSIBLE_${LAB0:-unread}"
POOL0=$(pool_tokens "$W0")
[ "$POOL0" = "$POOL_LIT" ] || identity_fail="$identity_fail POOL_SEES_${POOL0:-none}_WANT_$POOL_LIT"
WORKERS=$(worker_pid_count)
RIDS=$(worker_rank_count)
RID_LIST=$(worker_rank_ids)
PART_LIVE=$(partition_values_live)
[ "$WORKERS" = 4 ] || identity_fail="$identity_fail WORKER_PIDS_${WORKERS}_OF_4"
[ "$RIDS" = 4 ] || identity_fail="$identity_fail DISTINCT_RANK_IDS_${RIDS}_OF_4"
[ "$PART_LIVE" = "$SHIPPED_PARTITION" ] \
  || identity_fail="$identity_fail PARTITION_VALUE_${PART_LIVE:-none}_WANT_$SHIPPED_PARTITION"
if [ -e "$DROPIN_DIR" ]; then
  if [ "$DROPIN_LIVE" = 1 ]; then
    echo "resume: the drop-in dir holds only this run's $DROPIN" >> "$OUT/IDENTITY.txt"
  else
    echo "PREFLIGHT-FAIL: drop-in dir already present: $(ls -lA "$DROPIN_DIR")" >> "$OUT/IDENTITY.txt"
    identity_fail="$identity_fail DROPIN_DIR_PRESENT"
  fi
fi
# sicko:keep A resume legitimately carries this run's drop-in on the unit, so DropInPaths is
# sicko:keep a refusal unless it names exactly the one file this run wrote.
DROPIN_PATHS=$(systemctl --user show -p DropInPaths qwen38-fn.service)
if [ "$DROPIN_PATHS" != "DropInPaths=" ]; then
  if [ "$DROPIN_LIVE" = 1 ] && [ "$DROPIN_PATHS" = "DropInPaths=$DROPIN" ]; then
    echo "resume: DropInPaths names only $DROPIN" >> "$OUT/IDENTITY.txt"
  else
    echo "PREFLIGHT-FAIL: $DROPIN_PATHS" >> "$OUT/IDENTITY.txt"
    identity_fail="$identity_fail UNIT_HAS_DROPINS"
  fi
fi
[ -e "$E2_STAGED_SERVE" ] && identity_fail="$identity_fail E2_STAGED_SERVE_PRESENT"
MODELDIR=$(parse_model_dir "$ENVFILE")
if [ -z "$MODELDIR" ]; then
  identity_fail="$identity_fail E3_MODEL_DIR_UNREADABLE"
elif [ -e "$MODELDIR/$E3_OFFNAME" ]; then
  identity_fail="$identity_fail E3_ARTIFACT_RENAMED"
fi
for b in $REQUIRED_BINS; do
  command -v "$b" >/dev/null || identity_fail="$identity_fail NO_BIN_$b"
done

{
  echo "===== 0.1 IDENTITY (literal) ====="
  echo "TS=$(now)"
  echo "RUNTAG=$TAG  MODE=$RUN_MODE  OUT=$OUT"
  echo "HEAD=$(git -C "$ROOT/vllm" rev-parse HEAD)"
  echo "TREE=$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')"
  echo "DIRTY=$(git -C "$ROOT/vllm" status --porcelain | wc -l)"
  echo "LAST_GOOD=$(cat "$ROOT/state/last_good" 2>/dev/null)"
  echo "INSTALLED_WHEEL=$(cat "$ROOT/state/installed_wheel" 2>/dev/null)"
  echo "BANNER=$(banner_line)  BOOTMARK_LINE=$N0"
  echo "MAINPID=$(boot_pid)  HEALTH=$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")"
  echo "SERVE_SHA=$(serve_sha)  SERVE_SHA_FORM=$(serve_sha_form)"
  echo "SERVE_WANT=shipped $EXP_SERVE_SHA or reviewed $REVIEWED_SERVE_SHA or repo $REPO_SERVE_SHA"
  echo "EXT_KV_READ_IN_SERVE=$(grep -n 'EXT_KV' "$SERVE" | tr '\n' ' ')"
  echo "HOST_PINNED_SERVE_FLAG_LINES=$(grep -c -- '--kv-cache-host-pinned' "$SERVE" 2>/dev/null || true)"
  echo "UNIT_ENV=$(systemctl --user show -p Environment qwen38-fn.service)"
  echo "UNIT_DROPIN_PATHS=$(systemctl --user show -p DropInPaths qwen38-fn.service)"
  echo "DROPIN_DIR_PRESENT=$([ -e "$DROPIN_DIR" ] && echo yes || echo no)"
  echo "DROPIN_DIR_CONTENTS=$(ls -A "$DROPIN_DIR" 2>/dev/null | tr '\n' ' ')"
  echo "E2_STAGED_SERVE_PRESENT=$([ -e "$E2_STAGED_SERVE" ] && echo yes || echo no)"
  echo "E3_ARTIFACT=$([ -n "$MODELDIR" ] && echo "$MODELDIR/$E3_ARTIFACT" || echo unknown)"
  echo "E3_OFFNAME_PRESENT=$([ -n "$MODELDIR" ] && [ -e "$MODELDIR/$E3_OFFNAME" ] && echo yes || echo no)"
  echo "WORKER_PIDS=$WORKERS DISTINCT_RANK_IDS=$RIDS [$RID_LIST]"
  echo "PARTITION_VALUES_LIVE=${PART_LIVE:-none} want $SHIPPED_PARTITION"
  echo "RETENTION_METRIC=$RETENTION_LIVE want $EXP_RETENTION"
  echo "POOL=$POOL0 want $POOL_LIT"
  echo "ARM_STATE_ON_ENTRY=$([ "$LAB0" = False ] && echo OFF_UNTOGGLED || echo "$LAB0")"
  echo "BIN_PATHS=$(for b in $REQUIRED_BINS; do printf '%s=%s ' "$b" "$(command -v "$b" 2>/dev/null || echo MISSING)"; done)"
  "$CLI" status 2>&1
  /home/vllm/.local/bin/stack-switch --status 2>&1 | sed -n '1,12p'
} > "$OUT/IDENTITY.txt" 2>&1

if [ -n "$identity_fail" ]; then
  {
    echo "IDENTITY-GATE FAIL:$identity_fail"
    echo "Seen:   $(banner_line)  MAINPID=$(boot_pid)  label=$LAB0  pool=$POOL0"
    echo "Wanted: $EXP_BANNER  HEAD $EXP_HEAD  TREE $EXP_TREE  pool $POOL_LIT"
    echo "        enable_extensible_kv_cache=False on /metrics, arm A claim line, 4 workers,"
    echo "        partition $SHIPPED_PARTITION, no drop-in, no DropInPaths, no staged"
    echo "        serve copy, no renamed E3 artifact."
    echo "This script reboots the lane twice. It refuses to start on a boot it cannot"
    echo "identify, and none of the checks above change anything."
    case "$identity_fail" in
      *SHIPPED_ARM_EXTENSIBLE_True*)
        echo "The live boot already runs the extensible arm, so an earlier E1 run died"
        echo "after its own reboot and its rescue never ran. That boot is not this run's."
        echo "OWNER ACTION: put the lane back and verify it, then re-fire:"
        echo "  rm $DROPIN; systemctl --user daemon-reload"
        echo "  $CLI deploy $EXP_HEAD --no-git --timeout 900"
        ;;
      *E2_STAGED_SERVE*|*E3_ARTIFACT_RENAMED*|*DROPIN*|*UNIT_HAS_DROPINS*)
        echo "A sibling campaign left state on this lane. These are readings, not a guess"
        echo "about who caused them:"
        echo "  staged serve copy $([ -e "$E2_STAGED_SERVE" ] && echo present || echo absent)"
        echo "  drop-in dir       $([ -e "$DROPIN_DIR" ] && echo present || echo absent)"
        echo "  DropInPaths       $(systemctl --user show -p DropInPaths qwen38-fn.service)"
        echo "  E3 off name       $([ -n "$MODELDIR" ] && [ -e "$MODELDIR/$E3_OFFNAME" ] && echo present || echo absent)"
        echo "OWNER ACTION: archive the leftovers, then re-fire. Nothing here was removed."
        if [ -n "$MODELDIR" ] && [ -e "$MODELDIR/$E3_OFFNAME" ]; then
          echo "  E3 restore: mv \"$MODELDIR/$E3_OFFNAME\" \"$MODELDIR/$E3_ARTIFACT\""
        fi
        ;;
      *NO_BIN_*)
        echo "A binary this script needs is not on PATH, the non-login shell problem"
        echo "OPS-AGENT warns about. BIN_PATHS above shows what resolved."
        echo "OWNER ACTION: bash -lc $ROOT/logs/0042-extensible-kv.sh"
        ;;
    esac
    echo "OWNER ACTION: reconcile the lane, then re-fire phase 0."
  } >> "$OUT/IDENTITY.txt"
  cat "$OUT/IDENTITY.txt" >> "$RESULT" 2>&1
  log "IDENTITY-GATE FAIL:$identity_fail"
  st IDENTITY-FAIL 2 "gate"
  exit 2
fi

cp "$OUT/IDENTITY.txt" "$RESULT" 2>&1
if ! donep phase0; then
  {
    echo "===== 0.2 BOOT GATES, live shipped boot (banner line $N0) ====="
    echo "MAXBATCH_LINE=$(grep -m1 -oE 'max_num_batched_tokens[^0-9]{0,4}9728' "$W0" || echo ABSENT)"
    echo "SPEC4=$(grep -m1 -o "'num_speculative_tokens': 4" "$W0" || echo ABSENT)"
    echo "RETENTION_IN_LOG_LINES=$(grep -c "'prefix_cache_retention_interval'" "$W0")"
    echo "EXT_ARG_DUMP_LINE=$(grep -m1 -o "'enable_extensible_kv_cache': [A-Za-z]*" "$W0" || echo ABSENT)"
    echo "That dump line can only exist on the OFF arm, where False is non-default. Its"
    echo "absence on the ON arm proves nothing, which is why the arm gate reads the metric."
  } >> "$RESULT" 2>&1
  boot_reads control
  {
    echo "TS=$(now)"
    echo "RUST=$(keysig VLLM_USE_RUST_FRONTEND)"
    echo "ARMS=$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)"
    echo "EXTKV=$(keysig EXT_KV)"
    echo "PARTITION=$(partition_values_live)"
    echo "VLLMKEYS=$(envsig '^VLLM_[A-Z0-9_]*=')"
    echo "LABEL=$(extensible_live)"
    echo "POOL=$(pool_tokens "$W0")"
  } > "$OUT/env-baseline.txt" 2>&1
  cat "$OUT/env-baseline.txt" >> "$RESULT"
  snapshot_bootmark
  st PHASE0 0 "identity+bootgates+arm proof+baseline"
  markdone phase0
fi
snapshot_bootmark

if ! donep control; then
  run_cold "$SALT_COLD" ctl || log "control cold rc=$?"
  run_n7 "$SALT_N7" ctl || log "control n7 rc=$?"
  st PHASE-A 0 "control cells on the live shipped boot"
  markdone control
fi
if [ "$CONTROL" = 1 ]; then
  log "control-only run complete; no reboot issued, lane untouched"
  st CAMPAIGN-END 0 "control only"
  exit 0
fi

if ! donep dropin; then
  {
    echo "===== 1 DROP-IN $DROPIN ====="
    echo "TS=$(now)"
  } >> "$RESULT" 2>&1
  if [ -d "$DROPIN_DIR" ]; then
    DROPIN_CREATED=0
    echo "DIR_PREEXISTING=yes contents=$(ls -A "$DROPIN_DIR" | tr '\n' ' ')" >> "$RESULT" 2>&1
  else
    if ! mkdir -p "$DROPIN_DIR"; then
      echo "OWNER ACTION: $DROPIN_DIR could not be created. Nothing was changed." >> "$RESULT"
      st DROPIN-FAIL 2 "mkdir"
      exit 2
    fi
    DROPIN_CREATED=1
    echo "DIR_PREEXISTING=no, this run created it and removes it at the end" >> "$RESULT"
  fi
  DROPIN_LIVE=1
  printf '[Service]\nEnvironment=EXT_KV=1\n' > "$DROPIN"
  if ! grep -qxF 'Environment=EXT_KV=1' "$DROPIN"; then
    echo "DROPIN-FAIL: the file written is not the intended one." >> "$RESULT"
    st DROPIN-FAIL 2 "content"
    exit 2
  fi
  {
    cat "$DROPIN"
    systemctl --user show -p Environment qwen38-fn.service
  } >> "$RESULT" 2>&1
  systemctl --user daemon-reload > "$OUT/daemon-reload-create-$(now).log" 2>&1
  if [ $? -ne 0 ]; then
    {
      echo "OWNER ACTION: daemon-reload failed after writing the drop-in. The file is on"
      echo "disk and the unit has not read it. The rescue removes it on the way out."
      echo "To clear it by hand: rm $DROPIN && systemctl --user daemon-reload"
    } >> "$RESULT"
    st DROPIN-FAIL 2 "reload"
    exit 2
  fi
  st DROPIN 0 "$DROPIN"
  markdone dropin
fi

# reboot LABEL: one deploy --no-git, then the boot gates.
reboot() {
  local label=$1 t0 t1 rc N2 W ok=1 ret_live
  t0=$(epoch)
  "$CLI" deploy "$EXP_HEAD" --no-git --timeout 900 > "$OUT/deploy-$label.log" 2>&1
  rc=$?
  t1=$(epoch)
  {
    echo "===== REBOOT $label ====="
    echo "deploy rc=$rc ts=$(now)"
    echo "WALL_TO_HEALTHY_s=$((t1 - t0))  deploy owns the health poll"
    echo "HEAD=$(git -C "$ROOT/vllm" rev-parse HEAD)"
    echo "TREE=$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')"
    echo "DIRTY=$(git -C "$ROOT/vllm" status --porcelain | wc -l)"
    echo "BANNER=$(banner_line)"
    echo "MAINPID=$(boot_pid)"
    echo "SERVE_SHA=$(serve_sha) FORM=$(serve_sha_form)"
    echo "HEALTH=$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")"
  } >> "$RESULT" 2>&1
  if [ "$rc" -ne 0 ]; then
    st DEPLOY-$label $rc "deploy failed, auto-rollback may have fired"
    return 1
  fi
  W=$(window_for "$label")
  N2=$(banner_line | cut -d: -f1)
  if [ -z "$N2" ]; then
    echo "GATE-FAIL NO-BANNER: the log holds no banner line to anchor $label on" >> "$RESULT"
    st BOOTGATE-$label 4 "no banner anchor"
    return 1
  fi
  [ "$(git -C "$ROOT/vllm" rev-parse HEAD)" = "$EXP_HEAD" ] || { ok=0; echo "GATE-FAIL HEAD" >> "$RESULT"; }
  [ "$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')" = "$EXP_TREE" ] || { ok=0; echo "GATE-FAIL TREE" >> "$RESULT"; }
  banner_line | grep -qF "$EXP_BANNER" || { ok=0; echo "GATE-FAIL BANNER" >> "$RESULT"; }
  [ "$(grep -cF 'Setting attention block size to 3232' "$W")" -ge 4 ] || { ok=0; echo "GATE-FAIL BLOCK3232" >> "$RESULT"; }
  grep -qE "max_num_batched_tokens[^0-9]{0,4}9728" "$W" || { ok=0; echo "GATE-FAIL MAXBATCH" >> "$RESULT"; }
  grep -qF "'num_speculative_tokens': 4" "$W" || { ok=0; echo "GATE-FAIL MTP4" >> "$RESULT"; }
  grep -qF 'kv lcm block sizes 3232' "$W" || { ok=0; echo "GATE-FAIL LCM" >> "$RESULT"; }
  grep -qF 'kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)' "$W" \
    || { ok=0; echo "GATE-FAIL GROUPS-MOVED" >> "$RESULT"; }
  ret_live=$(retention_live)
  [ "$ret_live" = "$EXP_RETENTION" ] \
    || { ok=0; echo "GATE-FAIL RETENTION_METRIC_${ret_live:-none}_WANT_$EXP_RETENTION" >> "$RESULT"; }
  [ "$(claim_count "$W")" -ge 1 ] || { ok=0; echo "GATE-FAIL ARM_A_CLAIM_ABSENT" >> "$RESULT"; }
  [ "$(count_of ERROR "$W")" = 0 ] || { ok=0; echo "GATE-FAIL ERRORS" >> "$RESULT"; }
  [ "$(worker_pid_count)" = 4 ] || { ok=0; echo "GATE-FAIL WORKER_PIDS" >> "$RESULT"; }
  [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")" = 200 ] \
    || { ok=0; echo "GATE-FAIL HEALTH" >> "$RESULT"; }
  if [ "$ok" != 1 ]; then
    st BOOTGATE-$label 4 "gates off, do not measure"
    return 1
  fi
  snapshot_bootmark
  st BOOT-$label 0 "wall=$((t1 - t0))s"
  return 0
}

ARM=""
if ! donep "boot-extkv-$(boot_pid)"; then
  if ! reboot extkv; then
    {
      echo "OWNER ACTION: the extensible boot did not pass its gates. The rescue has"
      echo "removed the drop-in and re-deployed the shipped HEAD once. Read"
      echo "$OUT/deploy-extkv.log and $ROOT/logs/failed-*.log and classify the first"
      echo "traceback before re-firing. Do not re-run the same boot blind."
    } >> "$RESULT"
    RESTORED=1
    st CAMPAIGN-END 4 "candidate boot failed gates"
    exit 4
  fi
  W=$OUT/boot-window-extkv.log
  boot_reads extkv
  ARM=$(arm_state "$W")
  {
    echo "===== 2 ARM GATE, the extensible boot reads $ARM ====="
    echo "POOL=$(pool_tokens "$W") want over $POOL_BAR for a capacity case"
    echo "FALLBACK_REASON=$(grep -m1 -oE "${DISABLE_LINE}[^(]*" "$W" || echo ABSENT)"
    echo "IMEX_NOTE=$(grep -m1 -oE 'Extensible KV cache off:[^\"]*' "$W" || echo ABSENT)"
    echo "The arm is proven by the resolved metric label, corroborated by the allocator"
    echo "reads above. No log-only claim is used, because the ON arm prints no key that the"
    echo "shipped arm does not already cover in the non-default args dump."
  } >> "$RESULT" 2>&1
  case $ARM in
    ON) : ;;
    OFF_FORCED_VMM)
      {
        echo "===== 2b NO CELLS: the driver refused the extensible KV cache ====="
        echo "That is the answer this run was funded for. The boot is the shipped"
        echo "configuration, so a cell on it is a duplicate control draw."
        echo "OWNER ACTION: none. Phase 4 restores and asserts, and the verdict names the"
        echo "reason line above."
      } >> "$RESULT"
      st ARM-REFUSED 0 "fallback warning recorded, cells skipped"
      ;;
    *)
      {
        echo "===== 2b ARM REFUSED: the boot reads $ARM, which is neither arm ====="
        echo "want  ON, or OFF_FORCED_VMM with the fallback warning"
        echo "seen  label=$(extensible_live) EXT_KV env=$(keysig EXT_KV) warning lines=$(count_of "$DISABLE_LINE" "$W")"
        echo "A draw labelled with the wrong arm poisons every figure built from it, so no"
        echo "cell fired. Phase 4 restores and asserts."
      } >> "$RESULT"
      st ARM-REFUSED 8 "$ARM"
      ;;
  esac
  markdone "boot-extkv-$(boot_pid)"
else
  ARM=$(arm_state "$(window_for extkv-live)")
  log "resume: the live boot carries DONE-boot-extkv-$(boot_pid) and reads $ARM"
fi

if ! donep cells-extkv; then
  if [ "$ARM" != ON ]; then
    ARM=$(arm_state "$(window_for precells)")
  fi
  if [ "$ARM" = ON ]; then
    rc=0
    run_cold "$SALT_COLD" exkv || rc=$?
    if [ ! -s "$OUT/exkv-cold-$SALT_COLD.json" ]; then
      log "cold redraw at $SALT_COLD_X, the first draw produced no json"
      run_cold "$SALT_COLD_X" exkv || rc=$?
    fi
    run_n7 "$SALT_N7" exkv || rc=$?
    if [ ! -s "$OUT/exkv-n7-$SALT_N7.json" ]; then
      log "n7 redraw at $SALT_N7_X, the first draw produced no json"
      run_n7 "$SALT_N7_X" exkv || rc=$?
    fi
    st CELLS-EXKV $rc "cold+n7 on the extensible boot, one draw each"
  else
    {
      echo "===== 3 NO CELLS: the live boot reads $ARM, not ON ====="
      echo "No exkv-*.json was written. The verdict prints NO-READ for both arms."
    } >> "$RESULT"
    st CELLS-EXKV 0 "skipped, arm is $ARM"
  fi
  markdone cells-extkv
fi

if ! donep restore; then
  log "phase 4: drop-in out, one --no-git boot, shipped state asserted"
  if ! remove_dropin; then
    {
      echo "OWNER ACTION: CRITICAL, $DROPIN is still in place. Do not boot on top of it."
      echo "Remove it by hand, run systemctl --user daemon-reload, then re-fire this"
      echo "phase so the restore boot and its assertions run."
    } >> "$RESULT"
    st RESTORE-DROPIN 6 "drop-in still present"
    exit 6
  fi
  {
    echo "===== 4 DROP-IN REMOVED ====="
    echo "TS=$(now)"
    echo "DROPIN_PRESENT=$([ -e "$DROPIN" ] && echo yes || echo no)"
    echo "DROPIN_DIR_PRESENT=$([ -e "$DROPIN_DIR" ] && echo yes || echo no)"
    echo "DROPIN_DIR_CONTENTS=$(ls -A "$DROPIN_DIR" 2>/dev/null | tr '\n' ' ')"
    systemctl --user show -p Environment qwen38-fn.service
    systemctl --user show -p DropInPaths qwen38-fn.service
    echo "SERVE_SHA=$(serve_sha) FORM=$(serve_sha_form), which this run never wrote"
  } >> "$RESULT" 2>&1
  if ! reboot shipped; then
    {
      echo "OWNER ACTION: the restore boot failed its gates. The drop-in is gone and the"
      echo "unit env is clean, so the configuration on disk is shipped, but no healthy"
      echo "boot is proven. The rescue issues no second deploy: do not re-run the same boot"
      echo "blind. Read $OUT/deploy-shipped.log and $ROOT/logs/failed-*.log, then deploy"
      echo "once by hand:"
      echo "  $CLI deploy $EXP_HEAD --no-git --timeout 900"
    } >> "$RESULT"
    RESTORED=1
    RESCUED=1
    st CAMPAIGN-END 5 "restore boot failed gates"
    exit 5
  fi
  boot_reads shipped
  W=$OUT/boot-window-shipped.log
  LABF=$(extensible_live)
  ARMF=$(arm_state "$W")
  {
    echo "===== 5 SHIPPED-STATE ASSERTIONS, final boot ====="
    echo "TS=$(now)"
    echo "HEAD=$(git -C "$ROOT/vllm" rev-parse HEAD)"
    echo "TREE=$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')"
    echo "SERVE_SHA=$(serve_sha) FORM=$(serve_sha_form)"
    echo "EXPECT_SERVE_SHA=any of shipped, reviewed or repo, none written by this run"
    echo "LAST_GOOD=$(cat "$ROOT/state/last_good" 2>/dev/null)"
    echo "INSTALLED_WHEEL=$(cat "$ROOT/state/installed_wheel" 2>/dev/null)"
    echo "DROPIN_PRESENT=$([ -e "$DROPIN" ] && echo yes || echo no)"
    echo "DROPIN_DIR_PRESENT=$([ -e "$DROPIN_DIR" ] && echo yes || echo no)"
    echo "DROPIN_DIR_CONTENTS=$(ls -A "$DROPIN_DIR" 2>/dev/null | tr '\n' ' ')"
    echo "UNIT_DROPIN_PATHS=$(systemctl --user show -p DropInPaths qwen38-fn.service)"
    echo "UNIT_ENV=$(systemctl --user show -p Environment qwen38-fn.service)"
    echo "ARM_STATE=$ARMF want OFF_UNTOGGLED"
    echo "LABEL=$LABF want False"
    echo "POOL=$(pool_tokens "$W") want $POOL_LIT"
    echo "POOL_LINE=$(pool_line "$W")"
    echo "ARM_A_CLAIM=$(claim_count "$W") want at least 1"
    echo "ERROR_COUNT=$(count_of ERROR "$W") want 0"
    echo "EXTENDED_TO_LINES=$(count_of 'Extended KV cache to ' "$W") want 0"
    echo "DISABLE_LINES=$(count_of "$DISABLE_LINE" "$W")"
    echo "GROUPS=$(grep -m1 -o 'kv cache group sizes ([0-9, ]*)' "$W" || echo ABSENT)"
    echo "LCM=$(grep -m1 -o 'kv lcm block sizes [0-9]*' "$W" || echo ABSENT)"
    echo "EXT_ARG_DUMP_LINE=$(grep -m1 -o "'enable_extensible_kv_cache': [A-Za-z]*" "$W" || echo ABSENT)"
    echo "FRONTEND_LINE=$(grep -m1 -o 'Launching Rust frontend:' "$W" || echo ABSENT)"
    echo "RUST_ENV=$(keysig VLLM_USE_RUST_FRONTEND)  serving-tree read"
    echo "ARMS_ENV=$(keysig VLLM_QWEN4EXP_DRAFT_W8A8 VLLM_QWEN4EXP_DENSE_W8A8)  serving-tree read"
    echo "EXTKV_ENV=$(keysig EXT_KV)  serving-tree read"
    echo "PARTITION_VALUES_LIVE=$(partition_values_live)"
    "$CLI" status 2>&1
  } >> "$RESULT" 2>&1

  final_fail=""
  serve_sha_accepted "$(serve_sha)" || final_fail="$final_fail SERVE_SHA"
  [ -e "$DROPIN" ] && final_fail="$final_fail DROPIN_FILE_PRESENT"
  [ -e "$DROPIN_DIR" ] && [ -n "$(ls -A "$DROPIN_DIR" 2>/dev/null)" ] \
    && final_fail="$final_fail DROPIN_DIR_NOT_EMPTY"
  [ "$(systemctl --user show -p DropInPaths qwen38-fn.service)" = "DropInPaths=" ] \
    || final_fail="$final_fail UNIT_STILL_HAS_DROPINS"
  [ "$LABF" = False ] || final_fail="$final_fail EXTENSIBLE_${LABF:-unread}"
  [ "$ARMF" = OFF_UNTOGGLED ] || final_fail="$final_fail ARM_NOT_SHIPPED"
  [ "$(count_of 'Extended KV cache to ' "$W")" = 0 ] || final_fail="$final_fail EXTENDED_LINES_PRESENT"
  POOLF=$(pool_tokens "$W")
  [ "$POOLF" = "$POOL_LIT" ] || final_fail="$final_fail POOL_SEES_${POOLF:-none}_WANT_$POOL_LIT"
  [ "$(claim_count "$W")" -ge 1 ] || final_fail="$final_fail ARM_A_CLAIM_ABSENT"
  [ "$(count_of ERROR "$W")" = 0 ] || final_fail="$final_fail ERRORS_ON_RETURN"
  [ "$(worker_pid_count)" = 4 ] || final_fail="$final_fail WORKER_PIDS_ON_RETURN"
  [ "$(partition_values_live)" = "$SHIPPED_PARTITION" ] \
    || final_fail="$final_fail PARTITION_NOT_SHIPPED"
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
  extkv_base=$(sed -n 's/^EXTKV=//p' "$OUT/env-baseline.txt")
  [ -n "$extkv_base" ] || final_fail="$final_fail EXTKV_BASELINE_EMPTY"
  [ "$(keysig EXT_KV)" = "$extkv_base" ] || final_fail="$final_fail EXTKV_ENV_CHANGED_FROM_BASELINE"
  vkeys_base=$(sed -n 's/^VLLMKEYS=//p' "$OUT/env-baseline.txt")
  [ -n "$vkeys_base" ] || final_fail="$final_fail VLLMKEYS_BASELINE_EMPTY"
  [ "$(envsig '^VLLM_[A-Z0-9_]*=')" = "$vkeys_base" ] \
    || final_fail="$final_fail VLLM_ENV_CHANGED_FROM_BASELINE"
  if [ -n "$final_fail" ]; then
    {
      echo "FINAL-ASSERT FAIL:$final_fail"
      echo "baseline:"
      sed -n 's/^/  /p' "$OUT/env-baseline.txt"
      echo "OWNER ACTION: the lane did not return to the shipped state. Reconcile by hand"
      echo "before serving traffic. The drop-in and serve reads are above."
    } >> "$RESULT"
    RESTORED=1
    RESCUED=1
    st FINAL-ASSERT 7 "$final_fail"
    exit 7
  fi
  RESTORED=1
  RESCUED=1
  st PHASE-4 0 "shipped state restored and asserted"
  markdone restore
fi

"$VENV_PY" - "$OUT" "$POOL_LIT" "$POOL_BAR" "$POOL_RESIDENT6" "$COLD_SUST_REF" \
    "$COLD_SUST_FLOOR" "$COLD_TTFT_REF" "$COLD_TTFT_CEIL" "$BOOT_TERM" "$RESOLVE_FLOOR" \
    "$COLD_SPREAD" "$TTFT_SPREAD" "$TPC_LO" "$TPC_HI" >> "$RESULT" <<'PYEOF'
import glob, json, os, re, statistics, sys

out = sys.argv[1]
POOL_LIT, POOL_BAR, POOL_RES6 = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
SUST_REF, SUST_FLOOR = float(sys.argv[5]), float(sys.argv[6])
TTFT_REF, TTFT_CEIL = float(sys.argv[7]), float(sys.argv[8])
BOOT_TERM, RESOLVE = float(sys.argv[9]), float(sys.argv[10])
COLD_SPREAD, TTFT_SPREAD = float(sys.argv[11]), float(sys.argv[12])
TPC_LO, TPC_HI = float(sys.argv[13]), float(sys.argv[14])
PLATEAU_MIN_S = 10.0
ACC_MATCH_TOL = 0.1


def rd(path):
    try:
        with open(path, errors="ignore") as f:
            return f.read()
    except OSError:
        return ""


def pool_of(tag):
    m = re.search(r"GPU KV cache size: ([0-9,]+) tokens",
                  rd(os.path.join(out, "boot-window-%s.log" % tag)))
    return int(m.group(1).replace(",", "")) if m else None


def label(tag, key):
    m = re.search(r'[,{]%s="([^"]*)"' % key, rd(os.path.join(out, "metrics-%s.txt" % tag)))
    return m.group(1) if m else None


def draws(tag, kind):
    rows = []
    for f in sorted(glob.glob(os.path.join(out, "%s-%s-*.json" % (tag, kind)))):
        try:
            with open(f) as fh:
                d = json.load(fh)
        except Exception:
            continue
        for r in d.get("rows") or []:
            rows.append((os.path.basename(f), r))
    return rows


def plateau(row):
    """Derived plateau figures for one row, the only cadence figure this base gives."""
    acc = row.get("acc_window_len") or row.get("mean_acceptance_length")
    lo, hi = row.get("ttft_max_s") or 0.0, row.get("wall_s") or 0.0
    ticks = [(x, v) for x, v in (row.get("samples") or []) if lo <= x <= hi and v > 0]
    if len(ticks) < 3 or not acc:
        return None
    seed = max(range(len(ticks)), key=lambda k: ticks[k][1])
    keep = 0.7 * ticks[seed][1]
    i = j = seed
    while i - 1 >= 0 and ticks[i - 1][1] >= keep:
        i -= 1
    while j + 1 < len(ticks) and ticks[j + 1][1] >= keep:
        j += 1
    win = ticks[i:j + 1]
    rate = statistics.median([v for _, v in win])
    tpc = (row.get("concurrency") or 0) * acc
    span = win[-1][0] - win[0][0]
    return {"span": span, "rate": rate, "acc": acc, "tpc": tpc,
            "cyc": 1000.0 * tpc / rate, "mspt": 1000.0 / rate, "n": len(ticks),
            "ok": span >= PLATEAU_MIN_S}


def guards(r):
    bg = (r.get("bg_drafts_pre") or 0) + (r.get("bg_drafts_post") or 0)
    return bg == 0 and (r.get("preemptions") or 0) == 0


def first(rows):
    return rows[0][1] if rows else None


def bg_of(r):
    return (r.get("bg_drafts_pre") or 0) + (r.get("bg_drafts_post") or 0)


res = ["", "===== E1 VERDICT: extensible KV cache ====="]
res.append("Each boot is placed by its own enable_extensible_kv_cache metric label:")
for tag in ("control", "extkv", "shipped"):
    res.append("  %-8s label=%s resolution_ran=%s blocks=%s pool=%s"
               % (tag, label(tag, "enable_extensible_kv_cache") or "MISSING",
                  label(tag, "_extensible_kv_cache_resolved") or "MISSING",
                  label(tag, "num_gpu_blocks") or "MISSING",
                  pool_of(tag) or "MISSING"))

pc, pa, ps = pool_of("control"), pool_of("extkv"), pool_of("shipped")
res.append("")
res.append("CAPACITY, the primary reading, and not a timing column")
if pc and pa:
    d = 100.0 * (pa - pc) / pc
    res.append("  pool control=%d arm=%d" % (pc, pa))
    res.append("  delta = (%d - %d) / %d * 100 = %d / %d * 100 = %+.2f percent"
               % (pa, pc, pc, pa - pc, pc, d))
    res.append("  bar declared before the run: beat %d by 1 percent, that is %d * 1.01 = %d"
               % (POOL_LIT, POOL_LIT, POOL_BAR))
    res.append("  interesting: %s (arm %d against bar %d)"
               % ("YES" if pa >= POOL_BAR else "NO", pa, POOL_BAR))
    res.append("  sixth 1M resident needs %d tokens: %s"
               % (POOL_RES6, "YES" if pa >= POOL_RES6 else "NO"))
    res.append("  metric cross-check kv_cache_size_tokens control=%s arm=%s, num_gpu_blocks"
               " control=%s arm=%s"
               % (label("control", "kv_cache_size_tokens"),
                  label("extkv", "kv_cache_size_tokens"),
                  label("control", "num_gpu_blocks"), label("extkv", "num_gpu_blocks")))
    res.append("  geometry must be flat or the pool delta means nothing: block_size labels"
               " control=%s arm=%s, util labels control=%s arm=%s, and the group and lcm"
               " lines are in the boot reads above"
               % (label("control", "block_size"), label("extkv", "block_size"),
                  label("control", "gpu_memory_utilization"),
                  label("extkv", "gpu_memory_utilization")))
    if ps == pc:
        res.append("  restore boot pool %s equals the control pool, so the toggle came home"
                   " clean, which is a check and not a gain" % ps)
    else:
        res.append("  restore boot pool %s does not equal the control pool %s" % (ps, pc))
else:
    res.append("  NO-READ: a pool line is missing (control=%s arm=%s)" % (pc, pa))

res.append("")
res.append("DECODE, cold 988k, one draw per arm at the same salt on two boots")
c, a = first(draws("ctl", "cold")), first(draws("exkv", "cold"))
if c and a:
    cs, as_, ca, aa = (c.get("sustained_agg_tps"), a.get("sustained_agg_tps"),
                       c.get("acc_window_len"), a.get("acc_window_len"))
    ct, at = c.get("ttft_mean_s"), a.get("ttft_mean_s")
    if cs and as_:
        d = 100.0 * (as_ - cs) / cs
        res.append("  sustained control=%.2f arm=%.2f" % (cs, as_))
        res.append("  delta = (%.2f - %.2f) / %.2f * 100 = %+.2f percent"
                   % (as_, cs, cs, d))
        matched = bool(ca and aa and abs(ca - aa) < ACC_MATCH_TOL)
        res.append("  acceptance control=%.3f arm=%.3f: %s at the acceptance term"
                   % (ca or 0, aa or 0,
                      "matched" if matched else "NOT matched, so the sustained gap is not a clean read"))
        res.append("  bar declared before the run: arm at or above %.1f, that is %.1f * 0.98"
                   " = %.1f: %s" % (SUST_FLOOR, SUST_REF, SUST_FLOOR,
                                    "PASS" if as_ >= SUST_FLOOR else "FAIL"))
        res.append("  resolution: the measured acceptance-matched cold spread is %.2f percent,"
                   " the measured boot term is %.3f percent, and OPS-AGENT puts one draw's"
                   " floor at %.1f percent" % (COLD_SPREAD, BOOT_TERM, RESOLVE))
        if d <= -RESOLVE:
            res.append("  verdict: RESOLVED REGRESSION")
        elif d >= RESOLVE:
            res.append("  verdict: RESOLVED GAIN")
        else:
            res.append("  verdict: NOT-RESOLVED, %.2f percent is inside one draw, so this is"
                       " no evidence for flipping a shipped default" % d)
    if ct and at:
        d = 100.0 * (at - ct) / ct
        res.append("  TTFT control=%.2f s arm=%.2f s" % (ct, at))
        res.append("  delta = (%.2f - %.2f) / %.2f * 100 = %+.2f percent" % (at, ct, ct, d))
        res.append("  bar declared before the run: arm at or below %.2f s, that is %.2f *"
                   " 1.02: %s" % (TTFT_CEIL, TTFT_REF, "PASS" if at <= TTFT_CEIL else "FAIL"))
        res.append("  TTFT is the one cold column resolvable at one draw: its measured"
                   " draw-to-draw spread is %.2f percent, so the 2 percent bar sits above"
                   " the noise, and this gap is %.2f percent" % (TTFT_SPREAD, abs(d)))
    for lbl, r in (("control", c), ("arm", a)):
        res.append("  %s guards: bg=%.0f preempts=%.0f match=%s wall=%s"
                   % (lbl, bg_of(r), r.get("preemptions") or 0,
                      r.get("tail_match_frac"), r.get("wall_s")))
else:
    res.append("  NO-READ: %s" % ("no arm draw, because the arm did not resolve ON" if not a
                                  else "no control draw"))

res.append("")
res.append("CADENCE, n7 at concurrency 7, one draw per arm, DERIVED not measured")
res.append("  cycle_int_ms is null in every captured cell on this base, basis"
           " no-cycle-interval, because the counter the direct instrument needs is not"
           " published. The cycle figure below is 1000 * tokens-per-cycle / median window"
           " rate. Its per-token normalisation is (1000 * tpc / rate) / tpc = 1000 / rate,"
           " the reciprocal of the rate column printed beside it, so it is not a cost.")
cn, an = draws("ctl", "n7"), draws("exkv", "n7")
if cn and an:
    pcyc, acyc = [], []
    for lbl, rows in (("control", cn), ("arm", an)):
        for name, r in rows:
            p = plateau(r)
            if not p or not p["ok"]:
                res.append("  %s n7 %s: no qualifying plateau (ticks=%s) -> NO-READ"
                           % (lbl, name, 0 if not p else p["n"]))
                continue
            (pcyc if lbl == "control" else acyc).append(p)
            res.append("  %s n7 %s: acceptance=%.3f tok/cycle=%.2f median window rate=%.1f"
                       " tok/s -> derived cycle = 1000 * %.2f / %.1f = %.3f ms, derived"
                       " ms/token = 1000 / %.1f = %.3f, window=%.1f s, ticks=%s, bg=%.0f, %s"
                       % (lbl, name, p["acc"], p["tpc"], p["rate"], p["tpc"], p["rate"],
                          p["cyc"], p["rate"], p["mspt"], p["span"], p["n"], bg_of(r),
                          "guards clean" if guards(r) else "guards CONTAMINATED"))
            if not (TPC_LO <= p["tpc"] <= TPC_HI):
                res.append("    tok/cycle %.2f is off the control band %.1f to %.1f, so this"
                           " cadence figure is a report, not a read"
                           % (p["tpc"], TPC_LO, TPC_HI))
    if pcyc and acyc:
        c0, c1 = pcyc[0]["cyc"], acyc[0]["cyc"]
        d = 100.0 * (c1 - c0) / c0
        res.append("  derived cycle control=%.3f arm=%.3f -> (%.3f - %.3f) / %.3f * 100 ="
                   " %+.2f percent, at tok/cycle %.2f and %.2f"
                   % (c0, c1, c1, c0, c0, d, pcyc[0]["tpc"], acyc[0]["tpc"]))
        res.append("  No bar is declared on this column at one draw per arm: the measured"
                   " boot term %.3f percent and the %.1f percent one-draw floor are both"
                   " larger than the 2 percent the design asked for, and the two draws sit"
                   " on different boots, which cannot be separated from that."
                   % (BOOT_TERM, RESOLVE))
        if abs(d) >= RESOLVE:
            res.append("  What the column can decide: |%.2f| is over the %.1f percent floor,"
                       " so report it as a gross cadence change" % (abs(d), RESOLVE))
        else:
            res.append("  What the column can decide: nothing, |%.2f| is under the %.1f"
                       " percent one-draw floor" % (abs(d), RESOLVE))
else:
    res.append("  NO-READ: %s" % ("no arm draw, because the arm did not resolve ON" if not an
                                  else "no control draw"))

res.append("")
res.append("Guards as measured on this base, not assumed: bg drafts 0 and preemptions 0 are")
res.append("required for a draw to count. tail_match_frac is reported and is not a validity")
res.append("gate, because across 21 captured n7 draws on this tree it never reaches 1.0 (max")
res.append("0.9563), so requiring 1.0 there would void every n7 draw ever fired on this lane.")
res.append("Gate snapshots are in gates.log, and BOOTMARK-SAME=no voids the campaign.")
print("\n".join(res))
print("This compares one candidate boot against one control boot on the same tree with the")
print("same serve script. It cannot separate an arm effect from a boot effect, because the")
print("boot term needs two boots per arm and this run gives each arm one. It certifies")
print("nothing and changes no shipped default. That call is the owner's.")
PYEOF
VERDICT_RC=$?
if [ "$VERDICT_RC" -ne 0 ]; then
  {
    echo "VERDICT-FAIL: the verdict block exited $VERDICT_RC. The comparison above is"
    echo "incomplete and no figure from it should be read."
  } >> "$RESULT"
fi
st VERDICT $VERDICT_RC "written"

{
  echo
  echo "===== 7 FINAL STATUS, read-only ====="
  "$CLI" status 2>&1
  echo "TS=$(now)"
  echo "TAG=$TAG OUT=$OUT"
  echo "markers: $(ls "$OUT"/DONE-* 2>/dev/null | tr '\n' ' ')"
} >> "$RESULT" 2>&1
st CAMPAIGN-END $VERDICT_RC "ok"
if [ "$VERDICT_RC" = 0 ]; then
  rm -f "$OUT/DONE-phase0" "$OUT/DONE-control" "$OUT/DONE-dropin" \
        "$OUT/DONE-cells-extkv" "$OUT/DONE-restore" "$OUT"/DONE-boot-extkv-*
fi
log "campaign complete"
exit $VERDICT_RC
