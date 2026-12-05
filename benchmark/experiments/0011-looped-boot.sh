#!/usr/bin/env bash
# sicko:keep 0011: GPU boot of the looped Qwen3.8-Flash-Next target without
# sicko:keep touching production files.
# sicko:keep
# sicko:keep 0010 came up healthy but served the STOCK architecture
# sicko:keep ("Resolved architecture: Qwen4ExpForConditionalGeneration"). Two
# sicko:keep causes, both visible before a restart:
# sicko:keep   1. nothing in vllm/ imports vllm.models.qwen4_exp.looped, so the
# sicko:keep      register() at looped/__init__.py:224 never runs and the
# sicko:keep      registry has no LoopedQwen4ExpForCausalLM. The served tree
# sicko:keep      gets one untracked module that imports the package.
# sicko:keep   2. VLLM_LOOPED_CKPT must name a file: resolve_adapter_checkpoint
# sicko:keep      returns None for a directory and the loop then stays off
# sicko:keep      with no error.
# sicko:keep
# sicko:keep /opt/ai stays read only (a previous edit of the served config.json
# sicko:keep took production down for hours): the looped model dir is a copy of
# sicko:keep the metadata plus links to the shards. The tracked serve script is
# sicko:keep copied to /tmp and only the copy is patched. `deploy` is never
# sicko:keep run for the loop (it promotes last_good on any healthy boot):
# sicko:keep last_good is saved first and put back by hand.
# sicko:keep
# sicko:keep Phases (--boots-free; the exit trap restores on every path):
# sicko:keep   G0  prod health 200, adapter, branch tree, model copy, CPU build
# sicko:keep       of the looped target with the serve env (no GPU, no restart)
# sicko:keep   G1  drop-in + temp launcher, checkout, start, health poll, gates
# sicko:keep   G2  three 8-token probes, answers verbatim
# sicko:keep   G3  restore shipped, verify health, record last_good
# sicko:keep Modes: --selftest (read-only), --cellstub (offline gate/classifier
# sicko:keep checks on synthetic input).
# sicko:keep
# sicko:keep Run:
# sicko:keep   /home/gab/.local/share/toolsmith/tools/bin/ssh-detached-run \
# sicko:keep     --target vllm@10.0.3.245 \
# sicko:keep     --log /home/vllm/stacks/qwen38-fn/logs/0011-loop/driver.log \
# sicko:keep     --timeout 5400 -- 'bash /home/vllm/stacks/qwen38-fn/benchmark-run/0011-looped-boot.sh'

set -uo pipefail
PATH=/usr/local/bin:/usr/bin:/bin:$PATH

V=/home/vllm/stacks/qwen38-fn
PY=${PY:-$V/vllm/.venv/bin/python}
CLI=$V/bin/qwen38-fn
BASE=http://127.0.0.1:8000
SLOG=$V/logs/current.log
LAUNCH=$V/bin/run-server.sh
SERVE=$V/patchset/serve-4x-1m.sh
DROPIN=/home/vllm/.config/systemd/user/qwen38-fn.service.d
OUT=$V/logs/0011-loop
STATUS=$OUT/STATUS.log
PROBES=$OUT/probes.tsv

PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f
PROD_TREE=c76a5004b934ce65f77c42d2b7506f3047f755ca
LAST_GOOD_SNAPSHOT=$OUT/last_good.prod
LOOP_REF=loopfix-lab
LOOP_SHA=${LOOP_SHA:-2997564ca3c891e00b175cb7dd5b065156973f3c}
LOOP_TREE=${LOOP_TREE:-33d9ce3612a8491be70f6bd8c6c086f51cf47985}

SERVED_MODEL=/opt/ai/models/Qwen/Qwen3.8-Flash-Next-FP8
LOOPED_MODEL=/home/vllm/models/Qwen3.8-Flash-Next-looped
ADAPTER_DIR=/home/vllm/models/Looped-Qwen3.8-Flash-Next
ADAPTER=$ADAPTER_DIR/ckpt_final.safetensors
ADAPTER_BYTES=280990961
ADAPTER_SHA16=021b46c882468bd6

TMP_SERVE=/tmp/serve-looped.sh
TMP_LAUNCH=/tmp/run-server-looped.sh
DROPIN_FILE=$DROPIN/0011-looped.conf
IMPORT_HOOK_DIR=$V/vllm/vllm/models/qwen4_exp/looped_boot_import

PP_SPLIT=8,8,16,16
LOOP_PASSES=4
CTX=${CTX:-1000000}
LOOP_ARCH=LoopedQwen4ExpForCausalLM
LOOP_MTP_ARCH=LoopedQwen4ExpMTP
LOOP_VARS=(VLLM_PP_LAYER_PARTITION VLLM_LOOPED_CKPT VLLM_LOOPED_NUM_PASSES
           VLLM_QWEN4EXP_LOOP_FOLD)
PROBE_TOKENS=8
BOOT_CAP=${BOOT_CAP:-900}
SERVED=qwen3.8-flash-next-fp8
GATES=(served_arch drafter_arch model_path pp_split loop_ckpt loop_passes
       loop_fold loop_plan adapter_fold load_counts language_model_only
       kv_groups pool spec errors tracebacks health)

MODE=run
for arg in "$@"; do
  case $arg in
    --selftest) MODE=selftest ;;
    --cellstub) MODE=cellstub ;;
    --retry) ;;
    --*) echo "0011-looped-boot.sh: unknown argument $arg" >&2; exit 2 ;;
  esac
done
[[ $MODE == cellstub ]] || mkdir -p "$OUT"

CAMPAIGN_T0=$(date +%s)
now() { date -u +%FT%TZ; }
elapsed() { echo $(( $(date +%s) - CAMPAIGN_T0 )); }
st() { printf 'STATUS|%s|%s|ts=%s el=%ss %s\n' "$1" "$2" "$(now)" "$(elapsed)" "$3" | tee -a "$STATUS"; }

proc_env() {
  local pid=$1
  [[ -n $pid && -r /proc/$pid/environ ]] || return 1
  tr '\0' '\n' < "/proc/$pid/environ"
}

mainpid() { systemctl --user show --value -p MainPID qwen38-fn.service; }
health() { curl -s -m 8 -o /dev/null -w '%{http_code}' "$BASE/health"; }

snap() {
  curl -s -m 8 "$BASE/metrics" | awk '
    /^vllm:num_requests_running\{/    { r = $2 + 0 }
    /^vllm:num_requests_waiting\{/    { w = $2 + 0 }
    /^vllm:generation_tokens_total\{/ { g = $2 + 0 }
    /^vllm:prompt_tokens_total\{/     { p = $2 + 0 }
    /^vllm:kv_cache_usage_perc\{/     { u = $2 + 0 }
    END { printf "%d %d %d %d %.4f\n", r, w, g, p, u }'
}
fmt() { printf 'run=%s wait=%s gen=%s prompt=%s usage=%s' "$@"; }

idle_gate() {
  local label=$1 cap=${2:-120} t0 quiet=0 r=0 w=0 g=0 p=0 u=0 s
  t0=$(date +%s)
  while (( $(date +%s) - t0 < cap )); do
    s=$(snap)
    [[ -z $s ]] && { sleep 3; continue; }
    read -r r w g p u <<< "$s"
    if (( r == 0 && w == 0 )); then
      quiet=$(( quiet + 3 ))
      (( quiet >= 9 )) && { st GATE-$label 0 "held=${quiet}s $(fmt $r $w $g $p $u)"; return 0; }
    else
      quiet=0
    fi
    sleep 3
  done
  st GATE-$label 1 "CAP=${cap}s last=$(fmt $r $w $g $p $u)"
  return 1
}

boot_slice() { tail -n +$(( ${LOGBASE:-1} + 1 )) "$SLOG" 2>/dev/null; }
face() { sed -n "s/^$2=//p" "$1" | head -1; }

# ---------------------------------------------------------------- preflight

adapter_check() {
  local bytes sha
  bytes=$(stat -c%s "$ADAPTER" 2>/dev/null)
  sha=$(sha256sum "$ADAPTER" 2>/dev/null | cut -c1-16)
  if [[ ${ADAPTER_SKIP_SHA:-0} != 1 ]]; then
    [[ $bytes == "$ADAPTER_BYTES" && $sha == "$ADAPTER_SHA16" ]] \
      || { st ADAPTER 1 "bytes=${bytes:-none} want=$ADAPTER_BYTES sha16=${sha:-none} want=$ADAPTER_SHA16"; return 1; }
  fi
  [[ $bytes == "$ADAPTER_BYTES" ]] || { st ADAPTER 1 "bytes=${bytes:-none} want=$ADAPTER_BYTES"; return 1; }
  [[ -r $ADAPTER ]] || { st ADAPTER 1 "not readable by $(id -un)"; return 1; }
  st ADAPTER 0 "file=$ADAPTER bytes=$bytes sha16=$sha"
}

ensure_ref() {
  local got tree
  got=$(git -C "$V/vllm" rev-parse --verify -q "$LOOP_SHA" 2>/dev/null)
  tree=$(git -C "$V/vllm" rev-parse -q --verify "$LOOP_SHA^{tree}" 2>/dev/null)
  if [[ $got != "$LOOP_SHA" || $tree != "$LOOP_TREE" ]]; then
    st REF-$LOOP_REF 1 "head=${got:-absent} want=$LOOP_SHA tree=${tree:-absent} want=$LOOP_TREE"
    return 1
  fi
  st REF-$LOOP_REF 0 "head=$got tree=$tree"
}

# sicko:keep The drafter reads mtp_draft_vocab_ids.pt from model_config.model
# sicko:keep (nvidia/mtp.py:492) and the looped drafter also copies it into that
# sicko:keep dir. A link there would write through to /opt/ai, so that file is
# sicko:keep a real copy: reading still needs no link into the served directory.
model_copy() {
  local base=$SERVED_MODEL src dst linked=0 expected inode_served
  [[ -r $base/config.json ]] || { st MODEL-COPY 1 "$base/config.json is not readable"; return 1; }
  [[ $LOOPED_MODEL -ef $SERVED_MODEL ]] && { st MODEL-COPY 1 "$LOOPED_MODEL resolves to the served dir: refusing"; return 1; }
  inode_served=$(stat -c%i "$base/config.json")
  mkdir -p "$LOOPED_MODEL"
  for src in "$base"/*; do
    dst=$LOOPED_MODEL/$(basename "$src")
    case $src in
      *.safetensors) ln -sfn "$src" "$dst"; linked=$(( linked + 1 )) ;;
      config.json|.cache) continue ;;
      mtp_draft_vocab_ids.pt) cp -a "$src" "$dst" ;;
      *) [[ -e $dst && ! -L $dst ]] || { cp -aR "$src" "$dst" 2>/dev/null || ln -sfn "$src" "$dst"; } ;;
    esac
  done
  cp -a "$base/config.json" "$LOOPED_MODEL/config.json"
  "$PY" - "$LOOPED_MODEL/config.json" "$LOOP_ARCH" <<'PY'
import json, sys
path, arch = sys.argv[1], sys.argv[2]
data = json.load(open(path))
data["architectures"] = [arch]
text = data.get("text_config")
if isinstance(text, dict):
    text["architectures"] = [arch]
json.dump(data, open(path, "w"), indent=2)
PY
  expected=$(ls "$base"/*.safetensors | wc -l)
  [[ $linked == "$expected" ]] || { st MODEL-COPY 1 "linked=$linked want=$expected shards"; return 1; }
  grep -q "\"$LOOP_ARCH\"" "$LOOPED_MODEL/config.json" || { st MODEL-COPY 1 "arch not written"; return 1; }
  [[ $inode_served == "$(stat -c%i "$base/config.json")" ]] || { st MODEL-COPY 1 "the served config.json was replaced"; return 1; }
  st MODEL-COPY 0 "dir=$LOOPED_MODEL shards_linked=$linked arch=$LOOP_ARCH served_config_mtime=$(stat -c%y "$base/config.json" | head -c 19)"
}

import_hook_on() {
  mkdir -p "$IMPORT_HOOK_DIR"
  {
    echo '# 0011: a package, not a module: checkpoint names under'
    echo '# model.looped_boot_import.* do not resolve to it. Removed by 0011.'
    echo ''
  } > "$IMPORT_HOOK_DIR/__init__.py"
  {
    echo '# 0011: the looped architectures register at import of their package,'
    echo '# and no module of this tree imports it.'
    echo 'from vllm.models.qwen4_exp.looped import register as _register  # noqa: F401'
  } > "$IMPORT_HOOK_DIR/activate.py"
  st IMPORT-HOOK 0 "package=$IMPORT_HOOK_DIR"
}

import_hook_off() {
  [[ -e $IMPORT_HOOK_DIR ]] || { st IMPORT-HOOK-OFF 0 "absent"; return 0; }
  rm -rf "$IMPORT_HOOK_DIR"
  st IMPORT-HOOK-OFF 0 "removed $IMPORT_HOOK_DIR"
}

# sicko:keep Same resolve path the server uses, with no GPU and no weights: a
# sicko:keep tree that cannot serve the architecture fails here, not 200 s in.
cpu_probe() {
  local log=$OUT/cpu-probe.log
  (
    cd "$V/vllm" || exit 1
    CUDA_VISIBLE_DEVICES= VLLM_PP_LAYER_PARTITION=$PP_SPLIT \
      VLLM_LOOPED_CKPT=$ADAPTER VLLM_LOOPED_NUM_PASSES=$LOOP_PASSES \
      VLLM_QWEN4EXP_LOOP_FOLD=preload \
      "$PY" - > "$log" 2>&1 <<'PY'
import importlib, sys
importlib.import_module("vllm.models.qwen4_exp.looped_boot_import.activate")
from vllm.model_executor.models.registry import ModelRegistry
from vllm.models.qwen4_exp.looped.config import (
    resolve_adapter_checkpoint,
    resolve_loop_config,
)
from vllm.models.qwen4_exp.looped.stages import partition_for_loop, plan_loop_stages

missing = [a for a in ("LoopedQwen4ExpForCausalLM", "LoopedQwen4ExpForConditionalGeneration",
                       "LoopedQwen4ExpMTP") if a not in ModelRegistry.models]
print("registered", len(ModelRegistry.models), "missing", missing)
if missing:
    sys.exit(3)
print("adapter", resolve_adapter_checkpoint("/home/vllm/models/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors"))
print("resolver", resolve_loop_config.__name__)
split = partition_for_loop(48, 4, 16, 32)
print("suggested_split", split)
open("/tmp/pp_split.txt", "w").write(",".join(str(x) for x in split))
for rank in range(4):
    print("plan", plan_loop_stages(48, rank, 4, 16, 32).describe())
owners = [r for r in range(4) if plan_loop_stages(48, r, 4, 16, 32).core_active]
print("owners", owners)
if owners != [2]:
    sys.exit(4)
PY
  )
  local rc=$?
  if [[ $rc -eq 0 && -s /tmp/pp_split.txt ]]; then
    PP_SPLIT=$(cat /tmp/pp_split.txt)
    st PP-SPLIT-ADOPTED 0 "computed=$PP_SPLIT"
  fi
  st CPU-PROBE $rc "log=$log $(grep -E 'registered|adapter|suggested_split|owners|Error' "$log" | head -4 | tr '\n' ' ' | head -c 400)"
  return $rc
}

# ---------------------------------------------------------------- serve copy

serve_backup() {
  if [[ -f $OUT/serve-4x-1m.sh.orig ]] && ! cmp -s "$OUT/serve-4x-1m.sh.orig" "$SERVE"; then
    st SERVE-DIRTY 1 "$SERVE changed since the 0011 snapshot"
    return 1
  fi
  [[ -f $OUT/serve-4x-1m.sh.orig ]] || cp -a "$SERVE" "$OUT/serve-4x-1m.sh.orig"
  st SERVE-BACKUP 0 "copy=$OUT/serve-4x-1m.sh.orig sha256=$(sha256sum "$SERVE" | cut -c1-16)"
}

serve_copy() {
  local tmp=$TMP_SERVE miss=""
  cp -a "$SERVE" "$tmp"
  sed -i -E "s/^export VLLM_PP_LAYER_PARTITION=.*/export VLLM_PP_LAYER_PARTITION=$PP_SPLIT/" "$tmp"
  sed -i -E 's/^( *SPEC_CONFIG=.)\{"method":"mtp","num_speculative_tokens":4\}(.)$/\1{"method":"mtp","num_speculative_tokens":4}\2/' "$tmp"
  sed -i -E 's/^( *)--max-model-len 1000000 \\$/\1--max-model-len "$MAXLEN" \\/' "$tmp"
  sed -i -E "1i MAXLEN=\\${VLLM_MAX_MODEL_LEN:-1000000}" "$tmp"
  "$PY" - "$tmp" "$LOOP_ARCH" <<'PY'
import json, re, sys
path, arch = sys.argv[1], sys.argv[2]
out, done = [], 0
for line in open(path).read().splitlines(keepends=True):
    m = re.match(r"^(\s*)--hf-overrides '(\{.*\})'(.*)$", line)
    if m and '"text_config"' in m.group(2) and done == 0:
        payload = json.loads(m.group(2))
        payload["architectures"] = [arch]
        body = json.dumps(payload, separators=(",", ":"))
        line = f"{m.group(1)}--hf-overrides '{body}'{m.group(3)}\n"
        done += 1
    out.append(line)
if done != 1:
    raise SystemExit(f"expected one --hf-overrides line, rewrote {done}")
open(path, "w").write("".join(out))
PY
  bash -n "$tmp" || { st SERVE-COPY 1 "copy fails bash -n"; return 1; }
  grep -qE "^export VLLM_PP_LAYER_PARTITION=$PP_SPLIT$" "$tmp" || miss+="partition "
  grep -q 'LoopedQwen4ExpForCausalLM' "$tmp" || miss+="architectures "
  grep -q '"method":"mtp' "$tmp" || miss+="spec "
  grep -q 'MAXLEN=' "$tmp" || miss+="maxlen "
  grep -q 'language[-_]model[-_]only' "$LAUNCH" || miss+="language_model_only "
  [[ -z $miss ]] || { st SERVE-COPY 1 "copy misses: $miss"; return 1; }
  cmp -s "$SERVE" "$OUT/serve-4x-1m.sh.orig" || { st SERVE-COPY 1 "the served script moved under us"; return 1; }
  st SERVE-COPY 0 "copy=$tmp sha256=$(sha256sum "$tmp" | cut -c1-16) served_sha256=$(sha256sum "$SERVE" | cut -c1-16) split=$PP_SPLIT"
}

# sicko:keep run-server.sh appends --max-num-batched-tokens 9728 AND
# sicko:keep --language-model-only, and the stack needs both. The temp launcher
# sicko:keep passes exactly those two and nothing else.
launcher_copy() {
  {
    echo '#!/usr/bin/env bash'
    echo 'set -euo pipefail'
    echo '[ -f /etc/profile.d/cuda.sh ] && . /etc/profile.d/cuda.sh'
    echo 'export PATH="$HOME/stacks/qwen38-fn/vllm/.venv/bin:$HOME/.local/bin:$PATH"'
    echo ': "${MODEL:?MODEL must be set}"'
    echo 'cd "$HOME/stacks/qwen38-fn/vllm"'
    echo "exec bash $TMP_SERVE --max-num-batched-tokens 9728 --language-model-only \"\$@\""
  } > "$TMP_LAUNCH"
  chmod +x "$TMP_LAUNCH"
  bash -n "$TMP_LAUNCH" || { st LAUNCHER-COPY 1 "temp launcher fails bash -n"; return 1; }
  grep -q 'max-num-batched-tokens 9728' "$TMP_LAUNCH" || { st LAUNCHER-COPY 1 "9728 not appended"; return 1; }
  grep -q 'language[-_]model[-_]only' "$TMP_LAUNCH" || { st LAUNCHER-COPY 1 "language-model-only not appended"; return 1; }
  st LAUNCHER-COPY 0 "file=$TMP_LAUNCH appends=9728+language-model-only exec=$(tail -1 "$TMP_LAUNCH")"
}

dropin_on() {
  local miss=""
  mkdir -p "$DROPIN"
  {
    echo '# 0011 looped boot. Removed by 0011 on every exit path.'
    echo '[Service]'
    echo "Environment=MODEL=$LOOPED_MODEL"
    echo "Environment=\"VLLM_PP_LAYER_PARTITION=$PP_SPLIT\""
    echo "Environment=VLLM_LOOPED_CKPT=$ADAPTER"
    echo "Environment=VLLM_LOOPED_NUM_PASSES=$LOOP_PASSES"
    echo "Environment=VLLM_QWEN4EXP_LOOP_FOLD=preload"
    echo "Environment=VLLM_MAX_MODEL_LEN=$CTX"
    echo "Environment=SPEC=mtp"
    echo 'ExecStart='
    echo "ExecStart=$TMP_LAUNCH"
  } > "$DROPIN_FILE"
  systemctl --user daemon-reload
  grep -qxF "Environment=MODEL=$LOOPED_MODEL" "$DROPIN_FILE" || miss+="model "
  grep -qxF "Environment=\"VLLM_PP_LAYER_PARTITION=$PP_SPLIT\"" "$DROPIN_FILE" || miss+="partition "
  grep -qxF "Environment=VLLM_LOOPED_CKPT=$ADAPTER" "$DROPIN_FILE" || miss+="ckpt "
  grep -qxF "Environment=VLLM_LOOPED_NUM_PASSES=$LOOP_PASSES" "$DROPIN_FILE" || miss+="passes "
  grep -qxF "ExecStart=$TMP_LAUNCH" "$DROPIN_FILE" || miss+="execstart "
  grep -qxF 'ExecStart=' "$DROPIN_FILE" || miss+="execstart-clear "
  [[ -z $miss ]] || { st DROPIN-ON 1 "conf misses: $miss"; return 1; }
  systemctl --user show --value -p ExecStart qwen38-fn.service | grep -q "$TMP_LAUNCH" \
    || { st DROPIN-ON 1 "$DROPIN_FILE does not replace ExecStart: check the [Service] section"; return 1; }
  systemctl --user show --value -p Environment qwen38-fn.service | grep -q "MODEL=$LOOPED_MODEL" \
    || { st DROPIN-ON 1 "$DROPIN_FILE does not set MODEL"; return 1; }
  st DROPIN-ON 0 "file=$DROPIN_FILE exec=[$(systemctl --user show --value -p ExecStart qwen38-fn.service | tr -s ' ' | head -c 200)]"
}

dropin_off() {
  local rc=0
  if [[ -f $DROPIN_FILE ]]; then
    rm -f "$DROPIN_FILE"
    rc=$?
  fi
  [[ -d $DROPIN ]] && rmdir "$DROPIN" 2>/dev/null
  systemctl --user daemon-reload
  st DROPIN-OFF $rc "file=$DROPIN_FILE present=$([[ -e $DROPIN_FILE ]] && echo yes || echo no)"
}

last_good_save() {
  [[ -f $LAST_GOOD_SNAPSHOT ]] || cp -a "$V/state/last_good" "$LAST_GOOD_SNAPSHOT"
  st LAST-GOOD-SAVE 0 "snapshot=$LAST_GOOD_SNAPSHOT value=$(cut -d' ' -f1 "$LAST_GOOD_SNAPSHOT")"
}

last_good_restore() {
  if [[ "$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null)" == "$PROD_SHA" ]]; then
    st LAST-GOOD-RESTORE 0 "already shipped"
    return 0
  fi
  [[ -f $LAST_GOOD_SNAPSHOT ]] || { st LAST-GOOD-RESTORE 1 "no snapshot to restore"; return 1; }
  cp -a "$LAST_GOOD_SNAPSHOT" "$V/state/last_good"
  st LAST-GOOD-RESTORE $? "wrote $(cat "$V/state/last_good")"
}

# ---------------------------------------------------------------- the boot

# sicko:keep `start` on an active unit is a no-op that still returns 0, so a
# sicko:keep restart is stop, wait for MainPID to leave, then start.
stop_and_wait() {
  local cap=${1:-180} t0 pid
  t0=$(date +%s)
  systemctl --user stop qwen38-fn.service
  while (( $(date +%s) - t0 < cap )); do
    pid=$(mainpid)
    [[ $pid == 0 ]] && { st STOP-OK 0 "seconds=$(( $(date +%s) - t0 )) unit=$(systemctl --user is-active qwen38-fn.service)"; return 0; }
    sleep 3
  done
  st STOP-TIMEOUT 1 "MainPID=$(mainpid) after ${cap}s: not starting on top of it"
  return 1
}

start_and_wait() {
  local label=$1 cap=${2:-$BOOT_CAP} t0 old new rc=1
  t0=$(date +%s)
  old=$(mainpid)
  if [[ $old != 0 ]]; then
    stop_and_wait 180 || return 1
  fi
  old=$(mainpid)
  systemctl --user reset-failed qwen38-fn.service
  systemctl --user start qwen38-fn.service
  while (( $(date +%s) - t0 < cap )); do
    new=$(mainpid)
    if [[ $new != "$old" && $new != 0 ]]; then
      if [[ $(health) == 200 ]]; then rc=0; break; fi
    fi
    [[ $(systemctl --user is-active qwen38-fn.service) == failed ]] && break
    sleep 5
  done
  [[ $rc == 0 ]] || st START-UNCONFIRMED 1 "old MainPID=$old new MainPID=$(mainpid): the start did not produce a new server"
  st BOOT-$label $rc "seconds=$(( $(date +%s) - t0 )) old_pid=$old new_pid=$(mainpid) unit=$(systemctl --user is-active qwen38-fn.service) health=$(health) loglines=$(wc -l < "$SLOG")"
  return $rc
}

boot_faces() {
  local out=$1 mode=$2 slice pid env_lines var
  slice=$(boot_slice)
  pid=$(mainpid)
  env_lines=$(proc_env "$pid" 2>/dev/null)
  {
    echo "# 0011 boot faces $(now) mode=$mode mainpid=$pid logmark=$LOGBASE"
    printf 'unit=%s\n' "$(systemctl --user is-active qwen38-fn.service)"
    printf 'head=%s tree=%s\n' "$(git -C "$V/vllm" rev-parse HEAD)" "$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')"
    printf 'slice_lines=%s\n' "$(printf '%s\n' "$slice" | wc -l)"
    printf 'served_arch=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE 'Resolved architecture: [A-Za-z0-9_]+' | cut -d' ' -f3)"
    printf 'drafter_arch=%s\n' "$(printf '%s\n' "$slice" | grep -oE 'Resolved architecture: [A-Za-z0-9_]+' | sed -n 2p | cut -d' ' -f3)"
    printf 'model_path=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE "model='[^']+'" | head -1)"
    printf 'language_model_only=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE 'language_model_only=(True|False)')"
    printf '%s\n' "$slice" | grep -m1 -oE "max_num_batched_tokens': 9728" || echo 'MAX-BATCHED-TOKENS-MISSING'
    printf '%s\n' "$slice" | grep -m1 -oE 'Setting attention block size to [0-9]+' || echo 'BLOCK-SIZE-MISSING'
    printf 'group_sizes=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE 'kv cache group sizes[:( ]+\(?[0-9, ]+\)?')"
    printf 'pool_tokens=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' | grep -oE '[0-9,]+')"
    printf 'max_model_len=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE 'Using max model len [0-9]+' | grep -oE '[0-9]+$')"
    printf 'loop_line=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -E 'The looped target folds the adapter' || echo absent)"
    printf 'adapter_line=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -E 'The looped adapter holds' || echo absent)"
    printf 'load_line=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -E 'landed in the loop pass copies' || echo absent)"
    printf 'speculative_config=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE "speculative_config=SpeculativeConfig\(method=[a-z']+")"
    printf 'error_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c ' ERROR ')"
    printf 'traceback_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c 'Traceback')"
    printf 'oom_lines=%s\n' "$(printf '%s\n' "$slice" | grep -ciE 'out of memory|OutOfMemory')"
    for var in "${LOOP_VARS[@]}" MODEL; do
      if printf '%s\n' "$env_lines" | grep -q "^${var}="; then
        printf 'env_%s=%s\n' "$var" "$(printf '%s\n' "$env_lines" | grep -m1 "^${var}=")"
      else
        printf 'env_%s=ABSENT\n' "$var"
      fi
    done
    echo "last_good=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null)"
    curl -s -m 8 -o /dev/null -w 'health_http=%{http_code}\n' "$BASE/health"
  } > "$out" 2>&1
  st FACES-$mode 0 "file=$out arch=$(face "$out" served_arch) pool=$(face "$out" pool_tokens) err=$(face "$out" error_lines)"
}

gate_loop() {
  local f=$1 rc=0 v k
  declare -A g=()
  chk() {
    local key=$1 ok=$2 detail=$3
    g[$key]=$([[ $ok == 1 ]] && echo PASS || echo FAIL)
    [[ $ok == 1 ]] || rc=1
    st GATE-$key $(( ok == 1 ? 0 : 1 )) "$detail"
  }
  v=$(face "$f" served_arch)
  chk served_arch "$([[ $v == "$LOOP_ARCH" ]] && echo 1 || echo 0)" "reads=$v want=$LOOP_ARCH"
  v=$(face "$f" drafter_arch)
  chk drafter_arch "$([[ $v == "$LOOP_MTP_ARCH" ]] && echo 1 || echo 0)" "reads=$v want=$LOOP_MTP_ARCH"
  v=$(face "$f" model_path)
  chk model_path "$([[ $v == *Qwen3.8-Flash-Next-looped* ]] && echo 1 || echo 0)" "reads=$v want $LOOPED_MODEL"
  v=$(face "$f" env_VLLM_PP_LAYER_PARTITION)
  chk pp_split "$([[ $v == "VLLM_PP_LAYER_PARTITION=$PP_SPLIT" ]] && echo 1 || echo 0)" "environ=$v want=$PP_SPLIT"
  v=$(face "$f" env_VLLM_LOOPED_CKPT)
  chk loop_ckpt "$([[ $v == "VLLM_LOOPED_CKPT=$ADAPTER" ]] && echo 1 || echo 0)" "environ=$v"
  v=$(face "$f" env_VLLM_LOOPED_NUM_PASSES)
  chk loop_passes "$([[ $v == "VLLM_LOOPED_NUM_PASSES=$LOOP_PASSES" ]] && echo 1 || echo 0)" "environ=$v"
  v=$(face "$f" env_VLLM_QWEN4EXP_LOOP_FOLD)
  chk loop_fold "$([[ $v == "VLLM_QWEN4EXP_LOOP_FOLD=preload" ]] && echo 1 || echo 0)" "environ=$v"
  v=$(face "$f" loop_line)
  chk loop_plan "$([[ -n $v && $v != absent ]] && echo 1 || echo 0)" "$(printf '%s' "$v" | head -c 240)"
  v=$(face "$f" adapter_line)
  chk adapter_fold "$([[ -n $v && $v != absent ]] && echo 1 || echo 0)" "$v"
  v=$(face "$f" load_line)
  chk load_counts "$([[ -n $v && $v != absent ]] && echo 1 || echo 0)" "$v"
  v=$(face "$f" language_model_only)
  chk language_model_only "$([[ $v == 'language_model_only=True' ]] && echo 1 || echo 0)" "reads=$v"
  v=$(face "$f" group_sizes)
  chk kv_groups "$([[ -n $v ]] && echo 1 || echo 0)" "reads=$v"
  v=$(face "$f" pool_tokens)
  chk pool "$([[ -n $v ]] && echo 1 || echo 0)" "reads=$v tokens"
  v=$(face "$f" speculative_config)
  chk spec "$([[ $v == *"method='mtp'"* ]] && echo 1 || echo 0)" "reads=$v"
  v=$(face "$f" error_lines)
  chk errors "$([[ ${v:-1} == 0 ]] && echo 1 || echo 0)" "ERROR lines=$v"
  v=$(face "$f" traceback_lines)
  chk tracebacks "$([[ ${v:-1} == 0 ]] && echo 1 || echo 0)" "Traceback lines=$v"
  v=$(face "$f" health_http)
  chk health "$([[ $v == 200 ]] && echo 1 || echo 0)" "http=$v"
  local table=""
  for k in "${GATES[@]}"; do table+="$k=${g[$k]} "; done
  st GATE-TABLE $rc "$table"
  return $rc
}

classify_failure() {
  local window=${2:-$OUT/fail-window.txt} cls="unclassified"
  {
    echo '# first 40 lines after the boot mark that mention an error or a traceback'
    boot_slice | grep -iE 'error|traceback|exception|valueerror|assert' | head -40
  } > "$window" 2>&1
  if grep -qiE 'weight.*(not found|missing|unexpected)|KeyError.*weight' "$window"; then cls="weight mapping"
  elif grep -qiE 'loop span|VLLM_PP_LAYER_PARTITION|plan_loop_stages|pipeline stage' "$window"; then cls="pp split"
  elif grep -qiE 'fold|lora|delta|safetensors' "$window"; then cls="fold"
  elif grep -qiE 'mtp|draft|speculative' "$window"; then cls="mtp"
  elif grep -qiE 'out of memory|OutOfMemory|No available memory|cache blocks' "$window"; then cls="memory"
  elif grep -qiE 'LoopedQwen4Exp|architecture|registry' "$window"; then cls="registration"
  fi
  st FAIL-CLASS 1 "class=$cls window=$window first=[$(sed -n 2,3p "$window" | tr '\n' ' ' | head -c 300)]"
}

# ---------------------------------------------------------------- probes

post_json() {
  local path=$1 body=$2 out=$3 code
  code=$(curl -s -m 600 -o "$out" -w '%{http_code}' -H 'Content-Type: application/json' -d "$body" "$BASE$path")
  st HTTP-$path $([[ $code == 200 ]] && echo 0 || echo 1) "code=$code bytes=$(stat -c%s "$out" 2>/dev/null)"
  [[ $code == 200 ]]
}

probe() {
  local label=$1 kind=$2 ntok=$3 prompt=$4 log raw body fp
  log=$OUT/probe-$label.json
  raw=$OUT/probe-$label.txt
  body=$("$PY" -c '
import json, sys
prompt, kind, ntok, model = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
body = dict(model=model, max_tokens=ntok, temperature=0, ignore_eos=True)
if kind == "chat":
    body["messages"] = [{"role": "user", "content": prompt}]
else:
    body["prompt"] = prompt
print(json.dumps(body))
' "$prompt" "$kind" "$ntok" "$SERVED")
  if [[ $kind == chat ]]; then
    post_json /v1/chat/completions "$body" "$log" || return 1
  else
    post_json /v1/completions "$body" "$log" || return 1
  fi
  "$PY" -c '
import json, sys
log, raw, kind = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(log))
if kind == "chat":
    out = [c["message"].get("content") or "" for c in d["choices"]]
else:
    out = [c.get("text") or "" for c in d["choices"]]
open(raw, "w").write(json.dumps(out, ensure_ascii=False))
print(json.dumps(d.get("usage")))
' "$log" "$raw" "$kind"
  fp=$(sha256sum "$raw" | cut -c1-16)
  printf '%s\t%s\t%s\t%s\t%s\n' "$label" "$kind" "$ntok" "$fp" "$(tr -d '\t' < "$raw")" >> "$PROBES"
  st PROBE-$label 0 "sha16=$fp answer=$(tr -d '\n' < "$raw" | head -c 200)"
}

# ---------------------------------------------------------------- restore

RESTORED=0
DEPLOYING=0
restore() {
  local rc=0 lg head tree drc
  st PHASE 0 "restore: drop-in out, temp launcher out, import hook out, shipped tree, last_good"
  dropin_off
  import_hook_off
  rm -f "$TMP_LAUNCH" "$TMP_SERVE"
  head=$(git -C "$V/vllm" rev-parse HEAD)
  tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')
  if [[ $head == "$PROD_SHA" && $tree == "$PROD_TREE" ]]; then
    st RESTORE-CHECKOUT 0 "tree already shipped ($head)"
    if [[ $(health) != 200 ]]; then
      st RESTORE-VERIFY 0 "shipped tree is in place but health=$(health): starting it"
      start_and_wait restore 900 || rc=1
    fi
  else
    DEPLOYING=1
    "$CLI" deploy "$PROD_SHA" --timeout 900 >> "$OUT/restore-deploy.log" 2>&1
    drc=$?
    DEPLOYING=0
    st RESTORE-DEPLOY $drc "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}') log=$OUT/restore-deploy.log $(tail -2 "$OUT/restore-deploy.log" | tr '\n' ' ' | head -c 200)"
    (( drc == 0 )) || rc=1
  fi
  last_good_restore || rc=1
  lg=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null)
  [[ $lg == "$PROD_SHA" ]] || { st LAST-GOOD-TRAP 1 "last_good=$lg, not shipped"; rc=1; }
  if [[ $(health) != 200 ]]; then
    st RESTORE-VERIFY 0 "restored boot is not healthy yet (health=$(health)): polling, then starting once more"
    start_and_wait restore-retry 300 || { st RESTORE-HEALTH 1 "production is NOT healthy after the restore: owner action needed"; rc=1; }
  fi
  st TRAP-STATE 0 "unit=$(systemctl --user is-active qwen38-fn.service) health=$(health) head=$(git -C "$V/vllm" rev-parse --short HEAD) serve_sha256=$(sha256sum "$SERVE" | cut -c1-16) dropin=$([[ -e $DROPIN_FILE ]] && echo PRESENT || echo absent) tmp_serve=$([[ -e $TMP_SERVE ]] && echo PRESENT || echo absent) import_hook=$([[ -e $IMPORT_HOOK_DIR ]] && echo PRESENT || echo absent)"
  RESTORED=1
  return $rc
}

on_exit() {
  local rc=$?
  st EXIT $rc "0011 stopped here; see $STATUS"
  if (( RESTORED == 0 )); then
    st TRAP-RESTORE 0 "exit trap: restoring the shipped stack"
    local trc=0
    restore || trc=1
    [[ -e $TMP_SERVE ]] && { rm -f "$TMP_SERVE"; st TRAP-TMP 0 "removed $TMP_SERVE"; }
    [[ -e $TMP_LAUNCH ]] && { rm -f "$TMP_LAUNCH"; st TRAP-TMP 0 "removed $TMP_LAUNCH"; }
    [[ -e $IMPORT_HOOK_DIR ]] && { import_hook_off; }
    (( trc == 0 )) || st TRAP-RESTORE-RC 1 "the trap restore reported a failure"
    prod_report
  fi
}

prod_report() {
  local lg
  lg=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null)
  st PROD-HEALTH 0 "health=$(health) unit=$(systemctl --user is-active qwen38-fn.service) head=$(git -C "$V/vllm" rev-parse --short HEAD) last_good=$lg pool=$(curl -s -m 8 "$BASE/metrics" | grep -m1 -oE 'kv_cache_size_tokens="[0-9]+"') serve_restored=$([[ -f $OUT/serve-4x-1m.sh.orig ]] && cmp -s "$SERVE" "$OUT/serve-4x-1m.sh.orig" && echo yes || echo NO) dropin=$([[ -e $DROPIN_FILE ]] && echo PRESENT || echo absent) import_hook=$([[ -e $IMPORT_HOOK_DIR ]] && echo PRESENT || echo absent)"
  st REPORT-FINAL 0 "production: $(st_last_prod)"
}
st_last_prod() { printf 'health=%s' "$(health)"; }

# ---------------------------------------------------------------- cellstub

if [[ $MODE == cellstub ]]; then
  OUT=$(mktemp -d)
  PY=${STUB_PY:-python3}
  STATUS=$OUT/STATUS.log; PROBES=$OUT/probes.tsv; SLOG=$OUT/fake.log; LOGBASE=0
  TMP_SERVE=$OUT/serve.sh; TMP_LAUNCH=$OUT/launch.sh
  DROPIN=$OUT/dropin; DROPIN_FILE=$DROPIN/0011-looped.conf
  SERVE=$OUT/serve-real.sh; LAUNCH=$OUT/launch-real.sh
  cat > "$SERVE" <<'EOF'
set -euo pipefail
export VLLM_PP_LAYER_PARTITION=13,12,12,11
SPEC_CONFIG='{"method":"mtp","num_speculative_tokens":4}'
exec vllm serve "${MODEL:-x}" \
    --max-model-len 1000000 \
    --hf-overrides '{"text_config":{"max_position_embeddings":1000000}}' \
    --speculative-config "${SPEC_CONFIG}" \
    "$@"
EOF
  echo 'exec bash "$HOME/x.sh" --max-num-batched-tokens 9728 --language-model-only' > "$LAUNCH"
  mkdir -p "$OUT"
  cp -a "$SERVE" "$OUT/serve-4x-1m.sh.orig"
  serve_backup > /dev/null
  serve_copy > /dev/null && echo "OK: serve copy patched" || echo "BUG: serve copy failed"
  ls "$OUT/reuse.flag" > /dev/null 2>&1 && echo "BUG: reuse flag on a first pass" || echo "OK: no reuse flag on the first pass"
  : > "$OUT/reuse.flag"
  RETRY=1
  grep -qE "^export VLLM_PP_LAYER_PARTITION=8,8,16,16$" "$TMP_SERVE" && echo "OK: split rewritten" || echo "BUG: split not rewritten"
  "$PY" -c 'import json,re,sys
t = open(sys.argv[1]).read()
m = re.search(r"--hf-overrides .(.+?). .", t, re.S)
d = json.loads(m.group(1))
sys.exit(0 if d.get("architectures") == ["LoopedQwen4ExpForCausalLM"] and "text_config" in d else 1)' "$TMP_SERVE" && echo "OK: arch override written into the same --hf-overrides dict" || echo "BUG: arch override missing"
  grep -q "method\":\"mtp" "$TMP_SERVE" && echo "OK: mtp spec present" || echo "BUG: mtp spec missing"
  grep -q '^MAXLEN=' "$TMP_SERVE" && echo "OK: maxlen var present" || echo "BUG: maxlen var missing"
  cmp -s "$SERVE" "$OUT/serve-4x-1m.sh.orig" && echo "OK: the real serve script is untouched" || echo "BUG: the real serve script changed"
  launcher_copy > /dev/null && echo "OK: launcher copy" || echo "BUG: launcher copy failed"
  cat > "$OUT/good.txt" <<EOF
served_arch=LoopedQwen4ExpForCausalLM
drafter_arch=LoopedQwen4ExpMTP
model_path=model='$LOOPED_MODEL'
env_VLLM_PP_LAYER_PARTITION=VLLM_PP_LAYER_PARTITION=$PP_SPLIT
env_VLLM_LOOPED_CKPT=VLLM_LOOPED_CKPT=$ADAPTER
env_VLLM_LOOPED_NUM_PASSES=VLLM_LOOPED_NUM_PASSES=$LOOP_PASSES
env_VLLM_QWEN4EXP_LOOP_FOLD=VLLM_QWEN4EXP_LOOP_FOLD=preload
loop_line=The looped target folds the adapter from /x
adapter_line=The looped adapter holds 863 tensor(s), all loaded
load_line=... 300 of them landed in the loop pass copies
language_model_only=language_model_only=True
group_sizes=kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)
pool_tokens=3,298,507
speculative_config=SpeculativeConfig(method='mtp'
error_lines=0
traceback_lines=0
health_http=200
EOF
  gate_loop "$OUT/good.txt" > /dev/null && echo "OK: a full loop boot passes every gate" || echo "BUG: a good boot was rejected"
  for pair in 'served_arch|served_arch=Qwen4ExpForConditionalGeneration|the stock arch' \
              'loop_line|loop_line=absent|a missing loop plan' \
              'env_VLLM_LOOPED_CKPT|env_VLLM_LOOPED_CKPT=ABSENT|a missing adapter env' \
              "model_path|model_path=model='$SERVED_MODEL'|the served path (a write hazard)" \
              'language_model_only|language_model_only=language_model_only=False|text-only off'; do
    key=${pair%%|*}; rest=${pair#*|}; line=${rest%%|*}; what=${rest#*|}
    sed "s|^$key=.*|$line|" "$OUT/good.txt" > "$OUT/bad.txt"
    gate_loop "$OUT/bad.txt" > /dev/null && echo "BUG: $what passed" || echo "OK: $what fails"
  done
  for case in 'Traceback (most recent call last):\nValueError: The loop span [16, 32) must sit on one pipeline stage|pp split' \
              'KeyError: weight model.layers.16.mlp.experts.0.w1 not found|weight mapping' \
              'RuntimeError: CUDA out of memory|memory' \
              'FileNotFoundError: ckpt_final.safetensors|fold'; do
    text=${case%%|*}; want=${case#*|}
    printf "$text\n" > "$SLOG"
    LOGBASE=0
    classify_failure "$OUT/f.txt" "$OUT/w.txt" > /dev/null
    grep -q "class=$want" "$STATUS" && echo "OK: classifier reads '$want'" || echo "BUG: classifier missed '$want'"
  done
  rm -rf "$OUT"; exit 0
fi

if [[ $MODE == selftest ]]; then
  selftest_dir=$OUT
  st SELFTEST 0 "unit=$(systemctl --user is-active qwen38-fn.service) health=$(health) head=$(git -C "$V/vllm" rev-parse HEAD 2>/dev/null)"
  adapter_check
  ensure_ref
  printf 'served_config_arch=%s\n' "$(grep -m1 -oE '"architectures": \["[A-Za-z0-9_]+"\]' "$SERVED_MODEL/config.json")"
  printf 'served_config_mtime=%s size=%s\n' "$(stat -c%y "$SERVED_MODEL/config.json")" "$(stat -c%s "$SERVED_MODEL/config.json")"
  printf 'shards=%s looped_dir=%s\n' "$(ls "$SERVED_MODEL"/*.safetensors | wc -l)" "$([[ -d $LOOPED_MODEL ]] && echo present || echo absent)"
  printf 'tmp_serve=%s tmp_launch=%s dropin=%s hook=%s\n' \
    "$([[ -e $TMP_SERVE ]] && echo present || echo absent)" \
    "$([[ -e $TMP_LAUNCH ]] && echo present || echo absent)" \
    "$([[ -e $DROPIN_FILE ]] && echo PRESENT || echo absent)" \
    "$([[ -e $IMPORT_HOOK_DIR ]] && echo PRESENT || echo absent)"
  printf 'serve_sha256=%s last_good=%s\n' "$(sha256sum "$SERVE" | cut -c1-16)" "$(cut -d' ' -f1 "$V/state/last_good")"
  printf 'gpu_free=%s\n' "$(nvidia-smi --query-gpu=index,memory.free --format=csv,noheader | tr '\n' ' ')"
  ls -d "$selftest_dir" > /dev/null
  idle_gate selftest 30
  exit 0
fi

# ---------------------------------------------------------------- main

trap on_exit EXIT
trap 'exit 143' INT TERM

LOGBASE=$(wc -l < "$SLOG")
st START 0 "host=$(hostname) split=$PP_SPLIT ctx=$CTX ref=$LOOP_REF/$LOOP_SHA logmark=$LOGBASE"
printf 'label\tkind\tmax_tokens\tsha16\tanswer\n' > "$PROBES"

st PHASE 0 "G0: preflight"
HC=$(health)
HEAD_SHA=$(git -C "$V/vllm" rev-parse HEAD)
HEAD_TREE=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')
st PREFLIGHT 0 "unit=$(systemctl --user is-active qwen38-fn.service) health=$HC head=$HEAD_SHA tree=$HEAD_TREE last_good=$(cut -d' ' -f1 "$V/state/last_good") served_config_mtime=$(stat -c%y "$SERVED_MODEL/config.json" | head -c 19)"
if [[ $HC != 200 ]]; then
  st PREFLIGHT-ABORT 1 "production health is $HC before anything ran: no service change attempted"
  RESTORED=1
  prod_report
  exit 1
fi
if [[ $HEAD_SHA != "$PROD_SHA" || $HEAD_TREE != "$PROD_TREE" ]]; then
  st PREFLIGHT-ABORT 1 "head/tree are not shipped: head=$HEAD_SHA tree=$HEAD_TREE"
  RESTORED=1
  prod_report
  exit 1
fi
last_good_save
adapter_check || { st ABORT 1 "adapter missing or altered"; RESTORED=1; prod_report; exit 1; }
ensure_ref || { st ABORT 1 "the branch tip is not on the box"; RESTORED=1; prod_report; exit 1; }
serve_backup || { st ABORT 1 "the served script changed under the snapshot"; RESTORED=1; prod_report; exit 1; }
# sicko:keep --retry after a failed boot: the session allows one targeted fix,
# sicko:keep and the setup work is already on disk and verified. A retry reuses
# sicko:keep the looped model dir, the snapshot, and the adapter hash.
RETRY=0
[[ ${1:-} == --retry ]] && RETRY=1
if (( RETRY == 1 )); then
  for pre in "$LOOPED_MODEL/config.json" "$OUT/serve-4x-1m.sh.orig" "$OUT/last_good.prod"; do
    [[ -e $pre ]] || { st RETRY-ABORT 1 "no $pre: run the first pass"; exit 2; }
  done
  grep -q "$LOOP_ARCH" "$LOOPED_MODEL/config.json" || { st RETRY-ABORT 1 "the looped config lacks $LOOP_ARCH"; exit 2; }
  st RETRY 0 "reusing the looped model dir, the serve snapshot and the last_good snapshot from the first pass"
  ADAPTER_SKIP_SHA=1
fi
idle_gate G0-PRE || st GATE-WARN 1 "endpoint was not idle at preflight: noted, not fatal"
model_copy || { st ABORT 1 "the looped model directory could not be built"; RESTORED=1; prod_report; exit 1; }
st G0-DONE 0 "$(fmt $(snap))"

st PHASE 0 "G1: the looped boot, PP $PP_SPLIT, $LOOP_PASSES passes"
# sicko:keep The CPU probe reads the branch code, so it runs after the checkout.
# sicko:keep The drop-in is written first: packages are on disk at this point
# sicko:keep and only files are left, so every failure below has a cheap trap.
serve_copy || { st ABORT 1 "serve copy failed"; RESTORED=1; prod_report; exit 1; }
launcher_copy || { st ABORT 1 "launcher copy failed"; RESTORED=1; prod_report; exit 1; }
rm -f "$OUT/reuse.flag"
dropin_on || { st ABORT 1 "the drop-in is incomplete: the tree was not touched"; RESTORED=1; prod_report; exit 1; }
HEAD_NOW=$(git -C "$V/vllm" rev-parse HEAD)
if [[ $HEAD_NOW == "$LOOP_SHA" ]]; then
  st DEPLOY-CHECKOUT 0 "already at $LOOP_SHA"
else
  DEPLOYING=1
  git -C "$V/vllm" checkout -q -B ops-deploy "$LOOP_SHA" >> "$OUT/deploy-G1.log" 2>&1
  CO_RC=$?
  st DEPLOY-CHECKOUT $CO_RC "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}') want=$LOOP_SHA/$LOOP_TREE"
  (( CO_RC == 0 )) || { st ABORT-CHECKOUT 1 "the checkout of $LOOP_SHA failed: the unit still runs the shipped boot, the trap removes the drop-in"; exit 1; }
fi
import_hook_on
cpu_probe
if (( $? != 0 )); then
  st ABORT-CPU 1 "the CPU probe failed on the branch tip before any restart: nothing was started, production is untouched. See $OUT/cpu-probe.log"
  exit 1
fi
LOGBASE=$(wc -l < "$SLOG")
start_and_wait G1 "$BOOT_CAP"
boot_faces "$OUT/faces-G1.txt" loop
DEPLOYING=0
if ! gate_loop "$OUT/faces-G1.txt"; then
  classify_failure "$OUT/faces-G1.txt"
  if (( RETRY == 0 )); then
    : > "$OUT/reuse.flag"
    st ABORT-BOOT 1 "the looped boot failed a gate: faces=$OUT/faces-G1.txt. No blind retry: the exit trap restores shipped, then one targeted fix may follow"
  else
    st ABORT-BOOT 1 "the looped boot failed a gate on the retry: faces=$OUT/faces-G1.txt. No further attempt; the exit trap restores shipped"
  fi
  exit 1
fi
st G1-DONE 0 "$(face "$OUT/faces-G1.txt" loop_line | head -c 240)"

st PHASE 0 "G2: three probes, $PROBE_TOKENS tokens each"
probe P1 completions "$PROBE_TOKENS" 'The capital of France is' || st PROBE-RC 1 "P1 failed: see $OUT/probe-P1.json"
probe P2 completions "$PROBE_TOKENS" 'Count from one to twenty in English, one word per number:' || st PROBE-RC 1 "P2 failed: see $OUT/probe-P2.json"
probe P3 chat "$PROBE_TOKENS" 'Reply with one short sentence about the sea.' || st PROBE-RC 1 "P3 failed: see $OUT/probe-P3.json"
st PROBE-ANSWERS 0 "P1=$(head -c 200 "$OUT/probe-P1.txt" 2>/dev/null) | P2=$(head -c 200 "$OUT/probe-P2.txt" 2>/dev/null) | P3=$(head -c 200 "$OUT/probe-P3.txt" 2>/dev/null)"
idle_gate G2-POST 90 || st GATE-WARN 1 "endpoint not idle after the probes"

st PHASE 0 "G3: restore shipped and verify"
restore
st RESTORE-DONE 0 "restored=$RESTORED"
prod_report
st DONE 0 "loop boot of $LOOP_SHA finished; $LOOPED_MODEL stays, every service file is back"
exit 0
