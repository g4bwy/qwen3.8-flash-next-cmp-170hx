#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# sicko:keep Loopcamp 0009: why did the 0010 looped boot serve stock code?
# sicko:keep No deploy and no model load: each check is a unit start that runs
# sicko:keep until `vllm serve` argv is readable, then a stop. The exit trap
# sicko:keep restores the launcher and the drop-in. StartLimitBurst=0 is set
# sicko:keep on the unit so four starts in a row are not refused.
# sicko:keep Run:
# sicko:keep   ssh-detached-run --target vllm@10.0.3.245 \\
# sicko:keep     --log /home/vllm/stacks/qwen38-fn/logs/0009-loopcamp/driver.log \\
# sicko:keep     --timeout 2400 -- \\
# sicko:keep     'bash /home/vllm/stacks/qwen38-fn/benchmark-run/0009-loopcamp-diagnose.sh'
# sicko:keep

set -uo pipefail
PATH=/usr/local/bin:/usr/bin:/bin:$PATH

V=/home/vllm/stacks/qwen38-fn
PY=$V/vllm/.venv/bin/python
LAUNCH=$V/bin/run-server.sh
DROPIN=/home/vllm/.config/systemd/user/qwen38-fn.service.d
CONF=$DROPIN/0010-loopfix.conf
OUT=$V/logs/0009-loopcamp
PROBE=$OUT/probe-environ.sh
STATUS=$OUT/STATUS.log

PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f
ADAPTER=/home/vllm/models/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors
PP_SPLIT=16,16,8,8
LOOP_PASSES=4
LOOP_VARS=(VLLM_LOOPED_CKPT VLLM_LOOPED_NUM_PASSES VLLM_QWEN4EXP_LOOP_FOLD
           VLLM_QWEN4EXP_PP_INT8_HOP SPEC VLLM_PP_LAYER_PARTITION)
ARGS_CAP=150

mkdir -p "$OUT"
T0=$(date +%s)
now() { date -u +%FT%TZ; }
st() { printf 'STATUS|%s|%s|ts=%s el=%ss %s\n' "$1" "$2" "$(now)" \
         "$(( $(date +%s) - T0 ))" "$3" | tee -a "$STATUS"; }

mainpid() { systemctl --user show --value -p MainPID qwen38-fn.service; }
leftover() { pgrep -f 'vllm serve|VLLM::EngineCore' 2>/dev/null | wc -l; }

# sicko:keep /proc/<pid>/environ is NUL separated and frozen at exec.
proc_env() {
  local pid=$1
  [[ -n $pid && -r /proc/$pid/environ ]] || return 1
  tr '\0' '\n' < "/proc/$pid/environ"
}

env_wait() {
  local var=$1 cap=${2:-90} t0
  t0=$(date +%s)
  while (( $(date +%s) - t0 < cap )); do
    proc_env "$(mainpid)" 2>/dev/null | grep -q "^${var}=" && return 0
    sleep 1
  done
  return 1
}

serve_pid() {
  local t0 p
  t0=$(date +%s)
  while (( $(date +%s) - t0 < ARGS_CAP )); do
    p=$(pgrep -af 'serve.*--port 8000' | grep -v pgrep | head -1 | cut -d' ' -f1)
    [[ -n $p ]] && { echo "$p"; return 0; }
    sleep 2
  done
  return 1
}

argv_of() { tr '\0' ' ' < "/proc/$1/cmdline" 2>/dev/null; }

loop_env_block() {
  cat <<CONF
# 0010 loopfix boot: the looped target on pp 4, written by the 0009 probe.
Environment=VLLM_PP_LAYER_PARTITION=$PP_SPLIT
Environment=VLLM_LOOPED_CKPT=$ADAPTER
Environment=VLLM_LOOPED_NUM_PASSES=$LOOP_PASSES
Environment=VLLM_QWEN4EXP_LOOP_FOLD=preload
Environment=VLLM_QWEN4EXP_PP_INT8_HOP=0
Environment=SPEC=mtp
CONF
}

BOOT_OK=0
on_exit() {
  local rc=$? pid
  if (( BOOT_OK == 0 )); then
    st TRAP 1 "exited before the first start; launcher and drop-in untouched"
    return
  fi
  systemctl --user stop qwen38-fn.service
  sleep 5
  st TRAP-STOP 0 "leftovers=$(leftover) unit=$(systemctl --user is-active qwen38-fn.service) health=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health)"
  rm -f "$CONF"
  if [[ -f $OUT/dropin-before.conf ]]; then cp -a "$OUT/dropin-before.conf" "$CONF"; fi
  cp -a "$OUT/run-server.sh.orig" "$LAUNCH"
  systemctl --user daemon-reload
  cmp -s "$OUT/run-server.sh.orig" "$LAUNCH" \
    && st TRAP-RESTORE 0 "launcher restored $OUT/run-server.sh.orig dropin=[$(ls "$DROPIN" 2>/dev/null | tr '\n' ' ')]" \
    || st TRAP-RESTORE 1 "launcher differs from the backup"
  st DONE $rc "see $STATUS"
}
trap on_exit EXIT
trap 'exit 143' INT TERM

st START 0 "host=$(hostname) head=$(git -C "$V/vllm" rev-parse HEAD) pid=$(mainpid) health=$(curl -s -m 5 -o /dev/null -w '%{http_code}' http://127.0.0.1:8000/health)"
[[ $(git -C "$V/vllm" rev-parse HEAD) == "$PROD_SHA" ]] \
  || { st ABORT 1 "the tree is not shipped $PROD_SHA"; exit 1; }
[[ -x $LAUNCH ]] || { st ABORT 1 "launcher missing"; exit 1; }
cp -a "$LAUNCH" "$OUT/run-server.sh.orig"
mkdir -p "$DROPIN"
[[ -f $CONF ]] && cp -a "$CONF" "$OUT/dropin-before.conf"
st PRE 0 "launcher=$OUT/run-server.sh.orig sha256=$(sha256sum "$LAUNCH" | cut -c1-16) dropin_before=[$(ls "$DROPIN" 2>/dev/null | tr '\n' ' ')]"

st PHASE 0 "A: drop-in via a launcher that writes its own env to /tmp/a-env.txt"
loop_env_block > "$CONF"
systemctl --user daemon-reload
PID_A=$(mainpid)
st A-RELOAD 0 "conf=$CONF env_show=[$(systemctl --user show --value -p Environment qwen38-fn.service)] running MainPID=$PID_A has $(proc_env "$PID_A" | grep -cE '^(VLLM_LOOPED_|VLLM_QWEN4EXP_LOOP_FOLD=|VLLM_QWEN4EXP_PP_INT8_HOP=|SPEC=|VLLM_PP_LAYER_PARTITION=)') of six: a drop-in never reaches a running process"
cat > "$LAUNCH" <<'SH'
#!/usr/bin/env bash
env > /tmp/a-env.txt
exec bash /home/vllm/stacks/qwen38-fn/logs/0009-loopcamp/run-server.real.sh "$@"
SH
chmod +x "$LAUNCH"
st A-HOOK 0 "launcher=$(sha256sum "$LAUNCH" | cut -c1-16)"
systemctl --user set-property qwen38-fn.service StartLimitBurst=0
BOOT_OK=1
systemctl --user restart qwen38-fn.service
for var in "${LOOP_VARS[@]}"; do
  if env_wait "$var" 60; then
    st A-VAR-$var 0 "mainpid=$(mainpid) $(proc_env "$(mainpid)" | grep -m1 "^${var}=")"
  else
    st A-VAR-$var 1 "ABSENT from /proc/$(mainpid)/environ after 60s"
  fi
done
st A-ENVF 0 "a-env.txt lines=$(wc -l < /tmp/a-env.txt 2>/dev/null) loop=$(grep -cE '^VLLM_LOOPED_' /tmp/a-env.txt 2>/dev/null) spec=$(grep -m1 '^SPEC=' /tmp/a-env.txt) part=$(grep -m1 '^VLLM_PP_LAYER_PARTITION=' /tmp/a-env.txt) hop=$(grep -m1 '^VLLM_QWEN4EXP_PP_INT8_HOP=' /tmp/a-env.txt)"
cp -a "$OUT/run-server.sh.orig" "$LAUNCH"
st A-DONE 0 "launcher restored; leftovers=$(leftover)"

st PHASE 0 "B: registry resolution of the looped names, no weights, no GPU"
mkdir -p "$OUT/probecfg"
cp -a /opt/ai/models/Qwen/Qwen3.8-Flash-Next-FP8/config.json "$OUT/probecfg/config.json"
( cd "$V/vllm" && CUDA_VISIBLE_DEVICES= "$PY" - "$OUT/probecfg/config.json" <<'PY'
import json, sys
path = sys.argv[1]
data = json.load(open(path))
for arch in ("LoopedQwen4ExpForCausalLM",):
    data["architectures"] = [arch]
    if isinstance(data.get("text_config"), dict):
        data["text_config"]["architectures"] = [arch]
json.dump(data, open(path, "w"))
print("architectures", data["architectures"])
PY
) > "$OUT/probecfg/status.txt" 2>&1
( cd "$V/vllm" && CUDA_VISIBLE_DEVICES= "$PY" - "$OUT/probecfg/config.json" <<'PY'
import sys, traceback
from vllm.config import ModelConfig
from vllm.model_executor.models.registry import ModelRegistry
from vllm.model_executor.models.config import MODELS_CONFIG_MAP
out = {}
try:
    inst = ModelRegistry.models.get("LoopedQwen4ExpForCausalLM")
    out["registered_at_import"] = type(inst).__name__ if inst else None
    cfg = ModelConfig(model=sys.argv[1], max_model_len=4096, skip_tokenizer_init=True)
    out["modelconfig_arch"] = cfg.architecture
    cls, info = ModelRegistry.resolve_model_cls([cfg.architecture], cfg)
    out["resolved"] = f"{cls.__module__}:{cls.__qualname__}"
    out["config_hook"] = getattr(MODELS_CONFIG_MAP.get(cfg.architecture), "__name__", None)
    out["is_multimodal"] = ModelRegistry.is_multimodal_model([cfg.architecture], cfg)
    out["pp_supported"] = ModelRegistry.is_pp_supported_model([cfg.architecture], cfg)
except Exception:
    out["error"] = traceback.format_exc().strip().splitlines()[-1]
print(repr(out))
PY
) > "$OUT/resolve-looped.log" 2>&1
st B-RESOLVE 0 "log=$OUT/resolve-looped.log $(tail -1 "$OUT/resolve-looped.log" | head -c 600)"

st PHASE 0 "C2: engine boot, what lands in /proc/<MainPID>/environ"
st C2-NOTE 0 "the drop-in was removed by the A phase's launcher path, so this boot is shipped config: it shows which vars the launcher forces"
systemctl --user restart qwen38-fn.service
for var in "${LOOP_VARS[@]}"; do
  if env_wait "$var" 45; then
    st C2-VAR-$var 0 "mainpid=$(mainpid) $(proc_env "$(mainpid)" | grep -m1 "^${var}=")"
  else
    st C2-VAR-$var 1 "ABSENT from /proc/$(mainpid)/environ after 45s"
  fi
done
if SVC=$(serve_pid); then
  argv_of "$SVC" > "$OUT/serve-argv-C2.txt"
  st C2-ARGV 0 "serve_pid=$SVC spec=$(grep -oE -- '--speculative-config \{[^}]*\}' "$OUT/serve-argv-C2.txt" | head -c 200)"
else
  st C2-ARGV 1 "no serve argv within ${ARGS_CAP}s"
fi
systemctl --user stop qwen38-fn.service
sleep 5
st C2-STOP 0 "leftovers=$(leftover) unit=$(systemctl --user is-active qwen38-fn.service)"

st LEDGER 0 "model_files=$(ls /opt/ai/models/Qwen/Qwen3.8-Flash-Next-FP8 | wc -l) names16=$(ls /opt/ai/models/Qwen/Qwen3.8-Flash-Next-FP8 | sort | sha256sum | cut -c1-16) ckpt20=$(sha256sum "$ADAPTER" | cut -c1-20) ckpt16=$(sha256sum "$ADAPTER" | cut -c1-16)"
st TAIL 0 "current.log lines=$(wc -l < "$V/logs/current.log")"
exit 0
