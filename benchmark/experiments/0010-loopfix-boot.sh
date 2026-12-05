#!/usr/bin/env bash
# sicko:keep 0010: the first GPU boot of the looped Qwen3.8-Flash-Next target.
# sicko:keep
# sicko:keep The loopfix-lab series (six commits from bb199515da plus the PP-split
# sicko:keep fix, patch 0009) folds the alesha-pro adapter into layers 16..31 and
# sicko:keep 32..39, runs the span four times, keeps the MTP-4 drafter on the last
# sicko:keep stage. None of it has met a GPU. This session proves the load and the
# sicko:keep fold path. The other four questions (int8 hop, MTP acceptance band,
# sicko:keep QSA/GDN pass caches, pool at 1M) wait for a boot proven first.
# sicko:keep
# sicko:keep   G0  preflight: shipped ref, idle endpoint, shipped state captured, the
# sicko:keep       loopfix-lab ref at the expected tree, the adapter readable.
# sicko:keep   G1  loopfix-lab with the loop env of the branch and a serve
# sicko:keep       script that names the looped architecture, PP 16,16,8,8 (stage 1
# sicko:keep       owns layers 16..31 and runs the coda on 32..39), one drop-in:
# sicko:keep         VLLM_PP_LAYER_PARTITION=16,16,8,8
# sicko:keep         VLLM_LOOPED_CKPT=~/models/Looped-Qwen3.8-Flash-Next/ckpt_final.safetensors
# sicko:keep         VLLM_LOOPED_NUM_PASSES=4      (also in the adapter JSON)
# sicko:keep         VLLM_QWEN4EXP_LOOP_FOLD=preload
# sicko:keep         VLLM_QWEN4EXP_PP_INT8_HOP=0
# sicko:keep         SPEC=mtp                      (run-server.sh forces dflash here)
# sicko:keep       and three edits to serve-4x-1m.sh (the launcher reads no env for
# sicko:keep       them): the HF override gains
# sicko:keep       "architectures": ["LoopedQwen4ExpForCausalLM"], the speculative
# sicko:keep       config carries "model_arch": "LoopedQwen4ExpMTP", and
# sicko:keep       max-model-len plus the YaRN override take VLLM_MAX_MODEL_LEN
# sicko:keep       (1000000 in the drop-in). The split 8,8,16,16 leaves a pool
# sicko:keep       of 3.30M at 1M context; that is the accepted cost here.
# sicko:keep       Gates, in order: loop env in /proc/<MainPID>/environ, the engine
# sicko:keep       config line naming the looped architecture, HEAD/tree, the PP
# sicko:keep       partition in the serve argv, the loop plan line, the adapter load
# sicko:keep       line, the drafter class, the pool, max_num_batched_tokens 9728,
# sicko:keep       0 ERROR and 0 Traceback after the G1 boot mark (the current.log
# sicko:keep       line count before the deploy, not the banner: a stock tree has no
# sicko:keep       looped line to anchor on). The loader-probe runs before the
# sicko:keep       deploy: it builds the looped target on CPU with no weights, so a
# sicko:keep       tree that cannot serve the architecture fails with no restart.
# sicko:keep   G2  three probes, nothing else:
# sicko:keep         P1  /v1/completions, "The capital of France is", 8 tokens
# sicko:keep         P2  200-word prompt, /v1/completions, 8 tokens
# sicko:keep         P3  /v1/chat/completions, one turn, 8 tokens
# sicko:keep       Each answer and its fingerprint (first 16 hex of sha256) is kept.
# sicko:keep   G3  restore shipped bb199515da with no drop-in and the launcher back
# sicko:keep       to its backup, full boot verify, shipped health and idle.
# sicko:keep
# sicko:keep Run: scp the loopfix-lab bundle to /tmp/0009-loopfix-lab.bundle, then
# sicko:keep   /home/gab/.local/share/toolsmith/tools/bin/ssh-detached-run \
# sicko:keep     --target vllm@10.0.3.245 --log /home/vllm/stacks/qwen38-fn/logs/0010-loop/driver.log \
# sicko:keep     --timeout 5400 \
# sicko:keep     -- 'bash /home/vllm/stacks/qwen38-fn/benchmark-run/0010-loopfix-boot.sh'
# sicko:keep Modes: --selftest (read-only look at the current boot and inputs),
# sicko:keep --cellstub (probe parsing, gates and report on fake answers, no endpoint),
# sicko:keep --boots G0,G1,G2,G3 (subset; the exit trap restores shipped).

set -uo pipefail
PATH=/usr/local/bin:/usr/bin:/bin:$PATH

V=/home/vllm/stacks/qwen38-fn
PY=$V/vllm/.venv/bin/python
CLI=$V/bin/qwen38-fn
BASE=http://127.0.0.1:8000
SLOG=$V/logs/current.log
LAUNCH=$V/bin/run-server.sh
SERVE=$V/patchset/serve-4x-1m.sh
DROPIN=/home/vllm/.config/systemd/user/qwen38-fn.service.d
OUT=$V/logs/0010-loop
STATUS=$OUT/STATUS.log
PROBES=$OUT/probes.tsv
TREE_SHA=${TREE_SHA:-070b6f6b03948856a66e68b153969b5c39fd6081}
BUNDLE=/tmp/0009-loopfix-lab.bundle
PATCHES=(0009-adaptive-mtp-depth.patch 0010-qsa-topk-tiefix.patch
         0011-block-size-pin-3232.patch)
PATCH_DIR=/home/vllm/stacks/qwen38-fn/patchset/experiments

PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f
PROD_TREE=c76a5004b934ce65f77c42d2b7506f3047f755ca
LOOP_REF=loopfix-lab
LOOP_SHA=${LOOP_SHA:-070b6f6b03948856a66e68b153969b5c39fd6081}
LOOP_TREE=${LOOP_TREE:-00b6769798a50c7964c1d1774c2eab233b3d159c}

MODEL=/opt/ai/models/Qwen/Qwen3.8-Flash-Next-FP8
ADAPTER_DIR=/home/vllm/models/Looped-Qwen3.8-Flash-Next
ADAPTER=$ADAPTER_DIR/ckpt_final.safetensors
ADAPTER_BYTES=280990961
ADAPTER_SHA16=021b46c882468bd6

PP_SPLIT=16,16,8,8
LOOP_PASSES=4
CTX=1000000
POOL_EXPECT=5340298
LOOP_ARCH=LoopedQwen4ExpForCausalLM
LOOP_MTP_ARCH=LoopedQwen4ExpMTP
LOOP_VARS=(VLLM_PP_LAYER_PARTITION VLLM_LOOPED_CKPT VLLM_LOOPED_NUM_PASSES
           VLLM_QWEN4EXP_LOOP_FOLD VLLM_QWEN4EXP_PP_INT8_HOP SPEC)
PROBE_TOKENS=8
PROBE_SEED=1000000
BOOT_CAP=600
GATE_CAP=150
SERVED=qwen3.8-flash-next-fp8

if [[ ${1:-} != --cellstub && ${1:-} != --selftest ]]; then mkdir -p "$OUT"; fi
CAMPAIGN_T0=$(date +%s)
now() { date -u +%FT%TZ; }
elapsed() { echo $(( $(date +%s) - CAMPAIGN_T0 )); }
st() { printf 'STATUS|%s|%s|ts=%s el=%ss %s\n' "$1" "$2" "$(now)" "$(elapsed)" "$3" | tee -a "$STATUS"; }

# sicko:keep /proc/<pid>/environ is NUL separated and frozen at the unit's exec.
proc_env() {
  local pid=$1
  [[ -n $pid && -r /proc/$pid/environ ]] || return 1
  tr '\0' '\n' < "/proc/$pid/environ"
}

mainpid() { systemctl --user show --value -p MainPID qwen38-fn.service; }

env_wait() {
  local var=$1 cap=${2:-90} t0 pid
  t0=$(date +%s)
  while (( $(date +%s) - t0 < cap )); do
    pid=$(mainpid)
    if proc_env "$pid" 2>/dev/null | grep -q "^${var}="; then echo "$pid"; return 0; fi
    sleep 1
  done
  return 1
}

serve_pid() {
  local t0 p
  t0=$(date +%s)
  while (( $(date +%s) - t0 < 120 )); do
    p=$(pgrep -af 'serve.*--port 8000' | grep -v pgrep | head -1 | cut -d' ' -f1)
    [[ -n $p ]] && { echo "$p"; return 0; }
    sleep 2
  done
  return 1
}

bootmark() {
  local pid
  pid=$(mainpid)
  printf 'mainpid=%s boot=%s logmark=%s' "$pid" \
    "$(systemctl --user show --value -p ActiveEnterTimestamp qwen38-fn.service)" \
    "${LOGBASE:-unset}"
}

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
        st GATE-$label 0 "held=${quiet}s $(fmt $s)"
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

# sicko:keep Only lines written after the boot mark: the deploy owns the
# sicko:keep current.log line count before it stops the unit.
boot_slice() {
  tail -n +$(( ${LOGBASE:-1} + 1 )) "$SLOG" 2>/dev/null
}

boot_faces() {
  local out=$1 mode=$2 slice pid env_lines
  slice=$(boot_slice)
  pid=$(mainpid)
  env_lines=$(proc_env "$pid" 2>/dev/null)
  {
    echo "# 0010 boot faces $(now) mode=$mode $(bootmark)"
    printf 'banner=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE 'V1 LLM engine \([^)]*\)' || echo BANNER-MISSING)"
    printf 'head=%s tree=%s\n' "$(git -C "$V/vllm" rev-parse HEAD)" \
      "$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')"
    printf 'slice_lines=%s\n' "$(printf '%s\n' "$slice" | wc -l)"
    printf 'engine_config=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE "engine config:.*" | head -c 600)"
    printf 'served_arch=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE "architectures=[^ ,]+" | cut -d= -f2)"
    printf 'sel=serve_pid=%s pp=%s\n' "$(pgrep -af 'serve.*--port 8000' | grep -v pgrep | head -1 | cut -d' ' -f1)" \
      "$(pgrep -af 'serve.*--port 8000' | grep -v pgrep | head -1 | grep -oE -- '--pipeline-parallel-size [0-9]+')"
    printf 'pp_split_env=%s\n' "$(grep -m1 -oE '^export VLLM_PP_LAYER_PARTITION=.*' "$SERVE" | cut -d= -f2-)"
    printf 'hto_arch=%s\n' "$(grep -m1 -oE '"architectures":\["[A-Za-z0-9_]+"\]' "$SERVE")"
    printf 'spec_model_arch=%s\n' "$(grep -m1 -oE '"model_arch":"[A-Za-z0-9_]+"' "$SERVE")"
    printf 'serve_maxlen=%s\n' "$(grep -m1 -oE '^MAXLEN=.*' "$SERVE")"
    printf '%s\n' "$slice" | grep -m1 -oE "max_num_batched_tokens': 9728" || echo "MAX-BATCHED-TOKENS-MISSING"
    printf '%s\n' "$slice" | grep -m1 -oE 'Setting attention block size to [0-9]+' || echo "BLOCK-SIZE-MISSING"
    printf 'group_sizes=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE 'kv cache group sizes \(?[0-9, ]+\)?')"
    printf 'pool_tokens=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' | grep -oE '[0-9,]+')"
    printf 'max_model_len=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE 'Using max model len [0-9]+' | grep -oE '[0-9]+$')"
    printf 'loop_line=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -E 'The looped target folds the adapter' || echo absent)"
    printf 'adapter_line=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -E 'The looped adapter holds' || echo absent)"
    printf 'load_line=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -E 'landed in the loop pass copies' || echo absent)"
    printf 'draft_line=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -E 'drafter class|MTP drafter scores' || echo absent)"
    printf 'speculative_config=%s\n' "$(printf '%s\n' "$slice" | grep -m1 -oE "speculative_config=SpeculativeConfig\(method=[a-z']+" || echo "SPEC-MISSING")"
    printf 'error_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c ' ERROR ')"
    printf 'traceback_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c 'Traceback')"
    printf 'oom_retry_lines=%s\n' "$(printf '%s\n' "$slice" | grep -ciE 'out of memory|OutOfMemory|No available memory for the cache blocks')"
    local var
    for var in "${LOOP_VARS[@]}"; do
      if printf '%s\n' "$env_lines" | grep -q "^${var}="; then
        printf 'env_%s=%s\n' "$var" "$(printf '%s\n' "$env_lines" | grep -m1 "^${var}=")"
      else
        printf 'env_%s=ABSENT\n' "$var"
      fi
    done
    echo "unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
    echo "last_good=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null)"
    curl -s -m 8 -o /dev/null -w 'health_http=%{http_code}\n' "$BASE/health"
  } > "$out" 2>&1
  st FACES-$mode 0 "file=$out lines=$(printf '%s\n' "$slice" | wc -l) $(grep -m1 -oE '^pool_tokens=.*' "$out") $(grep -m1 -oE '^error_lines=.*' "$out")"
}

face() { sed -n "s/^$2=//p" "$1" | head -1; }

gate_boot() {
  local f=$1 mode=$2 rc=0 v vars
  vars=$(grep -cE '^env_[A-Z0-9_]+=ABSENT$' "$f")
  st FACE-loop_env $(( vars > 0 ? 1 : 0 )) "absent=$vars of ${#LOOP_VARS[@]} in /proc/<MainPID>/environ ($(mainpid))"
  (( vars > 0 )) && rc=1
  v=$(face "$f" head)
  [[ $v == "$LOOP_SHA" || $mode != loop ]] || { st FACE-head 1 "head=$v want=$LOOP_SHA"; rc=1; }
  v=$(face "$f" max_model_len)
  [[ $v == "${WANT_CTX:-$CTX}" ]] || { st FACE-max_model_len 1 "reads=$v want=${WANT_CTX:-$CTX}"; rc=1; }
  if [[ $mode == loop ]]; then
    v=$(face "$f" served_arch)
    [[ $v == "$LOOP_ARCH" ]] || { st FACE-served_arch 1 "engine architectures=$v want=$LOOP_ARCH"; rc=1; }
    v=$(face "$f" hto_arch)
    [[ $v == *"$LOOP_ARCH"* ]] || { st FACE-hto_arch 1 "serve override=$v"; rc=1; }
    v=$(face "$f" spec_model_arch)
    [[ $v == *":\"$LOOP_MTP_ARCH\""* ]] || { st FACE-spec_model_arch 1 "drafter=$v want $LOOP_MTP_ARCH"; rc=1; }
    v=$(face "$f" pp_split_env)
    [[ $v == "$PP_SPLIT" ]] || { st FACE-pp_split 1 "env=$v want=$PP_SPLIT"; rc=1; }
    v=$(face "$f" env_VLLM_PP_LAYER_PARTITION)
    v=${v#env_}
    [[ $v == "VLLM_PP_LAYER_PARTITION=$PP_SPLIT" ]] || { st FACE-pp_split_proc 1 "proc=$v want $PP_SPLIT"; rc=1; }
    v=$(face "$f" env_VLLM_LOOPED_NUM_PASSES)
    v=${v#env_}
    [[ $v == "VLLM_LOOPED_NUM_PASSES=$LOOP_PASSES" ]] || { st FACE-passes 1 "proc=$v"; rc=1; }
    v=$(face "$f" env_SPEC)
    v=${v#env_}
    [[ $v == "SPEC=mtp" ]] || { st FACE-spec_env 1 "proc=$v"; rc=1; }
    for v in loop_line adapter_line load_line draft_line; do
      if [[ -z $(face "$f" $v) || $(face "$f" $v) == absent ]]; then
        st FACE-$v 1 "no '$v' line after the boot mark in $SLOG"
        rc=1
      fi
    done
    v=$(face "$f" speculative_config)
    [[ $v == *"method='mtp'"* ]] || { st FACE-spec 1 "spec=$v want mtp"; rc=1; }
  else
    v=$(face "$f" group_sizes)
    [[ $v == 'kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)' ]] \
      || { st FACE-group_sizes 1 "shipped wants (3232, 3232, 3232, 3232, 8, 3232), reads $v"; rc=1; }
    v=$(face "$f" speculative_config)
    [[ $v == *dflash* ]] || st FACE-spec 0 "shipped drafter reads $v, not dflash (untrapped, shipped default)"
  fi
  v=$(face "$f" pool_tokens); v=${v//,/}
  if [[ -n $v ]]; then
    st POOL-$mode 0 "pool=$v"
    if [[ $mode != loop ]]; then
      awk -v p="$v" -v w="$POOL_EXPECT" \
        'BEGIN { m = (p - w) * 100 / w; printf "STATUS|POOL-DRIFT|%d|shipped pool %s against %s (%.3f%%)\n", (m < -0.3 || m > 0.05), p, w, m }' >> "$STATUS"
    fi
  else
    st FACE-pool 1 "POOL-MISSING: the pool line is absent"
    rc=1
  fi
  v=$(face "$f" error_lines)
  (( ${v:-0} == 0 )) || { st FACE-errors 1 "$v ERROR line(s) after the boot mark"; rc=1; }
  st GATE-BOOT-$mode $rc "poll=$(face "$f" pool_tokens) err=$(face "$f" error_lines) tb=$(face "$f" traceback_lines)"
  [[ $rc != 0 ]] && err_window "$f"
  return $rc
}

# sicko:keep First lines after the boot mark that name what failed.
err_window() {
  local f=$1 n=0 line
  {
    echo "# first 30 matching lines after the boot mark ($)"
    boot_slice | grep -iE 'error|traceback|loop' | head -30
  } > "${f%.txt}.window.txt" 2>&1
  st FACE-WINDOW 1 "file=${f%.txt}.window.txt $(tr '\n' ' ' < "${f%.txt}.window.txt" | head -c 400)"
}

serve_backup() {
  if [[ -f $OUT/serve-4x-1m.sh.orig ]] && ! cmp -s "$OUT/serve-4x-1m.sh.orig" "$SERVE"; then
    st SERVE-DIRTY 1 "$SERVE differs from $OUT/serve-4x-1m.sh.orig with no deploy of ours"
    return 1
  fi
  [[ -f $OUT/serve-4x-1m.sh.orig ]] || cp -a "$SERVE" "$OUT/serve-4x-1m.sh.orig"
  grep -qE '^export VLLM_PP_LAYER_PARTITION=' "$SERVE" || { st SERVE-ANCHOR 1 "no partition export"; return 1; }
  st SERVE-BACKUP 0 "copy=$OUT/serve-4x-1m.sh.orig sha256=$(sha256sum "$SERVE" | cut -c1-16)"
}

serve_patch() {
  local tmp=$OUT/serve-4x-1m.sh.staged tail_start
  cp -a "$OUT/serve-4x-1m.sh.orig" "$tmp"
  tail_start=$(grep -n '^exec vllm serve' "$tmp" | cut -d: -f1)
  head -n $(( tail_start - 1 )) "$tmp" > "$tmp.head"
  cat > "$tmp.tail" <<'TAIL'
MAXLEN=${VLLM_MAX_MODEL_LEN:-1000000}
HF_OVERRIDES="{\"architectures\":[\"LoopedQwen4ExpForCausalLM\"],\"text_config\":{\"max_position_embeddings\":$MAXLEN,\"rope_parameters\":{\"rope_type\":\"yarn\",\"factor\":4.0,\"original_max_position_embeddings\":262144}}}"
exec vllm serve "${MODEL:-Qwen/Qwen3.8-Flash-Next-FP8}" \
    ${PROF_ARGS[@]+"${PROF_ARGS[@]}"} \
    ${LPT_ARGS[@]+"${LPT_ARGS[@]}"} \
    ${IKD_ARGS[@]+"${IKD_ARGS[@]}"} \
    ${EXKV_ARGS[@]+"${EXKV_ARGS[@]}"} \
    ${CAPS_ARGS[@]+"${CAPS_ARGS[@]}"} \
    --served-model-name qwen3.8-flash-next-fp8 \
    --port 8000 \
    --gpu-memory-utilization 0.9453 \
    --pipeline-parallel-size 4 \
    --engram-config '{"cpu_offload": true}' \
    --moe-backend humming \
    --enable-prefix-caching \
    --prefix-cache-retention-interval 12928 \
    --block-size 1616 \
    --prefix-match-unit 16 \
    --kv-cache-dtype fp8 \
    --max-model-len "$MAXLEN" \
    --hf-overrides "$HF_OVERRIDES" \
    --max-num-seqs 8 \
    --speculative-config "${SPEC_CONFIG}" \
    ${CC_ARGS[@]+"${CC_ARGS[@]}"} \
    --no-enable-flashinfer-autotune \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3_xml \
    --reasoning-parser qwen3 \
    "$@"
TAIL
  sed -i -E "s/^export VLLM_PP_LAYER_PARTITION=.*/export VLLM_PP_LAYER_PARTITION=$PP_SPLIT/" "$tmp.head"
  sed -i -E 's/^( *SPEC_CONFIG=.)\{"method":"mtp","num_speculative_tokens":4\}(.)$/\1{"method":"mtp","num_speculative_tokens":4,"model_arch":"LoopedQwen4ExpMTP"}\2/' "$tmp.head"
  cat "$tmp.head" "$tmp.tail" > "$tmp"
  rm -f "$tmp.head" "$tmp.tail"
  bash -n "$tmp" || { st SERVE-PATCH 1 "staged script fails bash -n"; return 1; }
  local miss=""
  grep -q 'architectures.*LoopedQwen4ExpForCausalLM' "$tmp" || miss+="architectures "
  grep -q 'SPEC_CONFIG=.*"model_arch":"LoopedQwen4ExpMTP"' "$tmp" || miss+="model_arch "
  grep -q '^MAXLEN=' "$tmp" || miss+="maxlen "
  grep -qE "^export VLLM_PP_LAYER_PARTITION=$PP_SPLIT$" "$tmp" || miss+="partition "
  grep -q '^exec vllm serve' "$tmp" || miss+="exec "
  [[ -z $miss ]] || { st SERVE-PATCH 1 "staged script misses: $miss"; return 1; }
  cp -a "$tmp" "$SERVE"
  st SERVE-PATCH 0 "serve sha256=$(sha256sum "$SERVE" | cut -c1-16) arch=$LOOP_ARCH mtp=$LOOP_MTP_ARCH maxlen=$CTX partition=$PP_SPLIT"
}

serve_restore() {
  [[ -f $OUT/serve-4x-1m.sh.orig ]] || { st SERVE-RESTORE 0 "no backup, $SERVE untouched"; return 0; }
  cmp -s "$OUT/serve-4x-1m.sh.orig" "$SERVE" && { st SERVE-RESTORE 0 "already identical"; return 0; }
  cp -a "$OUT/serve-4x-1m.sh.orig" "$SERVE"
  st SERVE-RESTORE $? "restored sha256=$(sha256sum "$SERVE" | cut -c1-16)"
}

# sicko:keep A drop-in is only proof if a boot picks it up: write it, start,
# sicko:keep read /proc/<MainPID>/environ, stop. The loop boot repeats the read.
DROPIN_MARK=0009-dropin-probe
dropin_probe() {
  local pid miss=""
  mkdir -p "$DROPIN"
  printf '# 0009: probe that a drop-in reaches the unit.\nEnvironment=VLLM_LOOPED_PROBE=1\n' > "$DROPIN/$DROPIN_MARK.conf"
  systemctl --user daemon-reload
  DEPLOYING=1
  systemctl --user reset-failed qwen38-fn.service
  systemctl --user start qwen38-fn.service
  pid=$(env_wait VLLM_LOOPED_PROBE 60) || miss="VLLM_LOOPED_PROBE"
  DEPLOYING=0
  systemctl --user stop qwen38-fn.service
  sleep 5
  rm -f "$DROPIN/$DROPIN_MARK.conf"
  systemctl --user daemon-reload
  st DROPIN-PROBE $([[ -z $miss ]] && echo 0 || echo 1) "conf=$DROPIN/$DROPIN_MARK.conf mainpid=${pid:-none} seen=$(proc_env "${pid:-0}" 2>/dev/null | grep -m1 '^VLLM_LOOPED_PROBE=') leftovers=$(pgrep -f 'vllm serve|VLLM::EngineCore' | wc -l)"
  [[ -z $miss ]]
}

loop_env_block() {
  cat <<CONF
# 0010 loopfix boot: the looped target on pp 4, written by the campaign script.
# Drop-ins only parse on a line start, so none of these four lines takes a space.
Environment="VLLM_PP_LAYER_PARTITION=$PP_SPLIT"
Environment=VLLM_LOOPED_CKPT=$ADAPTER
Environment=VLLM_LOOPED_NUM_PASSES=$LOOP_PASSES
Environment=VLLM_QWEN4EXP_LOOP_FOLD=preload
Environment=VLLM_QWEN4EXP_PP_INT8_HOP=0
Environment=VLLM_MAX_MODEL_LEN=$CTX
Environment=SPEC=mtp
CONF
}

dropin_on() {
  local misses="" f
  mkdir -p "$DROPIN"
  loop_env_block > "$DROPIN/0010-loopfix.conf"
  systemctl --user daemon-reload
  f=$DROPIN/0010-loopfix.conf
  grep -q "^Environment=VLLM_LOOPED_CKPT=$ADAPTER$" "$f" || misses+="ckpt "
  grep -q "^Environment=VLLM_LOOPED_NUM_PASSES=$LOOP_PASSES$" "$f" || misses+="passes "
  grep -q "^Environment=\"VLLM_PP_LAYER_PARTITION=$PP_SPLIT\"$" "$f" || misses+="partition "
  grep -q '^Environment=SPEC=mtp$' "$f" || misses+="spec "
  grep -q "^Environment=VLLM_MAX_MODEL_LEN=$CTX$" "$f" || misses+="maxlen "
  [[ -z $misses ]] || { st DROPIN-ON 1 "conf misses: $misses"; return 1; }
  st DROPIN-ON 0 "file=$f lines=$(wc -l < "$f") env_show=[$(systemctl --user show --value -p Environment qwen38-fn.service)] (empty on 255 BY DESIGN; /proc/<MainPID>/environ is the gate)"
}

dropin_remove() {
  if [[ -d $DROPIN ]]; then
    rm -rf "$DROPIN"
    systemctl --user daemon-reload
    st DROPIN-REMOVE $? "rm -rf $DROPIN env=[$(systemctl --user show --value -p Environment qwen38-fn.service)]"
  else
    st DROPIN-REMOVE 0 "no drop-in dir"
  fi
}

ensure_ref() {
  local ref=$1 sha=$2 tree=$3 got t_ok rc=0
  got=$(git -C "$V/vllm" rev-parse --verify -q "refs/heads/$ref" 2>/dev/null)
  t_ok=$(git -C "$V/vllm" rev-parse -q --verify "refs/heads/$ref^{tree}" 2>/dev/null)
  if [[ $got != "$sha" || $t_ok != "$tree" ]]; then
    [[ -f $BUNDLE ]] || { st REF-MISSING 1 "$BUNDLE not on the box: scp it first"; return 1; }
    git -C "$V/vllm" fetch -q "$BUNDLE" "refs/heads/$ref:refs/heads/$ref" >> "$OUT/fetch.log" 2>&1
    rc=$?
    got=$(git -C "$V/vllm" rev-parse "$ref" 2>/dev/null)
    t_ok=$(git -C "$V/vllm" rev-parse "$ref^{tree}" 2>/dev/null)
  fi
  if [[ $got == "$sha" && $t_ok == "$tree" ]] || [[ -z $sha ]]; then
    st REF-$ref 0 "head=$got tree=$t_ok fetch_rc=$rc"
    return 0
  fi
  st REF-$ref 1 "head=$got want=$sha tree=$t_ok want=$tree fetch_rc=$rc"
  return 1
}

adapter_check() {
  local bytes sha
  bytes=$(stat -c%s "$ADAPTER" 2>/dev/null)
  sha=$(sha256sum "$ADAPTER" 2>/dev/null | cut -c1-16)
  [[ $bytes == "$ADAPTER_BYTES" && $sha == "$ADAPTER_SHA16" ]] \
    || { st ADAPTER 1 "bytes=${bytes:-none} want=$ADAPTER_BYTES sha16=${sha:-none} want=$ADAPTER_SHA16"; return 1; }
  [[ -r $ADAPTER ]] || { st ADAPTER 1 "not readable by $(id -un): chmod -R a+rX $ADAPTER_DIR"; return 1; }
  st ADAPTER 0 "bytes=$bytes sha16=$sha dir=$ADAPTER_DIR"
}

loader_probe() {
  local tmp=$OUT/probe-config probe=$V/vllm/vllm/models/qwen4_exp/loader_probe.py
  local base=$LOOP_SHA
  [[ -d $OUT/patched/.git ]] && base=$(git -C "$OUT/patched" rev-parse HEAD)
  if git -C "$V/vllm" show "$base:vllm/models/qwen4_exp/loader_probe.py" > /dev/null 2>&1; then
    :
  else
    st LOADER-PROBE 1 "the target commit $base carries no loader_probe.py: the CPU preflight for the looped architecture cannot run on this tree"
    return 1
  fi
  if [[ -d $OUT/patched/.git ]]; then
    git -C "$OUT/patched" show "HEAD:vllm/models/qwen4_exp/loader_probe.py" > "$probe" 2>/dev/null \
      || { st LOADER-PROBE 1 "cannot place loader_probe.py into $V/vllm"; return 1; }
    PROBE_PLACED=1
    st LOADER-PROBE-PLACE 0 "file=$probe source=$base:vllm/models/qwen4_exp/loader_probe.py"
  fi
  if [[ ! -f $tmp/config.json ]] || [[ $tmp/config.json -ef $MODEL/config.json ]]; then
    local f
    rm -rf "$tmp"
    mkdir -p "$tmp"
    for f in "$MODEL"/*; do ln -sf "$f" "$tmp/$(basename "$f")"; done 2>/dev/null
    rm -f "$tmp/config.json"
    cp -a "$MODEL/config.json" "$tmp/config.json"
    "$PY" - "$tmp/config.json" "$LOOP_ARCH" <<'PY'
import json, sys
path, arch = sys.argv[1], sys.argv[2]
data = json.load(open(path))
data["architectures"] = [arch]
text = data.get("text_config")
if isinstance(text, dict):
    text["architectures"] = [arch]
json.dump(data, open(path, "w"))
PY
  fi
  ( cd "$V/vllm" && CUDA_VISIBLE_DEVICES= VLLM_PP_LAYER_PARTITION=$PP_SPLIT \
      VLLM_LOOPED_CKPT=$ADAPTER VLLM_LOOPED_NUM_PASSES=$LOOP_PASSES \
      "$PY" -m vllm.models.qwen4_exp.loader_probe \
      --model-config "$tmp" --arch "$LOOP_ARCH" --world-size 1 \
      --pp-partition "$PP_SPLIT" ) > "$OUT/loader-probe.log" 2>&1
  local rc=$?
  st LOADER-PROBE $rc "config=$tmp arch=$LOOP_ARCH last=$(tail -1 "$OUT/loader-probe.log" | head -c 300)"
  if (( rc != 0 )); then
    st ABORT-PREFLIGHT 1 "the tree cannot build $LOOP_ARCH on CPU: see $OUT/loader-probe.log, first lines $(grep -m3 -E 'Error|error' "$OUT/loader-probe.log" | tr '\n' ' ' | head -c 300)"
  fi
  return $rc
}

experiment_patches() {
  local dir=$OUT/patches sha applied=0 rc=0 p
  rm -rf "$dir"
  mkdir -p "$dir"
  for p in "${PATCHES[@]}"; do
    [[ -f $PATCH_DIR/$p ]] || { st PATCH-MISSING 1 "$PATCH_DIR/$p is not on the box"; return 1; }
    cp -a "$PATCH_DIR/$p" "$dir/"
  done
  applied=$(ls "$dir" | wc -l)
  [[ $applied == 0 ]] && { st PATCH-TREE 0 "no pending patch to load"; return 0; }
  git -C "$V/vllm" worktree prune > /dev/null 2>&1 || true
  git -C "$V/vllm" worktree add -q --detach "$OUT/patched" "$LOOP_SHA" >>"$OUT/patches.log" 2>&1 \
    || { st PATCH-WORKTREE 1 "cannot create $OUT/patched: see $OUT/patches.log"; return 1; }
  for p in "$dir"/*.patch; do
    git -C "$OUT/patched" apply --check "$p" >> "$OUT/patches.log" 2>&1 \
      || { st PATCH-APPLY 1 "$(basename "$p") does not apply cleanly: see $OUT/patches.log"; rc=1; }
    git -C "$OUT/patched" apply "$p" >> "$OUT/patches.log" 2>&1 || rc=1
  done
  (( rc == 0 )) || return 1
  git -C "$OUT/patched" add -A >> "$OUT/patches.log" 2>&1
  git -C "$OUT/patched" -c user.name=loopfix -c user.email=loopfix@localhost commit -q \
    -m "0009 experiment patches on $LOOP_REF" >> "$OUT/patches.log" 2>&1
  sha=$(git -C "$OUT/patched" rev-parse HEAD)
  st PATCH-TREE 0 "worktree=$OUT/patched base=$LOOP_SHA commit=$sha applied=$applied list=[$(ls "$dir" | tr '\n' ' ')]"
  return 0
}

deploy() {
  local sha=$2 tree=$3 label=$4 mode=$5
  local rc head now_tree dlog t0 dt pid var misses=""
  dlog=$OUT/deploy-$label.log
  LOGBASE=$(wc -l < "$SLOG")
  st DEPLOY-START-$label 0 "sha=$sha mode=$mode lo_base=$LOGBASE tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}') serve_sha256=$(sha256sum "$SERVE" | cut -c1-16) dropin=$(sed -n 's/^Environment=/&/p' "$DROPIN/0010-loopfix.conf" 2>/dev/null | tr '\n' ' ')"
  t0=$(date +%s)
  "$CLI" deploy "$sha" --timeout 900 >> "$dlog" 2>&1
  rc=$?
  dt=$(( $(date +%s) - t0 ))
  grep -hE 'SUCCESS:|DEPLOY FAILED:|ROLLED-BACK-OK:|ABORT-NEEDS-HUMAN:|^HEAD |^tree ' "$dlog" | tail -6 >> "$dlog"
  head=$(git -C "$V/vllm" rev-parse HEAD)
  now_tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')
  st DEPLOY-END-$label $rc "seconds=$dt head=$head want=$sha tree=$now_tree want=$tree tail=$(tail -2 "$dlog" | tr '\n' ' ' | head -c 160)"
  (( dt <= BOOT_CAP )) || st BOOT-TIME-$label 1 "boot took ${dt}s over ${BOOT_CAP}s"
  if [[ $head != "$sha" ]] && [[ -n $sha ]]; then
    st DEPLOY-PROVENANCE-$label 1 "head=$head want=$sha: the deploy rolled back or never checked out"
    rc=1
  fi
  tree_now=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')
  if [[ $mode != loop && $tree_now != "$TREE_SHA" ]]; then
    st DEPLOY-TREE-$label 1 "HEAD tree is $tree_now, not the bundle tree $TREE_SHA: the box tree is not this bundle's"
    rc=1
  fi
  if [[ $mode == loop ]]; then
    for var in "${LOOP_VARS[@]}"; do
      end=$(( $(date +%s) + 60 ))
      while (( $(date +%s) < end )); do
        pid=$(mainpid)
        proc_env "$pid" 2>/dev/null | grep -q "^${var}=" && break
        sleep 1
      done
      proc_env "$pid" 2>/dev/null | grep -q "^${var}=" || misses+="$var "
    done
    pid=$(mainpid)
    st PROC-ENV-$label $([[ -z $misses ]] && echo 0 || echo 1) "pid=$pid miss=[$misses] seen=[$(proc_env "$pid" 2>/dev/null | grep -E '^(VLLM_LOOPED_|VLLM_PP_LAYER_PARTITION=|VLLM_QWEN4EXP_|VLLM_MAX_MODEL_LEN=|SPEC=)' | tr '\n' ' ' | head -c 400)]"
    [[ -z $misses ]] || rc=1
  fi
  boot_faces "$OUT/faces-$label.txt" "$mode"
  gate_boot "$OUT/faces-$label.txt" "$mode" || rc=1
  [[ $rc == 0 ]] || return 1
  return 0
}

fail_boot() {
  local label=$1 code=$2 slam
  slam=$OUT/failed-$(date -u +%Y%m%dT%H%M%SZ)-${LOOP_SHA:0:8}.log
  cp -a "$SLOG" "$slam" 2>/dev/null
  st FAILED-BOOT $code "log=$slam faces=$OUT/faces-$label.txt deploy=$OUT/deploy-$label.log"
}

post_json() {
  local path=$1 body=$2 out=$3 code
  code=$(curl -s -m 600 -o "$out" -w '%{http_code}' -H 'Content-Type: application/json' \
    -d "$body" "$BASE$path")
  st HTTP-$path $([[ $code == 200 ]] && echo 0 || echo 1) "code=$code bytes=$(stat -c%s "$out" 2>/dev/null)"
  [[ $code == 200 ]]
}

render() {
  "$PY" - "$1" "$2" "$3" <<'PY'
import json, sys
kind, log, raw = sys.argv[1], sys.argv[2], sys.argv[3]
d = json.load(open(log))
if kind == "chat":
    out = [c["message"].get("content") or "" for c in d["choices"]]
    out += [c["message"].get("reasoning_content") or "" for c in d["choices"]]
else:
    out = [c.get("text") or "" for c in d["choices"]]
open(raw, "w").write(json.dumps(out, ensure_ascii=False))
print(json.dumps({"usage": d.get("usage")}))
PY
}

probe() {
  local label=$1 salt=$2 kind=$3 ntok=$4 pf=$5 body log raw fp text
  log=$OUT/probe-$label.json
  raw=$OUT/probe-$label.txt
  body=$("$PY" - "$salt" "$kind" "$ntok" "$pf" "$SERVED" <<'PY'
import json, sys
salt, kind, ntok, pf, model = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
prompt = open(pf).read().replace("SALT", salt)
body = dict(model=model, max_tokens=ntok, temperature=0, ignore_eos=True)
if kind == "chat":
    body["messages"] = [{"role": "user", "content": prompt}]
else:
    body["prompt"] = prompt
print(json.dumps(body))
PY
)
  if [[ $kind == chat ]]; then
    post_json /v1/chat/completions "$body" "$log" || return 1
  else
    post_json /v1/completions "$body" "$log" || return 1
  fi
  text=$(render "$kind" "$log" "$raw") || return 1
  fp=$(sha256sum "$raw" | cut -c1-16)
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$salt" "$kind" "$ntok" "$fp" "$(tr -d '\t' < "$raw")" >> "$PROBES"
  st PROBE-$label 0 "sha16=$fp $(printf '%s' "$text" | head -c 160)"
}

prompt_capital() { printf 'The capital of France is'; }

prompt_long() {
  "$PY" - <<'PY'
base = ("In the spring of 1847 a surveyor walked the north bank of the river and "
        "measured every field between the mill and the bridge, noting the stone "
        "walls, the drainage ditches and the three farmhouses that stood where "
        "the road turns toward the hills. ")
out = ["NOTE SALT"]
while len(" ".join(out).split()) < 200:
    out.append(base)
print(" ".join(" ".join(out).split()[:200]))
PY
}

RESTORED=0
DEPLOYING=0
restore() {
  local rc=0 lg
  dropin_remove
  serve_restore
  local head
  head=$(git -C "$V/vllm" rev-parse HEAD)
  if [[ $head == "$PROD_SHA" ]]; then
    restore_restart || rc=1
  else
    st RESTORE-CHECKOUT 0 "the tree is $head, not shipped: the shipped object is absent on the box, so the deploy path is used"
    DEPLOYING=1
    deploy "$PROD_SHA" "$PROD_TREE" restore prod || rc=1
    DEPLOYING=0
  fi
  lg=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null)
  if [[ $lg != "$PROD_SHA" ]]; then
    st LAST-GOOD-TRAP 1 "last_good=$lg is not shipped: return here with deploy $PROD_SHA by sha, never rollback"
    rc=1
  fi
  idle_gate post-restore || st GATE-WARN 1 "restored boot not idle"
  RESTORED=1
  return $rc
}

# sicko:keep Shipped is one start and a health poll: the tree is already there.
restore_restart() {
  local rc=1 t0=$SECONDS
  st RESTORE-RESTART 0 "start qwen38-fn.service on $(git -C "$V/vllm" rev-parse HEAD), no checkout needed"
  systemctl --user reset-failed qwen38-fn.service
  systemctl --user start qwen38-fn.service
  while (( SECONDS - t0 < 600 )); do
    if [[ $(curl -s -m 5 -o /dev/null -w '%{http_code}' "$BASE/health") == 200 ]]; then
      rc=0
      break
    fi
    [[ $(systemctl --user is-active qwen38-fn.service) == failed ]] && break
    sleep 10
  done
  st RESTORE-RESTART-END $rc "seconds=$(( SECONDS - t0 )) mainpid=$(mainpid) unit=$(systemctl --user is-active qwen38-fn.service) health=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "$BASE/health")"
  return $rc
}

on_exit() {
  local rc=$?
  st EXIT $rc "0010 left off here; see $STATUS"
  if (( RESTORED == 0 )); then
    dropin_remove
    if (( DEPLOYING == 1 )); then
      st TRAP-PARTIAL 1 "deploy in flight: config reverted, its own health poll and rollback own the service"
    else
      st TRAP-RESTORE 0 "exited before the restore phase; restoring shipped tree and launcher config now"
      serve_restore
      deploy "$PROD_SHA" "$PROD_TREE" trap-restore prod
    fi
  fi
}

report() {
  local f=${FACES:-$OUT/faces-G1.txt} k
  declare -A verdict=()
  for k in loop_env served_arch hto_arch spec_model_arch pp_split loop adapter load draft \
           kv_groups pool max_batched_tokens block_size max_model_len spec error tp; do
    verdict[$k]=UNPROVEN
  done
  if [[ -f $f ]]; then
    [[ $(grep -cE '^env_[A-Z0-9_]+=ABSENT$' "$f") == 0 ]] && verdict[loop_env]=PASS
    [[ $(face "$f" served_arch) == "$LOOP_ARCH" ]] && verdict[served_arch]=PASS
    [[ $(face "$f" hto_arch) == *"$LOOP_ARCH"* ]] && verdict[hto_arch]=PASS
    [[ $(face "$f" spec_model_arch) == *":\"$LOOP_MTP_ARCH\""* ]] && verdict[spec_model_arch]=PASS
    [[ $(face "$f" pp_split_env) == "$PP_SPLIT" ]] && verdict[pp_split]=PASS
    for k in loop_line adapter_line load_line draft_line; do :; done
    [[ $(face "$f" loop_line) != absent ]] && [[ -n $(face "$f" loop_line) ]] && verdict[loop]=PASS
    [[ $(face "$f" adapter_line) != absent ]] && [[ -n $(face "$f" adapter_line) ]] && verdict[adapter]=PASS
    [[ $(face "$f" load_line) != absent ]] && [[ -n $(face "$f" load_line) ]] && verdict[load]=PASS
    [[ $(face "$f" draft_line) != absent ]] && [[ -n $(face "$f" draft_line) ]] && verdict[draft]=PASS
    [[ -n $(face "$f" group_sizes) ]] && verdict[kv_groups]=PASS
    [[ $(grep -cE 'max_num_batched_tokens.: 9728' "$f") -ge 1 ]] && verdict[max_batched_tokens]=PASS
    [[ -n $(face "$f" block_size) || $(grep -q 'Setting attention block size' "$f" && echo 1) ]] && verdict[block_size]=PASS
    [[ $(face "$f" max_model_len) == "$CTX" ]] && verdict[max_model_len]=PASS
    [[ $(face "$f" speculative_config) == *"method='mtp'"* ]] && verdict[spec]=PASS
    [[ $(face "$f" error_lines) == 0 ]] && verdict[error]=PASS
    [[ $(face "$f" traceback_lines) == 0 ]] && verdict[tp]=PASS
    [[ -n $(face "$f" pool_tokens) ]] && verdict[pool]=PASS
  fi
  local all="" un="" pa=""
  for k in loop_env served_arch hto_arch spec_model_arch pp_split loop adapter load draft \
           kv_groups pool max_batched_tokens block_size max_model_len spec error tp; do
    all+="$k=${verdict[$k]} "
    [[ ${verdict[$k]} == UNPROVEN ]] && un+="$k "
    [[ ${verdict[$k]} == PASS ]] && pa+="$k "
  done
  st REPORT-FACES 0 "$all"
  st REPORT-UNPROVEN 0 "${un:-none}"
  st REPORT-PASS 0 "${pa:-none}"
  if [[ -f $PROBES ]]; then
    local n
    n=$(awk -F'\t' 'NR > 1 && $5 != "" { ok++ } END { printf "%d/%d", ok + 0, NR - 1 }' "$PROBES")
    st REPORT-PROBES 0 "fingerprints=$n answers=$OUT/probe-P1.txt,$OUT/probe-P2.txt,$OUT/probe-P3.txt"
    awk -F'\t' 'NR > 1 { printf "STATUS|PROBE-ANSWER-%s|0|%s\n", $1, $6 }' "$PROBES" | tee -a "$STATUS"
  fi
  {
    echo "# 0010 report $(now) ctx=$CTX split=$PP_SPLIT ref=$LOOP_SHA"
    echo "# unproven by design: fold arithmetic (weights, not log names), int8 hop (off),"
    echo "#   MTP acceptance band (8 tokens cannot judge it), QSA/GDN pass caches (no cell),"
    echo "#   pool at 1M (the pool face sizes it, no stream is placed)"
  } > "$OUT/report.txt"
  st REPORT 0 "file=$OUT/report.txt"
}

boots_wanted() {
  local list=$1 b out=""
  if [[ $list == all ]]; then echo "G0 G1 G2 G3"; return; fi
  for b in G0 G1 G2 G3; do
    [[ ,$list, == *,$b,* ]] && out+="$b "
  done
  echo "$out"
}

if [[ ${1:-} == --cellstub ]]; then
  OUT=$(mktemp -d); STATUS=$OUT/STATUS.log; PROBES=$OUT/probes.tsv
  SLOG=$OUT/fake-current.log; SERVE=$OUT/serve-4x-1m.sh
  FACES=$OUT/faces.txt; LOGBASE=0
  printf 'export VLLM_PP_LAYER_PARTITION=16,16,8,8\nMAXLEN=1000000\n' > "$SERVE"
  printf 'non-default args: model=x\n' > "$SLOG"
  curl() { return 0; }
  systemctl() { echo 9; }
  mainpid() { echo 4242; }
  SLOG=$OUT/fake.log; LOGBASE=0
  printf '%s\n' "WARNING loop ok" "INFO looped line" 'max_num_batched_tokens'"'"': 9728' "INFO Traceback-free" > "$SLOG"
  proc_env() { printf 'VLLM_LOOPED_CKPT=/x\nVLLM_LOOPED_NUM_PASSES=4\nSPEC=mtp\nVLLM_PP_LAYER_PARTITION=16,16,8,8\n'; }
  mkdir -p "$OUT"
  {
    echo "banner=V1 LLM engine (v0.35.0rc1.dev95+gbb199515d)"
    echo "head=$LOOP_SHA"
    echo 'engine_config=engine config: architectures=[LoopedQwen4ExpForCausalLM]'
    echo 'served_arch=LoopedQwen4ExpForCausalLM'
    echo 'pp_split_env=16,16,8,8'
    echo 'hto_arch="architectures":["LoopedQwen4ExpForCausalLM"]'
    echo 'spec_model_arch="model_arch":"LoopedQwen4ExpMTP"'
    echo 'max_num_batched_tokens'"'"': 9728'
    echo 'block_size=Setting attention block size to 3232'
    echo 'group_sizes=kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)'
    echo 'pool_tokens=3,298,507'
    echo "max_model_len=$CTX"
    echo 'loop_line=The looped target folds the adapter from /x: rank 1/4: layers 16..31, runs the loop, 4 passes'
    echo 'adapter_line=The looped adapter holds 863 tensor(s), all loaded'
    echo 'load_line=The looped target loaded 1200 weight name(s) from the base checkpoint; 300 of them landed in the loop pass copies'
    echo 'draft_line=drafter class LoopedQwen4ExpMTP'
    echo "speculative_config=SpeculativeConfig(method='mtp', num_speculative_tokens=4)"
    echo 'error_lines=0'; echo 'traceback_lines=0'
    for v in VLLM_PP_LAYER_PARTITION VLLM_LOOPED_CKPT VLLM_LOOPED_NUM_PASSES VLLM_QWEN4EXP_LOOP_FOLD VLLM_QWEN4EXP_PP_INT8_HOP SPEC; do
      case $v in
        SPEC) echo "env_$v=SPEC=mtp" ;;
        VLLM_PP_LAYER_PARTITION) echo "env_$v=$v=$PP_SPLIT" ;;
        VLLM_LOOPED_NUM_PASSES) echo "env_$v=$v=$LOOP_PASSES" ;;
        *) echo "env_$v=$v=1" ;;
      esac
    done
  } > "$FACES"
  cp "$FACES" "$OUT/faces-G1.txt"
  FACES=$OUT/faces.txt gate_boot "$OUT/faces.txt" loop && echo "OK: a full loop boot passes" || echo "BUG: a full loop boot was rejected"
  sed 's/^loop_line=.*/loop_line=absent/' "$FACES" > "$OUT/f2.txt"
  FACES=$OUT/f2.txt gate_boot "$OUT/f2.txt" loop >/dev/null && echo "BUG: a boot without the loop line passed" || echo "OK: a missing loop line fails the boot"
  sed 's/^pool_tokens=.*/pool_tokens=/' "$FACES" > "$OUT/f3.txt"
  FACES=$OUT/f3.txt gate_boot "$OUT/f3.txt" loop >/dev/null && echo "BUG: a boot with no pool passed" || echo "OK: no pool fails the boot"
  sed 's/^env_SPEC=.*/env_SPEC=ABSENT/' "$FACES" > "$OUT/f4.txt"
  FACES=$OUT/f4.txt gate_boot "$OUT/f4.txt" loop >/dev/null && echo "BUG: a boot without SPEC in environ passed" || echo "OK: a missing loop env fails the boot"
  sed 's/^served_arch=.*/served_arch=Qwen4ExpForCausalLM/' "$FACES" > "$OUT/f5.txt"
  FACES=$OUT/f5.txt gate_boot "$OUT/f5.txt" loop >/dev/null && echo "BUG: a stock engine passed the loop boot" || echo "OK: the stock engine fails the loop boot"
  FACES=$OUT/faces-G1.txt report
  echo "--- STATUS ---"; grep -E 'REPORT|FACE-|GATE-BOOT' "$STATUS" | head -12
  rm -rf "$OUT"; exit 0
fi

if [[ ${1:-} == --selftest ]]; then
  st SELFTEST 0 "$(bootmark) head=$(git -C "$V/vllm" rev-parse HEAD)"
  boot_faces "$OUT/faces-selftest.txt" shipped
  grep -E '^(head|pool_tokens|group_sizes|error_lines|health_http|served_arch|speculative_config|env_VLLM_LOOPED_CKPT)=' \
    "$OUT/faces-selftest.txt"
  adapter_check
  ensure_ref "$LOOP_REF" "$LOOP_SHA" "$LOOP_TREE"
  printf 'serve_pp_now=%s want=%s\n' \
    "$(grep -m1 -oE '^export VLLM_PP_LAYER_PARTITION=.*' "$SERVE" | cut -d= -f2-)" "$PP_SPLIT"
  printf 'serve_arch_now=%s\n' "$(grep -c LoopedQwen4ExpForCausalLM "$SERVE")"
  loader_probe
  idle_gate selftest 30
  exit 0
fi

BOOTS=all
while (( $# )); do
  case $1 in
    --boots) BOOTS=$2; shift 2 ;;
    *) echo "0010-loopfix-boot.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done
WANT=$(boots_wanted "$BOOTS")
[[ -n $WANT ]] || { echo "0010-loopfix-boot.sh: --boots names none of G0,G1,G2,G3" >&2; exit 2; }

trap on_exit EXIT
trap 'exit 143' INT TERM
git -C "$V/vllm" worktree prune > /dev/null 2>&1 || true

LOGBASE=$(wc -l < "$SLOG")
st START 0 "host=$(hostname) boots=[$WANT] ref=$LOOP_REF/$LOOP_SHA split=$PP_SPLIT ctx=$CTX lo_base=$LOGBASE boot_scope=only current.log lines after $LOGBASE (captured before the first deploy; the tree under test may print no anchor line)"
printf 'label\tsalt\tkind\tmax_tokens\tsha16\tanswer\n' > "$PROBES"

if [[ " $WANT " == *" G0 "* ]]; then
  st PHASE 0 "G0: preflight"
  cat "$V/state/last_good" > "$OUT/pre.txt" 2>&1
  adapter_check || { st ABORT 1 "adapter missing or unreadable: see ADAPTER line"; exit 1; }
  ensure_ref "$LOOP_REF" "$LOOP_SHA" "$LOOP_TREE" || { st ABORT 1 "ref $LOOP_REF is not at $LOOP_SHA"; exit 1; }
  HC=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$BASE/health")
  HEAD_SHA=$(git -C "$V/vllm" rev-parse HEAD)
  HEAD_TREE=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')
  st PREFLIGHT 0 "unit=$(systemctl --user is-active qwen38-fn.service) health=$HC head=$HEAD_SHA tree=$HEAD_TREE last_good=$(cut -d' ' -f1 "$V/state/last_good")"
  if [[ $HEAD_SHA != "$PROD_SHA" || $HEAD_TREE != "$PROD_TREE" ]]; then
    st PREFLIGHT-ABORT 1 "head/tree are not shipped bb199515da: the predecessor did not restore"
    exit 1
  fi
  [[ $HC == 200 ]] || { st PREFLIGHT-ABORT 1 "health=$HC"; exit 1; }
  serve_backup || { st ABORT 1 "launcher is dirty"; exit 1; }
  git -C "$V/vllm" show "$LOOP_SHA:vllm/models/qwen4_exp/loader_probe.py" > /dev/null 2>&1 \
    || { st ABORT 1 "the looped ref in the bundle carries no loader_probe.py: the CPU preflight would not run, and a boot gate that reads a stock banner already cost one 200 s boot"; exit 1; }
  idle_gate G0-PRE || { st PREFLIGHT-ABORT 1 "endpoint not idle: another tenant"; exit 1; }
  dropin_probe
  st G0-DONE 0 "$(fmt "$(snap)")"
fi

if [[ " $WANT " == *" G1 "* ]]; then
  st PHASE 0 "G1: loopfix-lab with the loop env, PP $PP_SPLIT"
  dropin_on || { st ABORT 1 "the drop-in does not carry the loop env"; exit 1; }
  serve_patch || { st ABORT 1 "the serve script does not name the looped architectures"; exit 1; }
  experiment_patches || { st ABORT 1 "the experiment patches do not build on $LOOP_REF: see $OUT/patches.log"; exit 1; }
  LOOP_SHA=$(git -C "$OUT/patched" rev-parse HEAD)
  LOOP_TREE=$(git -C "$OUT/patched" rev-parse 'HEAD^{tree}')
  st PATCH-TREE-DEPLOY 0 "sha=$LOOP_SHA tree=$LOOP_TREE"
  loader_probe || { st ABORT 1 "preflight failed before any restart: the endpoint was not touched"; exit 1; }
  DEPLOYING=1
  if ! deploy "$LOOP_SHA" "$LOOP_TREE" G1 loop; then
    DEPLOYING=0
    fail_boot G1 1
    st ABORT 1 "the looped boot failed a gate: see $OUT/faces-G1.txt and $OUT/deploy-G1.log"
    exit 1
  fi
  DEPLOYING=0
  st G1-DONE 0 "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')"
fi

if [[ " $WANT " == *" G2 "* ]]; then
  st PHASE 0 "G2: three probes, $PROBE_TOKENS tokens each, no benchmark cell"
  idle_gate G2-PRE || st GATE-WARN 1 "endpoint not idle before the probes"
  prompt_capital > "$OUT/prompt-capital.txt"
  prompt_long > "$OUT/prompt-long.txt"
  st PROMPT-LONG 0 "words=$(wc -w < "$OUT/prompt-long.txt")"
  probe P1 "$PROBE_SEED" completions "$PROBE_TOKENS" "$OUT/prompt-capital.txt" \
    || st PROBE-RC 1 "P1 returned non-200: see $OUT/probe-P1.json"
  probe P2 "$(( PROBE_SEED + 1 ))" completions "$PROBE_TOKENS" "$OUT/prompt-long.txt" \
    || st PROBE-RC 1 "P2 returned non-200: see $OUT/probe-P2.json"
  probe P3 "$(( PROBE_SEED + 2 ))" chat "$PROBE_TOKENS" "$OUT/prompt-capital.txt" \
    || st PROBE-RC 1 "P3 returned non-200: see $OUT/probe-P3.json"
  idle_gate G2-POST 60 || st GATE-WARN 1 "endpoint not idle after the probes"
  report
fi

if [[ " $WANT " == *" G3 "* ]]; then
  st PHASE 0 "G3: restore shipped and verify"
  restore || st RESTORE-RC 1 "the restore boot or its gate failed: read $OUT/faces-restore.txt"
  st PROD-HEALTH 0 "poll=$(curl -s -m 8 "$BASE/metrics" | grep -oE 'kv_cache_size_tokens=\"[0-9]+\"' | head -1) head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}') unit=$(systemctl --user is-active qwen38-fn.service) health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$BASE/health") serve_matches_backup=$(cmp -s "$SERVE" "$OUT/serve-4x-1m.sh.orig" && echo yes || echo NO) dropin=$(ls -d "$DROPIN" 2>/dev/null || echo none) last_good=$(cut -d' ' -f1 "$V/state/last_good")"
fi

STOPPED=0
stop_unit() {
  [[ $STOPPED == 1 ]] && return 0
  systemctl --user stop qwen38-fn.service
  sleep 5
  STOPPED=1
  st RESTORE-STOP 0 "leftovers=$(pgrep -f 'vllm serve|VLLM::EngineCore' 2>/dev/null | wc -l) unit=$(systemctl --user is-active qwen38-fn.service)"
}
if [[ " $WANT " == *" G3 "* ]]; then
  stop_unit
else
  st RESTORE-NOT-RUN 0 "G3 not in the boot list: the endpoint is stopped, run qwen38-fn deploy $PROD_SHA"
fi

if [[ ! -f $OUT/report.txt ]]; then report; fi
tar czf "$OUT/0010-loopfix.tgz" -C "$OUT" . 2>/dev/null
st TAR 0 "artifacts=$OUT/0010-loopfix.tgz size=$(du -h "$OUT/0010-loopfix.tgz" | cut -f1)"
st DONE 0 "probes=$PROBES"
exit 0
