#!/usr/bin/env bash
# 0006 C5 census: how much pipeline idle air is left at five concurrent streams.
#
# The question. Arm B's C11 cell read a no-op share of 0.021 (65 empty calls
# against 3,471 that carried work), against 0.500 at C7 on every counter boot.
# The owner serves at five sessions, so this session repeats the census at C5,
# at C6 for headroom, and at C7 for the regression read. The verdict it feeds
# (does a bubble-reclamation design have a premise) needs one number: the
# zero-token-call share on the arm B tree at the target load.
#
# Fire 1 (salts 167501-167503, 167510) sized every stream at half the context,
# so five streams held 2.6 M of the 5.3 M pool, a third of it was never
# admitted, and the run was prefill-shaped. Fire 2 restates the shape and adds
# the restructure read:
#
#   cell R  conc 5, fills 67, --short-prompts 4, salt 167504
#           one 660k prefill in the pool and five decoders on it. A short prefix
#           is bypassed once more than four requests share it, and four
#           different prefills in an empty pool are still four full prefills
#           (fire 1 proved that), so five streams empty the pool through one
#           prefill and four decodes. That is the pipeline restructure at the
#           target stream count.
#   cell T  conc 3, fills 67, salt 167505   the same prefill demand, 3 streams:
#           three streams cannot fill four PP stages.
#   cell A  conc 5, fills 53, salt 167506   the fire-1 target shape, re-drawn
#   cell B  conc 5, fills 53, salt 167507   second draw of the same shape
#   cell D  conc 7, fills 67, salt 167508   the session-5 C7 counter baseline
#
# One boot. Arm B f2139a137f (counter + capture grid) with the mns-12 launcher
# override exactly as session 5 applied it, then four cells on that boot. Every
# cell sits behind its own idle gate and the bootmark is checked after each one.
#
# Fire 1 cells (kept for the artifact record):
#   A 167501 / B 167502  conc 5, fills 53     T  unchanged (no restructure)
#   C 167503             conc 6, fills 44
#   D 167510             conc 7, fills 67
#
# Fills math (bench.py:712, depth = (ctx - decode) * pct / 100 * 0.99):
#   conc 5 x 660,333 tok = 3.30 M = 0.620 of the 5.32 M pool
#   conc 6 x 548,217 tok = 3.29 M = 0.618
#   conc 7 x 660,333 tok = 4.62 M = 0.868, the C7 shape, no preemption expected
#
# The counter cadence comes from bench.py's own integrated estimator
# (cycle_int_ms over the all-decode window, the 0005B 6.1 column) and from a
# 1 s inline sampler whose plateau covers the same window. The 5 s pool CSV is
# kept for residency and usage only.
#
# Run: /home/gab/.local/share/toolsmith/tools/bin/ssh-detached-run \
#        --target vllm@10.0.3.245 --log /home/vllm/stacks/qwen38-fn/logs/0006-c5-driver.log \
#        --timeout 3600 \
#        -- 'bash /home/vllm/stacks/qwen38-fn/benchmark-run/0006-c5-census.sh'
# Modes: --cellstub (cells, watch, gates and the report on stub counters, no
# endpoint), --selftest (read-only look at the current boot).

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
DROPIN=/home/vllm/.config/systemd/user/qwen38-fn.service.d
OUT=$V/logs/0006-c5
STATUS=$OUT/STATUS.log
ROWS=$OUT/rows.tsv
SERVE_BAK=$OUT/serve-4x-1m.sh.orig

PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f
PROD_TREE=c76a5004b934ce65f77c42d2b7506f3047f755ca
B_SHA=f2139a137f67274fc4214a8fc1952faea049b06f
B_TREE=5a4394f039660f3690ddb8b43b1f00574bd68185

CTX=1000000
DEC=4096
PP_CALLS=4
GATE_CAP=150
ARM_CAP=620
BOOT_CAP=400
MNS_WANT=12
GRID_WANT='[1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]'
POOL_EXPECT=5340298
POOL_BAND=0.3
C7_PLATEAU_SHARE=0.500
C7_PLATEAU_CYCLE_MS=43.17
STAB_GATE=0.05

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

boot_check() {
  local out=$1 mode=$2
  local slice zero_lines grid mns groups pool capture
  slice=$(post_banner_slice)
  pick() {
    local v
    v=$(printf '%s\n' "$slice" | grep -m1 -oE "$1")
    printf '%s\n' "${v:-$2}"
  }
  zero_lines=$(counter_metric_lines)
  grid=$(printf '%s\n' "$slice" | grep -oE "decode_cudagraph_capture_request_sizes': \[[0-9, ]+\]" | tail -1)
  mns=$(printf '%s\n' "$slice" | grep -oE "'max_num_seqs': [0-9]+" | tail -1)
  capture=$(tr '\r' '\n' <<<"$slice" \
    | grep -oE 'graphs \((FULL|PIECEWISE)\): 100%\|[^|]*\| [0-9]+/[0-9]+' \
    | sed -E 's/graphs \(([A-Z]+)\): 100%\|[^|]*\| /\1=/' | sort -u | tr '\n' ' ')
  groups=$(printf '%s\n' "$slice" | grep -m1 -oE 'kv cache group sizes \([0-9, ]+\)')
  pool=$(printf '%s\n' "$slice" | grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' | grep -oE '[0-9,]+')
  {
    echo "# 0006 boot check $(now) mode=$mode $(bootmark)"
    pick 'V1 LLM engine \([^)]*\)' BANNER-MISSING
    echo "# banner caveat: a pure-python deploy keeps the old _version.py, so the banner may read the shipped tag; provenance is the head/tree line below"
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
    printf 'zero_token_metric_lines=%s (armB boot wants >=1, shipped wants 0)\n' "$zero_lines"
    printf 'error_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c ' ERROR ')"
    printf 'traceback_lines=%s\n' "$(printf '%s\n' "$slice" | grep -c 'Traceback')"
    echo "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}')"
    echo "last_good=$(cat "$V/state/last_good" 2>/dev/null)"
    echo "unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
    echo "launcher_tail=$(tail -1 "$LAUNCH")"
    curl -s -m 8 -o /dev/null -w 'health_http=%{http_code}\n' "$BASE/health"
  } > "$out" 2>&1
  st BOOT-CHECK-$(basename "$out" .txt) 0 "file=$out pool=${pool:-?} mns=${mns:-?} grid=${grid:-?} capture=[${capture:-?}] zero=$zero_lines"
}

gate() {
  local f=$1 mode=$2
  local zl errs pool mns grid
  zl=$(grep -oE 'zero_token_metric_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  errs=$(grep -oE 'error_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pool=$(num "$(grep -m1 -oE 'pool_tokens=[0-9,]+' "$f" | cut -d= -f2)")
  mns=$(grep -m1 -oE 'max_num_seqs_line=.*' "$f" | grep -oE '[0-9]+$')
  grid=$(grep -m1 -oE 'decode_grid_line=.*' "$f" | sed -E "s/.*: (\[[0-9, ]+\]).*/\1/")
  [[ -n $pool ]] || { st GATE-FAIL 1 "$f: no pool line"; return 1; }
  if [[ $mode == armB ]]; then
    (( ${zl:-0} >= 1 )) || { st GATE-FAIL 1 "$f: counter metric absent on the armB tree"; return 1; }
    [[ $mns == $MNS_WANT ]] || { st GATE-FAIL 1 "$f: armB boot reads max_num_seqs=$mns, wants $MNS_WANT"; return 1; }
    [[ $grid == "$GRID_WANT" ]] || { st GATE-FAIL 1 "$f: armB decode grid is $grid, wants $GRID_WANT"; return 1; }
    grep -qE "^cmdline_max_num_seqs=--max-num-seqs $MNS_WANT( |\$)" "$f" || { st GATE-FAIL 1 "$f: the serving argv has no --max-num-seqs $MNS_WANT"; return 1; }
  else
    (( ${zl:-0} == 0 )) || { st GATE-FAIL 1 "$f: counter metric present on the shipped tree"; return 1; }
    [[ $mns == 8 ]] || { st GATE-FAIL 1 "$f: shipped boot reads max_num_seqs=$mns, wants 8"; return 1; }
    [[ $grid == '[1, 2, 3, 4, 5, 6, 7, 8]' ]] || { st GATE-FAIL 1 "$f: shipped decode grid is $grid"; return 1; }
  fi
  local pm
  pm=$(awk -v p="$pool" -v w="$POOL_EXPECT" -v b="$POOL_BAND" 'BEGIN { m = (p - w) * 100 / w; printf "%.3f %s", m, (m < -b || m > 0.05 ? "OUT" : "IN") }')
  st POOL-$mode 0 "pool=$pool expected=$POOL_EXPECT move=$(printf '%s' "$pm" | cut -d' ' -f1)% band=$POOL_BAND% verdict=$(printf '%s' "$pm" | cut -d' ' -f2)"
  (( ${errs:-0} == 0 )) || { st GATE-FAIL 1 "$f: $errs ERROR lines after the banner"; return 1; }
  st GATE-OK 0 "$f: mode=$mode mns=${mns:-?} grid=$grid pool=$pool zero_lines=${zl:-0} err=${errs:-0}"
  return 0
}

serve_backup() {
  if grep -qE -- '--max-num-seqs 12|48, 55, 56, 64, 72, 80' "$SERVE"; then
    if [[ ! -f $SERVE_BAK ]]; then
      st SERVE-DIRTY 1 "arm B edit present with no backup in $OUT; needs a human"
      return 1
    fi
    cp -a "$SERVE_BAK" "$SERVE"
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

deploy() {
  local sha=$1 tree=$2 label=$3 mode=$4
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
        sleep 1
      done
    ) &
    SAMPLER_PID=$!
    st SAMPLER 0 "pid=$SAMPLER_PID csv=$POOL_CSV cell_pid=$cell_pid interval=1s"
  else
    if (( SAMPLER_PID != 0 )) && kill -0 "$SAMPLER_PID" 2>/dev/null; then
      kill "$SAMPLER_PID" 2>/dev/null
      wait "$SAMPLER_PID" 2>/dev/null
    fi
    st SAMPLER-STOP 0 "rows=$(( $(wc -l < "$POOL_CSV") - 1 )) csv=$POOL_CSV"
    SAMPLER_PID=0
  fi
}

# plateau: consecutive all-decode sample pairs at running == want, prompts
# unchanged and calls flowing, over a window of at least minwin seconds. The
# window ends before the first stream finishes, so every pair is decode. Calls
# are iter_count + zero_steps; the share is zero_steps over calls.
plateau() {
  awk -F, -v want="$2" -v hasz="$3" -v minwin=8 '
    NR > 1 { n++; t[n] = $1 + 0; r[n] = $2 + 0; g[n] = $4 + 0; p[n] = $5 + 0; ic[n] = $9 + 0; z[n] = $11 + 0 }
    END {
      best = -1; bs = -1
      for (i = 1; i < n; i++) {
        s = i
        while (s > 1 && r[s - 1] == want && p[s - 1] == p[i] && ic[s - 1] + z[s - 1] < ic[i] + z[i]) s--
        dt = t[i + 1] - t[s]; dg = g[i + 1] - g[s]; dp = p[i + 1] - p[s]
        dc = (ic[i + 1] - ic[s]) + (z[i + 1] - z[s]); dz = z[i + 1] - z[s]
        if (r[i] == want && r[i + 1] == want && dp == 0 && dt >= minwin && dc > 0 && dg > 0) {
          rate = dc / dt
          if (rate > best) { best = rate; bs = s; be = i + 1; bdt = dt; bdc = dc; bdz = dz; bdg = dg }
        }
      }
      if (best < 0) { printf "no-plateau"; exit }
      printf "win=%.1fs run=%d gen=%.1f fwd=%.1f noop=%.1f calls=%.1f noop_share=%.3f cycleC=%.2f tok_per_cycle=%.1f",
        bdt, want, bdg / bdt, bdc / bdt, bdz / bdt, best, (hasz + 0 >= 1 ? bdz / bdc : 0), 1000 * 4 / best, bdg * 4 / bdc
    }' "$1"
}

noop_share_plateau() {
  plateau "$1" "$2" "$3" | grep -oE 'noop_share=[0-9.]+' | head -1 | cut -d= -f2
}

# jsonval <json> <key>: the bench.py integrated cycle read, printed rather than
# recomputed, so the column is the same estimator every other session used.
jsonval() {
  "$PY" -c 'import json,sys; d=json.load(open(sys.argv[1]))
c=d.get("cells") or d.get("rows") or (d if isinstance(d,list) else [d])
r=c[-1]
print(" ".join(f"{k}={r.get(k)}" for k in ("cycle_int_ms","cycle_int_interval_s","cycle_int_calls","cycle_int_windows","cycle_int_sub_median_ms")))' "$1" 2>/dev/null
}

residency() {
  local csv=$1 want=$2
  awk -F, -v want="$want" 'NR > 1 {
      if (have) {
        dt = $1 - pt; dp = $5 - pp; dg = $4 - pg
        if (dp == 0 && dt > 0 && dg > 0) {
          dec[$2]++; dtot[$2] += dt; dgen[$2] += dg; dfor[$2] += $9 - pi; dzer[$2] += $11 - pz
        }
        if ($6+0 > peaku+0) peaku = $6
        if ($7+0 > peake+0) peake = $7
      }
      pt = $1; pg = $4; pp = $5; pi = $9; pz = $11; have = 1
    }
    END {
      if (!length(dec)) { printf "residency=no-decode-sample"; exit }
      for (r in dec) { if (r + 0 > maxr) maxr = r + 0 }
      n = 0
      for (r in dec) v[++n] = r + 0
      for (i = 2; i <= n; i++) { t = v[i]; for (j = i - 1; j >= 1 && v[j] > t; j--) v[j + 1] = v[j]; v[j + 1] = t }
      mode = v[1]; bestn = dec[v[1]]
      for (i = 2; i <= n; i++) if (dec[v[i]] > bestn) { bestn = dec[v[i]]; mode = v[i] }
      printf "maxrun=%s mode_run=%s peak_usage=%.4f preempt_counter_max=%d hist[", maxr, mode, peaku + 0, peake + 0
      for (i = 1; i <= n; i++) printf "%d:%d ", v[i], dec[v[i]]
      printf "]"
    }' "$csv"
}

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

emit_row() {
  local label=$1 salt=$2 mode=$3 shape=$4 clog=$5 extra=$6 line
  line=$(grep -E '^\| *[0-9.]+ *\| *[0-9]+ *\|' "$clog" | tail -1)
  if [[ -z $line ]]; then
    st ROW-MISSING-$label 1 "no table row in $clog"
    return 1
  fi
  {
    printf '%s\t%s\t%s\t%s\t' "$label" "$salt" "$mode" "$shape"
    printf '%s\n' "$line" | tr -d '|' | awk '{ for (i = 1; i <= 15; i++) printf "%s\t", $(i) }'
    printf '%s\n' "$extra"
  } >> "$ROWS"
  st ROW-$label 0 "$line"
}

# _cell <label> <salt> <shape> <fills> <conc> [short-prompts]: one bench.py
# cell plus the per-cell sampler. The sampler CSV and the bench log are named per
# cell, never per salt, so two cells can never overwrite each other's artifacts.
_cell() {
  local label=$1 salt=$2 shape=$3 fills=$4 conc=$5 short=${6:-0}
  local rc=0 clog jlog csv maxrun nsamp bmsame t0 dt peaku
  local r0 w0 g0 p0 u0 e0 c0 i0 s0 z0 r1 w1 g1 p1 u1 e1 c1 ic1 is1 z1
  local dzero diters dgen dprompt dpreempt cjs share cellshare plat res jread
  clog=$OUT/cell-$label.log
  jlog=$OUT/cell-$label.json
  csv=$OUT/pool-$label.csv
  read -r r0 w0 g0 p0 u0 e0 c0 i0 s0 z0 <<< "$(snap)"
  bmsame=$(bootmark)
  st CELL-START-$label 0 "$bmsame shape=$shape fills=$fills conc=$conc short_prompts=$short iters0=$i0 zero0=$z0 log=$clog csv=$csv"
  t0=$(date +%s)
  timeout -k 60 "$(awk -v d="$conc" 'BEGIN{printf "%d", d * 420 + 120}')" "$PY" "$BENCH" --base-url "$BASE" --ctx "$CTX" \
    --fills "$fills" --concurrency "$conc" --decode "$DEC" --salt "$salt" \
    --short-prompts "$short" --json "$jlog" > "$clog" 2>&1 &
  CELL_PID=$!
  pool_watch start "$csv" "$CELL_PID"
  _watch "$label" "$conc"
  wait "$CELL_PID"; rc=$?
  pool_watch stop
  CELL_PID=0
  maxrun=$(awk -F, 'NR>1 && $2>m {m=$2} END {printf "%d", m+0}' "$csv")
  nsamp=$(awk 'END {print NR-1}' "$csv")
  peaku=$(awk -F, 'NR>1 && $6>u {u=$6} END {printf "%.4f", u+0}' "$csv")
  read -r r1 w1 g1 p1 u1 e1 c1 ic1 is1 z1 <<< "$(snap)"
  dt=$(( $(date +%s) - t0 ))
  dzero=$(( z1 - z0 )); diters=$(( ic1 - i0 )); dgen=$(( g1 - g0 )); dprompt=$(( p1 - p0 ))
  dpreempt=$(( e1 - e0 ))
  cellshare=$(awk -v a="$dzero" -v b="$(( dzero + diters ))" 'BEGIN{printf "%.3f", (b > 0) ? a/b : 0}')
  plat=$(plateau "$csv" "$conc" 1)
  share=$(noop_share_plateau "$csv" "$conc" 1)
  res=$(residency "$csv" "$conc")
  jread=$(jsonval "$jlog")
  if [[ $bmsame == "$(bootmark)" ]]; then bmsame=yes; else bmsame=NO-RESTARTED; fi
  st CELL-END-$label $rc "t=${dt}s json=$([[ -s $jlog ]] && echo yes || echo no) maxrun=$maxrun peak_usage=$peaku nsamp=$nsamp bootmark_same=$bmsame dzero=$dzero dforwards=$diters cell_noop_share=$cellshare cycle_ms=$(grep -oE 'cycle_int_ms=[0-9.]+' <<< "$jread" | cut -d= -f2) dgen=$dgen dprompt=$dprompt dpreempt=$dpreempt plateau[$plat] $jread"
  st TEL-$label 0 "$(grep -m1 'tel=' "$clog" | tr -s ' ')"
  emit_row "$label" "$salt" armB "$shape" "$clog" \
    "$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' \
        "$dzero" "$diters" "$cellshare" "$maxrun" "$bmsame" "${share:-absent}" "$plat" "$res" "$jread")"
  return $rc
}

# census: the share table and the stability read across the two C5 draws.
census() {
  local sa sb sd cell7
  local sr st3
  sr=$(awk -F'\t' '$1=="R"{print $25}' "$ROWS")
  st3=$(awk -F'\t' '$1=="T"{print $25}' "$ROWS")
  sa=$(awk -F'\t' '$1=="A"{print $25}' "$ROWS")
  sb=$(awk -F'\t' '$1=="B"{print $25}' "$ROWS")
  sd=$(awk -F'\t' '$1=="D"{print $25}' "$ROWS")
  cell7=$(awk -F'\t' '$1=="D"{print $22}' "$ROWS")
  st SHARE-TABLE 0 "C5-restructure=${sr:-absent} C3=${st3:-absent} C5a=${sa:-absent} C5b=${sb:-absent} C7=${sd:-absent} (plateau noop_share)"
  local dverdict
  dverdict=$(awk -v a="${sa:-nan}" -v b="${sb:-nan}" -v g="$STAB_GATE" \
    'BEGIN { if (a != a || b != b) { print "UNSTABLE(no-read)"; exit } d = a - b; if (d < 0) d = -d; printf "delta=%.3f %s", d, (d > g ? "UNSTABLE(>0.05: the share is not a per-draw constant, report both)" : "stable(<=" g ")") }')
  st SHARE-STABILITY 0 "$dverdict against gate $STAB_GATE"
  st REGRESSION 0 "C7 plateau noop_share=${sd:-absent} against session-5 ${C7_PLATEAU_SHARE} cycle_ms=$(grep -oE 'cycle_int_ms=[0-9.]+' <<< "$(awk -F'\t' '$1=="D"{print $28}' "$ROWS")" | cut -d= -f2) against session-5 ${C7_PLATEAU_CYCLE_MS} cell_noop_share=${cell7:-absent}"
  st BUBBLE-MODEL 0 "idle fraction = share*2/4 per 4-call cycle; reclaimable wall per cycle = cycle_ms*share/2, upper bound with a cross-stream work-stealing step; at share 0.500 that is 25% of the cycle wall and the whole no-op half, at 0.021 it is 1% of the wall"
}

RESTORED=0
DEPLOYING=0
restore() {
  local rc=0
  dropin_remove
  serve_restore
  DEPLOYING=1
  deploy "$PROD_SHA" "$PROD_TREE" restore prod || rc=1
  DEPLOYING=0
  idle_gate post-restore || st GATE-WARN 1 "restored boot not idle"
  RESTORED=1
  return $rc
}
on_exit() {
  local rc=$?
  (( SAMPLER_PID != 0 )) && kill "$SAMPLER_PID" 2>/dev/null
  (( CELL_PID != 0 )) && kill "$CELL_PID" 2>/dev/null
  st EXIT $rc "0006 left off here; see $STATUS"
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

rows_header() {
  printf 'label\tsalt\tmode\tshape\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tdzero\tdforwards\tcell_noop_share\tmaxrun\tbmsame\tnoop_share\tplateau\tresidency\tcycle_int\n'
}

if [[ ${1:-} == --cellstub ]]; then
  OUT=$(mktemp -d); STATUS=$OUT/STATUS.log; ROWS=$OUT/rows.tsv
  SERVE=$OUT/serve-4x-1m.sh; SERVE_BAK=$OUT/serve-4x-1m.sh.orig
  printf 'vllm serve ...\n    --max-num-seqs 8 \\\n' > "$SERVE"
  printf 'CC_JSON+=%s\n' ', "cudagraph_capture_sizes": [1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 16, 20, 24, 25, 30, 32, 35, 40, 48, 56, 64, 72, 80]' >> "$SERVE"
  rows_header > "$ROWS"
  echo 0 > "$OUT/snapn"
  STUB_RUN=5
  snap() {
    local n itok
    n=$(cat "$OUT/snapn"); n=$(( n + 1 )); echo "$n" > "$OUT/snapn"
    itok=$(( 9000 + n * 3150 ))
    echo "$STUB_RUN 0 $(( 800000 + n * 3800 )) 4640000 0.6200 0 $(( n * 10 )) $(( n * itok )) $(( 4000 + n * 2100 )) $(( 9900 + n * 3150 ))"
  }
  plateau() { printf 'win=48.0s run=%s gen=3800.0 fwd=73.1 noop=10.2 calls=73.1 noop_share=0.140 cycleC=54.72 tok_per_cycle=207.9 (stub)' "$2"; }
  noop_share_plateau() { echo 0.140; }
  bootmark() { echo "mainpid=1 boot=stub"; }
  counter_metric_lines() { echo 4; }
  idle_gate() { st GATE-"$1" 0 "stub"; return 0; }
  _watch() { st TRIGGER-"$1" 0 "stub want=$2"; return 0; }
  timeout() {
    sleep 7
    printf '| 53 | 5 | 660,333 | 190.0 | 199.0 | 300.0 | 11,000 | 340 | 64.0 | 700.0 | 4.95 | 0 | 100%% | 4.95 | 0 | 41.9 |\n'
    printf '  cycle_int=41.90ms over 60.0s, 1430 calls, 30 sub-windows, sub-median 42.00ms\n'
    printf 'tel= gen4/2x8/1x1/1x1/1x1 190W\n'
  }
  jsonval() { printf 'cycle_int_ms=41.9 cycle_int_interval_s=60.0 cycle_int_calls=1430 cycle_int_windows=30 cycle_int_sub_median_ms=42.0'; }
  st STUB 0 "out=$OUT cells+plateau+share+gates+census, no endpoint"
  _cell R 167504 c5r 67 5 4
  STUB_RUN=3
  _cell T 167505 c3 67 3
  STUB_RUN=5
  _cell A 167506 c5 53 5
  _cell B 167507 c5 53 5
  STUB_RUN=7
  _cell D 167508 c7 67 7
  echo "--- stub rows ---"; cat "$ROWS"
  census
  echo "--- residency on a synthetic 5-resident plateau ---"
  printf 'time,running,waiting,gen_tokens,prompt_tokens,usage,preempt,cached_prompt,iter_count,iter_sum,zero_steps\n' > "$OUT/syn.csv"
  for n in 1 2 3 4 5 6; do printf '%s,5,0,%s,3320000,0.6200,0,0,%s,%s,%s\n' "$(( 1000 + n * 5 ))" "$(( 600000 + n * 4700 ))" "$(( n * 240 ))" "$(( n * 8400 ))" "$(( n * 12 ))" >> "$OUT/syn.csv"; done
  echo "$(residency "$OUT/syn.csv" 5)"
  echo "--- share stability: differing draws ---"
  printf 'label\tsalt\tmode\tshape\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tdzero\tdforwards\tcell_noop_share\tmaxrun\tbmsame\tnoop_share\tplateau\tresidency\tcycle_int\n' > "$ROWS"
  printf 'A\t1\tarmB\tc5\t53\t5\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t1\t4\t0.200\t5\tyes\t0.200\tx\tx\tx\n' >> "$ROWS"
  printf 'B\t2\tarmB\tc5\t53\t5\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t0\t1\t4\t0.260\t5\tyes\t0.260\tx\tx\tx\n' >> "$ROWS"
  census
  echo "--- boot gates ---"
  printf "pool_tokens=5,340,298\nmax_num_seqs_line='max_num_seqs': 12\ndecode_grid_line=decode_cudagraph_capture_request_sizes': [1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12]\nzero_token_metric_lines=4\nerror_lines=0\ncmdline_max_num_seqs=--max-num-seqs 12\n" > "$OUT/boot-armB.txt"
  gate "$OUT/boot-armB.txt" armB && echo "OK: armB boot accepted" || echo "BUG: armB boot rejected"
  sed 's/\[1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12\]/[1, 2, 3, 4, 5, 6, 7, 8, 10, 12]/' "$OUT/boot-armB.txt" > "$OUT/boot-nogrid.txt"
  gate "$OUT/boot-nogrid.txt" armB && echo "BUG: a grid without 11 was accepted" || echo "OK: grid without 11 rejected"
  echo "--- STATUS lines ---"
  grep -E 'CELL-END|SHARE|REGRESSION|BUBBLE|POOL-|GATE-OK|SERVE-' "$STATUS" | tail -20
  rm -rf "$OUT"; exit 0
fi

if [[ ${1:-} == --selftest ]]; then
  st SELFTEST 0 "$(bootmark) zero_lines=$(counter_metric_lines) serve_sha256=$(sha256sum "$SERVE" | cut -c1-16)"
  boot_check "$OUT/selftest-boot.txt" prod
  cat "$OUT/selftest-boot.txt"
  idle_gate selftest 30
  exit 0
fi

trap on_exit EXIT
trap 'exit 143' INT TERM

st START 0 "host=$(hostname) out=$OUT prod=$PROD_SHA armB=$B_SHA cells=C5r,C3,C5x2,C7 salts=167504,167505,167506,167507,167508"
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
st U0-SNAP1 0 "$(bootmark) $(fmt "$(snap)")"
if [[ $HEAD_SHA != "$PROD_SHA" || $HC != 200 ]]; then
  st PREFLIGHT-ABORT 1 "head=$HEAD_SHA health=$HC; expected $PROD_SHA and 200"
  exit 1
fi
serve_backup || exit 1
idle_gate U0-PRE || { st PREFLIGHT-ABORT 1 "endpoint not idle at preflight: another tenant"; exit 1; }
st U0-SNAP2 0 "$(bootmark) $(fmt "$(snap)")"

st PHASE 0 "U1: arm B f2139a137f with the mns-12 launcher override"
st BOOT-START-U1 0 "sha=$B_SHA tree=$B_TREE mode=armB mns=$MNS_WANT lattice=+55"
serve_armB_on || { st ABORT 1 "could not apply the arm B config edit"; exit 1; }
DEPLOYING=1
if ! deploy "$B_SHA" "$B_TREE" U1 armB; then
  DEPLOYING=0
  st ABORT 1 "arm B deploy or boot gate failed; see $OUT/deploy-U1.log and $OUT/boot-U1.txt"
  exit 1
fi
DEPLOYING=0
st U1-PROVENANCE 0 "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}') serve_sha256=$(sha256sum "$SERVE" | cut -c1-16)"

st PHASE 0 "U2: idle gate and cells R C5-restructure, T C3, A C5, B C5, D C7, sequentially"
idle_gate pre-R || { st ABORT 1 "not idle before cell R"; exit 1; }
_cell R 167504 c5r 67 5 4 || st CELL-RC 1 "cell R returned nonzero; artifacts kept"
idle_gate pre-T || st GATE-WARN 1 "not idle before cell T"
_cell T 167505 c3 67 3 || st CELL-RC 1 "cell T returned nonzero; artifacts kept"
idle_gate pre-A || st GATE-WARN 1 "not idle before cell A"
_cell A 167506 c5 53 5 || st CELL-RC 1 "cell A returned nonzero; artifacts kept"
idle_gate pre-B || st GATE-WARN 1 "not idle before cell B"
_cell B 167507 c5 53 5 || st CELL-RC 1 "cell B returned nonzero; artifacts kept"
idle_gate pre-D || st GATE-WARN 1 "not idle before cell D"
_cell D 167508 c7 67 7 || st CELL-RC 1 "cell D returned nonzero; artifacts kept"
idle_gate post-D 300 || st GATE-WARN 1 "no full drain after cell D"
census

st PHASE 0 "U3: restore shipped tree and launcher config, full boot verify"
restore

st PROD-HEALTH 0 "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}') unit=$(systemctl --user is-active qwen38-fn.service) health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$BASE/health") serve_matches_backup=$(cmp -s "$SERVE" "$SERVE_BAK" && echo yes || echo NO) dropin=$(ls -d "$DROPIN" 2>/dev/null || echo none) last_good=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null) $(fmt "$(snap)")"
tar czf "$OUT/0006-c5.tgz" -C "$OUT" . 2>/dev/null
st TAR 0 "artifacts=$OUT/0006-c5.tgz size=$(du -h "$OUT/0006-c5.tgz" | cut -f1)"
st DONE 0 "rows=$ROWS"
exit 0
