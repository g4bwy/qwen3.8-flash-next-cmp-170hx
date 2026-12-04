#!/usr/bin/env bash
# 0005B session B: the shipped quality reference (R005-A2, fire 1) and the
# re-anchor-v2 control cloud read with the integrated-cycle estimator (fire 2).
#
# sicko:keep SPEC: 0005B-int8-prefill-SPEC.md. Section 7 rows 1 and 2 are the two
# sicko:keep fires this script runs, section 6.1 is the estimator, section 6.4
# sicko:keep lists the session-A defects this script avoids, section 5.1 is the
# sicko:keep fire-1 gate set.
#
# FIRE 1 (label Q1, ~31 box-min, shipped bb199515da, no timing):
#   G1, G2, then the quality suite that sets the floors every later quality
#   claim reads against: G3 battery (nine families, salt 152001, n 3), G3-nv (the
#   families whose prompts reach the M floor) and G3-deep (long_context padded to
#   4k, the section 6.2 depth fix), G4 deep-context battery at 650k, G5 needles,
#   G7 logprob_capture twice plus --depths (the within-boot floor), G8 greedy
#   corpus panel, 24 fixed prompts at temperature 0 and 256 tokens.
#   G6 accept_window stays off the reference boot (SPEC 5.1: 0005 SPEC 3.1 rules
#   the standalone tool out of the anchor boots, and the arm's tau is judged
#   against the control draws at the same salts, which is fire 2).
#   Each battery gate carries a G-FLAG line naming how many of its families were
#   below the arm floor, so a pass is never read as branch coverage (6.2).
#
# FIRE 2 (labels R1..R6, ~46 box-min, counter tip 55caef5ca1, shipped launch
# config, no drop-in): three C7 boots at 167410, 167411, 167412 and three cold C1
# boots at 180910, 180911, 180912, one draw each. The deciding cycle column is
# the integrated read; cycleC is recorded and marked non-deciding. sigma2.json
# holds the per-metric integrated CIs and the minimum claimable effect.
#
# ESTIMATOR (SPEC 6.1): calls = Delta(iteration_tokens_total_count) +
# Delta(zero_token_steps_total); cycle_ms_int = 1000 * PP_CALLS * interval / calls
# over one contiguous interval seeded at the highest-generation-rate window and
# extended both ways while every window keeps running == target,
# Delta(prompt_tokens) == 0 and gen_rate >= 0.7 x seed_rate. Under 10 s or under
# 200 calls the column prints - and the draw carries no cycle claim.
#
# sicko:keep Two session-A defects are closed here rather than inherited (SPEC 6.4).
# sicko:keep A missing anchor median prints empty and its consumer prints a SKIP
# sicko:keep with a reason, never a -999% verdict, so a fire that starts with no
# sicko:keep carried-over cloud rows cannot fail a healthy boot. Every sampler
# sicko:keep series goes to its own per-boot file $OUT/pool-<label>-<salt>.csv, its
# sicko:keep name is printed on the CELL-END STATUS line, and after_cell_series
# sicko:keep refuses to close a fire whose series is missing or short. 0005A wrote
# sicko:keep one file per salt and every later boot overwrote it.
#
# Run: /home/gab/.local/share/toolsmith/tools/bin/ssh-detached-run \
#        --target vllm@10.0.3.245 --log <driver log> --timeout 7200 \
#        -- 'bash /home/vllm/stacks/qwen38-fn/benchmark-run/0005B-session-B.sh \
#             --fire 1'
# Modes: --step0 <dir> (no box: re-integrate a directory of pool CSVs),
#   --selftest (read-only look at the current boot), --cellstub (estimator, row
#   parse, gate and verdict math on fake data, no endpoint), --fire 1|2|3|4|5|all,
#   --boots <list> to subset R1..R6, P1, S1, P3.
#
# FIRE 5 (label P3, one arm P2048 boot, night 3): the n=3 completion of the deciding
#   set. Identity gates, then one accept_window content sanity on its own fresh salt
#   (205300), then the single cold C1 draw at 180910, the salt fire 3 voided, paired
#   against the fire-2 control R6.
# sicko:keep Fire 5 carries no quality suite and no n7 leg: both were settled on the P1
# sicko:keep boot, and one content sensitivity reported twice at one salt is a finding.

set -uo pipefail
PATH=/usr/local/bin:/usr/bin:/bin:$PATH

V=/home/vllm/stacks/qwen38-fn
PY=$V/vllm/.venv/bin/python
RUNDIR=${RUNDIR:-$V/benchmark-run}
BENCH=$RUNDIR/bench.py
TOOLS=$V/patchset/benchmark
BATTERY=$TOOLS/tool_call_battery.py
NEEDLES=$TOOLS/prefix_state_check.py
CAPTURE=$TOOLS/logprob_capture.py
QDIFF=$TOOLS/quality_diff.py
CORPUS=$RUNDIR/draft_corpus.jsonl
CLI=$V/bin/qwen38-fn
BASE=http://127.0.0.1:8000
SLOG=$V/logs/current.log
LAUNCH=$V/bin/run-server.sh
SERVE=$V/patchset/serve-4x-1m.sh
DROPIN=/home/vllm/.config/systemd/user/qwen38-fn.service.d
OUT=$V/logs/0005B
STATUS=$OUT/STATUS.log
ROWS=$OUT/rows.tsv

PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f
PROD_TREE=c76a5004b934ce65f77c42d2b7506f3047f755ca
CT_SHA=55caef5ca1239c1db87d42cf2cf589ac7f2900f1
CT_TREE=2245512fb58d04b6872d1a8eddb1ae04ddd5a1e4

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
QUAL_CAP=1200
DEEP_CAP=900

SALTS_C7=(167410 167411 167412)
SALTS_C1=(180910 180911 180912)
# sicko:keep The plan is a table, not index arithmetic, because R4 and R5 were drawn
# sicko:keep before a crash and already sit on 180911 and 180912: re-deriving the salt
# sicko:keep from the label number would re-draw a spent salt. Fire 3 pairs by salt,
# sicko:keep so the label order carries no measurement meaning.
BOOT_PLAN=("R1=n7:167410" "R2=n7:167411" "R3=n7:167412" "R4=c1:180911" "R5=c1:180912" "R6=c1:180910")
REF_BATTERY_SALT=152001
REF_DEPTH_TOKENS=4000
REF_DEEP_TOKENS=650000
REF_CAPTURE_DEPTHS=8200,16400,49152
REF_GREEDY_PROMPTS=24
REF_GREEDY_TOKENS=256

MIN_M_ARM=2048
NOOP_BASELINE=0.500
POOL_WANT=5340298
POOL_BAND=0.5
POOL_ARM_LO=-3.6
POOL_ARM_HI=-2.4
CYCLE_MIN_INTERVAL=10
CYCLE_MIN_CALLS=200
CYCLE_RATE_FLOOR_PCT=70
CLOUD_GATE_PCT=2.0
EFFECT_LO_PCT=3.0
EFFECT_HI_PCT=5.0
MIN_SERIES_ROWS_N7=40
MIN_SERIES_ROWS_C1=12
FIRE1_SOFT_CAP=2400

# Night 2 (fires 3 and 4). The arm boot re-draws the fire-2 control salts on
# purpose: the deciding C1 cells are paired by salt against R6, R4, R5, which is
# the SPEC 8.1 design, so the OPS-AGENT fresh-salt rule is waived for the paired
# timing cells and enforced for the census and the quality keys. The claim-site
# multiset below is SPEC 5.2's certified 147; a moved count means the arm is not
# the arm and the whole fire aborts before any draw is spent.
BOOT_PLAN+=("P1=c1:180910" "S1=census:205001")
ARM_CLAIM_COUNTS="3/14 33/128 36/138 36/138 39/151"
TAU_FLOOR=4.85
TAU_STOP=4.6
TAU_CONTROL=4.95
FIRE3_SOFT_CAP=3600
CENSUS_CTX=300000
CENSUS_SALT=205001
ACCWIN_SALT_A=205100
ACCWIN_SALT_B=205101
PAIRED_C1_SALTS="180910 180911 180912"
PAIRED_N7_SALT=167410
RPC_TIMEOUT_CENSUS=600000
SHIP_EFFECT_PCT=2.8
INT8_GEMM_RE='cutlass.*signed char|cutlass_scaled_mm|scaled_mm.*s8'
INT8_QUANT_RE='dynamic_scaled_int8_quant_kernel|scaled_int8_quant'

# Night 3 (fire 5): the n=3 completion. One arm-P boot, one content-sanity
# accept_window, then the single C1 draw at the salt fire 3 voided, paired against R6.
BOOT_PLAN+=("P3=c1:180910")
P3_SALT=180910
P3_CTL=R6
P3_ARM_LABEL=P3
ACCWIN_SALT_C=205300
FIRE5_SOFT_CAP=1500

case ${1:-} in
  --cellstub | --step0 | --reindex) ;;
  *) mkdir -p "$OUT" ;;
esac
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

# sicko:keep The launcher pins these variables on every boot, so only their values
# sicko:keep say what a boot runs. Canonical keys: arm, min_m, twin.
# sicko:keep QUANT_ENV_SRC redirects the read to a NUL-separated file, which is how
# sicko:keep --cellstub covers the mapping with no service.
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

grid_max() {
  printf '%s' "$1" \
    | grep -m1 -oE "decode_cudagraph_capture_request_sizes': \[[0-9, ]+\]" \
    | tr -d "a-zA-Z_':[] " | tr ',' '\n' | grep -E '^[0-9]+$' | sort -n | tail -1
}

spec_depth() {
  printf '%s' "$1" | grep -m1 -oE "'num_speculative_tokens': [0-9]+" | grep -oE '[0-9]+'
}

# g10 <boot-file>: max(capture grid) x (1 + num_speculative) < MIN_M. This is what
# proves a captured decode graph can never bake the int8 branch, and it survives
# someone raising max_num_seqs or the spec length later (SPEC 5.3).
g10() {
  local f=$1 slice gm sd rows
  slice=$(post_banner_slice)
  gm=$(grid_max "$slice"); sd=$(spec_depth "$slice")
  if [[ -z $gm || -z $sd ]]; then
    st G10 1 "grid=${gm:-absent} spec_depth=${sd:-absent}: the capture invariant cannot be read from the engine-args line"
    return 1
  fi
  rows=$(( gm * (sd + 1) ))
  if (( rows < MIN_M_ARM )); then
    st G10 0 "grid_max=$gm x (1+spec=$sd) = $rows rows < floor=$MIN_M_ARM: G10-OK, no captured decode graph reaches the branch"
    return 0
  fi
  st G10 1 "grid_max=$gm x (1+spec=$sd) = $rows rows >= floor=$MIN_M_ARM: G10-FAIL, a captured decode graph could bake the int8 branch"
  return 1
}

# integrate_cycle <csv> <running-target>: the SPEC 6.1 interval estimator over the
# 5 s pool series. The seed is the highest-generation-rate window; the interval
# grows both ways while every window holds the target residency, moves no prompt
# tokens, and stays at or above 70% of the seed rate. calls is the counter delta
# across the whole interval, so a window with no step of its own costs nothing.
# The sub-window median is a stability read at the series resolution, never a gate.
integrate_cycle() {
  awk -F, -v want="$2" -v ncalls="$PP_CALLS" -v minint="$CYCLE_MIN_INTERVAL" \
      -v mincalls="$CYCLE_MIN_CALLS" -v floor="$CYCLE_RATE_FLOOR_PCT" '
    NR > 1 {
      n++; t[n] = $1 + 0; r[n] = $2 + 0; g[n] = $4 + 0; p[n] = $5 + 0
      ic[n] = $9 + 0; z[n] = $11 + 0
    }
    END {
      if (n < 3) { print "int=- reason=series-too-short rows=" n; exit }
      for (i = 2; i <= n; i++) if (z[i] > 0) seen_zero = 1
      if (!seen_zero) { print "int=- reason=no-zero-step-counter"; exit }
      for (i = 2; i <= n; i++) {
        m++; dt[m] = t[i] - t[i - 1]
        dgen[m] = g[i] - g[i - 1]; dprop[m] = p[i] - p[i - 1]
        dcall[m] = (ic[i] - ic[i - 1]) + (z[i] - z[i - 1])
        run[m] = (r[i] == want && r[i - 1] == want)
        rate[m] = dt[m] > 0 ? dgen[m] / dt[m] : -1
      }
      seed = 0
      for (k = 1; k <= m; k++)
        if (run[k] && dprop[k] == 0 && rate[k] > 0 && (seed == 0 || rate[k] > rate[seed])) seed = k
      if (seed == 0) { print "int=- reason=no-plateau-window"; exit }
      keep = floor * rate[seed] / 100
      lo = seed; hi = seed
      while (lo - 1 >= 1 && run[lo - 1] && dprop[lo - 1] == 0 && rate[lo - 1] >= keep) lo--
      while (hi + 1 <= m && run[hi + 1] && dprop[hi + 1] == 0 && rate[hi + 1] >= keep) hi++
      span = t[hi + 1] - t[lo]
      calls = (ic[hi + 1] - ic[lo]) + (z[hi + 1] - z[lo])
      if (span < minint || calls < mincalls) {
        printf "int=- reason=below-floor span=%.1fs calls=%d need=%ss/%s\n", span, calls, minint, mincalls
        exit
      }
      nw = 0
      for (k = lo; k <= hi; k++) {
        if (dcall[k] > 0 && dt[k] > 0) est[++nw] = 1000 * ncalls * dt[k] / dcall[k]
      }
      for (i = 2; i <= nw; i++) { v = est[i]; for (j = i - 1; j >= 1 && est[j] > v; j--) est[j + 1] = est[j]; est[j + 1] = v }
      med = (nw == 0) ? -1 : (nw % 2 ? est[(nw + 1) / 2] : (est[nw / 2] + est[nw / 2 + 1]) / 2)
      printf "int=%.2f int_s=%.1f int_calls=%d int_windows=%d int_seed=%.1f int_sub=%s\n", \
        1000 * ncalls * span / calls, span, calls, hi - lo + 1, rate[seed], \
        (med < 0 ? "absent" : sprintf("%.2f", med))
    }' "$1"
}

# plateau_read <csv> <running-target> <counter 0|1>: the legacy single-window
# read. cycleC is the best of about six 5 s windows, which is an order statistic
# biased about 2.7% low; it stays in the row only so the 0005A cloud is readable.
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

# series_target <csv>: the residency the series plateaued at, so step 0 can read
# an archived 0005A series without being told whether it was a C7 or a C1 draw.
series_target() {
  awk -F, 'NR > 1 {
      if (have) {
        dt = $1 - pt; dp = $5 - pp; dg = $4 - pg
        if (dp == 0 && dt > 0 && dg > 0) dec[$2 + 0]++
      }
      pt = $1; pg = $4; pp = $5; have = 1
    }
    END {
      best = 0; want = 0
      for (r in dec) if (dec[r] > best) { best = dec[r]; want = r + 0 }
      printf "%d\n", want
    }' "$1"
}

# boot_check <out-file> <mode: prod|counter>: the G1 identity read. The capture
# grid and the spec depth come from the engine-args line, which is where G10
# needs them; /proc/<MainPID>/environ carries only the env.
boot_check() {
  local out=$1 mode=$2
  local slice zero_lines qenv foreign grid mns groups pool capture pn errs sd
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
  sd=$(spec_depth "$slice")
  mns=$(printf '%s\n' "$slice" | grep -oE "'max_num_seqs': [0-9]+" | tail -1)
  capture=$(tr '\r' '\n' <<<"$slice" \
    | grep -oE 'graphs \((FULL|PIECEWISE)\): 100%\|[^|]*\| [0-9]+/[0-9]+' \
    | sed -E 's/graphs \(([A-Z]+)\): 100%\|[^|]*\| /\1=/' | sort -u | tr '\n' ' ')
  groups=$(printf '%s\n' "$slice" | grep -m1 -oE 'kv cache group sizes \([0-9, ]+\)')
  pool=$(printf '%s\n' "$slice" | grep -m1 -oE 'GPU KV cache size: [0-9,]+ tokens' | grep -oE '[0-9,]+')
  pn=$(printf '%s\n' "$slice" | grep -c 'Route: /start_profile')
  errs=$(printf '%s\n' "$slice" | grep -c ' ERROR ')
  {
    echo "# session-B boot check $(now) mode=$mode $(bootmark)"
    pick 'V1 LLM engine \([^)]*\)' BANNER-MISSING
    echo "max_num_batched_tokens=$(printf '%s\n' "$slice" | grep -m1 -oE "'max_num_batched_tokens': [0-9]+" | grep -oE '[0-9]+$')"
    echo "pool_tokens=${pool:-none}"
    echo "max_num_seqs_line=${mns:-absent}"
    echo "decode_grid_line=${grid:-absent}"
    echo "num_speculative_tokens=${sd:-absent}"
    echo "group_sizes=${groups:-absent}"
    echo "capture_grid=${capture:-absent}"
    echo "zero_token_metric_lines=${zero_lines:-0}"
    echo "quant_env_state=${qenv}"
    echo "quant_arm_on=$(env_on "$qenv" arm)"
    echo "quant_min_m=$(env_value "$qenv" min_m)"
    echo "foreign_env_lines=${foreign:-0}"
    echo "profile_route_lines=${pn:-0}"
    echo "error_lines=${errs:-0}"
    echo "traceback_lines=$(printf '%s\n' "$slice" | grep -c 'Traceback')"
    echo "claim_line_lines=$(printf '%s\n' "$slice" | grep -c 'scored as W8A8 int8 via CUTLASS from batch M=')"
    echo "claim_line=$(printf '%s\n' "$slice" | grep -m1 -oE 'Dense bf16 linears scored as W8A8 int8 via CUTLASS from batch M=[0-9]+: [0-9]+ of [0-9]+')"
    echo "claim_sites=$(printf '%s\n' "$slice" \
      | grep -oE 'from batch M=[0-9]+: [0-9]+ of [0-9]+' \
      | sed -E 's/.*: ([0-9]+) of ([0-9]+)/\1\/\2/' | sort -t/ -k1,1n | tr '\n' ' ')"
    echo "t2_wiring_lines=$(printf '%s\n' "$slice" | grep -c 'tier T2')"
    echo "speculative_config=$(printf '%s\n' "$slice" | grep -m1 -oE "speculative_config[^)]{0,60}")"
    echo "capture_grid_max=$(grid_max "$slice")"
  } > "$out" 2>&1
  st BOOT-CHECK-$(basename "$out" .txt) 0 "file=$out pool=${pool:-?} mns=${mns:-?} spec_depth=${sd:-?} grid=$(grid_max "$slice") groups=${groups:-?} capture=[${capture:-?}] zero=$zero_lines qenv=$qenv profile=$pn err=$errs"
}

# gate <boot-file> <mode>
gate() {
  local f=$1 mode=$2
  local zl qenv armf foreign pn errs tb pool mns groups claim_lines claim_m t2w
  zl=$(grep -oE 'zero_token_metric_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  qenv=$(grep -m1 -oE 'quant_env_state=.*' "$f" | sed 's/^quant_env_state=//')
  armf=$(grep -m1 -oE 'quant_arm_on=[0-9]+' "$f" | cut -d= -f2)
  foreign=$(grep -oE 'foreign_env_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pn=$(grep -oE 'profile_route_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  errs=$(grep -oE 'error_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  tb=$(grep -oE 'traceback_lines=[0-9]+' "$f" | head -1 | cut -d= -f2)
  pool=$(num "$(grep -m1 -oE 'pool_tokens=[0-9,]+' "$f" | cut -d= -f2)")
  mns=$(grep -m1 -oE 'max_num_seqs_line=.*' "$f" | grep -oE '[0-9]+$')
  groups=$(grep -m1 -oE 'group_sizes=.*' "$f" | sed 's/^group_sizes=//')
  claim_lines=$(grep -m1 -oE 'claim_line_lines=[0-9]+' "$f" | cut -d= -f2)
  claim_m=$(grep -m1 -oE 'claim_line=.*' "$f" | grep -oE 'M=[0-9]+' | cut -d= -f2)
  t2w=$(grep -m1 -oE 't2_wiring_lines=[0-9]+' "$f" | cut -d= -f2)
  local arm_want=0
  [[ $mode == arm-p* ]] && arm_want=1
  if (( ${foreign:-0} != 0 )); then
    st GATE-FAIL 1 "$f: a foreign experiment env is set (align/probe/draft/lmhead)"; return 1
  fi
  if [[ $mode == *census* ]]; then
    if (( ${pn:-0} == 0 )); then
      st GATE-FAIL 1 "$f: a census boot must carry the /start_profile route (PROF=1); the profiler did not arm"; return 1
    fi
  elif (( ${pn:-0} != 0 )); then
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
  if (( ${armf:-0} != arm_want )); then
    st GATE-FAIL 1 "$f: $mode boot reads [$qenv], wants arm=$arm_want"; return 1
  fi
  if (( arm_want == 0 )) && (( ${claim_lines:-0} != 0 )); then
    st GATE-FAIL 1 "$f: $mode must not print a W8A8 claim line"; return 1
  fi
  if (( arm_want == 1 )); then
    if (( ${claim_lines:-0} != 5 )); then
      st GATE-FAIL 1 "$f: $arm_want boot printed $claim_lines claim lines, wants the five enable sites"; return 1
    fi
    if [[ ${claim_m:-none} != "$MIN_M_ARM" ]]; then
      st GATE-FAIL 1 "$f: the claim line reads M=${claim_m:-none}, wants the $MIN_M_ARM floor (SPEC 1: a min_m=1 boot is the rejected 0005 arm)"; return 1
    fi
    local sites want_sites
    sites=$(grep -m1 -oE 'claim_sites=.*' "$f" | sed 's/^claim_sites=//; s/ *$//')
    want_sites="$ARM_CLAIM_COUNTS"
    if [[ -n $sites && $sites != "$want_sites" ]]; then
      st GATE-FAIL 1 "$f: the claim sites read [$sites], SPEC 5.2 certifies [$want_sites]: a moved count means the arm is not the arm"; return 1
    fi
    st CLAIM-SITES 0 "sites=[${sites:-none}] want=[$want_sites] match=$([[ -n $sites && $sites == "$want_sites" ]] && echo exact || echo absent)"
  fi
  if (( ${t2w:-0} != 0 )); then
    st GATE-FAIL 1 "$f: a tier T2 line is present; the wrong bundle was deployed (SPEC 1)"; return 1
  fi
  if [[ ${mns:-none} != 8 ]]; then
    st GATE-FAIL 1 "$f: $mode boot reads max_num_seqs=$mns, wants 8 (shipped launch config)"; return 1
  fi
  if [[ $(grep -m1 -oE "max_num_batched_tokens=[0-9]+" "$f" | cut -d= -f2) != 9728 ]]; then
    st GATE-FAIL 1 "$f: max_num_batched_tokens is not 9728"; return 1
  fi
  if ! grep -q "method': 'mtp'" "$f" && ! grep -q "method='mtp'" "$f"; then
    st GATE-FAIL 1 "$f: speculative method is not mtp: $(grep -m1 speculative "$f")"; return 1
  fi
  if [[ -z $pool ]]; then
    st GATE-FAIL 1 "$f: no pool line"; return 1
  fi
  pool_gate "$f" "$pool" "$mode" "$groups" || return 1
  st GATE-OK 0 "$f: mode=$mode mns=$mns pool=$pool zero_lines=${zl:-0} qenv=[${qenv:-}] claim_lines=${claim_lines:-0} err=0"
  return 0
}

# pool_gate: 0005 SPEC 5.9 set -0.5% for an arm that builds no caches it uses.
# A correct arm-P boot moves the pool by -3.1% (SPEC 3.4: 2.832 GB of int8 weight
# beside the bf16 copy), so the arm mode reads the re-based band and the control
# modes keep the 0005 band.
pool_gate() {
  local f=$1 pool=$2 mode=$3 groups=$4 move verdict lo hi band
  if [[ $mode == arm-p* ]]; then lo=$POOL_ARM_LO; hi=$POOL_ARM_HI; band="arm (SPEC 5.4 override)"
  else lo=-$POOL_BAND; hi=0; band="control"; fi
  move=$(awk -v p="$pool" -v w="$POOL_WANT" 'BEGIN { printf "%.3f", (p - w) * 100 / w }')
  verdict=$(awk -v m="$move" -v lo="$lo" -v hi="$hi" 'BEGIN { print (m >= lo && m <= hi) ? "IN" : "OUT" }')
  st POOL-$mode 0 "pool=$pool move_vs_recorded=${move}% band=$band[$lo%..$hi%] verdict=$verdict groups=[$groups]"
  [[ $verdict == IN ]] || { st GATE-WARN 1 "$f: pool moved ${move}% outside the $lo%..$hi% band"; return 1; }
  return 0
}

DEPLOYING=0
RESTORED=0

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
SERIES_OK=()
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

# after_cell_series <label> <shape> <rows>: the SPEC 6.4 archive guard. 0005A
# closed its fires with no per-boot series, which deleted every later re-analysis
# path, so a fire that did not archive its series does not close.
after_cell_series() {
  local label=$1 shape=$2 rows=$3 want=$MIN_SERIES_ROWS_N7 csv
  [[ $shape == c1* ]] && want=$MIN_SERIES_ROWS_C1
  csv=$OUT/pool-$label-$4.csv
  if [[ ! -s $csv ]]; then
    st SERIES-$label 1 "missing $csv: the fire cannot close"
    return 1
  fi
  if (( rows < want )); then
    st SERIES-$label 1 "$csv holds $rows rows, wants $want: the interval test has nothing to integrate"
    return 1
  fi
  SERIES_OK+=("$csv")
  st SERIES-$label 0 "$csv rows=$rows shape=$shape"
  return 0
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

plat_val() {
  printf '%s' "$2" | grep -oE "$1=[0-9.]+" | head -1 | cut -d= -f2
}

# cycle_ms <plateau> <counter 0|1>: the deciding read is the integrated one.
# cycleC is the legacy order statistic; cycle2 is the no-counter fallback.
cycle_ms() {
  local plat=$1 hasz=$2 c
  if (( hasz == 1 )); then
    c=$(plat_val cycleC "$plat")
    [[ -n $c ]] && { printf '%s' "$c"; return; }
  fi
  plat_val cycle2 "$plat"
}

cycle_int_val() {
  local v
  v=$(plat_val int "$1")
  [[ -n $v ]] && printf '%s' "$v" || printf -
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

# bench.py now prints 16 table columns: the 15 of 0005A plus cycle int ms.
emit_row() {
  local label=$1 salt=$2 mode=$3 shape=$4 clog=$5 extra=$6 line
  line=$(grep -E '^\| *[0-9.]+ *\| *[0-9]+ *\|' "$clog" | tail -1)
  [[ -z $line ]] && { st ROW-MISSING-$label 1 "no table row in $clog"; return 1; }
  local want_col row_col
  want_col=$(awk -F'\t' 'NR == 1 { print NF; exit }' "$ROWS")
  row_col=$(( 4 + 16 + $(printf '%s' "$extra" | awk -F'\t' '{ print NF }') ))
  if (( row_col != want_col )); then
    st ROW-WIDTH-$label 1 "the row carries $row_col columns and $ROWS has $want_col; the row is not written"
    return 1
  fi
  {
    printf '%s\t%s\t%s\t%s\t' "$label" "$salt" "$mode" "$shape"
    printf '%s\n' "$line" | tr -d '|' | awk '{ for (i = 1; i <= 16; i++) printf "%s\t", $i }'
    printf '%s\n' "$extra"
  } >> "$ROWS"
  st ROW-$label 0 "$line"
}

# cell_flags <bench-log> <bootmark-same> <plateau>: the SPEC 4.3 abort rules
# readable from a cell, plus bg and preempts from the bench row. A missing
# integrated interval is not an abort here: the draw keeps its TTFT claim and
# loses only its cycle claim, which the CYCLE-INT STATUS line records.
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
  local cint jint jspan jcalls
  clog=$OUT/$shape-$label-$salt.log
  jlog=$OUT/cell-$label-$salt.json
  csv=$OUT/pool-$label-$salt.csv
  read -r r0 w0 g0 p0 u0 e0 c0 i0 s0 z0 <<< "$(snap)"
  bmsame=$(bootmark)
  st CELL-START-$label-$salt 0 "$bmsame mode=$mode shape=$shape fills=$fills conc=$conc dec=$dec iters0=$i0 zero0=$z0 log=$clog csv=$csv"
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
  cint=$(integrate_cycle "$csv" "$conc")
  cms=$(cycle_ms "$plat" "$hasz")
  res=$(residency "$csv" "$conc")
  if [[ $bmsame == "$(bootmark)" ]]; then bmsame=yes; else bmsame=NO-RESTARTED; fi
  flags=$(cell_flags "$clog" "$bmsame" "$plat")
  [[ $flags == ok ]] || st CELL-VOID-$label-$salt 1 "$flags (SPEC 4.3: the row stays in rows.tsv, marked)"
  # The two integrated routes must agree: bench.py diffs the 0.5 s step counters
  # over the stream-overlap window, this reader diffs the 5 s series over its own
  # seed-extended interval. A gap wider than a few percent is a broken detector.
  jint=$(grep -oE '"cycle_int_ms": [0-9.]+' "$jlog" 2>/dev/null | tail -1 | grep -oE '[0-9.]+$')
  jspan=$(grep -oE '"cycle_int_interval_s": [0-9.]+' "$jlog" 2>/dev/null | tail -1 | grep -oE '[0-9.]+$')
  jcalls=$(grep -oE '"cycle_int_calls": [0-9.]+' "$jlog" 2>/dev/null | tail -1 | grep -oE '[0-9.]+$' | cut -d. -f1)
  st CYCLE-INT-$label-$salt "$([[ $(cycle_int_val "$cint") == - ]] && echo 1 || echo 0)" \
    "route[csv=$(printf '%s' "$cint") bench_ms=${jint:-absent} bench_s=${jspan:-absent} bench_calls=${jcalls:-absent}] legacy_cycleC=$(plat_val cycleC "$plat")"
  st CELL-END-$label-$salt $rc "t=${dt}s json=$([[ -s $jlog ]] && echo yes || echo no) maxrun=$maxrun peak_usage=$peaku nsamp=$nsamp bootmark_same=$bmsame dzero=$dzero dforwards=$diters whole_cell_calls_per_s=$cps noop_share=$share real_share=$real cycle_cell=$cycle cycle_ms=${cms:-absent} cycle_int_ms=$(cycle_int_val "$cint") dgen=$dgen dprompt=$dprompt dcached=$dcached dpreempt=$dpreempt usage1=$u1 csv=$csv flags=$flags plateau[$plat] interval[$cint]"
  st TEL-$label-$salt 0 "$(grep -m1 'tel=' "$clog" | tr -s ' ')"
  cadence_note "$label" "$plat" "$shape"
  after_cell_series "$label" "$shape" "$nsamp" "$salt" \
    || st CELL-SERIES-$label-$salt 1 "the series guard failed; this draw cannot be re-integrated"
  emit_row "$label" "$salt" "$mode" "$shape" "$clog" \
    "$(printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s' \
        "$dzero" "$diters" "$cps" "$share" "$real" "$cycle" "$maxrun" "$bmsame" \
        "${cms:-absent}" "$(plat_val tok_per_cycle "$plat")" "$(plat_val gen "$plat")" \
        "$(grep -m1 -oE 'pool_tokens=[0-9,]+' "$OUT/boot-$label.txt" 2>/dev/null | cut -d= -f2)" \
        "$(cycle_int_val "$cint")" "$(plat_val int_s "$cint")" "$(plat_val int_calls "$cint")" \
        "${jint:-absent}" "$flags" "$res" "$plat" "$cint")"
  return $rc
}

# battery <label> <salt> <n> <extra flags...>: G3 on the nine families. rc=1 is a
# stop, and the G-FLAG line names how many families could have entered the int8
# branch at the arm floor, because eight of nine build prompts under 512 tokens
# and a clean 27/27 there is not branch coverage (SPEC 6.2, the 10-26 gap).
battery() {
  local label=$1 salt=$2 n=$3; shift 3
  local rc log ok tot fams
  log=$OUT/battery-$label.log
  idle_gate pre-battery-$label 120 || st GATE-WARN 1 "not idle before the $label battery"
  st BATTERY-START-$label 0 "salt=$salt n=$n flags[$*] cap=${QUAL_CAP}s log=$log"
  timeout -k 30 "$QUAL_CAP" "$PY" "$BATTERY" --base-url "$BASE" --salt "$salt" \
    --n "$n" --min-valid 100 --stream "$@" > "$log" 2>&1
  rc=$?
  ok=$(grep -m1 -oE 'valid tool-call rate: [0-9]+/[0-9]+' "$log" | grep -oE '[0-9]+/[0-9]+' | cut -d/ -f1)
  tot=$(grep -m1 -oE 'valid tool-call rate: [0-9]+/[0-9]+' "$log" | grep -oE '[0-9]+/[0-9]+' | cut -d/ -f2)
  fams=$(grep -cE '^ +[a-z_]+ +[0-9]+/[0-9]+' "$log")
  st BATTERY-END-$label $rc "ok=${ok:-?}/${tot:-?} families=$fams rc=$rc log=$log"
  grep -E '^ +[a-z_]+ +[0-9]+/[0-9]+' "$log" | sed 's/^ */  family /' >> "$STATUS"
  if (( rc == 124 || rc == 137 )); then
    st BATTERY-TIMEOUT-$label 1 "the battery hit its ${QUAL_CAP}s cap; this is an instrument miss, not a quality result"
    return 124
  fi
  return $rc
}

# battery_step <label> <salt> <n> [flags]: the budget guard, and the split between
# an instrument miss (the timeout exit) and a quality result. The battery exits 1
# only below --min-valid, so rc 1 is a family failing on the shipped tree itself,
# which is the headline case of SPEC 8, not a miss. It moves the caller's rc and
# qual through dynamic scope. SOFT_CAP is set per fire: the reference fire spends
# its batteries first, the arm fire spends gates and a boot before them.
battery_step() {
  local label=$1; shift
  if fire_over "${SOFT_CAP:-$FIRE1_SOFT_CAP}" "battery-$label"; then rc=1; return 0; fi
  battery "$label" "$@"
  local brc=$?
  if (( brc == 1 )) && battery_confirm "$label" "$@"; then
    brc=0
  fi
  case $brc in
    0) ;;
    1) qual=1; st QUALITY-FAIL-$label 1 "the shipped battery exited below min-valid 100" ;;
    *) rc=1; st BATTERY-MISS-$label 1 "the battery did not complete; the floor for $label is not recorded" ;;
  esac
}

# sicko:keep apply() takes the int8 branch only at x.shape[0] >= MIN_M and falls through to the bf16 GEMM below it (dense_w8a8.py), and --deep-tokens rewrites only the long_context filler, so every other family is unreachable by the arm.
BATTERY_FLOOR_FAMILIES="long_context"
battery_confirm() {
  local label=$1; shift
  local log=$OUT/battery-$label.log f fams rc2 ok tot
  fams=$(grep -E '^ +[a-z_]+ +[0-9]+/[0-9]+' "$log" | awk '{split($2,a,"/"); if (a[1] != a[2]) print $1}')
  [[ -z ${fams// } ]] && { st BATTERY-CONFIRM-$label 1 "rc=1 with no failing family line parsed; the abort stands"; return 1; }
  for f in $fams; do
    [[ " $BATTERY_FLOOR_FAMILIES " == *" $f "* ]] && { st BATTERY-ATFLOOR-$label 1 "family=$f reaches the $MIN_M_ARM-token floor: the failure is arm-attributable, the abort stands"; return 1; }
  done
  st BATTERY-SUBFLOOR-$label 0 "failing families[$fams] stay under the $MIN_M_ARM-token floor where apply() takes the bf16 branch: re-drawing once to test reproduction"
  battery "$label" "$@"
  rc2=$?
  ok=$(grep -m1 -oE 'valid tool-call rate: [0-9]+/[0-9]+' "$log" | grep -oE '[0-9]+/[0-9]+' | cut -d/ -f1)
  tot=$(grep -m1 -oE 'valid tool-call rate: [0-9]+/[0-9]+' "$log" | grep -oE '[0-9]+/[0-9]+' | cut -d/ -f2)
  if (( rc2 == 0 )); then
    st BATTERY-NONREPRO-$label 0 "$label passed the re-draw (${ok:-?}/${tot:-?}): the first read was the truncation lottery, not an arm quality result"
    return 0
  fi
  st BATTERY-REPRO-$label 1 "$label failed twice (re-draw ${ok:-?}/${tot:-?}): a reproducing failure is a quality result whatever the depth"
  return 1
}

g_flag() {
  local gate=$1 floor=$2; shift 2
  st G-FLAG-$gate 0 "$* floor=$MIN_M_ARM: gates under the arm floor certify content, not the int8 branch (SPEC 6.2); $gate reads against the $floor reference"
}

# capture <label> <out> <extra flags...>: G7 and G8. --depths puts the fingerprint
# on prompts that cross the arm floor, and the greedy panel is the same tool with
# the tail flags, so the two routes share one fixed flag set.
capture() {
  local label=$1 out=$2; shift 2
  local rc log
  log=$OUT/capture-$label.log
  idle_gate pre-capture-$label 120 || st GATE-WARN 1 "not idle before the $label capture"
  st CAPTURE-START-$label 0 "out=$out flags[$*] cap=${DEEP_CAP}s log=$log"
  timeout -k 30 "$DEEP_CAP" "$PY" "$CAPTURE" --base-url "$BASE" --corpus "$CORPUS" \
    --out "$out" --label "$label" "$@" > "$log" 2>&1
  rc=$?
  st CAPTURE-END-$label $rc "rc=$rc rows=$(wc -l < "$out" 2>/dev/null || echo 0) log=$log $(grep -m1 -oE 'depth [0-9]+: [0-9]+ prompt tokens' "$log" | tail -1)"
  return $rc
}

# greedy_panel <label>: G8, 24 fixed corpus prompts, temperature 0, 256 tokens.
greedy_panel() {
  local label=$1 rc
  timeout -k 30 "$QUAL_CAP" "$PY" "$CAPTURE" --base-url "$BASE" --corpus "$CORPUS" \
    --out "$OUT/greedy-$label.jsonl" --label "$label" --windows 0 \
    --tail-prompts "$REF_GREEDY_PROMPTS" --tail-tokens "$REF_GREEDY_TOKENS" \
    > "$OUT/greedy-$label.log" 2>&1
  rc=$?
  st GREEDY-$label $rc "rc=$rc prompts=$REF_GREEDY_PROMPTS tokens=$REF_GREEDY_TOKENS temperature=0 out=$OUT/greedy-$label.jsonl"
  return $rc
}

needles() {
  local label=$1 rc log okv badv
  log=$OUT/needles-$label.log
  idle_gate pre-needles-$label 120 || st GATE-WARN 1 "not idle before needles $label"
  timeout -k 30 "$QUAL_CAP" "$PY" "$NEEDLES" --base-url "$BASE" \
    --depth 20000 --trials 3 --sessions 4 > "$log" 2>&1
  rc=$?
  okv=$(grep -c 'needles_ok=True' "$log"); badv=$(grep -c 'needles_ok=False' "$log")
  st NEEDLES-$label $rc "ok=$okv bad=$badv want_ok=9 baseline=$(grep -m1 -oE 'cold baseline: [0-9]+/[0-9]+' "$log") verdict=$(grep -m1 'VERDICT' "$log" | sed 's/^ *//')"
  return $rc
}

dropin_write() {
  mkdir -p "$DROPIN" || return 1
  cat > "$DROPIN/0005b-arm-p.conf" <<'CONF'
[Service]
Environment=VLLM_QWEN4EXP_DENSE_W8A8=1
Environment=VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=2048
CONF
  systemctl --user daemon-reload
  st DROPIN-WRITE $? "file=$DROPIN/0005b-arm-p.conf unit_env=$(systemctl --user show --value -p Environment qwen38-fn.service)"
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

on_exit() {
  local rc=$?
  (( SAMPLER_PID != 0 )) && kill "$SAMPLER_PID" 2>/dev/null
  (( CELL_PID != 0 )) && kill "$CELL_PID" 2>/dev/null
  if (( ${#SERIES_OK[@]} > 0 )); then
    st SERIES-ARCHIVE 0 "${#SERIES_OK[@]} per-boot series on disk: ${SERIES_OK[*]}"
  fi
  st EXIT $rc "session-B left off here; see $STATUS"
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
  printf 'label\tsalt\tmode\tshape\tfill\tconc\teach\tttft\tttft95\twall\tin\tout\twin\tsust\tacc\tpreempt\tmatch\taccwin\tbg\tcycle_int_ms\tdzero\tdforwards\tcalls_per_s\tnoop_share\treal_share\tcycle_cell\tmaxrun\tbmsame\tcycle_ms\ttok_per_cycle\tgen_per_s\tpool_tokens\tint_ms\tint_s\tint_calls\tbench_int_ms\tflags\tresidency\tplateau\tinterval\n'
}

# anchor_median <column-name> <shape> [label-regex]: median over the R-series rows
# already in rows.tsv. Empty output means no cloud yet, and every consumer prints a
# SKIP rather than reading a sentinel as a number (SPEC 6.4, session-A defect 2).
anchor_median() {
  local key=$1 shape=$2 pat=${3:-^R[1-6]$} col
  case $key in
    calls_per_s) key=calls ;;
    noop_share) key=noop_share ;;
    cycle_ms) key=cycleC ;;
    cycle_int_ms) key=int ;;
    tok_per_cycle) key=tok_per_cycle ;;
  esac
  awk -F'\t' -v k="$key" -v sh="$shape" -v pat="$pat" '
    function pval(s, key2,  m) {
      if (match(s, key2 "=[0-9.]+")) return substr(s, RSTART + length(key2) + 1, RLENGTH - length(key2) - 1) + 0
      return ""
    }
    NR > 1 && $1 ~ pat && $4 == sh && $37 == "ok" {
      v = (k == "int") ? $33 : pval($39, k)
      if (v != "") a[++n] = v
    }
    END {
      if (n == 0) { exit }
      for (i = 2; i <= n; i++) { t = a[i]; for (j = i - 1; j >= 1 && a[j] > t; j--) a[j+1] = a[j]; a[j+1] = t }
      if (n % 2) printf "%.4f", a[(n+1)/2]; else printf "%.4f", (a[n/2] + a[n/2+1]) / 2
    }' "$ROWS" 2>/dev/null
}

# cloud_spread <metric> <shape>: the re-anchor verdict. n, median, lo, hi, spread
# and the minimum claimable effect, which is half the 95% bootstrap CI of the
# median. With three draws the CI is the interval between the two extremes, so the
# printed floor is what an arm can be claimed against, not a guess.
cloud_spread() {
  local metric=$1 shape=$2 col
  col=$(case $metric in
    cycle_int_ms) echo 33 ;; cycle_ms) echo 29 ;; ttft) echo 8 ;; in) echo 11 ;;
    accwin) echo 18 ;; tok_per_cycle) echo 30 ;; noop_share) echo 24 ;;
    *) echo 0 ;;
  esac)
  awk -F'\t' -v c="$col" -v sh="$shape" '
    function num(x) { gsub(/,/, "", x); return x + 0 }
    NR > 1 && $4 == sh && $37 == "ok" && $c + 0 > 0 { a[++n] = num($c) }
    END {
      if (n < 2) { printf "n=%d no-cloud\n", n; exit }
      for (i = 2; i <= n; i++) { t = a[i]; for (j = i - 1; j >= 1 && a[j] > t; j--) a[j+1] = a[j]; a[j+1] = t }
      med = (n % 2) ? a[(n+1)/2] : (a[n/2] + a[n/2+1]) / 2
      lo = a[1]; hi = a[n]
      half = (n == 2) ? (hi - lo) / 2 : (hi - lo) / 2
      printf "n=%d median=%.3f lo=%.3f hi=%.3f spread=%.2f%% ci_half=%.2f%% min_claimable=%.2f%%\n", \
        n, med, lo, hi, (hi - lo) * 100 / med, half * 100 / med, 2 * half * 100 / med
    }' "$ROWS" 2>/dev/null
}

kill_switch() {
  local out
  out=$(cloud_spread "${1:-cycle_int_ms}" n7)
  if [[ $out == *no-cloud* ]]; then
    st KILL-SWITCH 1 "no R-series n7 rows in $ROWS; the cloud cannot be measured"
    return 1
  fi
  local spread
  spread=$(printf '%s' "$out" | grep -oE 'spread=[0-9.]+' | cut -d= -f2)
  local verdict=0
  awk -v s="$spread" -v g="$CLOUD_GATE_PCT" 'BEGIN { exit !(s > g) }' && verdict=1
  st KILL-SWITCH $verdict "metric=${1:-cycle_int_ms} gate=${CLOUD_GATE_PCT}% $out"
  (( verdict == 0 ))
}

# step0_sigma <tsv> <out>: the published step-0 product. Per shape it reports the
# integrated cloud (median, bootstrap CI, spread) and the single-sample cloud over
# the same series, so the instrument fix is measured on archived data, and the
# same-config coverage of that cloud is named because the 0005A per-boot series
# were overwritten into one file per salt.
step0_sigma() {
  local tsv=$1 out=$2 note=${3:-}
  {
    printf '{\n  "source": "step 0 re-integration of archived pool series (no box minutes)",\n  "series": "%s",\n  "coverage_note": "%s",\n  "attribution": {"167402": "A1 arm1 identity boot (labelled file)", "180901": "the last counter C1 draw, B5-c1 by STATUS mtime", "167401": "the shipped B7 draw, no step counter, not integrable", "167333": "0004 session 4 T4 counter boot", "167334": "0004 session 4 T5 probe boot", "167341": "0004 session 5 U2 arm B boot"},\n  "shapes": {\n' "$tsv" "$note"
    local first=1 shape vals spread
    for shape in c7 c1; do
      vals=$(awk -F'\t' -v sh="$shape" 'NR > 1 && $3 == sh && $6 != "-" && $6 + 0 > 0 { printf "%s ", $6 }' "$tsv")
      [[ -z ${vals// } ]] && continue
      local ci med lo hi n half mde bias legacy
      ci=$(bootstrap_ci "$vals" 167410); read -r n med lo hi <<< "$ci"
      half=$(awk -v l="$lo" -v h="$hi" -v m="$med" 'BEGIN { printf "%.3f", (h - l) / 2 / m * 100 }')
      mde=$(awk -v l="$lo" -v h="$hi" -v m="$med" 'BEGIN { printf "%.3f", (h - l) / m * 100 }')
      spread=$(awk -v v="$vals" 'BEGIN { n = split(v, a, " "); lo = a[1]; hi = a[1]; s = 0
        for (i = 1; i <= n; i++) { if (a[i] < lo) lo = a[i]; if (a[i] > hi) hi = a[i]; s += a[i] }
        printf "%.3f", (hi - lo) / (s / n) * 100 }')
      bias=$(awk -F'\t' -v sh="$shape" 'NR > 1 && $3 == sh && $16 != "n/a" { gsub("%", "", $16); s += $16; n++ } END { if (n) printf "%.2f", s / n; else print "n/a" }' "$tsv")
      legacy=$(awk -F'\t' -v sh="$shape" 'NR > 1 && $3 == sh && $16 != "n/a" { printf "%s ", $11 }' "$tsv")
      salts=$(awk -F'\t' -v sh="$shape" 'NR > 1 && $3 == sh && $6 != "-" && $6 + 0 > 0 { printf "%s ", $2 }' "$tsv")
      (( first == 0 )) && printf ',\n'
      first=0
      printf '    "%s": {"n": %s, "salts": [%s], "integrated_ms": [%s], "median_ms": %s, "ci95_ms": [%s, %s], "ci_half_width_pct": %s, "min_claimable_effect_pct": %s, "spread_pct": %s, "single_sample_ms": [%s], "mean_single_sample_bias_pct": %s}' \
        "$shape" "$n" "$(printf '%s' "${salts% }" | tr ' ' ',')" \
        "$(printf '%s' "${vals% }" | tr ' ' ',')" "$med" "$lo" "$hi" "$half" "$mde" "$spread" \
        "$(printf '%s' "${legacy% }" | tr ' ' ',')" "$bias"
    done
    printf '\n  }\n}\n'
  } > "$out"
}

# bootstrap_ci <values separated by spaces>: 10,000-resample bootstrap of the
# median, deterministic seed, printed as boot_median lo hi. Same estimator the
# 0005A analyzer used, so a session-A and a session-B CI read alike.
bootstrap_ci() {
  awk -v vals="$1" -v seed0="${2:-167410}" 'BEGIN {
    n = split(vals, a, " ")
    if (n < 2) { printf "%d absent absent absent\n", n; exit }
    R = 10000; seed = seed0
    for (k = 1; k <= R; k++) {
      delete b
      for (i = 1; i <= n; i++) {
        seed = (seed * 1103515245 + 12345) % 2147483648
        b[(int(seed / 65536) % n) + 1] += 1
      }
      m = 0
      for (i = 1; i <= n; i++) for (j = 1; j <= b[i]; j++) c[++m] = a[i]
      for (i = 2; i <= m; i++) { v = c[i]; for (j = i - 1; j >= 1 && c[j] > v; j--) c[j+1] = c[j]; c[j+1] = v }
      med[k] = (m % 2) ? c[(m + 1) / 2] : (c[m / 2] + c[m / 2 + 1]) / 2
    }
    for (i = 2; i <= R; i++) { v = med[i]; for (j = i - 1; j >= 1 && med[j] > v; j--) med[j+1] = med[j]; med[j+1] = v }
    printf "%d %.4f %.4f %.4f\n", n, med[int(0.5 * R)], med[int(0.025 * R)], med[int(0.975 * R)]
  }'
}

# write_sigma <rows-file> <out-json> <label-regex> <source-note>: per-metric
# integrated CIs. The legacy single-sample cloud is written beside it so the
# instrument fix is measured, not claimed.
write_sigma() {
  local rows=$1 out=$2 pat=$3 note=$4
  {
    printf '{\n  "source": "%s",\n  "rows": "%s",\n  "labels": "%s",\n  "column_map": "33=interval route over the 5 s pool series, 36=bench route over the 0.5 s series, 29=legacy best-window cycleC",\n  "metrics": {\n' \
      "$note" "$rows" "$pat"
    local first=1 shape pair metric col vals ci m_n med lo hi sp half mde legacy_csv
    for shape in n7 c1; do
      for pair in "cycle_int_ms 33" "cycle_int_ms_bench 36" "cycle_ms_legacy_cycleC 29" \
                  "ttft 8" "wall 10" "in 11" "accwin 18" "acc 15" "tok_per_cycle 30" "noop_share 24"; do
        set -- $pair; metric=$1; col=$2
        vals=$(awk -F'\t' -v c="$col" -v sh="$shape" -v pat="$pat" '
          function num(x) { gsub(/,/, "", x); return x + 0 }
          NR > 1 && $1 ~ pat && $4 == sh && $37 == "ok" && $c ~ /^[0-9,.]+$/ { printf "%s ", num($c) }' "$rows")
        [[ -z ${vals// } ]] && continue
        ci=$(bootstrap_ci "$vals" 167410)
        read -r m_n med lo hi <<< "$ci"
        sp=$(awk -v v="$vals" 'BEGIN { n = split(v, a, " "); lo = a[1]; hi = a[1]; s = 0
          for (i = 1; i <= n; i++) { if (a[i] < lo) lo = a[i]; if (a[i] > hi) hi = a[i]; s += a[i] }
          printf "%.4f", (hi - lo) / (s / n) * 100 }')
        med=$(awk -v v="$vals" 'BEGIN { n = split(v, a, " "); for (i = 2; i <= n; i++) { t = a[i]; for (j = i - 1; j >= 1 && a[j] > t; j--) a[j+1] = a[j]; a[j+1] = t }
          printf "%.4f", (n % 2) ? a[(n+1)/2] : (a[n/2] + a[n/2+1]) / 2 }')
        half=null; mde=null
        if [[ $m_n -ge 2 ]]; then
          half=$(awk -v l="$lo" -v h="$hi" -v m="$med" 'BEGIN { printf "%.3f", (h - l) / 2 / m * 100 }')
          mde=$(awk -v l="$lo" -v h="$hi" -v m="$med" 'BEGIN { printf "%.3f", (h - l) / m * 100 }')
        else
          lo=null; hi=null
        fi
        (( first == 0 )) && printf ',\n'
        first=0
        printf '    "%s.%s": {"n": %s, "values": [%s], "median": %s, "ci95": [%s, %s], "ci_half_width_pct": %s, "min_claimable_effect_pct": %s, "spread_pct": %s}' \
          "$shape" "$metric" "$m_n" "$(printf '%s' "${vals% }" | tr ' ' ',')" "$med" "$lo" "$hi" "$half" "$mde" "$sp"
      done
    done
    printf '\n  }\n}\n'
  } > "$out"
}

if [[ ${1:-} == --step0 ]]; then
  DIR=${2:-.}
  OUTSTEP=${3:-$DIR}
  STATUS=${OUTSTEP%/}/STATUS-step0.log
  TSV=${OUTSTEP%/}/step0-integrated.tsv
  st STEP0 0 "re-integrating $DIR/pool-*.csv; nothing here touches the box"
  printf 'label\tsalt\tshape\ttarget\trows\tint_ms\tint_s\tint_calls\tint_windows\tint_sub\tcycleC_single\tcycle2_nocounter\tgen_per_s\tnoop_share\tcalls_per_s\tbias_pct\n' > "$TSV"
  for csv in "$DIR"/pool-*.csv; do
    [[ -f $csv ]] || continue
    name=$(basename "$csv" .csv); name=${name#pool-}
    label=${name%-*}; salt=${name##*-}
    [[ $label == "$salt" ]] && label=unknown
    target=$(series_target "$csv")
    cint=$(integrate_cycle "$csv" "$target")
    plat=$(plateau_read "$csv" "$target" 1)
    case $target in
      1) shape=c1 ;;
      7) shape=c7 ;;
      *) shape="c$target" ;;
    esac
    im=$(plat_val int "$cint"); cc=$(plat_val cycleC "$plat")
    bias=$(awk -v a="$im" -v b="$cc" 'BEGIN { if (a == "-" || a + 0 <= 0 || b + 0 <= 0) { print "n/a" } else printf "%+.2f", (b - a) * 100 / a }')
    st STEP0-$label-$salt 0 "rows=$(( $(wc -l < "$csv") - 1 )) target=$target shape=$shape bias[$bias] interval[$cint] single_sample[$plat]"
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$label" "$salt" "$shape" "$target" "$(( $(wc -l < "$csv") - 1 ))" "$im" \
      "$(plat_val int_s "$cint")" "$(plat_val int_calls "$cint")" "$(plat_val int_windows "$cint")" \
      "$(plat_val int_sub "$cint")" "$cc" "$(plat_val cycle2 "$plat")" "$(plat_val gen "$plat")" \
      "$(plat_val noop_share "$plat")" "$(plat_val calls "$plat")" "$bias" >> "$TSV"
  done
  step0_sigma "$TSV" "${OUTSTEP%/}/sigma-int.json" \
    "a series integrates only where the tree published zero_token_steps_total; the surviving ones come from different campaigns and trees, so the spread below is not a same-config control cloud"
  st STEP0-DONE 0 "wrote $TSV and ${OUTSTEP%/}/sigma-int.json"
  exit 0
fi

# pairing_floor: the control acceptance median the arm's tau is judged against.
# SPEC 3.3: fire 2's three C1 in-cell accwin reads are the better instrument (that
# column moved 0.02 across boots while the n7 column moved 0.20).
pairing_floor() {
  local out
  out=$(awk -F'\t' '
    NR > 1 && $4 == "c1" && $37 == "ok" && $18 + 0 > 0 { a[++n] = $18 + 0 }
    END {
      if (n == 0) { print ""; exit }
      for (i = 2; i <= n; i++) { t = a[i]; for (j = i - 1; j >= 1 && a[j] > t; j--) a[j+1] = a[j]; a[j+1] = t }
      printf "%.3f %d", (n % 2) ? a[(n + 1) / 2] : (a[n / 2] + a[n / 2 + 1]) / 2, n
    }' "$ROWS")
  [[ -n $out ]] || { st PAIRING-FLOOR 1 "SKIP: no C1 accwin reads in $ROWS yet, so the arm has no control median to clear"; return 1; }
  st PAIRING-FLOOR 0 "control_c1_accwin_median=${out% *} n=${out#* } floor=4.85 hard_stop=4.6 (SPEC 3.3: a 0.15 claim sits inside the same-tree spread)"
  printf '%s' "${out% *}"
}

# verdict <sigma2.json>: GO or NO-GO for night 2. The arm-P effect to be cleared is
# the 3% low end of the SPEC 2.3 band, against the minimum claimable effect the
# re-anchor measured.
verdict() {
  local f=$1
  [[ -s $f ]] || { st VERDICT 1 "SKIP: $f missing"; return 1; }
  local out
  out=$(awk -v ef_lo="$EFFECT_LO_PCT" -v ef_hi="$EFFECT_HI_PCT" '
    function get(key,   m) { if (match($0, "\"" key "\": [0-9.]+")) { m = $0; sub(".*\"" key "\": ", "", m); sub(/[^0-9.].*/, "", m); return m + 0 } return -1 }
    /"n7.cycle_int_ms"/ { n7c = get("min_claimable_effect_pct") }
    /"c1.cycle_int_ms"/ { c1c = get("min_claimable_effect_pct") }
    /"c1.ttft"/         { c1t = get("min_claimable_effect_pct") }
    /"n7.ttft"/         { n7t = get("min_claimable_effect_pct") }
    END {
      printf "min_claimable_pct n7.cycle_int_ms=%s c1.cycle_int_ms=%s c1.ttft=%s n7.ttft=%s\n", n7c, c1c, c1t, n7t
      if (c1t < 0) { print "VERDICT-SKIP no C1 cloud"; exit }
      clear = (c1t < ef_lo) && (c1c < 0 || c1c < ef_lo)
      printf "effect_band=%.1f%%..%.1f%% verdict=%s\n", ef_lo, ef_hi, (clear ? "GO" : "NO-GO")
    }' "$f")
  st VERDICT "$([[ $out == *verdict=GO* ]] && echo 0 || echo 1)" "$(tr '\n' ';' <<<"$out")"
  [[ $out == *verdict=GO* ]]
}

# accept_window <label> <salt>: G6, and fire 3's tau reads. It parks a ~1M prompt
# in the prefix cache, so it runs after the cells of its boot, never before them.
# SPEC 5.1 keeps it off the fire-1 reference boot.
accept_window() {
  local label=$1 salt=$2 rc
  idle_gate pre-accwin-$label 60 || st GATE-WARN 1 "not idle before accept_window $label"
  timeout -k 30 "$QUAL_CAP" "$PY" "$TOOLS/accept_window.py" --base-url "$BASE" \
    --salt "$salt" --trials 3 > "$OUT/accwin-$label.log" 2>&1
  rc=$?
  st ACCWIN-$label $rc "$(grep -E '^MEAN|^warm' "$OUT/accwin-$label.log" | tr '\n' ' ') trials=$(grep -c '^trial' "$OUT/accwin-$label.log")"
  return $rc
}

# fire_over <cap>: the night is capped in box minutes, so a slow step is skipped
# with the reason on the record rather than discovered when the ceiling is gone.
fire_over() {
  local cap=$1 name=$2 took
  took=$(elapsed)
  (( took > cap )) || return 1
  st BUDGET-SKIP-$name 1 "the fire is at ${took}s past the ${cap}s soft cap; $name is not run"
  return 0
}

# fire1: R005-A2, the shipped G3-G8 quality reference. No timing draw is taken
# here; this boot is what every later quality claim reads against.
fire1() {
  local rc=0 qual=0 refdir b
  refdir=$OUT/reference-shipped-$(date -u +%Y%m%d)
  mkdir -p "$refdir"
  st PHASE 0 "fire 1 (R005-A2): shipped $PROD_SHA, the G3-G8 reference of SPEC 5.1, stored under $refdir"
  DEPLOYING=1
  if ! deploy "$PROD_SHA" "$PROD_TREE" Q1 prod; then
    DEPLOYING=0
    st BOOT-DEPLOY-FAILED-Q1 1 "the shipped reference boot did not come up clean; see $OUT/deploy-Q1.log"
    return 1
  fi
  DEPLOYING=0
  g10 "$OUT/boot-Q1.txt" || { st FIRE1-ABORT 1 "G10 failed on the shipped boot"; return 1; }
  # The battery salt is the reference content key that SPEC 5.1 pins for every
  # later quality read, so it is reused on purpose; the OPS-AGENT fresh-salt rule
  # guards timing cells, which read prompt bytes a warm prefix cache already holds.
  # What must not happen is an intersection with this session's timing salts.
  if ! salt_audit fire1-timing "$REF_BATTERY_SALT" "${SALTS_C7[*]} ${SALTS_C1[*]}"; then
    st FIRE1-ABORT 1 "the reference battery salt intersects a timing salt of this session"
    return 1
  fi
  idle_gate pre-Q1 || { st FIRE1-ABORT 1 "endpoint not idle on the reference boot: another tenant"; return 1; }

  battery_step G3 "$REF_BATTERY_SALT" 3
  battery_step G3deep "$REF_BATTERY_SALT" 3 --deep-tokens "$REF_DEPTH_TOKENS"
  battery_step G4 "$REF_BATTERY_SALT" 1 --only long_context --deep-tokens "$REF_DEEP_TOKENS"
  g_flag G3 all-nine "families_run=9 prompts_below_2048_rows=8 of 9 (tool_call_battery builds eight families under 512 tokens and long_arguments at about 520)"
  g_flag G3deep long_context "--deep-tokens rewrites only long_context (build_cases), so the 4k panel covers 1 of 9 families; --deep-min-tokens is owed instrument work before all nine can be padded past the floor"
  g_flag G4 long_context "the 650k deep-context case is the one family that clears the arm floor by 300x"
  if fire_over "$FIRE1_SOFT_CAP" G5-needles; then rc=1; else
    needles Q1 || { rc=1; grep -q 'bad=0' <(tail -1 "$STATUS") || qual=1; }
  fi
  if fire_over "$FIRE1_SOFT_CAP" G7-captures; then rc=1; else
    capture G7a "$refdir/capture-Q1-a.jsonl" --k 8 --windows 256 --tail-prompts 64 --tail-tokens 64 \
      --lp-stride 4 --depths "$REF_CAPTURE_DEPTHS" --depth-tokens "$REF_GREEDY_TOKENS" || rc=1
    capture G7b "$refdir/capture-Q1-b.jsonl" --k 8 --windows 256 --tail-prompts 64 --tail-tokens 64 \
      --lp-stride 4 --depths "$REF_CAPTURE_DEPTHS" --depth-tokens "$REF_GREEDY_TOKENS" || rc=1
    timeout -k 30 300 "$PY" "$QDIFF" "$refdir/capture-Q1-a.jsonl" "$refdir/capture-Q1-b.jsonl" \
      --label-a Q1-a --label-b Q1-b > "$refdir/quality-floor-Q1.txt" 2>&1
    st G7FLOOR-Q1 $? "within-boot floor file=$refdir/quality-floor-Q1.txt $(grep -iE 'top-1|flip|greedy|KL' "$refdir/quality-floor-Q1.txt" | tr '\n' ';' | cut -c1-300)"
    g_flag G7 capture "--depths $REF_CAPTURE_DEPTHS puts the fingerprint on prompts that cross the $MIN_M_ARM floor; the corpus windows themselves are short"
  fi
  if fire_over "$FIRE1_SOFT_CAP" G8-greedy-panel; then rc=1; else
    greedy_panel G8 || rc=1
    g_flag G8 greedy-panel "24 fixed corpus prompts at temperature 0 and 256 tokens, all under the floor; the at-floor greedy read is the --depths tail inside the G7 capture"
  fi
  cp -f "$OUT"/battery-G3.log "$OUT"/battery-G3deep.log "$OUT"/battery-G4.log "$OUT"/needles-Q1.log \
       "$OUT"/greedy-G8.log "$OUT"/boot-Q1.txt "$refdir/" 2>/dev/null
  st FIRE1-DONE $rc "reference=$refdir quality_surprise=$([[ $qual == 0 ]] && echo none || echo YES) instrument_miss=$([[ $rc == 0 ]] && echo none || echo YES) el=$(elapsed)s"
  (( qual == 0 )) || st FIRE1-HEADLINE 1 "the shipped tree failed a quality gate on its own reference run; fire 2 does not run until that is understood"
  (( qual == 0 )) || return 2
  return $rc
}

# fire2: re-anchor-v2. Six boots of the counter tip at the shipped launch config,
# one draw each, integrated estimator deciding.
fire2() {
  local rc=0 e label shape salt fills conc
  st PHASE 0 "fire 2 (re-anchor-v2): counter tip $CT_SHA, shipped launch config, no drop-in; plan[${BOOT_PLAN[*]}]"
  for e in "${BOOT_PLAN[@]}"; do
    label=${e%%=*}
    want "$label" || continue
    shape=${e#*=}; shape=${shape%%:*}
    [[ $shape == census ]] && continue
    salt=${e##*:}
    if [[ $shape == n7 ]]; then fills=$N7_FILLS; conc=$N7_CONC; else fills=$C1_FILLS; conc=$C1_CONC; fi
    # One cold boot per draw: a second draw on the same boot reads the prefix
    # cache the first one filled, which is the 0002 trap SPEC 3.1 exempts only
    # because every 0005A fire was a fresh boot.
    st BOOT-START-$label 0 "sha=$CT_SHA tree=$CT_TREE mode=counter tree-only no-drop-in"
    DEPLOYING=1
    if ! deploy "$CT_SHA" "$CT_TREE" "$label" counter; then
      DEPLOYING=0
      st BOOT-DEPLOY-FAILED-$label 1 "see $OUT/deploy-$label.log; the draw is skipped, the cloud loses a boot"
      rc=1
      continue
    fi
    DEPLOYING=0
    idle_gate pre-$salt || { st BOOT-ABORT-$label 1 "endpoint not idle before $salt"; rc=1; continue; }
    _cell "$label" "$salt" counter "$shape" "$fills" "$conc" "$DEC" 1 || rc=1
    st BOOT-END-$label 0 "el=$(elapsed)s head=$(git -C "$V/vllm" rev-parse HEAD | cut -c1-10)"
  done
  st CLOUD 0 "integrated medians: c7 cycle_int=$(anchor_median cycle_int_ms n7) c1 cycle_int=$(anchor_median cycle_int_ms c1) legacy c7 cycleC=$(anchor_median cycle_ms n7)"
  kill_switch cycle_int_ms && st ANCHOR-PASS 0 "the C7 integrated cloud is inside ${CLOUD_GATE_PCT}%: C7 is a deciding column again" \
    || st ANCHOR-STOP 1 "the C7 integrated cloud is outside ${CLOUD_GATE_PCT}%: arm P is decided at C1 and C7 stays regression-only"
  kill_switch cycle_ms || st ANCHOR-LEGACY 0 "the legacy single-sample cloud is outside its gate, as 0005 recorded"
  for cm in "ttft n7" "ttft c1" "in c1" "cycle_int_ms c1" "accwin c1" "cycle_ms n7"; do
    st CLOUD-$(tr ' ' '-' <<<"$cm") 0 "$(cloud_spread $cm)"
  done
  pairing_floor || rc=1
  write_sigma "$ROWS" "$OUT/sigma2.json" '^R[1-6]$' "0005B fire 2 re-anchor-v2, integrated estimator"
  verdict "$OUT/sigma2.json" || st NIGHT2 1 "NO-GO on the instrument: the re-anchor cloud cannot clear a 3-5% arm-P effect"
  return $rc
}

# sicko:keep SPEC 5.2 certifies the 147 (draft is the 3-of-14 site); a moved count means the arm is not the arm (SPEC 4.3).
claim_sites_eq() {
  local f=$1 sites want="$ARM_CLAIM_COUNTS" n
  sites=$(grep -m1 -oE 'claim_sites=.*' "$f" | sed 's/^claim_sites=//; s/ *$//')
  n=$(grep -m1 -oE 'claim_line_lines=[0-9]+' "$f" | cut -d= -f2)
  if [[ ${n:-0} != 5 ]]; then
    st G1-SITES 1 "claim_lines=$n want=5 sites=[$sites]"; return 1
  fi
  if [[ -n $sites && $sites != "$want" ]]; then
    st G1-SITES 1 "sites=[$sites] want=[$want]: a moved count means the arm is not the arm (SPEC 4.3)"; return 1
  fi
  st G1-SITES 0 "sites=[$sites] five enable sites at the certified 147 (grep saw $n)"
  return 0
}

fire3() {
  local rc=0 qual=0 qual_abort=0 f3dir art salt t
  SOFT_CAP=$FIRE3_SOFT_CAP
  f3dir=$OUT/f3-armP2048; mkdir -p "$f3dir"
  st PHASE 0 "fire 3 (arm P2048): counter tip $CT_SHA plus the two-line drop-in, one boot, gates then quality then the deciding cells"

  dropin_write || { st FIRE3-ABORT 1 "the drop-in could not be written; nothing boots"; return 1; }

  st BOOT-START-P1 0 "sha=$CT_SHA tree=$CT_TREE mode=arm-p2048 drop-in=arm+min_m(2048)"
  DEPLOYING=1
  if ! deploy "$CT_SHA" "$CT_TREE" P1 arm-p2048; then
    DEPLOYING=0
    st FIRE3-ABORT 1 "the arm-P boot did not come up clean or failed its identity gate; see $OUT/deploy-P1.log and boot-P1.txt"
    dropin_remove
    return 1
  fi
  DEPLOYING=0

  claim_sites_eq "$OUT/boot-P1.txt" || { st FIRE3-ABORT 1 "G1 claim-site check failed on the arm boot"; rc=1; dropin_remove; return 1; }
  g10 "$OUT/boot-P1.txt" || { st FIRE3-ABORT 1 "G10 failed on the arm boot; a captured graph could bake the branch"; rc=1; dropin_remove; return 1; }
  grep -q 'max_num_batched_tokens=9728' "$OUT/boot-P1.txt" || { st FIRE3-ABORT 1 "banner 9728 missing on the arm boot"; rc=1; dropin_remove; return 1; }
  art=$(grep -m1 'group_sizes=' "$OUT/boot-P1.txt")
  st G1-GATE-OK 0 "arm boot clean: $(grep -m1 -oE 'quant_env_state=.*' "$OUT/boot-P1.txt") | $art | pool=$(grep -m1 -oE 'pool_tokens=[0-9,]+' "$OUT/boot-P1.txt")"
  idle_gate pre-P1 || { st FIRE3-ABORT 1 "endpoint not idle on the arm boot: another tenant"; rc=1; dropin_remove; return 1; }
  salt_audit fire3-fresh "$ACCWIN_SALT_A:1" "$ACCWIN_SALT_B:1" \
    || { st FIRE3-ABORT 1 "an accept_window salt intersects a salt the box spent in the last 24 h"; rc=1; dropin_remove; return 1; }

  battery_step G3arm "$REF_BATTERY_SALT" 3
  battery_step G3deeparm "$REF_BATTERY_SALT" 3 --deep-tokens "$REF_DEPTH_TOKENS"
  battery_step G4arm "$REF_BATTERY_SALT" 1 --only long_context --deep-tokens "$REF_DEEP_TOKENS"
  g_flag G3 all-nine "families_run=9 prompts_below_2048_rows=8 of 9; a 27/27 on the arm boot clears eight families WITHOUT entering the int8 branch (SPEC 6.2)"
  g_flag G3deep long_context "the 4k panel covers 1 of 9 families; non-vacuous arm-floor coverage is long_context at 4k and 650k, the three --depths prompts, the 20k needles, and the C1 cells"
  if (( qual == 1 )); then qual_abort=1; fi

  if ! fire_over "$FIRE3_SOFT_CAP" F3-G5-needles; then
    needles A1 || { rc=1; grep -q 'bad=0' <(tail -1 "$STATUS") || { st QUALITY-FAIL-needles 1 "needles not ok=9 on the arm boot"; qual_abort=1; }; }
  fi

  local refdir
  refdir=$(ls -1d "$OUT"/reference-shipped-* 2>/dev/null | tail -1)
  if ! fire_over "$FIRE3_SOFT_CAP" F3-G7-greedy; then
    capture G7aP "$f3dir/capture-P-a.jsonl" --k 8 --windows 256 --tail-prompts 64 --tail-tokens 64 \
      --lp-stride 4 --depths "$REF_CAPTURE_DEPTHS" --depth-tokens "$REF_GREEDY_TOKENS" || rc=1
    capture G7bP "$f3dir/capture-P-b.jsonl" --k 8 --windows 256 --tail-prompts 64 --tail-tokens 64 \
      --lp-stride 4 --depths "$REF_CAPTURE_DEPTHS" --depth-tokens "$REF_GREEDY_TOKENS" || rc=1
    timeout -k 30 300 "$PY" "$QDIFF" "$f3dir/capture-P-a.jsonl" "$f3dir/capture-P-b.jsonl" \
      --label-a P-a --label-b P-b > "$f3dir/quality-floor-P.txt" 2>&1
    st G7FLOOR-P $? "arm within-boot floor file=$f3dir/quality-floor-P.txt $(grep -iE 'top-1 flips|union KL' "$f3dir/quality-floor-P.txt" | tr '\n' ';' | cut -c1-200)"
    if [[ -s ${refdir:-/none}/capture-Q1-a.jsonl ]]; then
      timeout -k 30 300 "$PY" "$QDIFF" "$refdir/capture-Q1-a.jsonl" "$f3dir/capture-P-a.jsonl" \
        --label-a shipped-Q1 --label-b arm-P > "$f3dir/divergence-P-vs-shipped.txt" 2>&1
      st G7-DIVERG-P $? "arm-vs-shipped divergence (LOSSY-BUT-GATED evidence, reads go on top of the shipped floors) file=$f3dir/divergence-P-vs-shipped.txt $(grep -iE 'top-1 flips|union KL|greedy tails' "$f3dir/divergence-P-vs-shipped.txt" | tr '\n' ';' | cut -c1-220)"
      st G7-REFERENCE 0 "shipped reference floors: 6.522% flips, KL mean 0.07124 (from $refdir/quality-floor-Q1.txt)"
    else
      st G7-DIVERG-P 1 "no shipped reference capture at $refdir; arm-vs-shipped divergence unread, fire 1 is the prerequisite"
    fi
  fi
  if ! fire_over "$FIRE3_SOFT_CAP" F3-G8-greedy; then
    greedy_panel G8P || rc=1
    local g8ref=${refdir:-$OUT}/greedy-G8.jsonl
    [[ -s $g8ref ]] || g8ref=$OUT/greedy-G8.jsonl
    if [[ -s $g8ref ]]; then
      timeout -k 30 300 "$PY" "$QDIFF" "$g8ref" "$OUT/greedy-G8P.jsonl" \
        --label-a shipped-G8 --label-b arm-G8 > "$f3dir/greedy-divergence-P.txt" 2>&1
      st G8-DIVERG-P $? "arm greedy vs shipped: $(grep -iE 'greedy tails|common prefix' "$f3dir/greedy-divergence-P.txt" | tr '\n' ';' | cut -c1-200)"
    fi
  fi

  # sicko:keep accept_window parks a ~1M prompt in the prefix cache, so it never runs at a salt a later speed cell draws (SPEC 5.1).
  accept_window AW1 "$ACCWIN_SALT_A" || { st ACCWIN-AW1-MISS 1 "accept_window run 1 did not complete"; rc=1; }
  accept_window AW2 "$ACCWIN_SALT_B" || { st ACCWIN-AW2-MISS 1 "accept_window run 2 did not complete"; rc=1; }
  local aw1 aw2
  aw1=$(grep -m1 '^MEAN' "$OUT/accwin-AW1.log" 2>/dev/null | grep -oE '[0-9]+\.[0-9]+' | head -1)
  aw2=$(grep -m1 '^MEAN' "$OUT/accwin-AW2.log" 2>/dev/null | grep -oE '[0-9]+\.[0-9]+' | head -1)
  st TAU-F3 0 "arm accept_window run1=${aw1:-absent} run2=${aw2:-absent} floor=$TAU_FLOOR stop=$TAU_STOP control=$TAU_CONTROL (a 4.6-4.85 band is a memo, not a ship)"
  for t in "$aw1" "$aw2"; do
    [[ -n $t ]] && awk -v x="$t" -v s="$TAU_STOP" 'BEGIN { exit !(x < s) }' && { st TAU-STOP 1 "an arm accept_window mean of $t is under the $TAU_STOP hard stop"; qual_abort=1; }
  done

  if (( qual_abort == 1 )); then
    st FIRE3-QUALITY-ABORT 1 "a quality floor broke on the arm boot; the deciding cells are not spent. Fire 4 still runs the census on this tree."
    cp -f "$OUT"/battery-G3arm.log "$OUT"/battery-G3deeparm.log "$OUT"/battery-G4arm.log \
         "$OUT"/needles-A1.log "$OUT"/boot-P1.txt "$f3dir/" 2>/dev/null
    dropin_remove
    return 2
  fi

  st BOOT-CHECK-P1-AGAIN 0 "arm boot still up: $(bootmark)"
  # sicko:keep SPEC 8.1 pairs the arm C1 reads by salt against R6/R4/R5, so these three
  # salts are re-drawn on purpose; the fresh-salt rule (OPS-AGENT 3) still guards the
  # census and accept_window salts, which are audited and are not paired columns.
  st SALT-PAIR 0 "re-drawing the paired control salts[$PAIRED_C1_SALTS] on the arm boot by design; n7 $PAIRED_N7_SALT pairs against R1 and is regression-only"
  for salt in $PAIRED_C1_SALTS; do
    idle_gate pre-$salt || { st CELL-SKIP-$salt 1 "endpoint not idle before the paired C1 draw"; rc=1; continue; }
    _cell P1 "$salt" arm-p2048 c1 "$C1_FILLS" "$C1_CONC" "$DEC" 1 || rc=1
  done
  idle_gate pre-n7P || st GATE-WARN 1 "not idle before the arm n7 draw"
  _cell P1 "$PAIRED_N7_SALT" arm-p2048 n7 "$N7_FILLS" "$N7_CONC" "$DEC" 1 || rc=1

  local pairs="180910:R6 180911:R4 180912:R5" pair arm ctl ttft_a ttft_c in_a in_c delta in_delta
  {
    printf 'salt\tarm_ctl\tttft_arm\tttft_ctl\tttft_delta_pct\tin_arm\tin_ctl\tin_delta_pct\n'
    for pair in $pairs; do
      arm=${pair%%:*}; ctl=${pair##*:}
      ttft_a=$(awk -F'\t' -v a="$arm" 'NR>1 && $4=="c1" && $3=="arm-p2048" && $2==a && $37=="ok" {print $8+0}' "$ROWS" | tail -1)
      ttft_c=$(awk -F'\t' -v c="$ctl" 'NR>1 && $4=="c1" && $1==c && $37=="ok" {print $8+0}' "$ROWS" | tail -1)
      in_a=$(awk -F'\t' -v a="$arm" 'NR>1 && $4=="c1" && $3=="arm-p2048" && $2==a && $37=="ok" {gsub(",","",$11);print $11+0}' "$ROWS" | tail -1)
      in_c=$(awk -F'\t' -v c="$ctl" 'NR>1 && $4=="c1" && $1==c && $37=="ok" {gsub(",","",$11);print $11+0}' "$ROWS" | tail -1)
      delta=$(awk -v a="${ttft_a:-0}" -v c="${ttft_c:-0}" 'BEGIN{if(c>0&&a>0)printf "%+.3f",(a-c)*100/c; else print "na"}')
      in_delta=$(awk -v a="${in_a:-0}" -v c="${in_c:-0}" 'BEGIN{if(c>0&&a>0)printf "%+.3f",(a-c)*100/c; else print "na"}')
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$arm" "$ctl" "${ttft_a:-na}" "${ttft_c:-na}" "$delta" "${in_a:-na}" "${in_c:-na}" "$in_delta"
    done
  } | tee "$f3dir/paired-c1.tsv"
  st PAIRED-C1 0 "wrote $f3dir/paired-c1.tsv: $(tail -n +2 "$f3dir/paired-c1.tsv" | tr '\n' ' ' | cut -c1-320)"
  write_sigma "$ROWS" "$f3dir/sigma-arm.json" '^P1$' "0005B fire 3 arm P2048, integrated estimator"
  st F3-TAU-READS 0 "arm accept_window=[${aw1:-?},${aw2:-?}] (cell accwin reads land in rows.tsv col 18 for the four-read median)"

  cp -f "$OUT"/battery-G3arm.log "$OUT"/battery-G3deeparm.log "$OUT"/battery-G4arm.log \
       "$OUT"/needles-A1.log "$OUT"/boot-P1.txt "$OUT"/accwin-AW1.log "$OUT"/accwin-AW2.log "$f3dir/" 2>/dev/null
  dropin_remove
  st FIRE3-DONE $rc "artifacts=$f3dir quality_abort=none speed_cells=spent el=$(elapsed)s"
  return $rc
}

fire4() {
  local rc=0 f4dir trace_dir started inv gemm_n gemm_us quant_n verdict
  f4dir=$OUT/f4-census; mkdir -p "$f4dir"
  st PHASE 0 "fire 4 (G11 census): arm tree, one cold ${CENSUS_CTX} prefill under a torch profiler window, no timing claim"

  if ! salt_audit fire4 "$CENSUS_SALT:1"; then
    st FIRE4-ABORT 1 "the census salt intersects a salt the box spent in the last 24 h"; return 1
  fi


  mkdir -p "$DROPIN" || { st FIRE4-ABORT 1 "could not create the drop-in dir"; return 1; }
  # sicko:keep PROF=1 arms the worker torch profiler in serve-4x-1m.sh; VLLM_RPC_TIMEOUT must be raised or the four-rank trace flush crashes EngineCore (results.md 1252-1264).
  cat > "$DROPIN/0005b-census.conf" <<CONF
[Service]
Environment=VLLM_QWEN4EXP_DENSE_W8A8=1
Environment=VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=$MIN_M_ARM
Environment=PROF=1
Environment=VLLM_RPC_TIMEOUT=$RPC_TIMEOUT_CENSUS
CONF
  systemctl --user daemon-reload
  st DROPIN-WRITE-CENSUS $? "profiler armed plus RPC timeout ${RPC_TIMEOUT_CENSUS}ms; file=$DROPIN/0005b-census.conf"

  st BOOT-START-S1 0 "sha=$CT_SHA tree=$CT_TREE mode=arm-p2048-census drop-in=arm+min_m+PROF+rpc_timeout"
  DEPLOYING=1
  if ! deploy "$CT_SHA" "$CT_TREE" S1 arm-p2048-census; then
    DEPLOYING=0
    st FIRE4-ABORT 1 "the census boot did not come up clean or failed its gate; see $OUT/deploy-S1.log"
    dropin_remove
    return 1
  fi
  DEPLOYING=0

  claim_sites_eq "$OUT/boot-S1.txt" || { st FIRE4-ABORT 1 "G1 claim-site check failed on the census boot"; dropin_remove; return 1; }
  g10 "$OUT/boot-S1.txt" || { st FIRE4-WARN 1 "G10 failed on the census boot; not fatal for a no-timing liveness read"; }
  trace_dir=$(grep -aoE 'torch_profiler_dir": "[^"]+"' "$SLOG" | tail -1 | sed -E 's/.*: "//; s/"$//')
  [[ -z $trace_dir ]] && trace_dir=$V/patchset/logs/prof
  st CENSUS-TRACE-DIR 0 "profiler dir from boot banner: $trace_dir"
  idle_gate pre-S1 || { st FIRE4-ABORT 1 "endpoint not idle on the census boot"; dropin_remove; return 1; }

  started=$SECONDS
  st CENSUS-START 0 "kv_prefill_probe.py cold ${CENSUS_CTX} prefill salt $CENSUS_SALT; ~22s prefill, window armed mid-prefill"
  timeout -k 60 900 "$PY" "$TOOLS/kv_prefill_probe.py" --base-url "$BASE" --arm fp8 \
    --ctx "$CENSUS_CTX" --salt "$CENSUS_SALT" --arm-after-s 12 --window-s 10 \
    --trace-dir "$trace_dir" --out-dir "$f4dir" --boot-log "$SLOG" \
    > "$f4dir/census-run.log" 2>&1
  rc=$?
  st CENSUS-END $rc "rc=$rc t=$((SECONDS - started))s log=$f4dir/census-run.log inventory=$(ls "$f4dir"/inventory-* 2>/dev/null | tr '\n' ' ')"

  # sicko:keep arm P has no producer twins, so liveness is the boot claim lines plus cutlass_scaled_mm kernel presence in the trace, not a tier line; a kernel that never appears is a wiring/eligibility gap.
  inv=$(ls -t "$f4dir"/inventory-*.json 2>/dev/null | head -1)
  if [[ -z $inv || ! -s $inv ]]; then
    st G11 1 "FAIL: no inventory json produced; the profiler window missed the prefill or crashed (see census-run.log). arm-is-live UNPROVEN."
    dropin_remove
    return 1
  fi
  gemm_n=$("$PY" -c "import json,re,sys;d=json.load(open(sys.argv[1]));print(sum(int(v['n']) for n,v in d['kernels'].items() if re.search(r'$INT8_GEMM_RE',n,re.I)))" "$inv" 2>/dev/null || echo 0)
  gemm_us=$("$PY" -c "import json,re,sys;d=json.load(open(sys.argv[1]));print(round(sum(float(v['us']) for n,v in d['kernels'].items() if re.search(r'$INT8_GEMM_RE',n,re.I)),1))" "$inv" 2>/dev/null || echo 0)
  quant_n=$("$PY" -c "import json,re,sys;d=json.load(open(sys.argv[1]));print(sum(int(v['n']) for n,v in d['kernels'].items() if re.search(r'$INT8_QUANT_RE',n,re.I)))" "$inv" 2>/dev/null || echo 0)
  if (( gemm_n > 0 && quant_n > 0 )); then verdict=LIVE
  elif (( gemm_n > 0 )); then verdict=PARTIAL
  else verdict=NOT-LIVE; fi
  st G11-CENSUS "$([[ $verdict == LIVE ]] && echo 0 || echo 1)" "int8 cutlass GEMM calls=$gemm_n us=$gemm_us activation-quant calls=$quant_n in the prefill window verdict=$verdict (no timing claim from a profiled boot)"
  cp -f "$inv" "$f4dir/census-inventory.json" 2>/dev/null
  dropin_remove
  st FIRE4-DONE "$([[ $verdict == LIVE ]] && echo 0 || echo 1)" "artifacts=$f4dir g11=$verdict gemm_n=$gemm_n quant_n=$quant_n el=$(elapsed)s"
  return $rc
}

night2_preflight() {
  [[ $(git -C "$V/vllm" rev-parse -q --verify "$CT_SHA^{tree}" 2>/dev/null) == "$CT_TREE" ]] \
    || { st PREFLIGHT-ABORT 1 "the counter tip $CT_SHA is not in $V/vllm (tree=$(git -C "$V/vllm" rev-parse -q --verify "$CT_SHA^{tree}" 2>/dev/null)); deploy would land on the wrong tree"; RESTORED=1; exit 1; }
  [[ -f $V/patchset/benchmark/kv_prefill_probe.py ]] \
    || st PREFLIGHT-WARN 1 "kv_prefill_probe.py is missing on the box; fire 4 cannot run"
  return 0
}

# sicko:keep fire5 (night 3) completes arm P's deciding set at n=3 on ONE arm boot: the
# sicko:keep identity gates, then a content-sanity accept_window on its own fresh salt
# sicko:keep (accept_window parks a ~1M prompt in the prefix cache, so it never runs at the
# sicko:keep paired cell salt), then the single C1 draw at the salt fire 3 voided. A second
# sicko:keep void at that salt on an arm boot is reported as arm-dependent content
# sicko:keep sensitivity, not redrawn.
accwin_mean() {
  grep -m1 '^MEAN' "$1" 2>/dev/null | grep -oE '[0-9]+\.[0-9]+' | head -1
}

tau_stop_hit() {
  local v=${1:-}
  [[ -n $v ]] || return 0
  awk -v x="$v" -v s="$TAU_STOP" 'BEGIN { exit !(x < s) }'
}

# sicko:keep paired_c1_table <dir> <arm-label> <salt:ctl>...: the SPEC 8.1 delta table, one
# sicko:keep row per pair, read out of $ROWS by boot label so a one-cell fire and a four-cell
# sicko:keep fire write the same artifact. A void row (flags not ok) reads na, never zero.
paired_c1_table() {
  local dir=$1 alabel=$2; shift 2
  local out=$dir/paired-c1-$alabel.tsv pair arm ctl a c ia ic ca cc d ad id cd
  {
    printf 'salt\tarm_ctl\tttft_arm\tttft_ctl\tttft_delta_pct\tin_arm\tin_ctl\tin_delta_pct\tcycleint_arm\tcycleint_ctl\tcycleint_delta_pct\tarm_flags\n'
    for pair in "$@"; do
      arm=${pair%%:*}; ctl=${pair##*:}
      a=$(awk -F'\t' -v l="$alabel" -v s="$arm" 'NR>1 && $1==l && $2==s && $4=="c1" && $37=="ok" {print $8+0}' "$ROWS" | tail -1)
      c=$(awk -F'\t' -v x="$ctl" 'NR>1 && $1==x && $4=="c1" && $37=="ok" {print $8+0}' "$ROWS" | tail -1)
      ia=$(awk -F'\t' -v l="$alabel" -v s="$arm" 'NR>1 && $1==l && $2==s && $4=="c1" && $37=="ok" {gsub(",","");print $11+0}' "$ROWS" | tail -1)
      ic=$(awk -F'\t' -v x="$ctl" 'NR>1 && $1==x && $4=="c1" && $37=="ok" {gsub(",","");print $11+0}' "$ROWS" | tail -1)
      ca=$(awk -F'\t' -v l="$alabel" -v s="$arm" 'NR>1 && $1==l && $2==s && $4=="c1" && $37=="ok" {print $33+0}' "$ROWS" | tail -1)
      cc=$(awk -F'\t' -v x="$ctl" 'NR>1 && $1==x && $4=="c1" && $37=="ok" {print $33+0}' "$ROWS" | tail -1)
      d=$(awk -F'\t' -v l="$alabel" -v s="$arm" 'NR>1 && $1==l && $2==s {print $37}' "$ROWS" | tail -1)
      ad=$(awk -v p="${a:-0}" -v q="${c:-0}" 'BEGIN{if(p>0&&q>0)printf "%+.3f",(p-q)*100/q; else print "na"}')
      id=$(awk -v p="${ia:-0}" -v q="${ic:-0}" 'BEGIN{if(p>0&&q>0)printf "%+.3f",(p-q)*100/q; else print "na"}')
      cd=$(awk -v p="${ca:-0}" -v q="${cc:-0}" 'BEGIN{if(p>0&&q>0)printf "%+.3f",(p-q)*100/q; else print "na"}')
      printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$arm" "$ctl" "${a:-na}" "${c:-na}" "$ad" "${ia:-na}" "${ic:-na}" "$id" \
        "${ca:-na}" "${cc:-na}" "$cd" "${d:-absent}"
    done
  } > "$out"
  printf '%s\n' "$out"
}

fire5() {
  local rc=0 f5dir aw flags cell_acc p3_table
  f5dir=$OUT/f5-p3-$P3_SALT; mkdir -p "$f5dir"
  SOFT_CAP=$FIRE5_SOFT_CAP
  st PHASE 0 "fire 5 (n=3 completion): $CT_SHA plus the two-line drop-in, one boot, the content sanity, then the one $P3_SALT cell paired against $P3_CTL"

  salt_audit fire5-fresh "$ACCWIN_SALT_C:1" \
    || { st FIRE5-ABORT 1 "the content-sanity salt intersects a salt the box spent in the last 24 h"; return 1; }
  dropin_write || { st FIRE5-ABORT 1 "the drop-in could not be written; nothing boots"; return 1; }

  st BOOT-START-P3 0 "sha=$CT_SHA tree=$CT_TREE mode=arm-p2048 drop-in=arm+min_m($MIN_M_ARM)"
  DEPLOYING=1
  if ! deploy "$CT_SHA" "$CT_TREE" "$P3_ARM_LABEL" arm-p2048; then
    DEPLOYING=0
    st FIRE5-ABORT 1 "the arm-P boot did not come up clean or failed its identity gate; see $OUT/deploy-$P3_ARM_LABEL.log and boot-$P3_ARM_LABEL.txt"
    dropin_remove
    return 1
  fi
  DEPLOYING=0

  claim_sites_eq "$OUT/boot-$P3_ARM_LABEL.txt" || { st FIRE5-ABORT 1 "G1 claim-site check failed on the P3 boot"; dropin_remove; return 1; }
  g10 "$OUT/boot-$P3_ARM_LABEL.txt" || { st FIRE5-ABORT 1 "G10 failed on the P3 boot; a captured graph could bake the branch"; dropin_remove; return 1; }
  grep -q 'max_num_batched_tokens=9728' "$OUT/boot-$P3_ARM_LABEL.txt" || { st FIRE5-ABORT 1 "banner 9728 missing on the P3 boot"; dropin_remove; return 1; }
  st G1-GATE-OK 0 "P3 arm boot clean: $(grep -m1 -oE 'quant_env_state=.*' "$OUT/boot-$P3_ARM_LABEL.txt") | $(grep -m1 'group_sizes=' "$OUT/boot-$P3_ARM_LABEL.txt") | pool=$(grep -m1 -oE 'pool_tokens=[0-9,]+' "$OUT/boot-$P3_ARM_LABEL.txt")"
  idle_gate pre-P3 || { st FIRE5-ABORT 1 "endpoint not idle on the arm boot: another tenant"; rc=1; dropin_remove; return 1; }

  accept_window AW3 "$ACCWIN_SALT_C" || { st FIRE5-ABORT 1 "the content-sanity accept_window did not complete"; rc=1; dropin_remove; return 1; }
  aw=$(accwin_mean "$OUT/accwin-AW3.log")
  st TAU-F5 0 "content-sanity accept_window mean=${aw:-absent} salt=$ACCWIN_SALT_C stop=$TAU_STOP floor=$TAU_FLOOR control=$TAU_CONTROL; a boot under the stop spends no cell"
  if tau_stop_hit "$aw"; then
    st FIRE5-CONTENT-VOID 1 "the content sanity read ${aw:-absent}, under the $TAU_STOP hard stop; the $P3_SALT draw is not spent"
    cp -f "$OUT/accwin-AW3.log" "$OUT/boot-$P3_ARM_LABEL.txt" "$f5dir/" 2>/dev/null
    dropin_remove
    return 2
  fi

  st SALT-PAIR 0 "re-drawing the paired salt $P3_SALT on the arm boot by design; $P3_CTL is the fire-2 control at the same salt"
  idle_gate pre-$P3_SALT || { st FIRE5-ABORT 1 "endpoint not idle before the $P3_SALT draw: another tenant"; rc=1; dropin_remove; return 1; }
  _cell "$P3_ARM_LABEL" "$P3_SALT" arm-p2048 c1 "$C1_FILLS" "$C1_CONC" "$DEC" 1 || rc=1

  flags=$(awk -F'\t' -v l="$P3_ARM_LABEL" -v s="$P3_SALT" 'NR>1 && $1==l && $2==s {print $37}' "$ROWS" | tail -1)
  cell_acc=$(awk -F'\t' -v l="$P3_ARM_LABEL" -v s="$P3_SALT" 'NR>1 && $1==l && $2==s {print $18}' "$ROWS" | tail -1)
  if [[ ${flags:-absent} == ok ]]; then
    st F5-DRAW 0 "the $P3_SALT arm draw is valid: flags=ok in-cell accwin=${cell_acc:-absent} accept_window=${aw:-absent}; the deciding set is n=3"
  else
    st F5-DRAW-VOID 1 "flags=[$flags] in-cell accwin=${cell_acc:-absent}: salt $P3_SALT voids a second time on an arm boot. Under the salt law that is arm-dependent content sensitivity, so the draw is reported and not redrawn a third time."
    rc=1
  fi

  p3_table=$(paired_c1_table "$f5dir" "$P3_ARM_LABEL" "$P3_SALT:$P3_CTL")
  st PAIRED-P3 0 "wrote $p3_table: $(tail -1 "$p3_table" | tr '\t' ' ')"

  write_sigma "$ROWS" "$f5dir/sigma-$P3_ARM_LABEL.json" "^$P3_ARM_LABEL\$" "0005B fire 5 arm P2048 repeat draw, integrated estimator"
  cp -f "$OUT/boot-$P3_ARM_LABEL.txt" "$OUT/accwin-AW3.log" "$OUT/c1-$P3_ARM_LABEL-$P3_SALT.log" \
        "$OUT/pool-$P3_ARM_LABEL-$P3_SALT.csv" "$OUT/cell-$P3_ARM_LABEL-$P3_SALT.json" "$f5dir/" 2>/dev/null
  dropin_remove
  st FIRE5-DONE $rc "artifacts=$f5dir draw_flags=${flags:-absent} accept_window=${aw:-absent} el=$(elapsed)s"
  return $rc
}

# salt_audit <role> <salt[:width]>...: OPS-AGENT rule 3, fresh salts only. Two draws share
# prompt bytes only when their seed RANGES intersect: bench.py seeds stream i with
# salt + i, so the n7 draw at 167403 spent 167403..167409 and the reserved block
# 167410..167470 (SPEC 6.2) is clean. The 24 h history comes from the campaign rows
# files, where column 2 is the base salt and column 6 the stream count it ran.
SALT_WIDTH=11

salt_audit() {
  local role=$1; shift
  local planned="$*" used max verdict hits
  local SALT_DIR=${SALT_DIR:-$V/logs}
  used=$(find "$SALT_DIR" -maxdepth 2 -name 'rows*.tsv' -newermt '-24 hours' 2>/dev/null \
    | xargs -r awk -F'\t' 'NR > 1 && length($2) >= 5 && $2 ~ /^[0-9]+$/ {
        n = ($6 + 0 >= 1) ? $6 + 0 : 1
        printf "%s %s\n", $2, $2 + n - 1
      }' | sort -un)
  max=$(printf '%s\n' $used | tr ' ' '\n' | grep -E '^[0-9]+$' | sort -n | tail -1)
  hits=$(printf '%s' "$used" | awk -v p="$planned" -v w="$SALT_WIDTH" '
    { lo[NR] = $1; hi[NR] = $2 }
    END {
      np = split(p, a, " ")
      for (i = 1; i <= np; i++) {
        split(a[i], q, ":"); base = q[1]; wd = (q[2] + 0 > 0) ? q[2] + 0 : w
        for (j = 1; j <= NR; j++)
          if (base <= hi[j] && lo[j] <= base + wd - 1) { printf "%s-over-%s..%s ", base, lo[j], hi[j]; exit }
      }
      printf "none"
    }')
  verdict=$([[ $hits == none ]] && echo OK || echo COLLISION)
  st SALT-AUDIT-$role "$([[ $verdict == OK ]] && echo 0 || echo 1)" \
    "planned[$planned] planned_width=$SALT_WIDTH spent_24h_top=${max:-none} spent_24h_ranges=$(printf '%s' "$used" | grep -c .) verdict=$verdict${hits/none/}"
  [[ $verdict == OK ]]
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
    printf '| 67 | 7 | 660,223 | 264.0 | 312.0 | 350.0 | 13,208 | 82 | 59.7 | 819 | 4.92 | 0 | 97 | 4.95 | 0 | 43.10 |\n'
    printf 'tel= stub in=13208 out=82\n'
  }
  pool_watch() {
    local mode=$1 cell_pid=${3:-0}
    [[ $mode != start ]] && { st SAMPLER-STOP 0 "rows=$(( $(wc -l < "$POOL_CSV") - 1 )) csv=$POOL_CSV"; return 0; }
    POOL_CSV=$2
    printf 'time,running,waiting,gen_tokens,prompt_tokens,usage,preempt,cached_prompt,iter_count,iter_sum,zero_steps\n' > "$POOL_CSV"
    awk 'BEGIN {
      base = 1000
      for (i = 0; i < 60; i++)
        printf "%d,7,0,%d,4640000,0.8900,0,0,%d,%d,%d\n", base + i * 5, 100 + i * 3800, 200 + i * 232, 9000 + i * 7600, 200 + i * 233
    }' >> "$POOL_CSV"
    st SAMPLER 0 "pid=stub csv=$POOL_CSV cell_pid=$cell_pid"
  }
  st STUB 0 "out=$OUT: estimator, series guard, gates, cloud math, no endpoint"
  _cell R1 1 counter n7 "$N7_FILLS" "$N7_CONC" "$DEC" 1
  echo "--- _cell lands a row of exactly the header width ---"
  [[ $(awk -F'\t' 'NR == 2 { print NF }' "$ROWS") == $(awk -F'\t' 'NR == 1 { print NF }' "$ROWS") ]] \
    && echo "OK: a full _cell row lands at $(awk -F'\t' 'NR==1{print NF}' "$ROWS") columns" \
    || echo "BUG: _cell emitted $(awk -F'\t' 'NR==2{print NF}' "$ROWS") columns against a $(awk -F'\t' 'NR==1{print NF}' "$ROWS")-column header"
  echo "--- the 5 s reader and the bench 0.5 s reader agree ---"
  csv=$(ls "$OUT"/pool-R1-*.csv | head -1)
  cint=$(integrate_cycle "$csv" 7)
  row_c=$(awk -F'\t' 'NR==2 { print $33 }' "$ROWS")
  bench_c=$(awk -F'\t' 'NR==2 { print $20 }' "$ROWS")
  echo "csv_route[$cint] rows_col33=$row_c bench_col20=$bench_c"
  awk -v a="$(plat_val int "$cint")" -v b=43.10 'BEGIN { d = (a - b) * 100 / b; exit !(d > -1 && d < 1) }' \
    && echo "OK: the two integrated routes agree within 1% (stub cadence is uniform)" \
    || echo "BUG: the two integrated routes disagree"
  echo "--- a series with a prefill window inside the plateau is cut, not averaged ---"
  {
    printf 'time,running,waiting,gen_tokens,prompt_tokens,usage,preempt,cached_prompt,iter_count,iter_sum,zero_steps\n'
    base=1000
    for i in $(seq 0 11); do
      prop=4640000; run=7
      [[ $i == 5 || $i == 6 ]] && { prop=$(( 4640000 + i * 100000 )); run=3; }
      printf '%d,%d,0,%d,%d,0.8900,0,0,%d,%d,%d\n' $(( base + i * 5 )) $run $(( 100 + i * 400 )) $prop $(( 200 + i * 465 )) $(( 9000 + i * 8000 )) $(( 200 + i * 465 ))
    done
  } > "$OUT/mixed.csv"
  mixed=$(integrate_cycle "$OUT/mixed.csv" 7)
  echo "mixed[$mixed]"
  [[ $(plat_val int_windows "$mixed") -le 5 ]] \
    && echo "OK: the two prefill windows are cut out of the interval, not averaged into it" \
    || echo "BUG: the prefill windows leaked into the interval"
  echo "--- guards ---"
  printf 'time,running,waiting,gen_tokens,prompt_tokens,usage,preempt,cached_prompt,iter_count,iter_sum,zero_steps\n1,0,0,0,0,0,0,0,0,0,0\n' > "$OUT/short.csv"
  echo "short[int=$(integrate_cycle "$OUT/short.csv" 7)]"
  after_cell_series XX n7 3 9990 || echo "OK: a short series refuses to close"
  after_cell_series R2 n7 60 1000 "$OUT/pool-R2-1000.csv" 2>/dev/null
  : > "$OUT/pool-R2-1000.csv"; echo "time,x" >> "$OUT/pool-R2-1000.csv"
  after_cell_series R2 n7 60 1000 || echo "OK: a missing per-boot series refuses to close"
  echo "--- no-anchor cloud is a SKIP, never a -999% ---"
  rows_header > "$ROWS"
  echo "anchor with no cloud rows: [$(anchor_median cycle_int_ms n7)]"
  grep -qE 'is -999(\.00)?%|-999\.00' "$STATUS" && echo "BUG: a -999 sentinel verdict reached STATUS" || echo "OK: no -999 sentinel verdict in STATUS"
  census_skip_if_no_cloud() {
    local m; m=$(anchor_median cycle_int_ms n7)
    [[ -n $m ]] || { st AC5-SKIP 0 "SKIP: no carried-over cloud rows; the census compares nothing"; return 0; }
    return 0
  }
  census_skip_if_no_cloud
  echo "--- clouds: tight passes, wide stops ---"
  mkcloud() {
    rows_header > "$ROWS"
    local i b cyc ttft
    for i in 1 2 3; do b=$i
      cyc=$(awk -v i="$b" -v w="$2" 'BEGIN{printf "%.2f", 43.0 + i * w}')
      ttft=$(awk -v i="$i" -v w="$3" 'BEGIN{printf "%.1f", 264 + i * w}')
      printf 'R%d\t16741%d\tcounter\tn7\t67\t7\t660,375\t%s\t312\t356\t13,000\t80\t59\t810\t4.9\t0\t97\t4.85\t0\t%s\t1670\t1780\t93.1\t0.500\t0.500\t42.98\t7\tyes\t41.87\t33.9\t760.0\t5,340,298\t%s\t30.2\t2800\t43.05\tok\thist[7:60]\tgen=760 cycleC=41.87\tint=%s int_s=30.2\n' \
        "$i" "$i" "$ttft" "$cyc" "$cyc" "$cyc" >> "$ROWS"
    done
  }
  mkcloud 0 0.02 0.02; kill_switch cycle_int_ms && echo "OK: a 0.1% integrated cloud passes the ${CLOUD_GATE_PCT}% gate"
  mkcloud 0 0.9 0.02; kill_switch cycle_int_ms || echo "OK: a 4% integrated cloud trips the ${CLOUD_GATE_PCT}% gate"
  echo "--- every emitted row carries exactly the header's column count ---"
  rows_header > "$ROWS"
  emit_row RW 1 counter n7 "$OUT/clean-missing.log" "$(printf 'a\tb')" >/dev/null 2>&1 || true
  printf '| 67 | 7 | 660,223 | 264.0 | 312.0 | 350.0 | 13,208 | 82 | 59.7 | 819 | 4.92 | 0 | 97 | 4.95 | 0 | 43.10 |\n' > "$OUT/w.log"
  emit_row RW 1 counter n7 "$OUT/w.log" "$(printf 'a\tb\tc\td\te\tf\tg\th\ti\tj\tk\tl\tm\tn\to\tp\tq\tr\ts\tt')" \
    && [[ $(awk -F'\t' 'NR == 2 { print NF }' "$ROWS") == $(awk -F'\t' 'NR == 1 { print NF }' "$ROWS") ]] \
    && echo "OK: a 20-field extra block lands on the 40-column header" \
    || echo "BUG: the emitted row width does not match the header"
  emit_row RW2 1 counter n7 "$OUT/w.log" "$(printf 'a\tb\tc')" >/dev/null 2>&1 \
    && echo "BUG: a short extra block was written" \
    || echo "OK: a short extra block is refused with a width message"
  echo "--- a draw with no interval keeps its TTFT claim and loses only the cycle claim ---"
  rows_header > "$ROWS"
  printf 'R1\t167410\tcounter\tn7\t67\t7\t660,375\t264.2\t312\t356\t13,000\t80\t59\t810\t4.9\t0\t97\t4.85\t0\t43.00\t1670\t1780\t93.1\t0.500\t0.500\t42.98\t7\tyes\t41.87\t33.9\t760.0\t5,340,298\t-\tabsent\tabsent\tabsent\tok\thist[7:60]\tgen=760 cycleC=41.87\tint=- reason=below-floor span=8.0s calls=640\n' >> "$ROWS"
  echo "no cycle cloud from one draw: $(cloud_spread cycle_int_ms n7)"
  [[ $(awk -F'\t' 'NR==2 { print $37 }' "$ROWS") == ok ]] \
    && echo "OK: a draw with no interval keeps its TTFT claim and loses only the cycle claim" \
    || echo "BUG: the missing interval voided the row"
  echo "--- sigma table and the night-2 verdict ---"
  mkc1() {
    local i v
    for i in 0 1 2; do
      v=$(awk -v i="$i" -v w="$1" 'BEGIN{printf "%.2f", 67.2 + i * w}')
      printf 'R%d\t18091%d\tcounter\tc1\t100\t1\t985,703\t%s\t67.4\t87.8\t11,200\t47\t199\t208\t4.94\t0\t100\t4.95\t0\t24.75\t2490\t831\t33.9\t0.750\t0.250\t118.04\t1\tyes\t24.55\t5.0\t204.1\t\t24.75\t15.1\t2436\t24.75\tok\thist[1:3]\tgen=204 cycleC=24.55\tint=24.75 int_s=15.1\n' \
        $((4 + i)) "$i" "$v" >> "$ROWS"
    done
  }
  mkcloud 0 0.05 0.05
  mkc1 0.05
  write_sigma "$ROWS" "$OUT/sigma2.json" '^R[1-6]$' "cellstub"
  echo "sigma keys: $(grep -oE '"(n7|c1)\.[a-z_0-9]+"' "$OUT/sigma2.json" | tr -d '"' | tr '\n' ' ')"
  echo "c1.ttft: $(grep '"c1.ttft"' "$OUT/sigma2.json")"
  verdict "$OUT/sigma2.json" >/dev/null
  pairing_floor >/dev/null && echo "OK: the pairing floor reads the three C1 accwin medians"
  mkcloud 0 2.0 2.0; mkc1 2.5
  write_sigma "$ROWS" "$OUT/wide.json" '^R[1-6]$' "cellstub wide"
  verdict "$OUT/wide.json" >/dev/null
  grep -q "verdict=NO-GO" <(tail -1 "$STATUS") \
    && echo "OK: a re-anchor cloud wider than the 3-5% effect band stops night 2" \
    || echo "BUG: a wide cloud was let through"
  echo "--- the night budget skips with a reason, it does not silently truncate ---"
  CAMPAIGN_T0=$(( $(date +%s) - 999999 ))
  fire_over 2400 G8-greedy-panel && echo "OK: a spent budget skips the step and names it" || echo "BUG: a spent budget was ignored"
  CAMPAIGN_T0=$(date +%s)
  fire_over 2400 G8-greedy-panel || echo "OK: a fresh budget runs the step"
  echo "--- gates ---"
  printf 'pool_tokens=5,340,298\nmax_num_batched_tokens=9728\nmax_num_seqs_line=\x27max_num_seqs\x27: 8\ndecode_grid_line=decode_cudagraph_capture_request_sizes\x27: [1, 2, 3, 4, 5, 6, 7, 8]\nnum_speculative_tokens=4\ngroup_sizes=kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)\nzero_token_metric_lines=0\nquant_env_state=arm=0 min_m=1\nquant_arm_on=0\nquant_min_m=1\nforeign_env_lines=0\nprofile_route_lines=0\nerror_lines=0\ntraceback_lines=0\nclaim_line_lines=0\nclaim_line=\nt2_wiring_lines=0\nspeculative_config=speculative_config\x27: {\x27method\x27: \x27mtp\x27\n' > "$OUT/boot-prod.txt"
  sed 's/zero_token_metric_lines=0/zero_token_metric_lines=4/' "$OUT/boot-prod.txt" > "$OUT/boot-counter.txt"
  gate "$OUT/boot-prod.txt" prod && echo "OK: shipped boot accepted" || echo "BUG: shipped boot rejected"
  gate "$OUT/boot-counter.txt" counter && echo "OK: counter boot accepted" || echo "BUG: counter boot rejected"
  sed 's/zero_token_metric_lines=4/zero_token_metric_lines=0/' "$OUT/boot-counter.txt" > "$OUT/boot-noz.txt"
  gate "$OUT/boot-noz.txt" counter || echo "OK: a counter tree without the step counter is rejected"
  sed 's/quant_arm_on=0/quant_arm_on=1/; s/quant_min_m=1/quant_min_m=1/; s/claim_line_lines=0/claim_line_lines=5/' "$OUT/boot-counter.txt" > "$OUT/boot-arm-minm1.txt"
  gate "$OUT/boot-arm-minm1.txt" arm-p2048 || echo "OK: an arm boot at the wrong floor is rejected (serve-4x-1m.sh pins MIN_M=1)"
  sed 's/quant_min_m=1/quant_min_m=2048/' "$OUT/boot-arm-minm1.txt" | sed 's/claim_line=$/claim_line=Dense bf16 linears scored as W8A8 int8 via CUTLASS from batch M=2048: 39 of 151/; s/pool_tokens=5,340,298/pool_tokens=5,173,134/' > "$OUT/boot-arm.txt"
  gate "$OUT/boot-arm.txt" arm-p2048 && echo "OK: arm=1 min_m=2048 boot accepted" || echo "BUG: the arm-P boot was rejected"
  sed 's/t2_wiring_lines=0/t2_wiring_lines=1/' "$OUT/boot-arm.txt" > "$OUT/boot-t2.txt"
  gate "$OUT/boot-t2.txt" arm-p2048 || echo "OK: a tier T2 line means the wrong bundle and is rejected"
  sed 's/claim_line_lines=5/claim_line_lines=4/' "$OUT/boot-arm.txt" > "$OUT/boot-claim4.txt"
  gate "$OUT/boot-claim4.txt" arm-p2048 || echo "OK: four claim lines instead of five is rejected"
  echo "--- pool bands ---"
  sed 's/pool_tokens=5,340,298/pool_tokens=5,173,134/' "$OUT/boot-arm.txt" > "$OUT/boot-arm-pool.txt"
  gate "$OUT/boot-arm-pool.txt" arm-p2048 >/dev/null 2>&1; grep -m1 'POOL-arm-p2048' "$STATUS" | cut -c1-190
  sed 's/pool_tokens=5,340,298/pool_tokens=5,330,000/' "$OUT/boot-arm.txt" > "$OUT/boot-arm-pool0.txt"
  gate "$OUT/boot-arm-pool0.txt" arm-p2048 >/dev/null 2>&1; grep -m2 'POOL-arm-p2048' "$STATUS" | tail -1 | cut -c1-190
  echo "--- G10 capture invariant ---"
  post_banner_slice() { printf "non-default args: {'max_num_batched_tokens': 9728, 'max_num_seqs': 8, 'decode_cudagraph_capture_request_sizes': [1, 2, 3, 4, 5, 6, 7, 8], 'speculative_config': {'method': 'mtp', 'num_speculative_tokens': 4}}\n"; }
  g10 "$OUT/boot-arm.txt" && echo "OK: the shipped grid 8 x (1+4) = 40 rows is far under the 2048 floor"
  post_banner_slice() { printf "non-default args: {'max_num_seqs': 80, 'decode_cudagraph_capture_request_sizes': [1, 8, 16, 400], 'speculative_config': {'method': 'mtp', 'num_speculative_tokens': 4}}\n"; }
  g10 "$OUT/boot-arm.txt" && echo "OK: the arm-B lattice grid 400 x (1+4) = 2000 rows still clears a 2048 floor (SPEC 3.1's static invariant)"
  post_banner_slice() { printf "non-default args: {'max_num_seqs': 80, 'decode_cudagraph_capture_request_sizes': [1, 8, 16, 500], 'speculative_config': {'method': 'mtp', 'num_speculative_tokens': 4}}\n"; }
  g10 "$OUT/boot-arm.txt" || echo "OK: a 500 x (1+4) = 2500-row capture crosses the floor and is rejected"
  echo "--- env value mapping ---"
  printf 'VLLM_QWEN4EXP_DENSE_W8A8=0\0VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=1\0VLLM_QWEN4EXP_PP_INT8_HOP=1\0' > "$OUT/env-off"
  printf 'VLLM_QWEN4EXP_DENSE_W8A8=1\0VLLM_QWEN4EXP_DENSE_W8A8_MIN_M=2048\0' > "$OUT/env-arm"
  q_off=$(QUANT_ENV_SRC=$OUT/env-off quant_env_state); q_arm=$(QUANT_ENV_SRC=$OUT/env-arm quant_env_state)
  [[ $(env_on "$q_off" arm) == 0 && $(env_value "$q_off" min_m) == 1 ]] && echo "OK: shipped env [$q_off] reads arm=0 min_m=1" || echo "BUG: shipped env mis-maps"
  [[ $(env_on "$q_arm" arm) == 1 && $(env_value "$q_arm" min_m) == 2048 ]] && echo "OK: arm-P env [$q_arm] reads arm=1 min_m=2048" || echo "BUG: arm-P env mis-maps"
  echo "--- salt audit ---"
  mkdir -p "$OUT/logs"
  salt_audit stub 167410 && echo "OK: an unused salt set passes the audit"
  printf 'label\tsalt\tmode\tshape\n' > "$OUT/logs/rows.tsv"
  printf 'B9\t167500\tcounter\tn7\t67\t7\tx\t1\t1\t1\t1\t1\t1\t1\t1\t0\t1\t4.9\t0\t43\t1\t1\t1\t0.5\t0.5\t1\t7\tyes\t41\t33\t760\t\tx\tok\tz\ty\tz\nC9\t180911\tcounter\tc1\t100\t1\tx\t1\t1\t1\t1\t1\t1\t1\t1\t0\t1\t4.9\t0\t43\t1\t1\t1\t0.5\t0.5\t1\t7\tyes\t41\t33\t760\t\tx\tok\tz\ty\tz\n' >> "$OUT/logs/rows.tsv"
  SALT_DIR=$OUT/logs salt_audit widths "167507:7" "180910:1" || echo "BUG: a single-stream salt below 180911 was refused"
  SALT_DIR=$OUT/logs salt_audit tight "180911:1" || echo "OK: the stream range of a spent single-stream salt is still refused"
  printf 'label\tsalt\tmode\tshape\nB9\t167500\tcounter\tn7\t67\t7\tx\t1\t1\t1\t1\t1\t1\t1\t1\t0\t1\t4.9\t0\t43\t1\t1\t1\t0.5\t0.5\t1\t7\tyes\t41\t33\t760\t\tx\tok\tz\ty\tz\n' > "$OUT/logs/rows.tsv"
  SALT_DIR=$OUT/logs salt_audit busy 167505 || echo "OK: a salt whose stream range overlaps a spent one is refused"
  SALT_DIR=$OUT/logs salt_audit just-past 167511 && echo "OK: the draw after the spent n7 range (167500..167506) is clean"
  SALT_DIR=$OUT/logs salt_audit far 167620 && echo "OK: a salt 120 above the spent one passes"
  echo "--- night 2: a sub-floor battery failure re-draws, an at-floor one aborts ---"
  batt_calls=0
  battery() {
    batt_calls=$(( batt_calls + 1 ))
    if [[ $1 == STUBrepro || $batt_calls -le 1 ]]; then
      printf '          family    ok\n    array_nested    3/3\n  braces_unicode    2/3\n       two_calls    3/3\n\nvalid tool-call rate: 26/27 = 96.3%%\n' > "$OUT/battery-$1.log"
      return 1
    fi
    printf '          family    ok\n    array_nested    3/3\n  braces_unicode    3/3\n       two_calls    3/3\n\nvalid tool-call rate: 27/27 = 100.0%%\n' > "$OUT/battery-$1.log"
    return 0
  }
  qual=0; rc=0; batt_calls=0
  battery_step STUBsub >/dev/null 2>&1
  grep -q 'BATTERY-NONREPRO-STUBsub|0' "$STATUS" && (( qual == 0 )) && (( batt_calls == 2 )) \
    && echo "OK: a sub-floor family failure re-drew, passed, and did not trip the quality abort" || echo "BUG: a sub-floor failure was read as an arm quality result"
  qual=0; rc=0; batt_calls=0
  battery_step STUBrepro >/dev/null 2>&1
  grep -q 'BATTERY-REPRO-STUBrepro|1' "$STATUS" && (( qual == 1 )) \
    && echo "OK: a sub-floor failure that reproduces is still a quality result" || echo "BUG: a reproducing failure was called a lottery"
  battery() {
    batt_calls=$(( batt_calls + 1 ))
    printf '          family    ok\n    long_context    2/3\n       two_calls    3/3\n\nvalid tool-call rate: 26/27 = 96.3%%\n' > "$OUT/battery-$1.log"
    return 1
  }
  qual=0; rc=0; batt_calls=0
  battery_step STUBfloor >/dev/null 2>&1
  grep -q 'BATTERY-ATFLOOR-STUBfloor|1' "$STATUS" && (( batt_calls == 1 )) && (( qual == 1 )) \
    && echo "OK: an at-floor (long_context) failure aborts on the first read with no re-draw" || echo "BUG: an at-floor failure was waved through or re-drawn"
  echo "--- night 2: the arm claim sites and the census gate ---"
  printf 'pool_tokens=5,173,134\nmax_num_batched_tokens=9728\nmax_num_seqs_line=\x27max_num_seqs\x27: 8\ndecode_grid_line=decode_cudagraph_capture_request_sizes\x27: [1, 2, 3, 4, 5, 6, 7, 8]\nnum_speculative_tokens=4\ngroup_sizes=kv cache group sizes (3232, 3232, 3232, 3232, 8, 3232)\nzero_token_metric_lines=4\nquant_env_state=arm=1 min_m=2048 \nquant_arm_on=1\nquant_min_m=2048\nforeign_env_lines=0\nprofile_route_lines=0\nerror_lines=0\ntraceback_lines=0\nclaim_line_lines=5\nclaim_line=Dense bf16 linears scored as W8A8 int8 via CUTLASS from batch M=2048: 39 of 151\nclaim_sites=3/14 33/128 36/138 36/138 39/151 \nt2_wiring_lines=0\nspeculative_config=speculative_config\x27: {\x27method\x27: \x27mtp\x27\n' > "$OUT/boot-arm-n2.txt"
  gate "$OUT/boot-arm-n2.txt" arm-p2048 >/dev/null 2>&1 && claim_sites_eq "$OUT/boot-arm-n2.txt" >/dev/null && grep -q 'G1-SITES|0' <(tail -1 "$STATUS") \
    && echo "OK: an arm boot at the certified 147 sites passes the claim-site gate" || echo "BUG: the certified arm boot was refused"
  sed 's|claim_sites=3/14 33/128 36/138 36/138 39/151|claim_sites=3/14 33/128 36/138 36/138 40/151|' "$OUT/boot-arm-n2.txt" > "$OUT/boot-arm-moved.txt"
  claim_sites_eq "$OUT/boot-arm-moved.txt" >/dev/null 2>&1 || echo "OK: a moved count (40 of 151) aborts: the arm is not the arm"
  sed 's/claim_line_lines=5/claim_line_lines=4/' "$OUT/boot-arm-n2.txt" > "$OUT/boot-arm-4site.txt"
  claim_sites_eq "$OUT/boot-arm-4site.txt" >/dev/null 2>&1 || echo "OK: four claim sites instead of five aborts"
  gate "$OUT/boot-arm-n2.txt" arm-p2048 >/dev/null 2>&1 && echo "OK: the arm timing boot is accepted without a profiler route"
  gate "$OUT/boot-arm-n2.txt" arm-p2048-census >/dev/null 2>&1 || echo "OK: a census boot with no /start_profile route is rejected"
  sed 's/profile_route_lines=0/profile_route_lines=1/' "$OUT/boot-arm-n2.txt" > "$OUT/boot-arm-census.txt"
  gate "$OUT/boot-arm-census.txt" arm-p2048-census >/dev/null 2>&1 && echo "OK: a census boot carrying the profiler route is accepted"
  gate "$OUT/boot-arm-census.txt" arm-p2048 >/dev/null 2>&1 || echo "OK: a profiler route on a timing boot is still rejected"
  echo "--- night 2: the paired C1 delta table shape ---"
  rows_header > "$ROWS"
  printf 'R6\t180910\tcounter\tc1\t100\t1\t985,703\t67.3\t67.4\t87.8\t11,188\t47\t199\t208\t4.94\t0\t100\t4.76\t0\t24.75\t2490\t831\t33.9\t0.750\t0.250\t118.04\t1\tyes\t24.55\t5.0\t204.1\t\t24.29\t15.1\t2436\t24.29\tok\thist[1:3]\tgen=204 cycleC=24.55\tint=24.29 int_s=15.1\n' >> "$ROWS"
  printf 'P1\t180910\tarm-p2048\tc1\t100\t1\t985,703\t64.1\t64.2\t84.6\t11,650\t47\t199\t208\t4.94\t0\t100\t4.90\t0\t24.75\t2490\t831\t33.9\t0.750\t0.250\t118.04\t1\tyes\t24.55\t5.0\t204.1\t5,173,134\t24.72\t15.1\t2436\t24.72\tok\thist[1:3]\tgen=204 cycleC=24.55\tint=24.72 int_s=15.1\n' >> "$ROWS"
  p_ttft=$(awk -F'\t' 'NR>1 && $4=="c1" && $3=="arm-p2048" && $2==180910 && $37=="ok" {print $8+0}' "$ROWS" | tail -1)
  c_ttft=$(awk -F'\t' 'NR>1 && $4=="c1" && $1=="R6" && $37=="ok" {print $8+0}' "$ROWS" | tail -1)
  awk -v a="$p_ttft" -v c="$c_ttft" 'BEGIN { d = (a - c) * 100 / c; if (d < -2.8 && d > -6.0) exit 0; exit 1 }' \
    && echo "OK: the paired lookup reads arm=$p_ttft vs control=$c_ttft as a $(( $(awk -v a="$p_ttft" -v c="$c_ttft" 'BEGIN{printf "%.0f",(a-c)*100/c}') ))% TTFT move" \
    || echo "BUG: the paired arm/control lookup did not yield a plausible TTFT move"
  echo "--- night 2: sigma over arm rows ---"
  write_sigma "$ROWS" "$OUT/sigma-arm.json" '^P1$' "cellstub arm"
  grep -q '"c1.ttft"' "$OUT/sigma-arm.json" && echo "OK: the arm sigma table builds from P1 rows" || echo "BUG: no arm sigma table"
  echo "--- night 3: the fire-5 content sanity and the single-pair table ---"
  printf 'trial 1 4.40\ntrial 2 4.44\ntrial 3 4.41\nMEAN 4.417  n=3\n' > "$OUT/accwin-low.log"
  printf 'trial 1 4.97\ntrial 2 4.96\ntrial 3 4.97\nMEAN 4.966  n=3\n' > "$OUT/accwin-high.log"
  [[ $(accwin_mean "$OUT/accwin-low.log") == 4.417 ]] && echo "OK: the content-sanity reader takes the MEAN off an accept_window log" || echo "BUG: the accept_window MEAN line did not parse"
  tau_stop_hit "$(accwin_mean "$OUT/accwin-low.log")" && echo "OK: a 4.417 content sanity is under the 4.6 stop, so fire 5 spends no cell" || echo "BUG: an under-stop boot was allowed to draw"
  tau_stop_hit "$(accwin_mean "$OUT/accwin-high.log")" || echo "OK: a 4.966 content sanity clears the stop"
  tau_stop_hit "" && echo "OK: an absent content-sanity read is treated as under the stop" || echo "BUG: a missing MEAN let fire 5 draw blind"
  cp "$ROWS" "$OUT/rows-n3.tsv"
  awk -F'\t' 'BEGIN{OFS="\t"} $1=="P1" && $2==180910 { $1="P3"; $8="63.9"; $11="11,640"; $33="24.35"; $37="ok"; print }' "$ROWS" >> "$OUT/rows-n3.tsv"
  ROWS_KEEP=$ROWS; ROWS=$OUT/rows-n3.tsv
  p3t=$(paired_c1_table "$OUT" P3 180910:R6)
  n3d=$(tail -1 "$p3t" | cut -f5)
  grep -qE '^-5\.[0-9]{2,3}$' <(printf '%s\n' "$n3d") && echo "OK: the fire-5 pair reads arm 63.9 against R6 67.3 as ${n3d}% TTFT" || echo "BUG: the fire-5 pair table did not yield a plausible TTFT delta"
  n3w=$(tail -1 "$p3t" | awk -F'\t' '{print NF}')
  [[ $n3w == 12 ]] && echo "OK: the fire-5 pair row carries 12 columns" || echo "BUG: the fire-5 pair row is $n3w columns wide"
  printf 'P4\t180910\tarm-p2048\tc1\t100\t1\t985,703\t64.0\t64.1\t84.7\t11,274\t47\t199\t208\t4.13\t0\t100\t4.13\t0\t24.75\t2490\t831\t33.9\t0.750\t0.250\t118.04\t1\tyes\t24.55\t5.0\t204.1\t5,173,134\t24.35\t15.1\t2436\t24.35\tacc_len=4.13\thist[1:3]\tgen=204 cycleC=24.55\tint=24.35 int_s=15.1\n' >> "$OUT/rows-n3.tsv"
  p4t=$(paired_c1_table "$OUT" P4 180910:R6)
  [[ $(tail -1 "$p4t" | cut -f3) == na && $(tail -1 "$p4t" | cut -f12) == acc_len=4.13 ]] \
    && echo "OK: an acc_len void reads na in the pair table and names its flag" || echo "BUG: a voided draw entered the paired delta"
  ROWS=$ROWS_KEEP
  rm -rf "$OUT"; exit 0
fi

if [[ ${1:-} == --salt-check ]]; then
  OUT=$(mktemp -d); STATUS=$OUT/STATUS.log
  SALT_DIR=${SALT_DIR:-$V/logs} salt_audit check "${@:2}" && echo "SALTS CLEAN" || echo "SALTS BUSY"
  rm -rf "$OUT"; exit $?
fi

# reindex_rows <dir>: rebuild the residency, plateau and interval columns of a
# rows.tsv from the per-boot series beside it. Those three columns are pure
# functions of the CSV, so a table whose columns were misaligned by an emit bug can
# be repaired from the archived series instead of being re-measured on the box.
reindex_rows() {
  local dir=$1 rows tmp
  rows=$dir/rows.tsv
  tmp=$dir/rows.fixed.tsv
  local label salt conc csv
  awk -F'\t' 'NR == 1 { print; exit }' "$rows" > "$tmp"
  while IFS=$'\t' read -r label salt _mode shape _fill conc rest; do
    [[ $label == label ]] && continue
    csv=$dir/pool-$label-$salt.csv
    [[ -f $csv ]] || { st REINDEX-SKIP 1 "no series for $label-$salt"; continue; }
    if [[ $shape == c1 ]]; then conc=1; elif [[ $shape == n7 ]]; then conc=7; fi
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$label" "$salt" "$_mode" "$shape" "$_fill" "$conc" \
      $(awk -F'\t' -v l="$label" 'NR > 1 && $1 == l { for (i = 7; i <= 20; i++) printf "%s ", $i }' "$rows") \
      $(awk -F'\t' -v l="$label" 'NR > 1 && $1 == l { for (i = 21; i <= 37; i++) printf "%s ", $i }' "$rows") \
      "$(residency "$csv" "$conc")" "$(plateau_read "$csv" "$conc" 1)" "$(integrate_cycle "$csv" "$conc")" >> "$tmp"
  done < "$rows"
  printf '%s' "$(awk -F'\t' 'NR > 1 { print NF }' "$tmp" | sort -u | tr '\n' ' ')" > "$dir/.reindex-widths"
  st REINDEX 0 "wrote $tmp widths=[$(cat "$dir/.reindex-widths")] rows=$(( $(wc -l < "$tmp") - 1 ))"
}

if [[ ${1:-} == --reindex ]]; then
  OUT=${2:-.}; STATUS=$OUT/STATUS-reindex.log; ROWS=$OUT/rows.tsv
  reindex_rows "$OUT"
  exit 0
fi

if [[ ${1:-} == --selftest ]]; then
  st SELFTEST 0 "$(bootmark) zero_lines=$(counter_metric_lines) quant_env=[$(quant_env_state)] foreign_env=$(foreign_env_lines) serve_sha256=$(sha256sum "$SERVE" | cut -c1-16) bench=$( [[ -f $BENCH ]] && echo present || echo MISSING ) corpus=$( [[ -s $CORPUS ]] && echo present || echo MISSING ) battery=$( [[ -f $BATTERY ]] && echo present || echo MISSING )"
  boot_check "$OUT/selftest-boot.txt" "$( [[ $(counter_metric_lines) -ge 1 ]] && echo counter || echo prod )"
  cat "$OUT/selftest-boot.txt"
  idle_gate selftest 30 && echo "idle: yes" || echo "idle: NO"
  pool_watch start "$OUT/selftest-pool.csv" $$
  sleep 12
  pool_watch stop
  echo "target guess: $(series_target "$OUT/selftest-pool.csv")"
  echo "residency: $(residency "$OUT/selftest-pool.csv" 7)"
  echo "plateau: $(plateau_read "$OUT/selftest-pool.csv" 7 "$(counter_metric_lines)")"
  echo "interval: $(integrate_cycle "$OUT/selftest-pool.csv" 7)"
  echo "anchor medians with no rows yet: [$(anchor_median cycle_int_ms n7)] [$(anchor_median cycle_ms n7)]"
  exit 0
fi

FIRE=all
BOOTS=R1,R2,R3,R4,R5,R6
while (( $# > 0 )); do
  case $1 in
    --fire) FIRE=${2:-all}; shift 2 ;;
    --boots) BOOTS=${2:-$BOOTS}; shift 2 ;;
    *) shift ;;
  esac
done
want() { [[ ",$BOOTS," == *",$1,"* ]]; }

trap on_exit EXIT
trap 'exit 143' INT TERM

st BOOT-LIST 0 "fire=$FIRE boots=$BOOTS"
st START 0 "host=$(hostname) out=$OUT prod=$PROD_SHA counter=$CT_SHA dec=$DEC salts_c7[${SALTS_C7[*]}] salts_c1[${SALTS_C1[*]}] ref_salt=$REF_BATTERY_SALT estimator=integrated(SPEC 6.1) cupti=off"
[[ -f $ROWS ]] && mv "$ROWS" "$ROWS.$(date -u +%Y%m%dT%H%M%SZ)"
rows_header > "$ROWS"
# Night 2 (fire 3) pairs by salt against the fire-2 control rows, so it carries the
# R-series from the previous archived table even though it boots no R label itself.
if [[ $BOOTS != *R1* || $FIRE == 3 || $FIRE == 4 ]]; then
  PREV_ROWS=$(ls -1t "$ROWS".2* 2>/dev/null | head -1)
  if [[ -n ${PREV_ROWS:-} ]] && grep -qE '^R[1-6]' "$PREV_ROWS"; then
    grep -E '^R[1-6]' "$PREV_ROWS" >> "$ROWS"
    st SEED-CLOUD 0 "carried the re-anchor rows from $PREV_ROWS so a subset fire still has its cloud"
  elif [[ -s $OUT/../0005B/rows.tsv ]] && grep -qE '^R[1-6]' "$OUT/../0005B/rows.tsv"; then
    grep -E '^R[1-6]' "$OUT/../0005B/rows.tsv" >> "$ROWS"
    st SEED-CLOUD 0 "carried the re-anchor rows from the live $OUT rows.tsv"
  else
    st SEED-CLOUD 0 "SKIP: no earlier R-series rows on disk; the cloud builds as this fire boots"
  fi
fi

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
  RESTORED=1
  exit 1
fi
if grep -qE -- 'VLLM_PP_PHASE_ALIGN|VLLM_MOE_UNION_PROBE|--max-num-seqs 12|48, 55, 56' "$LAUNCH" "$SERVE"; then
  st PREFLIGHT-ABORT 1 "a leftover experiment flag or the arm-B launcher config sits in $LAUNCH or $SERVE; this session needs the shipped launch config"
  RESTORED=1
  exit 1
fi
for f in "$BENCH" "$BATTERY" "$NEEDLES" "$CAPTURE" "$QDIFF"; do
  [[ -f $f ]] || st PREFLIGHT-WARN 1 "$f is missing on the box"
done
if [[ $FIRE == 1 || $FIRE == all ]]; then
  [[ -s $CORPUS ]] || st PREFLIGHT-ABORT 1 "the capture corpus $CORPUS is missing; G7 and G8 have no fixed prompt set"
fi
if [[ $FIRE == 2 || $FIRE == all ]]; then
  planned=""
  for e in "${BOOT_PLAN[@]}"; do
    want "${e%%=*}" || continue
    shape=${e#*=}; shape=${shape%%:*}; salt=${e##*:}
    [[ $shape == census ]] && continue
    conc=$C1_CONC; [[ $shape == n7 ]] && conc=$N7_CONC
    planned="$planned $salt:$conc"
  done
  salt_audit fire2 "${planned# }" \
    || { st PREFLIGHT-ABORT 1 "a salt this run will draw overlaps a salt the box spent in the last 24 h"; RESTORED=1; exit 1; }
  [[ $(git -C "$V/vllm" rev-parse -q --verify "$CT_SHA^{tree}" 2>/dev/null) == "$CT_TREE" ]] \
    || { st PREFLIGHT-ABORT 1 "the counter tip $CT_SHA is not in $V/vllm (tree=$(git -C "$V/vllm" rev-parse -q --verify "$CT_SHA^{tree}" 2>/dev/null)); deploy would land on the wrong tree"; RESTORED=1; exit 1; }
fi
if [[ $FIRE == 3 || $FIRE == 4 || $FIRE == all ]]; then
  [[ -s $CORPUS ]] || st PREFLIGHT-ABORT 1 "the capture corpus $CORPUS is missing; fire 3 quality gates have no fixed prompt set"
  night2_preflight
fi
if [[ $FIRE == 5 ]]; then
  night2_preflight
  [[ -s $OUT/sigma2.json ]] || st PREFLIGHT-WARN 1 "no sigma2.json on disk; the paired read uses the carried R6 row only"
fi
if [[ $FIRE == 3 ]]; then
  [[ -s $OUT/sigma2.json ]] || st PREFLIGHT-WARN 1 "no sigma2.json on disk; the paired C1 verdict will read its control rows from rows.tsv only"
fi
idle_gate preflight || { st PREFLIGHT-ABORT 1 "endpoint not idle at preflight: another tenant"; RESTORED=1; exit 1; }

rc=0
F1RC=0
if [[ $FIRE == 1 || $FIRE == all ]]; then
  fire1; F1RC=$?
  (( F1RC == 0 )) || rc=1
  (( F1RC == 2 )) && st NIGHT-STOP 1 "fire 1 found a shipped-config quality surprise; fire 2 does not run until the reference is clean"
fi
if [[ $FIRE == 2 || $FIRE == all ]]; then
  if (( F1RC == 2 )); then
    st FIRE2-BLOCKED 1 "fire 1 recorded a quality failure on the shipped tree; stopping before fire 2"
  elif (( F1RC != 0 )); then
    st FIRE2-BLOCKED 1 "fire 1 did not close clean; stopping before fire 2"
  else
    fire2 || rc=1
  fi
fi

# Fire 3 arms P2048 and reads gates, quality, then the deciding cells. A quality
# abort returns 2 and skips only the speed cells. Fire 4 runs the G11 census on the
# same tree either way: a kernel census on a live-but-rejected boot separates a
# wiring gap from a real speed null (night-2 card 4.2).
F3RC=0
if [[ $FIRE == 3 || $FIRE == all ]]; then
  fire3; F3RC=$?
  (( F3RC == 0 )) || rc=1
  case $F3RC in
    2) st F3-VERDICT-HINT 1 "fire 3 aborted on a quality floor; the verdict is quality-REGRESSION or LOSSY, read the arm-vs-shipped files" ;;
    1) st F3-VERDICT-HINT 0 "fire 3 spent the deciding cells with a soft miss; run the paired analysis before the verdict" ;;
    0) st F3-VERDICT-HINT 0 "fire 3 clean; run the paired C1 analysis against sigma2" ;;
  esac
fi
if [[ $FIRE == 4 || $FIRE == all ]]; then
  [[ $FIRE == all ]] && st FIRE4-PRECHECK 0 "fire 4 runs on the arm tree even after a fire 3 quality abort (census on the same tree is diagnostic)"
  fire4 || rc=1
fi

# Fire 5 is the night-3 n=3 completion: one arm boot, one content-sanity read, one cell.
F5RC=0
if [[ $FIRE == 5 ]]; then
  want "$P3_ARM_LABEL" || st F5-BOOTS-WARN 1 "--boots does not list $P3_ARM_LABEL; fire 5 reads its plan from BOOT_PLAN and runs the $P3_ARM_LABEL boot anyway"
  fire5; F5RC=$?
  (( F5RC == 0 )) || rc=1
  case $F5RC in
    0) st F5-VERDICT-HINT 0 "fire 5 clean; recompute the paired median over the night-2 rows plus the $P3_ARM_LABEL row" ;;
    2) st F5-VERDICT-HINT 1 "fire 5 voided at the content sanity; no draw was spent, n stays 2" ;;
    *) st F5-VERDICT-HINT 1 "fire 5 spent the draw with a void or a soft miss; read F5-DRAW before touching the verdict" ;;
  esac
fi

st PHASE 0 "restore shipped"
restore || rc=1
unset -f post_banner_slice 2>/dev/null
st SERIES-CHECK 0 "${#SERIES_OK[@]} per-boot series archived: ${SERIES_OK[*]:-none}"
(( ${#SERIES_OK[@]} > 0 )) || [[ $FIRE == 1 || $FIRE == 4 ]] || { st SERIES-FATAL 1 "fire $FIRE closed no per-boot series; the re-anchor is a spend with no re-analysis path"; rc=1; }
st PROD-HEALTH 0 "head=$(git -C "$V/vllm" rev-parse HEAD) tree=$(git -C "$V/vllm" rev-parse 'HEAD^{tree}') unit=$(systemctl --user is-active qwen38-fn.service) health=$(curl -s -m 8 -o /dev/null -w '%{http_code}' "$BASE/health") dropin=$(ls -d "$DROPIN" 2>/dev/null || echo none) last_good=$(cut -d' ' -f1 "$V/state/last_good" 2>/dev/null) zero_lines=$(counter_metric_lines) quant_env=[$(quant_env_state)] $(fmt "$(snap)")"
st DONE $rc "rows=$ROWS fire=$FIRE boots=$BOOTS series=${#SERIES_OK[@]} sigma2=$( [[ -s $OUT/sigma2.json ]] && echo yes || echo no) el=$(elapsed)s"
tar czf "$OUT/sessionB.tgz" -C "$OUT" . 2>/dev/null
st TAR 0 "artifacts=$OUT/sessionB.tgz size=$(du -h "$OUT/sessionB.tgz" 2>/dev/null | cut -f1)"
exit $rc
