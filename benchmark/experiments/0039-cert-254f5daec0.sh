#!/usr/bin/env bash
# 0039: certification campaign for the probe tree e814cd0a26 on base 254f5daec0.
# Runs ON THE BOX. Fire it through ssh-detached-run after the owner actions in
# 0039-cert-254f5daec0.md. It never issues qwen38-fn stop/start/rollback or any
# systemctl control verb. A cell that needs a restart records an OWNER ACTION
# and exits. Read /home/gab/test/vllm/patchset-qwen38-pp/OPS-AGENT.md first.
set -uo pipefail

ROOT=/home/vllm/stacks/qwen38-fn
BENCH=$ROOT/patchset/benchmark
VENV_PY=$ROOT/vllm/.venv/bin/python
GATE=$ROOT/benchmark-run/vllm-cell-gate
URL=http://127.0.0.1:8000
LOG=$ROOT/logs/current.log
OUT=$ROOT/logs/0039-cert
RESULT=$OUT/RESULT.txt
STATUS=$OUT/STATUS.tsv

EXP_HEAD=e814cd0a264efc1124a80013251a5fcece042fda
EXP_TREE=286b4172a7afe016e34016b4c63a45f29b679549
EXP_BANNER='version 0.36.0rc1.dev331+ge814cd0a2'
EXP_WHEEL=254f5daec0b76f223d4e2af103099841103c4380
EXP_SERVE_SHA=82d9ff4fdf713ae3f4b11d9d411a6c983adbb9a9e22ad511049401445460a2e0

SALT_COLD1=300101
SALT_COLD2=300201
SALT_COLD3=300301
SALT_COLD_X=300351
SALT_N7A=300401
SALT_N7B=300501
SALT_N7_X=300551
SALT_AW=300601
SALT_AW2=300701
SALT_BAT1=300801
SALT_BAT2=300901

if [ "${1:-}" = "--plan" ]; then
  echo "PLAN cells: boot-gates, battery x2 (salt $SALT_BAT1 $SALT_BAT2), needles,"
  echo "  accept-window ($SALT_AW, repeat rules per runbook), cold 988k x3"
  echo "  ($SALT_COLD1 $SALT_COLD2 $SALT_COLD3), n7 x2 ($SALT_N7A $SALT_N7B)."
  for f in "$GATE" "$VENV_PY" "$BENCH/bench.py" "$BENCH/accept_window.py" \
           "$BENCH/tool_call_battery.py" "$BENCH/prefix_state_check.py"; do
    [ -e "$f" ] && echo "  OK   $f" || echo "  MISS $f"
  done
  exit 0
fi

mkdir -p "$OUT"

now() { date -u +%Y%m%dT%H%M%SZ; }
log() { printf '%s %s\n' "$(now)" "$*" | tee -a "$OUT/campaign.log"; }
st() { printf '%s\t%s\t%s\n' "$1" "$2" "${3:-}" >> "$STATUS"; log "STATUS $1 rc=$2 ${3:-}"; }
donep() { [ -f "$OUT/DONE-$1" ]; }
markdone() { sync; : > "$OUT/DONE-$1"; }

boot_pid() { systemctl --user show --value -p MainPID qwen38-fn.service; }
banner_line() { grep -n 'startup.py:38].*version 0\.' "$LOG" | tail -1; }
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
      echo "A cert measured across a restart is void. Remaining cells not run."
      echo "OWNER ACTION: re-run the identity phase on the new boot, then refire."
    } > "$OUT/ABORTED.txt"
    st ABORTED-RESTART 3 "bootmark changed"
    exit 3
  fi
}

[ -x "$VENV_PY" ] || { echo "no venv python at $VENV_PY"; exit 4; }
[ -f "$GATE" ] || {
  echo "OWNER ACTION: scp the idle gate tool to the box first:"
  echo "  scp ~/.local/share/toolsmith/tools/bin/vllm-cell-gate vllm@10.0.3.245:$GATE"
  exit 4;
}

# gate_run NAME TIMEOUT CMD...
# Blocks in one call: idle gate, snapshot, child cell, snapshot, SUMMARY line.
# A gate failure or a BOOTMARK-SAME=no voids the campaign.
gate_run() {
  local name=$1 tmo=$2
  shift 2
  local clog=$OUT/$name.log
  check_bootmark
  "$VENV_PY" "$GATE" --base-url "$URL" --attempts 10 --pre-label "$name" -- \
    timeout "$tmo" "$@" > "$clog" 2>&1
  local rc=$?
  grep -E '^(SUMMARY|BOOTMARK_DIFF|GATE_FAIL)' "$clog" >> "$OUT/gates.log"
  if grep -q 'BOOTMARK-SAME=no' "$clog"; then
    {
      echo "ABORTED-RESTART $(now) during cell $name"
      grep 'BOOTMARK_DIFF' "$clog" | tail -1
      echo "OWNER ACTION: boot changed mid-cell. The cert is void. Re-anchor."
    } > "$OUT/ABORTED.txt"
    st "$name-BOOTMARK" 3 "restart under cell"
    exit 3
  fi
  return $rc
}

# ---------- phase 0: identity gate ----------
if ! donep phase0; then
  {
    echo "===== 0.1 IDENTITY (literal) ====="
    echo "TS=$(now)"
    echo "HEAD=$(git -C "$ROOT/vllm" rev-parse HEAD)"
    echo "TREE=$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')"
    echo "DIRTY=$(git -C "$ROOT/vllm" status --porcelain | wc -l)"
    echo "LAST_GOOD=$(cat "$ROOT/state/last_good")"
    echo "INSTALLED_WHEEL=$(cat "$ROOT/state/installed_wheel")"
    echo "BANNER=$(banner_line)"
    echo "MAINPID=$(boot_pid)"
    echo "HEALTH=$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")"
    echo "SERVE_SHA=$(sha256sum "$ROOT/patchset/serve-4x-1m.sh" | cut -d' ' -f1)"
    /home/vllm/.local/bin/stack-switch --status 2>&1 | sed -n '1,12p'
  } > "$OUT/IDENTITY.txt" 2>&1

  fail=""
  [ "$(git -C "$ROOT/vllm" rev-parse HEAD)" = "$EXP_HEAD" ] || fail="$fail HEAD"
  [ "$(git -C "$ROOT/vllm" rev-parse 'HEAD^{tree}')" = "$EXP_TREE" ] || fail="$fail TREE"
  banner_line | grep -q "$EXP_BANNER" || fail="$fail BANNER"
  [ "$(tr -d '[:space:]' < "$ROOT/state/installed_wheel")" = "$EXP_WHEEL" ] || fail="$fail WHEEL"
  [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/health")" = 200 ] || fail="$fail HEALTH"
  if [ -n "$fail" ]; then
    log "IDENTITY-GATE FAIL:$fail"
    {
      echo "IDENTITY-GATE FAIL:$fail"
      echo "Seen: $(banner_line)"
      echo "Wanted: *$EXP_BANNER"
      echo "OWNER ACTION: the compiled artifacts in the served tree may still be"
      echo "from the failed 2026-12-18 restore install. Fix path per runbook:"
      echo "stop, then deploy $EXP_HEAD --wheel $EXP_WHEEL, then refire this script."
    } >> "$OUT/IDENTITY.txt"
    st IDENTITY-FAIL 2 "gate"
    exit 2
  fi
  if [ "$(sha256sum "$ROOT/patchset/serve-4x-1m.sh" | cut -d' ' -f1)" = "$EXP_SERVE_SHA" ]; then
    echo "SERVE_SHA-MATCH=yes" >> "$OUT/IDENTITY.txt"
  else
    echo "SERVE_SHA-MATCH=no (comment drift tolerated, check runbook)" >> "$OUT/IDENTITY.txt"
  fi

  N=$(banner_line | cut -d: -f1)
  tail -n +"$N" "$LOG" | tr -d '\r' > "$OUT/boot-window.log"
  {
    echo "===== 0.2 BOOT GATES (scoped from banner line $N) ====="
    echo "BLOCK3232_COUNT=$(grep -c 'Setting attention block size to 3232' "$OUT/boot-window.log")"
    grep -m1 -oE "max_num_batched_tokens[^0-9]{0,4}9728" "$OUT/boot-window.log" || echo "MAXBATCH=ABSENT"
    grep -m1 -o "'num_speculative_tokens': 4" "$OUT/boot-window.log" || echo "SPEC=ABSENT"
    grep -m1 -o "'prefix_match_unit': 16" "$OUT/boot-window.log" || echo "PMU=ABSENT"
    grep -m1 -o "'block_size': 1616" "$OUT/boot-window.log" || echo "BLOCKPIN-ARG=ABSENT"
    echo "ERROR_COUNT=$(grep -c ERROR "$OUT/boot-window.log")"
    echo "--- exception-ish lines (PP decline text carries one RuntimeError, expected) ---"
    grep -n 'Traceback\|ValueError\|RuntimeError\|AssertionError' "$OUT/boot-window.log" || echo NONE
  } > "$OUT/BOOTGATES.txt" 2>&1
  grep -q "MAXBATCH=ABSENT" "$OUT/BOOTGATES.txt" && { st BOOTGATE-MAXBATCH 2 ""; exit 2; }
  [ "$(grep -o 'BLOCK3232_COUNT=[0-9]*' "$OUT/BOOTGATES.txt" | cut -d= -f2)" -ge 4 ] \
    || { st BOOTGATE-BLOCK3232 2 ""; exit 2; }
  [ "$(grep -o 'ERROR_COUNT=[0-9]*' "$OUT/BOOTGATES.txt" | cut -d= -f2)" = 0 ] \
    || { st BOOTGATE-ERRORS 2 ""; exit 2; }

  {
    echo "===== 0.3 NEW LITERALS OF RECORD (no gate) ====="
    for pat in 'GPU KV cache size' 'kv cache group sizes' 'kv lcm block sizes' \
               'Maximum concurrency' 'PP transport' 'Frontend selection' \
               'Launching Rust frontend' 'GDN prefill kernel' 'draft vocabulary' \
               'Model loading took'; do
      grep -n "$pat" "$OUT/boot-window.log" || echo "ABSENT: $pat"
    done
    echo "--- PLE lines ---"
    grep -in 'pin_memory\|PLE table\|cudaHostRegister\|PLE file gather\|did not pin' \
      "$OUT/boot-window.log" || echo "no PLE pin/fallback line (exact-size mmap path)"
    echo "--- cache_config_info labels ---"
    curl -s "$URL/metrics" | grep -m1 'vllm:cache_config_info' || echo ABSENT
    echo "--- PLE host-table footprint: largest nameless vma Rss per worker pid ---"
    MAIN=$(boot_pid)
    KIDS=$(cat /proc/$MAIN/task/*/children 2>/dev/null | tr ' ' '\n')
    for k in $KIDS; do
      K2=$(cat /proc/$k/task/*/children 2>/dev/null | tr ' ' '\n')
      for w in $K2; do
        CMD=$(tr '\0' ' ' < "/proc/$w/cmdline" 2>/dev/null | cut -c1-30)
        VMA=$(awk 'function flush(){if(anon&&rss+0>m+0)m=rss} /^[0-9a-f]+-/{flush(); anon=($6==""); rss=0; next} /^Rss:/{rss=$2} END{flush(); print m}' \
              "/proc/$w/smaps" 2>/dev/null)
        echo "pid=$w cmd=$CMD largest_anon_rss=${VMA:-NA} kB"
      done
    done
  } > "$OUT/NEWLITERALS.txt" 2>&1

  snapshot_bootmark
  {
    cat "$OUT/IDENTITY.txt"
    echo
    cat "$OUT/BOOTGATES.txt"
    echo
    cat "$OUT/NEWLITERALS.txt"
  } > "$RESULT"
  st PHASE0 0 "identity+bootgates+literals"
  markdone phase0
fi

# ---------- battery x2 ----------
run_battery() {
  local salt=$1
  if ! donep "battery-$salt"; then
    gate_run battery-$salt 900 "$VENV_PY" "$BENCH/tool_call_battery.py" \
      --base-url "$URL" --salt "$salt"
    local rc=$?
    {
      echo
      echo "===== BATTERY salt $salt (rc $rc) ====="
      grep -E 'tool-call battery:|/2 |valid tool-call rate' "$OUT/battery-$salt.log"
      grep '^SUMMARY' "$OUT/battery-$salt.log"
    } >> "$RESULT"
    st BATTERY-$salt $rc "see RESULT"
    markdone "battery-$salt"
  fi
}
run_battery "$SALT_BAT1"
run_battery "$SALT_BAT2"

# ---------- needles ----------
if ! donep needles; then
  gate_run needles 900 "$VENV_PY" "$BENCH/prefix_state_check.py" \
    --base-url "$URL" --depth 60000 --trials 3 --skip-concurrent
  local_rc=$?
  {
    echo
    echo "===== NEEDLES depth 60000 (rc $local_rc) ====="
    grep -E 'needles_ok|cold baseline|VERDICT' "$OUT/needles.log"
    grep '^SUMMARY' "$OUT/needles.log"
  } >> "$RESULT"
  st NEEDLES $local_rc "see RESULT"
  markdone needles
fi

# ---------- accept window ----------
if ! donep window; then
  # sicko:keep accept_window read rule (OPS-AGENT THE RULE 3): only a run returning n=3 is a read.
  got=""
  for salt in "$SALT_AW" "$SALT_AW" "$SALT_AW2"; do
    gate_run aw-$salt-$(now) 900 "$VENV_PY" "$BENCH/accept_window.py" \
      --base-url "$URL" --salt "$salt" --trials 3
    lg=$(ls -t "$OUT"/aw-"$salt"-*.log 2>/dev/null | head -1)
    if [ -n "$lg" ] && grep -qE 'MEAN [0-9.]+ +n=3' "$lg"; then got=$lg; break; fi
    {
      echo
      echo "===== WINDOW salt $salt n<3, not a read ====="
      grep -E 'trial|MEAN' "$lg"
    } >> "$RESULT"
  done
  if [ -n "$got" ]; then
    {
      echo
      echo "===== WINDOW deciding read ($got) ====="
      grep -E 'warm pass|trial[0-9]|MEAN' "$got"
      grep '^SUMMARY' "$got"
    } >> "$RESULT"
    st WINDOW 0 "n=3"
  else
    st WINDOW 5 "no n=3 read"
  fi
  markdone window
fi

# ---------- cold 988k, median of 3 valid draws ----------
run_cold() {
  local salt=$1
  if ! donep "cold-$salt"; then
    gate_run cold-$salt 900 "$VENV_PY" "$BENCH/bench.py" --base-url "$URL" \
      --ctx 1000000 --fills 100 --concurrency 1 --decode 4096 \
      --cooldown 60 --warmup --salt "$salt" --label cold988-$salt \
      --json "$OUT/cold-$salt.json"
    local rc=$?
    {
      echo
      echo "===== COLD 988k salt $salt (rc $rc) ====="
      grep -E '^\| 100|cycle_int|WARNING|tel=' "$OUT/cold-$salt.log"
      grep '^SUMMARY' "$OUT/cold-$salt.log"
    } >> "$RESULT"
    st COLD-$salt $rc "see RESULT"
    markdone "cold-$salt"
  fi
}
run_cold "$SALT_COLD1"
run_cold "$SALT_COLD2"
run_cold "$SALT_COLD3"
valid=$(ls "$OUT"/cold-*.json 2>/dev/null | wc -l)
if [ "${valid:-0}" -lt 3 ]; then
  run_cold "$SALT_COLD_X"
fi

# ---------- n7 pair ----------
run_n7() {
  local salt=$1
  if ! donep "n7-$salt"; then
    gate_run n7-$salt 1200 "$VENV_PY" "$BENCH/bench.py" --base-url "$URL" \
      --ctx 1000000 --fills 67 --concurrency 7 --decode 4096 \
      --cooldown 60 --warmup --salt "$salt" --label n7-$salt \
      --json "$OUT/n7-$salt.json"
    local rc=$?
    {
      echo
      echo "===== N7 salt $salt (rc $rc), rate columns report-only ====="
      grep -E '^\| 67|cycle_int|WARNING|tel=' "$OUT/n7-$salt.log"
      grep '^SUMMARY' "$OUT/n7-$salt.log"
    } >> "$RESULT"
    st N7-$salt $rc "see RESULT"
    markdone "n7-$salt"
  fi
}
run_n7 "$SALT_N7A"
run_n7 "$SALT_N7B"
valid=$(ls "$OUT"/n7-*.json 2>/dev/null | wc -l)
if [ "${valid:-0}" -lt 2 ]; then
  run_n7 "$SALT_N7_X"
fi

# ---------- verdict ----------
"$VENV_PY" - "$OUT" >> "$RESULT" <<'PYEOF'
import json, re, statistics, sys, glob, os
out = sys.argv[1]

def rows(pat):
    r = []
    for f in sorted(glob.glob(os.path.join(out, pat))):
        try:
            d = json.load(open(f))
            if d.get("rows"):
                d["_file"] = os.path.basename(f)
                r.append(d)
        except Exception:
            pass
    return r

def med(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None

def band(v, lo, hi, tol):
    if v is None:
        return "NO-READ"
    if lo <= v <= hi:
        return "PASS"
    if lo * (1 - tol) <= v <= hi * (1 + tol):
        return "WITHIN NOISE"
    return "WITHIN NOISE (faster)" if v < lo else "REGRESSION"

def rate(v, lo, hi, tol):
    if v is None:
        return "NO-READ"
    if lo <= v <= hi:
        return "PASS"
    if lo * (1 - tol) <= v <= hi * (1 + tol):
        return "WITHIN NOISE"
    return "WITHIN NOISE (faster)" if v > hi else "REGRESSION"

res = []
for salt in (300801, 300901):
    lg = os.path.join(out, f"battery-{salt}.log")
    if os.path.exists(lg):
        m = re.search(r"valid tool-call rate: (\d+)/(\d+)", open(lg).read())
        v = f"{m.group(1)}/{m.group(2)}" if m else "NO-READ"
        ok = bool(m) and m.group(1) == m.group(2) == "18"
        res.append(f"TOOL-BATTERY salt {salt}: {v} vs 18/18 -> "
                   + ("PASS" if ok else "REGRESSION"))
lg = os.path.join(out, "needles.log")
if os.path.exists(lg):
    t = open(lg).read()
    nok = len(re.findall(r"needles_ok=True", t))
    grown = [int(g) for g in re.findall(r"grown .*?recomp=\s*(\d+)", t)]
    v = "PASS" if nok == 9 else "REGRESSION"
    if nok == 9 and grown and not all(13 <= g <= 18 for g in grown):
        v = "WITHIN NOISE"
    res.append(f"NEEDLES: {nok}/9 vs 9/9, grown recomp {grown} vs 13-18 -> {v}")
t = ""
for f in sorted(glob.glob(os.path.join(out, "aw-*.log"))):
    t2 = open(f).read()
    if re.search(r"MEAN [0-9.]+ +n=3", t2):
        t = t2
m = re.search(r"MEAN ([0-9.]+) +n=3", t)
if m:
    w = float(m.group(1))
    v = "PASS" if w >= 4.94 else ("WITHIN NOISE" if w >= 4.90 else "REGRESSION")
    res.append(f"ACCEPT-WINDOW MEAN {w} n=3 vs record 4.995 floor 4.90 -> {v}")
else:
    res.append("ACCEPT-WINDOW: no n=3 read -> NO-READ")
colds = rows("cold-*.json")
ttft = med([c["rows"][0]["ttft_mean_s"] for c in colds])
inr = med([c["rows"][0]["in_tps"] for c in colds])
sust = med([c["rows"][0]["sustained_agg_tps"] for c in colds])
accw = [round(c["rows"][0]["acc_window_len"], 2) for c in colds
        if c["rows"][0].get("acc_window_len")]
res.append(f"COLD draws={len(colds)} TTFT median {ttft} vs 66.5-66.6 -> {band(ttft, 66.5, 66.6, 0.05)}")
res.append(f"COLD in-rate median {inr} vs 11406-11422 -> {rate(inr, 11406, 11422, 0.05)}")
res.append(f"COLD sust median {sust} vs 215-217 -> {rate(sust, 215, 217, 0.05)}")
res.append("COLD acc-win " + str(accw) + " vs 4.92-4.96 floor 4.90 -> "
           + ("PASS" if accw and min(accw) >= 4.90 else "REGRESSION"))
for c in colds:
    r = c["rows"][0]
    res.append(f"  cold {c['_file']}: match={r['tail_match_frac']} "
               f"bg={r['bg_drafts_pre'] + r['bg_drafts_post']:.0f} "
               f"preempts={r['preemptions']:.0f}")
res.append("POOL/GROUPS/LCM/PER-STAGE GiB/FRONTEND/GDN/DRAFT-VOCAB/PLE: "
           "NEW-LITERAL, section 0.3, not gated")
for d in rows("n7-*.json"):
    r = d["rows"][0]
    acc = r.get("acc_window_len") or r.get("mean_acceptance_length")
    ticks = [(x, v) for x, v in r["samples"] if r["ttft_max_s"] <= x <= r["wall_s"] and v > 0]
    if len(ticks) >= 3 and acc:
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
        tpc = r["concurrency"] * acc
        cyc = 1000.0 * tpc / mrate
        if 42.3 <= cyc <= 46.8 and 34.1 <= tpc <= 34.9:
            tag = "PASS"
        elif not 34.1 <= tpc <= 34.9:
            tag = "REPORT (tok/cycle off control band, judge vs same-tok/cycle draw)"
        elif 42.3 <= cyc <= 46.8:
            tag = "WITHIN NOISE"
        else:
            tag = "REGRESSION" if cyc > 46.8 else "WITHIN NOISE (faster)"
        res.append(f"N7 {d['_file']}: cycle {cyc:.2f} ms at {tpc:.1f} tok/cycle, "
                   f"plateau {span:.1f}s vs control 42.3-46.8 at 34.1-34.9 -> {tag}")
    else:
        res.append(f"N7 {d['_file']}: no qualifying plateau window -> NO-READ")
    res.append(f"  n7 {d['_file']} report-only: sust={r['sustained_agg_tps']:.0f} "
               f"in={r['in_tps']:.0f} ttft={r['ttft_mean_s']:.1f} "
               f"accwin={acc:.2f} match={r['tail_match_frac']}")
print("\n===== VERDICT =====")
print("\n".join(res))
print("This block compares draws against the 2026-12-09 numbers of record.")
print("It does not certify the lane. That call belongs to the owner.")
PYEOF
st VERDICT 0 "written"

{
  echo
  echo "===== 9.x FINAL STATUS (read-only) ====="
  /home/vllm/stacks/qwen38-fn/bin/qwen38-fn status
} >> "$RESULT" 2>&1
st CAMPAIGN-END 0 "ok"
log "campaign complete"
