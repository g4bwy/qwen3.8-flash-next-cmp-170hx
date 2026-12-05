#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# sicko:keep 0009 production restore restore-v1: the 08:22 run removed the working tree.
# sicko:keep The box repo vllm/ lost its untracked files while HEAD stayed
# sicko:keep bb199515da (tree c76a5004b9): runs now serve main's tree
# sicko:keep (3ff0e62363), resolve TransformersMultiModalMoEForCausalLM, and die
# sicko:keep on EngramConfig. The deploy path cannot fix it: a commit checkout
# sicko:keep reuses the same detached HEAD, and --no-git reuses the tree.
# sicko:keep This script runs qwen38-fn deploy <sha> for the stop/start, then
# sicko:keep restores the working tree in the stop gap with
# sicko:keep   git -C vllm read-tree --reset -u <tree>
# sicko:keep then lets the deploy's own start and health poll run.
# sicko:keep Run:
# sicko:keep   ssh-detached-run --target vllm@10.0.3.245 \\
# sicko:keep     --log /home/vllm/stacks/qwen38-fn/logs/0009-restore/driver.log \\
# sicko:keep     --timeout 1500 -- 'bash /home/vllm/stacks/qwen38-fn/benchmark-run/0009-restore.sh'

set -uo pipefail
PATH=/usr/local/bin:/usr/bin:/bin:$PATH

V=/home/vllm/stacks/qwen38-fn
CLI=$V/bin/qwen38-fn
REPO=$V/vllm
OUT=$V/logs/0009-restore
STATUS=$OUT/STATUS.log
PROD_SHA=bb199515da2cded0ca8ea3fbe8b90fc1bc2aba5f
HEALTH=http://127.0.0.1:8000/health

export XDG_RUNTIME_DIR=${XDG_RUNTIME_DIR:-/run/user/$(id -u)}
export DBUS_SESSION_BUS_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-unix:path=/run/user/$(id -u)/bus}

mkdir -p "$OUT"
st() { printf 'STATUS|%s|%s|ts=%s %s\n' "$1" "$2" "$(date -u +%FT%TZ)" "$3" | tee -a "$STATUS"; }

head_before=$(git -C "$REPO" rev-parse HEAD)
tree_before=$(git -C "$REPO" rev-parse 'HEAD^{tree}')
st PRE 0 "head=$head_before tree=$tree_before dirty=$(git -C "$REPO" status --porcelain | wc -l)"

caller=$BASHPID
for _ in $(seq 1 120); do
  deploy_pid=$(pgrep -f -- "deploy $PROD_SHA" | grep -v -e "^$caller\$" | head -1)
  [[ -n $deploy_pid ]] && break
  sleep 1
done
[[ -n ${deploy_pid:-} ]] || { st ABORT 1 "no deploy process appeared"; exit 1; }
st DEPLOY-SEEN 0 "pid=$deploy_pid"

for _ in $(seq 1 300); do
  [[ $(systemctl --user is-active qwen38-fn.service) == active ]] && break
  sleep 1
done
st UNIT-STARTED 0 "unit=$(systemctl --user is-active qwen38-fn.service) mainpid=$(systemctl --user show --value -p MainPID qwen38-fn.service)"

if [[ $(git -C "$REPO" rev-parse 'HEAD^{tree}') == "$tree_before" ]]; then
  st TREE 0 "already $tree_before"
else
  git -C "$REPO" read-tree --reset -u "$tree_before" >> "$OUT/read-tree.log" 2>&1
  rc=$?
  st TREE $rc "read-tree --reset -u $tree_before -> $(git -C "$REPO" rev-parse 'HEAD^{tree}') dirty=$(git -C "$REPO" status --porcelain | wc -l)"
fi

start=$SECONDS
code=000
while (( SECONDS - start < 600 )); do
  code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "$HEALTH")
  [[ $code == 200 ]] && break
  sleep 10
done
st HEALTH 0 "http=$code seconds=$(( SECONDS - start )) mainpid=$(systemctl --user show --value -p MainPID qwen38-fn.service)"
st POOL 0 "$(curl -s -m 8 http://127.0.0.1:8000/metrics | grep -m1 -oE 'kv_cache_size_tokens="[0-9]+"')"
st MODEL 0 "$(curl -s -m 8 http://127.0.0.1:8000/v1/models | head -c 200)"
st LAST-GOOD 0 "$(cat "$V/state/last_good")"
exit 0
