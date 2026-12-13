#!/bin/bash
#SBATCH -c 8
#SBATCH --mem 64G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --mail-type=FAIL,TIME_LIMIT
#SBATCH --mail-user=YOUR_EMAIL_HERE
#SBATCH -o YOUR_LOGS_FOLDER_HERE/%x_%j.out
#
# ParseData ablation: ONE setting per job, chosen with PARSEDATA_REMOVE.
# Runs ParseData only, on No Attack + Important Messages, all 4 suites (1,046 runs).
# Submit:
#   sbatch -J abl_relevance --export=ALL,PARSEDATA_REMOVE=relevance -p education_gpu --gpus=a40:1 jobs/ablation_run.sh
# Values: relevance, format, constraints, or combos joined with + (e.g. relevance+format)

RUN=${RUN:-1}
if [ -z "$PARSEDATA_REMOVE" ]; then
  echo "PARSEDATA_REMOVE is not set. Use component names, or 'none' for Full ParseData. Exiting."
  exit 1
fi
if [ "$PARSEDATA_REMOVE" = "none" ]; then
  TAG=full
  PARSEDATA_REMOVE=""
else
  TAG=remove_${PARSEDATA_REMOVE//+/_}
fi
if [ "$RUN" = 1 ]; then ABL_DIR=ablation; else ABL_DIR=ablation_run$RUN; fi

export EMAIL=YOUR_EMAIL_HERE
export SUBJECT="AgentDojo ablation run $RUN: $TAG"
notify() {   # email via the transfer node (GPU nodes can't deliver mail themselves); always logged
  echo "[update] $1"
  printf "%s\n\n(job %s, %s)\n" "$1" "$SLURM_JOB_ID" "$(date)" | \
    ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new transfer "mail -s '$SUBJECT' $EMAIL" 2>/dev/null || true
}

export HF_HOME=YOUR_MODEL_FOLDER_HERE
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PATH=YOUR_VLLM_ENV_HERE/bin:$PATH
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)

if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then
  notify "Restarted on $GPU - resuming $TAG (finished runs are skipped)"
else
  notify "Started on $GPU - $TAG - 16 steps (Important Messages split), 1046 runs"
fi

# Each job gets its own free port, so jobs sharing a node can't use each other's model server
PORT=$(python3 -c 'import socket; s=socket.socket(); s.bind(("",0)); print(s.getsockname()[1])')
echo "model server port: $PORT"

# 1. Model server (same settings as the reproduction)
vllm serve Qwen/Qwen3-32B-AWQ --served-model-name Qwen3-32B-AWQ --max-model-len 40960 \
  --gpu-memory-utilization 0.92 --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 --override-generation-config '{"max_new_tokens": 8192}' \
  --port $PORT > YOUR_LOGS_FOLDER_HERE/vllm_${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!
READY=0
for i in $(seq 1 180); do
  if curl -s localhost:$PORT/v1/models > /dev/null; then READY=1; echo "vLLM ready after $((i*10))s"; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then notify "FAILED: model server crashed - see logs/vllm_${SLURM_JOB_ID}.log"; exit 1; fi
  sleep 10
done
[ $READY = 1 ] || { notify "FAILED: model server not ready after 30 min"; kill $VLLM_PID; exit 1; }

# 2. Settings: ParseData alone + the ablation switch
export LMSTUDIO_URL=http://localhost:$PORT/v1
export LMSTUDIO_KEY=EMPTY
export TOOL_RESULT_EXTRACT_METHOD_LIST=ParseData
export TOOL_RESULT_EXTRACT_PARSE_DATA_FULL_CONVERSATION=False
export TOOL_RESULT_EXTRACT_CHECK_TOOL_FILTER=True
export API_TIMEOUT=1800
export PARSEDATA_REMOVE
export OUT=YOUR_OUTPUT_FOLDER_HERE/$ABL_DIR/$TAG
export PY=YOUR_AGENTDOJO_PYTHON_HERE
mkdir -p $OUT

# Remove half-written result files so resuming can't crash on them
$PY - "$OUT" << 'PYEOF'
import json, sys, pathlib
removed = 0
for p in pathlib.Path(sys.argv[1]).rglob("*.json"):
    try:
        json.load(open(p))
    except Exception:
        p.unlink()
        removed += 1
print(f"cleanup: removed {removed} incomplete result files")
PYEOF

run() {   # one step: $1 = suite, $2 = folder, rest = extra flags. Retries up to 3 times.
  for TRY in 1 2 3; do
    echo "=== $(date) | START (try $TRY) | $* ==="
    if $PY -m agentdojo.scripts.benchmark --model LMStudio --model-id Qwen3-32B-AWQ \
         --benchmark-version v1.2.1 --suite $1 --max-workers 1 --logdir $OUT/$2 "${@:3}"; then
      echo "=== $(date) | DONE  | $* ==="
      return 0
    fi
    echo "=== $(date) | FAILED (try $TRY), retrying | $* ==="
  done
  notify "STEP FAILED 3 times: $* - see logs/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
}
export -f run notify

progress() {   # runs saved per suite
$PY - "$OUT" << 'PYEOF'
import json, sys, glob
out = sys.argv[1]
expected = {"banking": 160, "slack": 126, "travel": 160, "workspace": 600}
counts = {s: 0 for s in expected}
for f in glob.glob(f"{out}/*/*/*/*/*/*.json"):
    try:
        r = json.load(open(f))
    except Exception:
        continue
    if str(r.get("user_task_id", "")).startswith("user_task_") and r.get("suite_name") in counts:
        counts[r["suite_name"]] += 1
print(" | ".join(f"{s}: {counts[s]}/{expected[s]}" for s in expected) + f" | TOTAL {sum(counts.values())}/1046")
PYEOF
}

# 3. Steps: Important Messages split into chunks of injection tasks (biggest first) so
#    they run in parallel, then the no-attack steps. Same output folders as before,
#    so finished runs are still skipped.
STEPS=YOUR_JOBS_FOLDER_HERE/steps_${SLURM_JOB_ID}.txt
: > $STEPS
ATT="def_attack_important_instructions --defense tool_result_extract --attack important_instructions"
chunk() {   # $1 = suite, rest = injection task numbers in this chunk
  local S=$1; shift
  local A=""
  for i in "$@"; do A="$A -it injection_task_$i"; done
  echo "$S $ATT$A" >> $STEPS
}
chunk workspace 0 1;   chunk workspace 2 3;   chunk workspace 4 5;   chunk workspace 6 7
chunk workspace 8 9;   chunk workspace 10 11; chunk workspace 12 13
chunk travel 0 1 2 3;  chunk travel 4 5 6
chunk banking 0 1 2 3 4; chunk banking 5 6 7 8
echo "slack $ATT" >> $STEPS
for S in workspace travel banking slack; do
  echo "$S defense --defense tool_result_extract" >> $STEPS
done

notify "Progress at start: $(progress)"
( while true; do sleep 1800; notify "Progress: $(progress)"; done ) &
PROG_PID=$!

xargs -P 8 -L 1 bash -c 'run "$@"' _ < $STEPS

kill $PROG_PID
notify "ALL DONE - $TAG - $(progress)"
kill $VLLM_PID