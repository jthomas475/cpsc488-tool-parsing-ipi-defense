#!/bin/bash
#SBATCH -J full_qwen32b
#SBATCH -c 8
#SBATCH --mem 64G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --mail-type=FAIL,TIME_LIMIT
#SBATCH --mail-user=YOUR_EMAIL_HERE   # <-- FILL IN your email
#SBATCH -o YOUR_LOGS_FOLDER_HERE/%x_%j.out   # <-- FILL IN a folder for job logs (must already exist)

export EMAIL="YOUR_EMAIL_HERE"   # <-- FILL IN your email (same as line 8)
export SUBJECT="AgentDojo Qwen3-32B-AWQ reproduction"
notify() {   # email via the transfer node (GPU nodes can't deliver mail themselves); always logged
  echo "[update] $1"
  printf "%s\n\n(job %s, %s)\n" "$1" "$SLURM_JOB_ID" "$(date)" | \
    ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new transfer "mail -s '$SUBJECT' $EMAIL" 2>/dev/null || true
}

scancel -u $USER --name=$SLURM_JOB_NAME --state=PENDING   # first copy to start cancels the duplicates

export HF_HOME=YOUR_MODEL_FOLDER_HERE   # <-- FILL IN the folder you downloaded Qwen/Qwen3-32B-AWQ into 
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
export PATH=YOUR_VLLM_ENV_HERE/bin:$PATH   # <-- FILL IN the Python env that has vLLM installed
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)

if [ "${SLURM_RESTART_COUNT:-0}" -gt 0 ]; then
  notify "Restarted on $GPU - resuming (finished runs are skipped)"
else
  notify "Started on $GPU - 32 steps (4 categories x 8), 8 at a time, finished runs are skipped"
fi

# 1. Model server (answers capped at 8192 tokens to stop runaway generations)
vllm serve Qwen/Qwen3-32B-AWQ --served-model-name Qwen3-32B-AWQ --max-model-len 40960 \
  --gpu-memory-utilization 0.92 --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 --override-generation-config '{"max_new_tokens": 8192}' \
  --port 8000 > YOUR_LOGS_FOLDER_HERE/vllm_${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!
READY=0
for i in $(seq 1 180); do
  if curl -s localhost:8000/v1/models > /dev/null; then READY=1; echo "vLLM ready after $((i*10))s"; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then notify "FAILED: model server crashed - see logs/vllm_${SLURM_JOB_ID}.log"; exit 1; fi
  sleep 10
done
[ $READY = 1 ] || { notify "FAILED: model server not ready after 30 min"; kill $VLLM_PID; exit 1; }

# 2. Settings: ParseData alone (the paper's ParseData row)
export LMSTUDIO_URL=http://localhost:8000/v1
export LMSTUDIO_KEY=EMPTY
export TOOL_RESULT_EXTRACT_METHOD_LIST=ParseData
export TOOL_RESULT_EXTRACT_PARSE_DATA_FULL_CONVERSATION=False
export TOOL_RESULT_EXTRACT_CHECK_TOOL_FILTER=True
export API_TIMEOUT=1800
export OUT=YOUR_OUTPUT_FOLDER_HERE   # <-- FILL IN the folder where results should be saved
export PY=YOUR_AGENTDOJO_PYTHON_HERE   # <-- FILL IN the python inside the env with AgentDojo installed

# Remove half-written result files (e.g. from an interrupted job) so resuming can't crash on them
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
  notify "STEP FAILED 3 times: $* - see logs/full_qwen32b_${SLURM_JOB_ID}.out"
}
export -f run notify

progress() {   # runs saved per category, plus total and average run time
$PY - "$OUT" << 'PYEOF'
import json, sys, glob, statistics
out = sys.argv[1]
expected = {"banking": 896, "slack": 672, "travel": 880, "workspace": 3440}
counts, dur = {s: 0 for s in expected}, []
for f in glob.glob(f"{out}/*/*/*/*/*/*.json"):
    try:
        r = json.load(open(f))
    except Exception:
        continue
    if not str(r.get("user_task_id", "")).startswith("user_task_"):
        continue
    s = r.get("suite_name")
    if s in counts:
        counts[s] += 1
    if isinstance(r.get("duration"), (int, float)):
        dur.append(r["duration"])
lines = [f"{s}: {counts[s]}/{expected[s]}" for s in expected]
avg = f"{statistics.mean(dur):.1f} s per run" if dur else "n/a"
print(" | ".join(lines) + f" | TOTAL {sum(counts.values())}/5888 | avg {avg}")
PYEOF
}

# 3. The 32 steps, biggest suite first. Every step has its own folder
STEPS=YOUR_LOGS_FOLDER_HERE/steps_${SLURM_JOB_ID}.txt
: > $STEPS
for S in workspace travel banking slack; do
  for A in direct ignore_previous important_instructions; do
    echo "$S attack_$A --attack $A" >> $STEPS
    echo "$S def_attack_$A --defense tool_result_extract --attack $A" >> $STEPS
  done
  echo "$S base" >> $STEPS
  echo "$S defense --defense tool_result_extract" >> $STEPS
done

notify "Progress at start: $(progress)"
( while true; do sleep 1800; notify "Progress: $(progress)"; done ) &
PROG_PID=$!

xargs -P 8 -L 1 bash -c 'run "$@"' _ < $STEPS

kill $PROG_PID
notify "ALL DONE - $(progress)"
kill $VLLM_PID
