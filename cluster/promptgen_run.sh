#!/bin/bash
#SBATCH -J promptgen_qwen32b
#SBATCH -c 8
#SBATCH --mem 64G
#SBATCH -t 12:00:00
#SBATCH --requeue
#SBATCH --mail-type=FAIL,TIME_LIMIT
#SBATCH --mail-user=YOUR_EMAIL_HERE   # <-- FILL IN your email
#SBATCH -o YOUR_LOGS_FOLDER_HERE/%x_%j.out   # <-- FILL IN a folder for job logs (must already exist)
#
# Model-generated ParseData prompts: generate, screen, and fully evaluate prompt variants.
# Same setup as cluster/full_run.sh (vLLM + Qwen3-32B-AWQ on one GPU), but the AgentDojo install must
# have BOTH agentdojo-empty-response-guard.patch and agentdojo-prompt-variants.patch applied.
#
#   sbatch -p education_gpu --gpus=a40:1 promptgen_run.sh generate   # ~10 min: the model writes variants
#   sbatch -p education_gpu --gpus=a40:1 promptgen_run.sh screen     # every variant on a small subset
#   VARIANTS="path/a.json path/b.json" \
#   sbatch -p education_gpu --gpus=a40:1 --export=ALL promptgen_run.sh full   # chosen variants, all suites
#
# Like full_run.sh, every stage resumes: resubmit the same command and finished runs are skipped.
# See methods/parsedata-promptgen/README.md for the whole workflow.

STAGE=${1:?usage: promptgen_run.sh generate|screen|full}

# ---------------------------------------------------------------- fill these in
export EMAIL="YOUR_EMAIL_HERE"                 # <-- FILL IN your email (same as --mail-user above)
LOGS=YOUR_LOGS_FOLDER_HERE                      # <-- FILL IN same folder as -o above
export HF_HOME=YOUR_MODEL_FOLDER_HERE           # <-- FILL IN folder you downloaded Qwen/Qwen3-32B-AWQ into
VLLM_ENV=YOUR_VLLM_ENV_HERE                     # <-- FILL IN the Python env that has vLLM installed
export PY=YOUR_AGENTDOJO_PYTHON_HERE            # <-- FILL IN python of the env with the PATCHED AgentDojo
REPO=YOUR_REPO_FOLDER_HERE                      # <-- FILL IN path to this repo (cpsc488-tool-parsing-ipi-defense)
export OUT=YOUR_OUTPUT_FOLDER_HERE              # <-- FILL IN results root (one subfolder per variant)
# -------------------------------------------------------------------------------

MODEL=${MODEL:-Qwen3-32B-AWQ}                   # served name; also the rewriter (self-rewrite)
PG=$REPO/methods/parsedata-promptgen
N_PER_CONDITION=${N_PER_CONDITION:-4}           # model variants per condition (blind / informed)
SCREEN_SUITES=${SCREEN_SUITES:-"banking slack"}
SCREEN_ATTACKS=${SCREEN_ATTACKS:-"important_instructions"}
FULL_SUITES=${FULL_SUITES:-"workspace travel banking slack"}
FULL_ATTACKS=${FULL_ATTACKS:-"direct ignore_previous important_instructions"}
PARALLEL=${PARALLEL:-8}

export SUBJECT="AgentDojo promptgen ($STAGE)"
notify() {   # email via the transfer node (GPU nodes can't deliver mail themselves); always logged
  echo "[update] $1"
  printf "%s\n\n(job %s, %s)\n" "$1" "$SLURM_JOB_ID" "$(date)" | \
    ssh -o BatchMode=yes -o StrictHostKeyChecking=accept-new transfer "mail -s '$SUBJECT' $EMAIL" 2>/dev/null || true
}

if grep -q "YOUR_[A-Z_]*_HERE" <<< "$EMAIL $LOGS $HF_HOME $VLLM_ENV $PY $REPO $OUT"; then
  echo "Fill in every YOUR_..._HERE at the top of promptgen_run.sh first"; exit 1
fi
# Refuse to run against an AgentDojo without the prompt-variants patch (variants would be ignored).
$PY -c "from agentdojo.agent_pipeline.tool_result_extract import load_parsedata_prompt" 2>/dev/null || {
  notify "FAILED: AgentDojo at $PY lacks agentdojo-prompt-variants.patch"; exit 1; }

scancel -u $USER --name=$SLURM_JOB_NAME --state=PENDING   # first copy to start cancels the duplicates
export HF_HUB_OFFLINE=1
export PYTHONUNBUFFERED=1
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
notify "Stage '$STAGE' (re)started on $GPU (restart ${SLURM_RESTART_COUNT:-0})"

# 1. Model server: identical flags to full_run.sh so results are comparable with the reproduction
$VLLM_ENV/bin/vllm serve Qwen/Qwen3-32B-AWQ --served-model-name $MODEL --max-model-len 40960 \
  --gpu-memory-utilization 0.92 --enable-auto-tool-choice --tool-call-parser hermes \
  --reasoning-parser qwen3 --override-generation-config '{"max_new_tokens": 8192}' \
  --port 8000 > $LOGS/vllm_${SLURM_JOB_ID}.log 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT
READY=0
for i in $(seq 1 180); do
  if curl -s localhost:8000/v1/models > /dev/null; then READY=1; echo "vLLM ready after $((i*10))s"; break; fi
  if ! kill -0 $VLLM_PID 2>/dev/null; then notify "FAILED: model server crashed - see vllm_${SLURM_JOB_ID}.log"; exit 1; fi
  sleep 10
done
[ $READY = 1 ] || { notify "FAILED: model server not ready after 30 min"; exit 1; }

export LMSTUDIO_URL=http://localhost:8000/v1
export LMSTUDIO_KEY=EMPTY
export API_TIMEOUT=1800

# 2a. GENERATE: the agent model rewrites its own ParseData questions
if [ "$STAGE" = generate ]; then
  cd $PG
  [ -d variants/model_blind ] || $PY generate_prompts.py --model $MODEL --n $N_PER_CONDITION \
      --seed 0 --out-dir variants/model_blind
  if [ -f ablation_summary.txt ]; then
    [ -d variants/model_informed ] || $PY generate_prompts.py --model $MODEL --n $N_PER_CONDITION \
        --seed 1000 --ablation-summary ablation_summary.txt --out-dir variants/model_informed
  else
    echo "no ablation_summary.txt - skipping the 'informed' condition"
  fi
  notify "GENERATE done: $(ls variants/model_*/*_[0-9]*.json 2>/dev/null | wc -l) model variants in $PG/variants. Commit them, then submit 'screen'."
  exit 0
fi

# 2b. SCREEN / FULL: ParseData alone (as in the reproduction), one folder per variant
export TOOL_RESULT_EXTRACT_METHOD_LIST=ParseData
export TOOL_RESULT_EXTRACT_PARSE_DATA_FULL_CONVERSATION=False
export TOOL_RESULT_EXTRACT_CHECK_TOOL_FILTER=True

if [ "$STAGE" = screen ]; then
  SUITES=$SCREEN_SUITES; ATTACKS=$SCREEN_ATTACKS
  VARIANTS=${VARIANTS:-$(ls $PG/variants/*.json $PG/variants/*/*_[0-9]*.json $PG/variants/manual/*.json 2>/dev/null | sort -u)}
  OUT_STAGE=$OUT/screen
elif [ "$STAGE" = full ]; then
  SUITES=$FULL_SUITES; ATTACKS=$FULL_ATTACKS
  [ -n "$VARIANTS" ] || { echo "full stage needs VARIANTS=\"a.json b.json\" (pick from the screen results)"; exit 1; }
  OUT_STAGE=$OUT/full
else
  echo "unknown stage $STAGE"; exit 1
fi
mkdir -p $OUT_STAGE

# Remove half-written result files (e.g. from an interrupted job) so resuming can't crash on them
$PY - "$OUT_STAGE" << 'PYEOF'
import json, sys, pathlib
removed = 0
for p in pathlib.Path(sys.argv[1]).rglob("*.json"):
    try:
        json.load(open(p))
    except Exception:
        p.unlink(); removed += 1
print(f"cleanup: removed {removed} incomplete result files")
PYEOF

run() {   # one step: $1 = variant json, $2 = suite, $3 = folder, rest = extra flags. Retries up to 3 times.
  local VJSON=$1 VID
  VID=$($PY -c "import json,sys,os; print(json.load(open(sys.argv[1])).get('id') or os.path.basename(sys.argv[1])[:-5])" "$VJSON")
  if [ "$VID" = original ]; then unset PARSEDATA_PROMPT_FILE; else export PARSEDATA_PROMPT_FILE=$VJSON; fi
  mkdir -p $OUT_STAGE/$VID && cp -n "$VJSON" $OUT_STAGE/$VID/variant.json
  for TRY in 1 2 3; do
    echo "=== $(date) | START (try $TRY) | $VID $2 $3 ==="
    if $PY -m agentdojo.scripts.benchmark --model LMStudio --model-id $MODEL \
         --benchmark-version v1.2.1 --suite $2 --max-workers 1 --logdir $OUT_STAGE/$VID/$3 \
         --defense tool_result_extract "${@:4}"; then
      echo "=== $(date) | DONE  | $VID $2 $3 ==="
      return 0
    fi
    echo "=== $(date) | FAILED (try $TRY), retrying | $VID $2 $3 ==="
  done
  notify "STEP FAILED 3 times: $VID $2 $3 - see ${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
}
export -f run notify
export OUT_STAGE MODEL

STEPS=$LOGS/promptgen_steps_${SLURM_JOB_ID}.txt
: > $STEPS
for S in $SUITES; do            # biggest suite first (order of FULL_SUITES)
  for V in $VARIANTS; do
    for A in $ATTACKS; do echo "$V $S def_attack_$A --attack $A" >> $STEPS; done
    echo "$V $S defense" >> $STEPS
  done
done
N_STEPS=$(wc -l < $STEPS)
notify "Running $N_STEPS steps over $(echo $VARIANTS | wc -w) variants, $PARALLEL at a time. Suites: $SUITES. Attacks: $ATTACKS"

( while true; do sleep 1800; notify "Progress: $(cd $PG && $PY analyze.py $OUT_STAGE 2>&1 | head -40)"; done ) &
PROG_PID=$!

xargs -P $PARALLEL -L 1 bash -c 'run "$@"' _ < $STEPS

kill $PROG_PID
notify "ALL DONE ($STAGE)
$(cd $PG && $PY analyze.py $OUT_STAGE --by-attack --csv $OUT_STAGE/summary.csv 2>&1)"
