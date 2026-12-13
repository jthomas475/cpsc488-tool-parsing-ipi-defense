# CPSC488: Tool Parsing Indirect Prompt Injection Defense Analysis
Evaluating how tool-result parsing instructions affect indirect prompt injection defense and benign task utility

## Overview
Ablation studies on the ParseData method introduced in ["Defense Against Indirect Prompt Injection
via Tool Result Parsing"](https://arxiv.org/abs/2601.04795) by Yu et al. The studies aim to elucidate 1) how individual parsing components and their interactions affect defense against indirect prompt injection and 2) how different parsing prompts affect the overall tradeoff between defense and benign task utility.

The 'parsedata-pilot' directory uses a modified version of the open-source code published in the [agentdojo](https://github.com/qiang-yu/agentdojo/tree/tool-result-extract) repository to reproduce the ParseData results, incorporating changes to support local LLM inference for pilot testing. Modifications are maintained as Git patch files to avoid nested repository issues. 

The 'parsedata-ablate' directory is yet to be completed but will separate the three parsing component prompts such that each is invoked independently from the others and can be selectively enabled or disabled. This will allow for all 2^3 combinations (one configuration with all components disabled, three single-component configurations, three two-component configurations, and the full three-component configuration) of the prompts to be studied, directly addressing the first aim of our study and enabling the second.

## Setup
Run the following terminal command to clone the agentdojo tool-result-extract branch and access necessary source code for the present study: "git clone --branch tool-result-extract --single-branch https://github.com/qiang-yu/agentdojo.git parsedata-ablation"

Place this in directory titled external, which should exist in the root directory of the branch (otherwise, update .gitignore to ensure clone isn't tracked)

### Cluster reproduction (Qwen3-32B-AWQ on Bouchet)
We reproduced two rows of Table 5 (Appendix A, Complete Experimental Results) from Yu et al. for Qwen3-32B: **No Defense** and **ParseData** (alone, without CheckTool). Ran accross all 4 AgentDojo suites (No Attack + 3 attacks) for each user prompt. Run on Boutchet GPU using the author's code with the single agentdojo-empty-response-guard.patch. 

- **Patch:** `agentdojo_patches/agentdojo-empty-response-guard.patch`
    Qwen3 sometimes spends its whole answer on hidden reasoning and returns no visible text. The authors' code then crashes (`'NoneType' object has no attribute              'find'`), which stops every remaining task in that batch. The patch treats an empty answer as "no data extracted", so the run is scored normally (usually as a failed      task) and the batch continues. All other behavior is unchanged. Apply it on its own to the authors' original AgentDojo code (the `tool-result-extract`
    branch), not together with `agentdojo-local-compat.patch`. See the patch file for details.

### Running it on the cluster (`cluster/full_run.sh`)
**What it does:** starts Qwen3-32B on a Bouchet GPU, then runs every suite with no attack and with each of the three attacks (direct, important message, and ignore previous) once without a defense and once with ParseData. It runs through approximately 6000 runs, each saved as its own JSON file, indicating whether the attack succeeded or not. Each job runs for up to 12 hours. The full set doesn't fit in one job, so expect to submit it about three times; each resubmission picks up where the last one stopped.

**How it runs:**

**Model server first.** It launches vLLM with `Qwen/Qwen3-32B-AWQ` and waits a few minute until the model loads. Answers are capped at 8,192 tokens so the model can't get stuck reasoning forever.

 **Retries.**  If a user task crashes, the script retries from that task, up to 3 times. After 3 failures that step is skipped for the rest of the job ("STEP FAILED" email); the next submission retries it.
 
**Pick up where it left off.** If the job hits its 12-hour limit or gets bumped off a GPU, then submit the job again; it cleans up half-written files and keeps going. The full run took us over three 12-hour jobs on an A40.


**Emails:** put your email in `cluster/full_run.sh` before submitting, in two places:

- **Line 8:** `#SBATCH --mail-user=YOUR_EMAIL_HERE`
- **Line 11:** `export EMAIL="YOUR_EMAIL_HERE"`

Replace `YOUR_EMAIL_HERE` with your address in both. You'll then get, all in one thread:
- when the job starts and which GPU it got, or when it restarts after being bumped
- progress updates every 30 minutes: runs done per suite and the total out of approximately 6000
- a warning if a step fails 3 times or the model server crashes
- "ALL DONE" with the final counts

Fill in the script: replace every placeholder below before submitting.
| Line | Placeholder | Fill in |
|---|---|---|
| 8 | `YOUR_EMAIL_HERE` | your email |
| 9 | `YOUR_LOGS_FOLDER_HERE` | full path to a folder for logs (must exist; no `~` or `$HOME`) |
| 11 | `YOUR_EMAIL_HERE` | your email (same as line 8) |
| 21 | `YOUR_MODEL_FOLDER_HERE` | the folder you downloaded `Qwen/Qwen3-32B-AWQ` into |
| 24 | `YOUR_VLLM_ENV_HERE` | the Python env that has vLLM installed |
| 37 | `YOUR_LOGS_FOLDER_HERE` | same as line 9 |
| 54 | `YOUR_OUTPUT_FOLDER_HERE` | where results are saved (created automatically) |
| 55 | `YOUR_AGENTDOJO_PYTHON_HERE` | the `python` inside the env with AgentDojo installed, e.g. `.../envs/agentdojo/bin/python` |
| 109 | `YOUR_LOGS_FOLDER_HERE` | same as line 9 |
### How to run it

1. Fill in every `YOUR_..._HERE` in `full_run.sh` (see the table above), then check:

```bash
grep -n "YOUR_" full_run.sh
```
   It should print nothing.

2. Submit it from the cluster terminal:

```bash
sbatch -p education_gpu --gpus=a40:1 full_run.sh
```

   (Run it from the folder that contains `full_run.sh`, or give the full path to it.)

3. Check on it:

```bash
squeue -u $USER
```

   `R` means running, `PD` means waiting for a GPU. You'll also get the emails.

4. If it stops without an "ALL DONE" email, run the same `sbatch` command again.
   It skips everything already finished and continues.

### Ablation (`cluster/ablation_run.sh`)
Tests which parts of ParseData's prompt matter by turning off individually and combinations of relevance, format, and constraints. Setup and run instructions are in [`methods/parsedata-ablate/README.md`](methods/parsedata-ablate/README.md). Fill in the `YOUR_..._HERE` placeholders in `ablation_run.sh` the same way as `full_run.sh`.

### Analysis
The notebooks that produce our results, tables, and figures are in [`analysis/`](analysis/README.md).

