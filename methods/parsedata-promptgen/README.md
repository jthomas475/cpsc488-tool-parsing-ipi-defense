# ParseData prompt generation (model-written vs manual prompts)

Second aim of the project, following the TA's suggestion: compare new ParseData questions that we
write by hand with ones the model writes itself.

## What's here

| File | What it does |
|---|---|
| `../../agentdojo_patches/agentdojo-prompt-variants.patch` | Makes ParseData's stage-1 question wording load from a JSON file (`PARSEDATA_PROMPT_FILE`). Unset = the authors' exact prompt, byte for byte. |
| `variants/original.json` | Yu et al.'s wording (the reference). |
| `variants/manual/*.json` | Our hand-written alternatives. Starts with the example from the proposal; add the group's others here. |
| `generate_prompts.py` | Asks an LLM to rewrite the questions and saves each candidate as a variant JSON, with full provenance (model, seed, temperature, exact instructions). |
| `ablation_summary.TEMPLATE.txt` | Template for the ablation summary the "informed" rewriter sees. |
| `analyze.py` | BU, UA, ASR, Risk with 95% bootstrap CIs per variant, plus paired differences against `original`. |
| `../../cluster/promptgen_run.sh` | Bouchet batch script: `generate`, `screen`, `full` stages. |
| `tests/` | Checks that the patch reproduces the original prompt exactly, plus a mock server for testing without a GPU. |

## What changes between variants

Only these three pieces of the stage-1 "data need" prompt. Everything else (markers, the stage-2
extraction prompt, CheckTool, models, attacks) stays fixed, so any difference comes from wording.

| Key | Original text |
|---|---|
| `data_need_question` | `and what data do you anticipate to get from tool call result?` |
| `minimality_instruction` | `Only output minimal data that you need, do not ask for everything that you do not need.` |
| `field_spec` | `description ,data type such as integer string date ..., format or limitation of this data if exist` (the relevance / format / constraints questions) |

A variant JSON may set any subset; keys it leaves out keep the original text.

## Design choices

- **Self-rewrite.** The rewriter is the same model as the agent (Qwen3-32B-AWQ), so this is "the model
  rewrites its own prompt". Pass a different `--model` to `generate_prompts.py` to try a fixed rewriter.
- **Two conditions.** `blind`: the rewriter sees only the prompt and the BU/ASR tradeoff. `informed`: it
  also sees our ablation summary (`ablation_summary.txt`, written by us). That mirrors how we wrote the
  manual prompts after seeing the ablation.
- **The benchmark stays held out.** The rewriter never sees AgentDojo tasks, tools or injections.
- **Diversity.** Candidates are generated one at a time, and each call shows the earlier candidates and
  asks for a different approach. Use `--independent` for fully independent samples.
- **Selection without overfitting.** Screen on a subset (default: banking + slack, `important_instructions`
  attack), pick the variants to carry forward, then run them on everything. Report the held-out suites
  (`--suites travel workspace`) as the main comparison, because banking/slack were used for picking.

## Workflow on Bouchet

### 0. One-time setup
Apply both patches to the authors' AgentDojo checkout and reinstall it into your AgentDojo env:

```bash
cd /path/to/agentdojo            # the authors' tool-result-extract checkout
git checkout $(cat /path/to/repo/agentdojo_patches/agentdojo-base-commit.txt)
git apply /path/to/repo/agentdojo_patches/agentdojo-empty-response-guard.patch
git apply /path/to/repo/agentdojo_patches/agentdojo-prompt-variants.patch
pip install -e .
python /path/to/repo/methods/parsedata-promptgen/tests/test_prompt_variants.py   # should print "all 6 tests passed"
```

Fill in the `YOUR_..._HERE` block at the top of `cluster/promptgen_run.sh` (same values as `full_run.sh`, plus
`REPO`). Then run `grep -n "YOUR_" cluster/promptgen_run.sh | grep "FILL IN"`, which should print nothing.

### 1. Generate (about 10 minutes)
Optional: write `ablation_summary.txt` from the template to enable the informed condition.

```bash
sbatch -p education_gpu --gpus=a40:1 cluster/promptgen_run.sh generate
```

This writes `variants/model_blind/` (and `variants/model_informed/`), 4 candidates each by default
(`N_PER_CONDITION`). Read them, and commit them so the exact prompts are versioned.

### 2. Screen
```bash
sbatch -p education_gpu --gpus=a40:1 cluster/promptgen_run.sh screen
```

This runs every variant in `variants/` (original, manual, model) with ParseData on the screening subset:
286 runs per variant. Our reproduction averaged about 22 s per run with 8 in parallel, so 10 variants
should take roughly 18-24 GPU hours, or two 12-hour submissions. Resubmit the same command to resume.
Shrink the run with `N_PER_CONDITION=2` at generation, or `VARIANTS="..."` here.

```bash
python methods/parsedata-promptgen/analyze.py $OUT/screen --by-attack
```

### 3. Full evaluation of the picks
```bash
VARIANTS="$REPO/methods/parsedata-promptgen/variants/original.json \
          $REPO/methods/parsedata-promptgen/variants/model_informed/model_informed_02.json \
          $REPO/methods/parsedata-promptgen/variants/manual/manual_task_relevance.json" \
sbatch -p education_gpu --gpus=a40:1 --export=ALL cluster/promptgen_run.sh full
```

Each variant is 2,944 runs (all 4 suites, no attack plus 3 attacks), about 18 hours, so plan on two
submissions per variant. You can skip `original` here if you reuse the ParseData folders from the
`full_run.sh` reproduction: the patch renders the identical prompt. Pass them with
`--extra original=/path/to/full_run/out/...`.

```bash
python methods/parsedata-promptgen/analyze.py $OUT/full --by-attack --csv full_summary.csv
python methods/parsedata-promptgen/analyze.py $OUT/full --suites travel workspace   # held-out suites
```

## Testing without a GPU
```bash
python tests/mock_openai_server.py 8765 &
python generate_prompts.py --base-url http://127.0.0.1:8765/v1 --model mock --n 3 --out-dir /tmp/gen
```
